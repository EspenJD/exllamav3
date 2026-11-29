from __future__ import annotations
from typing import NamedTuple
import torch
from ...loader.safetensors import DiskTensorHandle
from ...model.model_tp_alloc import TPAllocation
from ...model.model_tp_plan import TPPlanError, check_plan_matches, even_shards, reorder_rank_chunks
from ...ext import exllamav3_ext as ext
from ..row_table import RowTable

# Hy4 Engram under tensor parallel (TP2-A, docs/tp2-design.md: 8+8 head split; TR2).
#
# The 16 hash heads split evenly over the ranks (shard table key = the Engram key, unit "heads").
# The flat table is head ordered (rows of head h at offsets[h] ..), so a rank's heads are one
# contiguous row range of the file. Each rank opens that range itself:
#   fp8_disk / bf16_disk  a DiskTensorHandle over the range (rows stream from disk)
#   fp8_ram               the range read into this rank's RAM in ~256 MB slices (mlock with --ngram_lock)
#   fp8_vram              the range read into this rank's VRAM in ~256 MB slices
# The table never passes through the main process, its RAM or the 64 MB arena: the module exports
# without a CPU load (cap tp_export_unloaded); the export carries the small weights, the lookup table,
# the multipliers and the file location only.
#
# Forward: every rank holds the same ids (engram_history / input_ids cross to all ranks), hashes them
# on the CPU and gathers the stored rows of its own heads, (tokens, heads_local * row_bytes) uint8 in
# output order (784 B per token for 8 FP8 heads). One all-gather joins them in NCCL rank order; the
# shard table puts them in shard (= head) order; the decode then runs on the complete stored rows
# exactly as on one device (delta with StagedRows), so the Engram output is bit-identical to PP2.
#
# TP decode step graph (hy_v4_step_graph_tp.py): the host part runs before the replay, per rank, into static
# buffers (stage_local_host: rows of a host store into the rank's pinned buffer; stage_local_ids: the flat
# local row ids of a VRAM store, gathered on the device from table_mem before the replay); the graph runs
# tp_delta_staged on them (TPStagedRows): the same all-gather, shard reorder and delta as tp_delta, bit for bit.

SLICE_BYTES = 256 << 20


class TPStagedRows(NamedTuple):
    """This rank's stored rows of one decode step, staged for tp_delta_staged (TP step graph)"""
    src: torch.Tensor           # (tokens, heads_local * row_bytes) uint8, device: the local stored rows, output order
    own: torch.Tensor           # (bsz, seq) bool own-token mask, device
    stored_dtype: torch.dtype   # dtype of a stored row (uint8 FP8 rows, bfloat16 for bf16_disk)


def table_handle(m, stc) -> tuple[str, DiskTensorHandle]:
    """(resolved store, handle of the stored rows) without loading anything"""
    k = m.key
    packed = stc.get_tensor_handle(f"{k}.multi_head_embedding.embedding.fp8_rows", optional = True)
    st = m._resolve_store(packed is not None)
    if st.startswith("fp8"):
        assert packed is not None, f"{k}: store {st} needs the packed FP8 store (tools/engram_fp8_store.py)"
        assert m.fp8_rows, "the FP8 store holds round-tripped rows; fp8_rows = False needs bf16_disk"
        assert m.compute_dtype == torch.bfloat16, "FP8 store needs compute_dtype bfloat16"
        assert packed.dtype == torch.uint8 and packed.row_shape == [m.head_dim + 2]
        h = packed
    else:
        h = stc.get_tensor_handle(f"{k}.multi_head_embedding.embedding.weight")
        assert h.row_shape == [m.head_dim]
    assert h.num_rows == sum(m.head_vocab_sizes)
    return st, h


def make_tp_allocation(m, options: dict) -> list[TPAllocation]:
    stc = m.config.stc
    st, h = table_handle(m, stc)
    small = sum(sum(stc.get_tensor_sizes(f"{m.key}.{n}")) for n in m.weight_names())
    # Per token: local + gathered stored rows, decoded rows, the streams' delta (H x D, two copies)
    overhead = m.num_heads * (2 * h.row_bytes + 4 * m.head_dim) + 8 * m.hidden_size * m.hc_mult
    return [TPAllocation(
        key = m.key,
        channel_width = 1,
        channel_unit = "heads",
        storage_per_device = small,
        storage_to_split = h.num_rows * h.row_bytes if st == "fp8_vram" else 0,
        overhead_per_device = overhead,
        channels_to_split = m.num_heads,
        even_split = True,
    )]


def tp_export(m, plan, producer) -> dict:
    stc = m.config.stc
    k = m.key
    st, h = table_handle(m, stc)
    dt = m.compute_dtype
    w = {
        n: producer.send(stc.get_tensor(f"{k}.{n}", "cpu", allow_bf16 = True, no_defer = True, arena = False)
                         .to(dt).contiguous())
        for n in m.weight_names()
    }
    lookup = stc.get_tensor(f"{k}.lookup_table", "cpu", no_defer = True, arena = False).long()
    ip = getattr(m.config, "infer_params", None)
    return {
        "cls": type(m),
        "kwargs": {
            "key": k,
            "layer_idx": m.layer_idx,
            "hidden_size": m.hidden_size,
            "hc_mult": m.hc_mult,
            "ngram_size": m.ngram_size,
            "heads_per_ngram": m.heads_per_ngram,
            "head_dim": m.head_dim,
            "head_vocab_sizes": m.head_vocab_sizes,
            "pad_id": m.pad_id,
            "seed": m.seed,
            "fp8_rows": m.fp8_rows,
            "masked_ids": m.masked_ids.tolist(),
            "norm_eps": m.norm_eps,
            "compute_dtype": m.compute_dtype,
            "hash_layer_id": m.hash_layer_id,
            "store": st,
        },
        "handle": (h.key, h.filename, h.abs_offset, list(h.shape), str(h.dtype)),
        "lock": st == "fp8_ram" and bool(getattr(ip, "ngram_lock", False)),
        "w": w,
        "lookup_table": producer.send(lookup),
        "multipliers": m.make_multipliers(lookup).tolist(),
    }


def _read_slices(sub: DiskTensorHandle, out: torch.Tensor):
    step = max(1, SLICE_BYTES // sub.row_bytes)
    for r in range(0, sub.num_rows, step):
        e = min(sub.num_rows, r + step)
        out[r:e].copy_(sub.read_range(r, e))


def tp_import(local_context: dict, exported: dict, plan: dict):
    device = local_context["device"]
    consumer = local_context["consumer"]
    table = local_context.get("shard_table")
    kw = exported["kwargs"]
    key = kw["key"]
    h0, h1, unit = plan[key]
    if unit != "heads" or h1 <= h0:
        raise TPPlanError(f"{key}: Engram needs a share of heads on every rank, plan {plan[key]} on device {device}")
    if table is None:
        raise TPPlanError(f"{key}: no shard table on device {device} (TR2: the gather order comes from it)")
    check_plan_matches(table, key, device, plan[key])
    if even_shards(table, key) != h1 - h0:
        raise TPPlanError(f"{key}: uneven head shards")

    m = exported["cls"](config = None, **kw)
    m.device = device
    m.w = m.build_w(lambda n: consumer.recv(exported["w"][n], cuda = True))
    m.lookup_table = consumer.recv(exported["lookup_table"], cuda = False)
    m.multipliers = torch.tensor(exported["multipliers"], dtype = torch.long)

    hk, fn, off, shape, dts = exported["handle"]
    full = DiskTensorHandle(key = hk, filename = fn, abs_offset = off, shape = shape,
                            dtype = getattr(torch, dts.split(".")[1]))
    lo = int(m.offsets[h0])
    hi = int(m.offsets[h1]) if h1 < m.num_heads else full.num_rows
    sub = DiskTensorHandle(key = f"{hk}[{lo}:{hi}]", filename = fn, abs_offset = off + lo * full.row_bytes,
                           shape = [hi - lo, *full.row_shape], dtype = full.dtype)
    st = kw["store"]
    m.table = sub
    if st == "fp8_ram":
        from ...util.memory import check_host_memory, prepare_host_lock, lock_host_tensors
        nbytes = sub.num_rows * sub.row_bytes
        what = f"Engram table {key} heads {h0}..{h1 - 1} held in RAM"
        if exported["lock"]:
            prepare_host_lock(nbytes, what)
        else:
            check_host_memory(nbytes, what)
        store = torch.empty((sub.num_rows, *sub.row_shape), dtype = sub.dtype)
        _read_slices(sub, store)
        if exported["lock"]:
            m._locked = lock_host_tensors([store], what)
    elif st == "fp8_vram":
        store = torch.empty((sub.num_rows, *sub.row_shape), dtype = sub.dtype, device = torch.device("cuda", device))
        _read_slices(sub, store)
    else:
        store = sub
    from .hy_v4_engram import ROWTABLE
    if st != "fp8_vram" and ROWTABLE:
        m.rowtab = RowTable(f"{key}.tp{h0}", [])
        m.rowtab._set_stores([store])
    elif st != "fp8_disk" and st != "bf16_disk":
        m.table_mem = store
    m.store_used = st
    m.tp = {"heads": (h0, h1), "rows": (lo, hi), "table": table, "active": list(local_context["active_devices"])}
    torch.cuda.synchronize()
    return m


def _resolve_local(m, hist_c: torch.Tensor, pin) -> tuple:
    """RowTable resolve for this rank's heads: the full hash (sorted unique rows over all heads, the
    inverse map in (token, head) order), cut to the contiguous row range of the local heads"""
    h0, h1 = m.tp["heads"]
    lo, hi = m.tp["rows"]
    seq = hist_c.shape[1] - (m.ngram_size - 1)
    tokens = hist_c.shape[0] * seq
    n = tokens * m.num_heads
    uids = torch.empty(n, dtype = torch.int64)
    inverse = torch.empty(n, dtype = torch.int64)
    heads = torch.empty(n, dtype = torch.int32)
    U = ext.ngram_hash_cpu(hist_c, seq, m.multipliers, m.offsets, m.moduli, m.heads_per_ngram, -1,
                           uids, inverse, heads)
    u = uids[:U]
    a, b = torch.searchsorted(u, torch.tensor([lo, hi], dtype = torch.int64)).tolist()
    nl = tokens * (h1 - h0)
    pin.uids[: b - a].copy_(u[a:b]).sub_(lo)
    pin.inverse[:nl].copy_((inverse[:n].view(tokens, m.num_heads)[:, h0:h1] - a).reshape(-1))
    return pin.uids[: b - a], False


def _keep(rows, pin, U):
    return rows


def _local_flat(m, history: torch.Tensor, seq: int) -> torch.Tensor:
    """Row ids of this rank's heads in its local row range, (bsz * seq * heads_local,) int64 CPU, output order"""
    h0, h1 = m.tp["heads"]
    lo, _ = m.tp["rows"]
    return (m.hash_ids(m.ngram_tokens(history, seq))[..., h0:h1] - lo).reshape(-1)


def local_stored(m, history: torch.Tensor, seq: int, device) -> torch.Tensor:
    """Stored rows of this rank's heads, (bsz * seq * heads_local, row_words), output order, on device"""
    h0, h1 = m.tp["heads"]
    history = history.to("cpu", torch.long)
    if m.rowtab is not None:
        n = history.shape[0] * seq * (h1 - h0)
        return m.rowtab.lookup(m._compress(history), n, lambda ids, pin: _resolve_local(m, ids, pin), _keep, device)
    flat = _local_flat(m, history, seq)
    if m.store_used == "fp8_vram":
        return m.table_mem.index_select(0, flat.to(m.table_mem.device))
    if m.store_used == "fp8_ram":
        return m.table_mem.index_select(0, flat).to(device)
    return m.table.read_rows(flat).to(device)


def _join(m, src: torch.Tensor, tokens: int, stored_dtype: torch.dtype, backend) -> torch.Tensor:
    """All ranks' local stored rows (src: (tokens, heads_local * row_bytes) uint8) -> the complete stored rows
    (tokens * num_heads, row_words) of stored_dtype in head order: one all-gather (NCCL rank order), then the
    shard table's order (TR2). tp_delta and tp_delta_staged both join here, so they agree bit for bit"""
    h0, h1 = m.tp["heads"]
    hl = h1 - h0
    rb = src.shape[1] // hl
    active = m.tp["active"]
    dst = torch.empty((len(active) * tokens, hl * rb), dtype = torch.uint8, device = src.device)
    backend.all_gather(src, dst)
    chunks = reorder_rank_chunks(list(dst.view(len(active), tokens, hl, rb).unbind(0)), m.tp["table"], m.key, active)
    return torch.cat(chunks, dim = 1).reshape(tokens * m.num_heads, rb).view(stored_dtype)


def tp_delta(m, x: torch.Tensor, history: torch.Tensor, params: dict) -> torch.Tensor:
    from .hy_v4_engram import StagedRows
    bsz, seq = x.shape[:2]
    tokens = bsz * seq
    h0, h1 = m.tp["heads"]
    stored = local_stored(m, history, seq, x.device)
    rb = stored.shape[-1] * stored.element_size()
    src = stored.contiguous().view(torch.uint8).view(tokens, (h1 - h0) * rb)
    rows = _join(m, src, tokens, stored.dtype, params["backend"])
    own = ~torch.isin(history[:, m.ngram_size - 1:].to("cpu", torch.long), m.masked_ids)
    return m.delta(x, None, StagedRows(rows, own.to(x.device)))


# ---- TP decode step graph (hy_v4_step_graph_tp.py) ----

def row_spec(m) -> tuple[int, torch.dtype, bool]:
    """(row_words, row_dtype, on_device) of this rank's stored rows: on_device for a VRAM store (fp8_vram), whose
    rows are gathered on the device (stage_local_ids); else the host stages them (stage_local_host)"""
    if m.rowtab is not None:
        return m.rowtab.row_words, m.rowtab.row_dtype, False
    if m.table_mem is not None:
        return m.table_mem.shape[1], m.table_mem.dtype, m.table_mem.device.type == "cuda"
    return m.table.row_shape[0], m.table.dtype, False


def _own(m, history: torch.Tensor) -> torch.Tensor:
    return ~torch.isin(history[:, m.ngram_size - 1:], m.masked_ids)


def stage_local_host(m, history: torch.Tensor, rows_out: torch.Tensor, own_out: torch.Tensor):
    """Host side of a decode step for a host store (row table, fp8_ram, disk): history (bsz, ngram_size - 1 + seq)
    ids -> this rank's stored rows in output order into rows_out ((bsz * seq * heads_local, row_words), a view of
    the rank's pinned staging buffer) and the own-token mask into own_out ((bsz, seq) bool). The same rows
    local_stored returns (RowTable.gather_host is lookup() up to the stored rows, kept on the host)"""
    h0, h1 = m.tp["heads"]
    history = history.to("cpu", torch.long)
    seq = history.shape[1] - (m.ngram_size - 1)
    n = history.shape[0] * seq * (h1 - h0)
    if m.rowtab is not None:
        m.rowtab.gather_host(m._compress(history), n, lambda ids, pin: _resolve_local(m, ids, pin), rows_out)
    elif m.table_mem is not None:
        torch.index_select(m.table_mem, 0, _local_flat(m, history, seq), out = rows_out)
    else:
        rows_out.copy_(m.table.read_rows(_local_flat(m, history, seq)).view(rows_out.shape))
    own_out.copy_(_own(m, history))


def stage_local_ids(m, history: torch.Tensor, ids_out: torch.Tensor, own_out: torch.Tensor):
    """Host side of a decode step for a VRAM store (fp8_vram): the flat local row ids into ids_out ((n,) int64,
    pinned) and the own-token mask into own_out. The rows themselves never cross to the host: the rank gathers
    them from table_mem into its static device buffer after the upload (stage_local_vram)"""
    history = history.to("cpu", torch.long)
    seq = history.shape[1] - (m.ngram_size - 1)
    ids_out.copy_(_local_flat(m, history, seq))
    own_out.copy_(_own(m, history))


def stage_local_vram(m, ids_dev: torch.Tensor, rows_out: torch.Tensor):
    """Device side of stage_local_ids, eager, before the replay: the stored rows of ids_dev ((n,) int64 on the
    table's device) from table_mem into rows_out ((n, row_words), a view of the static device buffer)"""
    torch.index_select(m.table_mem, 0, ids_dev, out = rows_out)


def tp_delta_staged(m, x: torch.Tensor, staged: TPStagedRows, params: dict) -> torch.Tensor:
    """tp_delta on rows staged before the replay (TP step graph, params["engram_tp_staged"]): pure device work
    (all-gather, reorder, decode), no host value; bit-exact to tp_delta for the same ids"""
    from .hy_v4_engram import StagedRows
    bsz, seq = x.shape[:2]
    tokens = bsz * seq
    if staged.src.shape[0] != tokens or tuple(staged.own.shape) != (bsz, seq):
        raise TPPlanError(f"{m.key}: staged rows {tuple(staged.src.shape)} / own {tuple(staged.own.shape)} for "
                          f"{bsz} x {seq} tokens")
    rows = _join(m, staged.src, tokens, staged.stored_dtype, params["backend"])
    return m.delta(x, None, StagedRows(rows, staged.own))
