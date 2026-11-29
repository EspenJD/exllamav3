from __future__ import annotations
import os
import torch
from ...model.model_tp_alloc import TPAllocation
from ...model.model_tp_plan import OUTPUT_PIN, TPPlanError, check_plan_matches
from ..linear import Linear
from ..mla_attn import MLAttention
from .hy_v4_tp_audit import fp16_reduce, fp16_reduce_rmsnorm, enable_tp_audit

# Hy4 attention under tensor parallel (docs/tp2-design.md sections 2 and 7). EXL3_HY4_TP_ATTN, read once:
#
# "heads" (default, TP2-B): every layer splits its query heads evenly over the ranks (sliding layers 64 ->
#   32 + 32, indexed layers 32 -> 16 + 16 on two ranks). Per rank, by head range [h0, h1):
#     column-parallel  q_b_proj (out h * qk_head_dim), linear_gate (out h * v_head_dim)
#     absorbed kv_b    w_uk_flat (D_c, H * nope) and w_uv_flat (D_c, H * v), columns h * nope / h * v
#     sinks            (H,) -> [h0, h1)
#     row-parallel     o_proj (in h * v_head_dim; a bias, if any, on the rank with h0 == 0 only)
#   Replicated: q_a / kv_a and their norms, post_proj_norm, the indexer (ix_q, ix_hw, ix_tk, ix_tk_norm and
#   its tensors: the indexer has its own 16 heads and selects for all query heads), the latent cache pages
#   (D_c + rope per token, no heads) and the sliding ring. Every rank computes the same q_a / kv_a rows, writes
#   the same cache rows and selects the same tokens (bit-identical inputs, deterministic kernels), so the
#   replicas stay equal; a replica that drifts shows in G1 and in the ring stash digest (hy_v4_ring_tp.py).
#   The layer output: each rank's o_proj gives a partial y over its heads (before post_proj_norm, which is
#   nonlinear); tp_finish all-reduces it in FP16 (hy_v4_tp_audit.fp16_reduce: clamp to +-65504, FP16 sum,
#   back to FP32, audited as "attn") and then runs post_proj_norm on the complete sum on every rank. Decode
#   step graphs (HyV4MLA._decode) capture up to the partial; the reduce and the norm run after the replay.
#   Split boundaries are multiples of 128 features (h * 256 or h * 192 here): EXL3 slices 16-row trellis
#   tiles inside 128-wide Hadamard blocks, so a later quantized attention splits at the same points.
#   No pins: every rank holds every layer, so layer 0 (the Engram id plane, read and written by the main
#   process through the output rank's copy) and the DFly2 target layers are on the output rank anyway.
#
# "whole" (the TP2-A arm): each layer runs whole on one rank (MLAttention's allocation: one channel of all
#   heads, max_devices 1). Layer 0 and the DFly2 target layers carry tp_pin "output" (hy_v4_flash.py). The
#   owner broadcasts the layer output (FP32 by default, EXL3_HY4_TP_BCAST_FP16=1 the FP16 arm); the other
#   ranks hold a stub (num_q_heads 0). Kept as the A/B and bisect arm of TP2-B; remove it after TP2-B passes
#   G1, G2 and G7 (tracking: work item hy4-flash-exl3, TP2).
#
# TR5 holds in both modes: no FP32 all-reduce on the Hy4 path (a broadcast is no reduction).

TP_ATTN = os.environ.get("EXL3_HY4_TP_ATTN") or "heads"
if TP_ATTN not in ("heads", "whole"):
    raise ValueError(f"EXL3_HY4_TP_ATTN={TP_ATTN!r}: heads or whole")
BCAST_FP16 = os.environ.get("EXL3_HY4_TP_BCAST_FP16", "0") == "1"
ALIGN = 128
_HY4_SUBS = ("gate_proj", "post_norm", "ix_q", "ix_hw", "ix_tk", "ix_tk_norm")
_IX = ("kv", "kg", "ape", "k_norm")
_IX_TENSORS = ("key_value_projection.weight", "key_gate_projection.weight", "intra_group_ape", "key_norm.weight")
# heads mode: the split Linears, (column-parallel?, head width kwarg)
_SPLIT = {"q_b_proj": (True, "qk"), "gate_proj": (True, "v_head_dim"), "o_proj": (False, "v_head_dim")}
_WHOLE_LINEARS = ("q_a_proj", "kv_a_proj_with_mqa", "ix_q", "ix_hw", "ix_tk")
_WHOLE_NORMS = ("q_a_layernorm", "kv_a_layernorm", "post_norm", "ix_tk_norm")


def _wire_dtype():
    return torch.half if BCAST_FP16 else torch.float


def owner_collect(m, y: torch.Tensor, params: dict) -> torch.Tensor:
    """whole: the owner's side, broadcast the layer output (FP32, or FP16 opt-in) to the other ranks"""
    if not BCAST_FP16:
        m.tp_collect(params["backend"], y.contiguous())
        return y
    h = y.clamp(-65504.0, 65504.0).half()
    m.tp_collect(params["backend"], h)
    return h.float()


def tp_finish(m, y: torch.Tensor, params: dict) -> torch.Tensor:
    """The layer output under TP. heads: y is this rank's partial (before post_proj_norm): FP16 all-reduce,
    then the norm on the sum. whole: y is the complete output; the owner broadcasts it"""
    if m.tp_heads is not None:
        return fp16_reduce_rmsnorm(m, y, params["backend"], m.post_norm, params, out_dtype = torch.float)
    return owner_collect(m, y, params)


def stub_forward(m, x: torch.Tensor, params: dict) -> torch.Tensor:
    """whole: a rank without the layer receives the owner's output into a buffer of the same shape"""
    # zeros: a warmup pass (TPBackendNull) broadcasts nothing, and the stream must stay finite
    y = torch.zeros((*x.shape[:-1], m.hidden_size), dtype = _wire_dtype(), device = x.device)
    if m.tp_reduce:
        m.tp_collect(params["backend"], y, False)
    return y.float()


def _sizes(m, key: str) -> int:
    return sum(m.config.stc.get_tensor_sizes(key))


def _heads_allocation(m) -> TPAllocation:
    lin = lambda n: s.storage_size() if isinstance(s := getattr(m, n, None), Linear) else 0
    norm = lambda n: _sizes(m, s.key) if (s := getattr(m, n, None)) is not None else 0
    split = sum(lin(n) for n in _SPLIT) + _sizes(m, f"{m.key}.{m.key_kv_b}") + \
        _sizes(m, f"{m.key}.learnable_sink_param")
    whole = sum(lin(n) for n in _WHOLE_LINEARS) + sum(norm(n) for n in _WHOLE_NORMS)
    if m.kind == "indexed":
        whole += sum(_sizes(m, f"{m.key}.compressed_indexer.{n}") for n in _IX_TENSORS)
    whole += sum(cl.storage_size() for cl in m.cache_layers) + sum(rl.storage_size() for rl in m.recurrent_layers)
    H, D_c, rope, v = m.num_q_heads, m.kv_lora_rank, m.qk_rope_head_dim, m.v_head_dim
    # per token: q (nope + pe), its absorbed latent, the latent output, the unfolded o rows and the gate, per
    # head; replicated: q_a / kv_a rows, the FP32 partial, its FP16 wire copy and the reduced FP32 sum
    per_head = (m.qk_head_dim + D_c + rope) * 2 + (D_c + v) * 2 + v * 2
    per_dev = (m.q_lora_rank + D_c + rope) * 2 + m.hidden_size * (4 + 2 + 4)
    per_dev += sum(cl.overhead_size() for cl in m.cache_layers)
    recons = max((s.recons_size() for n in _SPLIT if isinstance(s := getattr(m, n, None), Linear)), default = 0)
    return TPAllocation(
        key = m.key,
        channel_width = 1,
        channel_unit = "heads",
        storage_per_device = whole,
        storage_to_split = split,
        overhead_per_device = per_dev,
        overhead_to_split = H * per_head,
        recons_temp = recons,
        channels_to_split = H,
        limit_key = "attn",
        max_devices = None,
        even_split = True,
    )


def make_tp_allocation(m, options: dict):
    if TP_ATTN == "heads":
        return [_heads_allocation(m)]
    tpa = MLAttention.make_tp_allocation(m, options)
    extra = 0
    for n in _HY4_SUBS:
        s = getattr(m, n, None)
        if isinstance(s, Linear):
            extra += s.storage_size()
        elif s is not None:
            extra += _sizes(m, s.key)
    extra += _sizes(m, f"{m.key}.learnable_sink_param")
    if m.kind == "indexed":
        extra += sum(_sizes(m, f"{m.key}.compressed_indexer.{n}") for n in _IX_TENSORS)
    for rl in m.recurrent_layers:
        extra += rl.storage_size()
    tpa[0].storage_to_split += extra
    if m.tp_pin is not None:
        tpa[0].pin = m.tp_pin
    return tpa


def tp_export(m, plan, producer) -> dict:
    e = MLAttention.tp_export(m, plan, producer)

    def _export(child):
        return child.tp_export(plan, producer) if child is not None else None

    e["cls"] = type(m)
    e["hy4"] = {
        "mode": TP_ATTN,
        "kind": m.kind,
        "num_q_heads": m.num_q_heads,
        "rope_theta": m.rope_theta,
        "sliding_window": m.sliding_window,
        "index_ratio": m.index_ratio,
        "index_n_heads": m.hy_index_n_heads,
        "index_head_dim": m.hy_index_head_dim,
        "index_group_topk": m.index_group_topk,
        "index_candidate_topk": m.index_candidate_topk,
        "index_rope_theta": m.index_rope_theta,
        "out_dtype": m.final_out_dtype,
        "rope_dtype": m.rope_dtype,
        "ring": m.ring_mode,
        "ring_canary": m.ring_canary,
        "pin": m.tp_pin,
    }
    e["hy4_sub"] = {n: _export(getattr(m, n, None)) for n in _HY4_SUBS}
    e["sinks"] = producer.send(m.sinks)
    e["ix"] = {n: producer.send(m.ix[n]) for n in _IX} if m.kind == "indexed" else None
    e["recurrent_layers"] = [rl.tp_export(plan) for rl in m.recurrent_layers]
    return e


def head_split(H: int, first: int, last: int, world: int, key: str):
    """heads: the plan's head range is this rank's even share (TR2 checks the ranges against the table)"""
    if world < 2 or H % world or last - first != H // world or first % (H // world):
        raise TPPlanError(f"{key}: TP2-B splits the {H} heads evenly over {world} ranks, got [{first}, {last})")


def feature_range(first: int, last: int, width: int, key: str, name: str) -> tuple:
    a, b = first * width, last * width
    if a % ALIGN or b % ALIGN:
        raise TPPlanError(f"{key}.{name}: split [{a}, {b}) not on {ALIGN}-feature boundaries")
    return a, b


def _check_heads(local_context: dict, key: str, H: int, first: int, last: int):
    devices = local_context.get("active_devices") or []
    head_split(H, first, last, len(devices), key)
    full = local_context.get("plan")
    if full is not None:
        empty = [d for d in devices if full[d][key][1] <= full[d][key][0]]
        if empty:
            raise TPPlanError(f"{key}: TP2-B needs heads on every rank, devices {empty} hold none")


def tp_import(local_context: dict, exported: dict, plan: dict, **kwargs):
    kw = exported["kwargs"]
    hy = exported["hy4"]
    key = kw["key"]
    device = local_context["device"]
    out_dev = local_context["output_device"]
    consumer = local_context["consumer"]
    first, last, unit = plan[key]
    nq = last - first
    H = hy["num_q_heads"]
    heads = hy["mode"] == "heads"
    if unit != "heads":
        raise TPPlanError(f"{key}: attention plan unit {unit}, want heads")
    if heads:
        _check_heads(local_context, key, H, first, last)
        if kwargs.get("skip_reduction"):
            raise TPPlanError(f"{key}: TP2-B attention reduces itself (post_proj_norm needs the complete sum)")
    elif nq not in (0, H):
        raise TPPlanError(f"{key}: TP2-A runs each attention layer whole on one rank, plan {plan[key]}")
    table = local_context.get("shard_table")
    if table is not None:
        check_plan_matches(table, key, device, plan[key])
    if not heads and hy["pin"] == OUTPUT_PIN and bool(nq) != (device == out_dev):
        raise TPPlanError(f"{key}: pinned to the output rank (device {out_dev}), {nq} heads on device {device}")

    width = {"qk": kw["qk_nope_head_dim"] + kw["qk_rope_head_dim"], "v_head_dim": kw["v_head_dim"]}

    def _imp(name, e):
        if not (e and nq):
            return None
        if heads and name in _SPLIT:
            col, w = _SPLIT[name]
            a, b = feature_range(first, last, width[w], key, name)
            return e["cls"].tp_import_split(local_context, e, plan, (col, a, b))
        return e["cls"].tp_import(local_context, e, plan)

    subs = {n: _imp(n, exported.get(n)) for n in MLAttention._tp_submodules}
    subs.update({n: _imp(n, e) for n, e in exported["hy4_sub"].items()})
    module = exported["cls"](
        config = None,
        key = key,
        layer_idx = kw["layer_idx"],
        kind = hy["kind"],
        hidden_size = kw["hidden_size"],
        num_q_heads = nq,
        q_lora_rank = kw["q_lora_rank"],
        kv_lora_rank = kw["kv_lora_rank"],
        qk_nope_head_dim = kw["qk_nope_head_dim"],
        qk_rope_head_dim = kw["qk_rope_head_dim"],
        v_head_dim = kw["v_head_dim"],
        rope_theta = hy["rope_theta"],
        rms_norm_eps = kw["rms_norm_eps"],
        sliding_window = hy["sliding_window"],
        index_ratio = hy["index_ratio"],
        index_n_heads = hy["index_n_heads"],
        index_head_dim = hy["index_head_dim"],
        index_group_topk = hy["index_group_topk"],
        index_candidate_topk = hy["index_candidate_topk"],
        index_rope_theta = hy["index_rope_theta"],
        qmap = None,
        out_dtype = hy["out_dtype"],
        rope_dtype = hy["rope_dtype"],
        ring = hy["ring"],
        ring_canary = hy["ring_canary"],
        submodules = subs,
    )
    module.device = device
    module.sm_scale = kw["sm_scale"]
    module.tp_pin = None if heads else hy["pin"]
    if nq:
        # heads: w_uk_flat / w_uv_flat hold head h at columns h * nope / h * v (MLAttention.load_local)
        cols = {"w_uk_flat": kw["qk_nope_head_dim"], "w_uv_flat": kw["v_head_dim"]} if heads else {}
        for name in MLAttention._tp_tensors:
            t = exported.get(name)
            if t is None:
                setattr(module, name, None)
            elif name in cols:
                a, b = first * cols[name], last * cols[name]
                setattr(module, name, consumer.recv(t, cuda = True, slice_dim = 1, first = a, last = b))
            else:
                setattr(module, name, consumer.recv(t, cuda = True))
        s = exported["sinks"]
        if heads:
            if s["shape"][-1] != H:
                raise TPPlanError(f"{key}: sinks {s['shape']}, want {H} heads on the last dim")
            module.sinks = consumer.recv(s, cuda = True, slice_dim = len(s["shape"]) - 1, first = first, last = last)
        else:
            module.sinks = consumer.recv(s, cuda = True)
        if exported["ix"] is not None:
            module.ix = {n: consumer.recv(exported["ix"][n], cuda = True) for n in _IX}
        for cl in exported["cache_layers"]:
            cli = cl["cls"](None, module, **cl["args"])
            module.cache_layers.append(cli)
            module.tp_cache_lookup[cl["args"]["cache_id"]] = cli
            module.has_split_cache = True
        for rl in exported["recurrent_layers"]:
            rli = rl["cls"](module, **rl["args"])
            module.recurrent_layers.append(rli)
            module.tp_recurrent_lookup[rl["args"]["cache_id"]] = rli
    if not kwargs.get("skip_reduction"):
        module.tp_reduce = True
        module.tp_owner = module.tp_single_owner(local_context, key)
        if heads:
            if module.tp_owner is not None:
                raise TPPlanError(f"{key}: TP2-B heads on one rank only (owner {module.tp_owner})")
            module.tp_heads = (first, last)
            if os.environ.get("EXL3_HY4_TP_AUDIT", "0") != "0":
                enable_tp_audit(module)
        elif module.tp_owner is None:
            raise TPPlanError(f"{key}: no single owner rank (TP2-A)")
    module.load_local(device)
    torch.cuda.synchronize()
    return module
