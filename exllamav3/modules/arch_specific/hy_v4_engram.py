from __future__ import annotations
from typing_extensions import override
from typing import NamedTuple
import os
import numpy as np
import torch
import torch.nn.functional as F
from ..module import Module
from ..row_table import RowTable, PREFETCH_MIN_TOKENS
from ...model.config import Config
from ...ext import exllamav3_ext as ext
from ..hyperconnections import hc_flush
from .hy_v4_mrope import check_no_mm

# Hy4-flash Engram layer, torch reference. Reference: transformers models/hy_v4_flash
# HYV4FlashEngramLayer / HYV4FlashEngramEmbedding / build_ngram_tokens (c2ec850).
#
# Per token t: n-gram ids (t, t-1, t-2) padded with pad_id before the document start; ids at or
# past the lookup table map to the pad entry; compressed = lookup_table[ids]; mixed = compressed *
# odd multipliers (np default_rng(seed + 10007 * layer_id), layer_id 1-based); for n = 2..max:
# hash = XOR of the first n mixed ids, then mod each head's prime -> 16 hash heads. Rows (96-d)
# come from one flat table (head offsets). Rows -> hidden dtype -> FP8 E4M3 round trip per row ->
# RMSNorm(96) per head -> concat (1536) ->
#   main  = pre_gamma * rmsnorm_unweighted(value_proj(e))
#   key_h = norm_key[h](key_proj[h](e)); q_h = norm_query[h](stream_h)
#   g_h   = sigmoid(signed_sqrt(sum(key_h * q_h) / sqrt(D)))
#   out_h = g_h * main + per_hc_scale[h] * main
# The caller adds out to the streams; positions holding a masked id (Engram pad, image, video)
# get zero. Engram norms: the transformers reference builds nn.RMSNorm without eps, which leaves
# the default to torch (norm_eps = None reproduces it exactly); vLLM passes an explicit eps.
# norm_eps selects (None | float).
#
# Stores (store = ...):
#   bf16_disk  the checkpoint's BF16 table, rows read from disk (DiskTensorHandle.read_rows), then
#              the FP8 round trip as above (quant 3)
#   fp8_disk / fp8_ram / fp8_vram  the packed FP8 store from tools/engram_fp8_store.py:
#              {key}.multi_head_embedding.embedding.fp8_rows, uint8 (rows, head_dim + 2) = FP8 E4M3
#              codes + BF16 row scale. A row decodes to q = bf16(codes) * scale, which equals the
#              reference's straight-through round trip x + (q - x) on all 63.36 G table values (G6),
#              so this path skips the round trip. Rows are gathered from disk, from system RAM or
#              from VRAM (quants 2 and 1).
#   auto       resolved at load, first match wins:
#              1. EXL3_HY4_ENGRAM_STORE: one store for every Engram layer ("fp8_ram"), or per decoder
#                 layer ("L1=fp8_ram,L11=fp8_ram,L21=fp8_disk,L31=fp8_disk"; layers left out go on)
#              2. --ngram_ram / --ngram_lock (infer_params): fp8_ram
#              3. fp8_disk when the packed store is in the model directory, else bf16_disk
#   --ngram_lock (infer_params.ngram_lock) mlock()s every fp8_ram table (quant 2: two layers locked
#   in RAM, two read from NVMe through the page cache).
#
# Row path (bf16_disk, fp8_disk, fp8_ram): the base RowTable. Tokens map through lookup_table
# first; the Hy4 hash is then the base n-gram hash on the compressed ids (ngram_hash_cpu: product
# with the odd multipliers, XOR over the n-gram, mod each head's prime, plus the head offset; no
# eos segmentation, eos = -1 never matches), which also dedups to sorted unique rows. The unique
# rows are gathered with threaded preads (disk) or index_select (RAM) into pinned staging, decoded
# on the device and expanded by the inverse map. The model stages a chunk's rows on a worker
# thread before its first layers run (prefetch(), cap prefetch_ids). fp8_vram gathers on the
# device. ROWTABLE = False (EXL3_HY4_ENGRAM_ROWTABLE=0) keeps the plain per-row path for A/B.


STORES = ("bf16_disk", "fp8_disk", "fp8_ram", "fp8_vram")
ROWTABLE = os.environ.get("EXL3_HY4_ENGRAM_ROWTABLE", "1") != "0"     # A/B switch, read at load


class StagedRows(NamedTuple):
    """Stored rows staged for delta() by the decode step graph (stage_host() + one upload per
    device): the decode to compute dtype runs in delta(), inside the graph"""
    rows: torch.Tensor      # (bsz * seq * num_heads, row_words) stored rows in output order, device
    own: torch.Tensor       # (bsz, seq) bool own-token mask, device


def fp8_round_trip(x: torch.Tensor, ste_form: bool = True) -> torch.Tensor:
    """Per-row FP8 E4M3 round trip. The reference returns x + (q - x) (straight-through form);
    in BF16 that sum can differ from q by one ulp on rare small elements, so ste_form = True
    reproduces the reference bit for bit. A store that holds q (FP8 + row scale) cannot form it."""
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.abs().amax(dim = -1, keepdim = True).clamp(min = 1e-12) / info.max
    q = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return x + (q - x) if ste_form else q


def _rms(x: torch.Tensor, w: torch.Tensor | None, eps):
    # Same call as torch.nn.RMSNorm.forward, so eps None keeps torch's own default
    return F.rms_norm(x, (x.shape[-1],), w, eps)


class HyV4Engram(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,              # module index (unique per model; the native graph passes
                                     # -(i + 1) to stay clear of the decoder blocks)
        hidden_size: int,
        hc_mult: int,
        ngram_size: int,
        heads_per_ngram: int,
        head_dim: int,
        head_vocab_sizes: list[int],
        pad_id: int,
        seed: int,
        fp8_rows: bool = True,
        masked_ids: list[int] | None = None,
        norm_eps: float | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        hash_layer_id: int | None = None,  # 1-based decoder layer for the hash; None = layer_idx + 1
        store: str = "auto",
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.layer_idx = layer_idx
        self.hash_layer_id = hash_layer_id if hash_layer_id is not None else layer_idx + 1
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.ngram_size = ngram_size
        self.heads_per_ngram = heads_per_ngram
        self.head_dim = head_dim
        self.head_vocab_sizes = list(head_vocab_sizes)
        self.num_heads = len(head_vocab_sizes)
        assert self.num_heads == (ngram_size - 1) * heads_per_ngram
        self.pad_id = pad_id
        self.seed = seed
        self.fp8_rows = fp8_rows
        self.masked_ids = torch.tensor(masked_ids if masked_ids is not None else [pad_id], dtype = torch.long)
        self.norm_eps = norm_eps
        self.compute_dtype = compute_dtype
        self.offsets = torch.tensor([0] + self.head_vocab_sizes[:-1], dtype = torch.long).cumsum(0)
        self.moduli = torch.tensor(self.head_vocab_sizes, dtype = torch.long)
        assert store == "auto" or store in STORES, store
        self.store = store
        self.store_used = None       # resolved store after load
        self.table = None            # DiskTensorHandle of the BF16 rows or the packed FP8 rows
        self.table_mem = None        # packed FP8 rows held in RAM or VRAM
        self._locked = None          # mlock()ed ranges of table_mem (--ngram_lock)
        self.rowtab = None           # RowTable over the stored rows (row path, see above)
        self.lookup_table = None     # (vocab,) long, CPU
        self.multipliers = None      # (ngram_size,) long, CPU
        self.w = {}
        self.tp = None               # tensor parallel: {heads, rows, table, active} (hy_v4_engram_tp)
        # tp_export_unloaded: the TP loader exports without a CPU load; each rank opens its own rows
        self.caps.update({"prefetch_ids": True, "tp_export_unloaded": True})

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        k = self.key
        packed = stc.get_tensor_handle(f"{k}.multi_head_embedding.embedding.fp8_rows", optional = True)
        st = self._resolve_store(packed is not None)
        if st.startswith("fp8"):
            assert packed is not None, f"{k}: store {st} needs the packed FP8 store (tools/engram_fp8_store.py)"
            assert self.fp8_rows, "the FP8 store holds round-tripped rows; fp8_rows = False needs bf16_disk"
            # q equals the BF16 round trip only; another compute dtype rounds differently
            assert self.compute_dtype == torch.bfloat16, "FP8 store needs compute_dtype bfloat16"
            assert packed.dtype == torch.uint8 and packed.row_shape == [self.head_dim + 2]
            self.table = packed
            nbytes = packed.num_rows * packed.row_bytes
            if st != "fp8_vram" and ROWTABLE:
                lock = st == "fp8_ram" and \
                    bool(getattr(getattr(self.config, "infer_params", None), "ngram_lock", False))
                self.rowtab = RowTable.find(stc, f"{k}.multi_head_embedding.embedding", "fp8_rows")
                self.rowtab.open(stc, stream_from_disk = st == "fp8_disk", lock = lock,
                                 what = f"Engram table {k} held in RAM")
            elif st == "fp8_ram":
                from ...util.memory import check_host_memory, prepare_host_lock, lock_host_tensors
                what = f"Engram table {k} held in RAM"
                lock = bool(getattr(getattr(self.config, "infer_params", None), "ngram_lock", False))
                if lock:
                    prepare_host_lock(nbytes, f"Locking {k} in RAM")
                else:
                    check_host_memory(nbytes, what)
                self.table_mem = packed.read_range(0, packed.num_rows)
                if lock:
                    self._locked = lock_host_tensors([self.table_mem], f"Locking {k} in RAM")
            elif st == "fp8_vram":
                # Slices of ~256 MB, so the 16 GB table never sits in host RAM as a whole
                self.table_mem = torch.empty((packed.num_rows, self.head_dim + 2), dtype = torch.uint8, device = device)
                step = max(1, (256 << 20) // packed.row_bytes)
                for r in range(0, packed.num_rows, step):
                    e = min(packed.num_rows, r + step)
                    self.table_mem[r:e].copy_(packed.read_range(r, e))
        else:
            self.table = stc.get_tensor_handle(f"{k}.multi_head_embedding.embedding.weight")
            assert self.table.row_shape == [self.head_dim]
            if ROWTABLE:
                self.rowtab = RowTable.find(stc, f"{k}.multi_head_embedding.embedding", "weight")
                self.rowtab.open(stc, stream_from_disk = True, allow_bf16 = True)
        assert self.table.num_rows == sum(self.head_vocab_sizes)
        self.store_used = st
        self.lookup_table = stc.get_tensor(f"{k}.lookup_table", "cpu", no_defer = True, arena = False).long()
        self.multipliers = self.make_multipliers(self.lookup_table)
        dt = self.compute_dtype
        # allow_bf16: the loader would otherwise turn BF16 into FP16, which rounds tiny weights
        self.w = self.build_w(lambda n: stc.get_tensor(f"{k}.{n}", device, allow_bf16 = True, no_defer = True,
                                                       arena = False).to(dt).contiguous())

    def make_multipliers(self, lookup_table: torch.Tensor) -> torch.Tensor:
        """Multipliers drawn as the memory was built, bounded by the compressed vocabulary of the map"""
        compressed_vocab = int(lookup_table.max()) + 1
        half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab // 2)
        rng = np.random.default_rng(self.seed + 10007 * self.hash_layer_id)
        drawn = rng.integers(0, half_bound, size = self.ngram_size, dtype = np.int64)
        return torch.tensor((drawn * 2 + 1).tolist(), dtype = torch.long)

    def weight_names(self) -> list[str]:
        names = [f"lookup_per_head_norms.{h}.weight" for h in range(self.num_heads)]
        names += ["value_proj.weight", "value_proj.bias", "unified_pre_gamma"]
        for h in range(self.hc_mult):
            names += [f"key_projs.{h}.weight", f"key_projs.{h}.bias", f"norm_key.{h}.weight",
                      f"norm_query.{h}.weight", f"unified_per_hc_scales.{h}"]
        return names

    def build_w(self, get) -> dict:
        H = self.hc_mult
        return {
            "head_norm": torch.stack([get(f"lookup_per_head_norms.{h}.weight") for h in range(self.num_heads)]),
            "value_w": get("value_proj.weight"), "value_b": get("value_proj.bias"),
            "key_w": [get(f"key_projs.{h}.weight") for h in range(H)],
            "key_b": [get(f"key_projs.{h}.bias") for h in range(H)],
            "norm_key": [get(f"norm_key.{h}.weight") for h in range(H)],
            "norm_query": [get(f"norm_query.{h}.weight") for h in range(H)],
            "pre_gamma": get("unified_pre_gamma"),
            "hc_scale": [get(f"unified_per_hc_scales.{h}") for h in range(H)],
        }

    # ---- tensor parallel (8 + 8 heads, hy_v4_engram_tp.py) ----

    @override
    def make_tp_allocation(self, options: dict):
        from .hy_v4_engram_tp import make_tp_allocation
        return make_tp_allocation(self, options)

    @override
    def tp_export(self, plan, producer):
        from .hy_v4_engram_tp import tp_export
        return tp_export(self, plan, producer)

    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        from .hy_v4_engram_tp import tp_import
        return tp_import(local_context, exported, plan)

    def _resolve_store(self, has_packed: bool) -> str:
        if self.store != "auto":
            return self.store
        layer = self.hash_layer_id - 1
        env = os.environ.get("EXL3_HY4_ENGRAM_STORE", "").strip()
        if env:
            if "=" not in env:
                assert env in STORES, f"EXL3_HY4_ENGRAM_STORE: unknown store {env!r}"
                return env
            for item in env.split(","):
                name, _, st = item.strip().partition("=")
                assert name.startswith("L") and st in STORES, f"EXL3_HY4_ENGRAM_STORE: bad entry {item!r}"
                if int(name[1:]) == layer:
                    return st
        ip = getattr(self.config, "infer_params", None)
        if ip is not None and (not ip.ngram_stream_from_disk or ip.ngram_lock):
            return "fp8_ram"
        return "fp8_disk" if has_packed else "bf16_disk"

    @override
    def unload(self):
        super().unload()
        if self._locked:
            from ...util.memory import unlock_host_ranges
            unlock_host_ranges(self._locked)
            self._locked = None
        if self.rowtab is not None:
            self.rowtab.close()
            self.rowtab = None
        self.table = self.table_mem = self.lookup_table = self.multipliers = None
        self.store_used = None
        self.w = {}

    @override
    def optimizer_targets(self):
        return []

    # ---- hashing (CPU, int64) ----

    def ngram_tokens(self, history: torch.Tensor, seq: int) -> torch.Tensor:
        """history (bsz, ngram_size - 1 + seq) ids, pad-filled before the document start ->
        (bsz, seq, ngram_size): the token at each position and the ngram_size - 1 before it"""
        n = self.ngram_size
        cols = [history[:, n - 1 - o : n - 1 - o + seq] for o in range(n)]
        return torch.stack(cols, dim = -1)

    def hash_ids(self, ngram_tokens: torch.Tensor) -> torch.Tensor:
        """(bsz, seq, ngram_size) token ids -> (bsz, seq, num_heads) row ids in the flat table.
        MM placeholder ids (>= 1e9) raise (VM8): the model remaps them to <img_pad> first"""
        lt = self.lookup_table
        size = lt.shape[0]
        check_no_mm(ngram_tokens, f"{self.key} hash_ids")
        compressed = lt[ngram_tokens.clamp_max(size - 1)]
        compressed = torch.where(ngram_tokens < size, compressed, lt[self.pad_id])
        mixed = compressed * self.multipliers
        out = []
        for n in range(2, self.ngram_size + 1):
            mix = mixed[..., 0]
            for o in range(1, n):
                mix = torch.bitwise_xor(mix, mixed[..., o])
            s = (n - 2) * self.heads_per_ngram
            out.append(mix.unsqueeze(-1) % self.moduli[s : s + self.heads_per_ngram])
        return torch.cat(out, dim = -1) + self.offsets

    # ---- row path (RowTable) ----

    def _compress(self, history: torch.Tensor) -> torch.Tensor:
        """(bsz, ngram_size - 1 + seq) ids -> compressed ids (ids at or past the lookup table take
        the pad entry), contiguous int64 CPU. MM placeholder ids (>= 1e9) raise (VM8)"""
        lt = self.lookup_table
        size = lt.shape[0]
        history = history.to("cpu", torch.long)
        check_no_mm(history, f"{self.key} _compress")
        return torch.where(history < size, lt[history.clamp_max(size - 1)], lt[self.pad_id]).contiguous()

    def _resolve(self, hist_c: torch.Tensor, pin) -> tuple:
        U = ext.ngram_hash_cpu(hist_c, hist_c.shape[1] - (self.ngram_size - 1), self.multipliers,
                               self.offsets, self.moduli, self.heads_per_ngram, -1,
                               pin.uids, pin.inverse, pin.heads)
        return pin.uids[:U], False

    def _decode(self, stored: torch.Tensor, pin, U: int) -> torch.Tensor:
        if self.store_used == "bf16_disk":
            return stored.to(self.compute_dtype)
        D = self.head_dim
        q = stored[:, :D].contiguous().view(torch.float8_e4m3fn).to(torch.bfloat16) * \
            stored[:, D:].contiguous().view(torch.bfloat16)
        return q.to(self.compute_dtype)

    def prefetch(self, x: torch.Tensor, params: dict):
        """Called by the model before its first layers run: stage this forward's rows on a worker
        thread. The history is built as forward() builds it; a mismatch only costs time."""
        if self.rowtab is None or self.tp is not None:
            return
        history = params.get("engram_history")
        if history is None:
            ids = params.get("input_ids")
            if ids is None or ids.dim() != 2 or params.get("position", 0) != 0:
                return
            ids = ids.to("cpu", torch.long)
            history = torch.cat((ids.new_full((ids.shape[0], self.ngram_size - 1), self.pad_id), ids), dim = 1)
        n = history.shape[0] * (history.shape[1] - (self.ngram_size - 1))
        if n >= PREFETCH_MIN_TOKENS:
            self.rowtab.prefetch(self._compress(history), n * self.num_heads, self._resolve)

    # ---- forward ----

    def rows(self, row_ids: torch.Tensor, device) -> torch.Tensor:
        """(bsz, seq, heads) flat row ids -> (bsz, seq, heads, head_dim) in compute dtype"""
        flat = row_ids.reshape(-1)
        if self.store_used == "bf16_disk":
            r = self.table.read_rows(flat)
            return r.view(*row_ids.shape, self.head_dim).to(device = device, dtype = self.compute_dtype)
        if self.store_used == "fp8_disk":
            p = self.table.read_rows(flat)
        elif self.store_used == "fp8_ram":
            p = self.table_mem.index_select(0, flat.cpu())
        else:
            p = self.table_mem.index_select(0, flat.to(self.table_mem.device))
        p = p.to(device)
        D = self.head_dim
        q = p[:, :D].contiguous().view(torch.float8_e4m3fn).to(torch.bfloat16) * \
            p[:, D:].contiguous().view(torch.bfloat16)
        return q.view(*row_ids.shape, D).to(self.compute_dtype)

    def stage_rows(self, history: torch.Tensor, seq: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Host side of delta(): history (bsz, ngram_size - 1 + seq) ids -> the rows (bsz, seq,
        num_heads, head_dim) on device and the own-token mask (bsz, seq) on the CPU. The decode
        step graph (hy_v4_step_graph.py) runs this before replay into static buffers."""
        history = history.cpu().long()
        bsz = history.shape[0]
        if self.rowtab is not None:
            e = self.rowtab.lookup(self._compress(history), bsz * seq * self.num_heads, self._resolve,
                                   self._decode, device)
            e = e.view(bsz, seq, self.num_heads, self.head_dim)
        else:
            e = self.rows(self.hash_ids(self.ngram_tokens(history, seq)), device)
        own = ~torch.isin(history[:, self.ngram_size - 1:], self.masked_ids)
        return e, own

    def staged_row_spec(self) -> tuple[int, torch.dtype] | None:
        """(row_words, row_dtype) of the stored rows stage_host() writes, or None when this store
        stages through stage_rows() only (fp8_vram, ROWTABLE off)"""
        if self.rowtab is None:
            return None
        return self.rowtab.row_words, self.rowtab.row_dtype

    def stage_host(self, history: torch.Tensor, seq: int, rows_out: torch.Tensor, own_out: torch.Tensor):
        """Host half of stage_rows(): history (bsz, ngram_size - 1 + seq) ids -> the stored rows of
        the bsz * seq * num_heads lookups in output order into rows_out ((n, row_words) of the
        store's dtype, pinned) and the own-token mask into own_out ((bsz, seq) bool). delta() with
        StagedRows of the uploaded buffers decodes them to what stage_rows() returns, bit for bit
        (the decode is per row, so decoding the n rows equals decoding the unique rows, then
        expanding them)"""
        history = history.cpu().long()
        bsz = history.shape[0]
        self.rowtab.gather_host(self._compress(history), bsz * seq * self.num_heads, self._resolve, rows_out)
        own_out.copy_(~torch.isin(history[:, self.ngram_size - 1:], self.masked_ids))

    def delta(self, streams: torch.Tensor, history: torch.Tensor | None,
              staged: tuple[torch.Tensor, torch.Tensor] | StagedRows | None = None) -> torch.Tensor:
        """streams (bsz, seq, H, D); history (bsz, ngram_size - 1 + seq) ids -> (bsz, seq, H, D).
        staged: (rows, own mask) from stage_rows(), or StagedRows (stored rows, decoded here),
        already on the streams' device (step graph)"""
        bsz, seq, H, D = streams.shape
        dt = self.compute_dtype
        if staged is None:
            e, own = self.stage_rows(history, seq, streams.device)
            own = own.to(streams.device)
        elif isinstance(staged, StagedRows):
            e = self._decode(staged.rows, None, staged.rows.shape[0])
            own = staged.own
        else:
            e, own = staged
        e = e.view(bsz, seq, self.num_heads, self.head_dim)
        if self.fp8_rows and self.store_used == "bf16_disk":
            e = fp8_round_trip(e)
        e = torch.stack([_rms(e[..., h, :], self.w["head_norm"][h], self.norm_eps) for h in range(self.num_heads)], dim = -2)
        e = e.flatten(-2)
        main = self.w["pre_gamma"] * _rms(F.linear(e, self.w["value_w"], self.w["value_b"]), None, self.norm_eps)
        hs = streams.to(dt)
        out = []
        for h in range(H):
            key = _rms(F.linear(e, self.w["key_w"][h], self.w["key_b"][h]), self.w["norm_key"][h], self.norm_eps)
            q = _rms(hs[:, :, h], self.w["norm_query"][h], self.norm_eps)
            g = (key * q).sum(dim = -1) * D ** -0.5
            g = torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign())
            out.append(g.unsqueeze(-1) * main + self.w["hc_scale"][h] * main)
        out = torch.stack(out, dim = 2)
        return out.masked_fill(~own[:, :, None, None], 0.0)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        """streams + engram delta. params["engram_history"] (bsz, ngram_size - 1 + seq), when the
        model provides it (cached path: the previous ids come from the cache's id plane, see
        CacheLayer_HyV4_fp16), else the stateless form from position 0 (pad-filled history)."""
        hc_flush(params)
        staged = params.get("engram_staged")
        if staged is not None and self.key in staged:
            return x + self.delta(x, None, staged[self.key]).to(x.dtype)
        staged = params.get("engram_tp_staged")
        if staged is not None and self.key in staged:
            # TP decode step graph (hy_v4_step_graph_tp.py): this rank's rows staged before the replay
            from .hy_v4_engram_tp import tp_delta_staged
            return x + tp_delta_staged(self, x, staged[self.key], params).to(x.dtype)
        history = params.get("engram_history")
        if history is None:
            assert params.get("position", 0) == 0, "HyV4Engram without engram_history runs from position 0"
            ids = params["input_ids"]
            pad = ids.new_full((ids.shape[0], self.ngram_size - 1), self.pad_id)
            history = torch.cat((pad, ids), dim = 1)
        assert history.shape[1] == self.ngram_size - 1 + x.shape[1]
        if self.tp is not None:
            from .hy_v4_engram_tp import tp_delta
            return x + tp_delta(self, x, history, params).to(x.dtype)
        d = self.delta(x, history)
        return x + d.to(x.dtype)
