from __future__ import annotations
import os
import weakref
from typing_extensions import override
import torch
import torch.nn.functional as F
from ...model.config import Config
from ...util.tensor import to2, get_for_device, g_tensor_cache
from .. import Linear, RMSNorm
from ..mla_attn import MLAttention, _host_seqlens
from ..attention_fn.mla_triton import mla_absorb, mla_unfold
from .hy_v4_attn import rope_inv_freq, rope_cos_sin, apply_rope, apply_partial_rope
from .hy_v4_mrope import P3, graph_min_slot, MRopeError, rope_cos_sin3
from . import hy_v4_fused as fz

# Hy4-flash attention, exllamav3-native path. Absorbed MLA over the latent (512) + shared rope
# key (64), as in MLAttention (whose weight layout, absorb/unfold kernels and cache machinery it
# reuses), plus what Hy4 adds: learned sinks, a sliding window (sliding layers), the compressed
# indexer (indexed layers), an element-wise sigmoid gate on the attention output, and
# post_proj_norm. Every layer kind runs as ONE DSA attention call with sinks:
#   sliding:  the last `sliding_window` positions (including self)
#   indexed:  all causal positions while the context is <= index_candidate_topk, else the
#             tokens of the group_topk - 1 best complete earlier groups + the causal part of
#             the own group (per query; for queries before group_topk * ratio this is again
#             every causal position)
# Parity baseline: HyV4Attention (hy_v4_attn.py), the transformers-exact torch path (gate N2).
# Cache: CacheLayer_HyV4_fp16 (hy_v4_cache.py). Group pooling and selection run in torch with
# FP32 scores (B2); fused scoring kernels and a sliding ring come later.
#
# 3D M-RoPE (vision, docs/vision-design.md 2.2, VM1-VM5): `pos` is always the physical slot (pages,
# window, causal mask, indexer groups); `rpos` is the rope position of a slot (_rope_pos, VM2):
# the chunk's 3-plane table rows (P3, a prefill chunk of an image prompt: params["hy4_rp3"]), else
# slot + delta per row (params["hy4_rope_delta"], decode / verify rows of a Generator with the
# vision component), else the slot itself (text, vision off: the ffd16460 path). Decode: rq / rg
# are the rope positions of the row and of its own group's first slot.

PAGE = 256
_SLAB = 256                                  # query rows per indexer scoring call
_SCORE_TILE = 32768                          # groups per scoring tile (fixed: one kernel compile)
_GRAPH = os.environ.get("EXL3_HY4_GRAPH", "1") != "0"   # decode step as a CUDA graph
# Decode works on the live part of the block table only (pages up to the longest row, rounded
# up to a power of two, at least _LIVE_MIN pages), not on its full reserved width: the indexed
# step scores every addressable group slot, so a wide reserve would cost time at short contexts.
# EXL3_HY4_LIVE_WIDTH=0: full width (A/B switch)
_LIVE = os.environ.get("EXL3_HY4_LIVE_WIDTH", "1") != "0"
_LIVE_MIN = 16
_BATCH_IX = (os.environ.get("EXL3_HY4_BATCH_IX") or "1") != "0"
# Decode step: q_a, kv_a, linear_gate and (indexed) token_key + head_weight projections read the
# same x; one ext.hgemv_small_multi launch runs them all, each output bit-exact to its own GEMV.
# EXL3_HY4_XGEMV=0: one GEMV per projection (A/B switch)
_XGEMV = os.environ.get("EXL3_HY4_XGEMV", "1") != "0"
# EXL3_HY4_QNORM=0: q_a_layernorm as its own launch before q_b (+ ix_q), not in their GEMV prologue
_QNORM = os.environ.get("EXL3_HY4_QNORM", "1") != "0"
# Query rows per attention pass. The base MLA/DSA Triton kernels (mla_absorb, mla_unfold,
# dsa_attn) address q (R, H, D_c + D_r) and the latent (H, R, D_c) with int32 offsets, which
# overflow above ~58k rows at 64 heads. A longer forward (a no-cache pass over a long sequence,
# a large max_chunk_size) projects K/V for all rows once and runs the queries in blocks of this
# size against the whole pool; shorter forwards keep the one-pass path.
_Q_BLOCK = 16384


def check_graph_rows(params: dict, cache_seqlens: torch.Tensor, ratio: int):
    """VM3: every decode / verify row without a table (Generator rows, params["hy4_last_mm_slot"] one
    last image slot per row, -1 for text) sits at or past graph_min_slot of its image, where slot +
    delta is its rope position and its own group's: else MRopeError (the job's admission check,
    HyV4FlashModel.mrope_positions, was bypassed). Once per forward"""
    lm = params.get("hy4_last_mm_slot")
    if lm is None or params.get("_hy4_rows_ok"):
        return
    host = _host_seqlens(params, cache_seqlens)
    if len(lm) != len(host):
        raise MRopeError(f"hy4_last_mm_slot: {len(lm)} rows for {len(host)} rows")
    for s, m in zip(host, lm):
        if s < graph_min_slot(m, ratio):
            raise MRopeError(f"decode slot {s}: below graph_min_slot {graph_min_slot(m, ratio)} of its last image "
                             f"slot {m} (its own group would rope from the table)")
    params["_hy4_rows_ok"] = True


class HyV4MLA(MLAttention):
    _cap_streams: dict = {}

    tp_audit_kind = "attn"                      # TP2-B: the head-split reduce is audited (hy_v4_tp_audit.py)

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        kind: str,
        hidden_size: int,
        num_q_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        sliding_window: int | None = None,
        index_ratio: int | None = None,
        index_n_heads: int | None = None,
        index_head_dim: int | None = None,
        index_group_topk: int | None = None,
        index_candidate_topk: int | None = None,
        index_rope_theta: float | None = None,
        qmap: str | None = "block.attn",
        out_dtype: torch.dtype = torch.float,
        select_hq_bits: int = 2,
        rope_dtype: torch.dtype = torch.bfloat16,
        ring: str = "0",
        ring_canary: bool = False,
        submodules: dict | None = None,         # tensor parallel: imported submodules (hy_v4_mla_tp.py)
    ):
        super().__init__(
            config = config, key = key, layer_idx = layer_idx, hidden_size = hidden_size,
            num_q_heads = num_q_heads, kv_lora_rank = kv_lora_rank,
            qk_nope_head_dim = qk_nope_head_dim, qk_rope_head_dim = qk_rope_head_dim,
            v_head_dim = v_head_dim, rope_settings = None, q_lora_rank = q_lora_rank,
            rms_norm_eps = rms_norm_eps, qmap = qmap, out_dtype = torch.float,
            select_hq_bits = select_hq_bits, submodules = submodules,
        )
        # "dfly": the DFly2 draft attention (hy_v4_dfly.py), indexed-layer math without the indexer
        assert kind in ("indexed", "sliding", "dfly")
        self.kind = kind
        self.final_out_dtype = out_dtype
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.index_ratio = index_ratio
        self.hy_index_n_heads = index_n_heads
        self.hy_index_head_dim = index_head_dim
        self.index_group_topk = index_group_topk
        self.index_candidate_topk = index_candidate_topk
        self.index_rope_theta = index_rope_theta
        self.rope_dtype = rope_dtype
        self.sinks = None
        self.inv_freq = None
        self.ix = {}
        self._graphs = {}
        self._xplan = False                     # small_m_gemv_multi plan; False = not built yet
        # DFly2 selection snapshot (HyV4FlashModel.dfly_hooks, default off): with snap set, every
        # decode step keeps the attention indices of its rows in _snap ((rows, 2048) int32; in a
        # captured graph the graph's own tensor, refreshed by each replay); None after a forward
        # that took another path
        self.snap = False
        self._snap = None
        self._qplan = False                     # the same for q_a_layernorm -> q_b (+ ix_q)
        # Tensor parallel (hy_v4_mla_tp.py). heads (TP2-B): tp_heads = this rank's head range; _output
        # then returns the partial before post_proj_norm and forward reduces it (tp_finish). whole
        # (TP2-A arm): tp_pin "output" places the layer on the output rank (layer 0: the Engram id
        # plane; the DFly2 target layers); a rank without the layer holds a stub (num_q_heads 0) that
        # only receives the owner's broadcast
        self.tp_pin = None
        self.tp_heads = None
        self.tp_audit_acc = None
        self.tp_recurrent_lookup = {}
        self.recurrent_layers = []
        if num_q_heads == 0:
            self.ring_mode = "0"
            self.ring_reads = False
            return
        # Sliding-window ring (hy_v4_ring.py, EXL3_HY4_RING; sliding layers only): "1" ring instead
        # of pages, "shadow" pages + ring schedule, "dual" pages + ring with ring reads. A ring layer
        # is a recurrent layer of the cache (one HyV4RingLayerState per cache)
        self.ring_mode = ring if kind == "sliding" else "0"
        if self.ring_mode not in ("0", "1", "shadow", "dual"):
            raise ValueError(f"Hy4 ring mode {ring}: 0, 1, shadow or dual")
        self.ring_canary = ring_canary
        self.ring_reads = self.ring_mode in ("1", "dual")
        if self.ring_mode != "0":
            from .hy_v4_ring import HyV4RingLayerState
            self.caps["recurrent_cache"] = True
            self.layer_state_cls = HyV4RingLayerState
            if self.ring_mode == "1":
                self.caps.pop("kv_cache", None)

        sub = (lambda name, factory: submodules[name]) if submodules is not None else (lambda name, factory: factory())
        qmap_in = qmap + ".input" if qmap is not None else None
        self.gate_proj = sub("gate_proj", lambda: Linear(
            config, f"{key}.linear_gate", hidden_size, num_q_heads * v_head_dim, qmap = qmap_in,
            out_dtype = torch.half, trim_padded_out = True, select_hq_bits = select_hq_bits))
        self.post_norm = sub("post_norm", lambda: RMSNorm(config, f"{key}.post_proj_norm", rms_norm_eps,
                                                          out_dtype = torch.float))
        self.register_submodule(self.gate_proj)
        self.register_submodule(self.post_norm)

        if kind == "indexed":
            c = f"{key}.compressed_indexer"
            # Router-like (selection noise is coherent across the context): unquantized
            self.ix_q = sub("ix_q", lambda: Linear(config, f"{c}.query_projection", q_lora_rank,
                            index_n_heads * index_head_dim, qmap = None, out_dtype = torch.half, pad_to = 1))
            self.ix_hw = sub("ix_hw", lambda: Linear(config, f"{c}.head_weight_projection", hidden_size,
                             index_n_heads, qmap = None, out_dtype = torch.float, pad_to = 1))
            self.ix_tk = sub("ix_tk", lambda: Linear(config, f"{c}.token_key_projection", hidden_size,
                             index_head_dim, qmap = None, out_dtype = torch.half, pad_to = 1))
            self.ix_tk_norm = sub("ix_tk_norm", lambda: RMSNorm(config, f"{c}.token_key_norm", rms_norm_eps,
                                                                out_dtype = torch.half))
            for m in (self.ix_q, self.ix_hw, self.ix_tk, self.ix_tk_norm):
                self.register_submodule(m)

    @override
    def load_local(self, device, **kwargs):
        super().load_local(device, **kwargs)
        if self.num_q_heads == 0:
            return
        for rl in self.recurrent_layers:
            rl.alloc(device)
        self.inv_freq = rope_inv_freq(self.rope_theta, self.qk_rope_head_dim, device)
        if getattr(self.config, "stc", None) is None:
            # TP rank (NullConfig): the sinks and the indexer tensors arrive with the import (hy_v4_mla_tp.py)
            if self.kind == "indexed":
                self.ix["inv_freq"] = rope_inv_freq(self.index_rope_theta, self.qk_rope_head_dim, device)
            return
        stc = self.config.stc
        get = lambda n, dt: stc.get_tensor(f"{self.key}.{n}", device, allow_bf16 = True, no_defer = True,
                                           arena = False).to(dt).contiguous()
        self.sinks = get("learnable_sink_param", torch.float32)
        if self.kind == "indexed":
            c = "compressed_indexer"
            self.ix = {
                "kv": get(f"{c}.key_value_projection.weight", torch.float32),
                "kg": get(f"{c}.key_gate_projection.weight", torch.float32),
                "ape": get(f"{c}.intra_group_ape", torch.float32),
                "k_norm": get(f"{c}.key_norm.weight", torch.float32),
                "inv_freq": rope_inv_freq(self.index_rope_theta, self.qk_rope_head_dim, device),
            }

    @override
    def _autosplit_layer(self, params):
        # arm "1": a ring layer has no pages (no kv_cache cap, so no cache.layers entry), and the
        # paged autosplit hooks have nothing to act on. Its ring tensors are allocated in load()
        # (the cache attaches them before), so the loader's per-device total still counts them
        if self.ring_mode == "1":
            return None
        return super()._autosplit_layer(params)

    @override
    def unload(self):
        super().unload()
        for rl in self.recurrent_layers:
            rl.free()
        self.sinks = None
        self.inv_freq = None
        self.ix = {}
        self._graphs = {}
        self._xplan = False
        self._qplan = False

    def _q_plan(self):
        """q_b (+ ix_q on indexed layers) with q_a_layernorm in the GEMV prologue, as one
        small_m_gemv_multi norm plan on the q_a output (None: not eligible, or no x plan)"""
        if self._qplan is False:
            from ..quant.fp16 import small_m_gemv_multi_norm_plan
            lins = [self.q_b_proj] + ([self.ix_q] if self.kind == "indexed" else [])
            ok = _QNORM and self._x_plan() is not None
            self._qplan = small_m_gemv_multi_norm_plan(self.q_a_layernorm, lins) if ok else None
        return self._qplan

    def _x_plan(self):
        """The decode step's projections of x as one small_m_gemv_multi plan (None: not eligible).
        Order: q_a, kv_a, linear_gate, then token_key and head_weights on indexed layers"""
        if self._xplan is False:
            from ..quant.fp16 import small_m_gemv_multi_plan
            lins = [self.q_a_proj, self.kv_a_proj_with_mqa, self.gate_proj]
            if self.kind == "indexed":
                lins += [self.ix_tk, self.ix_hw]
            self._xplan = small_m_gemv_multi_plan(lins) if _XGEMV and self.q_a_proj is not None else None
        return self._xplan

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.sinks is not None:
            t[f"{self.key}.learnable_sink_param"] = self.sinks.contiguous()
        if self.ix:
            c = f"{self.key}.compressed_indexer"
            t[f"{c}.key_value_projection.weight"] = self.ix["kv"].contiguous()
            t[f"{c}.key_gate_projection.weight"] = self.ix["kg"].contiguous()
            t[f"{c}.intra_group_ape"] = self.ix["ape"].contiguous()
            t[f"{c}.key_norm.weight"] = self.ix["k_norm"].contiguous()
        return t

    # ---- compressed indexer (torch, FP32 pooling and scoring) ----

    def _group_keys(self, members: torch.Tensor, start_pos: torch.Tensor) -> torch.Tensor:
        """members (g, ratio, d) token keys of complete groups, start_pos (g,) the rope positions
        of their first slots (P3 (3, g) for an image prompt) -> (g, d) pooled keys: FP32 gated
        pooling, RMS norm, key_norm, rounded to the token-key dtype like the reference, then
        roped at the group's first position."""
        grouped = members.float()
        values = F.linear(grouped, self.ix["kv"])
        gates = F.linear(grouped, self.ix["kg"]) + self.ix["ape"]
        pooled = (values * gates.softmax(dim = 1)).sum(dim = 1)
        pooled = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim = True) + self.norm_eps)
        pooled = (pooled * self.ix["k_norm"]).to(members.dtype)
        if fz.FUSED and not isinstance(start_pos, P3):
            # rope_cos_sin + apply_partial_rope (same FP32 formula) in one bit-exact kernel; 3-plane
            # start positions (VM4: a group of an image prompt) take the torch form below
            return fz.rope_tail(pooled, start_pos, self.ix["inv_freq"], self.rope_dtype, self.qk_rope_head_dim)
        c, s = rope_cos_sin(start_pos[None], self.ix["inv_freq"], self.rope_dtype)
        return apply_partial_rope(pooled[None, :, None, :], c, s, self.qk_rope_head_dim, 2)[0, :, 0]

    def _select(self, keys: torch.Tensor, x_b, q_resid_b, pos: torch.Tensor, p0: int,
                bt: torch.Tensor | None = None, rpos = None) -> torch.Tensor:
        """Compressed-indexer selection for one sequence's chunk. keys: the roped group keys,
        either contiguous (g, d) or the paged pooled plane (pages, epp, d) with this sequence's
        block-table row `bt`; x_b / q_resid_b (n, .) the chunk's rows at positions pos (n,),
        p0 = pos[0] on the host. -> (n, group_topk * ratio) int32 ascending token indices, -1
        padded: the best group_topk - 1 complete groups before the own group + the own group up
        to the query. Scores: Triton lightning-indexer kernel (sum_h w_h relu(q_h . k) * scale,
        FP32 out, causal bound = own group index) + exllamav3 top-k, tiled over the groups.
        rpos: the rows' rope positions ((n,) or P3 (3, n)); None = pos (text)"""
        from ..attention_fn.dsa_triton import dsa_indexer_scores
        from ...ext import exllamav3_ext as ext
        from ...util.tensor import g_tensor_cache
        r, nh, hd = self.index_ratio, self.hy_index_n_heads, self.hy_index_head_dim
        n, dev = pos.shape[0], pos.device
        q = self.ix_q.forward(q_resid_b[None], {})[0].view(n, nh, hd)
        qc, qs = rope_cos_sin((pos if rpos is None else rpos)[None], self.ix["inv_freq"], self.rope_dtype)
        q = apply_partial_rope(q[None], qc, qs, self.qk_rope_head_dim, 2)[0].contiguous()
        w = self.ix_hw.forward(x_b[None], {})[0].half().contiguous()
        paged = bt is not None
        epp = keys.shape[1] if paged else 0
        flat = keys.view(-1, hd) if paged else keys
        tile = max(epp, _SCORE_TILE // epp * epp) if paged else _SCORE_TILE
        s_stride = -(-tile // 128) * 128
        k_max = self.index_group_topk - 1
        rec = torch.full((n, k_max * r), -1, dtype = torch.int32, device = dev)
        off = torch.arange(r, dtype = torch.int32, device = dev)
        for r0 in range(0, n, _SLAB):
            r1 = min(r0 + _SLAB, n)
            rows = r1 - r0
            g_vis = (p0 + r1 - 1) // r                   # complete groups before the last row's own
            k_sel = min(k_max, g_vis)
            if k_sel <= 0:
                continue
            backing = g_tensor_cache.get(dev, (_SLAB * s_stride,), torch.float, "hy4_ix_scores")
            sc_buf = backing[: rows * s_stride].view(rows, s_stride)
            kp = -(-k_sel // 32) * 32

            def scores(t0, t1):
                if paged:
                    kt, btt = flat, bt[t0 // epp : -(-t1 // epp)]
                else:
                    kt, btt = flat[t0:t1], None
                return dsa_indexer_scores(q[r0:r1], w[r0:r1], kt, p0 + r0 - 1 - t0 * r, r, t1 - t0,
                                          scores = sc_buf, block_table = btt, epp = epp)

            if g_vis <= tile:
                gi = torch.empty((rows, kp), dtype = torch.int32, device = dev)
                ext.dsa_topk(scores(0, g_vis), gi, k_sel, None, 0)
                gi = gi[:, :k_sel]
            else:
                run_s = torch.full((rows, k_sel), -float("inf"), dtype = torch.float, device = dev)
                run_i = torch.full((rows, k_sel), -1, dtype = torch.int32, device = dev)
                for t0 in range(0, g_vis, tile):
                    t1 = min(t0 + tile, g_vis)
                    sc = scores(t0, t1)
                    k_t = min(k_sel, t1 - t0)
                    ti = torch.empty((rows, -(-k_t // 32) * 32), dtype = torch.int32, device = dev)
                    ext.dsa_topk(sc, ti, k_t, None, 0)
                    ts = sc.gather(1, ti.clamp_min(0).long()).masked_fill(ti < 0, -float("inf"))
                    ti = torch.where(ti >= 0, ti + t0, ti)
                    run_s, j = torch.cat((run_s, ts), dim = 1).topk(k_sel, dim = 1)
                    run_i = torch.cat((run_i, ti), dim = 1).gather(1, j)
                gi = torch.where(run_s > -float("inf"), run_i, -1)
            exp = (gi[:, :, None] * r + off).flatten(1)
            rec[r0:r1, : k_sel * r] = torch.where(gi.repeat_interleave(r, dim = 1) >= 0, exp, -1)
        own = (pos // r).to(torch.int32)
        mine = own[:, None] * r + off
        mine = torch.where(mine <= pos[:, None], mine, -1)
        idx = torch.cat((rec, mine), dim = 1)
        big = torch.iinfo(torch.int32).max
        idx = torch.sort(torch.where(idx >= 0, idx, big), dim = 1).values
        return torch.where(idx < big, idx, -1).contiguous()

    def _window(self, pos: torch.Tensor) -> torch.Tensor:
        """(n,) positions -> (n, W) int32 ascending indices p - W + 1 .. p, -1 below 0"""
        w = self.sliding_window
        idx = pos[:, None] - (w - 1) + torch.arange(w, device = pos.device)[None]
        return torch.where(idx >= 0, idx, -1).to(torch.int32).contiguous()

    def _update_groups(self, layer, block_table, host: list, n: int, params: dict | None = None):
        """Pool the groups this chunk completed (members read back from the token-key plane, so
        groups straddling chunks resolve) and append them to the pooled plane. Each key ropes at
        the rope position of its group's first slot (VM4: 3-plane for an image prompt, also for
        a group that started in the chunk before)."""
        r = self.index_ratio
        tkp = layer.k_idx
        epp = tkp.shape[1]
        flat = tkp.view(-1, tkp.shape[-1])
        for b in range(len(host)):
            first, last = host[b] // r, (host[b] + n) // r
            if last <= first:
                continue
            bt = block_table[b]
            tok = torch.arange(first * r, last * r, device = tkp.device)
            rows = bt[tok // epp].long() * epp + tok % epp
            members = flat[rows].view(last - first, r, -1)
            starts = torch.arange(first, last, device = tkp.device) * r
            keys = self._group_keys(members, self._rope_pos(starts, params, b) if params is not None else starts)
            layer.update_pool_direct(
                torch.tensor([first], dtype = torch.int32, device = tkp.device),
                bt[None], keys[None].contiguous(),
            )

    # ---- forward ----

    def _rope_pos(self, slots: torch.Tensor, params: dict, b: int | None = None):
        """VM2: rope positions of physical slots. slots: (bsz, ...) rows first (b None), or any
        shape of row b. -> P3 from the chunk's table rows (params["hy4_rp3"] (3, k) long for slots
        hy4_rp3_base .. + k - 1, one row), slots + delta (params["hy4_rope_delta"] (bsz,)), or the
        slots themselves (neither: text, vision off)"""
        rp3 = params.get("hy4_rp3")
        if rp3 is not None:
            t = get_for_device(params, "hy4_rp3", slots.device)
            return P3(t[:, slots.long() - params["hy4_rp3_base"]])
        d = get_for_device(params, "hy4_rope_delta", slots.device, None)
        if d is None:
            return slots
        d = d.long()
        if b is not None:
            return slots + d[b]
        return slots + d.view(-1, *([1] * (slots.dim() - 1)))

    def _rope_qk(self, q, k_pe, pos):
        """Interleaved rope on the trailing rope dims of q (R, H, nope+rope) and k_pe (b, n,
        rope) at rope positions pos (b, n) (P3 (3, b, n): image prompt). cos/sin rounded to BF16
        (the reference casts them to its activation dtype), math in FP32, result FP16."""
        bsz, n = pos.shape
        H, nope, rope = self.num_q_heads, self.qk_nope_head_dim, self.qk_rope_head_dim
        cos, sin = rope_cos_sin(pos, self.inv_freq, self.rope_dtype)
        q_pe = apply_rope(q[:, :, nope:].reshape(bsz, n, H, rope).transpose(1, 2), cos, sin, 1)
        q_pe = q_pe.transpose(1, 2).reshape(bsz * n, H, rope)
        k_pe = apply_rope(k_pe.reshape(bsz, 1, n, rope), cos, sin, 1).reshape(bsz, n, rope)
        return q_pe, k_pe

    def _project(self, x, params, pos):
        """-> packed absorbed queries (R, H, D_c + D_r), q_resid, normed latent (b, n, D_c) and
        roped rope key (b, n, D_r), all FP16. pos: rope positions (b, n) or P3"""
        H, nope, D_c = self.num_q_heads, self.qk_nope_head_dim, self.kv_lora_rank
        R = x.shape[0] * x.shape[1]
        q, q_resid = self.project_q(x, params, return_resid = True)
        q = q.view(R, H, self.qk_head_dim)
        ckv_kpe = self.kv_a_proj_with_mqa.forward(x, params)
        ckv = self.kv_a_layernorm.forward(ckv_kpe[..., :D_c].contiguous(), params, out_dtype = torch.half)
        q_pe, k_pe = self._rope_qk(q, ckv_kpe[..., D_c:], pos)
        q_lat = mla_absorb(q, self.w_uk_flat, H, nope)                      # (H, R, D_c)
        q_packed = torch.cat((q_lat.permute(1, 0, 2), q_pe), dim = -1).contiguous()
        return q_packed, q_resid, ckv, k_pe

    def _token_keys(self, x, params):
        return self.ix_tk_norm.forward(self.ix_tk.forward(x, params), params, out_dtype = torch.half)

    def _output(self, o_lat, x, params, gate = None):
        bsz, n, _ = x.shape
        o = mla_unfold(o_lat, self.w_uv_flat, self.v_head_dim).view(bsz, n, self.num_q_heads * self.v_head_dim)
        if gate is None:
            gate = self.gate_proj.forward(x, params)
        if fz.FUSED and gate.dtype == torch.half and o.dtype == torch.half and o.is_contiguous() and gate.is_contiguous():
            o = fz.gate_mul(o, gate)                                        # bit-exact, one kernel
        else:
            o = (o.float() * torch.sigmoid(gate.float())).half()
        y = self.o_proj.forward(o, params)
        if self.tp_heads is not None:
            return y                            # TP2-B: this rank's partial; tp_finish reduces, then norms
        return self.post_norm.forward(y, params, out_dtype = torch.float)

    def _kv_all(self, x, params, pos):
        """The K/V half of _project: normed latent (b, n, D_c) and roped rope key (b, n, D_r).
        pos: rope positions (b, n) or P3"""
        D_c, rope = self.kv_lora_rank, self.qk_rope_head_dim
        bsz, n = pos.shape
        ckv_kpe = self.kv_a_proj_with_mqa.forward(x, params)
        ckv = self.kv_a_layernorm.forward(ckv_kpe[..., :D_c].contiguous(), params, out_dtype = torch.half)
        cos, sin = rope_cos_sin(pos, self.inv_freq, self.rope_dtype)
        k_pe = apply_rope(ckv_kpe[..., D_c:].reshape(bsz, 1, n, rope), cos, sin, 1).reshape(bsz, n, rope)
        return ckv, k_pe

    def _q_block(self, xb, params, pb):
        """The query half of _project for one sequence's rows xb (1, m, hidden) at rope positions
        pb (m,) or P3 (3, m): packed absorbed queries (m, H, D_c + D_r) and q_resid (1, m, q_lora)"""
        H, nope, rope = self.num_q_heads, self.qk_nope_head_dim, self.qk_rope_head_dim
        m = xb.shape[1]
        q, q_resid = self.project_q(xb, params, return_resid = True)
        q = q.view(m, H, self.qk_head_dim)
        cos, sin = rope_cos_sin(pb[None], self.inv_freq, self.rope_dtype)
        q_pe = apply_rope(q[:, :, nope:].reshape(1, m, H, rope).transpose(1, 2), cos, sin, 1)
        q_pe = q_pe.transpose(1, 2).reshape(m, H, rope)
        q_lat = mla_absorb(q, self.w_uk_flat, H, nope)
        return torch.cat((q_lat.permute(1, 0, 2), q_pe), dim = -1).contiguous(), q_resid

    def _blocks(self, x, params, b, pos_b, attend, rpos_b = None):
        """Sequence b's queries in _Q_BLOCK row blocks: attend(qb, xb, q_resid, pb, a, rpb) ->
        latent output (H, m, D_c) of block rows a.. ; -> (1, n, hidden). pos_b: the rows' slots
        (window, selection bounds), rpos_b: their rope positions (VM5; None = pos_b)"""
        n = x.shape[1]
        ys = []
        for a in range(0, n, _Q_BLOCK):
            xb, pb = x[b : b + 1, a : a + _Q_BLOCK], pos_b[a : a + _Q_BLOCK]
            rpb = pb if rpos_b is None else rpos_b[a : a + _Q_BLOCK]
            qb, q_resid = self._q_block(xb, params, rpb)
            ys.append(self._output(attend(qb, xb, q_resid, pb, a, rpb), xb, params))
        return torch.cat(ys, dim = 1)

    def _attend_nocache(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """Prefill from position 0 without a cache: the chunk's own rows are the pool."""
        from ..attention_fn.dsa_triton import dsa_attn
        bsz, n, _ = x.shape
        r = self.index_ratio
        pos = torch.arange(n, device = x.device)
        rpos = self._rope_pos(pos, params, 0)
        if n > _Q_BLOCK:
            return self._nocache_blocked(x, params, pos, rpos)
        q_packed, q_resid, ckv, k_pe = self._project(x, params, rpos[None].expand(bsz, -1))
        sparse = self.kind == "indexed" and n > self.index_candidate_topk
        tk = self._token_keys(x, params) if sparse else None
        bt = torch.arange((n + PAGE - 1) // PAGE, dtype = torch.int32, device = x.device)[None]
        common = dict(sinks = self.sinks, scale = self.sm_scale, page_size = PAGE, out_latent = True)
        o_lat = []
        for b in range(bsz):
            qb = q_packed[b * n : (b + 1) * n]
            pc, pr = ckv[b].contiguous(), k_pe[b].contiguous()
            if self.kind == "sliding":
                idx = self._window(pos)
                o = dsa_attn(qb, pc, pr, bt, indices = idx, k_len = idx.shape[1], pool_len = n, **common)
            elif not sparse:
                o = dsa_attn(qb, pc, pr, bt, pool_len = n, q_pos0 = 0, compress_rate = 1, **common)
            else:
                g = n // r
                starts = torch.arange(g, device = x.device) * r
                keys = self._group_keys(tk[b, : g * r].view(g, r, -1), self._rope_pos(starts, params, b))
                idx = self._select(keys, x[b], q_resid[b], pos, 0, rpos = rpos)
                o = dsa_attn(qb, pc, pr, bt, indices = idx, k_len = idx.shape[1], pool_len = n, **common)
            o_lat.append(o)
        o_lat = torch.cat(o_lat, dim = 1) if bsz > 1 else o_lat[0]           # (H, R, D_c)
        return self._output(o_lat, x, params)

    def _nocache_blocked(self, x, params, pos, rpos):
        from ..attention_fn.dsa_triton import dsa_attn
        bsz, n, _ = x.shape
        r = self.index_ratio
        ckv, k_pe = self._kv_all(x, params, rpos[None].expand(bsz, -1))
        tk = self._token_keys(x, params) if self.kind == "indexed" else None
        bt = torch.arange((n + PAGE - 1) // PAGE, dtype = torch.int32, device = x.device)[None]
        common = dict(sinks = self.sinks, scale = self.sm_scale, page_size = PAGE, out_latent = True)
        ys = []
        for b in range(bsz):
            pc, pr = ckv[b].contiguous(), k_pe[b].contiguous()
            if tk is not None:
                g = n // r
                starts = torch.arange(g, device = x.device) * r
                keys = self._group_keys(tk[b, : g * r].view(g, r, -1), self._rope_pos(starts, params, b))

            def attend(qb, xb, q_resid, pb, a, rpb):
                idx = self._window(pb) if tk is None else self._select(keys, xb[0], q_resid[0], pb, a, rpos = rpb)
                return dsa_attn(qb, pc, pr, bt, indices = idx, k_len = idx.shape[1], pool_len = n, **common)
            ys.append(self._blocks(x, params, b, pos, attend, rpos))
        return torch.cat(ys, dim = 0)

    def _ring(self, params: dict, n: int):
        """(plan, ring layer state) of this pass for a layer that reads its ring, else None"""
        if not self.ring_reads:
            return None
        from .hy_v4_ring import plan_pass, need
        plan = params.get("hy4_ring")
        if plan is None and params.get("autosplit_measure"):
            # the loader's measuring forward calls the modules past prepare_inputs, with test states
            # at position 0: a dry plan, which moves no state
            plan = params["hy4_ring"] = plan_pass(params, n, n == 1, commit = False)
        need(plan is not None, f"layer {self.layer_idx}: a forward with a cache needs params['hy4_ring'] "
                               f"(HyV4FlashModel.prepare_inputs, one recurrent state per row)")
        return plan, plan.layer(self.layer_idx, params.get("layer_instance") or 0)

    def _attend_cached(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """Chunked prefill or decode against the paged cache: append the chunk's latent, rope key
        and (indexed) token keys, pool the groups it completes, then attend from the pages."""
        from ..attention_fn.dsa_triton import dsa_attn
        assert params.get("causal", True), "Hy4 attention is causal-only"
        cache = params["cache"]
        if self.has_split_cache:
            cache = self.tp_cache_lookup[cache]     # TP rank: params["cache"] is the cache's id
        ring = self._ring(params, x.shape[1])
        # arm "1": a ring layer has no pages
        layer = None if self.ring_mode == "1" else cache if not hasattr(cache, "layers") else \
            cache.layers[self.layer_idx, params.get("layer_instance") or 0]
        block_table = get_for_device(params, "block_table", self.device)
        cache_seqlens = get_for_device(params, "cache_seqlens", self.device)
        bsz, n, _ = x.shape
        if n == 1:
            return self._decode(x, layer, block_table, cache_seqlens, params, ring)
        if self.snap:
            self._snap = None
        if ring is not None:
            from .hy_v4_ring import ring_prefill
            return ring_prefill(self, x, params, layer, *ring, block_table, cache_seqlens, _Q_BLOCK)
        host = _host_seqlens(params, cache_seqlens)
        pos = torch.tensor(host, device = x.device)[:, None] + torch.arange(n, device = x.device)[None]
        rpos = self._rope_pos(pos, params)
        if n > _Q_BLOCK:
            ckv, k_pe = self._kv_all(x, params, rpos)
        else:
            q_packed, q_resid, ckv, k_pe = self._project(x, params, rpos)
        layer.update_kv_direct(cache_seqlens, block_table, ckv, k_pe, n)
        if self.kind == "indexed":
            layer.update_idx_direct(cache_seqlens, block_table, self._token_keys(x, params), n)
            self._update_groups(layer, block_table, host, n, params)
        ckv_c, kpe_c = layer.k, layer.v
        common = dict(sinks = self.sinks, scale = self.sm_scale, page_size = ckv_c.shape[1], out_latent = True)
        if n > _Q_BLOCK:
            # Long chunk: past the dense switch for every row (n > index_candidate_topk)
            ys = []
            for b in range(bsz):
                total, bt = host[b] + n, block_table[b : b + 1]

                def attend(qb, xb, q_resid, pb, a, rpb):
                    idx = self._window(pb) if self.kind == "sliding" else \
                        self._select(layer.k_pool, xb[0], q_resid[0], pb, host[b] + a, block_table[b], rpos = rpb)
                    return dsa_attn(qb, ckv_c, kpe_c, bt, indices = idx, k_len = idx.shape[1], pool_len = total, **common)
                ys.append(self._blocks(x, params, b, pos[b], attend, rpos[b]))
            return torch.cat(ys, dim = 0)
        o_lat = []
        for b in range(bsz):
            total = host[b] + n
            qb = q_packed[b * n : (b + 1) * n]
            bt = block_table[b : b + 1]
            if self.kind == "sliding":
                idx = self._window(pos[b])
                o = dsa_attn(qb, ckv_c, kpe_c, bt, indices = idx, k_len = idx.shape[1], pool_len = total, **common)
            elif total <= self.index_candidate_topk:
                o = dsa_attn(qb, ckv_c, kpe_c, bt, pool_len = total, q_pos0 = host[b], compress_rate = 1, **common)
            else:
                idx = self._select(layer.k_pool, x[b], q_resid[b], pos[b], host[b], block_table[b], rpos = rpos[b])
                o = dsa_attn(qb, ckv_c, kpe_c, bt, indices = idx, k_len = idx.shape[1], pool_len = total, **common)
            o_lat.append(o)
        o_lat = torch.cat(o_lat, dim = 1) if bsz > 1 else o_lat[0]
        return self._output(o_lat, x, params)

    # ---- decode (one token per sequence): device-driven, CUDA-graph capturable ----

    @staticmethod
    def _rope_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Interleaved rope, the reference formula (x * cos + rotate(x) * sin, FP32 math) on the
        pair view: x (..., d) FP16, cos/sin (..., d // 2) FP32 broadcastable -> FP16"""
        xf = x.float().unflatten(-1, (-1, 2))
        x0, x1 = xf[..., 0], xf[..., 1]
        return torch.stack((x0 * cos - x1 * sin, x1 * cos + x0 * sin), dim = -1).flatten(-2).to(x.dtype)

    def _cos_sin(self, pos, inv_freq: torch.Tensor):
        """pos (...) -> cos, sin (..., d // 2) FP32, rounded through rope_dtype like the reference.
        P3 (3, ...) positions: the 3-plane form (rope_cos_sin3, the same rounding)"""
        if isinstance(pos, P3):
            h = inv_freq.shape[-1]
            c, s_ = rope_cos_sin3(pos.t, inv_freq, self.rope_dtype)
            return c[..., :h].float(), s_[..., :h].float()
        f = pos.float()[..., None] * inv_freq
        return f.cos().to(self.rope_dtype).float(), f.sin().to(self.rope_dtype).float()

    def _decode_step(self, x: torch.Tensor, layer, bt: torch.Tensor, seqlens: torch.Tensor, ring = None,
                     rd: torch.Tensor | None = None, rq = None, rg = None) -> torch.Tensor:
        """x (bsz, 1, D) FP16; bt (bsz, W) int32 block table (padding entries must be valid page
        ids); seqlens (bsz,) int32 device = the new token's position. No host values, no
        data-dependent host branching, fixed shapes for a given (bsz, W): capturable. Dense vs
        sparse needs no branch (below candidate_topk the top-k takes every complete group), and
        the pooled key of the token's own group is rewritten every step, final once complete.
        ring (sliding layers on the ring): (ring layer state, rbt (bsz, pps), rwb (bsz,)) device
        int32; the row is written and read at seqlens - rwb through rbt (layer: pages of arm
        dual, written as today, else None); rope, absorb and gate use seqlens.
        Rope positions (3D M-RoPE, VM3 / VM6): rq / rg = the row's and its own group's first
        slot's rope positions, given (eager: (bsz,) or P3 (3, bsz) from an image prompt's table),
        else slot + rd (rd (bsz,) int32 device: the rows' deltas, static in a graph), else the
        slots (text, vision off)"""
        from ..attention_fn.dsa_triton import dsa_attn, dsa_indexer_scores, dsa_indexer_scores_multirow
        from ..attention_fn.mla_triton import mla_kv_append, mla_plane_append
        from ...ext import exllamav3_ext as ext
        bsz = x.shape[0]
        H, nope, rope, D_c = self.num_q_heads, self.qk_nope_head_dim, self.qk_rope_head_dim, self.kv_lora_rank
        pos = seqlens.long()
        if rq is None:
            rq = pos if rd is None else pos + rd.long()
        fused_rq = fz.FUSED and not isinstance(rq, P3)
        from ..quant.fp16 import small_m_gemv_multi
        xg = small_m_gemv_multi(x, self._x_plan())
        qg = None
        if xg is not None:
            # project_q's q_a -> q_a_layernorm -> q_b, with q_a from the joint GEMV; with a q plan
            # the norm runs in the prologue of q_b (+ ix_q), and q_resid is never materialized
            qg = small_m_gemv_multi(xg[0], self._q_plan())
            if qg is not None:
                q = qg[0]
            else:
                q_resid = self.q_a_layernorm.forward(xg[0], {}, out_dtype = torch.half)
                q = self.q_b_proj.forward(q_resid, {})
            ckv_kpe, gate = xg[1], xg[2]
        else:
            q, q_resid = self.project_q(x, {}, return_resid = True)
            ckv_kpe, gate = self.kv_a_proj_with_mqa.forward(x, {}), None
        q = q.view(bsz, H, self.qk_head_dim)
        q_lat = mla_absorb(q, self.w_uk_flat, H, nope)
        if fused_rq and q.dtype == torch.half and q_lat.dtype == torch.half:
            q_packed = fz.pack_q_lat_rope(q_lat, q, rq, self.inv_freq, self.rope_dtype, nope)
        elif fused_rq:
            q_pe = fz.rope_pairs(q[:, :, nope:], rq, self.inv_freq, self.rope_dtype)
            q_packed = torch.cat((q_lat.permute(1, 0, 2), q_pe), dim = -1).contiguous()
        else:
            c, s_ = self._cos_sin(rq, self.inv_freq)                        # (bsz, rope / 2)
            q_pe = self._rope_pairs(q[:, :, nope:], c[:, None], s_[:, None])
            q_packed = torch.cat((q_lat.permute(1, 0, 2), q_pe), dim = -1).contiguous()
        wpos = seqlens
        if ring is not None:
            rl, rbt, rwb = ring
            wpos = seqlens - rwb
        kvn = self.kv_a_layernorm
        can_fuse_kv = (
            fused_rq and fz.FUSED_NX
            and ckv_kpe.dtype == torch.half and ckv_kpe.is_contiguous()
            and ((ring is not None) ^ (layer is not None))
            and not getattr(kvn, "unweighted", True)
            and not getattr(kvn, "span_heads", False)
            and getattr(kvn, "groups", 1) == 1
            and getattr(kvn, "weight", None) is not None and kvn.weight.is_contiguous()
        )
        if can_fuse_kv:
            dst_k, dst_v, dst_bt, dst_pos = (rl.k, rl.v, rbt, wpos) if ring is not None else (layer.k, layer.v, bt, seqlens)
            if dst_k.dtype == torch.half and dst_v.dtype == torch.half:
                fz.kv_norm_rope_append(
                    ckv_kpe, kvn.weight, kvn.rms_norm_eps, kvn.constant_bias, kvn.constant_scale,
                    rq, self.inv_freq, self.rope_dtype, dst_k, dst_v, dst_bt, dst_pos, D_c, rope,
                )
            else:
                can_fuse_kv = False
        if not can_fuse_kv:
            ckv = self.kv_a_layernorm.forward(ckv_kpe[..., :D_c].contiguous(), {}, out_dtype = torch.half)
            if fused_rq:
                k_pe = fz.rope_pairs(ckv_kpe[:, 0, D_c:], rq, self.inv_freq, self.rope_dtype)
            else:
                c, s_ = self._cos_sin(rq, self.inv_freq)
                k_pe = self._rope_pairs(ckv_kpe[:, 0, D_c:], c, s_)
            if ring is not None:
                mla_kv_append(ckv.view(bsz, 1, D_c), k_pe.view(bsz, 1, rope), rl.k, rl.v, rbt, wpos)
            if layer is not None:
                mla_kv_append(ckv.view(bsz, 1, D_c), k_pe.view(bsz, 1, rope), layer.k, layer.v, bt, seqlens)
        if self.kind == "sliding":
            if fz.FUSED:
                idx = fz.window_idx(wpos, self.sliding_window)
            else:
                ar = torch.arange(self.sliding_window, device = x.device)
                idx = wpos.long()[:, None] - (self.sliding_window - 1) + ar[None]
                idx = torch.where(idx >= 0, idx, -1).to(torch.int32)
        else:
            r, nh, hd = self.index_ratio, self.hy_index_n_heads, self.hy_index_head_dim
            if xg is not None:
                tk = self.ix_tk_norm.forward(xg[3], {}, out_dtype = torch.half)
            else:
                tk = self._token_keys(x, {})
            mla_plane_append(tk.view(bsz, 1, hd), layer.k_idx, bt, seqlens)
            if fz.FUSED:
                members, own32, start = fz.own_group_members(layer.k_idx, bt, seqlens, r)
                if rg is None:
                    rg = start if rd is None else start + rd
                gk = self._group_keys(members, rg)                          # (bsz, hd) roped
            else:
                own = pos // r
                off = torch.arange(r, device = x.device)
                tok = own[:, None] * r + off                                # own group's tokens
                epp_t = layer.k_idx.shape[1]
                rows = bt.long().gather(1, tok // epp_t) * epp_t + tok % epp_t
                members = layer.k_idx.view(-1, hd)[rows]                    # (bsz, r, hd)
                if rg is None:
                    rg = own * r if rd is None else own * r + rd.long()
                gk = self._group_keys(members, rg)
                own32 = own.to(torch.int32)
            mla_plane_append(gk.view(bsz, 1, hd).contiguous(), layer.k_pool, bt, own32)
            # selection: scan every group slot the block table can address, mask >= own group
            qi = (qg[1] if qg is not None else self.ix_q.forward(q_resid, {})).view(bsz, nh, hd)
            if fused_rq:
                qi = fz.rope_tail(qi, rq, self.ix["inv_freq"], self.rope_dtype, rope)
            else:
                ci, si = self._cos_sin(rq, self.ix["inv_freq"])
                qi_pe = self._rope_pairs(qi[..., hd - rope :], ci[:, None], si[:, None])
                qi = torch.cat((qi[..., : hd - rope], qi_pe), dim = -1).contiguous()
            w = (xg[4] if xg is not None else self.ix_hw.forward(x, {})).view(bsz, nh).half().contiguous()
            epp = layer.k_pool.shape[1]
            g_cap = bt.shape[1] * epp
            s_stride = max(128, 1 << (g_cap - 1).bit_length())
            sc = torch.empty((bsz, s_stride), dtype = torch.float, device = x.device)
            plane = layer.k_pool.view(-1, hd)
            if _BATCH_IX:
                sc = dsa_indexer_scores_multirow(qi, w, plane, bt, seqlens, own32, r, g_cap, scores = sc, epp = epp)
            else:
                for b in range(bsz):
                    dsa_indexer_scores(qi[b : b + 1], w[b : b + 1], plane, 1 << 30, r, g_cap,
                                       scores = sc[b : b + 1], block_table = bt[b], epp = epp)
                sc = sc[:, :g_cap]
                if fz.FUSED:
                    fz.mask_groups(sc, seqlens, r)
                else:
                    gid = torch.arange(g_cap, device = x.device)
                    sc.masked_fill_(gid[None] >= own[:, None], -float("inf"))
            k_sel = self.index_group_topk - 1
            gi = torch.empty((bsz, -(-k_sel // 32) * 32), dtype = torch.int32, device = x.device)
            ext.dsa_topk(sc, gi, k_sel, None, 0)
            if fz.FUSED:
                # rank-based assembly, no sort (ext.dsa_topk emits distinct ids of finite
                # scores, all < own after the mask: the precondition of fz.group_idx)
                idx = fz.group_idx(gi, k_sel, seqlens, r)
            else:
                gi = gi[:, :k_sel].long()
                rec = torch.where(gi[:, :, None] >= 0, gi[:, :, None] * r + off, -1).flatten(1)
                mine = torch.where(tok <= pos[:, None], tok, -1)
                idx = torch.cat((rec, mine), dim = 1)
                big = torch.iinfo(torch.int32).max
                idx = torch.sort(torch.where(idx >= 0, idx, big), dim = 1).values
                idx = torch.where(idx < big, idx, -1).to(torch.int32)

        idx = idx.contiguous()
        if self.snap:
            self._snap = idx
        pk, pv, pbt = (rl.k, rl.v, rbt) if ring is not None else (layer.k, layer.v, bt)
        o_lat = dsa_attn(q_packed, pk, pv, pbt, sinks = self.sinks, indices = idx,
                         k_len = idx.shape[1], pool_len = pbt.shape[1] * pk.shape[1],
                         scale = self.sm_scale, page_size = pk.shape[1], out_latent = True)
        return self._output(o_lat, x, {}, gate)

    def _decode(self, x: torch.Tensor, layer, block_table: torch.Tensor, cache_seqlens: torch.Tensor,
                params: dict, ring = None) -> torch.Tensor:
        """Decode entry: cuts the block table to its live width (see _LIVE), pads it to a power
        of two (valid page 0 in the pad), then replays the captured graph for (cache layer, bsz, width), capturing it on first use
        after two eager warmup steps (Triton compiles, scratch allocations). EXL3_HY4_GRAPH=0:
        eager device step only.
        Graph rules (review R1): capture and replay run under the layer's device with a capture
        stream on that device (layers may sit on another GPU than the current one); the key
        holds every cache plane pointer and the entry checks the cache layer is the same live
        object; the graph keeps references to the g_tensor_cache scratch it captured (Model.load
        drops that cache); the cache layer drops its graphs when it frees its tensors; inside an
        outer capture the step runs eagerly into it.
        ring: (plan, ring layer state) of a ring layer: no live width (the ring block table is
        always pps pages); the plan's in-place shift runs here, eager, unless StepGraphs ran it;
        layer is None in arm "1" (no pages).
        3D M-RoPE (VM3 / VM6): a one-token chunk of an image prompt (params["hy4_rp3"]) runs
        eager with the rope positions of its slot and own group from the table; any other row
        ropes at slot + delta (params["hy4_rope_delta"]: a static copy in this layer's graph;
        under StepGraphs the positions themselves, "hy4_rope_pos" / "hy4_rope_gpos") and must sit
        at or past graph_min_slot(its last image slot) (else MRopeError: the admission check
        failed)"""
        bsz, W = block_table.shape
        dev = x.device
        rq = rg = rd = None
        if params.get("hy4_rp3") is not None:
            if torch.cuda.is_current_stream_capturing():
                raise MRopeError(f"layer {self.layer_idx}: an image prompt chunk inside a graph capture")
            sl = torch.tensor(_host_seqlens(params, cache_seqlens), device = dev)
            rq = self._rope_pos(sl, params)
            if self.kind == "indexed":
                rg = self._rope_pos(sl // self.index_ratio * self.index_ratio, params)
        else:
            check_graph_rows(params, cache_seqlens, self.index_ratio or 4)
            # (bsz,) int32 on this device. StepGraphs seeds static copies of the delta and of the rope
            # positions it computed once per step (row: sl + rd, own group: sl // r * r + rd; VM6)
            rd = get_for_device(params, "hy4_rope_delta", self.device, None)
            rq = get_for_device(params, "hy4_rope_pos", self.device, None)
            rg = get_for_device(params, "hy4_rope_gpos", self.device, None)
        bt, Wp, rt = None, 0, None
        if layer is not None:
            if _LIVE:
                # Pages that hold positions up to the new token; slots past them are never read
                # (window indices <= pos, group slots >= the own group are masked)
                live = -(-(max(_host_seqlens(params, cache_seqlens)) + 1) // layer.k.shape[1])
                Wp = 1 << max(max(live, _LIVE_MIN) - 1, 0).bit_length()
                block_table = block_table[:, :min(Wp, W)]
                W = block_table.shape[1]
            else:
                Wp = 1 << max(W - 1, 0).bit_length()
            bt = block_table.new_zeros((bsz, Wp)) if Wp != W else None
            if bt is not None:
                bt[:, :W] = block_table
            else:
                bt = block_table
        if ring is not None:
            from .hy_v4_ring import need
            plan, rl = ring
            need(plan.inplace and len(plan.rows) == bsz, f"decode path with a plan of {len(plan.rows)} rows, "
                                                         f"in place {plan.inplace}")
            if torch.cuda.is_current_stream_capturing():
                need(id(rl) in plan.moved, f"layer {self.layer_idx}: in-place shift not applied before the capture")
            else:
                plan.apply_shift(rl)
            rt = (rl,) + plan.dev(dev)
        with torch.cuda.device(dev):
            if not _GRAPH or params.get("_hy4_step_graph") or torch.cuda.is_current_stream_capturing() or isinstance(rq, P3):
                return self._decode_step(x, layer, bt.contiguous() if bt is not None else None,
                                         cache_seqlens.to(dev, torch.int32), rt,
                                         rd = rd.to(dev) if rd is not None else None, rq = rq, rg = rg)
            own = layer if layer is not None else rt[0]
            # a graph with the static delta (vision loaded) is another graph than one without
            key = (id(own), id(rt[0]) if rt else 0, bsz, Wp, rd is not None) + \
                  tuple(t.data_ptr() for t in own.get_tensors()) + \
                  (tuple(t.data_ptr() for t in rt[0].get_tensors()) if rt and own is not rt[0] else ())
            st = self._graphs.get(key)
            if st is not None and (st["layer"]() is not own or (rt and st["ring"]() is not rt[0])):
                del self._graphs[key]
                st = None
            if st is None:
                st = self._graphs[key] = {"warm": 0, "layer": weakref.ref(own), "x": torch.empty_like(x),
                                          "sl": torch.zeros((bsz,), dtype = torch.int32, device = dev)}
                if bt is not None:
                    st["bt"] = torch.zeros_like(bt)
                if rt:
                    st.update(ring = weakref.ref(rt[0]), rbt = torch.zeros_like(rt[1]), rwb = torch.zeros_like(rt[2]))
                if rd is not None:
                    st["rd"] = torch.zeros((bsz,), dtype = torch.int32, device = dev)
            st["x"].copy_(x)
            if bt is not None:
                st["bt"].copy_(bt)
            st["sl"].copy_(cache_seqlens)
            if rd is not None:
                st["rd"].copy_(rd)
            srt = None
            if rt:
                st["rbt"].copy_(rt[1])
                st["rwb"].copy_(rt[2])
                srt = (rt[0], st["rbt"], st["rwb"])
            # The graph's output buffer is overwritten by the next replay: hand out a copy
            if "graph" in st:
                st["graph"].replay()
                if self.snap:
                    self._snap = st["snap"]
                return st["y"].clone()
            if st["warm"] < 2:
                st["warm"] += 1
                return self._decode_step(st["x"], layer, st.get("bt"), st["sl"], srt, rd = st.get("rd"))
            # Capture records without executing; the replay right after runs this step
            g = torch.cuda.CUDAGraph()
            stream = self._get_cap_stream(dev)
            with torch.cuda.graph(g, stream = stream, capture_error_mode = "thread_local"):
                st["y"] = self._decode_step(st["x"], layer, st.get("bt"), st["sl"], srt, rd = st.get("rd"))
            st["graph"] = g
            st["snap"] = self._snap if self.snap else None
            st["keep"] = [v for _, v in g_tensor_cache.cache.values() if v.device == dev]
            g.replay()
            return st["y"].clone()

    @classmethod
    def _get_cap_stream(cls, dev: torch.device):
        dev = torch.device(dev)
        stream = cls._cap_streams.get(dev)
        if stream is None:
            from ...ext import exllamav3_ext as ext
            if hasattr(ext, "cuda_stream_create_nonpooled"):
                dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                raw = ext.cuda_stream_create_nonpooled(dev_idx)
                stream = torch.cuda.ExternalStream(raw, device = dev)
            else:
                stream = torch.cuda.Stream(device = dev)
            # Pre-warm cuBLAS outside any graph capture so the per-stream workspace lives in
            # the regular allocator rather than a graph private pool (Fable MUST 1).
            with torch.cuda.stream(stream):
                a = torch.zeros((16, 16), dtype = torch.half, device = dev)
                torch.mm(a, a)
            stream.synchronize()
            cls._cap_streams[dev] = stream
        return stream

    def drop_graphs(self, layer = None):
        """Forget the decode graphs of one cache layer or ring layer state (all with None), and dead entries"""
        def hit(st):
            refs = [st["layer"]] + ([st["ring"]] if "ring" in st else [])
            return any(r() is None or r() is layer for r in refs)
        for k in [k for k, st in self._graphs.items() if layer is None or hit(st)]:
            del self._graphs[k]

    @override
    def cache_layer_type(self, default, kwargs: dict):
        from ...cache import CacheLayer_fp16
        from .hy_v4_cache import CacheLayer_HyV4_fp16
        if issubclass(default, CacheLayer_fp16):
            return CacheLayer_HyV4_fp16, {}
        raise NotImplementedError(f"Hy4 attention: {default.__name__} not supported yet (fp16 cache only)")

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        if self.num_q_heads == 0:
            from .hy_v4_mla_tp import stub_forward
            return to2(stub_forward(self, x, params), out_dtype, self.final_out_dtype)
        x = x.half()
        if params.get("cache") is None:
            assert params.get("position", 0) == 0, "Hy4 attention without a cache starts at position 0"
            y = self._attend_nocache(x, params)
        else:
            y = self._attend_cached(x, params)
        if self.tp_reduce:
            from .hy_v4_mla_tp import tp_finish
            y = tp_finish(self, y, params)
        return to2(y, out_dtype, self.final_out_dtype)

    # ---- tensor parallel (TP2-B head split / TP2-A whole layer, hy_v4_mla_tp.py) ----

    @override
    def make_tp_allocation(self, options: dict):
        from .hy_v4_mla_tp import make_tp_allocation
        return make_tp_allocation(self, options)

    @override
    def tp_export(self, plan, producer):
        from .hy_v4_mla_tp import tp_export
        return tp_export(self, plan, producer)

    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        from .hy_v4_mla_tp import tp_import
        return tp_import(local_context, exported, plan, **kwargs)
