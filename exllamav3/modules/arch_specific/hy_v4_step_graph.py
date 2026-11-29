from __future__ import annotations
import os
import weakref
import torch
from ...util.tensor import g_tensor_cache
from .hy_v4_engram import HyV4Engram, StagedRows
from .hy_v4_mla import HyV4MLA, _LIVE_MIN, check_graph_rows
from .hy_v4_ring import PPS, MAX_INPLACE

# EXL3_HY4_STEP_GRAPH (default 1 since the whole-model gates_v2 PASS, 2026-11-18; 0 = off): a
# decode step (one token per job, with a cache) runs each device segment of the forward as ONE
# CUDA graph. Empty counts as unset.
STEP_GRAPH = (os.environ.get("EXL3_HY4_STEP_GRAPH") or "1") != "0"

# EXL3_HY4_ENGRAM_PACKED (default 1; 0 = per-layer stage_rows + copies, the A/B base): the stored
# Engram rows of every layer on a device go to the host in one pinned buffer and up in ONE copy
# per device; the decode to BF16 runs in the graph (HyV4Engram.delta with StagedRows). Bit-exact
# to stage_rows (per-row decode). Layers without a host row store (fp8_vram) keep stage_rows.
PACKED = (os.environ.get("EXL3_HY4_ENGRAM_PACKED") or "1") != "0"
_ALIGN = 256


def _align(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


def _rows_view(buf: torch.Tensor, offset: int, n: int, words: int, dtype: torch.dtype) -> torch.Tensor:
    """(n, words) of dtype at byte offset of a flat uint8 buffer (offset aligned)"""
    return buf[offset : offset + n * words * dtype.itemsize].view(dtype).view(n, words)

# Allow-list (review Fable 15:57, findings 1 + 8): a step is eligible only when every params key
# is one the Generator's decode step or Hy4 prepare_inputs sets. Any other key (warmup's
# "tp_warmup", which randomizes MoE routing, capture, export, TP, ...) runs eager: a new key
# costs speed, never correctness
# Tested row range (U9 1-8, U9E 9 and 16, bit-exact): decode rows per step, one per sequence, or
# K+1 per sequence for a VR verify (HyV4FlashModel.forward_ls). Above 8 the MoE takes the exl3_moe
# path, which reads expert counts back to the host past fused_rows (128 or 256): a capture would fail
_MAX_ROWS = 16
assert _MAX_ROWS == MAX_INPLACE, "ring in-place rows (hy_v4_ring.MAX_INPLACE) = decode rows per step"

_DECODE_KEYS = frozenset((
    "attn_mode", "block_table", "cache", "cache_seqlens", "recurrent_states", "indexed_embeddings",
    "positions", "recurrent_history", "pinned_staging", "dev_cache",          # Generator decode step
    "input_ids", "engram_history", "_mla_host_seqlens",                       # prepare_inputs / MLA
    "export_state_norm_keys", "export_states",                                # DFly2 verify exports
    "hy4_ring",                                                               # ring plan (hy_v4_ring.py)
    "hy4_rope_delta", "hy4_last_mm_slot", "_hy4_rows_ok",                     # 3D M-RoPE rows (VM6)
))
# prepare_flash_attn always sets these; no Hy4 module reads them (Hy4 attention takes positions
# from cache_seqlens). Allowed only while None: an override runs eager
_NONE_KEYS = frozenset(("position", "position_ids"))


class StepGraphs:
    """Decode step as CUDA graphs, one per device segment of fwd_modules (P5 prototype, 2026-11-18).

    Host side before replay (eager): the modules before the first CUDA module (CPU embedding),
    every Engram layer's stored rows + own-token mask into one pinned buffer per device and ONE
    upload into the static device buffer the graphs decode from (PACKED; stage_rows + copies for
    a store without host rows), block table and seqlens into static device tensors. Graph key: bsz, the live width of every Hy4 attention
    module (power-of-two pages, as HyV4MLA._decode bakes it) and the cache's tensors. Two eager
    steps per new key (Triton compile, scratch), then all segments of the key are captured in the
    same step, so tensors that params carry across a segment boundary come from the same capture.
    Inner graphs run eagerly into the capture (HyV4MLA checks for an active capture; the C++ graphs
    of the base launch as child graphs). One graph pool per device: replays never overlap and every
    output is copied out right after its replay.
    """

    def __init__(self, model):
        self.model = weakref.ref(model)
        self.graphs = {}
        self.pools = {}
        self.streams = {}
        self._segments = None
        self.disabled = None
        self._told = set()

    def clear(self):
        self.graphs.clear()
        self.pools.clear()
        self.streams.clear()
        self._segments = None
        self.disabled = None

    def segments(self):
        """(a, b, device) runs of fwd_modules on one CUDA device, after the CPU head of the list"""
        if self._segments is None:
            mods = self.model().fwd_modules
            a0 = next(i for i, (m, _, _) in enumerate(mods) if str(m.device).startswith("cuda"))
            # the embedding runs on the host side (a GPU embedding has untested host logic)
            assert a0 >= 1, "step graph: no CPU module before the first CUDA one"
            assert all(str(m.device).startswith("cuda") for m, _, _ in mods[a0:]), "step graph: CPU module after the first CUDA one"
            for m, _, _ in mods[a0:]:
                for sm in m:
                    assert sm.device is None or torch.device(sm.device) == torch.device(m.device), \
                        f"step graph: {sm.key} on {sm.device}, its module {m.key} on {m.device}"
            segs, a = [], a0
            for i in range(a0 + 1, len(mods) + 1):
                if i == len(mods) or mods[i][0].device != mods[a][0].device:
                    segs.append((a, i, torch.device(mods[a][0].device)))
                    a = i
            attn = [(sm, inst) for m, inst, _ in mods[a0:] for sm in m if isinstance(sm, HyV4MLA)]
            engram = [m for m, _, _ in mods[a0:] if isinstance(m, HyV4Engram)]
            self._segments = (a0, segs, attn, engram)
        return self._segments

    def eligible(self, x: torch.Tensor, params: dict) -> bool:
        # rows <= _MAX_ROWS (finding 4); CPU expert offload submits host work per step (finding 3)
        if not (STEP_GRAPH and not self.disabled and params.get("cache") is not None
                and x.dim() == 2 and x.shape[-1] == 1 and 1 <= x.shape[0] <= _MAX_ROWS
                and not params.get("recurrent_history")
                and not getattr(self.model().config, "moe_cpu_hosts", None)):
            return False
        try:
            self.segments()
        except AssertionError as e:
            # a layout the step graph does not handle: eager for this load, said once
            self.disabled = True
            print(f" -- Hy4 step graph: off for this load: {e}")
            return False
        extra = frozenset(k for k in params if not (k in _NONE_KEYS and params[k] is None)) - _DECODE_KEYS
        if extra and extra not in self._told:
            # once per key set: a decode step that runs eager for its params keys says so
            self._told.add(extra)
            print(f" -- Hy4 step graph: decode step runs eager for params keys {sorted(extra)}")
        return not extra

    def _key(self, bsz: int, host: list, cache, attn) -> tuple:
        ws = []
        for m, inst in attn:
            if m.ring_mode == "1":
                # a ring layer has no pages: its width is the ring's, fixed (window_beg is not in
                # the key, so a shift does not capture again)
                ws.append(0)
                continue
            layer = cache.layers[m.layer_idx, inst or 0]
            live = -(-(max(host) + 1) // layer.k.shape[1])
            ws.append(1 << max(max(live, _LIVE_MIN) - 1, 0).bit_length())
        ptrs = tuple(t.data_ptr() for layer in cache.layers.values() for t in layer.get_tensors())
        rl = cache.get_all_recurrent_layers().values()
        if rl:
            ptrs += tuple(t.data_ptr() for layer in rl for t in layer.get_tensors())
        return (bsz, tuple(ws), id(cache), ptrs)

    def _eng_layout(self, st, engram, bsz: int):
        """Static Engram staging of one graph key (PACKED): per device a pinned host buffer and a
        device buffer of the same bytes, [stored rows | own mask] per Engram layer on it (256-byte
        aligned); st["eng"][key] = StagedRows views of the device buffer, which the graphs read"""
        lay, size = {}, {}
        for m in engram:
            spec = m.staged_row_spec() if PACKED else None
            if spec is None:
                continue
            words, dtype = spec
            d = torch.device(m.device)
            n = bsz * m.num_heads
            o_rows = size.get(d, 0)
            o_own = _align(o_rows + n * words * dtype.itemsize)
            size[d] = _align(o_own + bsz)
            lay.setdefault(d, []).append((m, o_rows, n, words, dtype, o_own))
        st["eng_pin"] = {d: torch.empty(s, dtype = torch.uint8, pin_memory = True) for d, s in size.items()}
        st["eng_dev"] = {d: torch.empty(s, dtype = torch.uint8, device = d) for d, s in size.items()}
        st["eng_ev"] = {}
        st["eng_packed"] = set()
        st["eng_lay"] = {}
        for d, items in lay.items():
            buf, pin = st["eng_dev"][d], st["eng_pin"][d]
            st["eng_lay"][d] = []
            for m, o_rows, n, words, dtype, o_own in items:
                # the same views every step: host side (stage_host writes them), device side (the
                # graphs read them)
                st["eng_lay"][d].append((m, _rows_view(pin, o_rows, n, words, dtype),
                                         pin[o_own : o_own + bsz].view(torch.bool).view(bsz, 1)))
                st["eng"][m.key] = StagedRows(_rows_view(buf, o_rows, n, words, dtype),
                                              buf[o_own : o_own + bsz].view(torch.bool).view(bsz, 1))
                st["eng_packed"].add(m.key)

    def _run_segment(self, x, params, a, b):
        """fwd_modules[a:b] and, for the last segment, forward_ls's tail (deferred residual add)"""
        model = self.model()
        y = model.run_section(x, params, a, b, False)
        if b == len(model.fwd_modules):
            params.pop("resid_defer", None)
            pending = params.pop("resid_pending", None)
            if pending is not None:
                y += pending
        return y

    def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        model = self.model()
        a0, segs, attn, engram = self.segments()
        mods = model.fwd_modules
        cache = params["cache"]
        bsz = x.shape[0]
        sl_src, bt_src = params["cache_seqlens"], params["block_table"]
        ring = params.get("hy4_ring")
        host = sl_src.tolist() if sl_src.device.type == "cpu" else sl_src.cpu().tolist()
        params["_mla_host_seqlens"] = host
        # VM3 / VM6: replays run no Python per layer, so the rows' graph_min_slot check is here.
        # Rope delta (bsz,) int32 (rows of an image prompt): with it, once per step on the host,
        # the rows' rope positions sl + rd and their own groups' sl // r * r + rd, all three into
        # one static (3, bsz) tensor per device (one upload each, as the block table)
        rd_src = params.get("hy4_rope_delta")
        ratio = next((m.index_ratio for m, _ in attn if m.kind == "indexed"), 4)
        check_graph_rows(params, sl_src, ratio)
        # a graph that exports (DFly2 verify) is another graph than one that does not; one with
        # the static rope delta another than one without
        key = self._key(bsz, host, cache, attn) + (frozenset(params.get("export_state_norm_keys") or ()),
                                                   rd_src is not None)
        st = self.graphs.get(key)
        if st is not None and st["cache"]() is not cache:
            del self.graphs[key]
            st = None
        # host side: CPU modules, Engram rows, static inputs
        h = model.run_section(x, params, 0, a0, False)
        params.pop("resid_defer", None)
        if st is None:
            # drop the graphs of freed caches; with no graph left, the pools go too (a kept
            # handle with no live graph trips the allocator on the next capture) (finding 7)
            for k in [k for k, v in self.graphs.items() if v["cache"]() is None]:
                del self.graphs[k]
            if not self.graphs:
                self.pools.clear()
            W = max(key[1]) if key[1] else bt_src.shape[1]
            st = self.graphs[key] = {
                "warm": 0, "cache": weakref.ref(cache),
                "bt": {d: torch.zeros((bsz, W), dtype = bt_src.dtype, device = d) for _, _, d in segs},
                "sl": {d: torch.zeros((bsz,), dtype = sl_src.dtype, device = d) for _, _, d in segs},
                "x": [None] * len(segs), "y": [None] * len(segs), "graph": None,
                "eng": {}, "keep": [],
            }
            if ring is not None:
                # ring layers' block table and window_beg per row: static, refilled every step
                st["rbt"] = {d: torch.zeros((bsz, PPS), dtype = torch.int32, device = d) for _, _, d in segs}
                st["rwb"] = {d: torch.zeros((bsz,), dtype = torch.int32, device = d) for _, _, d in segs}
            if rd_src is not None:
                st["rq_pin"] = torch.zeros((3, bsz), dtype = torch.int32, pin_memory = True)
                st["rq"] = {d: torch.zeros((3, bsz), dtype = torch.int32, device = d) for _, _, d in segs}
                # fixed row views: get_for_device keys its cache by tensor identity
                st["rqv"] = {d: tuple(t[k] for k in range(3)) for d, t in st["rq"].items()}
        if "eng_lay" not in st:
            self._eng_layout(st, engram, bsz)
        history = params.get("engram_history")
        for d, items in st["eng_lay"].items():
            # one pinned buffer per device: its last upload must be done before it is rewritten
            ev = st["eng_ev"].get(d)
            if ev is not None:
                ev.synchronize()
            for m, rows_h, own_h in items:
                m.stage_host(history, 1, rows_h, own_h)
            st["eng_dev"][d].copy_(st["eng_pin"][d], non_blocking = True)
            if ev is None:
                ev = st["eng_ev"][d] = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(d))
        for m in engram:
            if m.key in st["eng_packed"]:
                continue
            e, own = m.stage_rows(history, 1, m.device)
            buf = st["eng"].get(m.key)
            if buf is None:
                buf = st["eng"][m.key] = (torch.empty_like(e), torch.empty(own.shape, dtype = torch.bool, device = m.device))
            buf[0].copy_(e)
            buf[1].copy_(own)
        W = st["bt"][segs[0][2]].shape[1]
        w = min(W, bt_src.shape[1])
        if rd_src is not None:
            assert rd_src.shape == (bsz,) and rd_src.dtype == torch.int32 and rd_src.device.type == "cpu", \
                f"step graph: hy4_rope_delta {tuple(rd_src.shape)} {rd_src.dtype} {rd_src.device}, want ({bsz},) int32 host"
            # the last uploads of the pinned buffer (one per device) must be done before it is rewritten
            for ev in st.get("rq_ev", {}).values():
                ev.synchronize()
            sl32 = torch.tensor(host, dtype = torch.int32)
            rq = st["rq_pin"]
            rq[0].copy_(rd_src)
            torch.add(sl32, rd_src, out = rq[1])
            torch.add(sl32 // ratio * ratio, rd_src, out = rq[2])
        for d in st["bt"]:
            st["bt"][d].zero_()
            st["bt"][d][:, :w].copy_(bt_src[:, :w])
            st["sl"][d].copy_(sl_src)
            if rd_src is not None:
                st["rq"][d].copy_(st["rq_pin"], non_blocking = True)
        if rd_src is not None:
            evs = st.setdefault("rq_ev", {})
            for d in st["rq"]:
                ev = evs.get(d)
                if ev is None:
                    ev = evs[d] = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(d))
        p = dict(params)
        if ring is not None:
            # host side, eager, before any segment runs: the in-place shifts of every ring layer
            # (1 step in 256 per sequence), then the plan's tensors into the statics
            ring.apply_shifts()
            rbt, rwb = ring.host()
            for d in st["rbt"]:
                st["rbt"][d].copy_(rbt)
                st["rwb"][d].copy_(rwb)
            p["hy4_ring"] = ring.with_statics({d: (st["rbt"][d], st["rwb"][d]) for d in st["rbt"]})
        # block table and seqlens: the static tensors, and their copy per device seeded where
        # get_for_device() looks (dev_cache, keyed by source identity and device)
        p["engram_staged"] = st["eng"]
        d0 = segs[0][2]
        p["block_table"], p["cache_seqlens"] = st["bt"][d0], st["sl"][d0]
        dc = p["dev_cache"] = dict(params.get("dev_cache") or {})
        for _, _, d in segs:
            # modules pass their device as torch.device, str or index: seed every form, so no
            # copy to another device is recorded inside a capture
            for dk in (d, str(d), d.index):
                dc[(id(st["bt"][d0]), dk)] = (st["bt"][d0], st["bt"][d])
                dc[(id(st["sl"][d0]), dk)] = (st["sl"][d0], st["sl"][d])
                if rd_src is not None:
                    for k in range(3):
                        dc[(id(st["rqv"][d0][k]), dk)] = (st["rqv"][d0][k], st["rqv"][d][k])
        if rd_src is not None:
            # HyV4MLA._decode reads all three: delta, rope position, own group's rope position
            p["hy4_rope_delta"], p["hy4_rope_pos"], p["hy4_rope_gpos"] = st["rqv"][d0]

        if st["graph"] is not None:
            y = None
            for i, (a, b, d) in enumerate(segs):
                xin = h if i == 0 else y
                st["x"][i].copy_(mods[a][0].prepare_for_device(xin, p))
                st["graph"][i].replay()
                y = st["y"][i]
            self._export(st, params)
            return y.clone()

        if st["warm"] < 2:
            st["warm"] += 1
            y = h
            for a, b, d in segs:
                y = self._run_segment(mods[a][0].prepare_for_device(y, p), p, a, b)
            if p.get("export_states") is not None:
                params["export_states"] = p["export_states"]
            return y

        # capture every segment of this key in this step, then replay them. A failed capture
        # turns step graphs off for this load, loudly, with no retry (finding 5)
        try:
            graphs = self._capture(st, h, p, segs, mods, dc)
        except Exception:
            del self.graphs[key]
            self.pools.clear()
            self.disabled = True
            print(" !! Hy4 step graph: capture failed, step graphs off until the next load")
            raise
        # exports of the capture: static tensors of the graphs, refreshed by every replay
        st["export"] = p.get("export_states")
        st["snaps"] = [(m, m._snap) for m, _ in attn if m.snap]
        y = None
        for i, (a, b, d) in enumerate(segs):
            if i:
                st["x"][i].copy_(mods[a][0].prepare_for_device(y, p))
            graphs[i].replay()
            y = st["y"][i]
        self._export(st, params)
        return y.clone()

    @staticmethod
    def _export(st, params):
        """After a replay: the caller's export_states (model.norm rows, when asked) and each
        snapshot layer's _snap are this key's static graph tensors (valid until the next forward)"""
        if st.get("export") is not None:
            params["export_states"] = list(st["export"])
        for m, t in st.get("snaps", ()):
            m._snap = t

    def _capture(self, st, h, p, segs, mods, dc):
        n_seeded = len(dc)
        graphs, y = [], h
        for i, (a, b, d) in enumerate(segs):
            st["x"][i] = mods[a][0].prepare_for_device(y, p).clone()
            pool = self.pools.get(d)
            if pool is None:
                pool = self.pools[d] = torch.cuda.graph_pool_handle()
            s = self.streams.get(d)
            if s is None:
                s = self.streams[d] = torch.cuda.Stream(device = d)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.device(d):
                s.wait_stream(torch.cuda.current_stream(d))
                with torch.cuda.graph(g, pool = pool, stream = s, capture_error_mode = "thread_local"):
                    st["y"][i] = self._run_segment(st["x"][i], p, a, b)
                torch.cuda.current_stream(d).wait_stream(s)
            graphs.append(g)
            y = st["y"][i]
        # a new dev_cache entry = a host or cross-device copy recorded in a capture, which a
        # replay would not refresh (finding 9)
        assert len(dc) == n_seeded, f"step graph: {len(dc) - n_seeded} device copies recorded in the capture"
        # what the graphs read and nothing else references: params tensors, and the
        # g_tensor_cache scratch, which Model.load of any later model drops (finding 2, as
        # HyV4MLA._decode)
        devs = {x.device for x in st["x"]}      # the real devices (a module device may lack an index)
        st["keep"] = [v for v in p.values() if isinstance(v, torch.Tensor) and v.is_cuda] + \
                     [v for _, v in g_tensor_cache.cache.values() if v.device in devs]
        st["graph"] = graphs
        return graphs
