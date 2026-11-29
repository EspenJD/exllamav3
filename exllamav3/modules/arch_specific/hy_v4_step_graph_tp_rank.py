from __future__ import annotations
from contextlib import nullcontext
import torch
from ...model.model_tp_plan import TPPlanError, TP_TENSOR_PARAMS, TP_OBJECT_PARAMS, import_object
from .hy_v4_step_graph import _align, _rows_view
from .hy_v4_mla import HyV4MLA
from .hy_v4_engram import HyV4Engram
from .hy_v4_engram_tp import TPStagedRows, row_spec, stage_local_host, stage_local_ids, stage_local_vram

# P5 rank side (hy_v4_step_graph_tp.py holds the design and the main process's half): one decode step on this
# rank in the mode the main process chose for every rank (warm | capture | replay), its eager host staging, the
# capture (TR6: strict NCCL only) and the replay. Every function here runs in a TP worker, or inline in the main
# process for the output rank (PseudoParentConn).

STATE = "hy4_tp_step_graphs"    # local_context key of a rank's graphs
# The stock params mp_model_forward receives as device tensors (model_tp_fn.py; a CPU test checks the lists agree)
ARENA_CUDA_PARAMS = ("block_table", "cache_seqlens", "positions", "position_ids", "recurrent_slots",
                     "recurrent_slots_scan", "recurrent_slots_scan_in", "inv_freq", "input_ids")


def is_strict(backend) -> bool:
    return bool(getattr(backend, "strict", False)) and not getattr(backend, "fallbacks", None)


def assert_capturable(backend):
    """TR6: only a strict NCCL backend without fallbacks runs every collective as a capturable device collective"""
    if not is_strict(backend):
        raise TPPlanError(f"TP step graph: backend {type(backend).__name__} (strict {getattr(backend, 'strict', None)}, "
                          f"fallbacks {dict(getattr(backend, 'fallbacks', None) or {})}) is not strict NCCL; a native "
                          f"collective cannot be captured (TR6)")


def _fwd_barrier_off() -> bool:
    from ...model import model_tp_fn
    return model_tp_fn._no_fwd_barrier


def _cuda(d) -> bool:
    """A module device under TP is a CUDA ordinal (int); torch.device(int) is the default accelerator's, so ints
    are read as CUDA ordinals here, explicitly"""
    if d is None or isinstance(d, bool):
        return False
    if isinstance(d, int):
        return d >= 0
    return torch.device(d).type == "cuda"


def first_cuda(mods: list) -> int | None:
    return next((i for i, m in enumerate(mods) if _cuda(m.device)), None)


def _rank_state(lc: dict) -> dict:
    state = lc.get(STATE)
    if state is None:
        mods = lc["modules"]
        state = lc[STATE] = {
            "keys": {}, "pool": None, "stream": None, "a0": first_cuda(mods),
            "attn": [s for top in mods for s in top if isinstance(s, HyV4MLA)],
            "engram": [m for m in mods if isinstance(m, HyV4Engram) and getattr(m, "tp", None) is not None],
        }
    return state


def mp_tp_step_graph_drop(local_context: dict) -> int:
    """TP rank: drop every TP step graph of this rank (and its pool); -> the number of captured graphs dropped"""
    state = local_context.pop(STATE, None)
    if not state:
        return 0
    n = sum(1 for st in state["keys"].values() if st.get("graph") is not None)
    if n and torch.cuda.is_available():
        torch.cuda.synchronize(local_context["device"])     # no replay of a dropped graph still in flight
    state["keys"].clear()
    return n


def _unpack(lc: dict, params: dict, backend):
    """The params of a forward as mp_model_forward receives them (arena tensors, exported objects, backend)"""
    consumer = lc["inf_consumer"]
    for k in ARENA_CUDA_PARAMS:
        v = params.get(k)
        if v is not None:
            params[k] = consumer.recv(v, cuda = True)
    v = params.get("indexed_embeddings")
    if v is not None:
        from ...tokenizer.mm_embedding import recv_embeddings
        params["indexed_embeddings"] = recv_embeddings(consumer, v)
    for k in TP_TENSOR_PARAMS:
        v = params.get(k)
        if isinstance(v, dict) and "method" in v:
            params[k] = consumer.recv(v, cuda = False)
    for k in TP_OBJECT_PARAMS:
        v = params.get(k)
        if v is not None:
            params[k] = import_object(v, lc, params)
    params["backend"] = backend


def eng_layout(st: dict, engram: list, bsz: int, dev: torch.device):
    """Static Engram staging of one key on one rank: one host buffer (pinned on CUDA) and one device buffer of the
    same bytes, per Engram layer [stored rows | own mask] (a VRAM store: [row ids | own mask], its rows gathered
    into a buffer of their own on the device), 256-byte aligned; st["eng"][key] = TPStagedRows the graph reads"""
    lay, size = [], 0
    for m in engram:
        words, dtype, on_dev = row_spec(m)
        h0, h1 = m.tp["heads"]
        n = bsz * (h1 - h0)
        nbytes = n * 8 if on_dev else n * words * dtype.itemsize
        o_own = _align(size + nbytes)
        lay.append((m, size, n, words, dtype, on_dev, o_own))
        size = _align(o_own + bsz)
    if not lay:
        st["eng_ev"], st["eng_lay"], st["eng"] = None, [], {}
        return
    cuda = dev.type == "cuda"
    pin = st["eng_pin"] = torch.empty(size, dtype = torch.uint8, pin_memory = cuda)
    buf = st["eng_dev"] = torch.empty(size, dtype = torch.uint8, device = dev)
    st["eng_ev"], st["eng_lay"], st["eng"] = None, [], {}
    for m, o, n, words, dtype, on_dev, o_own in lay:
        rb = words * dtype.itemsize
        own_h = pin[o_own : o_own + bsz].view(torch.bool).view(bsz, 1)
        own_d = buf[o_own : o_own + bsz].view(torch.bool).view(bsz, 1)
        if on_dev:
            src = torch.empty((bsz, n // bsz * rb), dtype = torch.uint8, device = dev)
            st["eng_lay"].append((m, _rows_view(pin, o, n, 1, torch.int64).view(n), own_h,
                                  _rows_view(buf, o, n, 1, torch.int64).view(n), src.view(dtype).view(n, words)))
        else:
            src = buf[o : o + n * rb].view(bsz, n // bsz * rb)
            st["eng_lay"].append((m, _rows_view(pin, o, n, words, dtype), own_h, None, None))
        st["eng"][m.key] = TPStagedRows(src, own_d, dtype)


def eng_stage(st: dict, history: torch.Tensor | None):
    """Host side of one step: every layer's rows (or row ids) and own mask into the host buffer, ONE upload, then
    the VRAM stores' gathers on the device; the last upload from the pinned buffer is waited for first"""
    if not st["eng_lay"]:
        return
    if history is None:
        raise TPPlanError("TP step graph: Engram layers need params['engram_history'] (HyV4FlashModel.prepare_inputs)")
    if st["eng_ev"] is not None:
        st["eng_ev"].synchronize()
    for m, host, own_h, _, _ in st["eng_lay"]:
        (stage_local_ids if host.dim() == 1 else stage_local_host)(m, history, host, own_h)
    buf = st["eng_dev"]
    buf.copy_(st["eng_pin"], non_blocking = buf.is_cuda)
    for m, _, _, ids_d, rows_d in st["eng_lay"]:
        if ids_d is not None:
            stage_local_vram(m, ids_d, rows_d)
    if buf.is_cuda:
        if st["eng_ev"] is None:
            st["eng_ev"] = torch.cuda.Event()
        st["eng_ev"].record(torch.cuda.current_stream(buf.device))


def _stage(state: dict, st: dict, x: torch.Tensor, params: dict, host: list, bsz: int, W: int, dev) -> dict:
    """The step's eager host side on this rank (the same order on every rank); -> the params the graph runs on"""
    a0 = state["a0"]
    p = dict(params)
    p.pop("export_states", None)
    p["_mla_host_seqlens"] = list(host)
    p["_hy4_step_graph"] = True
    h = x
    for m in state["mods"][:a0]:
        h = m.forward(m.prepare_for_device(h, p), p)
    xin = state["mods"][a0].prepare_for_device(h, p)
    bt, sl, ring, rd = p["block_table"], p["cache_seqlens"], p.get("hy4_ring"), p.get("hy4_rope_delta")
    if "bt" not in st:
        st["x"] = torch.empty_like(xin)
        st["bt"] = torch.zeros((bsz, W), dtype = bt.dtype, device = dev)
        st["sl"] = torch.zeros((bsz,), dtype = sl.dtype, device = dev)
        if ring is not None:
            st["rbt"] = torch.zeros((bsz, ring.host()[0].shape[1]), dtype = torch.int32, device = dev)
            st["rwb"] = torch.zeros((bsz,), dtype = torch.int32, device = dev)
        if rd is not None:
            st["rq_pin"] = torch.zeros((3, bsz), dtype = torch.int32, pin_memory = dev.type == "cuda")
            st["rq"] = torch.zeros((3, bsz), dtype = torch.int32, device = dev)
            st["rqv"] = tuple(st["rq"][k] for k in range(3))        # fixed views (dev_cache keys by identity)
            st["rq_ev"] = None
        eng_layout(st, state["engram"], bsz, dev)
    st["x"].copy_(xin)
    eng_stage(st, p.get("engram_history"))
    p["engram_tp_staged"] = st["eng"]
    w = min(W, bt.shape[1])
    st["bt"].zero_()
    st["bt"][:, :w].copy_(bt[:, :w])
    st["sl"].copy_(sl)
    if ring is not None:
        # in-place shifts of every ring layer, eager, before the graph (1 step in 256 per sequence); then the
        # plan's tensors into the statics
        ring.apply_shifts()
        rbt, rwb = ring.host()
        st["rbt"].copy_(rbt)
        st["rwb"].copy_(rwb)
        p["hy4_ring"] = ring.with_statics({dev: (st["rbt"], st["rwb"])})
    if rd is not None:
        if tuple(rd.shape) != (bsz,) or rd.dtype != torch.int32 or rd.device.type != "cpu":
            raise TPPlanError(f"TP step graph: hy4_rope_delta {tuple(rd.shape)} {rd.dtype} {rd.device}, want ({bsz},) int32 host")
        ratio = next((m.index_ratio for m in state["attn"] if m.kind == "indexed"), 4)
        if st["rq_ev"] is not None:
            st["rq_ev"].synchronize()
        sl32, rq = torch.tensor(host, dtype = torch.int32), st["rq_pin"]
        rq[0].copy_(rd)
        torch.add(sl32, rd, out = rq[1])
        torch.add(sl32 // ratio * ratio, rd, out = rq[2])
        st["rq"].copy_(rq, non_blocking = dev.type == "cuda")
        if dev.type == "cuda":
            if st["rq_ev"] is None:
                st["rq_ev"] = torch.cuda.Event()
            st["rq_ev"].record(torch.cuda.current_stream(dev))
        p["hy4_rope_delta"], p["hy4_rope_pos"], p["hy4_rope_gpos"] = st["rqv"]
    p["block_table"], p["cache_seqlens"] = st["bt"], st["sl"]
    dc = p["dev_cache"] = dict(params.get("dev_cache") or {})
    for dk in (dev, str(dev), dev.index):       # modules name their device as torch.device, str or index
        for t in (st["bt"], st["sl"]) + (st["rqv"] if rd is not None else ()):
            dc[(id(t), dk)] = (t, t)
    return p


def _run(state: dict, x: torch.Tensor, p: dict):
    """The modules from the first CUDA one on, as mp_model_forward runs them"""
    y = x
    for m in state["mods"][state["a0"]:]:
        if m.caps.get("logits_output") and (num := p.get("last_tokens_only")):
            y = y[..., -num:, :].contiguous()
        y = m.forward(m.prepare_for_device(y, p), p)
    return y


def _capture(state: dict, st: dict, p: dict, dev, backend):
    assert_capturable(backend)
    if not _fwd_barrier_off():
        backend.fwd_barrier()                   # before the capture, never inside it
    from ...util.tensor import g_tensor_cache
    dc = p["dev_cache"]
    n_seeded = len(dc)
    if state["pool"] is None:
        state["pool"] = torch.cuda.graph_pool_handle()
    if state["stream"] is None:
        state["stream"] = torch.cuda.Stream(device = dev)
    s, g = state["stream"], torch.cuda.CUDAGraph()
    with torch.cuda.device(dev):
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.graph(g, pool = state["pool"], stream = s, capture_error_mode = "thread_local"):
            st["y"] = _run(state, st["x"], p)
        torch.cuda.current_stream(dev).wait_stream(s)
    if len(dc) != n_seeded:
        raise TPPlanError(f"TP step graph: {len(dc) - n_seeded} device copies recorded in the capture")
    # what the graph reads and nothing else references: params tensors, the g_tensor_cache scratch (Model.load of
    # any later model drops it)
    st["keep"] = [v for v in p.values() if isinstance(v, torch.Tensor) and v.is_cuda] + \
                 [v for _, v in g_tensor_cache.cache.values() if v.device == dev]
    st["export"] = p.get("export_states")
    st["snaps"] = [(m, m._snap) for m in state["attn"] if m.snap]
    st["graph"] = g


def _replay(st: dict, out: bool):
    """Replay; the exports (model.norm rows, DFly2 snapshots) are the graph's static tensors until the next step"""
    st["graph"].replay()
    for m, t in st["snaps"]:
        m._snap = t
    if not out:
        return None
    return st["y"].clone(), (list(st["export"]) if st["export"] is not None else None)


def _dev_ctx(dev: torch.device):
    return torch.cuda.device(dev) if dev.type == "cuda" and torch.cuda.is_available() else nullcontext()


def mp_tp_step_forward(local_context: dict, shared_input, params, meta: tuple):
    """TP rank: one decode step in the mode the main process chose for every rank. meta = (mode, key id, bsz, W,
    host seqlens, staged, key ids to drop). The output rank returns (logits, export_states), the others None"""
    mode, gid, bsz, W, host, staged, drop = meta
    state = _rank_state(local_context)
    state["mods"] = local_context["modules"]
    if drop:
        if torch.cuda.is_available() and any((state["keys"].get(k) or {}).get("graph") is not None for k in drop):
            torch.cuda.synchronize(local_context["device"])     # F1: no replay of a dropped graph still in flight
        for k in drop:
            state["keys"].pop(k, None)
        if not any(st.get("graph") is not None for st in state["keys"].values()):
            state["pool"] = None                                # F1 (PP2 finding 7): never capture into a dead pool
    out = local_context["device"] == local_context["output_device"]
    dev = torch.device("cuda", local_context["device"])
    st = state["keys"].get(gid)
    if mode == "replay" and (st is None or st.get("graph") is None):
        raise TPPlanError(f"TP step graph: replay of key {gid} on device {local_context['device']}, no graph for it")
    # The output rank runs inline in the main process, whose current CUDA device may be another card (e.g. card 0
    # while tp_output_device is 1): keep the rank's device current for staging, warm, capture and replay
    with _dev_ctx(dev):
        if staged:
            return _replay(st, out)             # the capture call staged this step
        backend = local_context["backend"]
        _unpack(local_context, params, backend)
        x = local_context["inf_consumer"].recv(shared_input)
        if st is None:
            st = state["keys"][gid] = {"graph": None}
        p = _stage(state, st, x, params, host, bsz, W, dev)
        if mode == "replay":
            return _replay(st, out)
        if mode == "capture":
            _capture(state, st, p, dev, backend)
            return None
        if mode != "warm":
            raise TPPlanError(f"TP step graph: unknown mode {mode!r}")
        if not _fwd_barrier_off():
            backend.fwd_barrier()
        y = _run(state, st["x"], p)
        backend.end_cpu_reduce_jobs()
        return (y, p.get("export_states")) if out else None
