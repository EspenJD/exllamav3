from __future__ import annotations
import os
import weakref
import torch
from multiprocessing.reduction import ForkingPickler
from ...model.model_tp_plan import TPPlanError
from .hy_v4_step_graph import _MAX_ROWS, _DECODE_KEYS, _NONE_KEYS
from .hy_v4_mla import HyV4MLA, _LIVE, _LIVE_MIN, check_graph_rows
from .hy_v4_step_graph_tp_rank import (is_strict, first_cuda, _cuda, mp_tp_step_forward,
                                       mp_tp_step_graph_drop)


# P5: the TP2 decode step as ONE CUDA graph per rank and graph key (docs/tp2-design.md 1(c), 6.2, TR6, TR7).
#
# The whole step on a rank (every layer, the 4 Engrams, HyperHead, model.norm, lm_head, OutputGather: 88 strict
# NCCL collectives under TP2-B, 212 under the whole / broadcast arms) is one graph. The main process decides
# for every rank: TPStepGraphs.eligible (PP2 StepGraphs' allowlist, strictly) and the branch, eager | warm |
# capture | replay, from ONE key it computes (cache, rows, the static block-table width W by HyV4MLA._decode's
# live-width rule, ring, 3D M-RoPE delta, exports, DFly2 snapshot layers, last_tokens_only, TP audit on, the
# output rank's cache tensor pointers). Every rank gets the same (mode, key id, W, host seqlens): no rank
# decides alone, so the ranks cannot take different branches and meet in different collectives.
#   warm     2 steps per key, eager on the static buffers (Triton compiles, scratch); every rank waited for
#   capture  every rank stages the step and captures it, NO collective runs (a capture records, it does not
#            execute; the forward barrier, off by default, runs before it); the main process waits for EVERY
#            rank. One failure: the main process drops every rank's graphs, turns TP step graphs off until the
#            next load (loudly) and raises: nothing half-captured can replay, no rank waits in a collective for
#            a peer that never comes. All captured: the main process launches the step (replay of the staged
#            statics, no new inputs), the same fast dispatch as replay
#   replay   the dispatch of Model_TPMixin.forward_tp: one pickle for the child ranks, the output rank inline
#            last, child acks drained at the next dispatch. No CPU reduce helper (-1) is woken: under strict
#            NCCL nothing pushes reduce jobs, so it stays out of tp_pending_acks. Replay runs no fwd_barrier
#            (even when EXL3_TP_NO_FWD_BARRIER=0): NCCL collectives order on the stream; warm and capture run it
# Rank side (mp_tp_step_forward): params arrive as for mp_model_forward (the arena; no raw tensor in the args).
# Eager staging, the same order on every rank: CPU modules before the first CUDA module (the embedding), their
# output into the static input; the Engram rows of the rank's heads into ONE pinned buffer and ONE upload (a
# VRAM store: its row ids, then a gather from table_mem on the device); block table (padded to W), seqlens, the
# ring's in-place shifts and its statics, the 3D M-RoPE rows (delta, row and own-group rope positions); the
# per-device tensor cache seeded for every static (a capture that records a new device copy fails). TR6: a
# capture needs a strict NCCL backend with no fallback (assert_capturable); refuse_in_capture stays in the
# native backend and in TPBackendNCCL._fallback as defense in depth. Never captured: host-sync debug hooks
# (EXL3_TP_ROUTING_CHECK, active EXL3_TP_STREAM_HASH passes, the collective trace), warmup passes, image prompt
# chunks (hy4_rp3). EXL3_HY4_TP_STEP_GRAPH=0: TP step graphs off (A/B base). Empty counts as unset.
STEP_GRAPH = (os.environ.get("EXL3_HY4_TP_STEP_GRAPH") or "1") != "0"
WARM_STEPS = 2
MAX_GRAPHS = int(os.environ.get("EXL3_HY4_TP_MAX_GRAPHS") or "0")
WAIT_TIMEOUT = 180.0            # warm / capture wait for every rank (a key's first warm step compiles kernels)


def host_hook(local_context: dict) -> str | None:
    """A host-side debug hook a replay would skip (it syncs or records in Python per collective), or None"""
    from .. import block_sparse_mlp
    if getattr(block_sparse_mlp, "_routing_check", False):
        return "EXL3_TP_ROUTING_CHECK"
    from ...model import model_tp_fn
    passes = getattr(model_tp_fn, "_stream_hash_passes", 0)
    if passes > 0 and local_context.get("_hash_passes", 0) < passes:
        return "EXL3_TP_STREAM_HASH"
    if getattr(local_context.get("backend"), "trace", None) is not None:
        return "the collective trace (EXL3_TP_COLL_TRACE)"
    return None


def live_width(host: list, page: int | None, width: int) -> int:
    """The static block-table width of a step: HyV4MLA._decode's rule, computed once in the main process (pages
    up to the longest row, a power of two, at least _LIVE_MIN; EXL3_HY4_LIVE_WIDTH=0: the full width to a power of
    two). page None (no paged attention layer, every layer on the ring): 0, as PP2 StepGraphs"""
    if page is None:
        return 0
    if _LIVE:
        live = -(-(max(host) + 1) // page)
        return 1 << max(max(live, _LIVE_MIN) - 1, 0).bit_length()
    return 1 << max(width - 1, 0).bit_length()


def _check(args):
    from ...model.model_tp import _check_command
    _check_command(mp_tp_step_forward, args)


def _latch(model, exc: Exception):
    fn = getattr(model, "_tp_latch_fault", None)
    if fn is not None:
        fn(exc)


def _check_fault(model):
    fn = getattr(model, "_tp_check_fault", None)
    if fn is not None:
        fn()


def _dispatch_all(model, args, latch_on_error: bool = True) -> dict:
    """warm / capture: the step on every rank (output rank last, inline), then EVERY rank's result read before
    anything raises, so no result is left in a pipe; -> {device: result}. latch_on_error: False for capture (where
    no collective ran and every rank answered cleanly; a timeout / pipe error still latches tp_fault)"""
    _check_fault(model)
    _check(args)
    out_dev, sent, res, err = model.tp_output_device, [], {}, None
    for d in model.active_devices:
        try:
            model.mp_parent_conn[d].send((mp_tp_step_forward, args))
            sent.append(d)
        except Exception as e:
            res[d], err = e, err or e
            if d != out_dev:
                break                   # a broken pipe: the output rank must not enter the step alone
    for d in sent:
        try:
            res[d] = model.tp_worker_result(d, timeout = WAIT_TIMEOUT)
        except Exception as e:
            res[d], err = e, err or e
    if err is not None:
        if latch_on_error or isinstance(err, (TimeoutError, EOFError, BrokenPipeError, OSError)):
            _latch(model, err)
        raise err
    return res


def _dispatch_fast(model, args, refs) -> tuple:
    """replay: Model_TPMixin.forward_tp's dispatch (one pickle for the child ranks, the output rank inline last;
    the child acks drain at the next dispatch, also when the output rank raised; any error latches tp_fault)"""
    _check_fault(model)
    _check(args)
    msg = ForkingPickler.dumps((mp_tp_step_forward, args))
    out_dev = model.tp_output_device
    sent_children = []
    try:
        for d in model.active_devices:
            if d != out_dev:
                model.mp_parent_conn[d].send_bytes(msg)
                sent_children.append(d)
        model.tp_worker_dispatch(out_dev, mp_tp_step_forward, args)
        return model.tp_worker_result(out_dev)
    except Exception as e:
        _latch(model, e)
        raise
    finally:
        model.tp_pending_acks = sent_children
        model.tp_pending_refs = refs


class TPStepGraphs:
    """The main process's half of P5: eligibility, the graph key, the mode of every step for all ranks"""

    def __init__(self, model):
        self.model = weakref.ref(model)
        self.keys = {}              # graph key -> {"id", "warm", "captured", "cache" (weakref)}
        self.disabled = None        # reason TP step graphs are off for this load (TR6, layout, a failed capture)
        self._ids = 0
        self._drop = []             # rank entries to drop with the next dispatch (keys of freed caches)
        self._told = set()
        self._out = None            # (attention modules, audited modules) of the output rank, once per load

    def clear(self, unload: bool = False):
        """Forget every key here and drop every rank's graphs (drop_graphs; unload: also this load's decisions:
        the TR6 check, the layout, a failed capture). A capture failure stays off until the next load"""
        self.keys.clear()
        self._drop = []
        if unload:
            self.disabled, self._out = None, None
            self._told.clear()
        model = self.model()
        if model is None or not getattr(model, "loaded_tp", False):
            return
        try:
            model.tp_dispatch_all(mp_tp_step_graph_drop, ())
        except Exception as e:
            if not unload:
                raise
            print(f" !! Hy4 TP step graph: dropping the ranks' graphs at unload failed: {e!r}", flush = True)

    def _off(self, why: str):
        self.disabled = why
        print(f" !! Hy4 TP step graph: off for this load: {why}", flush = True)

    def _say(self, tag, text: str):
        if tag not in self._told:
            self._told.add(tag)
            print(text, flush = True)

    def _views(self, out: dict):
        if self._out is None:
            mods = out["modules"]
            a0 = first_cuda(mods)
            if a0 is None or a0 < 1 or any(m.device is not None and not _cuda(m.device) for m in mods[a0:]):
                self._off(f"module layout (first CUDA module {a0}, a host module after it)")
                return None
            self._out = ([s for top in mods for s in top if isinstance(s, HyV4MLA)],
                         [s for top in mods for s in top if hasattr(s, "tp_audit_acc")])
        return self._out

    def eligible(self, x: torch.Tensor, params: dict) -> bool:
        if not STEP_GRAPH or self.disabled:
            return False
        if not (x.dim() == 2 and x.shape[-1] == 1 and 1 <= x.shape[0] <= _MAX_ROWS
                and params.get("cache") is not None and params.get("block_table") is not None
                and params.get("cache_seqlens") is not None and not params.get("recurrent_history")
                and params.get("hy4_rp3") is None and not params.get("tp_warmup")):
            return False
        model = self.model()
        if getattr(model.config, "moe_cpu_hosts", None):
            return False
        out = model.tp_output_context()
        if self._views(out) is None:
            return False
        if not is_strict(out["backend"]):
            # TR6: never capture a native collective; default-on with a native / non-strict backend: off, loudly once
            self._off(f"backend {type(out['backend']).__name__} is not strict NCCL without fallbacks (TR6); "
                      f"set tp_backend nccl and EXL3_TP_NCCL_STRICT=1")
            return False
        hook = host_hook(out)
        if hook is not None:
            self._say(("hook", hook), f" -- Hy4 TP step graph: decode steps run eager while {hook} is on")
            return False
        extra = frozenset(k for k in params if not (k in _NONE_KEYS and params[k] is None)) - _DECODE_KEYS
        if extra:
            self._say(extra, f" -- Hy4 TP step graph: decode step runs eager for params keys {sorted(extra)}")
            return False
        return True

    def _page(self, cache) -> int | None:
        attn, _ = self._out
        pages = {layer.k.shape[1] for m in attn if m.ring_mode != "1"
                 and (layer := m.tp_cache_lookup.get(id(cache))) is not None}
        if len(pages) > 1:
            raise TPPlanError(f"TP step graph: attention layers with different page sizes {sorted(pages)}")
        return pages.pop() if pages else None

    def key(self, cache, bsz: int, W: int, params: dict) -> tuple:
        """The canonical graph key, from the output rank (TR1: its modules run in this process). Its cache
        tensor pointers identify the live cache: every rank allocates its cache layers when the cache is built"""
        out = self.model().tp_output_context()
        attn, audited = self._out
        cid = id(cache)
        ptrs = tuple(t.data_ptr() for m in out["kv_modules"]
                     if (layer := getattr(m, "tp_cache_lookup", {}).get(cid)) is not None
                     for t in layer.get_tensors() if t is not None)
        ptrs += tuple(t.data_ptr() for m in out["recurrent_modules"]
                      if (layer := getattr(m, "tp_recurrent_lookup", {}).get(cid)) is not None
                      for t in layer.get_tensors() if t is not None)
        return (cid, bsz, W, params.get("hy4_ring") is not None, params.get("hy4_rope_delta") is not None,
                tuple(sorted(params.get("export_state_norm_keys") or ())),
                tuple(sorted(m.layer_idx for m in attn if m.snap)), params.get("last_tokens_only"),
                any(m.tp_audit_acc is not None for m in audited), ptrs)

    def _entry(self, key: tuple, cache) -> dict:
        ent = self.keys.get(key)
        if ent is not None and ent["cache"]() is not cache:
            self._drop.append(self.keys.pop(key)["id"])
            ent = None
        if ent is not None:
            self.keys[key] = self.keys.pop(key)
        else:
            for k in [k for k, v in self.keys.items() if v["cache"]() is None]:
                self._drop.append(self.keys.pop(k)["id"])
            if MAX_GRAPHS > 0 and len(self.keys) >= MAX_GRAPHS:
                # Whole-pool reset only: never evict one graph out of a shared CUDA graph_pool_handle
                for old_k in list(self.keys):
                    self._drop.append(self.keys.pop(old_k)["id"])
            self._ids += 1
            ent = self.keys[key] = {"id": self._ids, "warm": 0, "captured": False, "cache": weakref.ref(cache)}
        return ent

    def forward(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        model = self.model()
        attn, _ = self._out
        cache, sl, bt = params["cache"], params["cache_seqlens"], params["block_table"]
        host = sl.tolist() if sl.device.type == "cpu" else sl.cpu().tolist()
        params["_mla_host_seqlens"] = host
        # VM3 / VM6: replays run no Python per layer, so the rows' graph_min_slot check runs here, once
        check_graph_rows(params, sl, next((m.index_ratio for m in attn if m.kind == "indexed"), 4))
        bsz = x.shape[0]
        W = live_width(host, self._page(cache), bt.shape[1])
        ent = self._entry(self.key(cache, bsz, W, params), cache)
        if ent["captured"]:
            mode = "replay"
        elif ent["warm"] < WARM_STEPS:
            mode = "warm"
            ent["warm"] += 1
        else:
            mode = "capture"
        drop, self._drop = tuple(self._drop), []
        meta = (mode, ent["id"], bsz, W, host, False, drop)
        model.tp_drain_acks()           # the last pass's child ranks are done with the arena
        xs, reserve = model.prepare_inputs_for_tp(x, params)
        args = (xs, params, meta)
        refs = (args, params.get("recurrent_states"))
        try:
            if mode == "replay":
                res = _dispatch_fast(model, args, refs)
            elif mode == "warm":
                res = _dispatch_all(model, args)[model.tp_output_device]
            else:
                res = self._capture(model, args, refs, ent, meta)
        finally:
            model.restore_tp_params(params, reserve)
        y, exports = res
        if exports is not None:
            params["export_states"] = exports
        model._check_p2p_fault()
        return y

    def _capture(self, model, args, refs, ent: dict, meta: tuple) -> tuple:
        try:
            _dispatch_all(model, args, latch_on_error = False)
        except Exception:
            self.keys.clear()
            self._drop = []
            self.disabled = "capture failed"
            print(" !! Hy4 TP step graph: capture failed, TP step graphs off until the next load", flush = True)
            try:
                model.tp_dispatch_all(mp_tp_step_graph_drop, ())
            except Exception as e:
                print(f" !! Hy4 TP step graph: dropping the ranks' graphs failed too: {e!r}", flush = True)
            raise
        ent["captured"] = True
        _, gid, bsz, W, host, _, _ = meta
        # every rank holds the graph and this step's statics: launch it (no inputs, nothing staged again)
        return _dispatch_fast(model, (None, None, ("replay", gid, bsz, W, host, True, ())), refs)
