from __future__ import annotations
import hashlib
import torch
from ...cache.recurrent import host_pool, new_checkpoint_handle

# The Hy4 sliding-window ring under tensor parallel (docs/tp2-design.md 1(b), 6.2).
#
# The ring tensors of a sliding layer live on the ranks that hold the layer (HyV4RingLayerState imported
# with it, keyed by cache id in tp_recurrent_lookup): TP2-B (head split, hy_v4_mla_tp.py) replicates every
# sliding layer and its ring on every rank, the TP2-A arm holds each layer on one rank. The main process
# keeps the policy: one HyV4RingState per sequence (slot, position, window_beg, base, pending) and the plan
# of each pass. The ranks get:
#   the plan        RingPlan.tp_export(): plain data (rows, n, inplace, shifts), rebuilt per rank against
#                   its own ring layers (RingPlan.tp_import, through params "hy4_ring")
#   the states      HyV4RingState.tp_export(): plain data; the ranks never move a state (tp_readback checks)
#   canary writes   mp_ring_canary on every rank (each writes the layers it holds)
#   checkpoints     mp_ring_stash: each rank stashes the rows of its own layers, held on the rank under the
#                   checkpoint handle (the rank's recurrent_cache, as GDN; mp_cache_recurrent_del and the
#                   disk tier handle it like any TP stash). The stash records a digest of every rank's part:
#                   layout and content (sha256 over the stashed host bytes). TP2-B stashes per rank: every
#                   rank keeps its own replica's rows on its own host side, the same code path as TP2-A, no
#                   cross-rank copy, and the rank that restores needs nothing from another. Host RAM: one
#                   checkpoint = 30 layers x 512 rows x (512 + 64) x 2 B = 17.7 MB per rank, so 35.4 MB on
#                   two ranks, 2x PP2 (HyV4RingState.checkpoint_size counts the replicas, so the checkpoint
#                   LRU budget, 4 GiB by default, holds half as many checkpoints). The disk tier writes one
#                   image: the replicas describe the same layers and shapes and write the same bytes into
#                   the same region. When every rank holds the same layers (TP2-B), the stash requires equal
#                   digests on every rank: replicas that differ drop the checkpoint on all ranks and raise
#                   RingError (the rank streams have diverged; no fallback). Hashing costs ~10 ms per rank
#                   per stash and per restore (17.7 MB at ~2 GB/s, the ranks in parallel; one stash per
#                   2,048-token checkpoint interval)
#   restores        two phases: mp_ring_validate on every rank (the stash is there, one entry per layer, the
#                   row count, the digest recomputed from the bytes and compared with the stash's, so a
#                   disk-tier round trip that changed a byte is refused), then mp_ring_commit on every rank.
#                   A failure on any rank drops the checkpoint on all ranks and raises RingError; the state
#                   stays as it was.
#   dual arm (M7)   mp_ring_dual_diff: each rank diffs its ring rows against its paged rows (hy_v4_ring.
#                   diff_rows); tp_dual_diff sums them and reports them per rank and per layer
# The rank functions return a status instead of raising, so every rank's result is read and the dispatch
# pipes stay in step.


def _layers(lc: dict, cache_id: int) -> list:
    out = []
    for m in lc["recurrent_modules"]:
        layer = m.tp_recurrent_lookup.get(cache_id)
        if layer is None:
            raise KeyError(f"{m.key}: no ring layer for cache {cache_id}")
        out.append((m, layer))
    return out


def _describe(lc: dict, stashed: list) -> list:
    return [(m.layer_idx, None if s is None else [(tuple(t.shape), str(t.dtype)) for t in s])
            for m, s in zip(lc["recurrent_modules"], stashed)]


def _digest(desc, stashed: list | None = None) -> str:
    """The layout (desc) and, given the stash, its content: sha256 over the host bytes in layer order"""
    h = hashlib.sha256(repr(desc).encode())
    for s in stashed or ():
        for t in s or ():
            h.update(t.contiguous().view(torch.uint8).numpy())
    return h.hexdigest()[:16]


def _status(lc: dict, ok: bool, why: str = "", digest: str | None = None, **extra) -> dict:
    return {"device": lc["device"], "ok": ok, "why": why, "digest": digest,
            "layers": [m.layer_idx for m in lc["recurrent_modules"]], **extra}


def mp_ring_canary(lc: dict, cache_id: int, slot: int, r: int):
    try:
        for _, layer in _layers(lc, cache_id):
            layer.canary_from(slot, r)
        return _status(lc, True)
    except Exception as e:
        return _status(lc, False, repr(e))


def mp_ring_stash(lc: dict, cache_id: int, cp_handle: int, slot: int, a: int, b: int):
    try:
        stashed = [layer.stash(slot, a, b) for _, layer in _layers(lc, cache_id)]
        lc["recurrent_cache"][cp_handle] = stashed
        return _status(lc, True, digest = _digest(_describe(lc, stashed), stashed))
    except Exception as e:
        return _status(lc, False, repr(e))


def mp_ring_validate(lc: dict, cache_id: int, cp_handle: int, rows: int):
    try:
        stashed = lc["recurrent_cache"].get(cp_handle)
        if stashed is None:
            return _status(lc, False, f"no checkpoint {cp_handle} on this rank")
        layers = _layers(lc, cache_id)
        if len(stashed) != len(layers):
            return _status(lc, False, f"checkpoint holds {len(stashed)} layers, the rank {len(layers)}")
        for (m, layer), s in zip(layers, stashed):
            if (s is None) != layer.shadow:
                return _status(lc, False, f"layer {m.layer_idx}: checkpoint entry {type(s).__name__}, shadow {layer.shadow}")
            if s is None:
                continue
            if not layer.live():
                return _status(lc, False, f"layer {m.layer_idx}: no ring tensors")
            if any(t.shape[0] != rows for t in s):
                return _status(lc, False, f"layer {m.layer_idx}: {[t.shape[0] for t in s]} rows, the restore needs {rows}")
        return _status(lc, True, digest = _digest(_describe(lc, stashed), stashed))
    except Exception as e:
        return _status(lc, False, repr(e))


def mp_ring_dual_diff(lc: dict, cache_id: int, rows: list):
    """M7: this rank's dual-arm diff, {layer: rows that differ} over the ring layers it holds, against its own
    paged layers (the dual arm keeps both); rows: hy_v4_ring.state_rows (plain data)"""
    from .hy_v4_ring import diff_rows
    try:
        pairs = [(m.layer_idx, layer, m.tp_cache_lookup[cache_id]) for m, layer in _layers(lc, cache_id)]
        return _status(lc, True, diff = diff_rows(pairs, rows))
    except Exception as e:
        return _status(lc, False, repr(e))


def mp_ring_commit(lc: dict, cache_id: int, cp_handle: int, slot: int, rows: int):
    try:
        for (_, layer), s in zip(_layers(lc, cache_id), lc["recurrent_cache"][cp_handle]):
            layer.unstash(slot, s, rows)
        return _status(lc, True)
    except Exception as e:
        return _status(lc, False, repr(e))


def mp_ring_drop(lc: dict, cp_handle: int):
    s = lc["recurrent_cache"].pop(cp_handle, None)
    if s is not None:
        host_pool.give(s)
    return _status(lc, True)


# ---- main process (HyV4RingState) ----

def _combined(results: list) -> str:
    return "|".join(f"{r['device']}:{r['digest']}" for r in sorted(results, key = lambda r: r["device"]))


def _failures(results: list) -> list:
    return [f"device {r['device']}: {r['why']}" for r in results if not r["ok"]]


def replica_mismatch(results: list) -> str | None:
    """Ranks that hold the same layers (TP2-B replicas) must stash the same bytes: a message when they
    do not, else None (also None when the layer sets differ, the TP2-A arm)"""
    if len(results) < 2 or len({tuple(r["layers"]) for r in results}) != 1:
        return None
    if len({r["digest"] for r in results}) == 1:
        return None
    return "replicas differ: " + _combined(results)


def tp_canary(state, r: int):
    from .hy_v4_ring import need
    res = state.cache.model.tp_dispatch_all(mp_ring_canary, (id(state.cache), state.slot, r))
    bad = _failures(res)
    need(not bad, f"slot {state.slot}: canary write failed: {'; '.join(bad)}")


def tp_stash(state, a: int, b: int) -> dict:
    """Stash rows a .. b - 1 (ring rows) of every ring layer on its rank; -> the stash's TP entries"""
    from .hy_v4_ring import need
    model = state.cache.model
    h = new_checkpoint_handle()
    res = model.tp_dispatch_all(mp_ring_stash, (id(state.cache), h, state.slot, a, b))
    bad = _failures(res)
    if not bad and (diff := replica_mismatch(res)):
        bad = [diff]
    if bad:
        model.tp_dispatch_all(mp_ring_drop, (h,))
        need(False, f"slot {state.slot}: stash failed, dropped on all ranks: {'; '.join(bad)}")
    return {"tp_handle": h, "tp_ring": _combined(res)}


def tp_restore(state, stashed: dict, rows: int):
    """Two-phase restore of a TP stash into the state's slot (rows ring rows per layer). Raises RingError
    with the checkpoint dropped on every rank when any rank refuses; the caller moves the state only after"""
    from .hy_v4_ring import need
    model = state.cache.model
    h = stashed.get("tp_handle")
    need(h is not None, f"slot {state.slot}: the checkpoint at {stashed['position']} has no rank copies "
                        f"({stashed.get('tp_ring', 'not a TP stash')})")
    cid = id(state.cache)
    res = model.tp_dispatch_all(mp_ring_validate, (cid, h, rows))
    bad = _failures(res)
    if not bad:
        got, want = _combined(res), stashed.get("tp_ring")
        if want is not None and got != want:
            bad.append(f"rank parts {got} != stashed {want}")
    if not bad:
        bad = _failures(model.tp_dispatch_all(mp_ring_commit, (cid, h, state.slot, rows)))
        if not bad:
            return
    model.tp_dispatch_all(mp_ring_drop, (h,))
    stashed.pop("tp_handle", None)
    stashed["tp_ring"] = "dropped"
    need(False, f"slot {state.slot}: restore at {stashed['position']} refused, checkpoint dropped on all ranks: "
                f"{'; '.join(bad)}")


def tp_dual_diff(cache, states: list, block_rows: list) -> dict:
    """M7, the dual arm under TP: every rank diffs its ring rows against its pages. -> {"total": rows that
    differ over all ranks and layers, "per_device": {device: rows}, "layers": {device: {layer: rows}}};
    TP2-B replicas count once per rank (equal per-device counts expected)"""
    from .hy_v4_ring import need, state_rows
    res = cache.model.tp_dispatch_all(mp_ring_dual_diff, (id(cache), state_rows(states, block_rows)))
    bad = _failures(res)
    need(not bad, f"dual diff failed: {'; '.join(bad)}")
    layers = {r["device"]: r["diff"] for r in res}
    per = {d: sum(v.values()) for d, v in layers.items()}
    return {"total": sum(per.values()), "per_device": per, "layers": layers}


def plan_import(cls, data: dict, local_context: dict, params: dict):
    """RingPlan.tp_import: the pass's plan against this rank's ring layers. No constructor checks: a VR plan
    (RingPlan.expand) repeats a slot per verify row; the main process checked the plan it was made from"""
    cache_id = params["cache"]
    p = cls.__new__(cls)
    p.layers = {(m.layer_idx, 0): m.tp_recurrent_lookup[cache_id] for m in local_context["recurrent_modules"]
                if cache_id in m.tp_recurrent_lookup}
    p.rows = [tuple(r) for r in data["rows"]]
    p.n = data["n"]
    p.inplace = data["inplace"]
    p.shifts = [tuple(s) for s in data["shifts"]]
    p.moved = set()
    p.statics = None
    p._dev = {}
    return p
