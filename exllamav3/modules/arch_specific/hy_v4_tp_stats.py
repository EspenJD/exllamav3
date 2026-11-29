from __future__ import annotations
import torch
from .hy_v4_engram import HyV4Engram
from .hy_v4_mla import HyV4MLA
from . import hy_v4_mla_tp as mla_tp
from . import hy_v4_step_graph_tp as sgt
from .hy_v4_step_graph_tp_rank import STATE

# Per-rank stats as TP worker commands (model.tp_dispatch_all / tp_dispatch_collect; hy4serve and the gates). Under
# TP each rank's tensors live in its own process, so the main process's torch.cuda counters see only the output
# rank: every number of a device comes from the rank that owns it. Plain data only (results cross the pipes).

BACKENDS = {"TPBackendNCCL": "nccl", "TPBackendNative": "native"}
SHIFT = 20                      # bytes >> SHIFT = MiB


def vm_lck() -> int:
    """This process's mlock()ed bytes (VmLck of /proc/self/status), -1 when it can not be read"""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmLck:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return -1


def _subs(local_context: dict):
    return (s for top in local_context["modules"] for s in top)


def _rep_route(local_context: dict):
    """True: every MoE layer on this rank routes itself (replicated ds3 routing, EXL3_HY4_TP_REP_ROUTE=1); False:
    every one takes the routing broadcast from its routing device; None: no MoE layer; "mixed" otherwise"""
    from ..block_sparse_mlp import BlockSparseMLP
    rep = {s.routing_device is None for s in _subs(local_context) if isinstance(s, BlockSparseMLP)}
    return None if not rep else rep.pop() if len(rep) == 1 else "mixed"


def mp_tp_load_facts(local_context: dict, lock: bool) -> dict:
    """TP rank: the load facts of this rank. store_map: Engram layer -> store of this rank's heads; locked_tables:
    the bytes of this rank's fp8_ram head slices (mlock()ed when lock); vm_lck: this process's VmLck"""
    eng = [s for s in _subs(local_context) if isinstance(s, HyV4Engram)]
    backend = local_context["backend"]
    return {
        "device": local_context["device"],
        "store_map": {m.hash_layer_id - 1: m.store_used for m in eng},
        "locked_tables": sum(m.table.num_rows * m.table.row_bytes for m in eng if m.store_used == "fp8_ram") if lock else 0,
        "vm_lck": vm_lck(),
        "backend": BACKENDS.get(type(backend).__name__, type(backend).__name__),
        "strict": bool(getattr(backend, "strict", False)),
        "fallbacks": dict(getattr(backend, "fallbacks", None) or {}),
        "shard_hash": local_context.get("shard_hash"),
        "attn_mode": mla_tp.TP_ATTN,
        "rep_route": _rep_route(local_context),
        "step_graph_enabled": sgt.STEP_GRAPH,
    }


def mp_tp_vram(local_context: dict) -> dict:
    """TP rank: Exl3Engine.vram()'s row for this rank's device (MiB), plus the device"""
    d = local_context["device"]
    c = torch.cuda
    free, _total = c.mem_get_info(d)
    st = c.memory_stats(d)                      # a key the allocator does not give is None, never a quiet 0
    split = st.get("inactive_split_bytes.all.current")
    return {"device": d, "allocated_mib": c.memory_allocated(d) >> SHIFT, "reserved_mib": c.memory_reserved(d) >> SHIFT,
            "max_reserved_mib": c.max_memory_reserved(d) >> SHIFT, "free_mib": free >> SHIFT,
            "max_allocated_mib": c.max_memory_allocated(d) >> SHIFT,
            "inactive_split_mib": None if split is None else split >> SHIFT,
            "alloc_retries": st.get("num_alloc_retries"), "ooms": st.get("num_ooms")}


def mp_tp_spare(local_context: dict, do_trim: bool = False) -> dict:
    """TP rank: the unused reserve of this rank's device (reserved - allocated, MiB); do_trim: after empty_cache()
    in this process (the free cached blocks of this rank go back to the driver)"""
    d = local_context["device"]
    if do_trim:
        torch.cuda.empty_cache()
    return {"device": d, "spare_mib": (torch.cuda.memory_reserved(d) - torch.cuda.memory_allocated(d)) >> SHIFT}


def pool_rows(snapshot: list, device: int) -> list[dict]:
    """memory_snapshot() segments of device -> per memory pool {pool, default, segments, reserved, allocated}
    (bytes; pool "0,0" is the default pool, any other id a private CUDA graph pool, None: no pool id key)"""
    rows: dict = {}
    for seg in snapshot:
        if seg["device"] != device:
            continue
        pid = seg.get("segment_pool_id")
        pool = None if pid is None else ",".join(str(x) for x in pid)
        r = rows.setdefault(pool, {"pool": pool, "default": pool == "0,0", "segments": 0, "reserved": 0, "allocated": 0})
        r["segments"] += 1
        r["reserved"] += int(seg["total_size"])
        r["allocated"] += int(seg["allocated_size"])
    return list(rows.values())


def _captured(table) -> int | None:
    if not isinstance(table, dict):
        return None
    return sum(1 for st in table.values() if st.get("graph") is not None)


def mp_tp_pools(local_context: dict) -> dict:
    """TP rank: this rank's allocator pools (pool_rows), its attention layers' captured decode graphs (None when a
    layer has no graph table) and its captured TP step graphs"""
    d = local_context["device"]
    mla = [_captured(getattr(s, "_graphs", None)) for s in _subs(local_context) if isinstance(s, HyV4MLA)]
    state = local_context.get(STATE) or {}
    return {"device": d, "segments": pool_rows(torch.cuda.memory_snapshot(), d),
            "layer_graphs": None if not mla or None in mla else sum(mla), "layer_modules": len(mla),
            "step_graphs": sum(1 for st in (state.get("keys") or {}).values() if st.get("graph") is not None)}
