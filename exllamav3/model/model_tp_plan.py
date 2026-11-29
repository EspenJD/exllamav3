from __future__ import annotations
import hashlib
import json

# Tensor-parallel plan helpers (Hy4 TP2 design, ~/ai/hy4-flash-port/docs/tp2-design.md 7, TR1-TR6).
# Pure Python; torch is imported lazily, so the CPU tests load this file without CUDA or the extension.
#
# TR1, output rank: _load_tp moves the output device LAST in active_devices, so on two GPUs the output
#   device is rank 1 whether it is GPU 0 or GPU 1. Code names it by the output device (pin "output",
#   output_rank(), is_output_rank()), never by a literal rank 0.
# TR2, shard table: one explicit shard -> device table per allocation key, built by the allocator from
#   its split, exported with the plan and hashed on every rank at load. A module looks its shard up in
#   the table; it never derives a shard from its rank, device id or NCCL rank. A gathered buffer is
#   placed in shard order: all_gather_single joins in NCCL rank order (= active_devices order),
#   pg_gather_small in ascending device-id order; reorder_rank_chunks / reorder_device_chunks map both.
# TR4, collective trace: (kind, dtype, bytes) of every collective of a pass, hashed per pass and
#   compared across ranks (gate G1); fp32 all-reduces are counted (TR5: zero on the Hy4 path).
# TR6, capture guard: a native (shared-memory, host-driven) collective cannot be captured in a CUDA
#   graph; refuse_in_capture() raises instead of deadlocking at replay.

OUTPUT_PIN = "output"
SHARD_TABLE_VERSION = 1


class TPPlanError(RuntimeError):
    pass


class TPCollectiveError(RuntimeError):
    pass


# ---------------------------------------------------------------- TR1: output rank

def tp_active_order(devices: list[int], output_device: int) -> list[int]:
    """active_devices as _load_tp builds them: the output device moved last"""
    if output_device not in devices:
        raise TPPlanError(f"output device {output_device} is not one of {devices}")
    return [d for d in devices if d != output_device] + [output_device]


def output_rank(active_devices: list[int], output_device: int) -> int:
    """The rank (position in active_devices) of the output device: the last one after _load_tp"""
    return list(active_devices).index(output_device)


def is_output_rank(device: int, output_device: int) -> bool:
    return device == output_device


# ---------------------------------------------------------------- TR2: shard table

def shard_table_from_plan(plan: list[dict]) -> dict:
    """{key: {"unit", "total", "shards": [{"shard", "device", "begin", "end"}]}} from the allocator's
    per-device plan ((begin, end, unit) per key). Shards are the non-empty ranges, numbered in range
    order; they must tile 0 .. total without gaps or overlap."""
    keys = []
    seen = set()
    for p in plan:
        for k in p:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    table = {}
    for k in keys:
        rows = sorted((p[k][0], p[k][1], p[k][2], d) for d, p in enumerate(plan) if k in p and p[k][1] > p[k][0])
        units = {p[k][2] for p in plan if k in p}
        if len(units) != 1:
            raise TPPlanError(f"shard table {k}: units differ across devices: {units}")
        pos, shards = 0, []
        for i, (b, e, _, d) in enumerate(rows):
            if b != pos:
                raise TPPlanError(f"shard table {k}: shard {i} on device {d} begins at {b}, expected {pos}")
            shards.append({"shard": i, "device": d, "begin": b, "end": e})
            pos = e
        table[k] = {"unit": units.pop(), "total": pos, "shards": shards}
    return table


def shard_table_hash(table: dict) -> str:
    """Canonical sha256 of a shard table (compared across ranks at load)"""
    blob = json.dumps({"v": SHARD_TABLE_VERSION, "t": table}, sort_keys = True, separators = (",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def shard_entry(table: dict, key: str) -> dict:
    e = table.get(key)
    if e is None:
        raise TPPlanError(f"shard table: no entry for {key}")
    return e


def shard_for(table: dict, key: str, device: int) -> dict | None:
    """This device's shard of key, or None when it holds none"""
    for s in shard_entry(table, key)["shards"]:
        if s["device"] == device:
            return s
    return None


def shard_devices(table: dict, key: str) -> list[int]:
    """Devices holding key, in shard order"""
    return [s["device"] for s in shard_entry(table, key)["shards"]]


def check_plan_matches(table: dict, key: str, device: int, plan_entry: tuple):
    """A module's plan slice must be its shard-table entry (both come from the allocator)"""
    s = shard_for(table, key, device)
    b, e = plan_entry[0], plan_entry[1]
    got = (s["begin"], s["end"]) if s is not None else None
    want = (b, e) if e > b else None
    if got != want:
        raise TPPlanError(f"{key}: plan slice {plan_entry} on device {device} != shard table {got}")


def even_shards(table: dict, key: str) -> int:
    """Width of every shard of key (an all-gather needs equal chunks); raises when they differ"""
    w = {s["end"] - s["begin"] for s in shard_entry(table, key)["shards"]}
    if len(w) != 1:
        raise TPPlanError(f"{key}: shards of unequal width {sorted(w)}: an all-gather needs equal chunks")
    return w.pop()


def rank_to_shard(table: dict, key: str, active_devices: list[int]) -> list[int]:
    """For NCCL rank r (= active_devices[r]) the shard index it holds, -1 for none"""
    by_dev = {s["device"]: s["shard"] for s in shard_entry(table, key)["shards"]}
    return [by_dev.get(d, -1) for d in active_devices]


def shard_rank_order(table: dict, key: str, active_devices: list[int]) -> list[int]:
    """NCCL rank of each shard, in shard order: chunk r of an all_gather_single output (rank order)
    goes to shard position i where shard_rank_order[i] == r"""
    ranks = list(active_devices)
    return [ranks.index(d) for d in shard_devices(table, key)]


def reorder_rank_chunks(chunks: list, table: dict, key: str, active_devices: list[int]) -> list:
    """Chunks in NCCL rank order (all_gather_single) -> shard order (TR2)"""
    if len(chunks) != len(active_devices):
        raise TPPlanError(f"{key}: {len(chunks)} chunks for {len(active_devices)} ranks")
    return [chunks[r] for r in shard_rank_order(table, key, active_devices)]


def reorder_device_chunks(chunks: list, table: dict, key: str, gather_devices: list[int]) -> list:
    """Chunks in ascending device-id order (pg_gather_small over sorted gather_devices) -> shard order"""
    order = sorted(gather_devices)
    if len(chunks) != len(order):
        raise TPPlanError(f"{key}: {len(chunks)} chunks for devices {order}")
    return [chunks[order.index(d)] for d in shard_devices(table, key)]


def rank_order_from_devices(chunks: list, active_devices: list[int]) -> list:
    """Chunks in ascending device-id order -> NCCL rank order (the all_gather contract of every backend)"""
    order = sorted(active_devices)
    return [chunks[order.index(d)] for d in active_devices]


# ---------------------------------------------------------------- TR3: load self-test pattern

def pattern_value(kind: str, device: int, shard: int = -1) -> int:
    """Byte pattern a rank writes for the load self-test (distinct per kind, device and shard)"""
    k = {"all_reduce": 1, "broadcast": 2, "gather_small": 3, "all_gather": 4}[kind]
    return (k * 37 + (device + 1) * 11 + (shard + 1) * 5) % 251 + 1


# ---------------------------------------------------------------- TR4: collective trace

def _dtype_name(dtype) -> str:
    return str(dtype).removeprefix("torch.")


class CollectiveTrace:
    """(kind, dtype, bytes) of every collective of a pass on one rank. begin() / end() bracket a pass;
    end() returns the pass digest and keeps a summary per pass"""

    def __init__(self, keep: int = 4096):
        self.keep = keep
        self.active = False
        self.events = []
        self.passes = []
        self.fp32_reduces = 0

    def begin(self):
        self.active = True
        self.events = []

    def record(self, kind: str, dtype, nbytes: int):
        if not self.active:
            return
        dt = _dtype_name(dtype)
        self.events.append((kind, dt, int(nbytes)))
        if kind == "all_reduce" and dt == "float32":
            self.fp32_reduces += 1

    def end(self) -> str | None:
        if not self.active:
            return None
        self.active = False
        d = trace_digest(self.events)
        self.passes.append({"n": len(self.events), "digest": d,
                            "fp32_reduces": sum(1 for e in self.events if e[0] == "all_reduce" and e[1] == "float32")})
        if len(self.passes) > self.keep:
            del self.passes[0]
        return d

    def summary(self) -> dict:
        return {"passes": list(self.passes), "fp32_reduces": self.fp32_reduces}


def trace_digest(events: list) -> str:
    h = hashlib.sha256()
    for kind, dt, nb in events:
        h.update(f"{kind}|{dt}|{nb};".encode())
    return h.hexdigest()[:16]


def compare_traces(per_rank: dict) -> list[str]:
    """per_rank {device: CollectiveTrace.summary()} -> problems (empty = every pass agrees, no fp32 reduce)"""
    p = []
    devs = sorted(per_rank)
    if not devs:
        return ["no ranks"]
    ref = per_rank[devs[0]]["passes"]
    for d in devs[1:]:
        other = per_rank[d]["passes"]
        if len(other) != len(ref):
            p.append(f"device {d}: {len(other)} passes, device {devs[0]}: {len(ref)}")
        for i, (a, b) in enumerate(zip(ref, other)):
            if a["digest"] != b["digest"] or a["n"] != b["n"]:
                p.append(f"pass {i}: device {devs[0]} {a['n']} collectives {a['digest']}, device {d} {b['n']} {b['digest']}")
                break
    for d in devs:
        if per_rank[d]["fp32_reduces"]:
            p.append(f"device {d}: {per_rank[d]['fp32_reduces']} fp32 all-reduces (TR5: zero on the Hy4 path)")
    return p


# ---------------------------------------------------------------- TR6: capture guard

_capture_probe = None           # tests set a callable () -> bool


def capturing() -> bool:
    if _capture_probe is not None:
        return bool(_capture_probe())
    import torch
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def refuse_in_capture(what: str):
    if capturing():
        raise TPCollectiveError(f"{what}: native (shared-memory) collective inside a CUDA graph capture; it cannot "
                                f"replay (TR6). Use the nccl backend with EXL3_TP_NCCL_STRICT=1 for captured passes")


# ---------------------------------------------------------------- params transport

# Forward params that cross to the TP ranks besides the stock ones (model_tp.py prepare_inputs_for_tp). Only
# what a rank reads crosses. 3D M-RoPE (vision): HyV4FlashModel.prepare_inputs runs in the main process and
# turns the job's table into the rows a rank reads (hy4_rp3 + hy4_rp3_base for an image prompt chunk,
# hy4_rope_delta per decode / verify row, hy4_last_mm_slot for the VM3 row check)
#   tensors through the shared arena, received on the CPU (the modules move what they need)
TP_TENSOR_PARAMS = ("engram_history", "hy4_rope_delta", "hy4_rp3")
#   plain data (ints, bools, lists of ints), pickled as they are; checked by check_plain_param
TP_PLAIN_PARAMS = ("hy4_rp3_base", "hy4_last_mm_slot")
#   objects with tp_export() -> plain data and a static tp_import(data, local_context, params) on the rank
TP_OBJECT_PARAMS = ("hy4_ring",)
#   main process only: read by prepare_inputs before the dispatch, held back from the ranks (the whole (3, L)
#   prompt table would cross the arena on every chunk) and restored after the forward
TP_MAIN_ONLY_PARAMS = ("mrope_table", "mrope_delta")
TP_OBJECT_TAG = "__tp_object__"


def check_plain_param(name: str, value):
    """A TP_PLAIN_PARAMS value crosses the pipes pickled: None, a bool, an int or a list / tuple of ints only (a
    tensor here would become a torch shared-memory segment, model_tp._check_command)"""
    ok = value is None or isinstance(value, (bool, int)) or \
        (isinstance(value, (list, tuple)) and all(isinstance(v, int) and not isinstance(v, bool) for v in value))
    if not ok:
        raise TPPlanError(f"TP param {name}: {type(value).__name__} is not plain data (int, bool, list of ints)")
    return value


def export_object(obj) -> dict:
    return {TP_OBJECT_TAG: type(obj), "data": obj.tp_export()}


def import_object(exported, local_context: dict, params: dict):
    if not isinstance(exported, dict) or TP_OBJECT_TAG not in exported:
        raise TPPlanError(f"not an exported TP object: {type(exported).__name__}")
    return exported[TP_OBJECT_TAG].tp_import(exported["data"], local_context, params)
