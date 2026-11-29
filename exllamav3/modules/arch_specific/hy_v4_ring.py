from __future__ import annotations
import copy
import torch
from ...constants import PAGE_SIZE
from ...cache.recurrent import host_copy
from ..sliding_attn import SWAState
from ..mla_attn import _host_seqlens

# Sliding-window ring for Hy4-flash (~/ai/hy4-flash-port/docs/ring-design.md, phase R1). Opt-in:
# EXL3_HY4_RING, read once by HyV4FlashConfig and fixed at model construction:
#   unset / "0"  today's paged path: no recurrent caps, no ring tensors, nothing here runs
#   "1"          the 30 sliding layers keep a ring per state slot and no pages
#   "shadow"     pages (today's reads and writes) + the ring's schedule: states with positions
#                only, no ring tensors, checkpoint size 0 (proof arm)
#   "dual"       pages and ring; reads use the ring; dual_diff() compares the live ring rows with
#                the page rows of the full history (proof arm)
# EXL3_HY4_RING_CANARY=1: every ring row outside window_beg .. written end is NaN (after alloc,
# a new or reset state, a shift, a rebase, a rewind, a restore): a read of one gives NaN logits.
# shadow, dual and the canary are proof instruments; they go when the ring is the only sliding
# path (tracking: work item, step "ring default").
#
# Layout: per sliding layer k (slots * pps, 256, 1, 512) latent and v (slots * pps, 256, 1, 64)
# rope key, FP16; pps = ROWS / 256. Ring row r of a slot holds position window_beg + r. The paged
# kernels read it with block-table row [slot * pps + j for j < pps]. One HyV4RingState per
# sequence holds slot, position and window_beg for all 30 layers.
# Policy (design 13.1; host model tests/ring_model.py, gate U-ring-policy ties the two):
#   one plan per pass: after = max(wb, ceil_page(p + n) - ROWS); wb never moves down in a live
#   state (only a new state or a restore sets it lower)
#   in place (the layer takes _decode / _decode_step: decode, VR rows): n <= 16, the shift
#     after - wb is 0 or 256 rows, applied before the pass; read and write with wb = after
#   prefill (the layer takes the chunk path): read with the old wb (hot = min(511, p - wb) ring
#     rows + the chunk as one temporary pool), then rebase the ring to after
#   rollback capacity: position if wb == 0, else position - wb - 511
#   restore at b (a page boundary): wb = max(0, b - 512), the checkpoint's 512 rows at ring 0..
#   I1 wb % 256 == 0 and 0 <= position - wb <= ROWS; I2 the wb a pass reads with is <= max(0,
#   p - 511) (else a dropped row would hide as a -1 index); I3 state position == cache_seqlens;
#   I4 in place: p + n - wb <= ROWS; I5 wb == 0 or position - wb >= 511. Always checked, also
#   under python -O; a failed check raises RingError and stops the forward (no fallback).
# Tensor parallel (EXL3_HY4_TP): the ring layers live on the ranks that hold their attention layer (TP2-B:
# every rank, a replica each; TP2-A arm: the one owner); plans, canary writes, stashes, two-phase restores
# and the dual arm's diff cross to the ranks (hy_v4_ring_tp.py). checkpoint_size counts every replica.

ROWS = 1280                     # S: 511 window + 256 rewind + 256 shift + 15 VR rows, whole pages
WINDOW = 512                    # rows a query reads: itself and the 511 below (config sliding_window)
BELOW = WINDOW - 1
MAX_INPLACE = 16                # rows of one in-place pass (hy_v4_step_graph._MAX_ROWS)
PPS = ROWS // PAGE_SIZE
STATS = {"rewind_below_restore": 0}     # design 13.2 item 3: rewinds with a target below the restore point


class RingError(AssertionError):
    pass


def need(ok, what):
    if not ok:
        raise RingError(f"Hy4 ring: {what}")


def ceil_page(x: int) -> int:
    return -(-x // PAGE_SIZE) * PAGE_SIZE


class HyV4RingLayerState:
    """The ring tensors of one sliding layer (all slots), on the layer's device"""

    def __init__(self, module, max_batch_size: int, max_history: int, cache_id: int):
        self.module = module
        self.slots = max_batch_size
        self.max_history = max_history
        self.cache_id = cache_id
        self.shadow = module.ring_mode == "shadow"
        self.canary = module.ring_canary
        self.dc, self.dr = module.kv_lora_rank, module.qk_rope_head_dim
        need(module.sliding_window == WINDOW, f"sliding window {module.sliding_window}, the ring is sized for {WINDOW}")
        # the MLA/DSA kernels address the planes with int32 element offsets
        need(self.slots * ROWS * self.dc <= 2 ** 31, f"{self.slots} slots exceed the int32 offsets of the kernels")
        self.k = self.v = None
        self.device = None

    def alloc(self, device):
        self.device = device
        if self.shadow:
            return
        fill = float("nan") if self.canary else 0.0
        with torch.inference_mode():
            self.k = torch.full((self.slots * PPS, PAGE_SIZE, 1, self.dc), fill, dtype = torch.half, device = device)
            self.v = torch.full((self.slots * PPS, PAGE_SIZE, 1, self.dr), fill, dtype = torch.half, device = device)

    def free(self):
        # graphs captured against the ring tensors go before the tensors do
        self.module.drop_graphs(self)
        self.k = self.v = None
        self.device = None

    def live(self) -> bool:
        return self.k is not None

    def _need_live(self, op: str):
        # arm 1 / dual: a layer without tensors stops (shadow returns before this); the message is
        # built only on the error path
        if not self.live():
            need(False, f"{op} of layer {self.module.layer_idx}: no ring tensors (not loaded)")

    def storage_size(self):
        return 0 if self.shadow else self.slots * ROWS * (self.dc + self.dr) * 2

    def get_checkpoint_size(self):
        return 0 if self.shadow else WINDOW * (self.dc + self.dr) * 2

    def get_state_tensors(self):
        return self.k, self.v

    def get_tensors(self):
        return [t for t in (self.k, self.v) if t is not None]

    def clear(self, idx: int):
        pass

    def rewind(self, slot: int, last_history: int, num_tokens: int):
        pass

    def tp_export(self, plan):
        return {
            "cls": HyV4RingLayerState,
            "args": {"max_batch_size": self.slots, "max_history": self.max_history, "cache_id": self.cache_id},
        }

    def slot_rows(self, slot: int):
        """(ROWS, 512) latent and (ROWS, 64) rope rows of one slot (views)"""
        return self.k.view(self.slots, ROWS, self.dc)[slot], self.v.view(self.slots, ROWS, self.dr)[slot]

    def canary_from(self, slot: int, r: int):
        """canary: NaN into ring rows r .. ROWS - 1 of the slot"""
        if self.canary and self.live() and r < ROWS:
            with torch.inference_mode():
                for t in self.slot_rows(slot):
                    t[max(r, 0):] = float("nan")

    def shift(self, slot: int, k: int):
        """in-place shift: rows k .. ROWS - 1 move to 0 .. ROWS - k - 1 (wb moves up by k)"""
        if self.shadow:
            return
        self._need_live("shift")
        with torch.inference_mode():
            for t in self.slot_rows(slot):
                t[: ROWS - k].copy_(t[k:].clone())
        self.canary_from(slot, ROWS - k)

    def rebase(self, slot: int, p: int, n: int, wb: int, after: int, ckv: torch.Tensor, kpe: torch.Tensor):
        """after a prefill pass of rows p .. p + n - 1 (ckv (n, 512), kpe (n, 64)): the ring holds
        positions after .. p + n - 1 at rows 0 .., the old rows (wb based) moved down by after - wb"""
        if self.shadow:
            return
        self._need_live("rebase")
        k, keep = after - wb, p - after
        c0 = max(0, after - p)
        with torch.inference_mode():
            for t, new in zip(self.slot_rows(slot), (ckv, kpe)):
                if k and keep > 0:
                    t[:keep].copy_(t[k : k + keep].clone())
                t[max(0, keep) : max(0, keep) + n - c0].copy_(new[c0:])
        self.canary_from(slot, p + n - after)

    def stash(self, slot: int, a: int, b: int):
        if self.shadow:
            return None             # shadow: checkpoint size 0, the layer entry is None
        self._need_live("stash")
        return tuple(host_copy(t[a:b]) for t in self.slot_rows(slot))

    def unstash(self, slot: int, stashed, rows: int):
        if self.shadow:
            return
        self._need_live("restore")
        self.canary_from(slot, 0)
        with torch.inference_mode():
            for t, s in zip(self.slot_rows(slot), stashed):
                need(s.shape[0] == rows, f"checkpoint holds {s.shape[0]} rows, the restore needs {rows}")
                t[:rows].copy_(s)


class HyV4RingState(SWAState):
    """One sequence's ring position (slot, position, window_beg) for all sliding layers. SWAState's
    lifecycle hooks (free, stash_by_rollback, guaranteed_rollback 256) with the Hy4 policy above;
    SWAState itself is not changed"""

    def __init__(self, cache, slot: int, position: int, clear: bool = True, stashed: dict = None,
                 test_state: bool = False):
        need(test_state or position == 0 or stashed is not None,
             "a state must be new, restored from a checkpoint or a test state")
        self.cache = cache
        self.slot = slot
        self.position = position
        self.last_history = 0
        self.wshift = 0
        self.pending = None             # (end position, wb after) of the planned pass
        self.base = 0                   # restore point
        self.window_beg = max(0, (position - BELOW) // PAGE_SIZE * PAGE_SIZE)
        # host bytes of one checkpoint: TP2-B holds a copy per rank (model.hy4_ring_replicas), which the
        # checkpoint LRU must book (its budget is host RAM)
        reps = getattr(cache.model, "hy4_ring_replicas", None)
        self.checkpoint_size = sum(l.get_checkpoint_size() for l in self._layers().values()) * \
            (reps() if callable(reps) else 1)
        # design 16.8: the layers with the canary on, once per state (the flag is fixed at model
        # construction); canary off: an empty list, so a rewind scans no layer
        self._canary = [l for l in self._layers().values() if l.canary]
        if stashed is not None:
            self.unstash(stashed)
        elif clear:
            self._canary_from(0)
        self._check()

    def _layers(self) -> dict:
        return self.cache.get_all_recurrent_layers()

    def _canary_layers(self) -> list:
        return [l for l in self._canary if l.live()]

    def _tp(self) -> bool:
        return bool(getattr(self.cache.model, "loaded_tp", False))

    def _canary_from(self, r: int):
        if self._tp():
            if self._canary:
                from .hy_v4_ring_tp import tp_canary
                tp_canary(self, r)
            return
        layers = self._canary_layers()
        if layers:
            self._pipeline_quiet()
        for l in layers:
            l.canary_from(self.slot, r)

    def _pipeline_quiet(self):
        """Canary writes run on the caller's thread (a new state, rewind, reset). A pipelined prefill
        still in flight on later devices rebases ring rows there from its plan (design 14.2 item 6:
        the overshoot rewind at job.py:1631 runs right after a chunk submit). Flush it first; on a
        pipeline worker a flush cannot wait for itself, so stop"""
        pl = getattr(self.cache.model, "pipeline", None)
        if pl is None or not pl.busy:
            return
        need(not getattr(pl.local, "is_worker", False), f"slot {self.slot}: canary write on a prefill worker "
             f"while the pipeline is busy")
        pl.flush()

    def _check(self):
        wb, pos = self.window_beg, self.position
        need(wb % PAGE_SIZE == 0 and 0 <= pos - wb <= ROWS, f"I1: position {pos}, wb {wb}")
        need(wb == 0 or pos - wb >= BELOW, f"I5: position {pos}, wb {wb}")

    # ---- policy ----

    def rollback_capacity(self) -> int:
        return self.position if self.window_beg == 0 else self.position - self.window_beg - BELOW

    def can_stash_at(self, position: int) -> bool:
        wb = self.window_beg
        return position % PAGE_SIZE == 0 and 0 <= position <= self.position and (wb == 0 or position - WINDOW >= wb)

    def check_plan(self, p: int, n: int, inplace: bool) -> tuple:
        """-> (wb the pass reads with, wb after it); no state change"""
        wb = self.window_beg
        need(p == self.position, f"I3: pass at {p}, state at {self.position}")
        need(1 <= n <= MAX_INPLACE if inplace else n >= 2, f"pass kind: n {n}, in place {inplace}")
        after = max(wb, ceil_page(p + n) - ROWS)
        read = after if inplace else wb
        need(read <= max(0, p - BELOW), f"I2: wb {read} > max(0, {p} - {BELOW})")
        need(not inplace or p + n - read <= ROWS, f"I4: p {p} + n {n} - wb {read} > {ROWS}")
        need(not inplace or after - wb in (0, PAGE_SIZE), f"in-place shift {after - wb}")
        return read, after

    def plan(self, p: int, n: int, inplace: bool) -> tuple:
        # state order: the plan of a pass sees the wb the previous pass left (post_advance)
        need(self.pending is None, f"slot {self.slot}: a pass planned before the previous one advanced")
        read, after = self.check_plan(p, n, inplace)
        self.pending = (p + n, after)
        return read, after

    def post_advance(self):
        need(self.pending is not None, f"slot {self.slot}: the state advanced without a planned pass")
        end, after = self.pending
        need(self.position == end, f"slot {self.slot}: advanced to {self.position}, the plan ends at {end}")
        self.window_beg = after
        self.pending = None
        self.wshift = 0
        self._check()

    def rewind(self, num_tokens: int):
        need(self.pending is None, f"slot {self.slot}: rewind with a pass in flight")
        need(0 <= num_tokens <= self.rollback_capacity(),
             f"rewind {num_tokens} > rollback capacity {self.rollback_capacity()} (position {self.position}, "
             f"wb {self.window_beg})")
        if self._canary_layers():
            self._pipeline_quiet()          # before the state moves: a stop leaves it as it was
        self.position -= num_tokens
        self.last_history = 0
        if self.position < self.base:
            STATS["rewind_below_restore"] += 1
        self._canary_from(self.position - self.window_beg)
        self._check()

    def reset(self):
        self.position = self.window_beg = self.wshift = self.base = 0
        self.last_history = 0
        self.pending = None
        self._canary_from(0)

    # ---- checkpoints: rows b - 512 .. b - 1 at a page boundary b = position ----

    def stash_header(self):
        return {"position": self.position, "checkpoint_size": self.checkpoint_size, "window_beg": self.window_beg}

    def stash_layers(self, layers: dict):
        b, wb = self.position, self.window_beg
        need(self.pending is None and self.can_stash_at(b), f"stash at {b} (wb {wb}, pending {self.pending})")
        a = max(0, b - WINDOW)
        return {k: l.stash(self.slot, a - wb, b - wb) for k, l in layers.items()}

    def stash(self):
        stashed = self.stash_header()
        if self._tp():
            from .hy_v4_ring_tp import tp_stash
            b, wb = self.position, self.window_beg
            need(self.pending is None and self.can_stash_at(b), f"stash at {b} (wb {wb}, pending {self.pending})")
            stashed.update(tp_stash(self, max(0, b - WINDOW) - wb, b - wb))
            return stashed
        stashed.update(self.stash_layers(self._layers()))
        return stashed

    def unstash(self, stashed: dict):
        b = self.position
        need(b == stashed["position"] and b % PAGE_SIZE == 0, f"restore at {b}, checkpoint at {stashed['position']}")
        # design 16.8: the restore writes ring rows from the caller's thread and has no flush of its own;
        # it relies on the Generator's flushes before each restore (16.1). Always on: a busy prefill
        # pipeline stops it (a guard, not a fix)
        pl = getattr(self.cache.model, "pipeline", None)
        need(pl is None or not pl.busy, f"slot {self.slot}: restore at {b} while the prefill pipeline is busy")
        # the header's window_beg is the stashing state's; the restored ring starts at b - 512
        wb = max(0, b - WINDOW)
        if self._tp():
            # validate on every rank, then commit on every rank; a refusal leaves the state as it was
            from .hy_v4_ring_tp import tp_restore
            tp_restore(self, stashed, b - wb)
        self.window_beg = wb
        self.base = b
        self.pending = None
        if not self._tp():
            for k, l in self._layers().items():
                l.unstash(self.slot, stashed[k], b - self.window_beg)
        self._check()

    def tp_export(self) -> dict:
        """The state as the TP ranks see it: plain data (they read the plan, never move a state)"""
        return {"slot": self.slot, "position": self.position, "window_beg": self.window_beg, "base": self.base,
                "pending": self.pending}

    def tp_readback(self, exported: dict):
        need(exported["position"] == self.position and exported["window_beg"] == self.window_beg,
             f"slot {self.slot}: a TP rank moved the state ({exported}, main {self.position}, {self.window_beg})")


class RingPlan:
    """One pass of the ring (params["hy4_ring"]), made from the states before the pass. rows: per
    batch row (slot, p, wb read, wb after, after - wb before). Each sliding layer applies it in its
    own forward (the prefill pipeline runs later layers after the states moved on); window_beg
    moves in HyV4RingState.post_advance. In-place shifts: once per layer and pass, before the
    attention, eager (StepGraphs applies them all before its replay)"""

    def __init__(self, layers: dict, rows: list, n: int, inplace: bool):
        self.layers = layers
        self.rows = rows
        self.n = n
        self.inplace = inplace
        slots = [r[0] for r in rows]
        need(len(set(slots)) == len(slots), f"one slot in two rows: {slots}")
        self.shifts = [(r[0], r[4]) for r in rows if r[4]] if inplace else []
        self.moved = set()
        self.statics = None
        self._dev = {}

    def layer(self, idx: int, inst: int = 0) -> HyV4RingLayerState:
        return self.layers[(idx, inst)]

    def host(self):
        """(rows, pps) block table and (rows,) wb read, int32 on the host"""
        rbt = torch.tensor([[r[0] * PPS + j for j in range(PPS)] for r in self.rows], dtype = torch.int32)
        return rbt, torch.tensor([r[2] for r in self.rows], dtype = torch.int32)

    def dev(self, device):
        """(rbt, rwb) on device: the static tensors of a step graph, else built once per pass"""
        device = torch.device(device)
        if self.statics is not None:
            return self.statics[device]
        t = self._dev.get(device)
        if t is None:
            need(not torch.cuda.is_current_stream_capturing(), "ring plan tensors built inside a capture")
            t = self._dev[device] = tuple(x.to(device) for x in self.host())
        return t

    def with_statics(self, statics: dict) -> RingPlan:
        """the same pass reading the step graph's static (rbt, rwb) per device"""
        p = copy.copy(self)
        p.statics = statics
        return p

    def expand(self, n: int) -> RingPlan:
        """VR verify: each row of an n-token in-place pass as n decode rows (the same slot, wb)"""
        need(self.inplace and self.n == n, f"expand {n} rows of a pass with n {self.n}, in place {self.inplace}")
        p = copy.copy(self)
        p.rows = [r for r in self.rows for _ in range(n)]
        p.n = 1
        p._dev = {}
        return p

    def apply_shift(self, rl: HyV4RingLayerState):
        if id(rl) in self.moved:
            return
        for slot, k in self.shifts:
            rl.shift(slot, k)
        self.moved.add(id(rl))

    def apply_shifts(self):
        for rl in self.layers.values():
            self.apply_shift(rl)

    def tp_export(self) -> dict:
        """Plain data for the TP ranks (params "hy4_ring", model_tp_plan.TP_OBJECT_PARAMS)"""
        need(self.statics is None, "a step-graph plan does not cross to the TP ranks")
        return {"rows": [tuple(r) for r in self.rows], "n": self.n, "inplace": self.inplace,
                "shifts": [tuple(x) for x in self.shifts]}

    @classmethod
    def tp_import(cls, data: dict, local_context: dict, params: dict) -> RingPlan:
        from .hy_v4_ring_tp import plan_import
        return plan_import(cls, data, local_context, params)


def _rows(states, host, n, inplace, commit: bool) -> list:
    rows = []
    for st, p in zip(states, host):
        read, after = st.plan(p, n, inplace) if commit else st.check_plan(p, n, inplace)
        rows.append((st.slot, p, read, after, after - st.window_beg))
    return rows


def plan_pass(params: dict, n: int, inplace: bool, commit: bool = True) -> RingPlan:
    """The plan of a forward with a cache (HyV4FlashModel.prepare_inputs; commit = False: a dry
    plan that moves no state, for the loader's measuring forward). One state per batch row"""
    states = params.get("recurrent_states")
    need(states is not None, "a forward with a cache needs one recurrent state per row (params['recurrent_states'])")
    cache = params["cache"]
    host = _host_seqlens(params, params["cache_seqlens"])
    need(len(states) == len(host), f"{len(states)} states for {len(host)} rows")
    return RingPlan(cache.get_all_recurrent_layers(), _rows(states, host, n, inplace, commit), n, inplace)


def ring_prefill(m, x: torch.Tensor, params: dict, layer, plan: RingPlan, rl: HyV4RingLayerState,
                 block_table: torch.Tensor, cache_seqlens: torch.Tensor, q_block: int) -> torch.Tensor:
    """HyV4MLA._attend_cached for a sliding layer on the ring, chunk path (n > 1): per row the hot
    window (ring rows p - hot .. p - 1) + the chunk as one contiguous temporary pool, the same
    gathered dsa_attn call as on the pages (indices shifted by p - hot), then the rebase. layer:
    the page cache layer of arm dual (written as today), else None. Rope at the rows' rope
    positions (VM5, m._rope_pos: table rows of an image prompt, slot + delta, or the slots);
    window indices stay on the slots"""
    from ..attention_fn.dsa_triton import dsa_attn
    bsz, n, _ = x.shape
    need(not plan.inplace and plan.n == n, f"chunk path with a plan of n {plan.n}, in place {plan.inplace}")
    host = _host_seqlens(params, cache_seqlens)
    need([r[1] for r in plan.rows] == list(host), f"plan positions {[r[1] for r in plan.rows]}, pass at {host}")
    dev = x.device
    pos = torch.tensor(host, device = dev)[:, None] + torch.arange(n, device = dev)[None]
    rpos = m._rope_pos(pos, params)
    long = n > q_block
    if long:
        ckv, k_pe = m._kv_all(x, params, rpos)
    else:
        q_packed, q_resid, ckv, k_pe = m._project(x, params, rpos)
    if layer is not None:
        layer.update_kv_direct(cache_seqlens, block_table, ckv, k_pe, n)
    common = dict(sinks = m.sinks, scale = m.sm_scale, page_size = PAGE_SIZE, out_latent = True)
    outs = []
    for b, (slot, p, wb, after, _) in enumerate(plan.rows):
        hot = min(BELOW, p - wb)
        kr, vr = rl.slot_rows(slot)
        tc = torch.cat((kr[p - hot - wb : p - wb], ckv[b]), dim = 0)
        tr = torch.cat((vr[p - hot - wb : p - wb], k_pe[b]), dim = 0)
        total = hot + n
        bt = torch.arange(-(-total // PAGE_SIZE), dtype = torch.int32, device = dev)[None]
        if long:
            def attend(qb, xb, q_resid, pb, a, rpb, tc = tc, tr = tr, bt = bt, base = p - hot, total = total):
                idx = m._window(pb - base)
                return dsa_attn(qb, tc, tr, bt, indices = idx, k_len = idx.shape[1], pool_len = total, **common)
            outs.append(m._blocks(x, params, b, pos[b], attend, rpos[b]))
        else:
            idx = m._window(torch.arange(n, device = dev) + hot)
            outs.append(dsa_attn(q_packed[b * n : (b + 1) * n], tc, tr, bt, indices = idx, k_len = idx.shape[1],
                                 pool_len = total, **common))
    # every row has read its hot window: now the rebase
    for b, (slot, p, wb, after, _) in enumerate(plan.rows):
        rl.rebase(slot, p, n, wb, after, ckv[b], k_pe[b])
    if long:
        return torch.cat(outs, dim = 0)
    o_lat = torch.cat(outs, dim = 1) if bsz > 1 else outs[0]
    return m._output(o_lat, x, params)


def diff_rows(pairs: list, rows: list) -> dict:
    """dual arm core: pairs [(label, ring layer, paged cache layer)], rows [(slot, wb, position, block-table
    row)] -> {label: rows of the live windows wb .. position - 1 whose bits differ between ring and pages}"""
    out = {}
    with torch.inference_mode():
        for label, rl, pl in pairs:
            if not rl.live():
                continue
            bad = 0
            for slot, wb, pos, bt in rows:
                if pos == wb:
                    continue
                q = torch.arange(wb, pos)
                flat = (torch.tensor(bt, dtype = torch.long)[q // PAGE_SIZE] * PAGE_SIZE + q % PAGE_SIZE).to(pl.k.device)
                for r, pg in zip(rl.slot_rows(slot), (pl.k, pl.v)):
                    a = r[: pos - wb].view(torch.int16)
                    b = pg.view(-1, pg.shape[-1])[flat].view(torch.int16)
                    bad += int((a != b).any(-1).sum())
            out[label] = bad
    return out


def state_rows(states: list, block_rows: list) -> list:
    """(slot, wb, position, block-table row as plain ints) per state: what diff_rows reads, pipe-safe"""
    return [(st.slot, st.window_beg, st.position, [int(b) for b in bt]) for st, bt in zip(states, block_rows)]


def dual_diff(cache, states: list, block_rows: list) -> int:
    """dual arm: rows of the live window wb .. position - 1 that differ (bits) between the ring and
    the pages of the full history, summed over the ring layers; block_rows: host block-table rows.
    Under TP the ring and the pages live on the ranks: hy_v4_ring_tp.tp_dual_diff (M7), its total"""
    if getattr(cache.model, "loaded_tp", False):
        from .hy_v4_ring_tp import tp_dual_diff
        return tp_dual_diff(cache, states, block_rows)["total"]
    pairs = [(inst, rl, cache.layers[inst]) for inst, rl in cache.get_all_recurrent_layers().items()]
    return sum(diff_rows(pairs, state_rows(states, block_rows)).values())
