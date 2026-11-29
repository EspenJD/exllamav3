from __future__ import annotations
import torch

# Hy4 TP FP16 all-reduce of a sublayer partial, with its audit counters (docs/tp2-design.md: TR5, M5, M9, S6).
#
# Under tensor parallel two Hy4 sublayers end in a partial sum that a nonlinear norm follows: the MLP
# (HyV4NormedMLP: channel-split dense L0 / MoE, then the sandwich norm) and, TP2-B, the attention
# (HyV4MLA: head-split, row-parallel o_proj, then post_proj_norm). Both reduce the same way (fp16_reduce):
#   clamp the FP32 partial to the FP16 range, cast to FP16, all-reduce (FP16 on the wire: TR5, zero FP32
#   all-reduces on the Hy4 path), cast back to FP32; the caller runs its norm on the complete sum.
#
# TP audit (gate G1; pass = zero clamp hits and zero non-finite values): with EXL3_HY4_TP_AUDIT=1 at load (or
# mp_tp_audit(enable = True) before any graph capture) each audited module keeps an int64 accumulator on its
# device, TP_AUDIT_FIELDS in order:
#   clamp_hits         elements of this rank's FP32 partial past the FP16 range (|y| > 65504, inf included)
#                      before the clamp, counted where the partial enters the reduce (a contributing rank;
#                      the owner of a broadcast)
#   partial_underflow  S6: elements of that same FP32 partial with 0 < |y| < 2^-14 before the cast: they
#                      land as FP16 subnormals (fewer mantissa bits) or flush to zero
#   nonfinite          inf / NaN elements of the reduced FP16 sum
#   subnormal          FP16 subnormals of the reduced sum (0 < |h| < 2^-14); subnormal / total = the
#                      subnormal fraction
#   total              elements of the reduced sum
#   calls              reduces counted
# The reduce only launches device reductions and in-place adds into the preallocated accumulator: no host
# sync, CUDA-graph safe (a captured forward counts at each replay). Reading (get_tp_audit) is one host sync,
# outside any forward. Off by default (no accumulator, the reduce is unchanged); the layer-split path never
# reduces, so it never counts. A captured graph keeps writing the accumulator, so it lives as long as the
# module; graphs captured before an enable do not count (eager forwards do).
# Modules opt in with tp_audit_kind ("mlp" / "attn") and tp_audit_acc; audited() says whether one reduces now.

TP_AUDIT_FIELDS = ("clamp_hits", "partial_underflow", "nonfinite", "subnormal", "total", "calls")
FP16_MAX = 65504.0
FP16_MIN_NORMAL = 6.103515625e-05       # 2^-14


def audited(m) -> str | None:
    """"mlp" / "attn" when m all-reduces an FP16 partial under TP (an audited reduce), else None. A TP2-A
    attention layer (whole on one rank) broadcasts its output instead: not audited"""
    kind = getattr(m, "tp_audit_kind", None)
    if kind is None or not getattr(m, "tp_reduce", False):
        return None
    if kind == "attn" and getattr(m, "tp_heads", None) is None:
        return None
    return kind


def fp16_reduce(m, y: torch.Tensor, backend, contrib: bool = True, count_partial: bool = True) -> torch.Tensor:
    """y: this rank's FP32 partial (clamped in place) -> the reduced sum, FP32. m.tp_collect does the collective
    (an all-reduce, or the owner's broadcast); count_partial: this rank's partial enters the sum (the audit's
    partial-side counters)"""
    acc = m.tp_audit_acc
    if acc is None and getattr(m, "tp_owner", None) is None and hasattr(backend, "can_p2p_f32") and backend.can_p2p_f32(y):
        return backend.fp16_all_reduce_f32(y, contrib)
    if acc is not None and contrib and count_partial:
        a = y.abs()
        acc[0:2].add_(torch.stack(((a > FP16_MAX).sum(), ((a > 0) & (a < FP16_MIN_NORMAL)).sum())))
    h = y.clamp_(-FP16_MAX, FP16_MAX).half()
    m.tp_collect(backend, h, contrib)
    if acc is not None:
        a = h.abs()
        acc[2:4].add_(torch.stack(((~torch.isfinite(h)).sum(), ((a > 0) & (a < FP16_MIN_NORMAL)).sum())))
        acc[4].add_(h.numel())
        acc[5].add_(1)
    return h.float()


def fp16_reduce_rmsnorm(
    m,
    y: torch.Tensor,
    backend,
    norm,
    params: dict,
    out_dtype: torch.dtype = torch.float,
    contrib: bool = True,
    count_partial: bool = True,
) -> torch.Tensor:
    """FP16 all-reduce of y followed by post-sublayer RMSNorm; fused into one P2P kernel on decode when eligible."""
    if (
        m.tp_audit_acc is None
        and getattr(m, "tp_owner", None) is None
        and out_dtype == torch.float
        and hasattr(backend, "can_p2p_fused_rmsnorm")
        and backend.can_p2p_fused_rmsnorm(y, norm)
    ):
        return backend.fp16_all_reduce_rmsnorm(
            y, norm.weight, norm.rms_norm_eps, norm.constant_bias, norm.constant_scale, contrib
        )
    h = fp16_reduce(m, y, backend, contrib, count_partial)
    return norm.forward(h, params, out_dtype = out_dtype)


def enable_tp_audit(m):
    """Allocate m's accumulator (an audited module; outside any capture: it allocates). Idempotent. A normal
    tensor, not an inference tensor: in-place adds and resets then work inside and outside inference mode"""
    if audited(m) and m.tp_audit_acc is None:
        with torch.inference_mode(False):
            m.tp_audit_acc = torch.zeros(len(TP_AUDIT_FIELDS), dtype = torch.long, device = m.device)


def reset_tp_audit(m):
    if m.tp_audit_acc is not None:
        m.tp_audit_acc.zero_()


def get_tp_audit(m) -> dict | None:
    """The counters as a host dict (one host sync: never inside a forward or a capture); None when off"""
    if m.tp_audit_acc is None:
        return None
    return dict(zip(TP_AUDIT_FIELDS, m.tp_audit_acc.tolist()))


def _summary(counts: list) -> dict:
    out = {f: sum(c[f] for c in counts) for f in TP_AUDIT_FIELDS}
    out["subnormal_fraction"] = out["subnormal"] / out["total"] if out["total"] else 0.0
    out["modules"] = len(counts)
    return out


def tp_audit(modules: list, reset: bool = False, enable: bool = False) -> dict | None:
    """
    The TP audit counters of the audited modules in modules (their submodules searched too), None when no module
    counts. Top level: the MLP reduces (HyV4NormedMLP; the TP2-A schema: TP_AUDIT_FIELDS, subnormal_fraction,
    modules), zeros with modules 0 when only attention counts; "attn": the same for the head-split attention
    reduces (HyV4MLA, TP2-B), None when none counts. enable allocates the accumulators first (before any capture),
    reset zeroes them after the read
    """
    found = [(s, k) for m in modules for s in m if (k := audited(s))]
    if enable:
        for s, _ in found:
            enable_tp_audit(s)
    per = [(s, k, get_tp_audit(s)) for s, k in found]
    per = [(s, k, c) for s, k, c in per if c is not None]
    if not per:
        return None
    out = _summary([c for _, k, c in per if k == "mlp"])
    attn = [c for _, k, c in per if k == "attn"]
    out["attn"] = _summary(attn) if attn else None
    if reset:
        for s, _, _ in per:
            reset_tp_audit(s)
    return out


def mp_tp_audit(local_context: dict, reset: bool = False, enable: bool = False) -> dict:
    """TP worker command (model.tp_dispatch_collect(mp_tp_audit, (reset, enable))): this rank's tp_audit()"""
    return {"device": local_context["device"],
            "audit": tp_audit(local_context["modules"], reset = reset, enable = enable)}


def tp_audit_verdict(per_rank: dict, require_attn: bool = False) -> dict:
    """M5 / M9 pass rule over {device: mp_tp_audit result}: every rank counted, zero clamp hits, zero non-finite,
    in the MLP reduces and in the attention reduces (require_attn: TP2-B, the attention must have counted too).
    partial_underflow is reported (fraction of total), not failed"""
    problems = []
    frac = {}
    for d, r in per_rank.items():
        a = r.get("audit")
        if a is None or not (a["calls"] or (a.get("attn") or {}).get("calls")):
            problems.append(f"device {d}: no TP audit counts (EXL3_HY4_TP_AUDIT=1 at load?)")
            continue
        parts = [("mlp", a)] + ([("attn", a["attn"])] if a.get("attn") else [])
        if require_attn and not (a.get("attn") or {}).get("calls"):
            problems.append(f"device {d}: no attention reduce counted (TP2-B head split?)")
        for name, s in parts:
            for f in ("clamp_hits", "nonfinite"):
                if s[f]:
                    problems.append(f"device {d}: {name} {f} {s[f]} (of {s['total']} elements, {s['calls']} calls)")
        frac[d] = {name: {"subnormal": s["subnormal_fraction"],
                          "partial_underflow": s["partial_underflow"] / s["total"] if s["total"] else 0.0}
                   for name, s in parts}
    return {"pass": not problems, "problems": problems,
            "subnormal_fraction": {d: (r.get("audit") or {}).get("subnormal_fraction") for d, r in per_rank.items()},
            "fractions": frac}
