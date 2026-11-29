from __future__ import annotations
import os
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# Fused decode glue for Hy4 attention (P7, 2026-11-18: ~30 tiny torch kernels per sliding layer,
# ~110 per indexed layer, ~5 ms of a 22 ms step on the whole model). Each kernel here replaces a
# chain of element-wise torch ops and is BIT-EXACT to that chain (tests k1_fused_glue.py, Fable's
# k1_exhaustive.py and k1_device.py; run them again after any torch / Triton / CUDA image change):
#   - the same FP32 operations in the same order, each rounded to FP32 (enable_fp_fusion=False:
#     no mul+add contraction into FMA)
#   - libdevice cos / sin / exp / rsqrt (the functions torch's kernels call by name; Triton bundles
#     its own libdevice build, so equality is measured on this image, not guaranteed) and div_rn
#     (IEEE division, as nvcc without fast-math), not Triton's approximate defaults
#   - conversions round to nearest even, as torch's .to()
# EXL3_HY4_FUSED: 2 (default since the whole-model gates_v2 PASS, 2026-11-18) = these kernels plus
# the three kernels here that are NOT bit-exact (ihc_pre: decode iHC reductions in their own order;
# ihc_ms_linear: prefill iHC single-pass reductions; kv_norm_rope_append: fused KV norm + RoPE +
# cache append); 1 = only the bit-exact kernels; 0 = the torch chains. Empty counts as unset.
_MODE = os.environ.get("EXL3_HY4_FUSED") or "2"
FUSED = _MODE != "0"
FUSED_NX = _MODE == "2"
# Every launch enters torch.cuda.device(tensor.device): Triton launches on the CURRENT device and
# stream, and in a layer split a block's tensors sit on another GPU (Fable review 17:35, K1D).
# _MATH: no FMA contraction; libdevice without its flush-to-zero branches (torch's build has none)
_MATH = dict(enable_fp_fusion = False, enable_reflect_ftz = False)

_DT = {torch.bfloat16: 0, torch.float16: 1, torch.float32: 2}


@triton.jit
def _rope_kernel(x_ptr, out_ptr, pos_ptr, inv_ptr, sxn, sxh, H, PASS: tl.constexpr, PB: tl.constexpr,
                 HALF: tl.constexpr, BLOCK: tl.constexpr, ROPE_DT: tl.constexpr):
    # one program per (row n, head h): x[n, h, :PASS] copied, then the pairs x[n, h, PASS + 2j],
    # x[n, h, PASS + 2j + 1] rotated; FP16 out, contiguous (N, H, PASS + 2 * HALF). out never
    # aliases x (a small BLOCK is replicated across warps: a store could precede another warp's load)
    pid = tl.program_id(0)
    n = pid // H
    h = pid % H
    base = x_ptr + n * sxn + h * sxh
    ob = out_ptr + (n * H + h) * (PASS + 2 * HALF)
    if PASS > 0:
        k = tl.arange(0, PB)
        tl.store(ob + k, tl.load(base + k, mask = k < PASS), mask = k < PASS)
    j = tl.arange(0, BLOCK)
    m = j < HALF
    p = tl.load(pos_ptr + n).to(tl.float32)
    f = p * tl.load(inv_ptr + j, mask = m, other = 0.0)
    c = libdevice.cos(f)
    s = libdevice.sin(f)
    if ROPE_DT == 0:
        c = c.to(tl.bfloat16).to(tl.float32)
        s = s.to(tl.bfloat16).to(tl.float32)
    elif ROPE_DT == 1:
        c = c.to(tl.float16).to(tl.float32)
        s = s.to(tl.float16).to(tl.float32)
    x0 = tl.load(base + PASS + 2 * j, mask = m, other = 0.0).to(tl.float32)
    x1 = tl.load(base + PASS + 2 * j + 1, mask = m, other = 0.0).to(tl.float32)
    a = x0 * c
    b = x1 * s
    o0 = a - b
    a = x1 * c
    b = x0 * s
    o1 = a + b
    tl.store(ob + PASS + 2 * j, o0.to(tl.float16), mask = m)
    tl.store(ob + PASS + 2 * j + 1, o1.to(tl.float16), mask = m)


def _rope(x, pos, inv_freq, rope_dtype, rope):
    squeeze = x.dim() == 2
    x3 = x.unsqueeze(1) if squeeze else x
    N, H, d = x3.shape
    assert x3.stride(-1) == 1 and x3.dtype == torch.float16 and inv_freq.numel() == rope // 2 and rope <= d
    out = torch.empty((N, H, d), dtype = torch.float16, device = x.device)
    with torch.cuda.device(x.device):
        _rope_kernel[(N * H,)](x3, out, pos, inv_freq, x3.stride(0), x3.stride(1), H, PASS = d - rope,
                               PB = triton.next_power_of_2(max(d - rope, 1)), HALF = rope // 2,
                               BLOCK = triton.next_power_of_2(rope // 2), ROPE_DT = _DT[rope_dtype], **_MATH)
    return out.view(N, d) if squeeze else out


def rope_pairs(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, rope_dtype: torch.dtype) -> torch.Tensor:
    """HyV4MLA._rope_pairs(x, cos, sin) with cos, sin = _cos_sin(pos, inv_freq) folded in.
    x (N, H, d) or (N, d) FP16, last dim contiguous; pos (N,) integer; inv_freq (d // 2,) FP32
    -> (N, H, d) / (N, d) FP16 contiguous"""
    return _rope(x, pos, inv_freq, rope_dtype, x.shape[-1])


def rope_tail(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor, rope_dtype: torch.dtype,
              rope: int) -> torch.Tensor:
    """torch.cat((x[..., :d - rope], rope_pairs(x[..., d - rope:])), -1) in one kernel: the
    decode indexer query and apply_partial_rope (hy_v4_attn, same FP32 formula) on pooled keys"""
    return _rope(x, pos, inv_freq, rope_dtype, rope)


@triton.jit
def _window_kernel(pos_ptr, out_ptr, W: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    p = tl.load(pos_ptr + n).to(tl.int64)
    idx = p - (W - 1) + i
    idx = tl.where(idx >= 0, idx, -1)
    tl.store(out_ptr + n * W + i, idx.to(tl.int32), mask = i < W)


def window_idx(pos: torch.Tensor, window: int) -> torch.Tensor:
    """sliding indices: pos - (window - 1) + arange(window), -1 below 0, int32 (bsz, window)"""
    out = torch.empty((pos.shape[0], window), dtype = torch.int32, device = pos.device)
    with torch.cuda.device(pos.device):
        _window_kernel[(pos.shape[0],)](pos, out, W = window, BLOCK = triton.next_power_of_2(window))
    return out


@triton.jit
def _gate_mul_kernel(o_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(g_ptr + i, mask = m, other = 0.0).to(tl.float32)
    sg = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-g))
    o = tl.load(o_ptr + i, mask = m, other = 0.0).to(tl.float32)
    tl.store(out_ptr + i, (o * sg).to(tl.float16), mask = m)


def gate_mul(o: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """(o.float() * torch.sigmoid(gate.float())).half(), o and gate FP16 contiguous, same shape"""
    assert o.shape == gate.shape and o.is_contiguous() and gate.is_contiguous()
    assert o.dtype == torch.float16 and gate.dtype == torch.float16
    out = torch.empty_like(o)
    n = o.numel()
    with torch.cuda.device(o.device):
        _gate_mul_kernel[(triton.cdiv(n, 1024),)](o, gate, out, n, BLOCK = 1024, **_MATH)
    return out


# ---- compressed-indexer decode glue (indexed layers) ----

@triton.jit
def _own_members_kernel(kidx_ptr, skp, ske, bt_ptr, sbt, pos_ptr, out_ptr, own_ptr, start_ptr, EPP,
                        R: tl.constexpr, RB: tl.constexpr, D: tl.constexpr, DB: tl.constexpr):
    # row b: the R token keys of the token's own group (slots past the token included, as the
    # torch gather), its group id and first position
    b = tl.program_id(0)
    own = tl.load(pos_ptr + b).to(tl.int64) // R
    t = tl.arange(0, RB)
    tok = own * R + t
    mt = t < R
    page = tl.load(bt_ptr + b * sbt + tok // EPP, mask = mt, other = 0).to(tl.int64)
    d = tl.arange(0, DB)
    m = mt[:, None] & (d[None, :] < D)
    v = tl.load(kidx_ptr + (page * skp + (tok % EPP) * ske)[:, None] + d[None, :], mask = m)
    tl.store(out_ptr + b * (R * D) + t[:, None] * D + d[None, :], v, mask = m)
    tl.store(own_ptr + b, own.to(tl.int32))
    tl.store(start_ptr + b, (own * R).to(tl.int32))


def own_group_members(k_idx: torch.Tensor, bt: torch.Tensor, seqlens: torch.Tensor, ratio: int):
    """k_idx (pages, epp, D) token-key plane, bt (bsz, W) int32, seqlens (bsz,) = positions ->
    members (bsz, ratio, D) (= k_idx.view(-1, D)[bt.gather(tok // epp) * epp + tok % epp] for
    tok = own * ratio + arange(ratio)), own (bsz,) int32 = pos // ratio, start (bsz,) int32 = own * ratio"""
    assert k_idx.stride(-1) == 1 and bt.stride(-1) == 1
    assert k_idx.shape[1] % ratio == 0, "a group must not cross a page (bt index unchecked in the kernel)"
    bsz, D = bt.shape[0], k_idx.shape[-1]
    out = torch.empty((bsz, ratio, D), dtype = k_idx.dtype, device = k_idx.device)
    own = torch.empty((bsz,), dtype = torch.int32, device = k_idx.device)
    start = torch.empty_like(own)
    with torch.cuda.device(k_idx.device):
        _own_members_kernel[(bsz,)](k_idx, k_idx.stride(0), k_idx.stride(1), bt, bt.stride(0), seqlens, out, own,
                                    start, k_idx.shape[1], R = ratio, RB = triton.next_power_of_2(ratio), D = D,
                                    DB = triton.next_power_of_2(D))
    return out, own, start


@triton.jit
def _mask_groups_kernel(sc_ptr, ssc, pos_ptr, G, R: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    own = tl.load(pos_ptr + b).to(tl.int64) // R
    tl.store(sc_ptr + b * ssc + j, tl.full((BLOCK,), float("-inf"), tl.float32), mask = (j < G) & (j >= own))


def mask_groups(sc: torch.Tensor, seqlens: torch.Tensor, ratio: int):
    """In place: sc[b, j] = -inf for j >= seqlens[b] // ratio (the own group and later), sc (bsz, G) FP32"""
    assert sc.dtype == torch.float and sc.stride(-1) == 1
    with torch.cuda.device(sc.device):
        _mask_groups_kernel[(sc.shape[0], triton.cdiv(sc.shape[1], 1024))](sc, sc.stride(0), seqlens, sc.shape[1],
                                                                           R = ratio, BLOCK = 1024)


@triton.jit
def _group_idx_kernel(gi_ptr, sgi, pos_ptr, out_ptr, K_SEL, R: tl.constexpr, RB: tl.constexpr,
                      KB: tl.constexpr, BI: tl.constexpr):
    # program (b, block of BI values): the row's K = K_SEL + 1 group values are its K_SEL
    # selected groups (-1 padded) and the own group. Each value's rank = values below it +
    # equal values before it (-1 as INT32_MAX, so padding sorts last), and its R tokens go to
    # out[b, rank * R + t]: a selected group's tokens all, the own group's up to the position.
    b = tl.program_id(0)
    BIG: tl.constexpr = 2147483647
    p = tl.load(pos_ptr + b).to(tl.int32)
    own = p // R
    j = tl.arange(0, KB)
    vj = tl.load(gi_ptr + b * sgi + j, mask = j < K_SEL, other = -1)
    vj = tl.where(j == K_SEL, own, vj)
    vj = tl.where(vj >= 0, vj, BIG)
    i = tl.program_id(1) * BI + tl.arange(0, BI)
    vi = tl.load(gi_ptr + b * sgi + i, mask = i < K_SEL, other = -1)
    vi = tl.where(i == K_SEL, own, vi)
    vi = tl.where(vi >= 0, vi, BIG)
    before = (vj[None, :] < vi[:, None]) | ((vj[None, :] == vi[:, None]) & (j[None, :] < i[:, None]))
    rank = tl.sum(before.to(tl.int32), axis = 1)
    t = tl.arange(0, RB)
    tok = tl.where(vi < BIG, vi, 0)[:, None] * R + t[None, :]
    ok = (vi < BIG)[:, None] & ((i < K_SEL)[:, None] | (tok <= p))
    dst = out_ptr + b * ((K_SEL + 1) * R) + rank[:, None] * R + t[None, :]
    tl.store(dst, tl.where(ok, tok, -1), mask = (i <= K_SEL)[:, None] & (t < R)[None, :])


def group_idx(gi: torch.Tensor, k_sel: int, seqlens: torch.Tensor, ratio: int) -> torch.Tensor:
    """Token indices for the sparse decode attention, bit-exact to the torch chain (rec groups
    expanded, own group up to the position, cat, sort ascending with -1 last) for every gi that
    ext.dsa_topk emits over scores masked at the own group: k_sel distinct group ids < own, -1
    padded. gi (bsz, >= k_sel) int32, seqlens (bsz,) -> (bsz, (k_sel + 1) * ratio) int32"""
    assert gi.dtype == torch.int32 and gi.stride(-1) == 1 and gi.shape[1] >= k_sel
    bsz = gi.shape[0]
    out = torch.empty((bsz, (k_sel + 1) * ratio), dtype = torch.int32, device = gi.device)
    KB = triton.next_power_of_2(k_sel + 1)
    BI = min(64, KB)
    with torch.cuda.device(gi.device):
        _group_idx_kernel[(bsz, KB // BI)](gi, gi.stride(0), seqlens, out, k_sel, R = ratio,
                                           RB = triton.next_power_of_2(ratio), KB = KB, BI = BI)
    return out


# ---- iHC site (hy_v4_ihc.IHyperConnection.mix_norm) ----

@triton.jit
def _sigmoid(x):
    # torch's float sigmoid: 1 / (1 + expf(-x)), IEEE division
    return libdevice.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _ihc_mix_kernel(ms_ptr, raw_ptr, s_ptr, scale_ptr, base_ptr, post_ptr, y_ptr, rms_eps, hc_eps, mag, D,
                    H: tl.constexpr, BD: tl.constexpr):
    # program (row r, block of BD channels). inv = rsqrt(mean(flat^2) + eps); mixes = raw * inv;
    # pre = sigmoid(mixes[:H] * scale0 + base[:H]) + hc_eps; post = mag * sigmoid(mixes[H:] *
    # scale1 + base[H:]) + hc_eps; y = sum_h pre[h] * streams[h], every op rounded to FP32 in
    # torch's order. The stream sum: torch's reduce over the H dim (not the fastest) gives each
    # thread all H values in H accumulators started at 0, combined in order: ((0 + v0) + (0 + v1))
    # + ... (K1: bit-exact for 1 .. 4,096 rows; a pairwise tree differs in ~25 % of outputs)
    r = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1)
    inv = libdevice.rsqrt(tl.load(ms_ptr + r) + rms_eps)
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    if db == 0:
        hh = tl.arange(0, H)
        t = tl.load(raw_ptr + r * (2 * H) + H + hh) * inv
        t = t * s1
        t = t + tl.load(base_ptr + H + hh)
        tl.store(post_ptr + r * H + hh, mag * _sigmoid(t) + hc_eps)
    d = db * BD + tl.arange(0, BD)
    m = d < D
    acc = tl.zeros((BD,), tl.float32)
    for h in tl.static_range(H):
        t = tl.load(raw_ptr + r * (2 * H) + h) * inv
        t = t * s0
        t = t + tl.load(base_ptr + h)
        pre = _sigmoid(t) + hc_eps
        v = 0.0 + pre * tl.load(s_ptr + (r * H + h) * D + d, mask = m, other = 0.0)
        if h == 0:
            acc = v
        else:
            acc = acc + v
    tl.store(y_ptr + r * D + d, acc, mask = m)


def ihc_mix(ms: torch.Tensor, raw: torch.Tensor, streams: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
            rms_eps: float, hc_eps: float, magnitude: float):
    """ms (R,) mean of squares, raw (R, 2H) = linear(flat, fn), streams (R, H, D) FP32 ->
    post (R, H), y (R, D) FP32: the element-wise tail of IHyperConnection.weights + the
    pre-weighted stream sum, bit-exact to the torch ops"""
    R, H, D = streams.shape
    assert streams.dtype == torch.float and streams.is_contiguous() and raw.is_contiguous() and ms.is_contiguous()
    assert raw.shape == (R, 2 * H) and ms.numel() == R
    post = torch.empty((R, H), dtype = torch.float, device = streams.device)
    y = torch.empty((R, D), dtype = torch.float, device = streams.device)
    BD = 1024
    with torch.cuda.device(streams.device):
        _ihc_mix_kernel[(R, triton.cdiv(D, BD))](ms, raw, streams, scale, base, post, y, rms_eps, hc_eps, magnitude,
                                                 D, H = H, BD = BD, **_MATH)
    return post, y


# ---- iHC site head for decode rows, EXL3_HY4_FUSED=2 (not bit-exact) ----
# The torch path runs square, mean, F.linear (cuBLAS dot + split-k reduce) and ihc_mix: 5 launches,
# ~9 us per site, 84 sites per step. Here: A) one program per (128-wide slice of the flat streams
# (H * D) and of fn, row) writes the slice's sum of squares and 2H dot products (fn from L2 after
# the first row); B) per row, the slice partials summed (fixed order), then ihc_mix's tail.
# Same FP32 class as torch (FP32 products and sums), other summation order: test i1_ihc_pre.py

@triton.jit
def _ihc_pre_part_kernel(x_ptr, fn_ptr, part_ptr, P, L: tl.constexpr, SL: tl.constexpr, NO: tl.constexpr):
    # program (slice p, row r): sum of squares and the NO dot products of one SL-wide slice
    p = tl.program_id(0)
    r = tl.program_id(1).to(tl.int64)
    offs = p * SL + tl.arange(0, SL)
    j = tl.arange(0, NO)
    w = tl.load(fn_ptr + j[:, None] * L + offs[None, :])
    x = tl.load(x_ptr + r * L + offs)
    row = part_ptr + r * (NO + 1) * P
    tl.store(row + p, tl.sum(x * x, axis = 0))
    tl.store(row + (1 + j) * P + p, tl.sum(w * x[None, :], axis = 1))


@triton.jit
def _ihc_pre_fin_kernel(part_ptr, s_ptr, scale_ptr, base_ptr, post_ptr, y_ptr, rms_eps, hc_eps, mag, L, D, P,
                        H: tl.constexpr, PP: tl.constexpr, BD: tl.constexpr):
    # program (row r, block of BD channels): the slice partials in one load each, then ihc_mix's
    # tail as vector math (raw * inv * scale + base, sigmoid, + hc_eps) and y = sum_h pre[h] * s[h]
    r = tl.program_id(0).to(tl.int64)
    db = tl.program_id(1)
    pp = tl.arange(0, PP)
    hh = tl.arange(0, H)
    pm = pp < P
    row = part_ptr + r * (2 * H + 1) * P
    ssp = tl.load(row + pp, mask = pm, other = 0.0)
    prep = tl.load(row + (1 + hh)[:, None] * P + pp[None, :], mask = pm[None, :], other = 0.0)
    postp = tl.load(row + (1 + H + hh)[:, None] * P + pp[None, :], mask = pm[None, :], other = 0.0)
    d = db * BD + tl.arange(0, BD)
    m = d < D
    s = tl.load(s_ptr + (r * H + hh[:, None]) * D + d[None, :], mask = m[None, :], other = 0.0)
    inv = libdevice.rsqrt(libdevice.div_rn(tl.sum(ssp, axis = 0), L) + rms_eps)       # mean as torch: sum / L
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    pre = _sigmoid(tl.sum(prep, axis = 1) * inv * s0 + tl.load(base_ptr + hh)) + hc_eps
    if db == 0:
        post = mag * _sigmoid(tl.sum(postp, axis = 1) * inv * s1 + tl.load(base_ptr + H + hh)) + hc_eps
        tl.store(post_ptr + r * H + hh, post)
    tl.store(y_ptr + r * D + d, tl.sum(pre[:, None] * s, axis = 0), mask = m)


def ihc_pre(streams: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor,
            rms_eps: float, hc_eps: float, magnitude: float):
    """streams (R, H, D) FP32, fn (2H, H * D) FP32 -> post (R, H), y (R, D) FP32: the whole iHC site
    head (IHyperConnection.weights + pre-weighted stream sum) in two launches; decode rows (R <= 16)"""
    R, H, D = streams.shape
    L, NO = H * D, 2 * H
    SL = 128
    assert streams.dtype == torch.float and streams.is_contiguous() and fn.is_contiguous() and fn.dtype == torch.float
    assert fn.shape == (NO, L) and L % SL == 0 and NO & (NO - 1) == 0 and H & (H - 1) == 0 and 1 <= R <= 16
    P = L // SL
    part = torch.empty((R, NO + 1, P), dtype = torch.float, device = streams.device)
    post = torch.empty((R, H), dtype = torch.float, device = streams.device)
    y = torch.empty((R, D), dtype = torch.float, device = streams.device)
    BD = 512
    with torch.cuda.device(streams.device):
        _ihc_pre_part_kernel[(P, R)](streams, fn, part, P, L = L, SL = SL, NO = NO, num_warps = 4)
        _ihc_pre_fin_kernel[(R, triton.cdiv(D, BD))](part, streams, scale, base, post, y, rms_eps, hc_eps, magnitude,
                                                     float(L), D, P, H = H, PP = triton.next_power_of_2(P), BD = BD, **_MATH)
    return post, y


@triton.jit
def _ihc_ms_linear_kernel(x_ptr, fn_ptr, ms_ptr, raw_ptr, L: tl.constexpr, SL: tl.constexpr, NO: tl.constexpr):
    # One program per row r (prefill R > 16): reads x[r, :L] ONCE from HBM while fn (NO, L) stays L2-resident
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, NO)
    ss = tl.zeros((), dtype = tl.float32)
    dots = tl.zeros((NO,), dtype = tl.float32)
    row_base = x_ptr + r * L
    for off in range(0, L, SL):
        k = off + tl.arange(0, SL)
        x = tl.load(row_base + k)
        w = tl.load(fn_ptr + j[:, None] * L + k[None, :])
        ss += tl.sum(x * x, axis = 0)
        dots += tl.sum(w * x[None, :], axis = 1)
    tl.store(ms_ptr + r, ss / float(L))
    tl.store(raw_ptr + r * NO + j, dots)


@triton.jit
def _ihc_ms_linear_no8_kernel(x_ptr, fn_ptr, ms_ptr, raw_ptr, R, L: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    # BM=32 rows share each fn (8, BK) slice in registers -> 32x less L2 weight traffic + FMA
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rm_ok = rm < R
    ss = tl.zeros((BM,), dtype = tl.float32)
    d0 = tl.zeros((BM,), dtype = tl.float32); d1 = tl.zeros((BM,), dtype = tl.float32)
    d2 = tl.zeros((BM,), dtype = tl.float32); d3 = tl.zeros((BM,), dtype = tl.float32)
    d4 = tl.zeros((BM,), dtype = tl.float32); d5 = tl.zeros((BM,), dtype = tl.float32)
    d6 = tl.zeros((BM,), dtype = tl.float32); d7 = tl.zeros((BM,), dtype = tl.float32)
    for off in range(0, L, BK):
        k = off + tl.arange(0, BK)
        x = tl.load(x_ptr + rm[:, None].to(tl.int64) * L + k[None, :], mask = rm_ok[:, None], other = 0.0)
        ss += tl.sum(x * x, axis = 1)
        d0 += tl.sum(x * tl.load(fn_ptr + 0 * L + k)[None, :], axis = 1)
        d1 += tl.sum(x * tl.load(fn_ptr + 1 * L + k)[None, :], axis = 1)
        d2 += tl.sum(x * tl.load(fn_ptr + 2 * L + k)[None, :], axis = 1)
        d3 += tl.sum(x * tl.load(fn_ptr + 3 * L + k)[None, :], axis = 1)
        d4 += tl.sum(x * tl.load(fn_ptr + 4 * L + k)[None, :], axis = 1)
        d5 += tl.sum(x * tl.load(fn_ptr + 5 * L + k)[None, :], axis = 1)
        d6 += tl.sum(x * tl.load(fn_ptr + 6 * L + k)[None, :], axis = 1)
        d7 += tl.sum(x * tl.load(fn_ptr + 7 * L + k)[None, :], axis = 1)
    tl.store(ms_ptr + rm, ss / float(L), mask = rm_ok)
    base_o = raw_ptr + rm.to(tl.int64) * 8
    tl.store(base_o + 0, d0, mask = rm_ok); tl.store(base_o + 1, d1, mask = rm_ok)
    tl.store(base_o + 2, d2, mask = rm_ok); tl.store(base_o + 3, d3, mask = rm_ok)
    tl.store(base_o + 4, d4, mask = rm_ok); tl.store(base_o + 5, d5, mask = rm_ok)
    tl.store(base_o + 6, d6, mask = rm_ok); tl.store(base_o + 7, d7, mask = rm_ok)


def ihc_ms_linear(flat: torch.Tensor, fn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """flat (R, L) FP32, fn (NO, L) FP32 -> (ms (R, 1), raw (R, NO)) FP32 in one HBM read of flat"""
    R, L = flat.shape
    NO = fn.shape[0]
    SL = 256
    assert flat.dtype == torch.float and flat.is_contiguous() and fn.dtype == torch.float and fn.is_contiguous()
    assert fn.shape == (NO, L) and L % SL == 0 and NO & (NO - 1) == 0
    ms = torch.empty((R, 1), dtype = torch.float, device = flat.device)
    raw = torch.empty((R, NO), dtype = torch.float, device = flat.device)
    with torch.cuda.device(flat.device):
        if NO == 8 and R >= 3072 and L % 128 == 0:
            _ihc_ms_linear_no8_kernel[(triton.cdiv(R, 32),)](flat, fn, ms, raw, R, L = L, BM = 32, BK = 128, num_warps = 8)
        else:
            _ihc_ms_linear_kernel[(R,)](flat, fn, ms, raw, L = L, SL = SL, NO = NO, num_warps = 4, **_MATH)
    return ms, raw


@triton.jit
def _pack_q_lat_rope_kernel(
    qlat_ptr, q_ptr, out_ptr, pos_ptr, inv_ptr,
    sql_h, sql_n, sq_n, sq_h,
    H, NOPE: tl.constexpr, D_C: tl.constexpr, HALF: tl.constexpr,
    BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr, ROPE_DT: tl.constexpr,
):
    # Fuses rope_pairs(q[:, :, nope:]) + torch.cat((q_lat.permute(1, 0, 2), q_pe), dim=-1).contiguous()
    # Bit-exact to _rope_kernel + cat; eliminates 42 launches & 42 intermediate q_pe allocs per decode step.
    pid = tl.program_id(0)
    n = pid // H
    h = pid % H
    ob = out_ptr + (n * H + h) * (D_C + 2 * HALF)

    kc = tl.arange(0, BLOCK_C)
    mc = kc < D_C
    ql = tl.load(qlat_ptr + h * sql_h + n * sql_n + kc, mask = mc)
    tl.store(ob + kc, ql, mask = mc)

    j = tl.arange(0, BLOCK_R)
    mr = j < HALF
    p = tl.load(pos_ptr + n).to(tl.float32)
    f = p * tl.load(inv_ptr + j, mask = mr, other = 0.0)
    c = libdevice.cos(f)
    s = libdevice.sin(f)
    if ROPE_DT == 0:
        c = c.to(tl.bfloat16).to(tl.float32)
        s = s.to(tl.bfloat16).to(tl.float32)
    elif ROPE_DT == 1:
        c = c.to(tl.float16).to(tl.float32)
        s = s.to(tl.float16).to(tl.float32)
    qb = q_ptr + n * sq_n + h * sq_h + NOPE
    x0 = tl.load(qb + 2 * j, mask = mr, other = 0.0).to(tl.float32)
    x1 = tl.load(qb + 2 * j + 1, mask = mr, other = 0.0).to(tl.float32)
    o0 = (x0 * c) - (x1 * s)
    o1 = (x1 * c) + (x0 * s)
    tl.store(ob + D_C + 2 * j, o0.to(tl.float16), mask = mr)
    tl.store(ob + D_C + 2 * j + 1, o1.to(tl.float16), mask = mr)


def pack_q_lat_rope(
    q_lat: torch.Tensor,      # (H, bsz, D_c) FP16
    q: torch.Tensor,          # (bsz, H, nope + rope) FP16
    pos: torch.Tensor,        # (bsz,) int
    inv_freq: torch.Tensor,   # (rope // 2,) FP32
    rope_dtype: torch.dtype,
    nope: int,
) -> torch.Tensor:
    H, bsz, D_c = q_lat.shape
    rope = q.shape[-1] - nope
    assert q_lat.dtype == torch.float16 and q.dtype == torch.float16
    assert q_lat.stride(-1) == 1 and q.stride(-1) == 1 and inv_freq.numel() == rope // 2
    out = torch.empty((bsz, H, D_c + rope), dtype = torch.float16, device = q.device)
    with torch.cuda.device(q.device):
        _pack_q_lat_rope_kernel[(bsz * H,)](
            q_lat, q, out, pos, inv_freq,
            q_lat.stride(0), q_lat.stride(1), q.stride(0), q.stride(1),
            H, NOPE = nope, D_C = D_c, HALF = rope // 2,
            BLOCK_C = triton.next_power_of_2(D_c), BLOCK_R = triton.next_power_of_2(rope // 2),
            ROPE_DT = _DT[rope_dtype], num_warps = 4, **_MATH,
        )
    return out


@triton.jit(do_not_specialize = ["num_pages_per_seq"])
def _kv_norm_rope_append_kernel(
    ckv_kpe_ptr, nw_ptr, rq_ptr, inv_ptr,
    ckv_cache_ptr, kpe_cache_ptr, bt_ptr, wpos_ptr,
    s_row, num_pages_per_seq,
    norm_eps, norm_bias, norm_scale,
    page_size: tl.constexpr, D_C: tl.constexpr, HALF: tl.constexpr,
    BLOCK_C: tl.constexpr, BLOCK_R: tl.constexpr, ROPE_DT: tl.constexpr,
):
    # Fuses ckv_kpe[..., :D_c].contiguous() + kv_a_layernorm + rope_pairs(k_pe) + mla_kv_append
    # into 1 launch per layer (eliminates 126 launches + temp allocs per decode step).
    b = tl.program_id(0)
    abs_pos = tl.load(wpos_ptr + b)
    page = abs_pos // page_size
    page_off = abs_pos - page * page_size
    phys = tl.load(bt_ptr + b * num_pages_per_seq + page).to(tl.int64)
    tok = phys * page_size + page_off

    src_row = ckv_kpe_ptr + b.to(tl.int64) * s_row

    # 1. Latent RMSNorm -> FP16 directly into ckv_cache
    kc = tl.arange(0, BLOCK_C)
    mc = kc < D_C
    x = tl.load(src_row + kc, mask = mc, other = 0.0).to(tl.float32)
    rmf = libdevice.rsqrt(libdevice.div_rn(tl.sum(x * x, axis = 0), tl.full((), D_C, tl.float32)) + norm_eps) * norm_scale
    w = tl.load(nw_ptr + kc, mask = mc, other = 0.0).to(tl.float32)
    if norm_bias != 0.0:
        w = w + norm_bias
    tl.store(ckv_cache_ptr + tok * D_C + kc, (x * w * rmf).to(tl.float16), mask = mc)

    # 2. RoPE key -> FP16 directly into kpe_cache (bit-exact to _rope_kernel)
    j = tl.arange(0, BLOCK_R)
    mr = j < HALF
    p = tl.load(rq_ptr + b).to(tl.float32)
    f = p * tl.load(inv_ptr + j, mask = mr, other = 0.0)
    c = libdevice.cos(f)
    s = libdevice.sin(f)
    if ROPE_DT == 0:
        c = c.to(tl.bfloat16).to(tl.float32)
        s = s.to(tl.bfloat16).to(tl.float32)
    elif ROPE_DT == 1:
        c = c.to(tl.float16).to(tl.float32)
        s = s.to(tl.float16).to(tl.float32)
    x0 = tl.load(src_row + D_C + 2 * j, mask = mr, other = 0.0).to(tl.float32)
    x1 = tl.load(src_row + D_C + 2 * j + 1, mask = mr, other = 0.0).to(tl.float32)
    o0 = (x0 * c) - (x1 * s)
    o1 = (x1 * c) + (x0 * s)
    dst_r = kpe_cache_ptr + tok * (2 * HALF)
    tl.store(dst_r + 2 * j, o0.to(tl.float16), mask = mr)
    tl.store(dst_r + 2 * j + 1, o1.to(tl.float16), mask = mr)


def kv_norm_rope_append(
    ckv_kpe: torch.Tensor,      # (bsz, 1, D_c + D_r) FP16
    norm_weight: torch.Tensor,  # (D_c,) half/bf16
    norm_eps: float,
    norm_bias: float,
    norm_scale: float,
    rq: torch.Tensor,           # (bsz,) int
    inv_freq: torch.Tensor,     # (D_r // 2,) FP32
    rope_dtype: torch.dtype,
    ckv_cache: torch.Tensor,    # (pages, page_size, 1, D_c) FP16
    kpe_cache: torch.Tensor,    # (pages, page_size, 1, D_r) FP16
    block_table: torch.Tensor,
    wpos: torch.Tensor,         # (bsz,) int32
    D_c: int,
    D_r: int,
):
    bsz = ckv_kpe.shape[0]
    page_size = ckv_cache.shape[1]
    c2 = ckv_kpe.reshape(bsz, D_c + D_r)
    assert c2.dtype == torch.float16 and c2.stride(-1) == 1
    assert ckv_cache.dtype == torch.float16 and kpe_cache.dtype == torch.float16
    assert norm_weight.is_contiguous() and norm_weight.numel() == D_c and inv_freq.numel() == D_r // 2
    if block_table.stride(1) != 1:
        block_table = block_table.contiguous()
    with torch.cuda.device(c2.device):
        _kv_norm_rope_append_kernel[(bsz,)](
            c2, norm_weight, rq, inv_freq,
            ckv_cache, kpe_cache, block_table, wpos,
            c2.stride(0), block_table.stride(0),
            float(norm_eps), float(norm_bias), float(norm_scale),
            page_size = page_size, D_C = D_c, HALF = D_r // 2,
            BLOCK_C = triton.next_power_of_2(D_c), BLOCK_R = triton.next_power_of_2(D_r // 2),
            ROPE_DT = _DT[rope_dtype], num_warps = 4, **_MATH,
        )
