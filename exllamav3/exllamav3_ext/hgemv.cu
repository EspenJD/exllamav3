#include <cuda_fp16.h>
#include "hgemv.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"

#if defined(USE_ROCM)

// CUDA only (cache-hinted loads/stores); ROCm callers take hgemm
bool hgemv_small(at::Tensor x, at::Tensor w, at::Tensor y, at::Tensor partial, at::Tensor ctr) { return false; }
bool hgemv_small_multi(at::Tensor x, std::vector<at::Tensor> ws, std::vector<at::Tensor> ys, at::Tensor partial, at::Tensor ctr) { return false; }
bool hgemv_small_multi_norm(at::Tensor x, std::vector<at::Tensor> ws, std::vector<at::Tensor> ys, at::Tensor partial, at::Tensor ctr,
                            c10::optional<at::Tensor> norm_w, double eps, double bias, double scale) { return false; }

#else

/*

Small-M fp16 GEMV, y (M, N) = x (M, K) @ w (K, N), w row-major (N contiguous), M <= 4, fp32
accumulation, y fp16 or fp32. For decode-sized rows cuBLAS runs these shapes as latency-bound
GEMV/GEMM tiles at ~1.0-1.6 TB/s; this kernel issues every weight load of a block up front and
reads ~1.8 TB/s on the RTX PRO 6000 at M = 1 (measured on the Hy4-flash shapes, 3072 x 512 up to
3072 x 120832).

Block: 256 threads = 8 warps over a 64-column tile and KC = 256 rows of k. A warp reads 4 rows x
64 columns per instruction (8 lanes x 16 bytes per row). Each thread accumulates its 8 columns over
its R = 8 rows in increasing k (fmaf), the 4 row groups of a warp combine (g0 + g2) + (g1 + g3), the
8 warps combine in order 0..7. With more than one k block the partial sums go to a scratch buffer
and the last block of a column tile (counter, reset by that block) adds them in k-block order. The
order of every sum depends only on K: the result is deterministic, independent of M and of which
block finishes first.

hgemv_small_multi runs several weights that read the same x (K equal) in one launch: the column
tiles of all segments form one grid, each block finds its segment, and every column takes exactly
the arithmetic of a separate hgemv_small call, so each output is bit-exact to it. It saves the
fixed cost (launch, DRAM ramp, split-k tail) of every segment but the first.

hgemv_small_multi_norm takes x before an RMSNorm and norms it in every block, exactly as
rms_norm_kernel would (res_mode 0, half in, half out): the GEMV then reads the same half values as
from the norm's output, so every output is bit-exact to rms_norm + hgemv_small_multi, without the
norm launch and its output tensor. See hgemv_norm_stage.

*/

#define HGEMV_CT 64
#define HGEMV_WARPS 8
#define HGEMV_RPI 32                    // k rows per block per row slot (8 warps x 4 row groups)
#define HGEMV_R 8                       // row slots per thread
#define HGEMV_KC (HGEMV_RPI * HGEMV_R)   // k rows per block
#define HGEMV_MAX_M 4
#define HGEMV_MAX_SEG 6
#define HGEMV_NORM_MAX_K 4096           // rms_norm_kernel's single-pass regime (K / 4 <= 1024 threads)

#include "hgemv_norm.cuh"

// One column tile (cb) of one weight. partial and ctr point at this weight's own columns / tiles;
// pstride is the row stride of partial (the weight's N, or all segments' tile columns). Columns
// n_st..N-1 (padding a Linear trims from its output) are read but not stored
template <int M, bool NORM = false>
__device__ __forceinline__ void hgemv_small_tile
(
    const half* __restrict__ x, int ldx,
    const half* __restrict__ w, int K, int N, int n_st,
    void* __restrict__ y, int ldy, bool out_f32,
    float* __restrict__ partial, int pstride,
    int* __restrict__ ctr,
    int cb,
    const HgemvNorm* nrm = nullptr
)
{
    __shared__ float sx[M][HGEMV_KC];
    __shared__ float red[HGEMV_WARPS][M][HGEMV_CT];
    __shared__ int last;
    const int kb = blockIdx.y, ksplit = gridDim.y;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int rg = lane >> 3, c8 = (lane & 7) * 8;
    const int n0 = cb * HGEMV_CT + c8;
    const int k0 = kb * HGEMV_KC, kc = min(K, k0 + HGEMV_KC) - k0;
    const bool col_ok = n0 < N;

    // Every weight load of the thread first (one DRAM round trip per block), then the x slice
    uint4 wv[HGEMV_R];
    #pragma unroll
    for (int r = 0; r < HGEMV_R; ++r)
    {
        int k = warp * 4 + rg + r * HGEMV_RPI;
        wv[r] = (col_ok && k < kc) ? __ldcs(reinterpret_cast<const uint4*>(w + (size_t) (k0 + k) * N + n0)) : make_uint4(0, 0, 0, 0);
    }
    if constexpr (NORM)
        hgemv_norm_stage<M>(x, ldx, K, k0, kc, *nrm, sx, t, warp, lane);
    else
        for (int i = t; i < M * HGEMV_KC; i += 256)
        {
            int m = i / HGEMV_KC, kk = i - m * HGEMV_KC;
            sx[m][kk] = kk < kc ? __half2float(x[(size_t) m * ldx + k0 + kk]) : 0.0f;
        }
    __syncthreads();

    float acc[M][8];
    #pragma unroll
    for (int m = 0; m < M; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;

    #pragma unroll
    for (int r = 0; r < HGEMV_R; ++r)
    {
        int k = warp * 4 + rg + r * HGEMV_RPI;
        const half2* h = reinterpret_cast<const half2*>(&wv[r]);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float2 f = __half22float2(h[j]); wf[2 * j] = f.x; wf[2 * j + 1] = f.y; }
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            float xv = sx[m][k];
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[m][j] = __fmaf_rn(xv, wf[j], acc[m][j]);
        }
    }

    // Row groups of a warp (lanes l, l + 8, l + 16, l + 24): (g0 + g2) + (g1 + g3)
    #pragma unroll
    for (int m = 0; m < M; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            float v = acc[m][j];
            v = __fadd_rn(v, __shfl_down_sync(0xffffffff, v, 16));
            v = __fadd_rn(v, __shfl_down_sync(0xffffffff, v, 8));
            acc[m][j] = v;
        }
    if (lane < 8)
        #pragma unroll
        for (int m = 0; m < M; ++m)
            #pragma unroll
            for (int j = 0; j < 8; ++j) red[warp][m][c8 + j] = acc[m][j];
    __syncthreads();

    for (int i = t; i < M * HGEMV_CT; i += 256)
    {
        int m = i / HGEMV_CT, c = i - m * HGEMV_CT, n = cb * HGEMV_CT + c;
        float s = red[0][m][c];
        #pragma unroll
        for (int q = 1; q < HGEMV_WARPS; ++q) s = __fadd_rn(s, red[q][m][c]);
        if (n < n_st)
        {
            if (ksplit == 1)
            {
                if (out_f32) ((float*) y)[(size_t) m * ldy + n] = s;
                else ((half*) y)[(size_t) m * ldy + n] = __float2half_rn(s);
            }
            else __stcg(partial + ((size_t) kb * M + m) * pstride + n, s);
        }
    }
    if (ksplit == 1) return;

    // Last block of the column tile adds the k-block partials in order
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(ctr + cb, 1) == ksplit - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int i = t; i < M * HGEMV_CT; i += 256)
    {
        int m = i / HGEMV_CT, c = i - m * HGEMV_CT, n = cb * HGEMV_CT + c;
        if (n >= n_st) continue;
        float s = __ldcg(partial + (size_t) m * pstride + n);
        for (int q = 1; q < ksplit; ++q) s = __fadd_rn(s, __ldcg(partial + ((size_t) q * M + m) * pstride + n));
        if (out_f32) ((float*) y)[(size_t) m * ldy + n] = s;
        else ((half*) y)[(size_t) m * ldy + n] = __float2half_rn(s);
    }
    if (t == 0) ctr[cb] = 0;
}

template <int M, bool OUT_F32>
__global__ __launch_bounds__(256) void hgemv_small_kernel
(
    const half* __restrict__ x, int ldx,
    const half* __restrict__ w, int K, int N,
    void* __restrict__ y, int ldy,
    float* __restrict__ partial,
    int* __restrict__ ctr
)
{
    hgemv_small_tile<M>(x, ldx, w, K, N, N, y, ldy, OUT_F32, partial, N, ctr, blockIdx.x);
}

struct HgemvSeg
{
    const half* w;
    void* y;
    int N;
    int n_st;                           // output columns stored (<= N: trimmed padding)
    int ldy;
    int tile0;                          // first column tile of the segment in the grid
    int out_f32;
};

struct HgemvMultiParams
{
    HgemvSeg seg[HGEMV_MAX_SEG];
    int nseg;
    int pstride;                        // partial row stride: all segments' tiles x HGEMV_CT
    HgemvNorm norm;                     // with NORM: x is the norm's input
};

template <int M, bool NORM>
__global__ __launch_bounds__(256) void hgemv_small_multi_kernel
(
    const half* __restrict__ x, int ldx, int K,
    const __grid_constant__ HgemvMultiParams p,
    float* __restrict__ partial,
    int* __restrict__ ctr
)
{
    const int gcb = blockIdx.x;
    int s = 0;
    #pragma unroll
    for (int i = 1; i < HGEMV_MAX_SEG; ++i)
        if (i < p.nseg && gcb >= p.seg[i].tile0) s = i;
    const HgemvSeg& g = p.seg[s];
    float* pp = partial ? partial + g.tile0 * HGEMV_CT : nullptr;
    int* cp = ctr ? ctr + g.tile0 : nullptr;
    hgemv_small_tile<M, NORM>(x, ldx, g.w, K, g.N, g.n_st, g.y, g.ldy, g.out_f32 != 0, pp, p.pstride, cp, gcb - g.tile0, &p.norm);
}

template <int M>
static void hgemv_small_launch
(
    dim3 grid, cudaStream_t stream, const half* x, int ldx, const half* w, int K, int N,
    void* y, int ldy, bool f32, float* partial, int* ctr
)
{
    if (f32) hgemv_small_kernel<M, true><<<grid, 256, 0, stream>>>(x, ldx, w, K, N, y, ldy, partial, ctr);
    else hgemv_small_kernel<M, false><<<grid, 256, 0, stream>>>(x, ldx, w, K, N, y, ldy, partial, ctr);
    cuda_check(cudaPeekAtLastError());
}

// Checks shared by both entry points: x (M, K) fp16 rows, M <= 4
static bool hgemv_x_ok(const at::Tensor& x)
{
    if (x.dim() != 2 || x.scalar_type() != at::kHalf || !x.is_cuda()) return false;
    const int64_t M = x.size(0), K = x.size(1);
    return M >= 1 && M <= HGEMV_MAX_M && K >= 1 && x.stride(1) == 1;
}

// One weight w (K, N) and its output y (M, N) for x, or (M, n <= N) with trim: false if hgemv cannot
// take them
static bool hgemv_wy_ok(const at::Tensor& x, const at::Tensor& w, const at::Tensor& y, bool trim = false)
{
    if (w.dim() != 2 || y.dim() != 2 || w.scalar_type() != at::kHalf) return false;
    if (y.scalar_type() != at::kFloat && y.scalar_type() != at::kHalf) return false;
    if (w.size(0) != x.size(1) || y.size(0) != x.size(0)) return false;
    if (trim ? (y.size(1) < 1 || y.size(1) > w.size(1)) : y.size(1) != w.size(1)) return false;
    if (y.stride(1) != 1 || !w.is_contiguous()) return false;
    if (w.size(1) % 8 != 0 || reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 != 0) return false;
    return x.device() == w.device() && x.device() == y.device();
}

// Scratch for ksplit > 1: partial >= ksplit * M * pstride floats, ctr >= tiles ints
static bool hgemv_scratch_ok(const at::Tensor& x, const at::Tensor& partial, const at::Tensor& ctr,
                             int64_t floats, int64_t tiles)
{
    if (partial.device() != x.device() || ctr.device() != x.device()) return false;
    if (partial.scalar_type() != at::kFloat || ctr.scalar_type() != at::kInt) return false;
    if (!partial.is_contiguous() || !ctr.is_contiguous()) return false;
    return floats <= partial.numel() && tiles <= ctr.numel();
}

bool hgemv_small
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor partial,
    at::Tensor ctr
)
{
    if (!hgemv_x_ok(x) || !hgemv_wy_ok(x, w, y)) return false;
    const bool f32 = y.scalar_type() == at::kFloat;
    const int M = (int) x.size(0), K = (int) x.size(1), N = (int) w.size(1);

    const int ksplit = (K + HGEMV_KC - 1) / HGEMV_KC;
    const int cbk = (N + HGEMV_CT - 1) / HGEMV_CT;
    float* pp = nullptr;
    int* cp = nullptr;
    if (ksplit > 1)
    {
        if (!hgemv_scratch_ok(x, partial, ctr, (int64_t) ksplit * M * N, cbk)) return false;
        pp = partial.data_ptr<float>();
        cp = ctr.data_ptr<int>();
    }
    if (ksplit > 65535) return false;

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid(cbk, ksplit);
    const half* xp = (const half*) x.data_ptr();
    const half* wp = (const half*) w.data_ptr();
    const int ldx = (int) x.stride(0), ldy = (int) y.stride(0);
    switch (M)
    {
        case 1: hgemv_small_launch<1>(grid, stream, xp, ldx, wp, K, N, y.data_ptr(), ldy, f32, pp, cp); break;
        case 2: hgemv_small_launch<2>(grid, stream, xp, ldx, wp, K, N, y.data_ptr(), ldy, f32, pp, cp); break;
        case 3: hgemv_small_launch<3>(grid, stream, xp, ldx, wp, K, N, y.data_ptr(), ldy, f32, pp, cp); break;
        default: hgemv_small_launch<4>(grid, stream, xp, ldx, wp, K, N, y.data_ptr(), ldy, f32, pp, cp); break;
    }
    return true;
}

static bool hgemv_small_multi_impl
(
    const at::Tensor& x,
    const std::vector<at::Tensor>& ws,
    const std::vector<at::Tensor>& ys,
    const at::Tensor& partial,
    const at::Tensor& ctr,
    const HgemvNorm* norm
)
{
    const int nseg = (int) ws.size();
    if (nseg < 1 || nseg > HGEMV_MAX_SEG || (int) ys.size() != nseg || !hgemv_x_ok(x)) return false;
    const int M = (int) x.size(0), K = (int) x.size(1);
    if (norm)
    {
        // half4 reads of every row: 8-byte aligned rows, K in the norm's single-pass regime
        if (K % 4 != 0 || K > HGEMV_NORM_MAX_K || x.stride(0) % 4 != 0) return false;
        if (reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 != 0) return false;
    }

    HgemvMultiParams p = {};
    if (norm) p.norm = *norm;
    int tiles = 0;
    for (int i = 0; i < nseg; ++i)
    {
        if (!hgemv_wy_ok(x, ws[i], ys[i], true)) return false;
        const int N = (int) ws[i].size(1);
        p.seg[i] = { (const half*) ws[i].data_ptr(), ys[i].data_ptr(), N, (int) ys[i].size(1), (int) ys[i].stride(0),
                     tiles, ys[i].scalar_type() == at::kFloat ? 1 : 0 };
        tiles += (N + HGEMV_CT - 1) / HGEMV_CT;
    }
    p.nseg = nseg;
    p.pstride = tiles * HGEMV_CT;

    const int ksplit = (K + HGEMV_KC - 1) / HGEMV_KC;
    float* pp = nullptr;
    int* cp = nullptr;
    if (ksplit > 1)
    {
        if (!hgemv_scratch_ok(x, partial, ctr, (int64_t) ksplit * M * p.pstride, tiles)) return false;
        pp = partial.data_ptr<float>();
        cp = ctr.data_ptr<int>();
    }
    if (ksplit > 65535) return false;

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    dim3 grid(tiles, ksplit);
    const half* xp = (const half*) x.data_ptr();
    const int ldx = (int) x.stride(0);
    #define HGEMV_MULTI(_m) \
        if (norm) hgemv_small_multi_kernel<_m, true><<<grid, 256, 0, stream>>>(xp, ldx, K, p, pp, cp); \
        else hgemv_small_multi_kernel<_m, false><<<grid, 256, 0, stream>>>(xp, ldx, K, p, pp, cp);
    switch (M)
    {
        case 1: HGEMV_MULTI(1) break;
        case 2: HGEMV_MULTI(2) break;
        case 3: HGEMV_MULTI(3) break;
        default: HGEMV_MULTI(4) break;
    }
    #undef HGEMV_MULTI
    cuda_check(cudaPeekAtLastError());
    return true;
}

bool hgemv_small_multi
(
    at::Tensor x,
    std::vector<at::Tensor> ws,
    std::vector<at::Tensor> ys,
    at::Tensor partial,
    at::Tensor ctr
)
{
    return hgemv_small_multi_impl(x, ws, ys, partial, ctr, nullptr);
}

bool hgemv_small_multi_norm
(
    at::Tensor x,
    std::vector<at::Tensor> ws,
    std::vector<at::Tensor> ys,
    at::Tensor partial,
    at::Tensor ctr,
    c10::optional<at::Tensor> norm_w,
    double eps,
    double bias,
    double scale
)
{
    if (!hgemv_x_ok(x)) return false;      // before x.size(1): a 1-D x must refuse, not raise
    HgemvNorm n = {};
    if (norm_w.has_value())
    {
        const at::Tensor& w = norm_w.value();
        if (w.dim() != 1 || w.numel() != x.size(1) || !w.is_contiguous() || w.device() != x.device()) return false;
        if (w.scalar_type() != at::kHalf && w.scalar_type() != at::kBFloat16) return false;
        if (reinterpret_cast<uintptr_t>(w.data_ptr()) % 8 != 0) return false;
        n.w = w.data_ptr();
        n.w_bf16 = w.scalar_type() == at::kBFloat16 ? 1 : 0;
    }
    n.eps = (float) eps;
    n.bias = (float) bias;
    n.scale = (float) scale;
    return hgemv_small_multi_impl(x, ws, ys, partial, ctr, &n);
}

#endif
