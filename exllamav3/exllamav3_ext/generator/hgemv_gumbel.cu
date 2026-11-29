#include <cuda_fp16.h>
#include "hgemv_gumbel.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include <curand_kernel.h>

#if defined(USE_ROCM)

bool hgemv_gumbel_argmax(const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
                         const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                         at::Tensor&, at::Tensor&, int, int) { return false; }
uintptr_t hgemv_gumbel_tp2_create(int, int) { return 0; }
void hgemv_gumbel_tp2_destroy(uintptr_t) {}
bool hgemv_gumbel_argmax_tp2(uintptr_t, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                             const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                             const c10::optional<at::Tensor>&, at::Tensor&, int) { return false; }

#else

#define HG_CT 64
#define HG_WARPS 8
#define HG_RPI 32
#define HG_TP2_MAX_M 8
#define HG_TP2_MAX_K 16384

namespace {

inline __device__ float hg_gumbel(float x)
{
    x = fminf(x, 0.99999994f);
    return -__logf(fmaxf(-__logf(fmaxf(x, 1e-20f)), 1e-20f));
}

inline __device__ unsigned long long hg_key(float v, int i)
{
    uint32_t u = __float_as_uint(v);
    if ((u << 1) == 0) u = 0;
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) u << 32) | (unsigned long long) (0xffffffffu - (uint32_t) i);
}

inline __device__ unsigned long long hg_warp_max(unsigned long long v)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        unsigned long long w = __shfl_down_sync(0xffffffffu, v, o);
        v = w > v ? w : v;
    }
    return v;
}

template <int M, int R_ROWS, bool COUPLED>
__global__ __launch_bounds__(256)
void hgemv_gumbel_tile_kernel
(
    const half* __restrict__ x, int ldx,
    const half* __restrict__ w, int K, int N, int64_t ldw,
    const float* __restrict__ inv_temp,
    const int64_t* __restrict__ seeds,
    const int* __restrict__ flag,
    unsigned long long* __restrict__ ws,
    int vocab_offset,
    int vocab_limit
)
{
    constexpr int KC = HG_RPI * R_ROWS;
    __shared__ float sx[M][KC];
    __shared__ float red[HG_WARPS][M][HG_CT];
    __shared__ unsigned long long sh_best[M][2];

    const int cb = blockIdx.x;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int rg = lane >> 3;
    const int c8 = (lane & 7) * 8;
    const int n0 = cb * HG_CT + c8;
    const bool col_ok = n0 < N;

    float acc[M][8];
    #pragma unroll
    for (int m = 0; m < M; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            acc[m][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += KC)
    {
        const int kc = min(K - k0, KC);

        uint4 wv[R_ROWS];
        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r)
        {
            const int k = warp * 4 + rg + r * HG_RPI;
            wv[r] = (col_ok && k < kc)
                ? __ldcs(reinterpret_cast<const uint4*>(w + (size_t) (k0 + k) * ldw + n0))
                : make_uint4(0, 0, 0, 0);
        }

        for (int i = t; i < M * KC; i += 256)
        {
            const int m = i / KC;
            const int k = i - m * KC;
            sx[m][k] = (k < kc) ? __half2float(x[(size_t) m * ldx + k0 + k]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < R_ROWS; ++r)
        {
            const int k = warp * 4 + rg + r * HG_RPI;
            const half2* h = reinterpret_cast<const half2*>(&wv[r]);
            float wf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float2 f = __half22float2(h[j]);
                wf[2 * j] = f.x;
                wf[2 * j + 1] = f.y;
            }
            #pragma unroll
            for (int m = 0; m < M; ++m)
            {
                const float xv = sx[m][k];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[m][j] = __fmaf_rn(xv, wf[j], acc[m][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < M; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            float v = acc[m][j];
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 16));
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 8));
            acc[m][j] = v;
        }

    if (lane < 8)
        #pragma unroll
        for (int m = 0; m < M; ++m)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                red[warp][m][c8 + j] = acc[m][j];
    __syncthreads();

    if (t < HG_CT)
    {
        const int n = cb * HG_CT + t;
        const int tok = vocab_offset + n;
        const bool valid = (n < N) && (tok < vocab_limit);
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            unsigned long long k = 0ull;
            if (valid)
            {
                float s = red[0][m][t];
                #pragma unroll
                for (int q = 1; q < HG_WARPS; ++q)
                    s = __fadd_rn(s, red[q][m][t]);
                if constexpr (COUPLED)
                {
                    if (flag[m] != 0)
                    {
                        curandStatePhilox4_32_10_t rng;
                        curand_init((uint32_t) seeds[m], (uint64_t) tok, 0, &rng);
                        s = s * inv_temp[m] + hg_gumbel(curand_uniform(&rng));
                    }
                }
                k = hg_key(s, tok);
            }
            k = hg_warp_max(k);
            if (lane == 0) sh_best[m][warp] = k;
        }
    }
    __syncthreads();

    if (t < M)
    {
        unsigned long long b0 = sh_best[t][0];
        unsigned long long b1 = sh_best[t][1];
        unsigned long long best = b0 > b1 ? b0 : b1;
        if (best != 0ull) atomicMax(ws + t, best);
    }
}

__global__ void hgemv_gumbel_final_kernel
(
    const unsigned long long* __restrict__ ws,
    int64_t* __restrict__ out,
    int rows
)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    out[r] = (int64_t) (0xffffffffu - (uint32_t) (ws[r] & 0xffffffffull));
}

__global__ void hgemv_gumbel_tp2_final_kernel
(
    const unsigned long long* __restrict__ ws0,
    const unsigned long long* __restrict__ ws1,
    int64_t* __restrict__ out,
    int rows
)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    unsigned long long a = ws0[r];
    unsigned long long b = ws1[r];
    unsigned long long best = a > b ? a : b;
    out[r] = (int64_t) (0xffffffffu - (uint32_t) (best & 0xffffffffull));
}

static void launch_partial
(
    int M, bool coupled,
    const half* x, int ldx,
    const half* w, int K, int N, int64_t ldw,
    const float* it, const int64_t* sd, const int* fl,
    unsigned long long* ws,
    int vocab_offset, int vocab_limit,
    cudaStream_t stream
)
{
    int blocks = CEIL_DIVIDE(N, HG_CT);
    #define DISPATCH_M(MM, RR) \
        if (coupled) \
            hgemv_gumbel_tile_kernel<MM, RR, true><<<blocks, 256, 0, stream>>>( \
                x, ldx, w, K, N, ldw, it, sd, fl, ws, vocab_offset, vocab_limit); \
        else \
            hgemv_gumbel_tile_kernel<MM, RR, false><<<blocks, 256, 0, stream>>>( \
                x, ldx, w, K, N, ldw, nullptr, nullptr, nullptr, ws, vocab_offset, vocab_limit); \
        break;
    switch (M)
    {
        case 1: DISPATCH_M(1, 8)
        case 2: DISPATCH_M(2, 8)
        case 3: DISPATCH_M(3, 8)
        case 4: DISPATCH_M(4, 8)
        case 5: DISPATCH_M(5, 4)
        case 6: DISPATCH_M(6, 4)
        case 7: DISPATCH_M(7, 4)
        case 8: DISPATCH_M(8, 4)
        default: TORCH_CHECK(false, "hgemv_gumbel: M must be in 1..8");
    }
    #undef DISPATCH_M
    cuda_check(cudaPeekAtLastError());
}

struct HgemvTp2Handle
{
    int dev0 = -1;
    int dev1 = -1;
    cudaStream_t s0 = nullptr;
    cudaEvent_t e_go = nullptr;
    cudaEvent_t e_done = nullptr;
    // Raw cudaMalloc P2P buffers (guaranteed peer-accessible even under PyTorch expandable_segments VMM)
    half* x0_p2p = nullptr;
    int64_t* meta0_p2p = nullptr;
    unsigned long long* ws0_p2p = nullptr;
    unsigned long long* ws0_on_1_p2p = nullptr;
    unsigned long long* ws1_p2p = nullptr;
};

static bool enable_peer_checked(int a, int b)
{
    c10::cuda::CUDAGuard guard(a);
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, a, b) != cudaSuccess || !can)
    {
        cudaGetLastError();
        return false;
    }
    cudaError_t err = cudaDeviceEnablePeerAccess(b, 0);
    if (err == cudaErrorPeerAccessAlreadyEnabled)
    {
        cudaGetLastError();
        return true;
    }
    if (err != cudaSuccess)
    {
        cudaGetLastError();
        return false;
    }
    return true;
}

static void free_tp2_handle(HgemvTp2Handle* h, bool sync_devices)
{
    if (!h) return;
    if (sync_devices)
    {
        if (h->dev1 >= 0) { c10::cuda::CUDAGuard g1(h->dev1); cudaDeviceSynchronize(); }
        if (h->dev0 >= 0) { c10::cuda::CUDAGuard g0(h->dev0); if (h->s0) cudaStreamSynchronize(h->s0); else cudaDeviceSynchronize(); }
    }
    if (h->dev0 >= 0)
    {
        c10::cuda::CUDAGuard g0(h->dev0);
        if (h->ws0_p2p) cudaFree(h->ws0_p2p);
        if (h->meta0_p2p) cudaFree(h->meta0_p2p);
        if (h->x0_p2p) cudaFree(h->x0_p2p);
        if (h->e_done) cudaEventDestroy(h->e_done);
        if (h->s0) cudaStreamDestroy(h->s0);
    }
    if (h->dev1 >= 0)
    {
        c10::cuda::CUDAGuard g1(h->dev1);
        if (h->ws1_p2p) cudaFree(h->ws1_p2p);
        if (h->ws0_on_1_p2p) cudaFree(h->ws0_on_1_p2p);
        if (h->e_go) cudaEventDestroy(h->e_go);
    }
    delete h;
}

static bool validate_coupled
(
    const c10::optional<at::Tensor>& inv_temp,
    const c10::optional<at::Tensor>& seeds,
    const c10::optional<at::Tensor>& flag,
    int M, at::Device dev,
    const float*& it_p, const int64_t*& sd_p, const int*& fl_p
)
{
    TORCH_CHECK(seeds.has_value() && seeds->defined() && flag.has_value() && flag->defined(),
                "hgemv_gumbel: coupled mode requires inv_temp, seeds, flag");
    TORCH_CHECK(inv_temp->is_cuda() && seeds->is_cuda() && flag->is_cuda(),
                "hgemv_gumbel: coupled tensors must be CUDA");
    TORCH_CHECK(inv_temp->device() == dev && seeds->device() == dev && flag->device() == dev,
                "hgemv_gumbel: coupled tensors must be on x.device");
    TORCH_CHECK_DTYPE((*inv_temp), kFloat);
    TORCH_CHECK_DTYPE((*seeds), kLong);
    TORCH_CHECK_DTYPE((*flag), kInt);
    TORCH_CHECK(inv_temp->is_contiguous() && seeds->is_contiguous() && flag->is_contiguous(),
                "hgemv_gumbel: coupled tensors must be contiguous");
    TORCH_CHECK(inv_temp->numel() >= M && seeds->numel() >= M && flag->numel() >= M,
                "hgemv_gumbel: coupled tensors too small for M");
    it_p = (const float*) inv_temp->data_ptr();
    sd_p = (const int64_t*) seeds->data_ptr();
    fl_p = (const int*) flag->data_ptr();
    return true;
}

} // namespace

bool hgemv_gumbel_argmax
(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& inv_temp,
    const c10::optional<at::Tensor>& seeds,
    const c10::optional<at::Tensor>& flag,
    at::Tensor& ws,
    at::Tensor& out,
    int vocab_size,
    int vocab_offset
)
{
    if (!x.is_cuda() || !w.is_cuda() || !ws.is_cuda() || !out.is_cuda()) return false;
    if (w.device() != x.device() || ws.device() != x.device() || out.device() != x.device()) return false;
    if (x.dim() != 2 || w.dim() != 2) return false;
    int M = (int) x.size(0);
    int K = (int) x.size(1);
    int N = (int) w.size(1);
    if (M < 1 || M > 8 || K <= 0 || N <= 0 || w.size(0) != K) return false;
    if ((N & 7) != 0 || (w.stride(0) & 7) != 0 || (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15) != 0) return false;
    if (x.scalar_type() != at::kHalf || w.scalar_type() != at::kHalf) return false;
    if (!x.is_contiguous() || w.stride(1) != 1) return false;
    if (vocab_offset < 0 || vocab_size <= vocab_offset) return false;
    TORCH_CHECK_DTYPE(ws, kLong);
    TORCH_CHECK_DTYPE(out, kLong);
    TORCH_CHECK(ws.is_contiguous() && out.is_contiguous() && ws.numel() >= M && out.numel() >= M,
                "hgemv_gumbel_argmax: ws and out must be contiguous int64 with numel >= M");

    bool coupled = inv_temp.has_value() && inv_temp->defined();
    const float* it_p = nullptr;
    const int64_t* sd_p = nullptr;
    const int* fl_p = nullptr;
    if (coupled) validate_coupled(inv_temp, seeds, flag, M, x.device(), it_p, sd_p, fl_p);

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    cuda_check(cudaMemsetAsync(ws.data_ptr(), 0, (size_t) M * sizeof(unsigned long long), stream));
    launch_partial(
        M, coupled,
        (const half*) x.data_ptr(), (int) x.stride(0),
        (const half*) w.data_ptr(), K, N, w.stride(0),
        it_p, sd_p, fl_p,
        (unsigned long long*) ws.data_ptr(),
        vocab_offset, vocab_size, stream
    );
    hgemv_gumbel_final_kernel<<<1, 32, 0, stream>>>(
        (const unsigned long long*) ws.data_ptr(), (int64_t*) out.data_ptr(), M
    );
    cuda_check(cudaPeekAtLastError());
    return true;
}

uintptr_t hgemv_gumbel_tp2_create(int dev0, int dev1)
{
    if (dev0 < 0 || dev1 < 0 || dev0 == dev1) return 0;
    if (!enable_peer_checked(dev0, dev1) || !enable_peer_checked(dev1, dev0)) return 0;
    auto* h = new HgemvTp2Handle();
    h->dev0 = dev0;
    h->dev1 = dev1;
    try
    {
        {
            c10::cuda::CUDAGuard g0(dev0);
            cuda_check(cudaStreamCreateWithFlags(&h->s0, cudaStreamNonBlocking));
            cuda_check(cudaEventCreateWithFlags(&h->e_done, cudaEventDisableTiming));
            cuda_check(cudaMalloc(&h->x0_p2p, (size_t) HG_TP2_MAX_M * HG_TP2_MAX_K * sizeof(half)));
            cuda_check(cudaMalloc(&h->meta0_p2p, 64 * sizeof(int64_t)));
            cuda_check(cudaMalloc(&h->ws0_p2p, HG_TP2_MAX_M * sizeof(unsigned long long)));
        }
        {
            c10::cuda::CUDAGuard g1(dev1);
            cuda_check(cudaEventCreateWithFlags(&h->e_go, cudaEventDisableTiming));
            cuda_check(cudaMalloc(&h->ws0_on_1_p2p, HG_TP2_MAX_M * sizeof(unsigned long long)));
            cuda_check(cudaMalloc(&h->ws1_p2p, HG_TP2_MAX_M * sizeof(unsigned long long)));
        }
    }
    catch (...)
    {
        free_tp2_handle(h, false);
        throw;
    }
    return reinterpret_cast<uintptr_t>(h);
}

void hgemv_gumbel_tp2_destroy(uintptr_t handle)
{
    if (!handle) return;
    free_tp2_handle(reinterpret_cast<HgemvTp2Handle*>(handle), true);
}

bool hgemv_gumbel_argmax_tp2
(
    uintptr_t handle,
    const at::Tensor& x1,
    const at::Tensor& w0,
    const at::Tensor& w1,
    const c10::optional<at::Tensor>& inv_temp1,
    const c10::optional<at::Tensor>& seeds1,
    const c10::optional<at::Tensor>& flag1,
    at::Tensor& out1,
    int vocab_size
)
{
    if (!handle || !x1.is_cuda() || !w0.is_cuda() || !w1.is_cuda() || !out1.is_cuda()) return false;
    if (x1.dim() != 2 || w0.dim() != 2 || w1.dim() != 2) return false;
    auto* h = reinterpret_cast<HgemvTp2Handle*>(handle);
    int M = (int) x1.size(0);
    int K = (int) x1.size(1);
    int N0 = (int) w0.size(1);
    int N1 = (int) w1.size(1);
    if (M < 1 || M > HG_TP2_MAX_M || K <= 0 || K > HG_TP2_MAX_K || N0 <= 0 || N1 <= 0) return false;
    if (w0.size(0) != K || w1.size(0) != K || vocab_size <= 0) return false;
    if ((N0 & 7) != 0 || (N1 & 7) != 0 || (w0.stride(0) & 7) != 0 || (w1.stride(0) & 7) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w0.data_ptr()) & 15) != 0 || (reinterpret_cast<uintptr_t>(w1.data_ptr()) & 15) != 0) return false;
    if (x1.scalar_type() != at::kHalf || w0.scalar_type() != at::kHalf || w1.scalar_type() != at::kHalf) return false;
    if (!x1.is_contiguous() || w0.stride(1) != 1 || w1.stride(1) != 1) return false;
    if (x1.device().index() != h->dev1 || w0.device().index() != h->dev0 || w1.device().index() != h->dev1 || out1.device().index() != h->dev1) return false;
    TORCH_CHECK_DTYPE(out1, kLong);
    TORCH_CHECK(out1.is_contiguous() && out1.numel() >= M,
                "hgemv_gumbel_argmax_tp2: out1 must be contiguous int64 with numel >= M");

    bool coupled = inv_temp1.has_value() && inv_temp1->defined();
    const float* it1_p = nullptr;
    const int64_t* sd1_p = nullptr;
    const int* fl1_p = nullptr;
    float* it0_p = nullptr;
    int64_t* sd0_p = nullptr;
    int* fl0_p = nullptr;
    if (coupled)
    {
        validate_coupled(inv_temp1, seeds1, flag1, M, x1.device(), it1_p, sd1_p, fl1_p);
        int64_t* m0 = h->meta0_p2p;
        sd0_p = m0;
        it0_p = reinterpret_cast<float*>(m0 + 16);
        fl0_p = reinterpret_cast<int*>(m0 + 32);
    }

    c10::cuda::CUDAGuard g1(h->dev1);
    cudaStream_t s1 = at::cuda::getCurrentCUDAStream(h->dev1).stream();

    cuda_check(cudaMemcpyAsync(h->x0_p2p, x1.data_ptr(), (size_t) M * K * sizeof(half), cudaMemcpyDefault, s1));
    if (coupled)
    {
        cuda_check(cudaMemcpyAsync(sd0_p, sd1_p, (size_t) M * sizeof(int64_t), cudaMemcpyDefault, s1));
        cuda_check(cudaMemcpyAsync(it0_p, it1_p, (size_t) M * sizeof(float), cudaMemcpyDefault, s1));
        cuda_check(cudaMemcpyAsync(fl0_p, fl1_p, (size_t) M * sizeof(int), cudaMemcpyDefault, s1));
    }
    cuda_check(cudaEventRecord(h->e_go, s1));

    {
        c10::cuda::CUDAGuard g0(h->dev0);
        cuda_check(cudaStreamWaitEvent(h->s0, h->e_go, 0));
        cuda_check(cudaMemsetAsync(h->ws0_p2p, 0, (size_t) M * sizeof(unsigned long long), h->s0));
        launch_partial(
            M, coupled,
            h->x0_p2p, K,
            (const half*) w0.data_ptr(), K, N0, w0.stride(0),
            it0_p, sd0_p, fl0_p,
            h->ws0_p2p,
            0, min(vocab_size, N0), h->s0
        );
        cuda_check(cudaMemcpyAsync(h->ws0_on_1_p2p, h->ws0_p2p, (size_t) M * sizeof(unsigned long long), cudaMemcpyDefault, h->s0));
        cuda_check(cudaEventRecord(h->e_done, h->s0));
    }

    cuda_check(cudaMemsetAsync(h->ws1_p2p, 0, (size_t) M * sizeof(unsigned long long), s1));
    if (vocab_size > N0)
    {
        launch_partial(
            M, coupled,
            (const half*) x1.data_ptr(), (int) x1.stride(0),
            (const half*) w1.data_ptr(), K, N1, w1.stride(0),
            it1_p, sd1_p, fl1_p,
            h->ws1_p2p,
            N0, vocab_size, s1
        );
    }
    cuda_check(cudaStreamWaitEvent(s1, h->e_done, 0));
    hgemv_gumbel_tp2_final_kernel<<<1, 32, 0, s1>>>(
        h->ws0_on_1_p2p,
        h->ws1_p2p,
        (int64_t*) out1.data_ptr(), M
    );
    cuda_check(cudaPeekAtLastError());
    return true;
}

#endif
