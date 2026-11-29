#include <cuda_fp16.h>
#include "gumbel_rows.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include <curand_kernel.h>

#define GR_THREADS 256
#define GR_PER_THREAD 8
#define GR_MAX_BLOCKS 64

namespace {

// Same transform as gumbel() in gumbel.cu and fs_gumbel() in sampling_fused.cu
inline __device__ float gr_gumbel(float x)
{
    x = fminf(x, 0.99999994f);  // Largest float32 < 1.0
    return -__logf(fmaxf(-__logf(fmaxf(x, 1e-20)), 1e-20));
}

inline __device__ float gr_to_float(half x) { return __half2float(x); }
inline __device__ float gr_to_float(float x) { return x; }

// Key ordered by value, then by the lower index (fused_sampler's fs_amax_first rule, which
// compares floats: -0.0 ties +0.0, so the sign of zero is cleared on the bits, which fast math
// cannot fold away). Every key is > 0, so a zeroed slot loses to any element
inline __device__ unsigned long long gr_key(float v, int i)
{
    uint32_t u = __float_as_uint(v);
    if ((u << 1) == 0) u = 0;
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) u << 32) | (unsigned long long) (0xffffffffu - (uint32_t) i);
}

inline __device__ unsigned long long gr_warp_max(unsigned long long v)
{
    for (int o = 16; o > 0; o >>= 1)
    {
        unsigned long long w = __shfl_down_sync(0xffffffff, v, o);
        v = w > v ? w : v;
    }
    return v;
}

template <typename T>
__global__ __launch_bounds__(GR_THREADS)
void gumbel_argmax_rows_kernel
(
    const T* __restrict__ logits,           // (R, row_stride)
    const float* __restrict__ inv_temp,     // (R,)
    const int64_t* __restrict__ seeds,      // (R,), low 32 bits used
    const int* __restrict__ flag,           // (R,)
    unsigned long long* __restrict__ ws,    // (R,), zeroed
    const int64_t* __restrict__ cols,       // optional (size,) vocab ids (-1 skipped)
    const int64_t row_stride,
    const int size
)
{
    int row = blockIdx.y;
    const T* rl = logits + row * row_stride;
    const bool noise = flag[row] != 0;
    const float it = inv_temp[row];
    const uint32_t random = (uint32_t) seeds[row];

    unsigned long long best = 0;
    for (int i = blockIdx.x * GR_THREADS + threadIdx.x; i < size; i += gridDim.x * GR_THREADS)
    {
        int64_t tok = cols ? cols[i] : (int64_t) i;
        if (tok < 0) continue;
        float v = gr_to_float(rl[i]);
        if (noise)
        {
            // Philox keyed on (random, token id): the row-0 stream of fused_sampler
            curandStatePhilox4_32_10_t rng;
            curand_init(random, (uint64_t) tok, 0, &rng);
            v = v * it + gr_gumbel(curand_uniform(&rng));
        }
        unsigned long long k = gr_key(v, (int) tok);
        best = k > best ? k : best;
    }

    __shared__ unsigned long long sh[GR_THREADS / 32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    best = gr_warp_max(best);
    if (lane == 0) sh[warp] = best;
    __syncthreads();
    if (warp == 0)
    {
        best = lane < GR_THREADS / 32 ? sh[lane] : 0ull;
        best = gr_warp_max(best);
        if (lane == 0) atomicMax(ws + row, best);
    }
}

__global__ void gumbel_argmax_rows_final
(
    const unsigned long long* __restrict__ ws,
    int64_t* __restrict__ out,
    const int rows
)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    out[r] = (int64_t) (0xffffffffu - (uint32_t) (ws[r] & 0xffffffffull));
}

}  // namespace

void gumbel_argmax_rows
(
    const at::Tensor& logits,
    const at::Tensor& inv_temp,
    const at::Tensor& seeds,
    const at::Tensor& flag,
    at::Tensor& ws,
    at::Tensor& out,
    int size,
    const c10::optional<at::Tensor>& cols
)
{
    const at::cuda::OptionalCUDAGuard device_guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(logits.dim() == 2, "logits must be (rows, dim)");
    TORCH_CHECK(logits.stride(1) == 1, "logits rows must be contiguous");
    TORCH_CHECK(logits.dtype() == at::kHalf || logits.dtype() == at::kFloat, "logits must be half or float");
    TORCH_CHECK_DTYPE(inv_temp, kFloat);
    TORCH_CHECK_DTYPE(seeds, kLong);
    TORCH_CHECK_DTYPE(flag, kInt);
    TORCH_CHECK_DTYPE(ws, kLong);
    TORCH_CHECK_DTYPE(out, kLong);
    int rows = logits.size(0);
    TORCH_CHECK(inv_temp.numel() == rows && seeds.numel() == rows && flag.numel() == rows &&
                ws.numel() == rows && out.numel() == rows, "one inv_temp, seed, flag, ws and out per row");
    TORCH_CHECK(inv_temp.is_contiguous() && seeds.is_contiguous() && flag.is_contiguous() &&
                ws.is_contiguous() && out.is_contiguous(), "row tensors must be contiguous");
    TORCH_CHECK(size > 0 && size <= logits.size(1), "size must be in 1..dim");
    const int64_t* cols_ptr = nullptr;
    if (cols.has_value() && cols->defined())
    {
        TORCH_CHECK_DTYPE((*cols), kLong);
        TORCH_CHECK(cols->is_contiguous() && cols->numel() >= size, "cols must be contiguous int64 >= size");
        cols_ptr = (const int64_t*) cols->data_ptr();
    }
    if (!rows) return;

    cuda_check(cudaMemsetAsync(ws.data_ptr(), 0, rows * sizeof(unsigned long long), stream));
    int blocks = CEIL_DIVIDE(size, GR_THREADS * GR_PER_THREAD);
    if (blocks > GR_MAX_BLOCKS) blocks = GR_MAX_BLOCKS;
    dim3 grid(blocks, rows);

    if (logits.dtype() == at::kHalf)
        gumbel_argmax_rows_kernel<half><<<grid, GR_THREADS, 0, stream>>>
        (
            (const half*) logits.data_ptr(), (const float*) inv_temp.data_ptr(),
            (const int64_t*) seeds.data_ptr(), (const int*) flag.data_ptr(),
            (unsigned long long*) ws.data_ptr(), cols_ptr, logits.stride(0), size
        );
    else
        gumbel_argmax_rows_kernel<float><<<grid, GR_THREADS, 0, stream>>>
        (
            (const float*) logits.data_ptr(), (const float*) inv_temp.data_ptr(),
            (const int64_t*) seeds.data_ptr(), (const int*) flag.data_ptr(),
            (unsigned long long*) ws.data_ptr(), cols_ptr, logits.stride(0), size
        );
    cuda_check(cudaPeekAtLastError());

    gumbel_argmax_rows_final<<<CEIL_DIVIDE(rows, 32), 32, 0, stream>>>
    (
        (const unsigned long long*) ws.data_ptr(), (int64_t*) out.data_ptr(), rows
    );
    cuda_check(cudaPeekAtLastError());
}
