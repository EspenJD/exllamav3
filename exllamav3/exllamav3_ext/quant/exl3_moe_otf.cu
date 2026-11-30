#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <map>

#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_moe_otf.cuh"
#include "exl3_moe_common.cuh"
#include "exl3_devctx.cuh"
#include "exl3_dq.cuh"
#include "hadamard_inner.cuh"
#include "bits_k.cuh"

#if !defined(USE_ROCM)

#define OTF_EPI_GATE 0
#define OTF_EPI_UP_GUAD 1
#define OTF_EPI_DOWN_OUT 2

// Flat tile descriptors (3 int32 each): (expert_idx, row_start, m_len)
// Workspace layout in tile_ws (int32):
//   [0] = n128, [1] = n64, [2] = n32
//   [4 .. 4 + 3*max_t128 - 1]                           = tiles_128 (m_len in 65..128)
//   [4 + 3*max_t128 .. 4 + 3*(max_t128+max_t64) - 1]    = tiles_64  (m_len in 33..64)
//   [4 + 3*(max_t128+max_t64) ..]                       = tiles_32  (m_len in 1..32)

int64_t exl3_moe_otf_ws_ints(int64_t num_experts, int64_t max_assignments)
{
    int64_t max_t128 = (max_assignments + 127) / 128 + num_experts;
    int64_t max_t64  = num_experts + (max_assignments + 63) / 64;
    int64_t max_t32  = num_experts;
    return 4 + 3 * (max_t128 + max_t64 + max_t32);
}

// Parallel 512-thread CUDA-graph-safe tile builder (~3 us vs 170 us serial!)
__global__ void exl3_moe_otf_build_tiles_kernel
(
    const int64_t* __restrict__ expert_count,
    const int64_t* __restrict__ expert_order,
    const int64_t* __restrict__ expert_start,
    int* __restrict__ tile_ws,
    const int num_experts,
    const int max_t128,
    const int max_t64
)
{
    // Works for any num_experts (handles chunks of 512 if >512)
    __shared__ int s_tot[3];
    __shared__ int s_wsum[3][16];
    const int tid = threadIdx.x;  // 0..511
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < 3) s_tot[tid] = 0;
    __syncthreads();

    int* t128 = tile_ws + 4;
    int* t64  = t128 + 3 * max_t128;
    int* t32  = t64  + 3 * max_t64;

    for (int base_oi = 0; base_oi < num_experts; base_oi += 512)
    {
        const int oi = base_oi + tid;
        int e = -1, cnt = 0, start = 0;
        int c128 = 0, c64 = 0, c32 = 0;
        if (oi < num_experts)
        {
            e = (int)expert_order[oi];
            cnt = (int)expert_count[e];
            if (cnt > 0)
            {
                start = (int)expert_start[e];
                int rem = cnt;
                while (rem > 64) { c128++; rem -= MIN(128, rem); }
                if (rem > 32) c64 = 1;
                else if (rem > 0) c32 = 1;
            }
        }

        // Inclusive warp scan for c128, c64, c32
        int p128 = c128, p64 = c64, p32 = c32;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1)
        {
            int v0 = __shfl_up_sync(0xffffffff, p128, d);
            int v1 = __shfl_up_sync(0xffffffff, p64,  d);
            int v2 = __shfl_up_sync(0xffffffff, p32,  d);
            if (lane >= d) { p128 += v0; p64 += v1; p32 += v2; }
        }
        if (lane == 31)
        {
            s_wsum[0][wid] = p128;
            s_wsum[1][wid] = p64;
            s_wsum[2][wid] = p32;
        }
        __syncthreads();

        // Warp 0 scans the 16 warp sums
        if (wid == 0)
        {
            int w0 = (lane < 16) ? s_wsum[0][lane] : 0;
            int w1 = (lane < 16) ? s_wsum[1][lane] : 0;
            int w2 = (lane < 16) ? s_wsum[2][lane] : 0;
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1)
            {
                int a0 = __shfl_up_sync(0xffffffff, w0, d);
                int a1 = __shfl_up_sync(0xffffffff, w1, d);
                int a2 = __shfl_up_sync(0xffffffff, w2, d);
                if (lane >= d) { w0 += a0; w1 += a1; w2 += a2; }
            }
            if (lane < 16)
            {
                s_wsum[0][lane] = w0;
                s_wsum[1][lane] = w1;
                s_wsum[2][lane] = w2;
            }
        }
        __syncthreads();

        int o128 = s_tot[0] + (wid > 0 ? s_wsum[0][wid - 1] : 0) + (p128 - c128);
        int o64  = s_tot[1] + (wid > 0 ? s_wsum[1][wid - 1] : 0) + (p64  - c64);
        int o32  = s_tot[2] + (wid > 0 ? s_wsum[2][wid - 1] : 0) + (p32  - c32);

        if (cnt > 0)
        {
            int off = 0;
            while (cnt - off > 64)
            {
                int len = MIN(128, cnt - off);
                t128[3 * o128 + 0] = e;
                t128[3 * o128 + 1] = start + off;
                t128[3 * o128 + 2] = len;
                o128++;
                off += len;
            }
            int rem = cnt - off;
            if (rem > 32)
            {
                t64[3 * o64 + 0] = e;
                t64[3 * o64 + 1] = start + off;
                t64[3 * o64 + 2] = rem;
            }
            else if (rem > 0)
            {
                t32[3 * o32 + 0] = e;
                t32[3 * o32 + 1] = start + off;
                t32[3 * o32 + 2] = rem;
            }
        }
        __syncthreads();
        if (tid < 3) s_tot[tid] += s_wsum[tid][15];
        __syncthreads();
    }

    if (tid < 3) tile_ws[tid] = s_tot[tid];
}

// Flat zero-barrier gather + input Hadamard (gate & up) over all tiles in t128 + t64 + t32
__global__ __launch_bounds__(256, 2)
void exl3_moe_otf_gather_had_kernel
(
    const half* __restrict__ hidden_state,
    half* __restrict__ temp_state_g,
    half* __restrict__ temp_state_u,
    const half** __restrict__ gate_suh,
    const half** __restrict__ up_suh,
    const int64_t* __restrict__ token_sorted,
    const int* __restrict__ tile_ws,
    const int max_t128,
    const int max_t64,
    const int hidden_dim,
    const bool gated
)
{
    const int n128 = tile_ws[0];
    const int n64  = tile_ws[1];
    const int n32  = tile_ws[2];
    const int total_m_tiles = n128 + n64 + n32;
    const int* t128 = tile_ws + 4;
    const int* t64  = t128 + 3 * max_t128;
    const int* t32  = t64  + 3 * max_t64;

    const int warp_id = threadIdx.x >> 5;
    const int warps_per_token = hidden_dim >> 7;  // hidden_dim / 128

    for (int tid = blockIdx.x; tid < total_m_tiles; tid += gridDim.x)
    {
        const int* desc;
        if (tid < n128)            desc = t128 + 3 * tid;
        else if (tid < n128 + n64) desc = t64  + 3 * (tid - n128);
        else                       desc = t32  + 3 * (tid - n128 - n64);

        const int e = desc[0];
        const int row_base = desc[1];
        const int m_len = desc[2];
        const half* g_suh = gate_suh[e];
        const half* u_suh = up_suh[e];
        const int total_w = m_len * warps_per_token;

        for (int w = warp_id; w < total_w; w += 8)
        {
            const int lr = w / warps_per_token;
            const int chunk = w % warps_per_token;
            const int row = row_base + lr;
            const int tok = (int)token_sorted[row];
            const half* in_ptr = hidden_state + (size_t)tok * hidden_dim + chunk * 128;
            const size_t out_off = (size_t)row * hidden_dim + chunk * 128;
            if (gated)
                had_hf_r_128_inner<true, false>(in_ptr, temp_state_g + out_off, g_suh + chunk * 128, 0.088388347648f);
            had_hf_r_128_inner<true, false>(in_ptr, temp_state_u + out_off, u_suh + chunk * 128, 0.088388347648f);
        }
    }
}

// Flat zero-spinlock on-the-fly EXL3 dequant + FP16->FP32 Tensor Core GEMM + Fused Hadamard SMEM epilogue!
// BM in {32, 64, 128}, BN = 128, BK = 32, STAGES = 3, 256 threads (8 warps, each warp owns 16 N-cols x BM rows).
template <int bits, int cb, int BM, int EPI_MODE>
__global__ __launch_bounds__(256, 2)
void exl3_moe_otf_gemm_kernel
(
    const half* __restrict__ A_all,           // (a_total, K)
    const uint16_t** __restrict__ B_ptrs,     // [num_experts] trellis ptrs
    half* __restrict__ C_half,                // (a_total, N) for EPI_GATE / EPI_UP_GUAD
    float* __restrict__ out_scratch,          // (a_total, N) for EPI_DOWN_OUT
    const int* __restrict__ tile_ws,
    const int max_t128,
    const int max_t64,
    const int size_k,
    const int size_n,
    const half** __restrict__ gate_svh_ptrs,
    const half** __restrict__ up_svh_ptrs,
    const half** __restrict__ down_suh_ptrs,
    const half** __restrict__ down_svh_ptrs,
    const half* __restrict__ weight_sorted,
    const float act_limit,
    const int act_function
)
{
    const int n_m_tiles = (BM == 128) ? tile_ws[0] : ((BM == 64) ? tile_ws[1] : tile_ws[2]);
    if (n_m_tiles <= 0) return;

    const int* tiles = (BM == 128)
        ? (tile_ws + 4)
        : ((BM == 64) ? (tile_ws + 4 + 3 * max_t128) : (tile_ws + 4 + 3 * (max_t128 + max_t64)));
    const int tiles_n = size_n >> 7;
    const int total_tiles = n_m_tiles * tiles_n;

    extern __shared__ uint8_t smem_raw[];
    constexpr int BK = 32;
    constexpr int BN = 128;
    constexpr int STAGES = 3;
    constexpr int TILE_U16 = 16 * bits;
    constexpr int TILE_U32 = TILE_U16 / 2;
    constexpr int B_I4_PER_TILE = TILE_U16 / 8;
    constexpr int B_TILES_STAGE = 16;
    constexpr int A_STAGE_I4 = BM * 4;
    constexpr int B_STAGE_I4 = B_TILES_STAGE * B_I4_PER_TILE;
    constexpr int M_BLKS = BM / 16;  // 8, 4, or 2

    int4* sh_a_base = reinterpret_cast<int4*>(smem_raw);
    int4* sh_b_base = sh_a_base + STAGES * A_STAGE_I4;
    half* sh_epi = reinterpret_cast<half*>(smem_raw + 4096);

    const int t = threadIdx.x;
    const int warp_id = t >> 5;
    const int lane_id = t & 31;

    const int num_kt = size_k / BK;
    const int blocks_n_full = size_n >> 4;
    const int sk_i4 = size_k >> 3;

    const int ar0 = t >> 2;
    const int ac  = t & 3;
    const int ac_swz0 = ac ^ ((ar0 >> 1) & 3);
    const int ac_swz1 = ac ^ (((ar0 + 64) >> 1) & 3);

    const int a_lr = lane_id & 15;
    const int a_lc = lane_id >> 4;

    const int4* A_i4 = reinterpret_cast<const int4*>(A_all);

    for (int tid = blockIdx.x; tid < total_tiles; tid += gridDim.x)
    {
        const int mt = tid / tiles_n;
        const int tn = tid % tiles_n;
        const int e        = tiles[3 * mt + 0];
        const int row_base = tiles[3 * mt + 1];
        const int m_len    = tiles[3 * mt + 2];
        const int n0       = tn * BN;
        const int n0_blk   = tn * 8;

        const uint16_t* B_e = B_ptrs[e];

        const int gm0 = row_base + MIN(ar0, m_len - 1);
        const int gm1 = row_base + MIN(ar0 + 64, m_len - 1);
        const int4* gA0 = A_i4 + (size_t)gm0 * sk_i4 + ac;
        const int4* gA1 = A_i4 + (size_t)gm1 * sk_i4 + ac;

        auto issue = [&](int kt, int st)
        {
            if (kt < num_kt)
            {
                int4* sA = sh_a_base + st * A_STAGE_I4;
                int4* sB = sh_b_base + st * B_STAGE_I4;
                const int koff = kt * 4;
                if constexpr (BM == 32)
                {
                    if (t < 128)
                        cp_async(sA + ar0 * 4 + ac_swz0, gA0 + koff);
                }
                else
                {
                    cp_async(sA + ar0 * 4 + ac_swz0, gA0 + koff);
                    if constexpr (BM == 128)
                        cp_async(sA + (ar0 + 64) * 4 + ac_swz1, gA1 + koff);
                }

                if (t < B_STAGE_I4)
                {
                    const int btile  = t / B_I4_PER_TILE;
                    const int bi4    = t % B_I4_PER_TILE;
                    const int bk_sub = btile >> 3;
                    const int bn_sub = btile & 7;
                    const int g_tile_idx = (kt * 2 + bk_sub) * blocks_n_full + (n0_blk + bn_sub);
                    const int4* gB = reinterpret_cast<const int4*>(B_e + (size_t)g_tile_idx * TILE_U16) + bi4;
                    cp_async(sB + t, gB);
                }
            }
            cp_async_fence();
        };

        FragC fc[M_BLKS][2];
        #pragma unroll
        for (int mi = 0; mi < M_BLKS; ++mi)
        {
            fc[mi][0] = {};
            fc[mi][1] = {};
        }

        issue(0, 0);
        issue(1, 1);

        for (int kt = 0; kt < num_kt; ++kt)
        {
            const int st  = kt % STAGES;
            const int nst = (kt + 2) % STAGES;
            cp_async_wait<1>();
            __syncthreads();
            issue(kt + 2, nst);

            const int4* sA = sh_a_base + st * A_STAGE_I4;
            const uint32_t* sB_u32 = reinterpret_cast<const uint32_t*>(sh_b_base + st * B_STAGE_I4);

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
            {
                const int kc = ks * 2;
                const uint32_t* tile_ptr = sB_u32 + (ks * 8 + warp_id) * TILE_U32;
                FragB fb0, fb1;
                dq_dispatch<bits, cb, false>(tile_ptr, lane_id << 3, fb0, fb1);

                #pragma unroll
                for (int mi = 0; mi < M_BLKS; ++mi)
                {
                    const int rr = mi * 16 + a_lr;
                    FragA fa;
                    ldsm4(fa, sA + rr * 4 + ((kc + a_lc) ^ ((rr >> 1) & 3)));
                    ptx_mma_m16n8k16(fa, fb0, fc[mi][0]);
                    ptx_mma_m16n8k16(fa, fb1, fc[mi][1]);
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        const int cr = lane_id >> 2;
        const int cc = (lane_id & 3) * 2;
        #pragma unroll
        for (int mi = 0; mi < M_BLKS; ++mi)
        {
            const int lr0 = mi * 16 + cr;
            const int lr1 = lr0 + 8;
            half* s0 = sh_epi + lr0 * 128 + warp_id * 16 + cc;
            half* s1 = sh_epi + lr1 * 128 + warp_id * 16 + cc;
            *reinterpret_cast<half2*>(s0)     = __floats2half2_rn(fc[mi][0][0], fc[mi][0][1]);
            *reinterpret_cast<half2*>(s0 + 8) = __floats2half2_rn(fc[mi][1][0], fc[mi][1][1]);
            *reinterpret_cast<half2*>(s1)     = __floats2half2_rn(fc[mi][0][2], fc[mi][0][3]);
            *reinterpret_cast<half2*>(s1 + 8) = __floats2half2_rn(fc[mi][1][2], fc[mi][1][3]);
        }
        __syncthreads();

        if constexpr (EPI_MODE == OTF_EPI_GATE)
        {
            for (int r = warp_id; r < m_len; r += 8)
            {
                half* dst = C_half + (size_t)(row_base + r) * size_n + n0;
                const half* src = sh_epi + r * 128;
                reinterpret_cast<half4*>(dst)[lane_id] = reinterpret_cast<const half4*>(src)[lane_id];
            }
        }
        else if constexpr (EPI_MODE == OTF_EPI_UP_GUAD)
        {
            const half* g_svh = gate_svh_ptrs[e] + n0;
            const half* u_svh = up_svh_ptrs[e] + n0;
            const half* d_suh = down_suh_ptrs[e] + n0;
            for (int r = warp_id; r < m_len; r += 8)
            {
                half* g_ptr = C_half + (size_t)(row_base + r) * size_n + n0;
                const half* u_ptr = sh_epi + r * 128;
                had_hf_r_128_guad_inner
                (
                    g_ptr, u_ptr, g_ptr,
                    g_svh, u_svh, d_suh,
                    0.088388347648f, act_limit, act_function
                );
            }
        }
        else
        {
            const half* d_svh = down_svh_ptrs[e] + n0;
            for (int r = warp_id; r < m_len; r += 8)
            {
                const int row = row_base + r;
                const half* src = sh_epi + r * 128;
                const float w_scale = 0.088388347648f * __half2float(weight_sorted[row]);
                float* out_ptr = out_scratch + (size_t)row * size_n + n0;
                had_hf_r_128_d_inner<false>(src, out_ptr, d_svh, w_scale);
            }
        }

        __syncthreads();
    }
}

template <int bits, int cb>
static void launch_otf_k
(
    int device, int num_sms, cudaStream_t stream,
    const half* hidden_state,
    half* temp_state_g, half* temp_state_u, half* temp_inter_g, float* out_scratch,
    const int64_t* expert_count, const int64_t* expert_order, const int64_t* expert_start,
    const int64_t* token_sorted, const half* weight_sorted,
    int* tile_ws, int max_t128, int max_t64,
    int num_experts, int hidden_dim, int inter_dim,
    const uint16_t** g_tr, const half** g_suh, const half** g_svh,
    const uint16_t** u_tr, const half** u_suh, const half** u_svh,
    const uint16_t** d_tr, const half** d_suh, const half** d_svh,
    float act_limit, int act_function
)
{
    const bool gated = act_function != MOE_ACT_RELU2_NOGATE;
    constexpr int SMEM_128 = 4096 + 128 * 128 * 2;  // 36864 B
    constexpr int SMEM_64  = MAX(4096 + 64 * 128 * 2, 3 * (64 * 32 * 2 + 16 * (16 * bits) * 2));
    constexpr int SMEM_32  = MAX(4096 + 32 * 128 * 2, 3 * (32 * 32 * 2 + 16 * (16 * bits) * 2));

    const int grid = num_sms * 2;

    // 0. Parallel 512-thread tile builder (~3 us)
    exl3_moe_otf_build_tiles_kernel<<<1, 512, 0, stream>>>(
        expert_count, expert_order, expert_start, tile_ws, num_experts, max_t128, max_t64
    );

    // 1. Gather + input Hadamard (gate & up) into aliased out_scratch
    exl3_moe_otf_gather_had_kernel<<<grid, 256, 0, stream>>>(
        hidden_state, temp_state_g, temp_state_u, g_suh, u_suh,
        token_sorted, tile_ws, max_t128, max_t64, hidden_dim, gated
    );

    // 2. Gate projection (BM=128, 64, 32)
    if (gated)
    {
        exl3_moe_otf_gemm_kernel<bits, cb, 128, OTF_EPI_GATE><<<grid, 256, SMEM_128, stream>>>(
            temp_state_g, g_tr, temp_inter_g, nullptr, tile_ws, max_t128, max_t64, hidden_dim, inter_dim,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0
        );
        exl3_moe_otf_gemm_kernel<bits, cb,  64, OTF_EPI_GATE><<<grid, 256, SMEM_64, stream>>>(
            temp_state_g, g_tr, temp_inter_g, nullptr, tile_ws, max_t128, max_t64, hidden_dim, inter_dim,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0
        );
        exl3_moe_otf_gemm_kernel<bits, cb,  32, OTF_EPI_GATE><<<grid, 256, SMEM_32, stream>>>(
            temp_state_g, g_tr, temp_inter_g, nullptr, tile_ws, max_t128, max_t64, hidden_dim, inter_dim,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0.0f, 0
        );
    }

    // 3. Up projection + FUSED had_guad into temp_inter_g
    exl3_moe_otf_gemm_kernel<bits, cb, 128, OTF_EPI_UP_GUAD><<<grid, 256, SMEM_128, stream>>>(
        temp_state_u, u_tr, temp_inter_g, nullptr, tile_ws, max_t128, max_t64, hidden_dim, inter_dim,
        g_svh, u_svh, d_suh, nullptr, nullptr, act_limit, act_function
    );
    exl3_moe_otf_gemm_kernel<bits, cb,  64, OTF_EPI_UP_GUAD><<<grid, 256, SMEM_64, stream>>>(
        temp_state_u, u_tr, temp_inter_g, nullptr, tile_ws, max_t128, max_t64, hidden_dim, inter_dim,
        g_svh, u_svh, d_suh, nullptr, nullptr, act_limit, act_function
    );
    exl3_moe_otf_gemm_kernel<bits, cb,  32, OTF_EPI_UP_GUAD><<<grid, 256, SMEM_32, stream>>>(
        temp_state_u, u_tr, temp_inter_g, nullptr, tile_ws, max_t128, max_t64, hidden_dim, inter_dim,
        g_svh, u_svh, d_suh, nullptr, nullptr, act_limit, act_function
    );

    // 4. Down projection + FUSED had_d into out_scratch
    exl3_moe_otf_gemm_kernel<bits, cb, 128, OTF_EPI_DOWN_OUT><<<grid, 256, SMEM_128, stream>>>(
        temp_inter_g, d_tr, nullptr, out_scratch, tile_ws, max_t128, max_t64, inter_dim, hidden_dim,
        nullptr, nullptr, nullptr, d_svh, weight_sorted, 0.0f, 0
    );
    exl3_moe_otf_gemm_kernel<bits, cb,  64, OTF_EPI_DOWN_OUT><<<grid, 256, SMEM_64, stream>>>(
        temp_inter_g, d_tr, nullptr, out_scratch, tile_ws, max_t128, max_t64, inter_dim, hidden_dim,
        nullptr, nullptr, nullptr, d_svh, weight_sorted, 0.0f, 0
    );
    exl3_moe_otf_gemm_kernel<bits, cb,  32, OTF_EPI_DOWN_OUT><<<grid, 256, SMEM_32, stream>>>(
        temp_inter_g, d_tr, nullptr, out_scratch, tile_ws, max_t128, max_t64, inter_dim, hidden_dim,
        nullptr, nullptr, nullptr, d_svh, weight_sorted, 0.0f, 0
    );
    cuda_check(cudaPeekAtLastError());
}

#endif

void exl3_moe_otf
(
    const at::Tensor& hidden_state,
    const at::Tensor& expert_count,
    const at::Tensor& expert_order,
    const at::Tensor& expert_start,
    const at::Tensor& token_sorted,
    const at::Tensor& weight_sorted,
    const at::Tensor& temp_inter_g,
    const at::Tensor& output_scratch,
    const at::Tensor& tile_ws,
    const int act_function,
    const float K_gate,
    const float K_up,
    const float K_down,
    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,
    const bool gate_mcg,
    const bool gate_mul1,
    const bool up_mcg,
    const bool up_mul1,
    const bool down_mcg,
    const bool down_mul1,
    const float act_limit
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "exl3_moe_otf: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int bsz = (int)hidden_state.size(0);
    const int hidden_dim = (int)hidden_state.size(1);
    const int inter_dim = (int)temp_inter_g.size(1);
    const int num_experts = (int)gate_ptrs_trellis.size(0);
    const int64_t a_total = token_sorted.size(0);
    if (!bsz || !num_experts || !a_total) return;

    TORCH_CHECK(hidden_dim % 128 == 0 && inter_dim % 128 == 0, "exl3_moe_otf: dims must be multiples of 128");
    TORCH_CHECK(output_scratch.size(0) >= a_total && output_scratch.size(1) == hidden_dim, "exl3_moe_otf: output_scratch too small");
    TORCH_CHECK(temp_inter_g.size(0) >= a_total, "exl3_moe_otf: temp_inter_g too small");
    const int64_t need_ws = exl3_moe_otf_ws_ints(num_experts, a_total);
    TORCH_CHECK(tile_ws.numel() >= need_ws, "exl3_moe_otf: tile_ws too small");

    const int K2_g = k2_from_K(K_gate), K2_u = k2_from_K(K_up), K2_d = k2_from_K(K_down);
    TORCH_CHECK(K2_g == K2_u && K2_u == K2_d && (K2_g % 2 == 0), "exl3_moe_otf: requires uniform integer K");
    const int K = K2_g / 2;

    int device;
    cudaGetDevice(&device);
    int num_sms = DevCtx::instance().get_num_sms(device);

    const int max_t128 = (int)((a_total + 127) / 128 + num_experts);
    const int max_t64  = (int)(num_experts + (a_total + 63) / 64);

    half* temp_state_g = reinterpret_cast<half*>(output_scratch.data_ptr());
    half* temp_state_u = temp_state_g + (size_t)a_total * hidden_dim;

    #define LAUNCH_OTF(BITS, CB) launch_otf_k<BITS, CB>( \
        device, num_sms, stream, \
        (const half*)hidden_state.data_ptr(), \
        temp_state_g, temp_state_u, (half*)temp_inter_g.data_ptr(), (float*)output_scratch.data_ptr(), \
        (const int64_t*)expert_count.data_ptr(), (const int64_t*)expert_order.data_ptr(), (const int64_t*)expert_start.data_ptr(), \
        (const int64_t*)token_sorted.data_ptr(), (const half*)weight_sorted.data_ptr(), \
        (int*)tile_ws.data_ptr(), max_t128, max_t64, \
        num_experts, hidden_dim, inter_dim, \
        (const uint16_t**)gate_ptrs_trellis.data_ptr(), (const half**)gate_ptrs_suh.data_ptr(), (const half**)gate_ptrs_svh.data_ptr(), \
        (const uint16_t**)up_ptrs_trellis.data_ptr(), (const half**)up_ptrs_suh.data_ptr(), (const half**)up_ptrs_svh.data_ptr(), \
        (const uint16_t**)down_ptrs_trellis.data_ptr(), (const half**)down_ptrs_suh.data_ptr(), (const half**)down_ptrs_svh.data_ptr(), \
        act_limit, act_function)

    if (gate_mul1)
    {
        switch (K)
        {
            case 2: LAUNCH_OTF(2, 2); return;
            case 3: LAUNCH_OTF(3, 2); return;
            case 4: LAUNCH_OTF(4, 2); return;
            case 5: LAUNCH_OTF(5, 2); return;
            case 6: LAUNCH_OTF(6, 2); return;
            case 7: LAUNCH_OTF(7, 2); return;
            case 8: LAUNCH_OTF(8, 2); return;
            default: TORCH_CHECK(false, "exl3_moe_otf: unsupported mul1 K");
        }
    }
    else if (K == 5)
    {
        LAUNCH_OTF(5, 1);
        return;
    }
    TORCH_CHECK(false, "exl3_moe_otf: unsupported codebook/K");
    #undef LAUNCH_OTF
#endif
}
