#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <set>
#include <map>

#include "../util.h"
#include "../util.cuh"
#include "../ptx.cuh"
#include "exl3_moe_heavy.cuh"
#include "exl3_moe_common.cuh"
#include "exl3_devctx.cuh"
#include "exl3_dq.cuh"
#include "hadamard_inner.cuh"
#include "bits_k.cuh"

#if !defined(USE_ROCM)

#define HEAVY_BM 128
#define HEAVY_BN 128
#define HEAVY_BK 32
#define HEAVY_STAGES 3
#define HEAVY_SMEM_BYTES (HEAVY_STAGES * (HEAVY_BM * HEAVY_BK + HEAVY_BN * HEAVY_BK) * 2)  // 49152 B = 48 KB

// Cooperatively dequantize a [size_k/16, size_n/16, 16*bits] EXL3 trellis matrix into N-major FP16 W_nk[size_n, size_k].
// Matches dq_dispatch<bits, cb, half_k> bit-for-bit with zero warp shuffles.
template <int bits, int cb, bool half_k>
__device__ __forceinline__
void dequant_trellis_to_nk
(
    const uint16_t* __restrict__ trellis,
    half* __restrict__ W_nk,
    const int size_k,
    const int size_n,
    const int warp_idx0,
    const int warps_per_group,
    half* __restrict__ shared
)
{
    constexpr int TILE_U16 = 16 * bits + (half_k ? 8 : 0);
    constexpr int TILE_U32 = TILE_U16 / 2;
    constexpr int TILE_I4  = TILE_U16 / 8;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int blocks_k = size_k >> 4;
    const int blocks_n = size_n >> 4;
    const int total_tiles = blocks_k * blocks_n;

    // Partition shared memory: per-warp packed tile + per-warp 16x16 half staging (16 rows x 8 half2)
    uint32_t* s_pack_all = reinterpret_cast<uint32_t*>(shared);
    uint32_t* s_pack = s_pack_all + warp_id * TILE_U32;
    half2* s_w_all = reinterpret_cast<half2*>(s_pack_all + 8 * TILE_U32);
    half2* s_w = s_w_all + warp_id * (16 * 8);

    const int n_local = lane_id >> 2;  // 0..7
    const int kp = lane_id & 3;        // 0..3
    const int st_r = lane_id >> 1;     // 0..15
    const int st_c = lane_id & 1;      // 0..1 (in int4)

    for (int tile_id = warp_idx0; tile_id < total_tiles; tile_id += warps_per_group)
    {
        const int blk_k = tile_id / blocks_n;
        const int blk_n = tile_id % blocks_n;

        const uint16_t* g_tile = trellis + (size_t)tile_id * TILE_U16;
        if constexpr (TILE_U16 % 8 == 0)
        {
            if (lane_id < TILE_I4)
                reinterpret_cast<int4*>(s_pack)[lane_id] = reinterpret_cast<const int4*>(g_tile)[lane_id];
        }
        else
        {
            for (int i = lane_id; i < TILE_U32; i += 32)
                s_pack[i] = reinterpret_cast<const uint32_t*>(g_tile)[i];
        }
        __syncwarp();

        FragB frag0, frag1;
        dq_dispatch<bits, cb, half_k>(s_pack, lane_id << 3, frag0, frag1);

        // FragB layout: frag0[0] = (k=2*kp..+1, n=n_local), frag0[1] = (k=8+2*kp..+1, n=n_local)
        s_w[n_local * 8 + kp]           = frag0[0];
        s_w[n_local * 8 + kp + 4]       = frag0[1];
        s_w[(n_local + 8) * 8 + kp]     = frag1[0];
        s_w[(n_local + 8) * 8 + kp + 4] = frag1[1];
        __syncwarp();

        int4 v = reinterpret_cast<const int4*>(s_w)[lane_id];
        int4* dst = reinterpret_cast<int4*>(W_nk + (size_t)(blk_n * 16 + st_r) * size_k + blk_k * 16);
        dst[st_c] = v;
    }
}

// Pure FP16 Tensor Core GEMM: C[M, N] = A[M, K] @ B[N, K]^T with FP32 accumulation, BM=128, BN=128, BK=32.
// B is L2-resident (dequantized once per expert). Zero split-K locks, 3-stage cp.async, XOR-swizzled ldmatrix.x4.
__device__ __forceinline__
void fp16_tc_gemm_128x128
(
    const half* __restrict__ A,
    const half* __restrict__ B_nk,
    half* __restrict__ C,
    const int size_m,
    const int size_k,
    const int size_n,
    const int block_idx,
    const int group_size,
    half* __restrict__ shared
)
{
    const int t = threadIdx.x;
    const int warp_id = t >> 5;
    const int lane_id = t & 31;

    const int wm = warp_id >> 1;  // 0..3 -> 32 M-rows per warp
    const int wn = warp_id & 1;   // 0..1 -> 64 N-cols per warp
    const int warp_m0 = wm * 32;
    const int warp_n0 = wn * 64;

    const int tiles_m = (size_m + HEAVY_BM - 1) / HEAVY_BM;
    const int tiles_n = size_n / HEAVY_BN;
    const int total_tiles = tiles_m * tiles_n;
    const int num_kt = size_k / HEAVY_BK;
    const int stride_k_i4 = size_k >> 3;  // in int4 (8 halfs)

    int4* sh_a_base = reinterpret_cast<int4*>(shared);
    int4* sh_b_base = sh_a_base + HEAVY_STAGES * (HEAVY_BM * 4);

    // Precompute cp.async lane coordinates (2 int4 loads per thread per matrix)
    const int r0 = (t >> 2);
    const int c0 = (t & 3);
    const int c0_swz = c0 ^ ((r0 >> 1) & 3);
    const int r1 = ((t + 256) >> 2);
    const int c1 = ((t + 256) & 3);
    const int c1_swz = c1 ^ ((r1 >> 1) & 3);

    // Precompute ldmatrix.x4 coordinates
    const int a_lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);  // 0..15
    const int a_lc = (lane_id >> 4);                             // 0..1
    const int b_lr = (lane_id & 7) + 8 * (lane_id >> 4);         // 0..15
    const int b_lc = ((lane_id >> 3) & 1);                       // 0..1

    const int4* A_i4 = reinterpret_cast<const int4*>(A);
    const int4* B_i4 = reinterpret_cast<const int4*>(B_nk);

    for (int tile_id = block_idx; tile_id < total_tiles; tile_id += group_size)
    {
        const int tm = tile_id / tiles_n;
        const int tn = tile_id % tiles_n;
        const int m0 = tm * HEAVY_BM;
        const int n0 = tn * HEAVY_BN;

        const int gm0 = min(m0 + r0, size_m - 1);
        const int gm1 = min(m0 + r1, size_m - 1);
        const int gn0 = n0 + r0;
        const int gn1 = n0 + r1;

        const int4* gA0 = A_i4 + (size_t)gm0 * stride_k_i4 + c0;
        const int4* gA1 = A_i4 + (size_t)gm1 * stride_k_i4 + c1;
        const int4* gB0 = B_i4 + (size_t)gn0 * stride_k_i4 + c0;
        const int4* gB1 = B_i4 + (size_t)gn1 * stride_k_i4 + c1;

        auto issue_stage = [&](int kt, int st)
        {
            if (kt < num_kt)
            {
                int4* sA = sh_a_base + st * (HEAVY_BM * 4);
                int4* sB = sh_b_base + st * (HEAVY_BN * 4);
                const int k_off = kt * 4;
                cp_async(sA + r0 * 4 + c0_swz, gA0 + k_off);
                cp_async(sA + r1 * 4 + c1_swz, gA1 + k_off);
                cp_async(sB + r0 * 4 + c0_swz, gB0 + k_off);
                cp_async(sB + r1 * 4 + c1_swz, gB1 + k_off);
            }
            cp_async_fence();
        };

        // Zero accumulators: 2 x 8 m16n8 tiles = 32 x 64 per warp
        FragC frag_c[2][8];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni)
                frag_c[mi][ni] = {};

        // Prime 2 stages
        issue_stage(0, 0);
        issue_stage(1, 1);

        for (int kt = 0; kt < num_kt; ++kt)
        {
            const int st = kt % HEAVY_STAGES;
            const int next_st = (kt + 2) % HEAVY_STAGES;

            cp_async_wait<1>();
            __syncthreads();

            issue_stage(kt + 2, next_st);

            const int4* sA = sh_a_base + st * (HEAVY_BM * 4);
            const int4* sB = sh_b_base + st * (HEAVY_BN * 4);

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
            {
                const int k_col = ks * 2;
                FragA fa0, fa1;
                {
                    int rr0 = warp_m0 + a_lr;
                    int rr1 = warp_m0 + 16 + a_lr;
                    ldsm4(fa0, sA + rr0 * 4 + ((k_col + a_lc) ^ ((rr0 >> 1) & 3)));
                    ldsm4(fa1, sA + rr1 * 4 + ((k_col + a_lc) ^ ((rr1 >> 1) & 3)));
                }

                #pragma unroll
                for (int nb = 0; nb < 4; ++nb)
                {
                    int br = warp_n0 + nb * 16 + b_lr;
                    FragA fb_pair;
                    ldsm4(fb_pair, sB + br * 4 + ((k_col + b_lc) ^ ((br >> 1) & 3)));
                    FragB fb0, fb1;
                    fb0[0] = fb_pair[0];
                    fb0[1] = fb_pair[1];
                    fb1[0] = fb_pair[2];
                    fb1[1] = fb_pair[3];
                    ptx_mma_m16n8k16(fa0, fb0, frag_c[0][nb * 2]);
                    ptx_mma_m16n8k16(fa0, fb1, frag_c[0][nb * 2 + 1]);
                    ptx_mma_m16n8k16(fa1, fb0, frag_c[1][nb * 2]);
                    ptx_mma_m16n8k16(fa1, fb1, frag_c[1][nb * 2 + 1]);
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        // Store FP16 output C[m, n] directly from MMA fragments
        const int cr_off = lane_id >> 2;
        const int cc_off = (lane_id & 3) * 2;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
        {
            const int row0 = m0 + warp_m0 + mi * 16 + cr_off;
            const int row1 = row0 + 8;
            if (row0 < size_m)
            {
                half* dst0 = C + (size_t)row0 * size_n + n0 + warp_n0 + cc_off;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                {
                    *reinterpret_cast<half2*>(dst0 + ni * 8) = __floats2half2_rn(frag_c[mi][ni][0], frag_c[mi][ni][1]);
                }
            }
            if (row1 < size_m)
            {
                half* dst1 = C + (size_t)row1 * size_n + n0 + warp_n0 + cc_off;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                {
                    *reinterpret_cast<half2*>(dst1 + ni * 8) = __floats2half2_rn(frag_c[mi][ni][2], frag_c[mi][ni][3]);
                }
            }
        }
    }
}

template <int bits, int cb, bool half_k>
__global__ __launch_bounds__(256, 2)
void exl3_moe_heavy_kernel
(
    const half* __restrict__ hidden_state,
    half* __restrict__ temp_state_g,
    half* __restrict__ temp_state_u,
    half* __restrict__ temp_intermediate_g,
    half* __restrict__ temp_intermediate_u,
    half* __restrict__ temp_w,
    float* __restrict__ output_state,

    const uint16_t** __restrict__ gate_trellis,
    const half** __restrict__ gate_suh,
    const half** __restrict__ gate_svh,
    const uint16_t** __restrict__ up_trellis,
    const half** __restrict__ up_suh,
    const half** __restrict__ up_svh,
    const uint16_t** __restrict__ down_trellis,
    const half** __restrict__ down_suh,
    const half** __restrict__ down_svh,

    const int64_t* __restrict__ expert_count,
    const int64_t* __restrict__ expert_order,
    const int64_t* __restrict__ expert_start,
    const int64_t* __restrict__ token_sorted,
    const half* __restrict__ weight_sorted,

    const int hidden_dim,
    const int intermediate_dim,
    const int num_experts,
    const int max_tokens_per_expert,
    const float act_limit,
    const int act_function,
    int* __restrict__ locks,
    float* __restrict__ output_scratch,
    const int64_t* __restrict__ fused_base,
    const int count_lo,
    const int count_hi
)
{
    extern __shared__ half shared[];

    const int group_idx = blockIdx.z;
    const int block_idx = blockIdx.x;
    const int group_size = gridDim.x;
    const int num_groups = gridDim.z;

    const int warp_id = threadIdx.x >> 5;
    const int warps_per_block = 8;
    const int warps_per_group = group_size * warps_per_block;
    const int warp_idx0 = block_idx * warps_per_block + warp_id;

    temp_state_g        += (size_t)group_idx * max_tokens_per_expert * hidden_dim;
    temp_state_u        += (size_t)group_idx * max_tokens_per_expert * hidden_dim;
    temp_intermediate_g += (size_t)group_idx * max_tokens_per_expert * intermediate_dim;
    temp_intermediate_u += (size_t)group_idx * max_tokens_per_expert * intermediate_dim;
    temp_w              += (size_t)group_idx * hidden_dim * intermediate_dim;

    int* barrier_counters_sense = locks + BARRIER_LOCKS_OFFSET;
    int* sched = locks + MOE_SCHED_OFFSET;

    int ticket = group_idx;
    int expert_idx_assign = 0;

    for (int oi = 0; oi < num_experts; ++oi)
    {
        const int expert_idx = (int)expert_order[oi];
        const int token_count = (int)expert_count[expert_idx];
        if (token_count < count_lo || token_count > count_hi || token_count > max_tokens_per_expert)
            continue;

        if (expert_idx_assign++ != ticket) continue;

        const int start = (int)expert_start[expert_idx];
        const uint16_t* exp_gate_trellis = gate_trellis[expert_idx];
        const half* exp_gate_suh = gate_suh[expert_idx];
        const half* exp_gate_svh = gate_svh[expert_idx];
        const uint16_t* exp_up_trellis = up_trellis[expert_idx];
        const half* exp_up_suh = up_suh[expert_idx];
        const half* exp_up_svh = up_svh[expert_idx];
        const uint16_t* exp_down_trellis = down_trellis[expert_idx];
        const half* exp_down_suh = down_suh[expert_idx];
        const half* exp_down_svh = down_svh[expert_idx];

        const bool gated = act_function != MOE_ACT_RELU2_NOGATE;

        // 1. Gather + input Hadamard for gate & up
        {
            const int warps_per_token = hidden_dim / 128;
            const int total_warps = token_count * warps_per_token;
            const int64_t* top_x = token_sorted + start;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_idx = (int)top_x[warp_idx / warps_per_token];
                int token_off = warp_idx % warps_per_token;
                const half* in_ptr = hidden_state + (size_t)token_idx * hidden_dim + token_off * 128;
                if (gated)
                    had_hf_r_128_inner<true, false>(in_ptr, temp_state_g + (size_t)128 * warp_idx, exp_gate_suh + 128 * token_off, 0.088388347648f);
                had_hf_r_128_inner<true, false>(in_ptr, temp_state_u + (size_t)128 * warp_idx, exp_up_suh + 128 * token_off, 0.088388347648f);
            }
            group_barrier(group_idx, group_size, barrier_counters_sense);
        }

        // 2. Gate projection: dequant once into L2 -> pure FP16 TC GEMM
        if (gated)
        {
            dequant_trellis_to_nk<bits, cb, half_k>(exp_gate_trellis, temp_w, hidden_dim, intermediate_dim, warp_idx0, warps_per_group, shared);
            group_barrier(group_idx, group_size, barrier_counters_sense);
            fp16_tc_gemm_128x128(temp_state_g, temp_w, temp_intermediate_g, token_count, hidden_dim, intermediate_dim, block_idx, group_size, shared);
            group_barrier(group_idx, group_size, barrier_counters_sense);
        }

        // 3. Up projection: dequant once into L2 -> pure FP16 TC GEMM
        dequant_trellis_to_nk<bits, cb, half_k>(exp_up_trellis, temp_w, hidden_dim, intermediate_dim, warp_idx0, warps_per_group, shared);
        group_barrier(group_idx, group_size, barrier_counters_sense);
        fp16_tc_gemm_128x128(temp_state_u, temp_w, temp_intermediate_u, token_count, hidden_dim, intermediate_dim, block_idx, group_size, shared);
        group_barrier(group_idx, group_size, barrier_counters_sense);

        // 4. Output Hadamard gate/up + activation + input Hadamard down
        {
            const int warps_per_token = intermediate_dim / 128;
            const int total_warps = token_count * warps_per_token;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int token_off = warp_idx % warps_per_token;
                had_hf_r_128_guad_inner
                (
                    temp_intermediate_g + (size_t)128 * warp_idx,
                    temp_intermediate_u + (size_t)128 * warp_idx,
                    temp_intermediate_g + (size_t)128 * warp_idx,
                    exp_gate_svh + 128 * token_off,
                    exp_up_svh + 128 * token_off,
                    exp_down_suh + 128 * token_off,
                    0.088388347648f,
                    act_limit,
                    act_function
                );
            }
            group_barrier(group_idx, group_size, barrier_counters_sense);
        }

        // 5. Down projection: dequant once into L2 -> pure FP16 TC GEMM
        dequant_trellis_to_nk<bits, cb, half_k>(exp_down_trellis, temp_w, intermediate_dim, hidden_dim, warp_idx0, warps_per_group, shared);
        group_barrier(group_idx, group_size, barrier_counters_sense);
        fp16_tc_gemm_128x128(temp_intermediate_g, temp_w, temp_state_g, token_count, intermediate_dim, hidden_dim, block_idx, group_size, shared);
        group_barrier(group_idx, group_size, barrier_counters_sense);

        // 6. Output Hadamard down + scatter/store
        {
            const int warps_per_token = hidden_dim / 128;
            const int total_warps = token_count * warps_per_token;
            const int64_t* top_x = token_sorted + start;
            const half* weights = weight_sorted + start;
            const int64_t slot_base = output_scratch ? fused_base[expert_idx] : 0;
            for (int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group)
            {
                int row = warp_idx / warps_per_token;
                int token_idx = (int)top_x[row];
                half weight = weights[row];
                int token_off = warp_idx % warps_per_token;
                if (output_scratch)
                {
                    float* out_ptr = output_scratch + (size_t)(slot_base + row) * hidden_dim + token_off * 128;
                    had_hf_r_128_d_inner<false>(temp_state_g + (size_t)128 * warp_idx, out_ptr, exp_down_svh + 128 * token_off, 0.088388347648f * __half2float(weight));
                }
                else
                {
                    float* out_ptr = output_state + (size_t)token_idx * hidden_dim + token_off * 128;
                    had_hf_r_128_d_inner<true>(temp_state_g + (size_t)128 * warp_idx, out_ptr, exp_down_svh + 128 * token_off, 0.088388347648f * __half2float(weight));
                }
            }
        }

        if (block_idx == 0 && threadIdx.x == 0)
            sched[2 + group_idx] = num_groups + atomicAdd(&sched[0], 1);
        group_barrier(group_idx, group_size, barrier_counters_sense);
        ticket = sched[2 + group_idx];
    }

    if (block_idx == 0 && threadIdx.x == 0)
    {
        cuda::atomic_ref<int, cuda::thread_scope_device> next_ticket(sched[0]);
        cuda::atomic_ref<int, cuda::thread_scope_device> retired_groups(sched[1]);
        int retired = retired_groups.fetch_add(1, cuda::memory_order_acq_rel);
        if (retired == num_groups - 1)
        {
            next_ticket.store(0, cuda::memory_order_relaxed);
            retired_groups.store(0, cuda::memory_order_relaxed);
        }
    }
}

using fp_heavy_kernel = void (*)(
    const half*, half*, half*, half*, half*, half*, float*,
    const uint16_t**, const half**, const half**,
    const uint16_t**, const half**, const half**,
    const uint16_t**, const half**, const half**,
    const int64_t*, const int64_t*, const int64_t*, const int64_t*, const half*,
    int, int, int, int, float, int, int*, float*, const int64_t*, int, int
);

static std::map<void*, int> heavy_bps_cache[MAX_DEVICES];

static fp_heavy_kernel pick_heavy_kernel(int K, bool half_k, bool mul1)
{
    if (mul1 && !half_k)
    {
        switch (K)
        {
            case 1: return exl3_moe_heavy_kernel<1, 2, false>;
            case 2: return exl3_moe_heavy_kernel<2, 2, false>;
            case 3: return exl3_moe_heavy_kernel<3, 2, false>;
            case 4: return exl3_moe_heavy_kernel<4, 2, false>;
            case 5: return exl3_moe_heavy_kernel<5, 2, false>;
            case 6: return exl3_moe_heavy_kernel<6, 2, false>;
            case 7: return exl3_moe_heavy_kernel<7, 2, false>;
            case 8: return exl3_moe_heavy_kernel<8, 2, false>;
            default: return nullptr;
        }
    }
    if (!mul1 && !half_k && K == 5)
        return exl3_moe_heavy_kernel<5, 1, false>;
    return nullptr;
}

#endif

void exl3_moe_heavy
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& expert_count,
    const at::Tensor& expert_order,
    const at::Tensor& expert_start,
    const at::Tensor& token_sorted,
    const at::Tensor& weight_sorted,

    const at::Tensor& temp_state_g,
    const at::Tensor& temp_state_u,
    const at::Tensor& temp_intermediate_g,
    const at::Tensor& temp_intermediate_u,
    const at::Tensor& temp_w,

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

    const float act_limit,
    const int num_active,
    const c10::optional<at::Tensor>& output_scratch,
    const c10::optional<at::Tensor>& fused_base,
    const int count_lo,
    const int count_hi,
    const c10::optional<at::Tensor>& locks_buf,
    const int reserve_sms
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "exl3_moe_heavy: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int bsz = (int)hidden_state.size(0);
    const int hidden_dim = (int)hidden_state.size(1);
    const int intermediate_dim = (int)temp_intermediate_g.size(2);
    const int num_experts = (int)gate_ptrs_trellis.size(0);
    const int concurrency = (int)temp_state_g.size(0);
    const int max_tokens_per_expert = (int)temp_state_g.size(1);

    TORCH_CHECK(hidden_dim % 128 == 0 && intermediate_dim % 128 == 0, "exl3_moe_heavy: dims must be multiples of 128");
    TORCH_CHECK(temp_w.numel() >= (int64_t)concurrency * hidden_dim * intermediate_dim, "exl3_moe_heavy: temp_w too small");
    if (!bsz || !num_experts || !num_active || !max_tokens_per_expert) return;

    const int K2_gate = k2_from_K(K_gate), K2_up = k2_from_K(K_up), K2_down = k2_from_K(K_down);
    TORCH_CHECK(K2_gate == K2_up && K2_up == K2_down, "exl3_moe_heavy: requires uniform K");
    const int K = K2_gate / 2;
    const bool half_k = (K2_gate % 2) != 0;

    fp_heavy_kernel kernel = pick_heavy_kernel(K, half_k, gate_mul1);
    TORCH_CHECK(kernel != nullptr, "exl3_moe_heavy: unsupported K/codebook");

    int device;
    cudaGetDevice(&device);
    int num_sms = DevCtx::instance().get_num_sms(device);

    int* locks = locks_buf.has_value()
        ? (int*)locks_buf.value().data_ptr()
        : DevCtx::instance().get_locks(device);

    void* _output_scratch = output_scratch.has_value() ? output_scratch.value().data_ptr() : nullptr;
    void* _fused_base = fused_base.has_value() ? fused_base.value().data_ptr() : nullptr;

    int bps = 1;
    auto it = heavy_bps_cache[device].find((void*)kernel);
    if (it == heavy_bps_cache[device].end())
    {
        cudaFuncSetAttribute((const void*)kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, HEAVY_SMEM_BYTES);
        cuda_check(cudaPeekAtLastError());
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, (const void*)kernel, 256, HEAVY_SMEM_BYTES) == cudaSuccess)
            bps = MAX(1, MIN(nb, 2));
        heavy_bps_cache[device][(void*)kernel] = bps;
    }
    else bps = it->second;

    const int avail_sms = MAX(1, num_sms - MAX(0, reserve_sms));
    const int slots = avail_sms * bps;
    int num_groups = MIN(concurrency, MOE_MAX_GROUPS);
    if (num_active > 0) num_groups = MIN(num_groups, num_active);
    int group_size = MAX(1, slots / num_groups);

    const int eff_count_hi = count_hi > 0 ? count_hi : max_tokens_per_expert;
    dim3 grid_dim(group_size, 1, num_groups);
    dim3 block_dim(256);

    kernel<<<grid_dim, block_dim, HEAVY_SMEM_BYTES, stream>>>
    (
        (const half*)hidden_state.data_ptr(),
        (half*)temp_state_g.data_ptr(),
        (half*)temp_state_u.data_ptr(),
        (half*)temp_intermediate_g.data_ptr(),
        (half*)temp_intermediate_u.data_ptr(),
        (half*)temp_w.data_ptr(),
        (float*)output_state.data_ptr(),

        (const uint16_t**)gate_ptrs_trellis.data_ptr(),
        (const half**)gate_ptrs_suh.data_ptr(),
        (const half**)gate_ptrs_svh.data_ptr(),
        (const uint16_t**)up_ptrs_trellis.data_ptr(),
        (const half**)up_ptrs_suh.data_ptr(),
        (const half**)up_ptrs_svh.data_ptr(),
        (const uint16_t**)down_ptrs_trellis.data_ptr(),
        (const half**)down_ptrs_suh.data_ptr(),
        (const half**)down_ptrs_svh.data_ptr(),

        (const int64_t*)expert_count.data_ptr(),
        (const int64_t*)expert_order.data_ptr(),
        (const int64_t*)expert_start.data_ptr(),
        (const int64_t*)token_sorted.data_ptr(),
        (const half*)weight_sorted.data_ptr(),

        hidden_dim,
        intermediate_dim,
        num_experts,
        max_tokens_per_expert,
        act_limit,
        act_function,
        locks,
        (float*)_output_scratch,
        (const int64_t*)_fused_base,
        count_lo,
        eff_count_hi
    );
    cuda_check(cudaPeekAtLastError());
#endif
}
