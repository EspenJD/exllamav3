#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>
#include <cstdint>

#include "util.h"
#include "util.cuh"
#include "ptx.cuh"
#include "hy4_flash_mla.cuh"

#if !defined(USE_ROCM)

__device__ __forceinline__ void ldsm4_trans(FragA& dst, const void* smem_ptr)
{
    uint32_t* d = reinterpret_cast<uint32_t*>(&dst);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldsm2(FragB& dst, const void* smem_ptr)
{
    uint32_t* d = reinterpret_cast<uint32_t*>(&dst);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(addr)
    );
}

__device__ __forceinline__ void dequant_i8x4_to_h2x2(uint32_t packed4, half2 scale2, half2 /*unused*/, half2& out0, half2& out1)
{
    const half2 neg1152 = __float2half2_rn(-1152.0f);
    uint32_t u = packed4 ^ 0x80808080u;
    uint32_t h01, h23;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(h01) : "r"(u), "r"(0x64646464u));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(h23) : "r"(u), "r"(0x64646464u));
    out0 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&h01), neg1152), scale2);
    out1 = __hmul2(__hadd2(*reinterpret_cast<const half2*>(&h23), neg1152), scale2);
}

// =========================================================================
// Kernel 1: bps=2 (16 warps/SM) Q8-H32 Paged DSA-MLA Prefill (48 KB SMEM -> 2 CTAs/SM on SM120!)
// High occupancy hides random-page HBM gather latency. Zero v0/v1 register blowup!
// =========================================================================
#define DSA_BPS2_SMEM 49152  // 32KB sh_kc + 16KB sh_union (4x4KB sh_s, sh_p in slot 3!) = 48 KB -> 2 CTAs/SM!

__device__ __forceinline__ void load_q_to_regs_bps2(
    const half* __restrict__ q_lat_row,
    const half* __restrict__ q_pe_row,
    const int sql_h, const int sqp_h,
    const int mg, const int dw, const int lane_id,
    int4* __restrict__ sh_stage,
    FragA q_c[8], FragA& q_r
)
{
    const int warp_id = (mg << 2) | dw;
    int4* ws = sh_stage + warp_id * 256;
    const int h_base = mg * 16;
    const int d_base = dw * 128;

    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int idx = i * 32 + lane_id;
        int r = idx >> 4;
        int c = idx & 15;
        ws[r * 16 + (c ^ (r & 7))] = *reinterpret_cast<const int4*>(q_lat_row + (size_t)(h_base + r) * sql_h + d_base + c * 8);
    }
    __syncwarp();
    const int lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);
    const int lc = (lane_id >> 4);
    #pragma unroll
    for (int k = 0; k < 8; ++k)
        ldsm4(q_c[k], ws + lr * 16 + ((k * 2 + lc) ^ (lr & 7)));
    __syncwarp();

    {
        int r = lane_id >> 1;
        int c = lane_id & 1;
        ws[r * 2 + c] = *reinterpret_cast<const int4*>(q_pe_row + (size_t)(h_base + r) * sqp_h + dw * 16 + c * 8);
    }
    __syncwarp();
    ldsm4(q_r, ws + lr * 2 + lc);
}

__global__ __launch_bounds__(256, 2)
void hy4_paged_dsa_mla_prefill_kernel(
    const half* __restrict__ q_lat,
    const half* __restrict__ q_pe,
    const int8_t* __restrict__ ckv_q,
    const half* __restrict__ ckv_s,
    const int8_t* __restrict__ kpe_q,
    const half* __restrict__ kpe_s,
    const float* __restrict__ sinks,
    const int32_t* __restrict__ tok_bt,
    const int32_t* __restrict__ cand_pos,
    const int8_t* __restrict__ live_i8,
    half* __restrict__ out,
    const int sql_t, const int sql_h,
    const int sqp_t, const int sqp_h,
    const int sout_t, const int sout_h,
    const int sbt_t, const int max_pages,
    const int scand_t, const int n_cand,
    const float sm_scale,
    const int page_tokens
)
{
    extern __shared__ char smem_raw[];
    int4*  sh_kc    = reinterpret_cast<int4*>(smem_raw);             // 32768 B: [4][32][16] int4
    float* sh_s     = reinterpret_cast<float*>(smem_raw + 32768);    // 16384 B: [2][4][16][32] float (slot 3 holds sh_p+sh_alpha!)
    int4*  sh_kpe   = reinterpret_cast<int4*>(smem_raw + 32768);     //  4096 B (overlays sh_s[0][0..1] during QK^T)
    int64_t* sh_flat = reinterpret_cast<int64_t*>(smem_raw + 32768 + 4096); // 256 B
    uint32_t* sh_vm  = reinterpret_cast<uint32_t*>(sh_flat + 32);

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int mg = warp_id >> 2;
    const int dw = warp_id & 3;

    if (live_i8[t] == 0)
    {
        const int h_base = mg * 16;
        const int d_base = dw * 128;
        int4 z = make_int4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int idx = i * 32 + lane_id;
            *reinterpret_cast<int4*>(out + (size_t)t * sout_t + (size_t)(h_base + (idx >> 4)) * sout_h + d_base + (idx & 15) * 8) = z;
        }
        return;
    }

    FragA q_c[8];
    FragA q_r;
    load_q_to_regs_bps2(q_lat + (size_t)t * sql_t, q_pe + (size_t)t * sqp_t, sql_h, sqp_h, mg, dw, lane_id, sh_kc, q_c, q_r);
    __syncthreads();

    constexpr float LOG2E = 1.4426950408889634f;
    const float qk_scale = sm_scale * LOG2E;
    const int sr0 = lane_id >> 2;
    const int sr1 = sr0 + 8;
    const int sc0 = (lane_id & 3) * 2;
    float m_r0 = sinks[mg * 16 + sr0] * LOG2E;
    float m_r1 = sinks[mg * 16 + sr1] * LOG2E;
    float l_r0 = 1.0f, l_r1 = 1.0f;

    FragC o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = {};

    const int32_t* my_cand = cand_pos + (size_t)t * scand_t;
    const int32_t* my_bt = tok_bt + (size_t)t * sbt_t;
    const int total_tiles = (n_cand + 31) >> 5;
    const int b_lr = (lane_id & 7) + 8 * (lane_id >> 4);
    const int b_lc = (lane_id >> 3) & 1;
    const int p_lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);
    const int p_lc = (lane_id >> 4);

    for (int tile = 0; tile < total_tiles; ++tile)
    {
        if (warp_id == 0)
        {
            int c_idx = tile * 32 + lane_id;
            int cp = (c_idx < n_cand) ? my_cand[c_idx] : -1;
            bool ok = (cp >= 0);
            int64_t flat = 0;
            if (ok)
            {
                int pidx = cp / page_tokens;
                if (pidx >= max_pages) pidx = max_pages - 1;
                int page = my_bt[pidx];
                if (page < 0) page = 0;
                flat = (int64_t)page * page_tokens + (cp % page_tokens);
            }
            sh_flat[lane_id] = flat;
            uint32_t vm = __ballot_sync(0xffffffff, ok);
            if (lane_id == 0) sh_vm[0] = vm;
        }
        __syncthreads();

        uint32_t vmask = sh_vm[0];
        if (vmask == 0) { __syncthreads(); continue; }

        {
            const int r_base = tid >> 3;
            const int g_base = (tid & 7) * 2;
            const int64_t flat = sh_flat[r_base];
            const bool valid = ((vmask >> r_base) & 1u) != 0;
            const int r_swz = r_base & 7;
            const int8_t* row_q = ckv_q + flat * 512;
            const half* row_s = ckv_s + flat * 16;

            #pragma unroll
            for (int gi = 0; gi < 2; ++gi)
            {
                int g = g_base + gi;
                int d_w = g >> 2;
                int cb = (g & 3) * 4;
                int4* dst_row = sh_kc + d_w * (32 * 16) + r_base * 16;
                if (valid)
                {
                    half2 sc2 = __half2half2(row_s[g]);
                    half2 nb2 = __hmul2(sc2, __float2half2_rn(-1152.0f));
                    uint4 q0 = *reinterpret_cast<const uint4*>(row_q + g * 32);
                    uint4 q1 = *reinterpret_cast<const uint4*>(row_q + g * 32 + 16);
                    half2 h[4];
                    dequant_i8x4_to_h2x2(q0.x, sc2, nb2, h[0], h[1]);
                    dequant_i8x4_to_h2x2(q0.y, sc2, nb2, h[2], h[3]);
                    dst_row[(cb + 0) ^ r_swz] = *reinterpret_cast<const int4*>(h);
                    dequant_i8x4_to_h2x2(q0.z, sc2, nb2, h[0], h[1]);
                    dequant_i8x4_to_h2x2(q0.w, sc2, nb2, h[2], h[3]);
                    dst_row[(cb + 1) ^ r_swz] = *reinterpret_cast<const int4*>(h);
                    dequant_i8x4_to_h2x2(q1.x, sc2, nb2, h[0], h[1]);
                    dequant_i8x4_to_h2x2(q1.y, sc2, nb2, h[2], h[3]);
                    dst_row[(cb + 2) ^ r_swz] = *reinterpret_cast<const int4*>(h);
                    dequant_i8x4_to_h2x2(q1.z, sc2, nb2, h[0], h[1]);
                    dequant_i8x4_to_h2x2(q1.w, sc2, nb2, h[2], h[3]);
                    dst_row[(cb + 3) ^ r_swz] = *reinterpret_cast<const int4*>(h);
                }
                else
                {
                    int4 z = make_int4(0, 0, 0, 0);
                    dst_row[(cb + 0) ^ r_swz] = z; dst_row[(cb + 1) ^ r_swz] = z;
                    dst_row[(cb + 2) ^ r_swz] = z; dst_row[(cb + 3) ^ r_swz] = z;
                }
            }
        }
        if (tid < 64)
        {
            const int r = tid >> 1;
            const int g = tid & 1;
            const int64_t flat = sh_flat[r];
            const bool valid = ((vmask >> r) & 1u) != 0;
            int4* dst0 = sh_kpe + (g * 2 + 0) * (32 * 2) + r * 2;
            int4* dst1 = sh_kpe + (g * 2 + 1) * (32 * 2) + r * 2;
            if (valid)
            {
                half2 sc2 = __half2half2(kpe_s[flat * 2 + g]);
                half2 nb2 = __hmul2(sc2, __float2half2_rn(-1152.0f));
                uint4 q0 = *reinterpret_cast<const uint4*>(kpe_q + flat * 64 + g * 32);
                uint4 q1 = *reinterpret_cast<const uint4*>(kpe_q + flat * 64 + g * 32 + 16);
                half2 h[4];
                dequant_i8x4_to_h2x2(q0.x, sc2, nb2, h[0], h[1]);
                dequant_i8x4_to_h2x2(q0.y, sc2, nb2, h[2], h[3]);
                dst0[0] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(q0.z, sc2, nb2, h[0], h[1]);
                dequant_i8x4_to_h2x2(q0.w, sc2, nb2, h[2], h[3]);
                dst0[1] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(q1.x, sc2, nb2, h[0], h[1]);
                dequant_i8x4_to_h2x2(q1.y, sc2, nb2, h[2], h[3]);
                dst1[0] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(q1.z, sc2, nb2, h[0], h[1]);
                dequant_i8x4_to_h2x2(q1.w, sc2, nb2, h[2], h[3]);
                dst1[1] = *reinterpret_cast<const int4*>(h);
            }
            else
            {
                int4 z = make_int4(0, 0, 0, 0);
                dst0[0] = z; dst0[1] = z; dst1[0] = z; dst1[1] = z;
            }
        }
        __syncthreads();

        const int4* my_kc = sh_kc + dw * (32 * 16);
        const int4* my_kp = sh_kpe + dw * (32 * 2);

        FragC s_acc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_acc[i] = {};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns)
            {
                int kr = ns * 16 + b_lr;
                FragA kb_pair;
                ldsm4(kb_pair, my_kc + kr * 16 + ((ks * 2 + b_lc) ^ (kr & 7)));
                FragB kb0, kb1;
                kb0[0] = kb_pair[0]; kb0[1] = kb_pair[1];
                kb1[0] = kb_pair[2]; kb1[1] = kb_pair[3];
                ptx_mma_m16n8k16(q_c[ks], kb0, s_acc[ns * 2]);
                ptx_mma_m16n8k16(q_c[ks], kb1, s_acc[ns * 2 + 1]);
            }
        }
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns)
        {
            int kr = ns * 16 + b_lr;
            FragA kb_pair;
            ldsm4(kb_pair, my_kp + kr * 2 + b_lc);
            FragB kb0, kb1;
            kb0[0] = kb_pair[0]; kb0[1] = kb_pair[1];
            kb1[0] = kb_pair[2]; kb1[1] = kb_pair[3];
            ptx_mma_m16n8k16(q_r, kb0, s_acc[ns * 2]);
            ptx_mma_m16n8k16(q_r, kb1, s_acc[ns * 2 + 1]);
        }
        __syncthreads();

        if (dw > 0)
        {
            float* dst = sh_s + (mg * 4 + (dw - 1)) * (16 * 32);
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                dst[sr0 * 32 + c]     = s_acc[n][0];
                dst[sr0 * 32 + c + 1] = s_acc[n][1];
                dst[sr1 * 32 + c]     = s_acc[n][2];
                dst[sr1 * 32 + c + 1] = s_acc[n][3];
            }
        }
        __syncthreads();

        // Slot 3 of sh_s[mg] is completely disjoint from slots 0..2 -> write sh_p + sh_alpha directly, NO v0/v1 arrays!
        half* my_p = reinterpret_cast<half*>(sh_s + (mg * 4 + 3) * (16 * 32));
        float* my_alpha = reinterpret_cast<float*>(my_p + 16 * 32);

        if (dw == 0)
        {
            const float* s1 = sh_s + (mg * 4 + 0) * (16 * 32);
            const float* s2 = sh_s + (mg * 4 + 1) * (16 * 32);
            const float* s3 = sh_s + (mg * 4 + 2) * (16 * 32);

            float r0_max = -1e30f, r1_max = -1e30f;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                float a0 = (s_acc[n][0] + s1[sr0 * 32 + c]     + s2[sr0 * 32 + c]     + s3[sr0 * 32 + c])     * qk_scale;
                float a1 = (s_acc[n][1] + s1[sr0 * 32 + c + 1] + s2[sr0 * 32 + c + 1] + s3[sr0 * 32 + c + 1]) * qk_scale;
                float b0 = (s_acc[n][2] + s1[sr1 * 32 + c]     + s2[sr1 * 32 + c]     + s3[sr1 * 32 + c])     * qk_scale;
                float b1 = (s_acc[n][3] + s1[sr1 * 32 + c + 1] + s2[sr1 * 32 + c + 1] + s3[sr1 * 32 + c + 1]) * qk_scale;
                s_acc[n][0] = ((vmask >> c) & 1u)       ? a0 : -1e30f;
                s_acc[n][1] = ((vmask >> (c + 1)) & 1u) ? a1 : -1e30f;
                s_acc[n][2] = ((vmask >> c) & 1u)       ? b0 : -1e30f;
                s_acc[n][3] = ((vmask >> (c + 1)) & 1u) ? b1 : -1e30f;
                r0_max = fmaxf(r0_max, fmaxf(s_acc[n][0], s_acc[n][1]));
                r1_max = fmaxf(r1_max, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
            r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 1, 4));
            r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 2, 4));
            r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 1, 4));
            r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 2, 4));

            float m0_new = fmaxf(m_r0, r0_max);
            float m1_new = fmaxf(m_r1, r1_max);
            float alpha0 = exp2f(m_r0 - m0_new);
            float alpha1 = exp2f(m_r1 - m1_new);
            m_r0 = m0_new;
            m_r1 = m1_new;

            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                float p00 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][0] - m0_new) : 0.0f;
                float p01 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][1] - m0_new) : 0.0f;
                float p10 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][2] - m1_new) : 0.0f;
                float p11 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][3] - m1_new) : 0.0f;
                *reinterpret_cast<half2*>(my_p + sr0 * 32 + c) = __floats2half2_rn(p00, p01);
                *reinterpret_cast<half2*>(my_p + sr1 * 32 + c) = __floats2half2_rn(p10, p11);
                sum0 += p00 + p01;
                sum1 += p10 + p11;
            }
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 1, 4);
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 2, 4);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 1, 4);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 2, 4);

            l_r0 = l_r0 * alpha0 + sum0;
            l_r1 = l_r1 * alpha1 + sum1;
            if ((lane_id & 3) == 0)
            {
                my_alpha[sr0] = alpha0;
                my_alpha[sr1] = alpha1;
            }
        }
        __syncthreads();

        const float a0 = my_alpha[sr0];
        const float a1 = my_alpha[sr1];
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
        }

        const int4* my_p_i4 = reinterpret_cast<const int4*>(my_p);
        FragA p0, p1;
        ldsm4(p0, my_p_i4 + p_lr * 4 + p_lc);
        ldsm4(p1, my_p_i4 + p_lr * 4 + 2 + p_lc);

        const int v_swz0 = p_lr & 7;
        const int v_swz1 = (16 + p_lr) & 7;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb)
        {
            int nc = nb * 2 + p_lc;
            FragA vb_pair0, vb_pair1;
            ldsm4_trans(vb_pair0, my_kc + p_lr * 16 + (nc ^ v_swz0));
            ldsm4_trans(vb_pair1, my_kc + (16 + p_lr) * 16 + (nc ^ v_swz1));
            FragB vb0, vb1, vb2, vb3;
            vb0[0] = vb_pair0[0]; vb0[1] = vb_pair0[1];
            vb1[0] = vb_pair0[2]; vb1[1] = vb_pair0[3];
            vb2[0] = vb_pair1[0]; vb2[1] = vb_pair1[1];
            vb3[0] = vb_pair1[2]; vb3[1] = vb_pair1[3];
            ptx_mma_m16n8k16(p0, vb0, o_acc[nb * 2]);
            ptx_mma_m16n8k16(p0, vb1, o_acc[nb * 2 + 1]);
            ptx_mma_m16n8k16(p1, vb2, o_acc[nb * 2]);
            ptx_mma_m16n8k16(p1, vb3, o_acc[nb * 2 + 1]);
        }
        __syncthreads();
    }

    if (dw == 0 && (lane_id & 3) == 0)
    {
        sh_s[mg * 16 + sr0] = 1.0f / l_r0;
        sh_s[mg * 16 + sr1] = 1.0f / l_r1;
    }
    __syncthreads();

    const float il0 = sh_s[mg * 16 + sr0];
    const float il1 = sh_s[mg * 16 + sr1];
    half* out_r0 = out + (size_t)t * sout_t + (size_t)(mg * 16 + sr0) * sout_h + dw * 128 + sc0;
    half* out_r1 = out + (size_t)t * sout_t + (size_t)(mg * 16 + sr1) * sout_h + dw * 128 + sc0;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni)
    {
        *reinterpret_cast<half2*>(out_r0 + ni * 8) = __floats2half2_rn(o_acc[ni][0] * il0, o_acc[ni][1] * il0);
        *reinterpret_cast<half2*>(out_r1 + ni * 8) = __floats2half2_rn(o_acc[ni][2] * il1, o_acc[ni][3] * il1);
    }
}

// =========================================================================
// Kernel 1b: H=16 Q8-H32 Paged DSA-MLA Prefill (BK=32, 44 KB SMEM -> bps=2, 0 spills)
// Uses 4x MLP global loads up front, non-aliasing sh_kpe/sh_s (-1 sync/tile),
// and fast power-of-2 shift when page_tokens == 128.
// =========================================================================
#define DSA_H16_SMEM 45056  // 32KB sh_kc + 4KB sh_kpe + 6KB sh_s + 1KB sh_p + 256B sh_flat + 128B misc

template <bool PT128, bool SPLIT_K_MODE = false, bool DFLY_MODE = false>
__global__ __launch_bounds__(128, 2)
void hy4_paged_dsa_mla_prefill_h16_kernel(
    const half* __restrict__ q_lat,
    const half* __restrict__ q_pe,
    const int8_t* __restrict__ ckv_q,
    const half* __restrict__ ckv_s,
    const int8_t* __restrict__ kpe_q,
    const half* __restrict__ kpe_s,
    const float* __restrict__ sinks,
    const int32_t* __restrict__ tok_bt,
    const int32_t* __restrict__ cand_pos,
    const int8_t* __restrict__ live_i8,
    half* __restrict__ out,
    const int sql_t, const int sql_h,
    const int sqp_t, const int sqp_h,
    const int sout_t, const int sout_h,
    const int sbt_t, const int max_pages,
    const int scand_t, const int n_cand,
    const float sm_scale,
    const int page_tokens,
    float* __restrict__ acc_out = nullptr,
    float* __restrict__ lse_out = nullptr,
    const int split_k = 1,
    const half* __restrict__ b_ckv = nullptr,
    const half* __restrict__ b_kpe = nullptr,
    const int32_t* __restrict__ starts = nullptr,
    const int width = 1
)
{
    extern __shared__ char smem_raw[];
    int4*     sh_kc   = reinterpret_cast<int4*>(smem_raw);             // 32768 B
    int4*     sh_kpe  = reinterpret_cast<int4*>(smem_raw + 32768);     //  4096 B
    float*    sh_s    = reinterpret_cast<float*>(smem_raw + 36864);    //  6144 B
    half*     sh_p    = reinterpret_cast<half*>(smem_raw + 43008);     //  1024 B
    int64_t*  sh_flat = reinterpret_cast<int64_t*>(smem_raw + 44032);  //   256 B
    float*    sh_alp  = reinterpret_cast<float*>(smem_raw + 44288);    //    64 B
    uint32_t* sh_vm   = reinterpret_cast<uint32_t*>(smem_raw + 44352); //    16 B

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int dw = tid >> 5;
    const int lane_id = tid & 31;

    const int sp = SPLIT_K_MODE ? (int)blockIdx.y : 0;
    const int b_req = DFLY_MODE ? (t / width) : t;
    const int b_slot = DFLY_MODE ? (t % width) : 0;
    if ((DFLY_MODE ? live_i8[b_req] : live_i8[t]) == 0)
    {
        if constexpr (!SPLIT_K_MODE)
        {
            int4 z = make_int4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int idx = i * 32 + lane_id;
                *reinterpret_cast<int4*>(out + (size_t)t * sout_t + (size_t)(idx >> 4) * sout_h + dw * 128 + (idx & 15) * 8) = z;
            }
        }
        return;
    }

    FragA q_c[8];
    FragA q_r;
    {
        int4* ws = sh_kc + dw * 256;
        const half* ql = q_lat + (size_t)t * sql_t;
        const half* qp = q_pe  + (size_t)t * sqp_t;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int idx = i * 32 + lane_id;
            int r = idx >> 4;
            int c = idx & 15;
            ws[r * 16 + (c ^ (r & 7))] = *reinterpret_cast<const int4*>(ql + (size_t)r * sql_h + dw * 128 + c * 8);
        }
        __syncwarp();
        const int lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);
        const int lc = (lane_id >> 4);
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            ldsm4(q_c[k], ws + lr * 16 + ((k * 2 + lc) ^ (lr & 7)));
        __syncwarp();
        ws[(lane_id >> 1) * 2 + (lane_id & 1)] = *reinterpret_cast<const int4*>(qp + (size_t)(lane_id >> 1) * sqp_h + dw * 16 + (lane_id & 1) * 8);
        __syncwarp();
        ldsm4(q_r, ws + lr * 2 + lc);
    }
    __syncthreads();

    constexpr float LOG2E = 1.4426950408889634f;
    const float qk_scale = sm_scale * LOG2E;
    const int sr0 = lane_id >> 2;
    const int sr1 = sr0 + 8;
    const int sc0 = (lane_id & 3) * 2;
    float m_r0 = SPLIT_K_MODE ? -1e30f : (sinks[sr0] * LOG2E);
    float m_r1 = SPLIT_K_MODE ? -1e30f : (sinks[sr1] * LOG2E);
    float l_r0 = SPLIT_K_MODE ? 0.0f : 1.0f;
    float l_r1 = SPLIT_K_MODE ? 0.0f : 1.0f;

    FragC o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = {};

    const int32_t* my_cand = cand_pos + (size_t)b_req * scand_t;
    const int32_t* my_bt   = tok_bt   + (size_t)b_req * sbt_t;
    const int start_pos_df = DFLY_MODE ? starts[b_req] : 0;
    const int total_tiles  = (n_cand + 31) >> 5;
    const int tps          = SPLIT_K_MODE ? ((total_tiles + split_k - 1) / split_k) : total_tiles;
    const int tile_lo      = SPLIT_K_MODE ? (sp * tps) : 0;
    const int tile_hi      = SPLIT_K_MODE ? ((tile_lo + tps < total_tiles) ? (tile_lo + tps) : total_tiles) : total_tiles;
    const int b_lr = (lane_id & 7) + 8 * (lane_id >> 4);
    const int b_lc = (lane_id >> 3) & 1;
    const int p_lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);
    const int p_lc = (lane_id >> 4);

    for (int tile = tile_lo; tile < tile_hi; ++tile)
    {
        if (dw == 0)
        {
            int c_idx = tile * 32 + lane_id;
            int cp = (c_idx < n_cand) ? my_cand[c_idx] : -1;
            bool ok = DFLY_MODE ? ((cp >= 0) && (cp < start_pos_df)) : (cp >= 0);
            int64_t flat = 0;
            if (ok)
            {
                int pidx = PT128 ? (cp >> 7) : (cp / page_tokens);
                int poff = PT128 ? (cp & 127) : (cp % page_tokens);
                if (pidx >= max_pages) pidx = max_pages - 1;
                int page = my_bt[pidx];
                if (page < 0) page = 0;
                flat = PT128 ? (((int64_t)page << 7) | poff) : ((int64_t)page * page_tokens + poff);
            }
            sh_flat[lane_id] = flat;
            uint32_t vm = __ballot_sync(0xffffffff, ok);
            if (lane_id == 0) sh_vm[0] = vm;
        }
        __syncthreads();
        const uint32_t vmask = sh_vm[0];
        if (vmask == 0) { __syncthreads(); continue; }

        uint4 rq0[4], rq1[4];
        half  rsc[4];
        bool  rval[4];
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            int gidx = iter * 128 + tid;
            int r_base = gidx >> 4;
            int g = gidx & 15;
            bool valid = ((vmask >> r_base) & 1u) != 0;
            rval[iter] = valid;
            if (valid)
            {
                int64_t flat = sh_flat[r_base];
                const int8_t* row_q = ckv_q + flat * 512 + g * 32;
                rsc[iter] = __ldg(&ckv_s[flat * 16 + g]);
                rq0[iter] = __ldg(reinterpret_cast<const uint4*>(row_q));
                rq1[iter] = __ldg(reinterpret_cast<const uint4*>(row_q + 16));
            }
        }
        uint4 kq0, kq1;
        half  ksc;
        bool  kval = false;
        if (tid < 64)
        {
            int r_base = tid >> 1;
            int g = tid & 1;
            kval = ((vmask >> r_base) & 1u) != 0;
            if (kval)
            {
                int64_t flat = sh_flat[r_base];
                ksc = __ldg(&kpe_s[flat * 2 + g]);
                kq0 = __ldg(reinterpret_cast<const uint4*>(kpe_q + flat * 64 + g * 32));
                kq1 = __ldg(reinterpret_cast<const uint4*>(kpe_q + flat * 64 + g * 32 + 16));
            }
        }

        #pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            int gidx = iter * 128 + tid;
            int r_base = gidx >> 4;
            int g = gidx & 15;
            int r_swz = r_base & 7;
            int d_w = g >> 2;
            int cb = (g & 3) * 4;
            int4* dst_row = sh_kc + d_w * (32 * 16) + r_base * 16;
            if (rval[iter])
            {
                half2 sc2 = __half2half2(rsc[iter]);
                half2 nb2 = __hmul2(sc2, __float2half2_rn(-1152.0f));
                half2 h[4];
                dequant_i8x4_to_h2x2(rq0[iter].x, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(rq0[iter].y, sc2, nb2, h[2], h[3]);
                dst_row[(cb + 0) ^ r_swz] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(rq0[iter].z, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(rq0[iter].w, sc2, nb2, h[2], h[3]);
                dst_row[(cb + 1) ^ r_swz] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(rq1[iter].x, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(rq1[iter].y, sc2, nb2, h[2], h[3]);
                dst_row[(cb + 2) ^ r_swz] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(rq1[iter].z, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(rq1[iter].w, sc2, nb2, h[2], h[3]);
                dst_row[(cb + 3) ^ r_swz] = *reinterpret_cast<const int4*>(h);
            }
            else
            {
                int4 z = make_int4(0, 0, 0, 0);
                dst_row[(cb + 0) ^ r_swz] = z;
                dst_row[(cb + 1) ^ r_swz] = z;
                dst_row[(cb + 2) ^ r_swz] = z;
                dst_row[(cb + 3) ^ r_swz] = z;
            }
        }
        if (tid < 64)
        {
            int r_base = tid >> 1;
            int g = tid & 1;
            int4* dst0 = sh_kpe + (g * 2 + 0) * (32 * 2) + r_base * 2;
            int4* dst1 = sh_kpe + (g * 2 + 1) * (32 * 2) + r_base * 2;
            if (kval)
            {
                half2 sc2 = __half2half2(ksc);
                half2 nb2 = __hmul2(sc2, __float2half2_rn(-1152.0f));
                half2 h[4];
                dequant_i8x4_to_h2x2(kq0.x, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(kq0.y, sc2, nb2, h[2], h[3]);
                dst0[0] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(kq0.z, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(kq0.w, sc2, nb2, h[2], h[3]);
                dst0[1] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(kq1.x, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(kq1.y, sc2, nb2, h[2], h[3]);
                dst1[0] = *reinterpret_cast<const int4*>(h);
                dequant_i8x4_to_h2x2(kq1.z, sc2, nb2, h[0], h[1]); dequant_i8x4_to_h2x2(kq1.w, sc2, nb2, h[2], h[3]);
                dst1[1] = *reinterpret_cast<const int4*>(h);
            }
            else
            {
                int4 z = make_int4(0, 0, 0, 0);
                dst0[0] = z; dst0[1] = z;
                dst1[0] = z; dst1[1] = z;
            }
        }
        __syncthreads();

        const int4* my_kc = sh_kc + dw * (32 * 16);
        const int4* my_kp = sh_kpe + dw * (32 * 2);
        FragC s_acc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_acc[i] = {};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns)
            {
                int kr = ns * 16 + b_lr;
                FragA kbp;
                ldsm4(kbp, my_kc + kr * 16 + ((ks * 2 + b_lc) ^ (kr & 7)));
                FragB kb0, kb1;
                kb0[0] = kbp[0]; kb0[1] = kbp[1];
                kb1[0] = kbp[2]; kb1[1] = kbp[3];
                ptx_mma_m16n8k16(q_c[ks], kb0, s_acc[ns * 2]);
                ptx_mma_m16n8k16(q_c[ks], kb1, s_acc[ns * 2 + 1]);
            }
        }
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns)
        {
            int kr = ns * 16 + b_lr;
            FragA kbp;
            ldsm4(kbp, my_kp + kr * 2 + b_lc);
            FragB kb0, kb1;
            kb0[0] = kbp[0]; kb0[1] = kbp[1];
            kb1[0] = kbp[2]; kb1[1] = kbp[3];
            ptx_mma_m16n8k16(q_r, kb0, s_acc[ns * 2]);
            ptx_mma_m16n8k16(q_r, kb1, s_acc[ns * 2 + 1]);
        }

        if (dw > 0)
        {
            float* dst = sh_s + (dw - 1) * (16 * 32);
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                dst[sr0 * 32 + c]     = s_acc[n][0];
                dst[sr0 * 32 + c + 1] = s_acc[n][1];
                dst[sr1 * 32 + c]     = s_acc[n][2];
                dst[sr1 * 32 + c + 1] = s_acc[n][3];
            }
        }
        __syncthreads();

        if (dw == 0)
        {
            const float* s1 = sh_s + 0 * (16 * 32);
            const float* s2 = sh_s + 1 * (16 * 32);
            const float* s3 = sh_s + 2 * (16 * 32);
            float r0_max = -1e30f, r1_max = -1e30f;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                float a0 = (s_acc[n][0] + s1[sr0 * 32 + c]     + s2[sr0 * 32 + c]     + s3[sr0 * 32 + c])     * qk_scale;
                float a1 = (s_acc[n][1] + s1[sr0 * 32 + c + 1] + s2[sr0 * 32 + c + 1] + s3[sr0 * 32 + c + 1]) * qk_scale;
                float b0 = (s_acc[n][2] + s1[sr1 * 32 + c]     + s2[sr1 * 32 + c]     + s3[sr1 * 32 + c])     * qk_scale;
                float b1 = (s_acc[n][3] + s1[sr1 * 32 + c + 1] + s2[sr1 * 32 + c + 1] + s3[sr1 * 32 + c + 1]) * qk_scale;
                s_acc[n][0] = ((vmask >> c) & 1u)       ? a0 : -1e30f;
                s_acc[n][1] = ((vmask >> (c + 1)) & 1u) ? a1 : -1e30f;
                s_acc[n][2] = ((vmask >> c) & 1u)       ? b0 : -1e30f;
                s_acc[n][3] = ((vmask >> (c + 1)) & 1u) ? b1 : -1e30f;
                r0_max = fmaxf(r0_max, fmaxf(s_acc[n][0], s_acc[n][1]));
                r1_max = fmaxf(r1_max, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
            r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 1, 4));
            r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 2, 4));
            r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 1, 4));
            r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 2, 4));

            float m0_new = fmaxf(m_r0, r0_max);
            float m1_new = fmaxf(m_r1, r1_max);
            float alpha0 = exp2f(m_r0 - m0_new);
            float alpha1 = exp2f(m_r1 - m1_new);
            m_r0 = m0_new;
            m_r1 = m1_new;

            float r0_sum = 0.0f, r1_sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                float p00 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][0] - m0_new) : 0.0f;
                float p01 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][1] - m0_new) : 0.0f;
                float p10 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][2] - m1_new) : 0.0f;
                float p11 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][3] - m1_new) : 0.0f;
                r0_sum += p00 + p01;
                r1_sum += p10 + p11;
                *reinterpret_cast<half2*>(sh_p + sr0 * 32 + c) = __floats2half2_rn(p00, p01);
                *reinterpret_cast<half2*>(sh_p + sr1 * 32 + c) = __floats2half2_rn(p10, p11);
            }
            r0_sum += __shfl_xor_sync(0xffffffff, r0_sum, 1, 4);
            r0_sum += __shfl_xor_sync(0xffffffff, r0_sum, 2, 4);
            r1_sum += __shfl_xor_sync(0xffffffff, r1_sum, 1, 4);
            r1_sum += __shfl_xor_sync(0xffffffff, r1_sum, 2, 4);
            l_r0 = l_r0 * alpha0 + r0_sum;
            l_r1 = l_r1 * alpha1 + r1_sum;
            if ((lane_id & 3) == 0)
            {
                sh_alp[sr0] = alpha0;
                sh_alp[sr1] = alpha1;
            }
        }
        __syncthreads();

        const float a0 = sh_alp[sr0], a1 = sh_alp[sr1];
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
        }
        const int4* my_p_i4 = reinterpret_cast<const int4*>(sh_p);
        FragA p0, p1;
        ldsm4(p0, my_p_i4 + p_lr * 4 + p_lc);
        ldsm4(p1, my_p_i4 + p_lr * 4 + 2 + p_lc);
        const int v_swz0 = p_lr & 7;
        const int v_swz1 = (16 + p_lr) & 7;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb)
        {
            int nc = nb * 2 + p_lc;
            FragA vp0, vp1;
            ldsm4_trans(vp0, my_kc + p_lr * 16 + (nc ^ v_swz0));
            ldsm4_trans(vp1, my_kc + (16 + p_lr) * 16 + (nc ^ v_swz1));
            FragB vb0, vb1, vb2, vb3;
            vb0[0] = vp0[0]; vb0[1] = vp0[1];
            vb1[0] = vp0[2]; vb1[1] = vp0[3];
            vb2[0] = vp1[0]; vb2[1] = vp1[1];
            vb3[0] = vp1[2]; vb3[1] = vp1[3];
            ptx_mma_m16n8k16(p0, vb0, o_acc[nb * 2]);
            ptx_mma_m16n8k16(p0, vb1, o_acc[nb * 2 + 1]);
            ptx_mma_m16n8k16(p1, vb2, o_acc[nb * 2]);
            ptx_mma_m16n8k16(p1, vb3, o_acc[nb * 2 + 1]);
        }
        __syncthreads();
    }

    if constexpr (DFLY_MODE)
    {
        if (sp == 0)
        {
            int4* my_kc = sh_kc  + dw * (32 * 16);
            int4* my_kp = sh_kpe + dw * (32 * 2);
            const int b_off = b_req * width;
            #pragma unroll
            for (int r = 0; r < 32; ++r)
            {
                if (r <= b_slot)
                {
                    if (lane_id < 16)
                        my_kc[r * 16 + (lane_id ^ (r & 7))] = *reinterpret_cast<const int4*>(b_ckv + (size_t)(b_off + r) * 512 + dw * 128 + lane_id * 8);
                    if (lane_id < 2)
                        my_kp[r * 2 + lane_id] = *reinterpret_cast<const int4*>(b_kpe + (size_t)(b_off + r) * 64 + dw * 16 + lane_id * 8);
                }
                else
                {
                    if (lane_id < 16) my_kc[r * 16 + (lane_id ^ (r & 7))] = make_int4(0, 0, 0, 0);
                    if (lane_id < 2)  my_kp[r * 2 + lane_id] = make_int4(0, 0, 0, 0);
                }
            }
            __syncthreads();
            const uint32_t vmask = (b_slot >= 31) ? 0xffffffffu : ((1u << (b_slot + 1)) - 1u);
            FragC s_acc[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_acc[i] = {};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks)
            {
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns)
                {
                    int kr = ns * 16 + b_lr;
                    FragA kbp;
                    ldsm4(kbp, my_kc + kr * 16 + ((ks * 2 + b_lc) ^ (kr & 7)));
                    FragB kb0, kb1;
                    kb0[0] = kbp[0]; kb0[1] = kbp[1]; kb1[0] = kbp[2]; kb1[1] = kbp[3];
                    ptx_mma_m16n8k16(q_c[ks], kb0, s_acc[ns * 2]);
                    ptx_mma_m16n8k16(q_c[ks], kb1, s_acc[ns * 2 + 1]);
                }
            }
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns)
            {
                int kr = ns * 16 + b_lr;
                FragA kbp;
                ldsm4(kbp, my_kp + kr * 2 + b_lc);
                FragB kb0, kb1;
                kb0[0] = kbp[0]; kb0[1] = kbp[1]; kb1[0] = kbp[2]; kb1[1] = kbp[3];
                ptx_mma_m16n8k16(q_r, kb0, s_acc[ns * 2]);
                ptx_mma_m16n8k16(q_r, kb1, s_acc[ns * 2 + 1]);
            }
            if (dw > 0)
            {
                float* dst = sh_s + (dw - 1) * (16 * 32);
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                {
                    int c = n * 8 + sc0;
                    dst[sr0 * 32 + c]     = s_acc[n][0];
                    dst[sr0 * 32 + c + 1] = s_acc[n][1];
                    dst[sr1 * 32 + c]     = s_acc[n][2];
                    dst[sr1 * 32 + c + 1] = s_acc[n][3];
                }
            }
            __syncthreads();
            if (dw == 0)
            {
                const float* s1 = sh_s + 0 * (16 * 32);
                const float* s2 = sh_s + 1 * (16 * 32);
                const float* s3 = sh_s + 2 * (16 * 32);
                float r0_max = -1e30f, r1_max = -1e30f;
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                {
                    int c = n * 8 + sc0;
                    float a0 = (s_acc[n][0] + s1[sr0 * 32 + c]     + s2[sr0 * 32 + c]     + s3[sr0 * 32 + c])     * qk_scale;
                    float a1 = (s_acc[n][1] + s1[sr0 * 32 + c + 1] + s2[sr0 * 32 + c + 1] + s3[sr0 * 32 + c + 1]) * qk_scale;
                    float b0 = (s_acc[n][2] + s1[sr1 * 32 + c]     + s2[sr1 * 32 + c]     + s3[sr1 * 32 + c])     * qk_scale;
                    float b1 = (s_acc[n][3] + s1[sr1 * 32 + c + 1] + s2[sr1 * 32 + c + 1] + s3[sr1 * 32 + c + 1]) * qk_scale;
                    s_acc[n][0] = ((vmask >> c) & 1u)       ? a0 : -1e30f;
                    s_acc[n][1] = ((vmask >> (c + 1)) & 1u) ? a1 : -1e30f;
                    s_acc[n][2] = ((vmask >> c) & 1u)       ? b0 : -1e30f;
                    s_acc[n][3] = ((vmask >> (c + 1)) & 1u) ? b1 : -1e30f;
                    r0_max = fmaxf(r0_max, fmaxf(s_acc[n][0], s_acc[n][1]));
                    r1_max = fmaxf(r1_max, fmaxf(s_acc[n][2], s_acc[n][3]));
                }
                r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 1, 4));
                r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 2, 4));
                r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 1, 4));
                r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 2, 4));
                float m0_new = fmaxf(m_r0, r0_max), m1_new = fmaxf(m_r1, r1_max);
                float alpha0 = exp2f(m_r0 - m0_new), alpha1 = exp2f(m_r1 - m1_new);
                m_r0 = m0_new; m_r1 = m1_new;
                float r0_sum = 0.0f, r1_sum = 0.0f;
                #pragma unroll
                for (int n = 0; n < 4; ++n)
                {
                    int c = n * 8 + sc0;
                    float p00 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][0] - m0_new) : 0.0f;
                    float p01 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][1] - m0_new) : 0.0f;
                    float p10 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][2] - m1_new) : 0.0f;
                    float p11 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][3] - m1_new) : 0.0f;
                    r0_sum += p00 + p01; r1_sum += p10 + p11;
                    *reinterpret_cast<half2*>(sh_p + sr0 * 32 + c) = __floats2half2_rn(p00, p01);
                    *reinterpret_cast<half2*>(sh_p + sr1 * 32 + c) = __floats2half2_rn(p10, p11);
                }
                r0_sum += __shfl_xor_sync(0xffffffff, r0_sum, 1, 4);
                r0_sum += __shfl_xor_sync(0xffffffff, r0_sum, 2, 4);
                r1_sum += __shfl_xor_sync(0xffffffff, r1_sum, 1, 4);
                r1_sum += __shfl_xor_sync(0xffffffff, r1_sum, 2, 4);
                l_r0 = l_r0 * alpha0 + r0_sum; l_r1 = l_r1 * alpha1 + r1_sum;
                if ((lane_id & 3) == 0) { sh_alp[sr0] = alpha0; sh_alp[sr1] = alpha1; }
            }
            __syncthreads();
            const float a0 = sh_alp[sr0], a1 = sh_alp[sr1];
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni)
            {
                o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
                o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
            }
            const int4* my_p_i4 = reinterpret_cast<const int4*>(sh_p);
            FragA p0, p1;
            ldsm4(p0, my_p_i4 + p_lr * 4 + p_lc);
            ldsm4(p1, my_p_i4 + p_lr * 4 + 2 + p_lc);
            const int v_swz0 = p_lr & 7, v_swz1 = (16 + p_lr) & 7;
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb)
            {
                int nc = nb * 2 + p_lc;
                FragA vp0, vp1;
                ldsm4_trans(vp0, my_kc + p_lr * 16 + (nc ^ v_swz0));
                ldsm4_trans(vp1, my_kc + (16 + p_lr) * 16 + (nc ^ v_swz1));
                FragB vb0, vb1, vb2, vb3;
                vb0[0] = vp0[0]; vb0[1] = vp0[1]; vb1[0] = vp0[2]; vb1[1] = vp0[3];
                vb2[0] = vp1[0]; vb2[1] = vp1[1]; vb3[0] = vp1[2]; vb3[1] = vp1[3];
                ptx_mma_m16n8k16(p0, vb0, o_acc[nb * 2]);
                ptx_mma_m16n8k16(p0, vb1, o_acc[nb * 2 + 1]);
                ptx_mma_m16n8k16(p1, vb2, o_acc[nb * 2]);
                ptx_mma_m16n8k16(p1, vb3, o_acc[nb * 2 + 1]);
            }
            __syncthreads();
        }
    }

    if constexpr (SPLIT_K_MODE)
    {
        if (dw == 0 && (lane_id & 3) == 0)
        {
            sh_alp[sr0] = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
            sh_alp[sr1] = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
            lse_out[(size_t)(t * 16 + sr0) * split_k + sp] = (l_r0 > 0.0f) ? (m_r0 + log2f(l_r0)) : -1e30f;
            lse_out[(size_t)(t * 16 + sr1) * split_k + sp] = (l_r1 > 0.0f) ? (m_r1 + log2f(l_r1)) : -1e30f;
        }
        __syncthreads();
        const float il0 = sh_alp[sr0], il1 = sh_alp[sr1];
        float* acc_r0 = acc_out + ((size_t)(t * 16 + sr0) * split_k + sp) * 512 + dw * 128 + sc0;
        float* acc_r1 = acc_out + ((size_t)(t * 16 + sr1) * split_k + sp) * 512 + dw * 128 + sc0;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            *reinterpret_cast<float2*>(acc_r0 + ni * 8) = make_float2(o_acc[ni][0] * il0, o_acc[ni][1] * il0);
            *reinterpret_cast<float2*>(acc_r1 + ni * 8) = make_float2(o_acc[ni][2] * il1, o_acc[ni][3] * il1);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
    }
    else
    {
        if (dw == 0 && (lane_id & 3) == 0)
        {
            sh_alp[sr0] = 1.0f / l_r0;
            sh_alp[sr1] = 1.0f / l_r1;
        }
        __syncthreads();
        const float il0 = sh_alp[sr0], il1 = sh_alp[sr1];
        half* out_r0 = out + (size_t)t * sout_t + (size_t)sr0 * sout_h + dw * 128 + sc0;
        half* out_r1 = out + (size_t)t * sout_t + (size_t)sr1 * sout_h + dw * 128 + sc0;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            *reinterpret_cast<half2*>(out_r0 + ni * 8) = __floats2half2_rn(o_acc[ni][0] * il0, o_acc[ni][1] * il0);
            *reinterpret_cast<half2*>(out_r1 + ni * 8) = __floats2half2_rn(o_acc[ni][2] * il1, o_acc[ni][3] * il1);
        }
    }
}

// =========================================================================
// Kernel 2: v5 Zero-Spill Q-in-Registers 2-Stage cp.async Sliding-Window MLA Prefill
// 256 threads (2 mg x 4 dw), bps=1 -> 227 regs (0 spills), 88 KB SMEM, reads ckv ONCE/32 heads!
// =========================================================================
#define SLIDE_V5_SMEM 90112  // 2x32KB sh_kc + 2x4KB sh_kpe + 12KB sh_s + 2KB sh_p + 128B sh_alp = 86.1 KB

template <bool HAS_CHUNK_KEYS, bool SPLIT_K_MODE = false>
__global__ __launch_bounds__(256, 1)
void hy4_sliding_mla_prefill_v5_kernel(
    const half* __restrict__ q_lat,
    const half* __restrict__ q_pe,
    const half* __restrict__ ckv,
    const half* __restrict__ kpe,
    const half* __restrict__ win_ckv,
    const half* __restrict__ win_kpe,
    const float* __restrict__ sinks,
    const int32_t* __restrict__ rows,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ qstart,
    const int32_t* __restrict__ req_arr,
    const int32_t* __restrict__ pos_arr,
    const int8_t* __restrict__ live_i8,
    half* __restrict__ out,
    const int sql_t, const int sql_h,
    const int sqp_t, const int sqp_h,
    const int sout_t, const int sout_h,
    const int wc_s0, const int wc_s1,
    const int wp_s0, const int wp_s1,
    const float sm_scale,
    const int W,
    float* __restrict__ acc_out = nullptr,
    float* __restrict__ lse_out = nullptr,
    const int split_k = 1
)
{
    extern __shared__ char smem_raw[];
    int4*  sh_kc  = reinterpret_cast<int4*>(smem_raw);          // 65536 B: 2 stages x 32KB
    int4*  sh_kpe = reinterpret_cast<int4*>(smem_raw + 65536);  //  8192 B: 2 stages x 4KB
    float* sh_s   = reinterpret_cast<float*>(smem_raw + 73728); // 12288 B: 2 mg x 3 x 2KB
    half*  sh_p   = reinterpret_cast<half*>(smem_raw + 86016);  //  2048 B: 2 mg x 1KB
    float* sh_alp = reinterpret_cast<float*>(smem_raw + 88064); //   128 B

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int mg = warp_id >> 2;
    const int dw = warp_id & 3;

    const int sp = SPLIT_K_MODE ? (int)blockIdx.y : 0;
    if (live_i8[t] == 0)
    {
        if constexpr (!SPLIT_K_MODE)
        {
            const int h_base = mg * 16;
            const int d_base = dw * 128;
            int4 z = make_int4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int idx = i * 32 + lane_id;
                *reinterpret_cast<int4*>(out + (size_t)t * sout_t + (size_t)(h_base + (idx >> 4)) * sout_h + d_base + (idx & 15) * 8) = z;
            }
        }
        return;
    }

    const int req = req_arr[t];
    const int row = rows[req];
    const int pos = pos_arr[t];
    const int req_start = starts[req];
    const int req_base = qstart[req];
    const int win_lo = (pos - (W - 1)) > 0 ? (pos - (W - 1)) : 0;
    const int total_tiles = (pos >= win_lo) ? ((pos - win_lo + 1 + 31) >> 5) : 0;
    const bool w_pow2 = (W > 0) && ((W & (W - 1)) == 0);
    const int  w_mask = W - 1;
    const half* ring_ckv = win_ckv + (size_t)row * wc_s0;
    const half* ring_kpe = win_kpe + (size_t)row * wp_s0;

    // Load Q once into registers (staged through sh_kc stage 0)
    FragA q_c[8];
    FragA q_r;
    {
        int4* ws = sh_kc + warp_id * 256;
        const half* ql = q_lat + (size_t)t * sql_t;
        const half* qp = q_pe  + (size_t)t * sqp_t;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int idx = i * 32 + lane_id;
            int r = idx >> 4;
            int c = idx & 15;
            ws[r * 16 + (c ^ (r & 7))] = *reinterpret_cast<const int4*>(ql + (size_t)(mg * 16 + r) * sql_h + dw * 128 + c * 8);
        }
        __syncwarp();
        const int lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);
        const int lc = (lane_id >> 4);
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            ldsm4(q_c[k], ws + lr * 16 + ((k * 2 + lc) ^ (lr & 7)));
        __syncwarp();
        ws[(lane_id >> 1) * 2 + (lane_id & 1)] = *reinterpret_cast<const int4*>(qp + (size_t)(mg * 16 + (lane_id >> 1)) * sqp_h + dw * 16 + (lane_id & 1) * 8);
        __syncwarp();
        ldsm4(q_r, ws + lr * 2 + lc);
    }
    __syncthreads();

    constexpr float LOG2E = 1.4426950408889634f;
    const float qk_scale = sm_scale * LOG2E;
    const int sr0 = lane_id >> 2;
    const int sr1 = sr0 + 8;
    const int sc0 = (lane_id & 3) * 2;
    float m_r0 = SPLIT_K_MODE ? -1e30f : (sinks[mg * 16 + sr0] * LOG2E);
    float m_r1 = SPLIT_K_MODE ? -1e30f : (sinks[mg * 16 + sr1] * LOG2E);
    float l_r0 = SPLIT_K_MODE ? 0.0f : 1.0f;
    float l_r1 = SPLIT_K_MODE ? 0.0f : 1.0f;

    FragC o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = {};

    const int b_lr = (lane_id & 7) + 8 * (lane_id >> 4);
    const int b_lc = (lane_id >> 3) & 1;
    const int p_lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);
    const int p_lc = (lane_id >> 4);

    auto issue_stage = [&](int tile, int stg)
    {
        const int kp_base = win_lo + tile * 32;
        const bool all_in_chunk = HAS_CHUNK_KEYS && (kp_base >= req_start);
        int4* dst_kc = sh_kc  + stg * (4 * 32 * 16);
        int4* dst_kp = sh_kpe + stg * (4 * 32 * 2);

        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int idx = i * 256 + tid;
            int r = idx >> 6;
            int c64 = idx & 63;
            int db = c64 >> 4;
            int c16 = c64 & 15;
            int4* dst = dst_kc + db * (32 * 16) + r * 16 + (c16 ^ (r & 7));
            int kp = kp_base + r;
            if (kp <= pos)
            {
                const half* src;
                if (all_in_chunk)
                    src = ckv + (size_t)(req_base + (kp - req_start)) * 512;
                else if constexpr (HAS_CHUNK_KEYS)
                    src = (kp >= req_start) ? (ckv + (size_t)(req_base + (kp - req_start)) * 512)
                                            : (ring_ckv + (size_t)(w_pow2 ? (kp & w_mask) : (kp % W)) * wc_s1);
                else
                    src = ring_ckv + (size_t)(w_pow2 ? (kp & w_mask) : (kp % W)) * wc_s1;
                cp_async(dst, src + c64 * 8);
            }
            else *dst = make_int4(0, 0, 0, 0);
        }
        {
            int r = tid >> 3;
            int c8 = tid & 7;
            int db = c8 >> 1;
            int c2 = c8 & 1;
            int4* dst = dst_kp + db * (32 * 2) + r * 2 + c2;
            int kp = kp_base + r;
            if (kp <= pos)
            {
                const half* src;
                if (all_in_chunk)
                    src = kpe + (size_t)(req_base + (kp - req_start)) * 64;
                else if constexpr (HAS_CHUNK_KEYS)
                    src = (kp >= req_start) ? (kpe + (size_t)(req_base + (kp - req_start)) * 64)
                                            : (ring_kpe + (size_t)(w_pow2 ? (kp & w_mask) : (kp % W)) * wp_s1);
                else
                    src = ring_kpe + (size_t)(w_pow2 ? (kp & w_mask) : (kp % W)) * wp_s1;
                cp_async(dst, src + c8 * 8);
            }
            else *dst = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
    };

    const int tps = SPLIT_K_MODE ? ((total_tiles + split_k - 1) / split_k) : total_tiles;
    const int tile_lo = SPLIT_K_MODE ? (sp * tps) : 0;
    const int tile_hi = SPLIT_K_MODE ? ((tile_lo + tps < total_tiles) ? (tile_lo + tps) : total_tiles) : total_tiles;
    if (tile_lo < tile_hi) issue_stage(tile_lo, tile_lo & 1);

    for (int tile = tile_lo; tile < tile_hi; ++tile)
    {
        const int stg = tile & 1;
        if (tile + 1 < tile_hi)
        {
            issue_stage(tile + 1, stg ^ 1);
            cp_async_wait<1>();
        }
        else
        {
            cp_async_wait<0>();
        }
        __syncthreads();

        const int kp_base = win_lo + tile * 32;
        const int rem = pos - kp_base + 1;
        const uint32_t vmask = (rem >= 32) ? 0xffffffffu : ((1u << rem) - 1u);

        const int4* my_kc = sh_kc  + stg * (4 * 32 * 16) + dw * (32 * 16);
        const int4* my_kp = sh_kpe + stg * (4 * 32 * 2)  + dw * (32 * 2);
        FragC s_acc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_acc[i] = {};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns)
            {
                int kr = ns * 16 + b_lr;
                FragA kbp;
                ldsm4(kbp, my_kc + kr * 16 + ((ks * 2 + b_lc) ^ (kr & 7)));
                FragB kb0, kb1;
                kb0[0] = kbp[0]; kb0[1] = kbp[1];
                kb1[0] = kbp[2]; kb1[1] = kbp[3];
                ptx_mma_m16n8k16(q_c[ks], kb0, s_acc[ns * 2]);
                ptx_mma_m16n8k16(q_c[ks], kb1, s_acc[ns * 2 + 1]);
            }
        }
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns)
        {
            int kr = ns * 16 + b_lr;
            FragA kbp;
            ldsm4(kbp, my_kp + kr * 2 + b_lc);
            FragB kb0, kb1;
            kb0[0] = kbp[0]; kb0[1] = kbp[1];
            kb1[0] = kbp[2]; kb1[1] = kbp[3];
            ptx_mma_m16n8k16(q_r, kb0, s_acc[ns * 2]);
            ptx_mma_m16n8k16(q_r, kb1, s_acc[ns * 2 + 1]);
        }

        float* my_s   = sh_s   + mg * (3 * 16 * 32);
        half*  my_p   = sh_p   + mg * (16 * 32);
        float* my_alp = sh_alp + mg * 16;

        if (dw > 0)
        {
            float* dst = my_s + (dw - 1) * (16 * 32);
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                dst[sr0 * 32 + c]     = s_acc[n][0];
                dst[sr0 * 32 + c + 1] = s_acc[n][1];
                dst[sr1 * 32 + c]     = s_acc[n][2];
                dst[sr1 * 32 + c + 1] = s_acc[n][3];
            }
        }
        __syncthreads();

        if (dw == 0)
        {
            const float* s1 = my_s + 0 * (16 * 32);
            const float* s2 = my_s + 1 * (16 * 32);
            const float* s3 = my_s + 2 * (16 * 32);
            float r0_max = -1e30f, r1_max = -1e30f;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                float a0 = (s_acc[n][0] + s1[sr0 * 32 + c]     + s2[sr0 * 32 + c]     + s3[sr0 * 32 + c])     * qk_scale;
                float a1 = (s_acc[n][1] + s1[sr0 * 32 + c + 1] + s2[sr0 * 32 + c + 1] + s3[sr0 * 32 + c + 1]) * qk_scale;
                float b0 = (s_acc[n][2] + s1[sr1 * 32 + c]     + s2[sr1 * 32 + c]     + s3[sr1 * 32 + c])     * qk_scale;
                float b1 = (s_acc[n][3] + s1[sr1 * 32 + c + 1] + s2[sr1 * 32 + c + 1] + s3[sr1 * 32 + c + 1]) * qk_scale;
                s_acc[n][0] = ((vmask >> c) & 1u)       ? a0 : -1e30f;
                s_acc[n][1] = ((vmask >> (c + 1)) & 1u) ? a1 : -1e30f;
                s_acc[n][2] = ((vmask >> c) & 1u)       ? b0 : -1e30f;
                s_acc[n][3] = ((vmask >> (c + 1)) & 1u) ? b1 : -1e30f;
                r0_max = fmaxf(r0_max, fmaxf(s_acc[n][0], s_acc[n][1]));
                r1_max = fmaxf(r1_max, fmaxf(s_acc[n][2], s_acc[n][3]));
            }
            r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 1, 4));
            r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffff, r0_max, 2, 4));
            r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 1, 4));
            r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffff, r1_max, 2, 4));

            float m0_new = fmaxf(m_r0, r0_max);
            float m1_new = fmaxf(m_r1, r1_max);
            float alpha0 = exp2f(m_r0 - m0_new);
            float alpha1 = exp2f(m_r1 - m1_new);
            m_r0 = m0_new;
            m_r1 = m1_new;

            float r0_sum = 0.0f, r1_sum = 0.0f;
            #pragma unroll
            for (int n = 0; n < 4; ++n)
            {
                int c = n * 8 + sc0;
                float p00 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][0] - m0_new) : 0.0f;
                float p01 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][1] - m0_new) : 0.0f;
                float p10 = ((vmask >> c) & 1u)       ? exp2f(s_acc[n][2] - m1_new) : 0.0f;
                float p11 = ((vmask >> (c + 1)) & 1u) ? exp2f(s_acc[n][3] - m1_new) : 0.0f;
                r0_sum += p00 + p01;
                r1_sum += p10 + p11;
                *reinterpret_cast<half2*>(my_p + sr0 * 32 + c) = __floats2half2_rn(p00, p01);
                *reinterpret_cast<half2*>(my_p + sr1 * 32 + c) = __floats2half2_rn(p10, p11);
            }
            r0_sum += __shfl_xor_sync(0xffffffff, r0_sum, 1, 4);
            r0_sum += __shfl_xor_sync(0xffffffff, r0_sum, 2, 4);
            r1_sum += __shfl_xor_sync(0xffffffff, r1_sum, 1, 4);
            r1_sum += __shfl_xor_sync(0xffffffff, r1_sum, 2, 4);
            l_r0 = l_r0 * alpha0 + r0_sum;
            l_r1 = l_r1 * alpha1 + r1_sum;
            if ((lane_id & 3) == 0)
            {
                my_alp[sr0] = alpha0;
                my_alp[sr1] = alpha1;
            }
        }
        __syncthreads();

        const float a0 = my_alp[sr0], a1 = my_alp[sr1];
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            o_acc[ni][0] *= a0; o_acc[ni][1] *= a0;
            o_acc[ni][2] *= a1; o_acc[ni][3] *= a1;
        }
        const int4* my_p_i4 = reinterpret_cast<const int4*>(my_p);
        FragA p0, p1;
        ldsm4(p0, my_p_i4 + p_lr * 4 + p_lc);
        ldsm4(p1, my_p_i4 + p_lr * 4 + 2 + p_lc);
        const int v_swz0 = p_lr & 7;
        const int v_swz1 = (16 + p_lr) & 7;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb)
        {
            int nc = nb * 2 + p_lc;
            FragA vp0, vp1;
            ldsm4_trans(vp0, my_kc + p_lr * 16 + (nc ^ v_swz0));
            ldsm4_trans(vp1, my_kc + (16 + p_lr) * 16 + (nc ^ v_swz1));
            FragB vb0, vb1, vb2, vb3;
            vb0[0] = vp0[0]; vb0[1] = vp0[1];
            vb1[0] = vp0[2]; vb1[1] = vp0[3];
            vb2[0] = vp1[0]; vb2[1] = vp1[1];
            vb3[0] = vp1[2]; vb3[1] = vp1[3];
            ptx_mma_m16n8k16(p0, vb0, o_acc[nb * 2]);
            ptx_mma_m16n8k16(p0, vb1, o_acc[nb * 2 + 1]);
            ptx_mma_m16n8k16(p1, vb2, o_acc[nb * 2]);
            ptx_mma_m16n8k16(p1, vb3, o_acc[nb * 2 + 1]);
        }
        __syncthreads();
    }

    float* my_alp = sh_alp + mg * 16;
    if constexpr (SPLIT_K_MODE)
    {
        if (dw == 0 && (lane_id & 3) == 0)
        {
            my_alp[sr0] = (l_r0 > 0.0f) ? (1.0f / l_r0) : 0.0f;
            my_alp[sr1] = (l_r1 > 0.0f) ? (1.0f / l_r1) : 0.0f;
            lse_out[(size_t)(t * 32 + mg * 16 + sr0) * split_k + sp] = (l_r0 > 0.0f) ? (m_r0 + log2f(l_r0)) : -1e30f;
            lse_out[(size_t)(t * 32 + mg * 16 + sr1) * split_k + sp] = (l_r1 > 0.0f) ? (m_r1 + log2f(l_r1)) : -1e30f;
        }
        __syncthreads();
        const float il0 = my_alp[sr0], il1 = my_alp[sr1];
        float* acc_r0 = acc_out + ((size_t)(t * 32 + mg * 16 + sr0) * split_k + sp) * 512 + dw * 128 + sc0;
        float* acc_r1 = acc_out + ((size_t)(t * 32 + mg * 16 + sr1) * split_k + sp) * 512 + dw * 128 + sc0;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            *reinterpret_cast<float2*>(acc_r0 + ni * 8) = make_float2(o_acc[ni][0] * il0, o_acc[ni][1] * il0);
            *reinterpret_cast<float2*>(acc_r1 + ni * 8) = make_float2(o_acc[ni][2] * il1, o_acc[ni][3] * il1);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
    }
    else
    {
        if (dw == 0 && (lane_id & 3) == 0)
        {
            my_alp[sr0] = 1.0f / l_r0;
            my_alp[sr1] = 1.0f / l_r1;
        }
        __syncthreads();
        const float il0 = my_alp[sr0], il1 = my_alp[sr1];
        half* out_r0 = out + (size_t)t * sout_t + (size_t)(mg * 16 + sr0) * sout_h + dw * 128 + sc0;
        half* out_r1 = out + (size_t)t * sout_t + (size_t)(mg * 16 + sr1) * sout_h + dw * 128 + sc0;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            *reinterpret_cast<half2*>(out_r0 + ni * 8) = __floats2half2_rn(o_acc[ni][0] * il0, o_acc[ni][1] * il0);
            *reinterpret_cast<half2*>(out_r1 + ni * 8) = __floats2half2_rn(o_acc[ni][2] * il1, o_acc[ni][3] * il1);
        }
    }
}

// =========================================================================
// Kernel 3: Fused Single-Pass Bit-Exact FP32 iHC Step (D=3072, H=4, 256t, 0 spills)
// Replaces ihc_norm_apply_add_fp32 + next ihc_pre_norm (cuts streams HBM traffic 2x!).
// Out-of-place streams_in -> streams_out for pure-functional Ignition graph tracing.
// =========================================================================
template <bool IN_BF16, bool W_BF16>
__global__ __launch_bounds__(256, 2)
void hy4_ihc_fused_step_kernel(
    const void* __restrict__ sub_x,
    const void* __restrict__ w_post,
    const float* __restrict__ streams_in,
    const float* __restrict__ post_prev,
    const float* __restrict__ next_fn,
    const float* __restrict__ next_base,
    const float* __restrict__ next_scale,
    const void* __restrict__ w_next_pre,
    float* __restrict__ streams_out,
    float* __restrict__ post_next,
    half* __restrict__ x_next_fp16,
    const int sub_s0,
    const float rms_eps,
    const float hc_eps,
    const float magnitude
)
{
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_red[8];
    __shared__ float sh_raw[8][8];
    __shared__ float sh_pre[4];
    __shared__ float sh_inv;

    float y_reg[12];
    float y_ss = 0.0f;
    if constexpr (IN_BF16)
    {
        const __nv_bfloat162* sub2 = reinterpret_cast<const __nv_bfloat162*>(
            reinterpret_cast<const __nv_bfloat16*>(sub_x) + (size_t)r * sub_s0);
        #pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            int base = (k * 256 + tid) * 2;
            float2 f0 = __bfloat1622float2(sub2[base]);
            float2 f1 = __bfloat1622float2(sub2[base + 1]);
            y_reg[k * 4 + 0] = f0.x; y_reg[k * 4 + 1] = f0.y;
            y_reg[k * 4 + 2] = f1.x; y_reg[k * 4 + 3] = f1.y;
            y_ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
    }
    else
    {
        const half2* sub2 = reinterpret_cast<const half2*>(
            reinterpret_cast<const half*>(sub_x) + (size_t)r * sub_s0);
        #pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            int base = (k * 256 + tid) * 2;
            float2 f0 = __half22float2(sub2[base]);
            float2 f1 = __half22float2(sub2[base + 1]);
            y_reg[k * 4 + 0] = f0.x; y_reg[k * 4 + 1] = f0.y;
            y_reg[k * 4 + 2] = f1.x; y_reg[k * 4 + 3] = f1.y;
            y_ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) y_ss += __shfl_xor_sync(0xffffffff, y_ss, d);
    if (lane == 0) sh_red[wid] = y_ss;
    __syncthreads();
    if (wid == 0)
    {
        float v = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
        if (lane == 0) sh_inv = rsqrtf(v * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    const float inv_y = sh_inv;

    if constexpr (W_BF16)
    {
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(w_post);
        #pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            int base = (k * 256 + tid) * 2;
            float2 w0 = __bfloat1622float2(__ldg(wp2 + base));
            float2 w1 = __bfloat1622float2(__ldg(wp2 + base + 1));
            y_reg[k * 4 + 0] *= inv_y * w0.x;
            y_reg[k * 4 + 1] *= inv_y * w0.y;
            y_reg[k * 4 + 2] *= inv_y * w1.x;
            y_reg[k * 4 + 3] *= inv_y * w1.y;
        }
    }
    else
    {
        const float4* wp4 = reinterpret_cast<const float4*>(w_post);
        #pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            float4 wv = __ldg(wp4 + k * 256 + tid);
            y_reg[k * 4 + 0] *= inv_y * wv.x;
            y_reg[k * 4 + 1] *= inv_y * wv.y;
            y_reg[k * 4 + 2] *= inv_y * wv.z;
            y_reg[k * 4 + 3] *= inv_y * wv.w;
        }
    }

    float pv[4] = { post_prev[r * 4 + 0], post_prev[r * 4 + 1], post_prev[r * 4 + 2], post_prev[r * 4 + 3] };
    float4 s_reg[4][3];
    float s_ss = 0.0f;
    float raw_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const float4* s_in4  = reinterpret_cast<const float4*>(streams_in  + (size_t)r * 12288);
    float4*       s_out4 = reinterpret_cast<float4*>(streams_out + (size_t)r * 12288);
    const float4* fn4    = reinterpret_cast<const float4*>(next_fn);

    #pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        float ph = pv[h];
        #pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            int idx4 = h * 768 + k * 256 + tid;
            float4 sv = s_in4[idx4];
            sv.x += ph * y_reg[k * 4 + 0];
            sv.y += ph * y_reg[k * 4 + 1];
            sv.z += ph * y_reg[k * 4 + 2];
            sv.w += ph * y_reg[k * 4 + 3];
            s_out4[idx4] = sv;
            s_reg[h][k] = sv;
            s_ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
            #pragma unroll
            for (int o = 0; o < 8; ++o)
            {
                float4 fv = __ldg(fn4 + o * 3072 + idx4);
                raw_acc[o] += sv.x * fv.x + sv.y * fv.y + sv.z * fv.z + sv.w * fv.w;
            }
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1)
    {
        s_ss += __shfl_xor_sync(0xffffffff, s_ss, d);
        #pragma unroll
        for (int o = 0; o < 8; ++o) raw_acc[o] += __shfl_xor_sync(0xffffffff, raw_acc[o], d);
    }
    if (lane == 0)
    {
        sh_red[wid] = s_ss;
        #pragma unroll
        for (int o = 0; o < 8; ++o) sh_raw[wid][o] = raw_acc[o];
    }
    __syncthreads();
    if (wid == 0)
    {
        float ss = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
        float inv_s = rsqrtf(ss * (1.0f / 12288.0f) + rms_eps);
        if (lane < 8)
        {
            float rv = sh_raw[0][lane] + sh_raw[1][lane] + sh_raw[2][lane] + sh_raw[3][lane]
                     + sh_raw[4][lane] + sh_raw[5][lane] + sh_raw[6][lane] + sh_raw[7][lane];
            float sc = (lane < 4) ? next_scale[0] : next_scale[1];
            float t = rv * inv_s * sc + next_base[lane];
            float sig = 1.0f / (1.0f + expf(-t));
            if (lane < 4) sh_pre[lane] = sig + hc_eps;
            else post_next[r * 4 + (lane - 4)] = magnitude * sig + hc_eps;
        }
    }
    __syncthreads();

    float pr0 = sh_pre[0], pr1 = sh_pre[1], pr2 = sh_pre[2], pr3 = sh_pre[3];
    float x_ss = 0.0f;
    float4 x_reg[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k)
    {
        float4 xv;
        xv.x = pr0 * s_reg[0][k].x + pr1 * s_reg[1][k].x + pr2 * s_reg[2][k].x + pr3 * s_reg[3][k].x;
        xv.y = pr0 * s_reg[0][k].y + pr1 * s_reg[1][k].y + pr2 * s_reg[2][k].y + pr3 * s_reg[3][k].y;
        xv.z = pr0 * s_reg[0][k].z + pr1 * s_reg[1][k].z + pr2 * s_reg[2][k].z + pr3 * s_reg[3][k].z;
        xv.w = pr0 * s_reg[0][k].w + pr1 * s_reg[1][k].w + pr2 * s_reg[2][k].w + pr3 * s_reg[3][k].w;
        x_reg[k] = xv;
        x_ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) x_ss += __shfl_xor_sync(0xffffffff, x_ss, d);
    if (lane == 0) sh_red[wid] = x_ss;
    __syncthreads();
    if (wid == 0)
    {
        float v = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
        if (lane == 0) sh_inv = rsqrtf(v * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    const float inv_x = sh_inv;

    half2* out2 = reinterpret_cast<half2*>(x_next_fp16 + (size_t)r * 3072);
    if constexpr (W_BF16)
    {
        const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(w_next_pre);
        #pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            int base = (k * 256 + tid) * 2;
            float2 w0 = __bfloat1622float2(__ldg(wn2 + base));
            float2 w1 = __bfloat1622float2(__ldg(wn2 + base + 1));
            out2[base]     = __floats2half2_rn(x_reg[k].x * inv_x * w0.x, x_reg[k].y * inv_x * w0.y);
            out2[base + 1] = __floats2half2_rn(x_reg[k].z * inv_x * w1.x, x_reg[k].w * inv_x * w1.y);
        }
    }
    else
    {
        const float4* wn4 = reinterpret_cast<const float4*>(w_next_pre);
        #pragma unroll
        for (int k = 0; k < 3; ++k)
        {
            float4 wv = __ldg(wn4 + k * 256 + tid);
            int base = (k * 256 + tid) * 2;
            out2[base]     = __floats2half2_rn(x_reg[k].x * inv_x * wv.x, x_reg[k].y * inv_x * wv.y);
            out2[base + 1] = __floats2half2_rn(x_reg[k].z * inv_x * wv.z, x_reg[k].w * inv_x * wv.w);
        }
    }
}

// =========================================================================
// Kernel 4: SM120 CUDA Paged DSA Indexer Scores (BT=64, BG=128, 256t, 40KB SMEM, bps=2, 0 spills)
// Handles both same_req fast Tensor Core path AND rare multi-request boundary fallback.
// =========================================================================
#define IDX_SCORES_SMEM (16384 + 16384 + 8192)  // 40960 B

__global__ __launch_bounds__(256, 2)
void hy4_paged_indexer_scores_kernel(
    const half* __restrict__ qi,
    const float* __restrict__ hw,
    const half* __restrict__ kpool,
    const int32_t* __restrict__ tok_bt,
    const int32_t* __restrict__ req_i32,
    const int32_t* __restrict__ own_g,
    const int8_t* __restrict__ live_i8,
    float* __restrict__ out,
    const int sqi_t, const int sqi_h, const int shw_t, const int sbt_t, const int sout_t,
    const float index_scale, const int max_pages, const int g_total, const int T_total, const int gpp
)
{
    const int tb = blockIdx.x;
    const int gb = blockIdx.y;
    const int t_base = tb * 64;
    const int g_base = gb * 128;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ int sh_max_og;
    __shared__ int sh_any_t;
    __shared__ int sh_min_req;
    __shared__ int sh_max_req;
    __shared__ int sh_own_g[64];
    __shared__ int8_t sh_live[64];

    if (tid == 0) { sh_max_og = 0; sh_any_t = T_total; sh_min_req = 0x7fffffff; sh_max_req = -1; }
    __syncthreads();

    if (tid < 64)
    {
        int ti = t_base + tid;
        int8_t lv = (ti < T_total) ? live_i8[ti] : 0;
        int og = (lv != 0) ? own_g[ti] : 0;
        sh_live[tid] = lv;
        sh_own_g[tid] = og;
        if (lv != 0)
        {
            int rq = req_i32[ti];
            atomicMax(&sh_max_og, og);
            atomicMin(&sh_any_t, ti);
            atomicMin(&sh_min_req, rq);
            atomicMax(&sh_max_req, rq);
        }
    }
    __syncthreads();
    const int max_og = sh_max_og;
    if (g_base >= max_og) return;

    extern __shared__ char smem_raw[];
    int4*  sh_kp = reinterpret_cast<int4*>(smem_raw);
    int4*  sh_q  = reinterpret_cast<int4*>(smem_raw + 16384);
    float* sh_hw = reinterpret_cast<float*>(smem_raw + 32768);

    const bool same_req = (sh_min_req == sh_max_req) && (sh_max_req >= 0);

    if (same_req)
    {
        const int any_t = sh_any_t;
        const int32_t* my_bt = tok_bt + (size_t)any_t * sbt_t;
        const bool gpp_pow2 = (gpp > 0) && ((gpp & (gpp - 1)) == 0);
        const int gpp_shift = __ffs(gpp) - 1;
        const int gpp_mask = gpp - 1;

        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int idx = i * 256 + tid;
            int r = idx >> 3;
            int c = idx & 7;
            int g = g_base + r;
            int4* dst = sh_kp + r * 8 + (c ^ (r & 7));
            if (g < g_total && g < max_og)
            {
                int pidx = gpp_pow2 ? (g >> gpp_shift) : (g / gpp);
                int goff = gpp_pow2 ? (g & gpp_mask)   : (g % gpp);
                if (pidx >= max_pages) pidx = max_pages - 1;
                int pg = my_bt[pidx];
                if (pg < 0) pg = 0;
                int64_t fg = gpp_pow2 ? (((int64_t)pg << gpp_shift) | goff) : ((int64_t)pg * gpp + goff);
                cp_async(dst, kpool + fg * 64 + c * 8);
            }
            else *dst = make_int4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            int idx = i * 256 + tid;
            int r = idx >> 3;
            int c4 = idx & 7;
            int ti = t_base + r;
            float4* dst = reinterpret_cast<float4*>(sh_hw + r * 32) + c4;
            if (ti < T_total && sh_live[r])
                cp_async(dst, hw + (size_t)ti * shw_t + c4 * 4);
            else
                *dst = make_float4(0, 0, 0, 0);
        }
        cp_async_fence();

        auto issue_q = [&](int h, int stg)
        {
            int4* dst_q = sh_q + stg * (64 * 8);
            #pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                int idx = i * 256 + tid;
                int r = idx >> 3;
                int c = idx & 7;
                int ti = t_base + r;
                int4* dst = dst_q + r * 8 + (c ^ (r & 7));
                if (ti < T_total && sh_live[r])
                    cp_async(dst, qi + (size_t)ti * sqi_t + (size_t)h * sqi_h + c * 8);
                else
                    *dst = make_int4(0, 0, 0, 0);
            }
            cp_async_fence();
        };

        issue_q(0, 0);

        const int mw = wid >> 1;
        const int nw = wid & 1;
        const int a_lr = (lane & 7) + 8 * ((lane >> 3) & 1);
        const int a_lc = (lane >> 4);
        const int b_lr = (lane & 7) + 8 * (lane >> 4);
        const int b_lc = (lane >> 3) & 1;
        const int sr0 = mw * 16 + (lane >> 2);
        const int sr1 = sr0 + 8;
        const int sc0 = nw * 64 + (lane & 3) * 2;

        FragC acc[8];
        #pragma unroll
        for (int n = 0; n < 8; ++n) acc[n] = {};

        for (int h = 0; h < 32; ++h)
        {
            int stg = h & 1;
            if (h + 1 < 32) { issue_q(h + 1, stg ^ 1); cp_async_wait<1>(); }
            else            { cp_async_wait<0>(); }
            __syncthreads();

            const int4* cur_q = sh_q + stg * (64 * 8) + mw * 16 * 8;
            const int4* cur_k = sh_kp + nw * 64 * 8;

            FragA qa[4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks)
                ldsm4(qa[ks], cur_q + a_lr * 8 + ((ks * 2 + a_lc) ^ (a_lr & 7)));

            const float w0 = sh_hw[sr0 * 32 + h];
            const float w1 = sh_hw[sr1 * 32 + h];

            #pragma unroll
            for (int np = 0; np < 4; ++np)
            {
                FragC d0 = {}, d1 = {};
                const int kr = np * 16 + b_lr;
                const int k_swz = kr & 7;
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks)
                {
                    FragA kbp;
                    ldsm4(kbp, cur_k + kr * 8 + ((ks * 2 + b_lc) ^ k_swz));
                    FragB kb0, kb1;
                    kb0[0] = kbp[0]; kb0[1] = kbp[1];
                    kb1[0] = kbp[2]; kb1[1] = kbp[3];
                    ptx_mma_m16n8k16(qa[ks], kb0, d0);
                    ptx_mma_m16n8k16(qa[ks], kb1, d1);
                }
                acc[np * 2 + 0][0] += fmaxf(d0[0] * index_scale, 0.0f) * w0;
                acc[np * 2 + 0][1] += fmaxf(d0[1] * index_scale, 0.0f) * w0;
                acc[np * 2 + 0][2] += fmaxf(d0[2] * index_scale, 0.0f) * w1;
                acc[np * 2 + 0][3] += fmaxf(d0[3] * index_scale, 0.0f) * w1;
                acc[np * 2 + 1][0] += fmaxf(d1[0] * index_scale, 0.0f) * w0;
                acc[np * 2 + 1][1] += fmaxf(d1[1] * index_scale, 0.0f) * w0;
                acc[np * 2 + 1][2] += fmaxf(d1[2] * index_scale, 0.0f) * w1;
                acc[np * 2 + 1][3] += fmaxf(d1[3] * index_scale, 0.0f) * w1;
            }
            __syncthreads();
        }

        const int t0 = t_base + sr0;
        const int t1 = t_base + sr1;
        const bool lv0 = (t0 < T_total) && (sh_live[sr0] != 0);
        const bool lv1 = (t1 < T_total) && (sh_live[sr1] != 0);
        const int og0 = lv0 ? sh_own_g[sr0] : 0;
        const int og1 = lv1 ? sh_own_g[sr1] : 0;

        float* out0 = out + (size_t)t0 * sout_t + g_base + sc0;
        float* out1 = out + (size_t)t1 * sout_t + g_base + sc0;
        #pragma unroll
        for (int n = 0; n < 8; ++n)
        {
            int gc = g_base + sc0 + n * 8;
            if (lv0)
            {
                if (gc + 1 < og0 && gc + 1 < g_total)
                    *reinterpret_cast<float2*>(out0 + n * 8) = make_float2(acc[n][0], acc[n][1]);
                else if (gc < og0 && gc < g_total)
                    out0[n * 8] = acc[n][0];
            }
            if (lv1)
            {
                if (gc + 1 < og1 && gc + 1 < g_total)
                    *reinterpret_cast<float2*>(out1 + n * 8) = make_float2(acc[n][2], acc[n][3]);
                else if (gc < og1 && gc < g_total)
                    out1[n * 8] = acc[n][2];
            }
        }
    }
    else
    {
        // Rare multi-request boundary block: exact per-row scalar/warp dot fallback
        for (int r = 0; r < 64; ++r)
        {
            int ti = t_base + r;
            if (ti >= T_total || !sh_live[r]) continue;
            int og = sh_own_g[r];
            if (g_base >= og) continue;
            const int32_t* my_bt = tok_bt + (size_t)ti * sbt_t;
            // Each thread tid in 0..127 handles one group g = g_base + tid
            if (tid < 128)
            {
                int g = g_base + tid;
                if (g < og && g < g_total)
                {
                    int pidx = g / gpp;
                    if (pidx >= max_pages) pidx = max_pages - 1;
                    int pg = my_bt[pidx];
                    if (pg < 0) pg = 0;
                    const half* kp_ptr = kpool + ((int64_t)pg * gpp + (g % gpp)) * 64;
                    float total = 0.0f;
                    for (int h = 0; h < 32; ++h)
                    {
                        const half* q_ptr = qi + (size_t)ti * sqi_t + (size_t)h * sqi_h;
                        float dot = 0.0f;
                        for (int d = 0; d < 64; ++d)
                            dot += __half2float(q_ptr[d]) * __half2float(kp_ptr[d]);
                        total += fmaxf(dot * index_scale, 0.0f) * hw[(size_t)ti * shw_t + h];
                    }
                    out[(size_t)ti * sout_t + g] = total;
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(128, 4)
void hy4_mla_combine_sinks_kernel(
    const float* __restrict__ acc_in,
    const float* __restrict__ lse_in,
    const float* __restrict__ sinks,
    const int8_t* __restrict__ live_i8,
    half* __restrict__ out,
    const int sout_t, const int sout_h,
    const int H, const int split_k
)
{
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    half* dst = out + (size_t)t * sout_t + (size_t)h * sout_h + tid * 4;

    if (live_i8[t] == 0)
    {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
        return;
    }

    constexpr float LOG2E = 1.4426950408889634f;
    const float sink_l2 = sinks[h] * LOG2E;
    const size_t base = (size_t)(t * H + h) * split_k;

    float m_all = sink_l2;
    for (int sp = 0; sp < split_k; ++sp)
    {
        float v = lse_in[base + sp];
        if (v > m_all) m_all = v;
    }

    float denom = exp2f(sink_l2 - m_all);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int sp = 0; sp < split_k; ++sp)
    {
        float v = lse_in[base + sp];
        if (v > -1e29f)
        {
            float w = exp2f(v - m_all);
            float4 a = *reinterpret_cast<const float4*>(acc_in + (base + sp) * 512 + tid * 4);
            sum.x += w * a.x;
            sum.y += w * a.y;
            sum.z += w * a.z;
            sum.w += w * a.w;
            denom += w;
        }
    }
    float inv_d = 1.0f / denom;
    *reinterpret_cast<half2*>(dst)     = __floats2half2_rn(sum.x * inv_d, sum.y * inv_d);
    *reinterpret_cast<half2*>(dst + 2) = __floats2half2_rn(sum.z * inv_d, sum.w * inv_d);
}

static void launch_mla_combine_pdl(
    int device, cudaStream_t stream, int T, int H, int split_k,
    const float* acc_ptr, const float* lse_ptr, const float* sinks_ptr,
    const int8_t* live_ptr, half* out_ptr, int sout_t, int sout_h
)
{
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device);
    if (cc_major >= 9)
    {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(T, H);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        void* args[] = { &acc_ptr, &lse_ptr, &sinks_ptr, &live_ptr, &out_ptr, &sout_t, &sout_h, &H, &split_k };
        cuda_check(cudaLaunchKernelExC(&cfg, (const void*)hy4_mla_combine_sinks_kernel, args));
    }
    else
    {
        hy4_mla_combine_sinks_kernel<<<dim3(T, H), 128, 0, stream>>>(
            acc_ptr, lse_ptr, sinks_ptr, live_ptr, out_ptr, sout_t, sout_h, H, split_k
        );
    }
}

#endif

void hy4_paged_dsa_mla_prefill
(
    const at::Tensor& q_lat, const at::Tensor& q_pe,
    const at::Tensor& ckv_q, const at::Tensor& ckv_s,
    const at::Tensor& kpe_q, const at::Tensor& kpe_s,
    const at::Tensor& sinks, const at::Tensor& tok_bt,
    const at::Tensor& cand_pos, const at::Tensor& live_i8,
    at::Tensor& out, const float sm_scale, const int page_tokens
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_paged_dsa_mla_prefill: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(q_lat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)q_lat.size(0);
    const int H = (int)q_lat.size(1);
    TORCH_CHECK((H == 16 || H == 32) && q_lat.size(2) == 512 && q_pe.size(2) == 64,
                "hy4_paged_dsa_mla_prefill: expects H in {16, 32}, D_C=512, D_R=64");
    if (!T) return;

    const int dev = q_lat.device().index();
    static uint32_t attr_mask_h32 = 0;
    static uint32_t attr_mask_h16 = 0;

    if (H == 16)
    {
        if (!(attr_mask_h16 & (1u << dev)))
        {
            cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_h16_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_H16_SMEM);
            cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_h16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_H16_SMEM);
            attr_mask_h16 |= (1u << dev);
        }
        if (page_tokens == 128)
            hy4_paged_dsa_mla_prefill_h16_kernel<true><<<T, 128, DSA_H16_SMEM, stream>>>(
                (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(),
                (const int8_t*)ckv_q.data_ptr(), (const half*)ckv_s.data_ptr(),
                (const int8_t*)kpe_q.data_ptr(), (const half*)kpe_s.data_ptr(),
                (const float*)sinks.data_ptr(), (const int32_t*)tok_bt.data_ptr(),
                (const int32_t*)cand_pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
                (half*)out.data_ptr(),
                (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
                (int)out.stride(0), (int)out.stride(1), (int)tok_bt.stride(0), (int)tok_bt.size(1),
                (int)cand_pos.stride(0), (int)cand_pos.size(1), sm_scale, page_tokens
            );
        else
            hy4_paged_dsa_mla_prefill_h16_kernel<false><<<T, 128, DSA_H16_SMEM, stream>>>(
                (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(),
                (const int8_t*)ckv_q.data_ptr(), (const half*)ckv_s.data_ptr(),
                (const int8_t*)kpe_q.data_ptr(), (const half*)kpe_s.data_ptr(),
                (const float*)sinks.data_ptr(), (const int32_t*)tok_bt.data_ptr(),
                (const int32_t*)cand_pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
                (half*)out.data_ptr(),
                (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
                (int)out.stride(0), (int)out.stride(1), (int)tok_bt.stride(0), (int)tok_bt.size(1),
                (int)cand_pos.stride(0), (int)cand_pos.size(1), sm_scale, page_tokens
            );
    }
    else
    {
        if (!(attr_mask_h32 & (1u << dev)))
        {
            cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_BPS2_SMEM);
            attr_mask_h32 |= (1u << dev);
        }
        hy4_paged_dsa_mla_prefill_kernel<<<T, 256, DSA_BPS2_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(),
            (const int8_t*)ckv_q.data_ptr(), (const half*)ckv_s.data_ptr(),
            (const int8_t*)kpe_q.data_ptr(), (const half*)kpe_s.data_ptr(),
            (const float*)sinks.data_ptr(), (const int32_t*)tok_bt.data_ptr(),
            (const int32_t*)cand_pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            (half*)out.data_ptr(),
            (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)tok_bt.stride(0), (int)tok_bt.size(1),
            (int)cand_pos.stride(0), (int)cand_pos.size(1), sm_scale, page_tokens
        );
    }
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_sliding_mla_prefill
(
    const at::Tensor& q_lat, const at::Tensor& q_pe,
    const at::Tensor& ckv, const at::Tensor& kpe,
    const at::Tensor& win_ckv, const at::Tensor& win_kpe,
    const at::Tensor& sinks, const at::Tensor& rows,
    const at::Tensor& starts, const at::Tensor& qstart,
    const at::Tensor& req, const at::Tensor& pos,
    const at::Tensor& live_i8, at::Tensor& out,
    const float sm_scale, const int window, const bool has_chunk_keys
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_sliding_mla_prefill: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(q_lat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)q_lat.size(0);
    TORCH_CHECK(q_lat.size(1) == 32 && q_lat.size(2) == 512 && q_pe.size(2) == 64, "hy4_sliding_mla_prefill: expects H=32, D_C=512, D_R=64");
    if (!T) return;
    const int dev = q_lat.device().index();
    static uint32_t attr_mask_v5 = 0;
    if (!(attr_mask_v5 & (1u << dev)))
    {
        cudaFuncSetAttribute(hy4_sliding_mla_prefill_v5_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, SLIDE_V5_SMEM);
        cudaFuncSetAttribute(hy4_sliding_mla_prefill_v5_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SLIDE_V5_SMEM);
        attr_mask_v5 |= (1u << dev);
    }
    if (has_chunk_keys)
        hy4_sliding_mla_prefill_v5_kernel<true><<<T, 256, SLIDE_V5_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(), (const half*)ckv.data_ptr(), (const half*)kpe.data_ptr(),
            (const half*)win_ckv.data_ptr(), (const half*)win_kpe.data_ptr(), (const float*)sinks.data_ptr(),
            (const int32_t*)rows.data_ptr(), (const int32_t*)starts.data_ptr(), (const int32_t*)qstart.data_ptr(),
            (const int32_t*)req.data_ptr(), (const int32_t*)pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            (half*)out.data_ptr(), (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)win_ckv.stride(0), (int)win_ckv.stride(1),
            (int)win_kpe.stride(0), (int)win_kpe.stride(1), sm_scale, window);
    else
        hy4_sliding_mla_prefill_v5_kernel<false><<<T, 256, SLIDE_V5_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(), (const half*)ckv.data_ptr(), (const half*)kpe.data_ptr(),
            (const half*)win_ckv.data_ptr(), (const half*)win_kpe.data_ptr(), (const float*)sinks.data_ptr(),
            (const int32_t*)rows.data_ptr(), (const int32_t*)starts.data_ptr(), (const int32_t*)qstart.data_ptr(),
            (const int32_t*)req.data_ptr(), (const int32_t*)pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            (half*)out.data_ptr(), (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)win_ckv.stride(0), (int)win_ckv.stride(1),
            (int)win_kpe.stride(0), (int)win_kpe.stride(1), sm_scale, window);
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_ihc_fused_step
(
    const at::Tensor& sub_x,
    const at::Tensor& w_post,
    const at::Tensor& streams_in,
    const at::Tensor& post_prev,
    const at::Tensor& next_fn,
    const at::Tensor& next_base,
    const at::Tensor& next_scale,
    const at::Tensor& w_next_pre,
    at::Tensor& streams_out,
    at::Tensor& post_next,
    at::Tensor& x_next_fp16,
    const float rms_eps,
    const float hc_eps,
    const float magnitude
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_ihc_fused_step: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(streams_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)streams_in.size(0);
    TORCH_CHECK(streams_in.size(1) == 4 && streams_in.size(2) == 3072, "hy4_ihc_fused_step: expects (R, 4, 3072)");
    if (!R) return;
    const bool is_bf16 = (sub_x.scalar_type() == at::kBFloat16);
    TORCH_CHECK(is_bf16 || sub_x.scalar_type() == at::kHalf, "hy4_ihc_fused_step: sub_x must be bf16 or fp16");
    const bool w_bf16 = (w_post.scalar_type() == at::kBFloat16);
    TORCH_CHECK(w_post.scalar_type() == w_next_pre.scalar_type() && (w_bf16 || w_post.scalar_type() == at::kFloat),
                "hy4_ihc_fused_step: w_post/w_next_pre must match and be bf16 or fp32");
    TORCH_CHECK(next_fn.size(0) == 8 && next_fn.size(1) == 12288, "hy4_ihc_fused_step: next_fn must be (8, 12288)");
    TORCH_CHECK(streams_in.scalar_type() == at::kFloat && post_prev.scalar_type() == at::kFloat &&
                next_fn.scalar_type() == at::kFloat && next_base.scalar_type() == at::kFloat &&
                next_scale.scalar_type() == at::kFloat, "hy4_ihc_fused_step: hc/stream tensors must be fp32");
    #define LAUNCH_IHC(IB, WB) \
        hy4_ihc_fused_step_kernel<IB, WB><<<R, 256, 0, stream>>>( \
            sub_x.data_ptr(), w_post.data_ptr(), \
            (const float*)streams_in.data_ptr(), (const float*)post_prev.data_ptr(), \
            (const float*)next_fn.data_ptr(), (const float*)next_base.data_ptr(), \
            (const float*)next_scale.data_ptr(), w_next_pre.data_ptr(), \
            (float*)streams_out.data_ptr(), (float*)post_next.data_ptr(), \
            (half*)x_next_fp16.data_ptr(), (int)sub_x.stride(0), rms_eps, hc_eps, magnitude \
        )
    if (is_bf16 && w_bf16)       LAUNCH_IHC(true, true);
    else if (is_bf16 && !w_bf16) LAUNCH_IHC(true, false);
    else if (!is_bf16 && w_bf16) LAUNCH_IHC(false, true);
    else                         LAUNCH_IHC(false, false);
    #undef LAUNCH_IHC
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_paged_indexer_scores
(
    const at::Tensor& qi,
    const at::Tensor& hw,
    const at::Tensor& kpool,
    const at::Tensor& tok_bt,
    const at::Tensor& req_i32,
    const at::Tensor& own_g_i32,
    const at::Tensor& live_i8,
    at::Tensor& out,
    const float index_scale
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_paged_indexer_scores: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(qi.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)qi.size(0);
    const int H = (int)qi.size(1);
    const int D = (int)qi.size(2);
    const int gpp = (int)kpool.size(1);
    const int max_pages = (int)tok_bt.size(1);
    const int g_total = (int)out.size(1);
    TORCH_CHECK(qi.scalar_type() == at::kHalf && hw.scalar_type() == at::kFloat && kpool.scalar_type() == at::kHalf, "hy4_paged_indexer_scores: expects qi/kpool fp16 and hw fp32");
    TORCH_CHECK(H == 32 && D == 64, "hy4_paged_indexer_scores: expects H=32, D=64");
    if (!T || !g_total) return;

    const int dev = qi.device().index();
    static uint32_t attr_mask_idx = 0;
    if (!(attr_mask_idx & (1u << dev)))
    {
        cudaFuncSetAttribute(hy4_paged_indexer_scores_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, IDX_SCORES_SMEM);
        attr_mask_idx |= (1u << dev);
    }
    dim3 grid((T + 63) / 64, (g_total + 127) / 128);
    hy4_paged_indexer_scores_kernel<<<grid, 256, IDX_SCORES_SMEM, stream>>>(
        (const half*)qi.data_ptr(), (const float*)hw.data_ptr(),
        (const half*)kpool.data_ptr(), (const int32_t*)tok_bt.data_ptr(),
        (const int32_t*)req_i32.data_ptr(), (const int32_t*)own_g_i32.data_ptr(),
        (const int8_t*)live_i8.data_ptr(), (float*)out.data_ptr(),
        (int)qi.stride(0), (int)qi.stride(1), (int)hw.stride(0),
        (int)tok_bt.stride(0), (int)out.stride(0),
        index_scale, max_pages, g_total, T, gpp
    );
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_paged_dsa_mla_decode
(
    const at::Tensor& q_lat, const at::Tensor& q_pe,
    const at::Tensor& ckv_q, const at::Tensor& ckv_s,
    const at::Tensor& kpe_q, const at::Tensor& kpe_s,
    const at::Tensor& sinks, const at::Tensor& tok_bt,
    const at::Tensor& cand_pos, const at::Tensor& live_i8,
    at::Tensor& acc, at::Tensor& lse, at::Tensor& out,
    const float sm_scale, const int page_tokens, const int split_k
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_paged_dsa_mla_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(q_lat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)q_lat.size(0);
    TORCH_CHECK(q_lat.size(1) == 16 && q_lat.size(2) == 512 && q_pe.size(2) == 64 && split_k >= 1,
                "hy4_paged_dsa_mla_decode: expects H=16, D_C=512, D_R=64");
    if (!T) return;
    const int dev = q_lat.device().index();
    static uint32_t attr_mask_dec = 0;
    if (!(attr_mask_dec & (1u << dev)))
    {
        cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_h16_kernel<true,  true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_H16_SMEM);
        cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_h16_kernel<false, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_H16_SMEM);
        attr_mask_dec |= (1u << dev);
    }
    dim3 grid(T, split_k);
    if (page_tokens == 128)
        hy4_paged_dsa_mla_prefill_h16_kernel<true, true, false><<<grid, 128, DSA_H16_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(),
            (const int8_t*)ckv_q.data_ptr(), (const half*)ckv_s.data_ptr(),
            (const int8_t*)kpe_q.data_ptr(), (const half*)kpe_s.data_ptr(),
            (const float*)sinks.data_ptr(), (const int32_t*)tok_bt.data_ptr(),
            (const int32_t*)cand_pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            nullptr,
            (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)tok_bt.stride(0), (int)tok_bt.size(1),
            (int)cand_pos.stride(0), (int)cand_pos.size(1), sm_scale, page_tokens,
            (float*)acc.data_ptr(), (float*)lse.data_ptr(), split_k
        );
    else
        hy4_paged_dsa_mla_prefill_h16_kernel<false, true, false><<<grid, 128, DSA_H16_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(),
            (const int8_t*)ckv_q.data_ptr(), (const half*)ckv_s.data_ptr(),
            (const int8_t*)kpe_q.data_ptr(), (const half*)kpe_s.data_ptr(),
            (const float*)sinks.data_ptr(), (const int32_t*)tok_bt.data_ptr(),
            (const int32_t*)cand_pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            nullptr,
            (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)tok_bt.stride(0), (int)tok_bt.size(1),
            (int)cand_pos.stride(0), (int)cand_pos.size(1), sm_scale, page_tokens,
            (float*)acc.data_ptr(), (float*)lse.data_ptr(), split_k
        );
    launch_mla_combine_pdl(
        dev, stream, T, 16, split_k,
        (const float*)acc.data_ptr(), (const float*)lse.data_ptr(), (const float*)sinks.data_ptr(),
        (const int8_t*)live_i8.data_ptr(), (half*)out.data_ptr(), (int)out.stride(0), (int)out.stride(1)
    );
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_dfly_paged_mla_decode
(
    const at::Tensor& q_lat, const at::Tensor& q_pe,
    const at::Tensor& block_ckv, const at::Tensor& block_kpe,
    const at::Tensor& ckv_q, const at::Tensor& ckv_s,
    const at::Tensor& kpe_q, const at::Tensor& kpe_s,
    const at::Tensor& sinks, const at::Tensor& page_tables,
    const at::Tensor& snaps, const at::Tensor& starts,
    const at::Tensor& act_i8, const at::Tensor& live_tok_i8,
    at::Tensor& acc, at::Tensor& lse, at::Tensor& out,
    const float sm_scale, const int page_tokens, const int width, const int split_k
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_dfly_paged_mla_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(q_lat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)q_lat.size(0);
    TORCH_CHECK(q_lat.size(1) == 16 && q_lat.size(2) == 512 && q_pe.size(2) == 64 && width >= 1 && width <= 32,
                "hy4_dfly_paged_mla_decode: expects H=16, D_C=512, D_R=64, 1<=width<=32");
    if (!T) return;
    const int dev = q_lat.device().index();
    static uint32_t attr_mask_dfly = 0;
    if (!(attr_mask_dfly & (1u << dev)))
    {
        cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_h16_kernel<true,  true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_H16_SMEM);
        cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_h16_kernel<false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_H16_SMEM);
        attr_mask_dfly |= (1u << dev);
    }
    dim3 grid(T, split_k);
    if (page_tokens == 128)
        hy4_paged_dsa_mla_prefill_h16_kernel<true, true, true><<<grid, 128, DSA_H16_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(),
            (const int8_t*)ckv_q.data_ptr(), (const half*)ckv_s.data_ptr(),
            (const int8_t*)kpe_q.data_ptr(), (const half*)kpe_s.data_ptr(),
            (const float*)sinks.data_ptr(), (const int32_t*)page_tables.data_ptr(),
            (const int32_t*)snaps.data_ptr(), (const int8_t*)act_i8.data_ptr(),
            nullptr,
            (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)page_tables.stride(0), (int)page_tables.size(1),
            (int)snaps.stride(0), (int)snaps.size(1), sm_scale, page_tokens,
            (float*)acc.data_ptr(), (float*)lse.data_ptr(), split_k,
            (const half*)block_ckv.data_ptr(), (const half*)block_kpe.data_ptr(),
            (const int32_t*)starts.data_ptr(), width
        );
    else
        hy4_paged_dsa_mla_prefill_h16_kernel<false, true, true><<<grid, 128, DSA_H16_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(),
            (const int8_t*)ckv_q.data_ptr(), (const half*)ckv_s.data_ptr(),
            (const int8_t*)kpe_q.data_ptr(), (const half*)kpe_s.data_ptr(),
            (const float*)sinks.data_ptr(), (const int32_t*)page_tables.data_ptr(),
            (const int32_t*)snaps.data_ptr(), (const int8_t*)act_i8.data_ptr(),
            nullptr,
            (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)page_tables.stride(0), (int)page_tables.size(1),
            (int)snaps.stride(0), (int)snaps.size(1), sm_scale, page_tokens,
            (float*)acc.data_ptr(), (float*)lse.data_ptr(), split_k,
            (const half*)block_ckv.data_ptr(), (const half*)block_kpe.data_ptr(),
            (const int32_t*)starts.data_ptr(), width
        );
    launch_mla_combine_pdl(
        dev, stream, T, 16, split_k,
        (const float*)acc.data_ptr(), (const float*)lse.data_ptr(), (const float*)sinks.data_ptr(),
        (const int8_t*)live_tok_i8.data_ptr(), (half*)out.data_ptr(), (int)out.stride(0), (int)out.stride(1)
    );
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_sliding_mla_decode
(
    const at::Tensor& q_lat, const at::Tensor& q_pe,
    const at::Tensor& ckv, const at::Tensor& kpe,
    const at::Tensor& win_ckv, const at::Tensor& win_kpe,
    const at::Tensor& sinks, const at::Tensor& rows,
    const at::Tensor& starts, const at::Tensor& qstart,
    const at::Tensor& req, const at::Tensor& pos,
    const at::Tensor& live_i8,
    at::Tensor& acc, at::Tensor& lse, at::Tensor& out,
    const float sm_scale, const int window, const bool has_chunk_keys, const int split_k
)
{
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_sliding_mla_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(q_lat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)q_lat.size(0);
    TORCH_CHECK(q_lat.size(1) == 32 && q_lat.size(2) == 512 && q_pe.size(2) == 64 && split_k >= 1,
                "hy4_sliding_mla_decode: expects H=32, D_C=512, D_R=64");
    if (!T) return;
    const int dev = q_lat.device().index();
    static uint32_t attr_mask_sv5 = 0;
    if (!(attr_mask_sv5 & (1u << dev)))
    {
        cudaFuncSetAttribute(hy4_sliding_mla_prefill_v5_kernel<true,  true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SLIDE_V5_SMEM);
        cudaFuncSetAttribute(hy4_sliding_mla_prefill_v5_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SLIDE_V5_SMEM);
        attr_mask_sv5 |= (1u << dev);
    }
    dim3 grid(T, split_k);
    if (has_chunk_keys)
        hy4_sliding_mla_prefill_v5_kernel<true, true><<<grid, 256, SLIDE_V5_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(), (const half*)ckv.data_ptr(), (const half*)kpe.data_ptr(),
            (const half*)win_ckv.data_ptr(), (const half*)win_kpe.data_ptr(), (const float*)sinks.data_ptr(),
            (const int32_t*)rows.data_ptr(), (const int32_t*)starts.data_ptr(), (const int32_t*)qstart.data_ptr(),
            (const int32_t*)req.data_ptr(), (const int32_t*)pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            nullptr, (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)win_ckv.stride(0), (int)win_ckv.stride(1),
            (int)win_kpe.stride(0), (int)win_kpe.stride(1), sm_scale, window,
            (float*)acc.data_ptr(), (float*)lse.data_ptr(), split_k
        );
    else
        hy4_sliding_mla_prefill_v5_kernel<false, true><<<grid, 256, SLIDE_V5_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(), (const half*)ckv.data_ptr(), (const half*)kpe.data_ptr(),
            (const half*)win_ckv.data_ptr(), (const half*)win_kpe.data_ptr(), (const float*)sinks.data_ptr(),
            (const int32_t*)rows.data_ptr(), (const int32_t*)starts.data_ptr(), (const int32_t*)qstart.data_ptr(),
            (const int32_t*)req.data_ptr(), (const int32_t*)pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            nullptr, (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)win_ckv.stride(0), (int)win_ckv.stride(1),
            (int)win_kpe.stride(0), (int)win_kpe.stride(1), sm_scale, window,
            (float*)acc.data_ptr(), (float*)lse.data_ptr(), split_k
        );
    launch_mla_combine_pdl(
        dev, stream, T, 32, split_k,
        (const float*)acc.data_ptr(), (const float*)lse.data_ptr(), (const float*)sinks.data_ptr(),
        (const int8_t*)live_i8.data_ptr(), (half*)out.data_ptr(), (int)out.stride(0), (int)out.stride(1)
    );
    cuda_check(cudaPeekAtLastError());
#endif
}
