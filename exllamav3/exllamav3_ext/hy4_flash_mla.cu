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

__device__ __forceinline__ void dequant_i8x4_to_h2x2(uint32_t packed4, half2 scale2, half2 neg_bias2, half2& out0, half2& out1)
{
    uint32_t u = packed4 ^ 0x80808080u;
    uint32_t h01, h23;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(h01) : "r"(u), "r"(0x64646464u));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(h23) : "r"(u), "r"(0x64646464u));
    out0 = __hfma2(*reinterpret_cast<const half2*>(&h01), scale2, neg_bias2);
    out1 = __hfma2(*reinterpret_cast<const half2*>(&h23), scale2, neg_bias2);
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
        if (vmask == 0) continue;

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
// Kernel 2: v4 Zero-Spill sh_q-in-SMEM Sliding-Window MLA Prefill (1.740 ms/layer = 1.25x vs Triton!)
// =========================================================================
#define SLIDE_V4_SMEM (32768 + 4096 + 32768 + 4096 + 2048 + 1024)  // 76800 B = 75 KB

template <bool HAS_CHUNK_KEYS>
__global__ __launch_bounds__(256, 1)
void hy4_sliding_mla_prefill_v4_kernel(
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
    const int W
)
{
    extern __shared__ char smem_raw[];
    int4*  sh_qc  = reinterpret_cast<int4*>(smem_raw);
    int4*  sh_qp  = reinterpret_cast<int4*>(smem_raw + 32768);
    int4*  sh_kc  = reinterpret_cast<int4*>(smem_raw + 32768 + 4096);
    int4*  sh_kpe = reinterpret_cast<int4*>(smem_raw + 32768 + 4096 + 32768);
    half*  sh_p   = reinterpret_cast<half*>(smem_raw + 32768 + 4096 + 32768 + 4096);
    float* sh_ml  = reinterpret_cast<float*>(smem_raw + 32768 + 4096 + 32768 + 4096 + 2048);

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int mg = warp_id >> 2;
    const int w  = warp_id & 3;

    if (live_i8[t] == 0)
    {
        const int h_base = mg * 16;
        const int d_base = w * 128;
        int4 z = make_int4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int idx = i * 32 + lane_id;
            *reinterpret_cast<int4*>(out + (size_t)t * sout_t + (size_t)(h_base + (idx >> 4)) * sout_h + d_base + (idx & 15) * 8) = z;
        }
        return;
    }

    const int req = req_arr[t];
    const int row = rows[req];
    const int pos = pos_arr[t];
    const int req_start = starts[req];
    const int req_base = qstart[req];
    const int win_lo = (pos - (W - 1)) > 0 ? (pos - (W - 1)) : 0;
    const int total_tiles = (pos - win_lo + 1 + 31) >> 5;
    const half* ring_ckv = win_ckv + (size_t)row * wc_s0;
    const half* ring_kpe = win_kpe + (size_t)row * wp_s0;

    // Stage Q once into SMEM via cp.async
    {
        const half* ql_r = q_lat + (size_t)t * sql_t;
        const half* qp_r = q_pe  + (size_t)t * sqp_t;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int idx = i * 256 + tid;
            int h = idx >> 6;
            int c64 = idx & 63;
            int m_g = h >> 4;
            int hr = h & 15;
            int db = c64 >> 4;
            int c16 = c64 & 15;
            cp_async(sh_qc + (m_g * 4 + db) * (16 * 16) + hr * 16 + (c16 ^ (hr & 7)), ql_r + (size_t)h * sql_h + c64 * 8);
        }
        {
            int h = tid >> 3;
            int c8 = tid & 7;
            int m_g = h >> 4;
            int hr = h & 15;
            cp_async(sh_qp + m_g * (16 * 8) + hr * 8 + (c8 ^ (hr & 7)), qp_r + (size_t)h * sqp_h + c8 * 8);
        }
        cp_async_fence();
        cp_async_wait<0>();
        __syncthreads();
    }

    const int sr0 = lane_id >> 2;
    const int sr1 = sr0 + 8;
    const int sc0 = (lane_id & 3) * 2;
    const int a_lr = (lane_id & 7) + 8 * ((lane_id >> 3) & 1);
    const int a_lc = (lane_id >> 4);
    const int a_swz = a_lr & 7;
    const int b_lr = w * 8 + (lane_id & 7);
    const int b_lc = (lane_id >> 3) & 1;
    const int b_swz = b_lr & 7;

    constexpr float LOG2E = 1.4426950408889634f;
    const float qk_scale = sm_scale * LOG2E;
    float m_r0 = sinks[mg * 16 + sr0] * LOG2E;
    float m_r1 = sinks[mg * 16 + sr1] * LOG2E;
    float l_r0 = 1.0f, l_r1 = 1.0f;

    FragC o_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o_acc[i] = {};

    for (int tile = 0; tile < total_tiles; ++tile)
    {
        const int kp_base = win_lo + tile * 32;
        const int rem = pos - kp_base + 1;
        const uint32_t vmask32 = (rem >= 32) ? 0xffffffffu : ((1u << rem) - 1u);
        const bool all_in_chunk = HAS_CHUNK_KEYS && (kp_base >= req_start);

        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int idx = i * 256 + tid;
            int r = idx >> 6;
            int c64 = idx & 63;
            int db = c64 >> 4;
            int c16 = c64 & 15;
            int4* dst = sh_kc + db * (32 * 16) + r * 16 + (c16 ^ (r & 7));
            int kp = kp_base + r;
            if (kp <= pos)
            {
                const half* src;
                if (all_in_chunk)
                    src = ckv + (size_t)(req_base + (kp - req_start)) * 512;
                else if constexpr (HAS_CHUNK_KEYS)
                    src = (kp >= req_start) ? (ckv + (size_t)(req_base + (kp - req_start)) * 512)
                                            : (ring_ckv + (size_t)(kp % W) * wc_s1);
                else
                    src = ring_ckv + (size_t)(kp % W) * wc_s1;
                cp_async(dst, src + c64 * 8);
            }
            else *dst = make_int4(0, 0, 0, 0);
        }
        {
            int r = tid >> 3;
            int c8 = tid & 7;
            int4* dst = sh_kpe + r * 8 + (c8 ^ (r & 7));
            int kp = kp_base + r;
            if (kp <= pos)
            {
                const half* src;
                if (all_in_chunk)
                    src = kpe + (size_t)(req_base + (kp - req_start)) * 64;
                else if constexpr (HAS_CHUNK_KEYS)
                    src = (kp >= req_start) ? (kpe + (size_t)(req_base + (kp - req_start)) * 64)
                                            : (ring_kpe + (size_t)(kp % W) * wp_s1);
                else
                    src = ring_kpe + (size_t)(kp % W) * wp_s1;
                cp_async(dst, src + c8 * 8);
            }
            else *dst = make_int4(0, 0, 0, 0);
        }
        cp_async_fence();
        cp_async_wait<0>();
        __syncthreads();

        FragC s_acc = {};
        #pragma unroll 1
        for (int db = 0; db < 4; ++db)
        {
            const int4* qc_blk = sh_qc + (mg * 4 + db) * (16 * 16) + a_lr * 16;
            const int4* kc_blk = sh_kc + db * (32 * 16) + b_lr * 16;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks)
            {
                FragA qa; FragB kb;
                ldsm4(qa, qc_blk + ((ks * 2 + a_lc) ^ a_swz));
                ldsm2(kb, kc_blk + ((ks * 2 + b_lc) ^ b_swz));
                ptx_mma_m16n8k16(qa, kb, s_acc);
            }
        }
        {
            const int4* qp_blk = sh_qp + mg * (16 * 8) + a_lr * 8;
            const int4* kp_blk = sh_kpe + b_lr * 8;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks)
            {
                FragA qp; FragB kb;
                ldsm4(qp, qp_blk + ((ks * 2 + a_lc) ^ a_swz));
                ldsm2(kb, kp_blk + ((ks * 2 + b_lc) ^ b_swz));
                ptx_mma_m16n8k16(qp, kb, s_acc);
            }
        }

        const uint32_t vm8 = (vmask32 >> (w * 8)) & 0xffu;
        float v00 = ((vm8 >> (sc0 + 0)) & 1u) ? (s_acc[0] * qk_scale) : -1e30f;
        float v01 = ((vm8 >> (sc0 + 1)) & 1u) ? (s_acc[1] * qk_scale) : -1e30f;
        float v10 = ((vm8 >> (sc0 + 0)) & 1u) ? (s_acc[2] * qk_scale) : -1e30f;
        float v11 = ((vm8 >> (sc0 + 1)) & 1u) ? (s_acc[3] * qk_scale) : -1e30f;

        float lmax0 = fmaxf(v00, v01);
        float lmax1 = fmaxf(v10, v11);
        lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffff, lmax0, 1, 4));
        lmax0 = fmaxf(lmax0, __shfl_xor_sync(0xffffffff, lmax0, 2, 4));
        lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffff, lmax1, 1, 4));
        lmax1 = fmaxf(lmax1, __shfl_xor_sync(0xffffffff, lmax1, 2, 4));

        float* my_ml = sh_ml + mg * 128;
        if ((lane_id & 3) == 0) { my_ml[w * 32 + sr0] = lmax0; my_ml[w * 32 + sr1] = lmax1; }
        __syncthreads();

        float gmax0 = fmaxf(fmaxf(my_ml[0 * 32 + sr0], my_ml[1 * 32 + sr0]), fmaxf(my_ml[2 * 32 + sr0], my_ml[3 * 32 + sr0]));
        float gmax1 = fmaxf(fmaxf(my_ml[0 * 32 + sr1], my_ml[1 * 32 + sr1]), fmaxf(my_ml[2 * 32 + sr1], my_ml[3 * 32 + sr1]));
        float m0_new = fmaxf(m_r0, gmax0);
        float m1_new = fmaxf(m_r1, gmax1);
        float alpha0 = exp2f(m_r0 - m0_new);
        float alpha1 = exp2f(m_r1 - m1_new);
        m_r0 = m0_new; m_r1 = m1_new;

        float p00 = ((vm8 >> (sc0 + 0)) & 1u) ? exp2f(v00 - m0_new) : 0.0f;
        float p01 = ((vm8 >> (sc0 + 1)) & 1u) ? exp2f(v01 - m0_new) : 0.0f;
        float p10 = ((vm8 >> (sc0 + 0)) & 1u) ? exp2f(v10 - m1_new) : 0.0f;
        float p11 = ((vm8 >> (sc0 + 1)) & 1u) ? exp2f(v11 - m1_new) : 0.0f;

        float lsum0 = p00 + p01;
        float lsum1 = p10 + p11;
        lsum0 += __shfl_xor_sync(0xffffffff, lsum0, 1, 4);
        lsum0 += __shfl_xor_sync(0xffffffff, lsum0, 2, 4);
        lsum1 += __shfl_xor_sync(0xffffffff, lsum1, 1, 4);
        lsum1 += __shfl_xor_sync(0xffffffff, lsum1, 2, 4);

        half* my_p = sh_p + mg * (16 * 32);
        *reinterpret_cast<half2*>(my_p + sr0 * 32 + w * 8 + sc0) = __floats2half2_rn(p00, p01);
        *reinterpret_cast<half2*>(my_p + sr1 * 32 + w * 8 + sc0) = __floats2half2_rn(p10, p11);
        if ((lane_id & 3) == 0) { my_ml[w * 32 + 16 + sr0] = lsum0; my_ml[w * 32 + 16 + sr1] = lsum1; }

        #pragma unroll
        for (int ni = 0; ni < 16; ++ni)
        {
            o_acc[ni][0] *= alpha0; o_acc[ni][1] *= alpha0;
            o_acc[ni][2] *= alpha1; o_acc[ni][3] *= alpha1;
        }
        __syncthreads();

        float gsum0 = my_ml[0 * 32 + 16 + sr0] + my_ml[1 * 32 + 16 + sr0] + my_ml[2 * 32 + 16 + sr0] + my_ml[3 * 32 + 16 + sr0];
        float gsum1 = my_ml[0 * 32 + 16 + sr1] + my_ml[1 * 32 + 16 + sr1] + my_ml[2 * 32 + 16 + sr1] + my_ml[3 * 32 + 16 + sr1];
        l_r0 = l_r0 * alpha0 + gsum0;
        l_r1 = l_r1 * alpha1 + gsum1;

        const int4* my_p_i4 = reinterpret_cast<const int4*>(my_p);
        const int4* my_v = sh_kc + w * (32 * 16);
        FragA p0, p1;
        ldsm4(p0, my_p_i4 + a_lr * 4 + a_lc);
        ldsm4(p1, my_p_i4 + a_lr * 4 + 2 + a_lc);

        const int v_swz0 = a_lr & 7;
        const int v_swz1 = (16 + a_lr) & 7;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb)
        {
            int nc = nb * 2 + a_lc;
            FragA vb_pair0, vb_pair1;
            ldsm4_trans(vb_pair0, my_v + a_lr * 16 + (nc ^ v_swz0));
            ldsm4_trans(vb_pair1, my_v + (16 + a_lr) * 16 + (nc ^ v_swz1));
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

    const float il0 = 1.0f / l_r0;
    const float il1 = 1.0f / l_r1;
    half* out_r0 = out + (size_t)t * sout_t + (size_t)(mg * 16 + sr0) * sout_h + w * 128 + sc0;
    half* out_r1 = out + (size_t)t * sout_t + (size_t)(mg * 16 + sr1) * sout_h + w * 128 + sc0;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni)
    {
        *reinterpret_cast<half2*>(out_r0 + ni * 8) = __floats2half2_rn(o_acc[ni][0] * il0, o_acc[ni][1] * il0);
        *reinterpret_cast<half2*>(out_r1 + ni * 8) = __floats2half2_rn(o_acc[ni][2] * il1, o_acc[ni][3] * il1);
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
    TORCH_CHECK(q_lat.size(1) == 32 && q_lat.size(2) == 512 && q_pe.size(2) == 64, "hy4_paged_dsa_mla_prefill: expects H=32, D_C=512, D_R=64");
    if (!T) return;
    static bool attr_set = false;
    if (!attr_set) { cudaFuncSetAttribute(hy4_paged_dsa_mla_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, DSA_BPS2_SMEM); attr_set = true; }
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
    static bool attr_set = false;
    if (!attr_set)
    {
        cudaFuncSetAttribute(hy4_sliding_mla_prefill_v4_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SLIDE_V4_SMEM);
        cudaFuncSetAttribute(hy4_sliding_mla_prefill_v4_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SLIDE_V4_SMEM);
        attr_set = true;
    }
    if (has_chunk_keys)
        hy4_sliding_mla_prefill_v4_kernel<true><<<T, 256, SLIDE_V4_SMEM, stream>>>(
            (const half*)q_lat.data_ptr(), (const half*)q_pe.data_ptr(), (const half*)ckv.data_ptr(), (const half*)kpe.data_ptr(),
            (const half*)win_ckv.data_ptr(), (const half*)win_kpe.data_ptr(), (const float*)sinks.data_ptr(),
            (const int32_t*)rows.data_ptr(), (const int32_t*)starts.data_ptr(), (const int32_t*)qstart.data_ptr(),
            (const int32_t*)req.data_ptr(), (const int32_t*)pos.data_ptr(), (const int8_t*)live_i8.data_ptr(),
            (half*)out.data_ptr(), (int)q_lat.stride(0), (int)q_lat.stride(1), (int)q_pe.stride(0), (int)q_pe.stride(1),
            (int)out.stride(0), (int)out.stride(1), (int)win_ckv.stride(0), (int)win_ckv.stride(1),
            (int)win_kpe.stride(0), (int)win_kpe.stride(1), sm_scale, window);
    else
        hy4_sliding_mla_prefill_v4_kernel<false><<<T, 256, SLIDE_V4_SMEM, stream>>>(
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
