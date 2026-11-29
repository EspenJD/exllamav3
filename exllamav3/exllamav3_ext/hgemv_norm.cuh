#pragma once

// Exact RMSNorm prologue of hgemv_small_multi_norm (hgemv.cu, after HGEMV_KC). Kept apart from hgemv.cu
// for size; include only there.

#include <cuda_fp16.h>
#include "util.cuh"

struct HgemvNorm
{
    const void* w;                      // norm weight (K), half or bf16; nullptr: unweighted
    int w_bf16;
    float eps;
    float bias;                         // constant_bias, added to the weight
    float scale;                        // constant_scale
};

// xor butterfly 16, 8, 4, 2, 1: reduce_dyn's order (norm.cu), every lane ends with the same sum
__device__ __forceinline__ float hgemv_bfly(float v)
{
    #pragma unroll
    for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}

// The block's k slice of x rows normed as rms_norm_kernel's single pass does it, into sx. The norm's
// block of T = min(1024, ceil(K / 4 / 32) * 32) threads is played by the 256 GEMV threads: virtual
// thread v = t + 256 j (virtual warp warp + 8 j, same lane) owns float4 column v. Per row: x read as
// half clamped to the fp16 range, the sum of squares in sum_sq4's fma order, reduce_dyn's two xor
// stages (the second over T / 32 warp sums, none when T = 32), rmf = rsqrtf(sum / K + eps) * scale,
// then (x * (w + bias)) * rmf, RNE to half (write_half4) and back to float as the GEMV reads it. The
// same arithmetic as hc_finalize_norm_row (hc_fuse.cuh). Needs K % 4 == 0, K <= 4096, 8-byte rows
template <int M>
__device__ __forceinline__ void hgemv_norm_stage
(
    const half* __restrict__ x, int ldx, int K, int k0, int kc,
    const HgemvNorm& nrm,
    float (*sx)[HGEMV_KC],
    int t, int warp, int lane
)
{
    __shared__ float sums[32];
    const int cols = K >> 2;
    const int T = min(1024, ((cols + 31) / 32) * 32);
    const int n_vw = T >> 5;
    for (int i = t; i < M * HGEMV_KC; i += 256)
    {
        int m = i / HGEMV_KC, kk = i - m * HGEMV_KC;
        if (kk >= kc) sx[m][kk] = 0.0f;
    }
    for (int m = 0; m < M; ++m)
    {
        const half4* xr = reinterpret_cast<const half4*>(x + (size_t) m * ldx);
        float4 xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int v = t + 256 * j;
            float sum = 0.0f;
            xv[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (v < cols)
            {
                half4 h4;
                READ64(h4, xr + v);
                xv[j].x = CLAMP_FP16(LOW_TO_FLOAT(h4.x));
                xv[j].y = CLAMP_FP16(HIGH_TO_FLOAT(h4.x));
                xv[j].z = CLAMP_FP16(LOW_TO_FLOAT(h4.y));
                xv[j].w = CLAMP_FP16(HIGH_TO_FLOAT(h4.y));
                sum = fma(xv[j].x, xv[j].x, sum);
                sum = fma(xv[j].y, xv[j].y, sum);
                sum = fma(xv[j].z, xv[j].z, sum);
                sum = fma(xv[j].w, xv[j].w, sum);
            }
            if (warp + 8 * j < n_vw)
            {
                sum = hgemv_bfly(sum);
                if (lane == 0) sums[warp + 8 * j] = sum;
            }
        }
        __syncthreads();
        float total = sums[0];
        if (n_vw > 1) total = hgemv_bfly(lane < n_vw ? sums[lane] : 0.0f);
        const float rmf = rsqrtf(total / (float) K + nrm.eps) * nrm.scale;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int v = t + 256 * j, c = 4 * v - k0;
            if (v >= cols || c < 0 || c >= HGEMV_KC) continue;
            float4 x4 = xv[j];
            if (nrm.w)
            {
                float4 w4;
                if (nrm.w_bf16)
                {
                    bfloat164 b4;
                    READ64(b4, reinterpret_cast<const bfloat164*>(nrm.w) + v);
                    w4.x = __bfloat162float(__low2bfloat16(b4.x));
                    w4.y = __bfloat162float(__high2bfloat16(b4.x));
                    w4.z = __bfloat162float(__low2bfloat16(b4.y));
                    w4.w = __bfloat162float(__high2bfloat16(b4.y));
                }
                else
                {
                    half4 h4;
                    READ64(h4, reinterpret_cast<const half4*>(nrm.w) + v);
                    w4.x = LOW_TO_FLOAT(h4.x);
                    w4.y = HIGH_TO_FLOAT(h4.x);
                    w4.z = LOW_TO_FLOAT(h4.y);
                    w4.w = HIGH_TO_FLOAT(h4.y);
                }
                if (nrm.bias != 0.0f)
                {
                    w4.x += nrm.bias;
                    w4.y += nrm.bias;
                    w4.z += nrm.bias;
                    w4.w += nrm.bias;
                }
                x4.x = x4.x * w4.x * rmf;
                x4.y = x4.y * w4.y * rmf;
                x4.z = x4.z * w4.z * rmf;
                x4.w = x4.w * w4.w * rmf;
            }
            else
            {
                x4.x = x4.x * rmf;
                x4.y = x4.y * rmf;
                x4.z = x4.z * rmf;
                x4.w = x4.w * rmf;
            }
            sx[m][c] = __half2float(__float2half_rn(x4.x));
            sx[m][c + 1] = __half2float(__float2half_rn(x4.y));
            sx[m][c + 2] = __half2float(__float2half_rn(x4.z));
            sx[m][c + 3] = __half2float(__float2half_rn(x4.w));
        }
        __syncthreads();                // sums is written again for the next row
    }
}
