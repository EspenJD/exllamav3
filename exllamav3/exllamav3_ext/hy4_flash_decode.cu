#include "hy4_flash_decode.cuh"
#include "util.h"
#include "util.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#if !defined(USE_ROCM)

namespace {

__device__ __forceinline__ void d_cp_async16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
}
__device__ __forceinline__ void d_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n");
}
template<int N>
__device__ __forceinline__ void d_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}
__device__ __forceinline__ void d_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}
__device__ __forceinline__ void d_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(s));
}
__device__ __forceinline__ void d_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(s));
}
__device__ __forceinline__ void d_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

// =========================================================================
// 1. hy4_ihc_fused_step_decode (split12_2pass, float4 coalesced)
//    Pass 1: grid (R, 12), 64 threads/block (2 warps) -> 256 dims/block (1 float4/thread)
//    Pass 2: grid (R,), 256 threads/block (8 warps)
// =========================================================================
template <bool IN_BF16, bool W_BF16>
__global__ __launch_bounds__(64, 4)
void hy4_ihc_dec_p1_kernel(
    const void* __restrict__ sub_x,
    const void* __restrict__ w_post,
    const float* __restrict__ streams_in,
    const float* __restrict__ post_prev,
    const float* __restrict__ next_fn,
    float* __restrict__ streams_out,
    float* __restrict__ part_buf, // (R, 12, 9)
    const int sub_s0,
    const float rms_eps
) {
    const int r = blockIdx.x;
    const int sb = blockIdx.y; // 0..11
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_red[2];
    __shared__ float sh_raw[2][8];
    __shared__ float sh_inv;

    // 1. Compute y_ss across all 3072 elems (64 threads x 48 elems = 6 uint4 loads/thread, L1/L2 broadcast)
    float y_ss = 0.0f;
    if constexpr (IN_BF16) {
        const uint4* sub4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(sub_x) + (size_t)r * sub_s0);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            uint4 u = __ldg(sub4 + k * 64 + tid);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                y_ss += f.x * f.x + f.y * f.y;
            }
        }
    } else {
        const uint4* sub4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const half*>(sub_x) + (size_t)r * sub_s0);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            uint4 u = __ldg(sub4 + k * 64 + tid);
            const half2* p = reinterpret_cast<const half2*>(&u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __half22float2(p[j]);
                y_ss += f.x * f.x + f.y * f.y;
            }
        }
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) y_ss += __shfl_xor_sync(0xffffffff, y_ss, d);
    if (lane == 0) sh_red[wid] = y_ss;
    __syncthreads();
    if (tid == 0) {
        sh_inv = rsqrtf((sh_red[0] + sh_red[1]) * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    const float inv_y = sh_inv;

    // 2. Each thread handles 4 contiguous elements at c4 = sb * 64 + tid (256 elems/block)
    const int c4 = sb * 64 + tid;
    float y0, y1, y2, y3;
    if constexpr (IN_BF16) {
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(
            reinterpret_cast<const __nv_bfloat16*>(sub_x) + (size_t)r * sub_s0) + c4 * 2;
        float2 f0 = __bfloat1622float2(__ldg(s2));
        float2 f1 = __bfloat1622float2(__ldg(s2 + 1));
        y0 = f0.x; y1 = f0.y; y2 = f1.x; y3 = f1.y;
    } else {
        const half2* s2 = reinterpret_cast<const half2*>(
            reinterpret_cast<const half*>(sub_x) + (size_t)r * sub_s0) + c4 * 2;
        float2 f0 = __half22float2(__ldg(s2));
        float2 f1 = __half22float2(__ldg(s2 + 1));
        y0 = f0.x; y1 = f0.y; y2 = f1.x; y3 = f1.y;
    }
    if constexpr (W_BF16) {
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(w_post) + c4 * 2;
        float2 w0 = __bfloat1622float2(__ldg(w2));
        float2 w1 = __bfloat1622float2(__ldg(w2 + 1));
        y0 *= inv_y * w0.x; y1 *= inv_y * w0.y; y2 *= inv_y * w1.x; y3 *= inv_y * w1.y;
    } else {
        float4 wv = __ldg(reinterpret_cast<const float4*>(w_post) + c4);
        y0 *= inv_y * wv.x; y1 *= inv_y * wv.y; y2 *= inv_y * wv.z; y3 *= inv_y * wv.w;
    }

    const float pv[4] = { post_prev[r * 4 + 0], post_prev[r * 4 + 1], post_prev[r * 4 + 2], post_prev[r * 4 + 3] };
    const float4* s_in4  = reinterpret_cast<const float4*>(streams_in  + (size_t)r * 12288);
    float4*       s_out4 = reinterpret_cast<float4*>(streams_out + (size_t)r * 12288);
    const float4* fn4    = reinterpret_cast<const float4*>(next_fn);

    float s_ss = 0.0f;
    float raw_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float ph = pv[h];
        const int idx4 = h * 768 + c4;
        float4 sv = s_in4[idx4];
        sv.x += ph * y0; sv.y += ph * y1; sv.z += ph * y2; sv.w += ph * y3;
        s_out4[idx4] = sv;
        s_ss += sv.x * sv.x + sv.y * sv.y + sv.z * sv.z + sv.w * sv.w;
        #pragma unroll
        for (int o = 0; o < 8; ++o) {
            float4 fv = __ldg(fn4 + o * 3072 + idx4);
            raw_acc[o] += sv.x * fv.x + sv.y * fv.y + sv.z * fv.z + sv.w * fv.w;
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        s_ss += __shfl_xor_sync(0xffffffff, s_ss, d);
        #pragma unroll
        for (int o = 0; o < 8; ++o) raw_acc[o] += __shfl_xor_sync(0xffffffff, raw_acc[o], d);
    }
    if (lane == 0) {
        sh_red[wid] = s_ss;
        #pragma unroll
        for (int o = 0; o < 8; ++o) sh_raw[wid][o] = raw_acc[o];
    }
    __syncthreads();
    if (tid < 9) {
        float v = (tid == 0) ? (sh_red[0] + sh_red[1]) : (sh_raw[0][tid - 1] + sh_raw[1][tid - 1]);
        part_buf[((size_t)r * 12 + sb) * 9 + tid] = v;
    }
}

template <bool W_BF16>
__global__ __launch_bounds__(256, 2)
void hy4_ihc_dec_p2_kernel(
    const float* __restrict__ part_buf,
    const float* __restrict__ streams_out,
    const float* __restrict__ next_base,
    const float* __restrict__ next_scale,
    const void* __restrict__ w_next_pre,
    float* __restrict__ post_next,
    half* __restrict__ x_next_fp16,
    const float rms_eps,
    const float hc_eps,
    const float magnitude
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_pre[4];
    __shared__ float sh_red[8];
    __shared__ float sh_inv;

    if (wid == 0 && lane < 9) {
        float acc = 0.0f;
        const float* pb = part_buf + (size_t)r * 12 * 9 + lane;
        #pragma unroll
        for (int sb = 0; sb < 12; ++sb) acc += pb[sb * 9];
        float ss = __shfl_sync(0x1ff, acc, 0);
        float inv_s = rsqrtf(ss * (1.0f / 12288.0f) + rms_eps);
        if (lane >= 1) {
            int o = lane - 1;
            float sc = (o < 4) ? next_scale[0] : next_scale[1];
            float t = acc * inv_s * sc + next_base[o];
            float sig = 1.0f / (1.0f + expf(-t));
            if (o < 4) sh_pre[o] = sig + hc_eps;
            else post_next[r * 4 + (o - 4)] = magnitude * sig + hc_eps;
        }
    }
    __syncthreads();

    const float pr0 = sh_pre[0], pr1 = sh_pre[1], pr2 = sh_pre[2], pr3 = sh_pre[3];
    const float4* s_out4 = reinterpret_cast<const float4*>(streams_out + (size_t)r * 12288);
    float4 x_reg[3];
    float x_ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int c4 = k * 256 + tid;
        float4 s0 = s_out4[0 * 768 + c4];
        float4 s1 = s_out4[1 * 768 + c4];
        float4 s2 = s_out4[2 * 768 + c4];
        float4 s3 = s_out4[3 * 768 + c4];
        float4 xv;
        xv.x = pr0 * s0.x + pr1 * s1.x + pr2 * s2.x + pr3 * s3.x;
        xv.y = pr0 * s0.y + pr1 * s1.y + pr2 * s2.y + pr3 * s3.y;
        xv.z = pr0 * s0.z + pr1 * s1.z + pr2 * s2.z + pr3 * s3.z;
        xv.w = pr0 * s0.w + pr1 * s1.w + pr2 * s2.w + pr3 * s3.w;
        x_reg[k] = xv;
        x_ss += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) x_ss += __shfl_xor_sync(0xffffffff, x_ss, d);
    if (lane == 0) sh_red[wid] = x_ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
        if (lane == 0) sh_inv = rsqrtf(v * (1.0f / 3072.0f) + rms_eps);
    }
    __syncthreads();
    const float inv_x = sh_inv;

    half2* out2 = reinterpret_cast<half2*>(x_next_fp16 + (size_t)r * 3072);
    if constexpr (W_BF16) {
        const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(w_next_pre);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int base = (k * 256 + tid) * 2;
            float2 w0 = __bfloat1622float2(__ldg(wn2 + base));
            float2 w1 = __bfloat1622float2(__ldg(wn2 + base + 1));
            out2[base]     = __floats2half2_rn(x_reg[k].x * inv_x * w0.x, x_reg[k].y * inv_x * w0.y);
            out2[base + 1] = __floats2half2_rn(x_reg[k].z * inv_x * w1.x, x_reg[k].w * inv_x * w1.y);
        }
    } else {
        const float4* wn4 = reinterpret_cast<const float4*>(w_next_pre);
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float4 wv = __ldg(wn4 + k * 256 + tid);
            int base = (k * 256 + tid) * 2;
            out2[base]     = __floats2half2_rn(x_reg[k].x * inv_x * wv.x, x_reg[k].y * inv_x * wv.y);
            out2[base + 1] = __floats2half2_rn(x_reg[k].z * inv_x * wv.z, x_reg[k].w * inv_x * wv.w);
        }
    }
}

// =========================================================================
// 2. hy4_moe_pre_proj_decode (BN=32, BK=128, STAGES=2, 128 threads)
// =========================================================================
template<int M_TILES>
__global__ __launch_bounds__(128, 3)
void hy4_moe_pre_proj_decode_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w_router,
    const half* __restrict__ w_sh_gu_lat,
    float* __restrict__ logits,
    half* __restrict__ s_act,
    half* __restrict__ lat_in,
    int M, int K, int n_experts, int li_sh, int lat_dim
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int BN_TILES = 4;
    constexpr int BN = 32;
    constexpr int GU_N = 16;
    constexpr int BK = 128;

    const int n_gu_blks = li_sh / GU_N;
    const int n_lat_blks = lat_dim / BN;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int kind, col_base;
    if (bid < n_gu_blks) { kind = 0; col_base = bid * GU_N; }
    else if (bid < n_gu_blks + n_lat_blks) { kind = 1; col_base = (bid - n_gu_blks) * BN; }
    else { kind = 2; col_base = (bid - n_gu_blks - n_lat_blks) * BN; }

    union SmemUnion {
        struct {
            half a[2][M_PAD][136];
            half w[2][BN][136];
        } st;
        float red[4][M_PAD][BN];
    };
    __shared__ SmemUnion smem;

    const int n_tiles = K / BK;
    const int k_warp = warp * 32;
    const int a_row0 = tid >> 4;
    const int a_col0 = (tid & 15) << 3;

    const half* w0_base = (kind == 0) ? (w_sh_gu_lat + (size_t)col_base * K)
                        : (kind == 1) ? (w_sh_gu_lat + (size_t)(2 * li_sh + col_base) * K)
                                      : (w_router + (size_t)col_base * K);
    const half* w1_base = (kind == 0) ? (w_sh_gu_lat + (size_t)(li_sh + col_base) * K) : nullptr;

    auto issue_tile = [&](int t, int s) {
        int k_off = t * BK;
        #pragma unroll
        for (int r = a_row0; r < M_PAD; r += 8) {
            if (r < M) d_cp_async16(&smem.st.a[s][r][a_col0], x + (size_t)r * K + k_off + a_col0);
            else *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
        }
        if (kind == 0) {
            #pragma unroll
            for (int r = a_row0; r < GU_N; r += 8) {
                d_cp_async16(&smem.st.w[s][r][a_col0], w0_base + (size_t)r * K + k_off + a_col0);
                d_cp_async16(&smem.st.w[s][GU_N + r][a_col0], w1_base + (size_t)r * K + k_off + a_col0);
            }
        } else {
            #pragma unroll
            for (int r = a_row0; r < BN; r += 8) {
                d_cp_async16(&smem.st.w[s][r][a_col0], w0_base + (size_t)r * K + k_off + a_col0);
            }
        }
        d_cp_async_commit();
    };

    issue_tile(0, 0);

    float acc[M_TILES][BN_TILES][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) { issue_tile(t + 1, (t + 1) & 1); d_cp_async_wait<1>(); } else { d_cp_async_wait<0>(); }
        __syncthreads();
        int s = t & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k_sub = k_warp + kk * 16;
            uint32_t b0[BN_TILES], b1[BN_TILES];
            #pragma unroll
            for (int n = 0; n < BN_TILES; ++n)
                d_ldmatrix_x2(b0[n], b1[n], &smem.st.w[s][n * 8 + (lane & 7)][k_sub + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                d_ldmatrix_x4(a0, a1, a2, a3, &smem.st.a[s][m * 16 + (lane & 15)][k_sub + ((lane >> 4) & 1) * 8]);
                #pragma unroll
                for (int n = 0; n < BN_TILES; ++n)
                    d_mma_m16n8k16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                        a0, a1, a2, a3, b0[n], b1[n],
                        acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) << 1;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) {
            smem.red[warp][m * 16 + r0][n * 8 + c0]     = acc[m][n][0];
            smem.red[warp][m * 16 + r0][n * 8 + c0 + 1] = acc[m][n][1];
            smem.red[warp][m * 16 + r1][n * 8 + c0]     = acc[m][n][2];
            smem.red[warp][m * 16 + r1][n * 8 + c0 + 1] = acc[m][n][3];
        }
    __syncthreads();

    if (kind == 0) {
        const int total = M * GU_N;
        for (int idx = tid; idx < total; idx += 128) {
            int m = idx / GU_N, n = idx % GU_N;
            float g = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
            float u = smem.red[0][m][GU_N + n] + smem.red[1][m][GU_N + n] + smem.red[2][m][GU_N + n] + smem.red[3][m][GU_N + n];
            float sg = g / (1.0f + expf(-g));
            s_act[(size_t)m * li_sh + col_base + n] = __float2half(sg * u);
        }
    } else {
        const int total = M * BN;
        for (int idx = tid; idx < total; idx += 128) {
            int m = idx / BN, n = idx % BN;
            float v = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
            if (kind == 1) lat_in[(size_t)m * lat_dim + col_base + n] = __float2half(v);
            else logits[(size_t)m * n_experts + col_base + n] = v;
        }
    }
}

// =========================================================================
// 3. hy4_moe_post_proj_decode (BN=32, BK=128, STAGES=2, 128 threads)
// =========================================================================
template<int M_TILES>
__global__ __launch_bounds__(128, 3)
void hy4_moe_post_proj_decode_kernel(
    const half* __restrict__ s_act,
    const float* __restrict__ cs_out,
    const half* __restrict__ w_sh_down,
    const half* __restrict__ w_lat_out,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int li_sh, int w_sh_stride, int lat_dim, int N
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int BN_TILES = 4;
    constexpr int BN = 32;
    constexpr int BK = 128;

    const int col_base = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union SmemUnion {
        struct {
            half a[2][M_PAD][136];
            half w[2][BN][136];
        } st;
        float red[4][M_PAD][BN];
    };
    __shared__ SmemUnion smem;

    const int n_tiles_0 = li_sh / BK;
    const int n_tiles = n_tiles_0 + (lat_dim / BK);
    const int k_warp = warp * 32;
    const int a_row0 = tid >> 4;
    const int a_col0 = (tid & 15) << 3;
    const half* w0_base = w_sh_down + (size_t)col_base * w_sh_stride;
    const half* w1_base = w_lat_out + (size_t)col_base * lat_dim;

    auto issue_tile = [&](int t, int s) {
        if (t < n_tiles_0) {
            int k_off = t * BK;
            #pragma unroll
            for (int r = a_row0; r < M_PAD; r += 8) {
                if (r < M) d_cp_async16(&smem.st.a[s][r][a_col0], s_act + (size_t)r * li_sh + k_off + a_col0);
                else *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
            }
            #pragma unroll
            for (int r = a_row0; r < BN; r += 8)
                d_cp_async16(&smem.st.w[s][r][a_col0], w0_base + (size_t)r * w_sh_stride + k_off + a_col0);
        } else {
            int k_off = (t - n_tiles_0) * BK;
            #pragma unroll
            for (int r = a_row0; r < M_PAD; r += 8) {
                if (r < M) {
                    const float* src = cs_out + (size_t)r * lat_dim + k_off + a_col0;
                    float4 f0 = *reinterpret_cast<const float4*>(src);
                    float4 f1 = *reinterpret_cast<const float4*>(src + 4);
                    __half2 h0 = __float22half2_rn(make_float2(f0.x, f0.y));
                    __half2 h1 = __float22half2_rn(make_float2(f0.z, f0.w));
                    __half2 h2 = __float22half2_rn(make_float2(f1.x, f1.y));
                    __half2 h3 = __float22half2_rn(make_float2(f1.z, f1.w));
                    uint4 u = {
                        *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1),
                        *reinterpret_cast<uint32_t*>(&h2), *reinterpret_cast<uint32_t*>(&h3)
                    };
                    *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = u;
                } else {
                    *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
                }
            }
            #pragma unroll
            for (int r = a_row0; r < BN; r += 8)
                d_cp_async16(&smem.st.w[s][r][a_col0], w1_base + (size_t)r * lat_dim + k_off + a_col0);
        }
        d_cp_async_commit();
    };

    issue_tile(0, 0);

    float acc[M_TILES][BN_TILES][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) { issue_tile(t + 1, (t + 1) & 1); d_cp_async_wait<1>(); } else { d_cp_async_wait<0>(); }
        __syncthreads();
        int s = t & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k_sub = k_warp + kk * 16;
            uint32_t b0[BN_TILES], b1[BN_TILES];
            #pragma unroll
            for (int n = 0; n < BN_TILES; ++n)
                d_ldmatrix_x2(b0[n], b1[n], &smem.st.w[s][n * 8 + (lane & 7)][k_sub + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                d_ldmatrix_x4(a0, a1, a2, a3, &smem.st.a[s][m * 16 + (lane & 15)][k_sub + ((lane >> 4) & 1) * 8]);
                #pragma unroll
                for (int n = 0; n < BN_TILES; ++n)
                    d_mma_m16n8k16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                        a0, a1, a2, a3, b0[n], b1[n],
                        acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) << 1;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) {
            smem.red[warp][m * 16 + r0][n * 8 + c0]     = acc[m][n][0];
            smem.red[warp][m * 16 + r0][n * 8 + c0 + 1] = acc[m][n][1];
            smem.red[warp][m * 16 + r1][n * 8 + c0]     = acc[m][n][2];
            smem.red[warp][m * 16 + r1][n * 8 + c0 + 1] = acc[m][n][3];
        }
    __syncthreads();

    const int total = M * BN;
    for (int idx = tid; idx < total; idx += 128) {
        int m = idx / BN, n = idx % BN;
        float v = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
        out_bf16[(size_t)m * N + col_base + n] = __float2bfloat16(v);
    }
}

// =========================================================================
// 4. hy4_mla_uv_gate_decode (BN=32, BK=128, K=512, VD=256)
// =========================================================================
template<int M_TILES>
__global__ __launch_bounds__(128, 3)
void hy4_mla_uv_gate_decode_kernel(
    const half* __restrict__ o_lat_ht, // (H, M, 512) contiguous
    const half* __restrict__ w_uv_nk,  // (H, 256, 512) contiguous
    const half* __restrict__ gate,     // (M, H*256) with stride gate_stride
    half* __restrict__ out,            // (M, H*256) contiguous
    int M, int H, int gate_stride
) {
    constexpr int M_PAD = M_TILES * 16, BN_TILES = 4, BN = 32, K = 512, VD = 256, BK = 128;
    const int n_base = blockIdx.x * BN;
    const int h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    union SmemUnion {
        struct { half a[2][M_PAD][136]; half w[2][BN][136]; } st;
        float red[4][M_PAD][BN];
    };
    __shared__ SmemUnion smem;

    const int k_warp = warp * 32, a_row0 = tid >> 4, a_col0 = (tid & 15) << 3;
    const half* a_base = o_lat_ht + (size_t)h * M * K;
    const half* w_base = w_uv_nk + ((size_t)h * VD + n_base) * K;

    auto issue = [&](int t, int s) {
        int k_off = t * BK;
        #pragma unroll
        for (int r = a_row0; r < M_PAD; r += 8) {
            if (r < M) d_cp_async16(&smem.st.a[s][r][a_col0], a_base + (size_t)r * K + k_off + a_col0);
            else *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int r = a_row0; r < BN; r += 8)
            d_cp_async16(&smem.st.w[s][r][a_col0], w_base + (size_t)r * K + k_off + a_col0);
        d_cp_async_commit();
    };
    issue(0, 0);

    float acc[M_TILES][BN_TILES][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t + 1 < 4) { issue(t + 1, (t + 1) & 1); d_cp_async_wait<1>(); } else { d_cp_async_wait<0>(); }
        __syncthreads();
        int s = t & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k_sub = k_warp + kk * 16;
            uint32_t b0[BN_TILES], b1[BN_TILES];
            #pragma unroll
            for (int n = 0; n < BN_TILES; ++n)
                d_ldmatrix_x2(b0[n], b1[n], &smem.st.w[s][n * 8 + (lane & 7)][k_sub + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                d_ldmatrix_x4(a0, a1, a2, a3, &smem.st.a[s][m * 16 + (lane & 15)][k_sub + ((lane >> 4) & 1) * 8]);
                #pragma unroll
                for (int n = 0; n < BN_TILES; ++n)
                    d_mma_m16n8k16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                        a0, a1, a2, a3, b0[n], b1[n],
                        acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) << 1;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) {
            smem.red[warp][m * 16 + r0][n * 8 + c0]     = acc[m][n][0];
            smem.red[warp][m * 16 + r0][n * 8 + c0 + 1] = acc[m][n][1];
            smem.red[warp][m * 16 + r1][n * 8 + c0]     = acc[m][n][2];
            smem.red[warp][m * 16 + r1][n * 8 + c0 + 1] = acc[m][n][3];
        }
    __syncthreads();

    const int total = M * BN;
    const int out_stride = H * VD;
    const int col_global = h * VD + n_base;
    for (int idx = tid; idx < total; idx += 128) {
        int m = idx / BN, n = idx % BN;
        float v = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
        float g = __half2float(gate[(size_t)m * gate_stride + col_global + n]);
        out[(size_t)m * out_stride + col_global + n] = __float2half(v / (1.0f + expf(-g)));
    }
}

// =========================================================================
// 5. hy4_mla_q_rope_uk_decode (BN=32, BK=64, K=192, N=512, interleaved + 3D M-RoPE)
// =========================================================================
template<int M_TILES, bool IS_MROPE>
__global__ __launch_bounds__(128, 3)
void hy4_mla_q_rope_uk_decode_kernel(
    const half* __restrict__ q,        // (M, H, 256) contiguous
    const half* __restrict__ w_uk_nk,  // (H, 512, 192) contiguous
    const int64_t* __restrict__ pos,   // (M,) or (M, 3)
    const float* __restrict__ inv_freq,// (32,)
    half* __restrict__ q_lat,          // (M, H, 512) contiguous
    half* __restrict__ q_pe,           // (M, H, 64) contiguous
    int M, int H
) {
    constexpr int M_PAD = M_TILES * 16, BN_TILES = 4, BN = 32, K = 192, BK = 64;
    const int n_base = blockIdx.x * BN;
    const int h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    // Exact interleaved RoPE (with 3D M-RoPE plane selection + BF16-rounded cos/sin) on blockIdx.x == 0
    if (blockIdx.x == 0) {
        for (int idx = tid; idx < M * 32; idx += 128) {
            int m = idx >> 5;
            int p = idx & 31;
            float pv;
            if constexpr (IS_MROPE) {
                int plane = (p < 30 && (p % 3) == 1) ? 1 : ((p < 30 && (p % 3) == 2) ? 2 : 0);
                pv = (float)pos[(size_t)m * 3 + plane];
            } else {
                pv = (float)pos[m];
            }
            double ang = (double)(pv * inv_freq[p]);
            float c = __bfloat162float(__float2bfloat16((float)cos(ang)));
            float s = __bfloat162float(__float2bfloat16((float)sin(ang)));
            const half* qp = q + ((size_t)m * H + h) * 256 + 192;
            float x0 = __half2float(qp[2 * p]);
            float x1 = __half2float(qp[2 * p + 1]);
            half* dst = q_pe + ((size_t)m * H + h) * 64;
            dst[2 * p]     = __float2half(x0 * c - x1 * s);
            dst[2 * p + 1] = __float2half(x1 * c + x0 * s);
        }
    }

    union SmemUnion {
        struct { half a[2][M_PAD][72]; half w[2][BN][72]; } st;
        float red[4][M_PAD][BN];
    };
    __shared__ SmemUnion smem;

    const int a_row0 = tid >> 3, a_col0 = (tid & 7) << 3;
    const half* w_base = w_uk_nk + ((size_t)h * 512 + n_base) * K;
    const size_t q_row_stride = (size_t)H * 256;
    const half* q_h_base = q + (size_t)h * 256;

    auto issue = [&](int t, int s) {
        int k_off = t * BK;
        #pragma unroll
        for (int r = a_row0; r < M_PAD; r += 16) {
            if (r < M) d_cp_async16(&smem.st.a[s][r][a_col0], q_h_base + (size_t)r * q_row_stride + k_off + a_col0);
            else *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int r = a_row0; r < BN; r += 16)
            d_cp_async16(&smem.st.w[s][r][a_col0], w_base + (size_t)r * K + k_off + a_col0);
        d_cp_async_commit();
    };
    issue(0, 0);

    float acc[M_TILES][BN_TILES][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    const int k_sub = warp * 16;
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        if (t + 1 < 3) { issue(t + 1, (t + 1) & 1); d_cp_async_wait<1>(); } else { d_cp_async_wait<0>(); }
        __syncthreads();
        int s = t & 1;
        uint32_t b0[BN_TILES], b1[BN_TILES];
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n)
            d_ldmatrix_x2(b0[n], b1[n], &smem.st.w[s][n * 8 + (lane & 7)][k_sub + ((lane >> 3) & 1) * 8]);
        #pragma unroll
        for (int m = 0; m < M_TILES; ++m) {
            uint32_t a0, a1, a2, a3;
            d_ldmatrix_x4(a0, a1, a2, a3, &smem.st.a[s][m * 16 + (lane & 15)][k_sub + ((lane >> 4) & 1) * 8]);
            #pragma unroll
            for (int n = 0; n < BN_TILES; ++n)
                d_mma_m16n8k16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                    a0, a1, a2, a3, b0[n], b1[n],
                    acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
        }
        __syncthreads();
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) << 1;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) {
            smem.red[warp][m * 16 + r0][n * 8 + c0]     = acc[m][n][0];
            smem.red[warp][m * 16 + r0][n * 8 + c0 + 1] = acc[m][n][1];
            smem.red[warp][m * 16 + r1][n * 8 + c0]     = acc[m][n][2];
            smem.red[warp][m * 16 + r1][n * 8 + c0 + 1] = acc[m][n][3];
        }
    __syncthreads();

    const int total = M * BN;
    for (int idx = tid; idx < total; idx += 128) {
        int m = idx / BN, n = idx % BN;
        float v = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
        q_lat[((size_t)m * H + h) * 512 + n_base + n] = __float2half(v);
    }
}


// =========================================================================
// 6. hy4_group_keys_write_kpool:
//    Fuses all 10 ops of _group_keys + indexed_write_kpool into 1 kernel!
//    Grid: (T,), Block: 128 threads (1 thread per dim d = 0..127).
//    Instant 1-cycle exit when !valid_kpool[t] (75% of tokens!).
//    Uses linearity: sum_j sm[j] * (ix_kv @ m[j]) == ix_kv @ (sum_j sm[j] * m[j]) (4x fewer FLOPs!).
// =========================================================================
template <bool IS_MROPE>
__global__ __launch_bounds__(128, 4)
void hy4_group_keys_write_kpool_kernel(
    const half* __restrict__ members,       // (T, 4, 128) fp16
    const float* __restrict__ ix_kv,        // (128, 128) fp32
    const float* __restrict__ ix_kg,        // (128,) fp32
    const float* __restrict__ ix_ape,       // (4,) fp32
    const float* __restrict__ ix_k_norm,    // (128,) fp32
    const int64_t* __restrict__ start_pos,  // (T,) or (T, 3) int64
    const float* __restrict__ inv_freq,     // (32,) fp32
    const int64_t* __restrict__ safe_page,  // (T,) int64
    const int64_t* __restrict__ g_in_page,  // (T,) int64
    const uint8_t* __restrict__ valid_kpool,// (T,) bool
    half* __restrict__ kpool_pages,         // (num_pages, gpp, 128) fp16
    const size_t kp_s0, const size_t kp_s1,
    const float eps
) {
    const int t = blockIdx.x;
    if (!valid_kpool[t]) return;

    const int d = threadIdx.x; // 0..127
    const int wid = d >> 5;
    const int lane = d & 31;

    __shared__ float sh_m[4][128];
    __shared__ float sh_red[4][4];
    __shared__ float sh_sm[4];
    __shared__ float sh_wm[128];
    __shared__ float sh_normed[128];
    __shared__ float sh_inv;

    const half* mt = members + (size_t)t * 4 * 128;
    const float kg = __ldg(ix_kg + d);
    float gdot[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float mv = __half2float(mt[j * 128 + d]);
        sh_m[j][d] = mv;
        float prod = mv * kg;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        gdot[j] = prod;
    }
    if (lane == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) sh_red[wid][j] = gdot[j];
    }
    __syncthreads();

    if (d == 0) {
        float gl[4];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            gl[j] = sh_red[0][j] + sh_red[1][j] + sh_red[2][j] + sh_red[3][j] + ix_ape[j];
            if (gl[j] > mx) mx = gl[j];
        }
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) { gl[j] = expf(gl[j] - mx); s += gl[j]; }
        float inv_s = 1.0f / s;
        #pragma unroll
        for (int j = 0; j < 4; ++j) sh_sm[j] = gl[j] * inv_s;
    }
    __syncthreads();

    // Linearity: weighted average vector wm[0..127]
    sh_wm[d] = sh_sm[0] * sh_m[0][d] + sh_sm[1] * sh_m[1][d] + sh_sm[2] * sh_m[2][d] + sh_sm[3] * sh_m[3][d];
    __syncthreads();

    // One 128x128 matvec: thread d computes dot(ix_kv[d, :], sh_wm[:])
    const float4* row4 = reinterpret_cast<const float4*>(ix_kv + (size_t)d * 128);
    const float4* wm4  = reinterpret_cast<const float4*>(sh_wm);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 32; ++k) {
        float4 a = __ldg(row4 + k);
        float4 b = wm4[k];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }

    // RMSNorm (exact FP32)
    float ss = acc * acc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if (lane == 0) sh_red[wid][0] = ss;
    __syncthreads();
    if (d == 0) {
        float tot = sh_red[0][0] + sh_red[1][0] + sh_red[2][0] + sh_red[3][0];
        sh_inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    // Round through FP16 to match rms_norm_fp16 -> rope_tail_fp16 exact contract!
    half h_normed = __float2half(acc * sh_inv * __ldg(ix_k_norm + d));
    sh_normed[d] = __half2float(h_normed);
    __syncthreads();

    half* dst = kpool_pages + (size_t)safe_page[t] * kp_s0 + (size_t)g_in_page[t] * kp_s1;
    if (d < 64) {
        dst[d] = h_normed;
    } else if (d < 96) {
        // Interleaved RoPE on tail 64..127 (32 pairs, threads 64..95)
        int p = d - 64;
        float pv;
        if constexpr (IS_MROPE) {
            int plane = (p < 30 && (p % 3) == 1) ? 1 : ((p < 30 && (p % 3) == 2) ? 2 : 0);
            pv = (float)start_pos[(size_t)t * 3 + plane];
        } else {
            pv = (float)start_pos[t];
        }
        double ang = (double)(pv * inv_freq[p]);
        float c = __bfloat162float(__float2bfloat16((float)cos(ang)));
        float s = __bfloat162float(__float2bfloat16((float)sin(ang)));
        float x0 = sh_normed[64 + 2 * p];
        float x1 = sh_normed[64 + 2 * p + 1];
        dst[64 + 2 * p]     = __float2half(x0 * c - x1 * s);
        dst[64 + 2 * p + 1] = __float2half(x1 * c + x0 * s);
    }
}

// =========================================================================
// 7. DFly2 Fused Residual + PostNorm + PreNorm kernels (D = 3072, 256 threads)
// =========================================================================
template <bool W_POST_BF16, bool W_PRE_BF16>
__global__ __launch_bounds__(256, 4)
void hy4_dfly_res_postnorm_prenorm_kernel(
    const float* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ sub_bf16,
    const void* __restrict__ w_post,
    const void* __restrict__ w_pre,
    float* __restrict__ h_out,
    half* __restrict__ u_out_fp16,
    const float eps
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_red[8];
    __shared__ float sh_inv;

    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(sub_bf16 + (size_t)r * 3072);
    float sub_reg[12];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int b = (k * 256 + tid) * 2;
        float2 f0 = __bfloat1622float2(s2[b]);
        float2 f1 = __bfloat1622float2(s2[b + 1]);
        sub_reg[k*4+0] = f0.x; sub_reg[k*4+1] = f0.y; sub_reg[k*4+2] = f1.x; sub_reg[k*4+3] = f1.y;
        ss += f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
    if (lane == 0) sh_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
        if (lane == 0) sh_inv = rsqrtf(v * (1.0f / 3072.0f) + eps);
    }
    __syncthreads();
    const float inv1 = sh_inv;

    const float4* hi4 = reinterpret_cast<const float4*>(h_in + (size_t)r * 3072);
    float4* ho4 = reinterpret_cast<float4*>(h_out + (size_t)r * 3072);
    float4 h_reg[3];
    float hss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx4 = k * 256 + tid;
        float4 hv = hi4[idx4];
        if constexpr (W_POST_BF16) {
            const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(w_post) + idx4 * 2;
            float2 w0 = __bfloat1622float2(__ldg(wp2));
            float2 w1 = __bfloat1622float2(__ldg(wp2 + 1));
            hv.x += sub_reg[k*4+0] * inv1 * w0.x;
            hv.y += sub_reg[k*4+1] * inv1 * w0.y;
            hv.z += sub_reg[k*4+2] * inv1 * w1.x;
            hv.w += sub_reg[k*4+3] * inv1 * w1.y;
        } else {
            float4 wv = __ldg(reinterpret_cast<const float4*>(w_post) + idx4);
            hv.x += sub_reg[k*4+0] * inv1 * wv.x;
            hv.y += sub_reg[k*4+1] * inv1 * wv.y;
            hv.z += sub_reg[k*4+2] * inv1 * wv.z;
            hv.w += sub_reg[k*4+3] * inv1 * wv.w;
        }
        ho4[idx4] = hv;
        h_reg[k] = hv;
        hss += hv.x*hv.x + hv.y*hv.y + hv.z*hv.z + hv.w*hv.w;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) hss += __shfl_xor_sync(0xffffffff, hss, d);
    if (lane == 0) sh_red[wid] = hss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
        if (lane == 0) sh_inv = rsqrtf(v * (1.0f / 3072.0f) + eps);
    }
    __syncthreads();
    const float inv2 = sh_inv;

    half2* u2 = reinterpret_cast<half2*>(u_out_fp16 + (size_t)r * 3072);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx4 = k * 256 + tid;
        int b = idx4 * 2;
        if constexpr (W_PRE_BF16) {
            const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(w_pre) + b;
            float2 w0 = __bfloat1622float2(__ldg(wn2));
            float2 w1 = __bfloat1622float2(__ldg(wn2 + 1));
            u2[b]     = __floats2half2_rn(h_reg[k].x * inv2 * w0.x, h_reg[k].y * inv2 * w0.y);
            u2[b + 1] = __floats2half2_rn(h_reg[k].z * inv2 * w1.x, h_reg[k].w * inv2 * w1.y);
        } else {
            float4 wv = __ldg(reinterpret_cast<const float4*>(w_pre) + idx4);
            u2[b]     = __floats2half2_rn(h_reg[k].x * inv2 * wv.x, h_reg[k].y * inv2 * wv.y);
            u2[b + 1] = __floats2half2_rn(h_reg[k].z * inv2 * wv.z, h_reg[k].w * inv2 * wv.w);
        }
    }
}

template <bool W_PRE_BF16>
__global__ __launch_bounds__(256, 4)
void hy4_dfly_res_add_prenorm_kernel(
    const float* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ sub_bf16,
    const void* __restrict__ w_pre,
    float* __restrict__ h_out,
    half* __restrict__ u_out_fp16,
    const float eps
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh_red[8];
    __shared__ float sh_inv;

    const float4* hi4 = reinterpret_cast<const float4*>(h_in + (size_t)r * 3072);
    float4* ho4 = reinterpret_cast<float4*>(h_out + (size_t)r * 3072);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(sub_bf16 + (size_t)r * 3072);
    float4 h_reg[3];
    float hss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx4 = k * 256 + tid;
        int b = idx4 * 2;
        float4 hv = hi4[idx4];
        float2 f0 = __bfloat1622float2(s2[b]);
        float2 f1 = __bfloat1622float2(s2[b + 1]);
        hv.x += f0.x; hv.y += f0.y; hv.z += f1.x; hv.w += f1.y;
        ho4[idx4] = hv;
        h_reg[k] = hv;
        hss += hv.x*hv.x + hv.y*hv.y + hv.z*hv.z + hv.w*hv.w;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) hss += __shfl_xor_sync(0xffffffff, hss, d);
    if (lane == 0) sh_red[wid] = hss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sh_red[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
        if (lane == 0) sh_inv = rsqrtf(v * (1.0f / 3072.0f) + eps);
    }
    __syncthreads();
    const float inv = sh_inv;

    half2* u2 = reinterpret_cast<half2*>(u_out_fp16 + (size_t)r * 3072);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int idx4 = k * 256 + tid;
        int b = idx4 * 2;
        if constexpr (W_PRE_BF16) {
            const __nv_bfloat162* wn2 = reinterpret_cast<const __nv_bfloat162*>(w_pre) + b;
            float2 w0 = __bfloat1622float2(__ldg(wn2));
            float2 w1 = __bfloat1622float2(__ldg(wn2 + 1));
            u2[b]     = __floats2half2_rn(h_reg[k].x * inv * w0.x, h_reg[k].y * inv * w0.y);
            u2[b + 1] = __floats2half2_rn(h_reg[k].z * inv * w1.x, h_reg[k].w * inv * w1.y);
        } else {
            float4 wv = __ldg(reinterpret_cast<const float4*>(w_pre) + idx4);
            u2[b]     = __floats2half2_rn(h_reg[k].x * inv * wv.x, h_reg[k].y * inv * wv.y);
            u2[b + 1] = __floats2half2_rn(h_reg[k].z * inv * wv.z, h_reg[k].w * inv * wv.w);
        }
    }
}

} // namespace

#endif // !defined(USE_ROCM)

// =========================================================================
// Host entry points
// =========================================================================
void hy4_ihc_fused_step_decode(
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
    at::Tensor& part_buf,
    const float rms_eps,
    const float hc_eps,
    const float magnitude
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_ihc_fused_step_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(streams_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)streams_in.size(0);
    TORCH_CHECK(streams_in.size(1) == 4 && streams_in.size(2) == 3072, "hy4_ihc_fused_step_decode: expects (R, 4, 3072)");
    if (!R) return;
    TORCH_CHECK(part_buf.scalar_type() == at::kFloat && part_buf.numel() >= (int64_t)R * 12 * 9,
                "hy4_ihc_fused_step_decode: part_buf must be fp32 with >= R*108 elements");
    const bool is_bf16 = (sub_x.scalar_type() == at::kBFloat16);
    TORCH_CHECK(is_bf16 || sub_x.scalar_type() == at::kHalf, "hy4_ihc_fused_step_decode: sub_x must be bf16 or fp16");
    const bool w_bf16 = (w_post.scalar_type() == at::kBFloat16);
    TORCH_CHECK(w_post.scalar_type() == w_next_pre.scalar_type() && (w_bf16 || w_post.scalar_type() == at::kFloat),
                "hy4_ihc_fused_step_decode: w_post/w_next_pre must match and be bf16 or fp32");
    const int sub_s0 = (int)sub_x.stride(0);
    TORCH_CHECK((sub_s0 & 7) == 0, "hy4_ihc_fused_step_decode: sub_x stride(0) must be multiple of 8");

    #define LAUNCH_IHC_DEC(IB, WB) \
        hy4_ihc_dec_p1_kernel<IB, WB><<<dim3(R, 12), 64, 0, stream>>>( \
            sub_x.data_ptr(), w_post.data_ptr(), (const float*)streams_in.data_ptr(), \
            (const float*)post_prev.data_ptr(), (const float*)next_fn.data_ptr(), \
            (float*)streams_out.data_ptr(), (float*)part_buf.data_ptr(), sub_s0, rms_eps); \
        hy4_ihc_dec_p2_kernel<WB><<<R, 256, 0, stream>>>( \
            (const float*)part_buf.data_ptr(), (const float*)streams_out.data_ptr(), \
            (const float*)next_base.data_ptr(), (const float*)next_scale.data_ptr(), \
            w_next_pre.data_ptr(), (float*)post_next.data_ptr(), (half*)x_next_fp16.data_ptr(), \
            rms_eps, hc_eps, magnitude)
    if (is_bf16 && w_bf16)       { LAUNCH_IHC_DEC(true, true); }
    else if (is_bf16 && !w_bf16) { LAUNCH_IHC_DEC(true, false); }
    else if (!is_bf16 && w_bf16) { LAUNCH_IHC_DEC(false, true); }
    else                         { LAUNCH_IHC_DEC(false, false); }
    #undef LAUNCH_IHC_DEC
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_moe_pre_proj_decode(
    const at::Tensor& x,
    const at::Tensor& w_router,
    const at::Tensor& w_sh_gu_lat,
    at::Tensor& logits,
    at::Tensor& s_act,
    at::Tensor& lat_in,
    const int li_sh
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_moe_pre_proj_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0);
    const int K = (int)x.size(1);
    const int n_experts = (int)w_router.size(0);
    const int lat_dim = (int)lat_in.size(1);
    TORCH_CHECK(M >= 1 && M <= 48, "hy4_moe_pre_proj_decode: M must be in 1..48");
    TORCH_CHECK((K & 127) == 0 && (n_experts & 31) == 0 && (li_sh & 15) == 0 && (lat_dim & 31) == 0,
                "hy4_moe_pre_proj_decode: invalid alignment");
    TORCH_CHECK(x.is_contiguous() && w_router.is_contiguous() && w_sh_gu_lat.is_contiguous(),
                "hy4_moe_pre_proj_decode: inputs must be contiguous");
    const int grid = (li_sh / 16) + (lat_dim / 32) + (n_experts / 32);
    if (M <= 16) {
        hy4_moe_pre_proj_decode_kernel<1><<<grid, 128, 0, stream>>>(
            (const half*)x.data_ptr(), (const half*)w_router.data_ptr(), (const half*)w_sh_gu_lat.data_ptr(),
            (float*)logits.data_ptr(), (half*)s_act.data_ptr(), (half*)lat_in.data_ptr(),
            M, K, n_experts, li_sh, lat_dim);
    } else if (M <= 32) {
        hy4_moe_pre_proj_decode_kernel<2><<<grid, 128, 0, stream>>>(
            (const half*)x.data_ptr(), (const half*)w_router.data_ptr(), (const half*)w_sh_gu_lat.data_ptr(),
            (float*)logits.data_ptr(), (half*)s_act.data_ptr(), (half*)lat_in.data_ptr(),
            M, K, n_experts, li_sh, lat_dim);
    } else {
        hy4_moe_pre_proj_decode_kernel<3><<<grid, 128, 0, stream>>>(
            (const half*)x.data_ptr(), (const half*)w_router.data_ptr(), (const half*)w_sh_gu_lat.data_ptr(),
            (float*)logits.data_ptr(), (half*)s_act.data_ptr(), (half*)lat_in.data_ptr(),
            M, K, n_experts, li_sh, lat_dim);
    }
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_moe_post_proj_decode(
    const at::Tensor& s_act,
    const at::Tensor& cs_out,
    const at::Tensor& w_sh_down,
    const at::Tensor& w_lat_out,
    at::Tensor& out_bf16,
    const int li_sh
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_moe_post_proj_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(s_act.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)s_act.size(0);
    const int lat_dim = (int)cs_out.size(1);
    const int N = (int)w_lat_out.size(0);
    const int w_sh_stride = (int)w_sh_down.stride(0);
    TORCH_CHECK(M >= 1 && M <= 48, "hy4_moe_post_proj_decode: M must be in 1..48");
    TORCH_CHECK((li_sh & 127) == 0 && (lat_dim & 127) == 0 && (N & 31) == 0 && (w_sh_stride & 7) == 0,
                "hy4_moe_post_proj_decode: invalid alignment");
    TORCH_CHECK(s_act.is_contiguous() && cs_out.is_contiguous() && w_lat_out.is_contiguous() && w_sh_down.stride(1) == 1,
                "hy4_moe_post_proj_decode: inputs must be contiguous");
    const int grid = N / 32;
    if (M <= 16) {
        hy4_moe_post_proj_decode_kernel<1><<<grid, 128, 0, stream>>>(
            (const half*)s_act.data_ptr(), (const float*)cs_out.data_ptr(),
            (const half*)w_sh_down.data_ptr(), (const half*)w_lat_out.data_ptr(),
            (__nv_bfloat16*)out_bf16.data_ptr(), M, li_sh, w_sh_stride, lat_dim, N);
    } else if (M <= 32) {
        hy4_moe_post_proj_decode_kernel<2><<<grid, 128, 0, stream>>>(
            (const half*)s_act.data_ptr(), (const float*)cs_out.data_ptr(),
            (const half*)w_sh_down.data_ptr(), (const half*)w_lat_out.data_ptr(),
            (__nv_bfloat16*)out_bf16.data_ptr(), M, li_sh, w_sh_stride, lat_dim, N);
    } else {
        hy4_moe_post_proj_decode_kernel<3><<<grid, 128, 0, stream>>>(
            (const half*)s_act.data_ptr(), (const float*)cs_out.data_ptr(),
            (const half*)w_sh_down.data_ptr(), (const half*)w_lat_out.data_ptr(),
            (__nv_bfloat16*)out_bf16.data_ptr(), M, li_sh, w_sh_stride, lat_dim, N);
    }
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_mla_uv_gate_decode(
    const at::Tensor& o_lat_ht,
    const at::Tensor& w_uv_nk,
    const at::Tensor& gate,
    at::Tensor& out
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_mla_uv_gate_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(o_lat_ht.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int H = (int)o_lat_ht.size(0);
    const int M = (int)o_lat_ht.size(1);
    TORCH_CHECK(M >= 1 && M <= 32 && o_lat_ht.size(2) == 512 && w_uv_nk.size(1) == 256 && w_uv_nk.size(2) == 512,
                "hy4_mla_uv_gate_decode: expects M in 1..32, o_lat_ht (H,M,512), w_uv_nk (H,256,512)");
    TORCH_CHECK(o_lat_ht.is_contiguous() && w_uv_nk.is_contiguous() && gate.stride(1) == 1 && out.is_contiguous(),
                "hy4_mla_uv_gate_decode: contiguous check failed");
    dim3 grid(8, H);
    if (M <= 16) {
        hy4_mla_uv_gate_decode_kernel<1><<<grid, 128, 0, stream>>>(
            (const half*)o_lat_ht.data_ptr(), (const half*)w_uv_nk.data_ptr(),
            (const half*)gate.data_ptr(), (half*)out.data_ptr(), M, H, (int)gate.stride(0));
    } else {
        hy4_mla_uv_gate_decode_kernel<2><<<grid, 128, 0, stream>>>(
            (const half*)o_lat_ht.data_ptr(), (const half*)w_uv_nk.data_ptr(),
            (const half*)gate.data_ptr(), (half*)out.data_ptr(), M, H, (int)gate.stride(0));
    }
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_mla_q_rope_uk_decode(
    const at::Tensor& q,
    const at::Tensor& w_uk_nk,
    const at::Tensor& pos,
    const at::Tensor& inv_freq,
    at::Tensor& q_lat,
    at::Tensor& q_pe
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_mla_q_rope_uk_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)q.size(0);
    const int H = (int)q.size(1);
    TORCH_CHECK(M >= 1 && M <= 32 && q.size(2) == 256 && w_uk_nk.size(1) == 512 && w_uk_nk.size(2) == 192,
                "hy4_mla_q_rope_uk_decode: expects M in 1..32, q (M,H,256), w_uk_nk (H,512,192)");
    TORCH_CHECK(q.is_contiguous() && w_uk_nk.is_contiguous() && pos.is_contiguous() && inv_freq.is_contiguous(),
                "hy4_mla_q_rope_uk_decode: inputs must be contiguous");
    const bool is_mrope = (pos.dim() == 2);
    dim3 grid(16, H);
    if (M <= 16) {
        if (is_mrope) hy4_mla_q_rope_uk_decode_kernel<1, true><<<grid, 128, 0, stream>>>(
            (const half*)q.data_ptr(), (const half*)w_uk_nk.data_ptr(), (const int64_t*)pos.data_ptr(),
            (const float*)inv_freq.data_ptr(), (half*)q_lat.data_ptr(), (half*)q_pe.data_ptr(), M, H);
        else hy4_mla_q_rope_uk_decode_kernel<1, false><<<grid, 128, 0, stream>>>(
            (const half*)q.data_ptr(), (const half*)w_uk_nk.data_ptr(), (const int64_t*)pos.data_ptr(),
            (const float*)inv_freq.data_ptr(), (half*)q_lat.data_ptr(), (half*)q_pe.data_ptr(), M, H);
    } else {
        if (is_mrope) hy4_mla_q_rope_uk_decode_kernel<2, true><<<grid, 128, 0, stream>>>(
            (const half*)q.data_ptr(), (const half*)w_uk_nk.data_ptr(), (const int64_t*)pos.data_ptr(),
            (const float*)inv_freq.data_ptr(), (half*)q_lat.data_ptr(), (half*)q_pe.data_ptr(), M, H);
        else hy4_mla_q_rope_uk_decode_kernel<2, false><<<grid, 128, 0, stream>>>(
            (const half*)q.data_ptr(), (const half*)w_uk_nk.data_ptr(), (const int64_t*)pos.data_ptr(),
            (const float*)inv_freq.data_ptr(), (half*)q_lat.data_ptr(), (half*)q_pe.data_ptr(), M, H);
    }
    cuda_check(cudaPeekAtLastError());
#endif
}


void hy4_group_keys_write_kpool(
    const at::Tensor& members,
    const at::Tensor& ix_kv,
    const at::Tensor& ix_kg,
    const at::Tensor& ix_ape,
    const at::Tensor& ix_k_norm,
    const at::Tensor& start_pos,
    const at::Tensor& inv_freq,
    const at::Tensor& safe_page,
    const at::Tensor& g_in_page,
    const at::Tensor& valid_kpool,
    at::Tensor& kpool_pages,
    const float eps
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_group_keys_write_kpool: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(members.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int T = (int)members.size(0);
    if (!T) return;
    TORCH_CHECK(members.size(1) == 4 && members.size(2) == 128 && members.scalar_type() == at::kHalf,
                "hy4_group_keys_write_kpool: expects members (T,4,128) fp16");
    TORCH_CHECK(ix_kv.scalar_type() == at::kFloat && ix_kg.scalar_type() == at::kFloat &&
                ix_ape.scalar_type() == at::kFloat && ix_k_norm.scalar_type() == at::kFloat,
                "hy4_group_keys_write_kpool: expects fp32 indexer weights");
    const bool is_mrope = (start_pos.dim() == 2);
    const size_t kp_s0 = (size_t)kpool_pages.stride(0);
    const size_t kp_s1 = (size_t)kpool_pages.stride(1);
    if (is_mrope) {
        hy4_group_keys_write_kpool_kernel<true><<<T, 128, 0, stream>>>(
            (const half*)members.data_ptr(), (const float*)ix_kv.data_ptr(), (const float*)ix_kg.data_ptr(),
            (const float*)ix_ape.data_ptr(), (const float*)ix_k_norm.data_ptr(), (const int64_t*)start_pos.data_ptr(),
            (const float*)inv_freq.data_ptr(), (const int64_t*)safe_page.data_ptr(), (const int64_t*)g_in_page.data_ptr(),
            (const uint8_t*)valid_kpool.data_ptr(), (half*)kpool_pages.data_ptr(), kp_s0, kp_s1, eps);
    } else {
        hy4_group_keys_write_kpool_kernel<false><<<T, 128, 0, stream>>>(
            (const half*)members.data_ptr(), (const float*)ix_kv.data_ptr(), (const float*)ix_kg.data_ptr(),
            (const float*)ix_ape.data_ptr(), (const float*)ix_k_norm.data_ptr(), (const int64_t*)start_pos.data_ptr(),
            (const float*)inv_freq.data_ptr(), (const int64_t*)safe_page.data_ptr(), (const int64_t*)g_in_page.data_ptr(),
            (const uint8_t*)valid_kpool.data_ptr(), (half*)kpool_pages.data_ptr(), kp_s0, kp_s1, eps);
    }
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_dfly_res_postnorm_prenorm(
    const at::Tensor& h_in,
    const at::Tensor& sub_bf16,
    const at::Tensor& w_post,
    const at::Tensor& w_next_pre,
    at::Tensor& h_out,
    at::Tensor& u_out_fp16,
    const float eps
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_dfly_res_postnorm_prenorm: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(h_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)h_in.size(0);
    if (!R) return;
    TORCH_CHECK(h_in.size(1) == 3072 && h_in.scalar_type() == at::kFloat && sub_bf16.scalar_type() == at::kBFloat16,
                "hy4_dfly_res_postnorm_prenorm: expects (R,3072) fp32 h_in and bf16 sub");
    const bool wp_bf16 = (w_post.scalar_type() == at::kBFloat16);
    const bool wn_bf16 = (w_next_pre.scalar_type() == at::kBFloat16);
    if (wp_bf16 && wn_bf16)       hy4_dfly_res_postnorm_prenorm_kernel<true, true><<<R, 256, 0, stream>>>((const float*)h_in.data_ptr(), (const __nv_bfloat16*)sub_bf16.data_ptr(), w_post.data_ptr(), w_next_pre.data_ptr(), (float*)h_out.data_ptr(), (half*)u_out_fp16.data_ptr(), eps);
    else if (wp_bf16 && !wn_bf16) hy4_dfly_res_postnorm_prenorm_kernel<true, false><<<R, 256, 0, stream>>>((const float*)h_in.data_ptr(), (const __nv_bfloat16*)sub_bf16.data_ptr(), w_post.data_ptr(), w_next_pre.data_ptr(), (float*)h_out.data_ptr(), (half*)u_out_fp16.data_ptr(), eps);
    else if (!wp_bf16 && wn_bf16) hy4_dfly_res_postnorm_prenorm_kernel<false, true><<<R, 256, 0, stream>>>((const float*)h_in.data_ptr(), (const __nv_bfloat16*)sub_bf16.data_ptr(), w_post.data_ptr(), w_next_pre.data_ptr(), (float*)h_out.data_ptr(), (half*)u_out_fp16.data_ptr(), eps);
    else                          hy4_dfly_res_postnorm_prenorm_kernel<false, false><<<R, 256, 0, stream>>>((const float*)h_in.data_ptr(), (const __nv_bfloat16*)sub_bf16.data_ptr(), w_post.data_ptr(), w_next_pre.data_ptr(), (float*)h_out.data_ptr(), (half*)u_out_fp16.data_ptr(), eps);
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_dfly_res_add_prenorm(
    const at::Tensor& h_in,
    const at::Tensor& sub_bf16,
    const at::Tensor& w_next_pre,
    at::Tensor& h_out,
    at::Tensor& u_out_fp16,
    const float eps
) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_dfly_res_add_prenorm: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(h_in.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int R = (int)h_in.size(0);
    if (!R) return;
    TORCH_CHECK(h_in.size(1) == 3072 && h_in.scalar_type() == at::kFloat && sub_bf16.scalar_type() == at::kBFloat16,
                "hy4_dfly_res_add_prenorm: expects (R,3072) fp32 h_in and bf16 sub");
    if (w_next_pre.scalar_type() == at::kBFloat16)
        hy4_dfly_res_add_prenorm_kernel<true><<<R, 256, 0, stream>>>((const float*)h_in.data_ptr(), (const __nv_bfloat16*)sub_bf16.data_ptr(), w_next_pre.data_ptr(), (float*)h_out.data_ptr(), (half*)u_out_fp16.data_ptr(), eps);
    else
        hy4_dfly_res_add_prenorm_kernel<false><<<R, 256, 0, stream>>>((const float*)h_in.data_ptr(), (const __nv_bfloat16*)sub_bf16.data_ptr(), w_next_pre.data_ptr(), (float*)h_out.data_ptr(), (half*)u_out_fp16.data_ptr(), eps);
    cuda_check(cudaPeekAtLastError());
#endif
}

// =========================================================================
// Wave 9: HBM-saturating SM120 TC decode GEMM family (M <= 48, 0 extra VRAM)
// =========================================================================

// OUT_MODE: 0 = FP16, 1 = BF16, 2 = FP32 + residual_fp16
template<int M_TILES, int BN_TILES, int OUT_MODE>
__global__ __launch_bounds__(128, 3)
void hy4_linear_decode_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w,
    const half* __restrict__ residual_fp16,
    void* __restrict__ out,
    int M, int K, int N
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int BN = BN_TILES * 8;
    constexpr int BK = 128;

    const int col_base = blockIdx.x * BN;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union SmemUnion {
        struct {
            half a[2][M_PAD][136];
            half w[2][BN][136];
        } st;
        float red[4][M_PAD][BN];
    };
    __shared__ SmemUnion smem;

    const int n_tiles = K / BK;
    const int k_warp = warp * 32;
    const int a_row0 = tid >> 4;
    const int a_col0 = (tid & 15) << 3;

    auto issue_tile = [&](int t, int s) {
        int k_off = t * BK;
        #pragma unroll
        for (int r = a_row0; r < M_PAD; r += 8) {
            if (r < M) d_cp_async16(&smem.st.a[s][r][a_col0], x + (size_t)r * K + k_off + a_col0);
            else *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int r = a_row0; r < BN; r += 8) {
            int gr = col_base + r;
            if (gr < N) d_cp_async16(&smem.st.w[s][r][a_col0], w + (size_t)gr * K + k_off + a_col0);
            else *reinterpret_cast<uint4*>(&smem.st.w[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
        }
        d_cp_async_commit();
    };

    issue_tile(0, 0);

    float acc[M_TILES][BN_TILES][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) { issue_tile(t + 1, (t + 1) & 1); d_cp_async_wait<1>(); } else { d_cp_async_wait<0>(); }
        __syncthreads();
        int s = t & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k_sub = k_warp + kk * 16;
            uint32_t b0[BN_TILES], b1[BN_TILES];
            #pragma unroll
            for (int n = 0; n < BN_TILES; ++n)
                d_ldmatrix_x2(b0[n], b1[n], &smem.st.w[s][n * 8 + (lane & 7)][k_sub + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                d_ldmatrix_x4(a0, a1, a2, a3, &smem.st.a[s][m * 16 + (lane & 15)][k_sub + ((lane >> 4) & 1) * 8]);
                #pragma unroll
                for (int n = 0; n < BN_TILES; ++n)
                    d_mma_m16n8k16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                        a0, a1, a2, a3, b0[n], b1[n],
                        acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) << 1;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) {
            smem.red[warp][m * 16 + r0][n * 8 + c0]     = acc[m][n][0];
            smem.red[warp][m * 16 + r0][n * 8 + c0 + 1] = acc[m][n][1];
            smem.red[warp][m * 16 + r1][n * 8 + c0]     = acc[m][n][2];
            smem.red[warp][m * 16 + r1][n * 8 + c0 + 1] = acc[m][n][3];
        }
    __syncthreads();

    const int n_valid = (col_base + BN <= N) ? BN : (N - col_base);
    const int total = M * n_valid;
    for (int idx = tid; idx < total; idx += 128) {
        int m = idx / n_valid;
        int n = idx % n_valid;
        float v = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
        size_t off = (size_t)m * N + col_base + n;
        if constexpr (OUT_MODE == 0) {
            reinterpret_cast<half*>(out)[off] = __float2half(v);
        } else if constexpr (OUT_MODE == 1) {
            reinterpret_cast<__nv_bfloat16*>(out)[off] = __float2bfloat16(v);
        } else {
            reinterpret_cast<float*>(out)[off] = __half2float(residual_fp16[off]) + v;
        }
    }
}

template<int M_TILES>
__global__ __launch_bounds__(128, 3)
void hy4_linear_dual_decode_fp16_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w1,
    const half* __restrict__ w2,
    half* __restrict__ out1,
    half* __restrict__ out2,
    int M, int K, int N1, int N2
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int BN_TILES = 4;
    constexpr int BN = 32;
    constexpr int BK = 128;

    const int n1_blks = N1 / BN;
    const int bid = blockIdx.x;
    const bool is_w2 = (bid >= n1_blks);
    const int col_base = is_w2 ? ((bid - n1_blks) * BN) : (bid * BN);
    const half* w_ptr = is_w2 ? (w2 + (size_t)col_base * K) : (w1 + (size_t)col_base * K);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union SmemUnion {
        struct { half a[2][M_PAD][136]; half w[2][BN][136]; } st;
        float red[4][M_PAD][BN];
    };
    __shared__ SmemUnion smem;

    const int n_tiles = K / BK;
    const int k_warp = warp * 32;
    const int a_row0 = tid >> 4;
    const int a_col0 = (tid & 15) << 3;

    auto issue_tile = [&](int t, int s) {
        int k_off = t * BK;
        #pragma unroll
        for (int r = a_row0; r < M_PAD; r += 8) {
            if (r < M) d_cp_async16(&smem.st.a[s][r][a_col0], x + (size_t)r * K + k_off + a_col0);
            else *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int r = a_row0; r < BN; r += 8)
            d_cp_async16(&smem.st.w[s][r][a_col0], w_ptr + (size_t)r * K + k_off + a_col0);
        d_cp_async_commit();
    };

    issue_tile(0, 0);

    float acc[M_TILES][BN_TILES][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) { issue_tile(t + 1, (t + 1) & 1); d_cp_async_wait<1>(); } else { d_cp_async_wait<0>(); }
        __syncthreads();
        int s = t & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k_sub = k_warp + kk * 16;
            uint32_t b0[BN_TILES], b1[BN_TILES];
            #pragma unroll
            for (int n = 0; n < BN_TILES; ++n)
                d_ldmatrix_x2(b0[n], b1[n], &smem.st.w[s][n * 8 + (lane & 7)][k_sub + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                d_ldmatrix_x4(a0, a1, a2, a3, &smem.st.a[s][m * 16 + (lane & 15)][k_sub + ((lane >> 4) & 1) * 8]);
                #pragma unroll
                for (int n = 0; n < BN_TILES; ++n)
                    d_mma_m16n8k16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                        a0, a1, a2, a3, b0[n], b1[n],
                        acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) << 1;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) {
            smem.red[warp][m * 16 + r0][n * 8 + c0]     = acc[m][n][0];
            smem.red[warp][m * 16 + r0][n * 8 + c0 + 1] = acc[m][n][1];
            smem.red[warp][m * 16 + r1][n * 8 + c0]     = acc[m][n][2];
            smem.red[warp][m * 16 + r1][n * 8 + c0 + 1] = acc[m][n][3];
        }
    __syncthreads();

    half* dst = is_w2 ? out2 : out1;
    const int N_out = is_w2 ? N2 : N1;
    const int total = M * BN;
    for (int idx = tid; idx < total; idx += 128) {
        int m = idx / BN, n = idx % BN;
        float v = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
        dst[(size_t)m * N_out + col_base + n] = __float2half(v);
    }
}

template<int M_TILES, bool WITH_HGU>
__global__ __launch_bounds__(128, 3)
void hy4_mlp_gu_silu_decode_kernel(
    const half* __restrict__ x,
    const half* __restrict__ w_gu,
    const half* __restrict__ h_gu,
    half* __restrict__ out_act,
    int M, int K, int I, int h_gu_stride
) {
    constexpr int M_PAD = M_TILES * 16;
    constexpr int BN_TILES = 4;
    constexpr int BN = 32;
    constexpr int GU_N = 16;
    constexpr int BK = 128;

    const int col_base = blockIdx.x * GU_N;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    union SmemUnion {
        struct { half a[2][M_PAD][136]; half w[2][BN][136]; } st;
        float red[4][M_PAD][BN];
    };
    __shared__ SmemUnion smem;

    const int n_tiles = K / BK;
    const int k_warp = warp * 32;
    const int a_row0 = tid >> 4;
    const int a_col0 = (tid & 15) << 3;
    const half* wg_base = w_gu + (size_t)col_base * K;
    const half* wu_base = w_gu + (size_t)(I + col_base) * K;

    auto issue_tile = [&](int t, int s) {
        int k_off = t * BK;
        #pragma unroll
        for (int r = a_row0; r < M_PAD; r += 8) {
            if (r < M) d_cp_async16(&smem.st.a[s][r][a_col0], x + (size_t)r * K + k_off + a_col0);
            else *reinterpret_cast<uint4*>(&smem.st.a[s][r][a_col0]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int r = a_row0; r < GU_N; r += 8) {
            d_cp_async16(&smem.st.w[s][r][a_col0], wg_base + (size_t)r * K + k_off + a_col0);
            d_cp_async16(&smem.st.w[s][GU_N + r][a_col0], wu_base + (size_t)r * K + k_off + a_col0);
        }
        d_cp_async_commit();
    };

    issue_tile(0, 0);

    float acc[M_TILES][BN_TILES][4];
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n)
            acc[m][n][0] = acc[m][n][1] = acc[m][n][2] = acc[m][n][3] = 0.0f;

    for (int t = 0; t < n_tiles; ++t) {
        if (t + 1 < n_tiles) { issue_tile(t + 1, (t + 1) & 1); d_cp_async_wait<1>(); } else { d_cp_async_wait<0>(); }
        __syncthreads();
        int s = t & 1;
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int k_sub = k_warp + kk * 16;
            uint32_t b0[BN_TILES], b1[BN_TILES];
            #pragma unroll
            for (int n = 0; n < BN_TILES; ++n)
                d_ldmatrix_x2(b0[n], b1[n], &smem.st.w[s][n * 8 + (lane & 7)][k_sub + ((lane >> 3) & 1) * 8]);
            #pragma unroll
            for (int m = 0; m < M_TILES; ++m) {
                uint32_t a0, a1, a2, a3;
                d_ldmatrix_x4(a0, a1, a2, a3, &smem.st.a[s][m * 16 + (lane & 15)][k_sub + ((lane >> 4) & 1) * 8]);
                #pragma unroll
                for (int n = 0; n < BN_TILES; ++n)
                    d_mma_m16n8k16(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3],
                        a0, a1, a2, a3, b0[n], b1[n],
                        acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) << 1;
    #pragma unroll
    for (int m = 0; m < M_TILES; ++m)
        #pragma unroll
        for (int n = 0; n < BN_TILES; ++n) {
            smem.red[warp][m * 16 + r0][n * 8 + c0]     = acc[m][n][0];
            smem.red[warp][m * 16 + r0][n * 8 + c0 + 1] = acc[m][n][1];
            smem.red[warp][m * 16 + r1][n * 8 + c0]     = acc[m][n][2];
            smem.red[warp][m * 16 + r1][n * 8 + c0 + 1] = acc[m][n][3];
        }
    __syncthreads();

    const int total = M * GU_N;
    for (int idx = tid; idx < total; idx += 128) {
        int m = idx / GU_N, n = idx % GU_N;
        float g = smem.red[0][m][n] + smem.red[1][m][n] + smem.red[2][m][n] + smem.red[3][m][n];
        float u = smem.red[0][m][GU_N + n] + smem.red[1][m][GU_N + n] + smem.red[2][m][GU_N + n] + smem.red[3][m][GU_N + n];
        if constexpr (WITH_HGU) {
            g += __half2float(h_gu[(size_t)m * h_gu_stride + col_base + n]);
            u += __half2float(h_gu[(size_t)m * h_gu_stride + I + col_base + n]);
        }
        float sg = g / (1.0f + expf(-g));
        out_act[(size_t)m * I + col_base + n] = __float2half(sg * u);
    }
}

void hy4_linear_decode_fp16(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, const int force_bn) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_linear_decode_fp16: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    if (!M) return;
    TORCH_CHECK(M <= 48 && (K % 128 == 0) && (N % 16 == 0) && x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf,
                "hy4_linear_decode_fp16: invalid shape/dtype");
    const bool use_bn16 = (force_bn == 16) || (force_bn == 0 && N <= 4096);
    if (use_bn16) {
        int grid = (N + 15) / 16;
        if (M <= 16)      hy4_linear_decode_kernel<1, 2, 0><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out.data_ptr(), M, K, N);
        else if (M <= 32) hy4_linear_decode_kernel<2, 2, 0><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out.data_ptr(), M, K, N);
        else              hy4_linear_decode_kernel<3, 2, 0><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out.data_ptr(), M, K, N);
    } else {
        int grid = (N + 31) / 32;
        if (M <= 16)      hy4_linear_decode_kernel<1, 4, 0><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out.data_ptr(), M, K, N);
        else if (M <= 32) hy4_linear_decode_kernel<2, 4, 0><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out.data_ptr(), M, K, N);
        else              hy4_linear_decode_kernel<3, 4, 0><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out.data_ptr(), M, K, N);
    }
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_linear_decode_bf16(const at::Tensor& x, const at::Tensor& w, at::Tensor& out_bf16, const int force_bn) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_linear_decode_bf16: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    if (!M) return;
    TORCH_CHECK(M <= 48 && (K % 128 == 0) && (N % 16 == 0) && x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf && out_bf16.scalar_type() == at::kBFloat16,
                "hy4_linear_decode_bf16: invalid shape/dtype");
    const bool use_bn16 = (force_bn == 16) || (force_bn == 0 && N <= 4096);
    if (use_bn16) {
        int grid = (N + 15) / 16;
        if (M <= 16)      hy4_linear_decode_kernel<1, 2, 1><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out_bf16.data_ptr(), M, K, N);
        else if (M <= 32) hy4_linear_decode_kernel<2, 2, 1><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out_bf16.data_ptr(), M, K, N);
        else              hy4_linear_decode_kernel<3, 2, 1><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out_bf16.data_ptr(), M, K, N);
    } else {
        int grid = (N + 31) / 32;
        if (M <= 16)      hy4_linear_decode_kernel<1, 4, 1><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out_bf16.data_ptr(), M, K, N);
        else if (M <= 32) hy4_linear_decode_kernel<2, 4, 1><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out_bf16.data_ptr(), M, K, N);
        else              hy4_linear_decode_kernel<3, 4, 1><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), nullptr, out_bf16.data_ptr(), M, K, N);
    }
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_linear_dual_decode_fp16(const at::Tensor& x, const at::Tensor& w1, const at::Tensor& w2, at::Tensor& out1, at::Tensor& out2) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_linear_dual_decode_fp16: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), K = (int)x.size(1), N1 = (int)w1.size(0), N2 = (int)w2.size(0);
    if (!M) return;
    TORCH_CHECK(M <= 48 && (K % 128 == 0) && (N1 % 32 == 0) && (N2 % 32 == 0), "hy4_linear_dual_decode_fp16: invalid shape");
    int grid = (N1 + N2) / 32;
    if (M <= 16)      hy4_linear_dual_decode_fp16_kernel<1><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w1.data_ptr(), (const half*)w2.data_ptr(), (half*)out1.data_ptr(), (half*)out2.data_ptr(), M, K, N1, N2);
    else if (M <= 32) hy4_linear_dual_decode_fp16_kernel<2><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w1.data_ptr(), (const half*)w2.data_ptr(), (half*)out1.data_ptr(), (half*)out2.data_ptr(), M, K, N1, N2);
    else              hy4_linear_dual_decode_fp16_kernel<3><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w1.data_ptr(), (const half*)w2.data_ptr(), (half*)out1.data_ptr(), (half*)out2.data_ptr(), M, K, N1, N2);
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_mlp_gu_silu_decode_fp16(const at::Tensor& x, const at::Tensor& w_gu, at::Tensor& out_act) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_mlp_gu_silu_decode_fp16: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), K = (int)x.size(1), I = (int)w_gu.size(0) / 2;
    if (!M) return;
    TORCH_CHECK(M <= 48 && (K % 128 == 0) && (I % 16 == 0), "hy4_mlp_gu_silu_decode_fp16: invalid shape");
    int grid = I / 16;
    if (M <= 16)      hy4_mlp_gu_silu_decode_kernel<1, false><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w_gu.data_ptr(), nullptr, (half*)out_act.data_ptr(), M, K, I, 0);
    else if (M <= 32) hy4_mlp_gu_silu_decode_kernel<2, false><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w_gu.data_ptr(), nullptr, (half*)out_act.data_ptr(), M, K, I, 0);
    else              hy4_mlp_gu_silu_decode_kernel<3, false><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w_gu.data_ptr(), nullptr, (half*)out_act.data_ptr(), M, K, I, 0);
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_dfly_corr_act_decode_fp16(const at::Tensor& e_norm, const at::Tensor& w_corr_e_gu, const at::Tensor& h_gu, at::Tensor& out_act) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_dfly_corr_act_decode_fp16: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(e_norm.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)e_norm.size(0), K = (int)e_norm.size(1), I = (int)w_corr_e_gu.size(0) / 2;
    if (!M) return;
    TORCH_CHECK(M <= 48 && (K % 128 == 0) && (I % 16 == 0), "hy4_dfly_corr_act_decode_fp16: invalid shape");
    const int h_stride = (int)h_gu.stride(0);
    int grid = I / 16;
    if (M <= 16)      hy4_mlp_gu_silu_decode_kernel<1, true><<<grid, 128, 0, stream>>>((const half*)e_norm.data_ptr(), (const half*)w_corr_e_gu.data_ptr(), (const half*)h_gu.data_ptr(), (half*)out_act.data_ptr(), M, K, I, h_stride);
    else if (M <= 32) hy4_mlp_gu_silu_decode_kernel<2, true><<<grid, 128, 0, stream>>>((const half*)e_norm.data_ptr(), (const half*)w_corr_e_gu.data_ptr(), (const half*)h_gu.data_ptr(), (half*)out_act.data_ptr(), M, K, I, h_stride);
    else              hy4_mlp_gu_silu_decode_kernel<3, true><<<grid, 128, 0, stream>>>((const half*)e_norm.data_ptr(), (const half*)w_corr_e_gu.data_ptr(), (const half*)h_gu.data_ptr(), (half*)out_act.data_ptr(), M, K, I, h_stride);
    cuda_check(cudaPeekAtLastError());
#endif
}

void hy4_linear_add_f32_decode(const at::Tensor& x, const at::Tensor& w, const at::Tensor& residual_fp16, at::Tensor& out_f32) {
#if defined(USE_ROCM)
    TORCH_CHECK(false, "hy4_linear_add_f32_decode: CUDA only");
#else
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)w.size(0);
    if (!M) return;
    TORCH_CHECK(M <= 48 && (K % 128 == 0) && (N % 16 == 0) && residual_fp16.scalar_type() == at::kHalf && out_f32.scalar_type() == at::kFloat,
                "hy4_linear_add_f32_decode: invalid shape/dtype");
    int grid = (N + 15) / 16;
    if (M <= 16)      hy4_linear_decode_kernel<1, 2, 2><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), (const half*)residual_fp16.data_ptr(), out_f32.data_ptr(), M, K, N);
    else if (M <= 32) hy4_linear_decode_kernel<2, 2, 2><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), (const half*)residual_fp16.data_ptr(), out_f32.data_ptr(), M, K, N);
    else              hy4_linear_decode_kernel<3, 2, 2><<<grid, 128, 0, stream>>>((const half*)x.data_ptr(), (const half*)w.data_ptr(), (const half*)residual_fp16.data_ptr(), out_f32.data_ptr(), M, K, N);
    cuda_check(cudaPeekAtLastError());
#endif
}
