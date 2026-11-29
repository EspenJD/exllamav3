#if !defined(USE_ROCM)

#include "p2p_all_reduce.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include "../util.h"
#include "../util.cuh"

namespace {

constexpr int P2P_DECODE_CTAS = 16;
constexpr int P2P_DECODE_SLOTS = 4;
constexpr size_t P2P_DMA_SHARD_BYTES = P2P_DMA_MAX_BYTES / 2;   // 16 MB per half
constexpr int P2P_MAX_PIECES = 8;
constexpr int P2P_FLAG_SLOTS = 32;                              // 0..7 RS, 8..15 AG, 16 abort
constexpr size_t P2P_FLAG_STRIDE = 128;                         // 128 B cache-line stride
constexpr size_t P2P_FLAGS_BYTES = P2P_FLAG_SLOTS * P2P_FLAG_STRIDE; // 4096 B
constexpr size_t P2P_DECODE_OFFSET = P2P_FLAGS_BYTES;           // 4096 B
constexpr size_t P2P_DMA_RS_OFFSET = P2P_DECODE_OFFSET + P2P_DECODE_SLOTS * P2P_DECODE_SLOT_BYTES;
constexpr size_t P2P_DMA_AG_OFFSET = P2P_DMA_RS_OFFSET + P2P_DMA_SHARD_BYTES;
constexpr size_t P2P_SLAB_BYTES = P2P_DMA_AG_OFFSET + P2P_DMA_SHARD_BYTES;
constexpr int P2P_ABORT_SLOT = 16;

constexpr float P2P_FP16_MAX = 65504.0f;

struct P2PContext {
    int local_dev = -1;
    int peer_dev = -1;
    int rank = 0;
    uint64_t timeout_ns = 120000000000ull;
    bool attached = false;

    uint8_t* local_slab = nullptr;
    uint8_t* peer_slab = nullptr;
    uint8_t* local_h_buf = nullptr;     // 32 MB local staging for prefill f32->f16
    uint32_t* cta_seq = nullptr;        // [P2P_DECODE_CTAS]
    uint32_t* dma_send_seq = nullptr;   // [16]: 0..7 RS, 8..15 AG
    uint32_t* dma_wait_seq = nullptr;   // [16]: 0..7 RS, 8..15 AG
    uint32_t* host_abort_host = nullptr;
    uint32_t* host_abort_dev = nullptr;

    cudaStream_t copy_stream = nullptr;
    cudaStream_t flag_stream = nullptr;
    cudaEvent_t ev_input_ready = nullptr;
    cudaEvent_t ev_rs_copied[P2P_MAX_PIECES] = {};
    cudaEvent_t ev_rs_added[P2P_MAX_PIECES] = {};
    cudaEvent_t ev_ag_copied[P2P_MAX_PIECES] = {};

    inline uint32_t* local_flag(int slot) const {
        return reinterpret_cast<uint32_t*>(local_slab + static_cast<size_t>(slot) * P2P_FLAG_STRIDE);
    }
    inline uint32_t* peer_flag(int slot) const {
        return reinterpret_cast<uint32_t*>(peer_slab + static_cast<size_t>(slot) * P2P_FLAG_STRIDE);
    }
    inline uint8_t* local_decode_base() const { return local_slab + P2P_DECODE_OFFSET; }
    inline uint8_t* peer_decode_base() const { return peer_slab + P2P_DECODE_OFFSET; }
    inline uint8_t* local_dma_rs() const { return local_slab + P2P_DMA_RS_OFFSET; }
    inline uint8_t* peer_dma_rs() const { return peer_slab + P2P_DMA_RS_OFFSET; }
    inline uint8_t* local_dma_ag() const { return local_slab + P2P_DMA_AG_OFFSET; }
    inline uint8_t* peer_dma_ag() const { return peer_slab + P2P_DMA_AG_OFFSET; }
};

__device__ __forceinline__ uint64_t p2p_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void st_relaxed_sys_v4_u32(void* ptr, const uint4& v) {
    asm volatile(
        "st.relaxed.sys.global.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4_u32(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void fence_sc_sys() {
    asm volatile("fence.sc.sys;" ::: "memory");
}

// Encode FP16 +0.0 (0x0000) -> -0.0 (0x8000) per 16-bit lane so every valid uint32 is non-zero
__device__ __forceinline__ uint32_t encode_nonzero_h2(uint32_t x) {
    uint32_t lo = (x & 0x0000FFFFu) ? 0u : 0x00008000u;
    uint32_t hi = (x & 0xFFFF0000u) ? 0u : 0x80000000u;
    return x | lo | hi;
}

// Canonicalize FP16 -0.0 (0x8000) -> +0.0 (0x0000) per 16-bit lane so both ranks produce
// 100% bit-identical results even when one rank had -0.0 and the other +0.0
__device__ __forceinline__ uint32_t clear_neg_zero_h2(uint32_t x) {
    uint32_t lo = ((x & 0x0000FFFFu) == 0x00008000u) ? 0x00008000u : 0u;
    uint32_t hi = ((x & 0xFFFF0000u) == 0x80000000u) ? 0x80000000u : 0u;
    return x ^ lo ^ hi;
}

__device__ __forceinline__ uint32_t add_h2_sym(uint32_t a_bits, uint32_t b_bits) {
    half2 ha = *reinterpret_cast<const half2*>(&a_bits);
    half2 hb = *reinterpret_cast<const half2*>(&b_bits);
    half2 hs = __hadd2(ha, hb);
    uint32_t s_bits = *reinterpret_cast<const uint32_t*>(&hs);
    return clear_neg_zero_h2(s_bits);
}

__device__ __forceinline__ float clamp_fp16_val(float v) {
    if (isnan(v)) return v;
    return fminf(fmaxf(v, -P2P_FP16_MAX), P2P_FP16_MAX);
}

__device__ __forceinline__ uint4 pack_f32x8_to_h2x4(const float4& a, const float4& b) {
    half2 h0 = __halves2half2(__float2half_rn(clamp_fp16_val(a.x)), __float2half_rn(clamp_fp16_val(a.y)));
    half2 h1 = __halves2half2(__float2half_rn(clamp_fp16_val(a.z)), __float2half_rn(clamp_fp16_val(a.w)));
    half2 h2 = __halves2half2(__float2half_rn(clamp_fp16_val(b.x)), __float2half_rn(clamp_fp16_val(b.y)));
    half2 h3 = __halves2half2(__float2half_rn(clamp_fp16_val(b.z)), __float2half_rn(clamp_fp16_val(b.w)));
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    return out;
}

__device__ __forceinline__ void unpack_h2x4_to_f32x8(const uint4& v, float4& a, float4& b) {
    half2 h0 = *reinterpret_cast<const half2*>(&v.x);
    half2 h1 = *reinterpret_cast<const half2*>(&v.y);
    half2 h2 = *reinterpret_cast<const half2*>(&v.z);
    half2 h3 = *reinterpret_cast<const half2*>(&v.w);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    float2 f2 = __half22float2(h2);
    float2 f3 = __half22float2(h3);
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ void p2p_signal_timeout(
    uint32_t* local_abort,
    uint32_t* peer_abort,
    uint32_t* host_abort_dev,
    int rank,
    int local_dev,
    int peer_dev,
    const char* where
) {
    if (atomicExch(local_abort, 1u) == 0u) {
        st_relaxed_sys_u32(peer_abort, 1u);
        st_relaxed_sys_u32(host_abort_dev, 1u);
        fence_sc_sys();
        printf(" ## P2P all-reduce timeout in %s (rank %d, dev %d -> peer %d)\n",
               where, rank, local_dev, peer_dev);
    } else {
        st_relaxed_sys_u32(host_abort_dev, 1u);
        fence_sc_sys();
    }
}

__device__ __forceinline__ uint4 p2p_wait_payload_v4(
    const uint4* local_rx_ptr,
    uint64_t deadline,
    uint32_t* local_abort,
    uint32_t* peer_abort,
    uint32_t* host_abort_dev,
    int rank,
    int local_dev,
    int peer_dev,
    const char* where,
    bool& timed_out
) {
    if (ld_acquire_sys_u32(local_abort) != 0u) {
        p2p_signal_timeout(local_abort, peer_abort, host_abort_dev, rank, local_dev, peer_dev, where);
        timed_out = true;
        return make_uint4(0u, 0u, 0u, 0u);
    }
    uint32_t spins = 0;
    while (true) {
        uint4 peer = ld_relaxed_sys_v4_u32(local_rx_ptr);
        if (peer.x != 0u && peer.y != 0u && peer.z != 0u && peer.w != 0u) {
            timed_out = false;
            return peer;
        }
        if ((++spins & 255u) == 0u) {
            if (ld_acquire_sys_u32(local_abort) != 0u || p2p_globaltimer_ns() >= deadline) {
                p2p_signal_timeout(local_abort, peer_abort, host_abort_dev, rank, local_dev, peer_dev, where);
                timed_out = true;
                return make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

__device__ __forceinline__ float p2p_reduce_sum_dyn(float sum, int warp_id, int lane_id) {
    __shared__ float sums[32];
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    int num_warps = blockDim.x >> 5;
    if (num_warps == 1) return sum;
    if (lane_id == 0) sums[warp_id] = sum;
    __syncthreads();
    sum = (lane_id < num_warps) ? sums[lane_id] : 0.0f;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    }
    return sum;
}

template <typename weight_t>
__device__ __forceinline__ float4 load_weight4(const weight_t* w, int idx4) {
    if constexpr (std::is_same_v<weight_t, half>) {
        half4 h4 = reinterpret_cast<const half4*>(w)[idx4];
        float2 f0 = __half22float2(h4.x);
        float2 f1 = __half22float2(h4.y);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else if constexpr (std::is_same_v<weight_t, __nv_bfloat16>) {
        bfloat164 b4 = reinterpret_cast<const bfloat164*>(w)[idx4];
        float2 f0 = __bfloat1622float2(b4.x);
        float2 f1 = __bfloat1622float2(b4.y);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        return reinterpret_cast<const float4*>(w)[idx4];
    }
}

// ============================================================================
// Decode One-Shot Kernels (fixed P2P_DECODE_CTAS = 16 CTAs, 4-slot ring)
// ============================================================================

// Unfused one-shot: either FP16 in-place (in_f32 == nullptr, out_f32 == nullptr)
// or FP32 -> clamp+f16 -> P2P sum -> FP32 (in_f32 != nullptr, out_f32 != nullptr)
template <bool F32_IO>
__global__ __launch_bounds__(256)
void p2p_oneshot_kernel(
    const float* __restrict__ in_f32,
    float* __restrict__ out_f32,
    half* __restrict__ io_f16,
    uint8_t* __restrict__ local_decode_base,
    uint8_t* __restrict__ peer_decode_base,
    uint32_t* __restrict__ cta_seq,
    uint32_t* __restrict__ local_abort,
    uint32_t* __restrict__ peer_abort,
    uint32_t* __restrict__ host_abort_dev,
    int n_vec,
    bool contrib,
    uint64_t timeout_ns,
    int rank,
    int local_dev,
    int peer_dev
) {
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0) {
        s_aborted = ld_acquire_sys_u32(local_abort);
        if (s_aborted != 0u) {
            st_relaxed_sys_u32(host_abort_dev, 1u);
            fence_sc_sys();
        }
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    const uint32_t seq = cta_seq[blockIdx.x];
    const uint32_t slot = seq & (P2P_DECODE_SLOTS - 1);
    uint4* local_rx = reinterpret_cast<uint4*>(local_decode_base + static_cast<size_t>(slot) * P2P_DECODE_SLOT_BYTES);
    uint4* peer_rx = reinterpret_cast<uint4*>(peer_decode_base + static_cast<size_t>(slot) * P2P_DECODE_SLOT_BYTES);

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = P2P_DECODE_CTAS * blockDim.x;
    const uint64_t deadline = p2p_globaltimer_ns() + timeout_ns;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    // Push phase: send all owned 16-byte words to peer first for maximum PCIe pipelining
    for (int idx = tid; idx < n_vec; idx += stride) {
        uint4 local_u4 = zero_u4;
        if (contrib) {
            if constexpr (F32_IO) {
                const float4* src4 = reinterpret_cast<const float4*>(in_f32);
                local_u4 = pack_f32x8_to_h2x4(src4[2 * idx], src4[2 * idx + 1]);
            } else {
                local_u4 = reinterpret_cast<const uint4*>(io_f16)[idx];
            }
        }
        uint4 send_u4 = make_uint4(
            encode_nonzero_h2(local_u4.x),
            encode_nonzero_h2(local_u4.y),
            encode_nonzero_h2(local_u4.z),
            encode_nonzero_h2(local_u4.w)
        );
        st_relaxed_sys_v4_u32(peer_rx + idx, send_u4);
    }

    // Receive, sum, store, and clear local_rx slot
    for (int idx = tid; idx < n_vec; idx += stride) {
        uint4 local_u4 = zero_u4;
        if (contrib) {
            if constexpr (F32_IO) {
                const float4* src4 = reinterpret_cast<const float4*>(in_f32);
                local_u4 = pack_f32x8_to_h2x4(src4[2 * idx], src4[2 * idx + 1]);
            } else {
                local_u4 = reinterpret_cast<const uint4*>(io_f16)[idx];
            }
        }
        bool timed_out = false;
        uint4 peer_u4 = p2p_wait_payload_v4(
            local_rx + idx, deadline, local_abort, peer_abort, host_abort_dev,
            rank, local_dev, peer_dev, "oneshot", timed_out
        );
        if (timed_out) break;
        st_relaxed_sys_v4_u32(local_rx + idx, zero_u4);

        uint4 sum_u4 = make_uint4(
            add_h2_sym(local_u4.x, peer_u4.x),
            add_h2_sym(local_u4.y, peer_u4.y),
            add_h2_sym(local_u4.z, peer_u4.z),
            add_h2_sym(local_u4.w, peer_u4.w)
        );
        if constexpr (F32_IO) {
            float4 f0, f1;
            unpack_h2x4_to_f32x8(sum_u4, f0, f1);
            float4* dst4 = reinterpret_cast<float4*>(out_f32);
            dst4[2 * idx] = f0;
            dst4[2 * idx + 1] = f1;
        } else {
            reinterpret_cast<uint4*>(io_f16)[idx] = sum_u4;
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        fence_sc_sys();
        if (ld_acquire_sys_u32(local_abort) == 0u) {
            cta_seq[blockIdx.x] = seq + 1u;
        }
    }
}

// Fused decode one-shot: FP32 -> clamp+f16 -> P2P sum -> FP32 RMSNorm -> FP32
// 1 CTA per row (loops by stride P2P_DECODE_CTAS when rows > 16).
// Uses blockDim.x = CEIL_DIVIDE(D / 4, 32) * 32 (768 for D=3072) and a 12 KB SMEM handoff
// so the RMSNorm reduction tree (24 warps x 1 float4/thread) is 100% BIT-EXACT to norm.cu!
template <typename weight_t>
__global__ __launch_bounds__(1024)
void p2p_oneshot_rmsnorm_kernel(
    const float* __restrict__ in_f32,
    const weight_t* __restrict__ weight,
    float* __restrict__ out_f32,
    uint8_t* __restrict__ local_decode_base,
    uint8_t* __restrict__ peer_decode_base,
    uint32_t* __restrict__ cta_seq,
    uint32_t* __restrict__ local_abort,
    uint32_t* __restrict__ peer_abort,
    uint32_t* __restrict__ host_abort_dev,
    int rows,
    int dim,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool contrib,
    uint64_t timeout_ns,
    int rank,
    int local_dev,
    int peer_dev
) {
    extern __shared__ float4 s_row4[];
    __shared__ uint32_t s_aborted;
    if (threadIdx.x == 0) {
        s_aborted = ld_acquire_sys_u32(local_abort);
        if (s_aborted != 0u) {
            st_relaxed_sys_u32(host_abort_dev, 1u);
            fence_sc_sys();
        }
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    const uint32_t seq = cta_seq[blockIdx.x];
    const uint32_t slot = seq & (P2P_DECODE_SLOTS - 1);
    uint4* local_rx = reinterpret_cast<uint4*>(local_decode_base + static_cast<size_t>(slot) * P2P_DECODE_SLOT_BYTES);
    uint4* peer_rx = reinterpret_cast<uint4*>(peer_decode_base + static_cast<size_t>(slot) * P2P_DECODE_SLOT_BYTES);

    const int t = threadIdx.x;
    const int warp_id = t >> 5;
    const int lane_id = t & 31;
    const int columns = dim >> 2;    // D / 4 (768 for D=3072)
    const int n_vec_row = dim >> 3;  // D / 8 (384 for D=3072)
    const bool active_col = t < columns;
    const bool active_vec = t < n_vec_row;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint64_t deadline = p2p_globaltimer_ns() + timeout_ns;

    // Preload weights once into registers if this CTA handles >= 1 row
    float4 w4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (blockIdx.x < rows && active_col) {
        w4 = load_weight4<weight_t>(weight, t);
        if (constant_bias != 0.0f) {
            w4.x += constant_bias; w4.y += constant_bias; w4.z += constant_bias; w4.w += constant_bias;
        }
    }

    for (int r = blockIdx.x; r < rows; r += P2P_DECODE_CTAS) {
        const size_t row_vec_off = static_cast<size_t>(r) * n_vec_row;
        const float4* src4 = reinterpret_cast<const float4*>(in_f32 + static_cast<size_t>(r) * dim);
        float4* dst4 = reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(r) * dim);

        if (active_vec) {
            uint4 local_u4 = contrib ? pack_f32x8_to_h2x4(src4[2 * t], src4[2 * t + 1]) : zero_u4;
            uint4 send_u4 = make_uint4(
                encode_nonzero_h2(local_u4.x),
                encode_nonzero_h2(local_u4.y),
                encode_nonzero_h2(local_u4.z),
                encode_nonzero_h2(local_u4.w)
            );
            st_relaxed_sys_v4_u32(peer_rx + row_vec_off + t, send_u4);

            bool timed_out = false;
            uint4 peer_u4 = p2p_wait_payload_v4(
                local_rx + row_vec_off + t, deadline, local_abort, peer_abort, host_abort_dev,
                rank, local_dev, peer_dev, "oneshot_rmsnorm", timed_out
            );
            if (!timed_out) {
                st_relaxed_sys_v4_u32(local_rx + row_vec_off + t, zero_u4);

                uint4 sum_u4 = make_uint4(
                    add_h2_sym(local_u4.x, peer_u4.x),
                    add_h2_sym(local_u4.y, peer_u4.y),
                    add_h2_sym(local_u4.z, peer_u4.z),
                    add_h2_sym(local_u4.w, peer_u4.w)
                );
                float4 f0, f1;
                unpack_h2x4_to_f32x8(sum_u4, f0, f1);
                s_row4[2 * t] = f0;
                s_row4[2 * t + 1] = f1;
            }
        }
        __syncthreads();
        if (t == 0) {
            s_aborted = ld_acquire_sys_u32(local_abort);
        }
        __syncthreads();
        if (s_aborted != 0u) return;

        float4 x4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float lsum = 0.0f;
        if (active_col) {
            x4 = s_row4[t];
            lsum = fma(x4.x, x4.x, lsum);
            lsum = fma(x4.y, x4.y, lsum);
            lsum = fma(x4.z, x4.z, lsum);
            lsum = fma(x4.w, x4.w, lsum);
        }

        float total_sq = p2p_reduce_sum_dyn(lsum, warp_id, lane_id);
        float rmf = rsqrtf(total_sq / static_cast<float>(dim) + epsilon) * constant_scale;

        if (active_col) {
            x4.x = x4.x * w4.x * rmf;
            x4.y = x4.y * w4.y * rmf;
            x4.z = x4.z * w4.z * rmf;
            x4.w = x4.w * w4.w * rmf;
            dst4[t] = x4;
        }
        if (r + P2P_DECODE_CTAS < rows) {
            __syncthreads();
        }
    }

    __syncthreads();
    if (t == 0) {
        fence_sc_sys();
        if (ld_acquire_sys_u32(local_abort) == 0u) {
            cta_seq[blockIdx.x] = seq + 1u;
        }
    }
}

// ============================================================================
// Prefill Copy-Engine P2P DMA Kernels
// ============================================================================

__global__ __launch_bounds__(1)
void dma_publish_flag_kernel(
    uint32_t* peer_flag,
    uint32_t* local_counter,
    const uint32_t* local_abort
) {
    if (ld_acquire_sys_u32(local_abort) != 0u) return;
    uint32_t val = (*local_counter) + 1u;
    *local_counter = val;
    fence_sc_sys();
    st_relaxed_sys_u32(peer_flag, val);
}

__global__ __launch_bounds__(1)
void dma_wait_flag_kernel(
    const uint32_t* local_flag,
    uint32_t* local_counter,
    uint32_t* local_abort,
    uint32_t* peer_abort,
    uint32_t* host_abort_dev,
    uint64_t timeout_ns,
    int rank,
    int local_dev,
    int peer_dev
) {
    if (ld_acquire_sys_u32(local_abort) != 0u) {
        p2p_signal_timeout(local_abort, peer_abort, host_abort_dev, rank, local_dev, peer_dev, "dma_wait_flag");
        return;
    }
    uint32_t expected = (*local_counter) + 1u;
    *local_counter = expected;
    uint64_t deadline = p2p_globaltimer_ns() + timeout_ns;
    uint32_t spins = 0;
    while (true) {
        uint32_t observed = ld_acquire_sys_u32(local_flag);
        if (static_cast<int32_t>(observed - expected) >= 0) {
            return;
        }
        if ((++spins & 255u) == 0u) {
            if (ld_acquire_sys_u32(local_abort) != 0u || p2p_globaltimer_ns() >= deadline) {
                p2p_signal_timeout(local_abort, peer_abort, host_abort_dev, rank, local_dev, peer_dev, "dma_wait_flag");
                return;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void dma_clamp_f32_to_f16_kernel(
    const float* __restrict__ src_f32,
    half* __restrict__ dst_f16,
    int n_vec,
    bool contrib
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float4* src4 = reinterpret_cast<const float4*>(src_f32);
    uint4* dst_v4 = reinterpret_cast<uint4*>(dst_f16);
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < n_vec; idx += stride) {
        dst_v4[idx] = contrib ? pack_f32x8_to_h2x4(src4[2 * idx], src4[2 * idx + 1]) : zero_u4;
    }
}

template <bool WRITE_F32>
__global__ __launch_bounds__(256)
void dma_add_f16_kernel(
    half* __restrict__ own_f16,
    const half* __restrict__ peer_rx_f16,
    float* __restrict__ out_f32,
    int n_vec
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    uint4* own_v4 = reinterpret_cast<uint4*>(own_f16);
    const uint4* rx_v4 = reinterpret_cast<const uint4*>(peer_rx_f16);
    float4* dst4 = reinterpret_cast<float4*>(out_f32);
    for (int idx = tid; idx < n_vec; idx += stride) {
        uint4 a = own_v4[idx];
        uint4 b = rx_v4[idx];
        uint4 s = make_uint4(
            add_h2_sym(a.x, b.x),
            add_h2_sym(a.y, b.y),
            add_h2_sym(a.z, b.z),
            add_h2_sym(a.w, b.w)
        );
        own_v4[idx] = s;
        if constexpr (WRITE_F32) {
            float4 f0, f1;
            unpack_h2x4_to_f32x8(s, f0, f1);
            dst4[2 * idx] = f0;
            dst4[2 * idx + 1] = f1;
        }
    }
}

template <bool WRITE_F32>
__global__ __launch_bounds__(256)
void dma_unpack_ag_kernel(
    const half* __restrict__ ag_rx_f16,
    half* __restrict__ dst_f16,
    float* __restrict__ dst_f32,
    int n_vec
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const uint4* src_v4 = reinterpret_cast<const uint4*>(ag_rx_f16);
    uint4* dst_v4 = reinterpret_cast<uint4*>(dst_f16);
    float4* dst4 = reinterpret_cast<float4*>(dst_f32);
    for (int idx = tid; idx < n_vec; idx += stride) {
        uint4 v = src_v4[idx];
        if constexpr (WRITE_F32) {
            float4 f0, f1;
            unpack_h2x4_to_f32x8(v, f0, f1);
            dst4[2 * idx] = f0;
            dst4[2 * idx + 1] = f1;
        } else {
            dst_v4[idx] = v;
        }
    }
}

int choose_dma_pieces(size_t half_elems, int requested) {
    int p = requested;
    if (p <= 0) {
        size_t half_bytes = half_elems * sizeof(half);
        if (half_bytes >= (8u << 20)) p = 4;
        else if (half_bytes >= (2u << 20)) p = 2;
        else p = 1;
    }
    if (p > P2P_MAX_PIECES) p = P2P_MAX_PIECES;
    while (p > 1 && (half_elems % (static_cast<size_t>(p) * 8u)) != 0u) {
        p >>= 1;
    }
    return p < 1 ? 1 : p;
}

void run_dma_all_reduce(
    P2PContext* ctx,
    const float* in_f32,
    float* out_f32,
    half* io_f16,
    size_t numel,
    bool contrib,
    int dma_pieces,
    cudaStream_t main_stream
) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    TORCH_CHECK(
        cudaStreamIsCapturing(main_stream, &cap_status) == cudaSuccess &&
        cap_status == cudaStreamCaptureStatusNone,
        "p2p DMA all-reduce is not CUDA-graph capturable"
    );

    const bool f32_io = (in_f32 != nullptr);
    const size_t half_elems = numel / 2;
    const int P = choose_dma_pieces(half_elems, dma_pieces);
    const size_t piece_elems = half_elems / static_cast<size_t>(P);
    const size_t piece_bytes = piece_elems * sizeof(half);
    const int piece_n_vec = static_cast<int>(piece_elems / 8u);
    const int full_n_vec = static_cast<int>(numel / 8u);

    half* work_f16 = f32_io ? reinterpret_cast<half*>(ctx->local_h_buf) : io_f16;
    if (f32_io) {
        int blocks = MIN(128, CEIL_DIVIDE(full_n_vec, 256));
        dma_clamp_f32_to_f16_kernel<<<blocks, 256, 0, main_stream>>>(
            in_f32, work_f16, full_n_vec, contrib
        );
    } else if (!contrib) {
        cudaMemsetAsync(work_f16, 0, numel * sizeof(half), main_stream);
    }

    // Rank 0 owns [0, half_elems), sends [half_elems, numel).
    // Rank 1 owns [half_elems, numel), sends [0, half_elems).
    const size_t own_off = (ctx->rank == 0) ? 0u : half_elems;
    const size_t peer_off = (ctx->rank == 0) ? half_elems : 0u;
    half* own_h = work_f16 + own_off;
    half* peer_h = work_f16 + peer_off;
    float* own_f32 = f32_io ? (out_f32 + own_off) : nullptr;
    float* peer_f32 = f32_io ? (out_f32 + peer_off) : nullptr;

    half* local_rs = reinterpret_cast<half*>(ctx->local_dma_rs());
    half* peer_rs = reinterpret_cast<half*>(ctx->peer_dma_rs());
    half* local_ag = reinterpret_cast<half*>(ctx->local_dma_ag());
    half* peer_ag = reinterpret_cast<half*>(ctx->peer_dma_ag());

    uint32_t* local_abort = ctx->local_flag(P2P_ABORT_SLOT);
    uint32_t* peer_abort = ctx->peer_flag(P2P_ABORT_SLOT);

    cudaEventRecord(ctx->ev_input_ready, main_stream);
    cudaStreamWaitEvent(ctx->copy_stream, ctx->ev_input_ready, 0);
    cudaStreamWaitEvent(ctx->flag_stream, ctx->ev_input_ready, 0);

    // Phase 1: Reduce-Scatter CE copies + flag publishes (back-to-back on copy_stream)
    for (int p = 0; p < P; ++p) {
        cudaMemcpyAsync(
            peer_rs + p * piece_elems,
            peer_h + p * piece_elems,
            piece_bytes,
            cudaMemcpyDeviceToDevice,
            ctx->copy_stream
        );
        cudaEventRecord(ctx->ev_rs_copied[p], ctx->copy_stream);
        cudaStreamWaitEvent(ctx->flag_stream, ctx->ev_rs_copied[p], 0);
        dma_publish_flag_kernel<<<1, 1, 0, ctx->flag_stream>>>(
            ctx->peer_flag(p), ctx->dma_send_seq + p, local_abort
        );
    }

    // Phase 2: Wait RS flag, reduce own half piece, immediately launch AG CE copy + flag
    const int add_blocks = MIN(128, CEIL_DIVIDE(piece_n_vec, 256));
    for (int p = 0; p < P; ++p) {
        dma_wait_flag_kernel<<<1, 1, 0, main_stream>>>(
            ctx->local_flag(p), ctx->dma_wait_seq + p,
            local_abort, peer_abort, ctx->host_abort_dev, ctx->timeout_ns,
            ctx->rank, ctx->local_dev, ctx->peer_dev
        );
        if (f32_io) {
            dma_add_f16_kernel<true><<<add_blocks, 256, 0, main_stream>>>(
                own_h + p * piece_elems,
                local_rs + p * piece_elems,
                own_f32 + p * piece_elems,
                piece_n_vec
            );
        } else {
            dma_add_f16_kernel<false><<<add_blocks, 256, 0, main_stream>>>(
                own_h + p * piece_elems,
                local_rs + p * piece_elems,
                nullptr,
                piece_n_vec
            );
        }
        cudaEventRecord(ctx->ev_rs_added[p], main_stream);
        cudaStreamWaitEvent(ctx->copy_stream, ctx->ev_rs_added[p], 0);
        cudaMemcpyAsync(
            peer_ag + p * piece_elems,
            own_h + p * piece_elems,
            piece_bytes,
            cudaMemcpyDeviceToDevice,
            ctx->copy_stream
        );
        cudaEventRecord(ctx->ev_ag_copied[p], ctx->copy_stream);
        cudaStreamWaitEvent(ctx->flag_stream, ctx->ev_ag_copied[p], 0);
        dma_publish_flag_kernel<<<1, 1, 0, ctx->flag_stream>>>(
            ctx->peer_flag(8 + p), ctx->dma_send_seq + 8 + p, local_abort
        );
    }

    // Phase 3: Wait AG flag and unpack peer half into output
    for (int p = 0; p < P; ++p) {
        dma_wait_flag_kernel<<<1, 1, 0, main_stream>>>(
            ctx->local_flag(8 + p), ctx->dma_wait_seq + 8 + p,
            local_abort, peer_abort, ctx->host_abort_dev, ctx->timeout_ns,
            ctx->rank, ctx->local_dev, ctx->peer_dev
        );
        if (f32_io) {
            dma_unpack_ag_kernel<true><<<add_blocks, 256, 0, main_stream>>>(
                local_ag + p * piece_elems,
                nullptr,
                peer_f32 + p * piece_elems,
                piece_n_vec
            );
        } else {
            dma_unpack_ag_kernel<false><<<add_blocks, 256, 0, main_stream>>>(
                local_ag + p * piece_elems,
                peer_h + p * piece_elems,
                nullptr,
                piece_n_vec
            );
        }
    }

    // Ensure all local CE reads from work_f16 finished before caller / next call reuses it
    cudaStreamWaitEvent(main_stream, ctx->ev_ag_copied[P - 1], 0);
}

void cleanup_ctx(P2PContext* ctx) {
    if (!ctx) return;
    c10::cuda::CUDAGuard guard(ctx->local_dev);
    cudaDeviceSynchronize();
    if (ctx->peer_slab) {
        cudaIpcCloseMemHandle(ctx->peer_slab);
        ctx->peer_slab = nullptr;
    }
    if (ctx->ev_input_ready) cudaEventDestroy(ctx->ev_input_ready);
    for (int i = 0; i < P2P_MAX_PIECES; ++i) {
        if (ctx->ev_rs_copied[i]) cudaEventDestroy(ctx->ev_rs_copied[i]);
        if (ctx->ev_rs_added[i]) cudaEventDestroy(ctx->ev_rs_added[i]);
        if (ctx->ev_ag_copied[i]) cudaEventDestroy(ctx->ev_ag_copied[i]);
    }
    if (ctx->copy_stream) cudaStreamDestroy(ctx->copy_stream);
    if (ctx->flag_stream) cudaStreamDestroy(ctx->flag_stream);
    if (ctx->local_slab) cudaFree(ctx->local_slab);
    if (ctx->local_h_buf) cudaFree(ctx->local_h_buf);
    if (ctx->cta_seq) cudaFree(ctx->cta_seq);
    if (ctx->dma_send_seq) cudaFree(ctx->dma_send_seq);
    if (ctx->dma_wait_seq) cudaFree(ctx->dma_wait_seq);
    if (ctx->host_abort_host) {
        cudaFreeHost(ctx->host_abort_host);
        ctx->host_abort_host = nullptr;
        ctx->host_abort_dev = nullptr;
    }
    delete ctx;
}

}  // namespace

std::tuple<uintptr_t, pybind11::bytes> p2p_init(
    int local_dev,
    int peer_dev,
    int rank,
    double timeout_s
) {
    if (local_dev == peer_dev || local_dev < 0 || peer_dev < 0 || (rank != 0 && rank != 1)) {
        return {0, pybind11::bytes("")};
    }
    c10::cuda::CUDAGuard guard(local_dev);

    int can_access = 0;
    if (cudaDeviceCanAccessPeer(&can_access, local_dev, peer_dev) != cudaSuccess || !can_access) {
        cudaGetLastError();
        return {0, pybind11::bytes("")};
    }
    cudaError_t perr = cudaDeviceEnablePeerAccess(peer_dev, 0);
    if (perr != cudaSuccess && perr != cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return {0, pybind11::bytes("")};
    }
    if (perr == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
    }

    auto* ctx = new P2PContext();
    ctx->local_dev = local_dev;
    ctx->peer_dev = peer_dev;
    ctx->rank = rank;
    double ts = (std::isfinite(timeout_s) && timeout_s >= 0.1) ? timeout_s : 120.0;
    ctx->timeout_ns = static_cast<uint64_t>(ts * 1e9);

    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    bool good = true;
    good = good && ok(cudaMalloc(&ctx->local_slab, P2P_SLAB_BYTES));
    good = good && ok(cudaMemset(ctx->local_slab, 0, P2P_SLAB_BYTES));
    good = good && ok(cudaMalloc(&ctx->local_h_buf, P2P_DMA_MAX_BYTES));
    good = good && ok(cudaMalloc(&ctx->cta_seq, P2P_DECODE_CTAS * sizeof(uint32_t)));
    good = good && ok(cudaMemset(ctx->cta_seq, 0, P2P_DECODE_CTAS * sizeof(uint32_t)));
    good = good && ok(cudaMalloc(&ctx->dma_send_seq, 16 * sizeof(uint32_t)));
    good = good && ok(cudaMemset(ctx->dma_send_seq, 0, 16 * sizeof(uint32_t)));
    good = good && ok(cudaMalloc(&ctx->dma_wait_seq, 16 * sizeof(uint32_t)));
    good = good && ok(cudaMemset(ctx->dma_wait_seq, 0, 16 * sizeof(uint32_t)));
    good = good && ok(cudaHostAlloc(reinterpret_cast<void**>(&ctx->host_abort_host), sizeof(uint32_t), cudaHostAllocMapped));
    if (good) {
        *ctx->host_abort_host = 0u;
        good = good && ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ctx->host_abort_dev), ctx->host_abort_host, 0));
    }
    good = good && ok(cudaStreamCreateWithFlags(&ctx->copy_stream, cudaStreamNonBlocking));
    good = good && ok(cudaStreamCreateWithFlags(&ctx->flag_stream, cudaStreamNonBlocking));
    good = good && ok(cudaEventCreateWithFlags(&ctx->ev_input_ready, cudaEventDisableTiming));
    for (int i = 0; i < P2P_MAX_PIECES && good; ++i) {
        good = good && ok(cudaEventCreateWithFlags(&ctx->ev_rs_copied[i], cudaEventDisableTiming));
        good = good && ok(cudaEventCreateWithFlags(&ctx->ev_rs_added[i], cudaEventDisableTiming));
        good = good && ok(cudaEventCreateWithFlags(&ctx->ev_ag_copied[i], cudaEventDisableTiming));
    }
    good = good && ok(cudaDeviceSynchronize());

    cudaIpcMemHandle_t handle{};
    good = good && ok(cudaIpcGetMemHandle(&handle, ctx->local_slab));
    if (!good) {
        cudaGetLastError();
        cleanup_ctx(ctx);
        return {0, pybind11::bytes("")};
    }

    pybind11::bytes hbytes(reinterpret_cast<const char*>(&handle), sizeof(handle));
    return {reinterpret_cast<uintptr_t>(ctx), hbytes};
}

bool p2p_attach(uintptr_t ctx_ptr, const pybind11::bytes& peer_handle_bytes) {
    if (!ctx_ptr) return false;
    auto* ctx = reinterpret_cast<P2PContext*>(ctx_ptr);
    std::string raw = peer_handle_bytes;
    if (raw.size() != sizeof(cudaIpcMemHandle_t)) return false;

    c10::cuda::CUDAGuard guard(ctx->local_dev);
    cudaIpcMemHandle_t handle{};
    std::memcpy(&handle, raw.data(), sizeof(handle));
    cudaError_t err = cudaIpcOpenMemHandle(
        reinterpret_cast<void**>(&ctx->peer_slab),
        handle,
        cudaIpcMemLazyEnablePeerAccess
    );
    if (err != cudaSuccess) {
        cudaGetLastError();
        ctx->peer_slab = nullptr;
        return false;
    }
    ctx->attached = true;
    return true;
}

void p2p_detach(uintptr_t ctx_ptr) {
    if (!ctx_ptr) return;
    auto* ctx = reinterpret_cast<P2PContext*>(ctx_ptr);
    c10::cuda::CUDAGuard guard(ctx->local_dev);
    cudaDeviceSynchronize();
    if (ctx->peer_slab) {
        cudaIpcCloseMemHandle(ctx->peer_slab);
        ctx->peer_slab = nullptr;
    }
    ctx->attached = false;
}

void p2p_free(uintptr_t ctx_ptr) {
    if (!ctx_ptr) return;
    cleanup_ctx(reinterpret_cast<P2PContext*>(ctx_ptr));
}

bool p2p_timed_out(uintptr_t ctx_ptr) {
    if (!ctx_ptr) return false;
    auto* ctx = reinterpret_cast<P2PContext*>(ctx_ptr);
    if (!ctx->host_abort_host) return false;
    return __atomic_load_n(ctx->host_abort_host, __ATOMIC_ACQUIRE) != 0u;
}

uintptr_t cuda_stream_create_nonpooled(int dev) {
    c10::cuda::CUDAGuard guard(dev);
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    TORCH_CHECK(err == cudaSuccess, "cuda_stream_create_nonpooled failed: ", cudaGetErrorString(err));
    return reinterpret_cast<uintptr_t>(s);
}

void cuda_stream_destroy_nonpooled(int dev, uintptr_t handle) {
    if (!handle) return;
    c10::cuda::CUDAGuard guard(dev);
    cudaStreamDestroy(reinterpret_cast<cudaStream_t>(handle));
}

void p2p_all_reduce_f16(uintptr_t ctx_ptr, at::Tensor& h_f16, bool contrib, int dma_pieces) {
    TORCH_CHECK(ctx_ptr != 0, "p2p_all_reduce_f16: null context");
    auto* ctx = reinterpret_cast<P2PContext*>(ctx_ptr);
    TORCH_CHECK(ctx->attached, "p2p_all_reduce_f16: peer not attached");
    TORCH_CHECK_DTYPE(h_f16, kHalf);
    TORCH_CHECK(h_f16.is_contiguous() && h_f16.is_cuda(), "p2p_all_reduce_f16: contiguous CUDA tensor required");
    TORCH_CHECK(h_f16.device().index() == ctx->local_dev, "p2p_all_reduce_f16: tensor device mismatch with P2P context");
    const size_t numel = static_cast<size_t>(h_f16.numel());
    if (numel == 0) return;
    const size_t nbytes = numel * sizeof(half);
    TORCH_CHECK(nbytes <= P2P_DMA_MAX_BYTES, "p2p_all_reduce_f16: tensor exceeds 32 MB P2P limit");

    c10::cuda::CUDAGuard guard(h_f16.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (nbytes <= P2P_DECODE_SLOT_BYTES) {
        TORCH_CHECK((numel % 8u) == 0u, "p2p_all_reduce_f16: numel must be multiple of 8");
        int n_vec = static_cast<int>(numel / 8u);
        p2p_oneshot_kernel<false><<<P2P_DECODE_CTAS, 256, 0, stream>>>(
            nullptr, nullptr, reinterpret_cast<half*>(h_f16.data_ptr()),
            ctx->local_decode_base(), ctx->peer_decode_base(),
            ctx->cta_seq, ctx->local_flag(P2P_ABORT_SLOT), ctx->peer_flag(P2P_ABORT_SLOT),
            ctx->host_abort_dev, n_vec, contrib, ctx->timeout_ns, ctx->rank, ctx->local_dev, ctx->peer_dev
        );
    } else {
        TORCH_CHECK((numel % 16u) == 0u, "p2p_all_reduce_f16: DMA path requires numel % 16 == 0");
        run_dma_all_reduce(
            ctx, nullptr, nullptr, reinterpret_cast<half*>(h_f16.data_ptr()),
            numel, contrib, dma_pieces, stream
        );
    }
}

void p2p_fp16_all_reduce_f32(
    uintptr_t ctx_ptr,
    const at::Tensor& y_f32,
    at::Tensor& out_f32,
    bool contrib,
    int dma_pieces
) {
    TORCH_CHECK(ctx_ptr != 0, "p2p_fp16_all_reduce_f32: null context");
    auto* ctx = reinterpret_cast<P2PContext*>(ctx_ptr);
    TORCH_CHECK(ctx->attached, "p2p_fp16_all_reduce_f32: peer not attached");
    TORCH_CHECK_DTYPE(y_f32, kFloat);
    TORCH_CHECK_DTYPE(out_f32, kFloat);
    TORCH_CHECK(y_f32.is_contiguous() && out_f32.is_contiguous() && y_f32.is_cuda() && out_f32.is_cuda(),
                "p2p_fp16_all_reduce_f32: contiguous CUDA tensors required");
    TORCH_CHECK(y_f32.device().index() == ctx->local_dev && out_f32.device().index() == ctx->local_dev,
                "p2p_fp16_all_reduce_f32: tensor device mismatch with P2P context");
    TORCH_CHECK_NUMEL(y_f32, out_f32);
    const size_t numel = static_cast<size_t>(y_f32.numel());
    if (numel == 0) return;
    const size_t wire_bytes = numel * sizeof(half);
    TORCH_CHECK(wire_bytes <= P2P_DMA_MAX_BYTES, "p2p_fp16_all_reduce_f32: wire bytes exceed 32 MB P2P limit");

    c10::cuda::CUDAGuard guard(y_f32.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (wire_bytes <= P2P_DECODE_SLOT_BYTES) {
        TORCH_CHECK((numel % 8u) == 0u, "p2p_fp16_all_reduce_f32: numel must be multiple of 8");
        int n_vec = static_cast<int>(numel / 8u);
        p2p_oneshot_kernel<true><<<P2P_DECODE_CTAS, 256, 0, stream>>>(
            y_f32.data_ptr<float>(), out_f32.data_ptr<float>(), nullptr,
            ctx->local_decode_base(), ctx->peer_decode_base(),
            ctx->cta_seq, ctx->local_flag(P2P_ABORT_SLOT), ctx->peer_flag(P2P_ABORT_SLOT),
            ctx->host_abort_dev, n_vec, contrib, ctx->timeout_ns, ctx->rank, ctx->local_dev, ctx->peer_dev
        );
    } else {
        TORCH_CHECK((numel % 16u) == 0u, "p2p_fp16_all_reduce_f32: DMA path requires numel % 16 == 0");
        run_dma_all_reduce(
            ctx, y_f32.data_ptr<float>(), out_f32.data_ptr<float>(), nullptr,
            numel, contrib, dma_pieces, stream
        );
    }
}

void p2p_fp16_all_reduce_rmsnorm(
    uintptr_t ctx_ptr,
    const at::Tensor& y_f32,
    const at::Tensor& weight,
    at::Tensor& out_f32,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool contrib
) {
    TORCH_CHECK(ctx_ptr != 0, "p2p_fp16_all_reduce_rmsnorm: null context");
    auto* ctx = reinterpret_cast<P2PContext*>(ctx_ptr);
    TORCH_CHECK(ctx->attached, "p2p_fp16_all_reduce_rmsnorm: peer not attached");
    TORCH_CHECK_DTYPE(y_f32, kFloat);
    TORCH_CHECK_DTYPE(out_f32, kFloat);
    TORCH_CHECK(y_f32.is_contiguous() && out_f32.is_contiguous() && weight.is_contiguous() &&
                y_f32.is_cuda() && out_f32.is_cuda() && weight.is_cuda(),
                "p2p_fp16_all_reduce_rmsnorm: contiguous CUDA tensors required");
    TORCH_CHECK(y_f32.device().index() == ctx->local_dev && out_f32.device().index() == ctx->local_dev &&
                weight.device().index() == ctx->local_dev,
                "p2p_fp16_all_reduce_rmsnorm: tensor device mismatch with P2P context");
    TORCH_CHECK_NUMEL(y_f32, out_f32);
    const int dim = static_cast<int>(y_f32.size(-1));
    TORCH_CHECK(dim > 0 && (dim % 8) == 0 && (dim / 8) <= 512,
                "p2p_fp16_all_reduce_rmsnorm: dim must be multiple of 8 and <= 4096");
    TORCH_CHECK(weight.numel() == dim, "p2p_fp16_all_reduce_rmsnorm: weight size mismatch");
    const size_t numel = static_cast<size_t>(y_f32.numel());
    if (numel == 0) return;
    const int rows = static_cast<int>(numel / static_cast<size_t>(dim));
    const size_t wire_bytes = numel * sizeof(half);
    TORCH_CHECK(wire_bytes <= P2P_DECODE_SLOT_BYTES,
                "p2p_fp16_all_reduce_rmsnorm: wire bytes exceed decode slot capacity");

    const int columns = dim / 4;
    const int threads = MAX(32, CEIL_DIVIDE(columns, 32) * 32);
    const size_t smem_bytes = static_cast<size_t>(dim) * sizeof(float);

    c10::cuda::CUDAGuard guard(y_f32.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (weight.dtype() == at::kHalf) {
        p2p_oneshot_rmsnorm_kernel<half><<<P2P_DECODE_CTAS, threads, smem_bytes, stream>>>(
            y_f32.data_ptr<float>(), reinterpret_cast<const half*>(weight.data_ptr()),
            out_f32.data_ptr<float>(), ctx->local_decode_base(), ctx->peer_decode_base(),
            ctx->cta_seq, ctx->local_flag(P2P_ABORT_SLOT), ctx->peer_flag(P2P_ABORT_SLOT),
            ctx->host_abort_dev, rows, dim, epsilon, constant_bias, constant_scale,
            contrib, ctx->timeout_ns, ctx->rank, ctx->local_dev, ctx->peer_dev
        );
    } else if (weight.dtype() == at::kBFloat16) {
        p2p_oneshot_rmsnorm_kernel<__nv_bfloat16><<<P2P_DECODE_CTAS, threads, smem_bytes, stream>>>(
            y_f32.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
            out_f32.data_ptr<float>(), ctx->local_decode_base(), ctx->peer_decode_base(),
            ctx->cta_seq, ctx->local_flag(P2P_ABORT_SLOT), ctx->peer_flag(P2P_ABORT_SLOT),
            ctx->host_abort_dev, rows, dim, epsilon, constant_bias, constant_scale,
            contrib, ctx->timeout_ns, ctx->rank, ctx->local_dev, ctx->peer_dev
        );
    } else if (weight.dtype() == at::kFloat) {
        p2p_oneshot_rmsnorm_kernel<float><<<P2P_DECODE_CTAS, threads, smem_bytes, stream>>>(
            y_f32.data_ptr<float>(), weight.data_ptr<float>(),
            out_f32.data_ptr<float>(), ctx->local_decode_base(), ctx->peer_decode_base(),
            ctx->cta_seq, ctx->local_flag(P2P_ABORT_SLOT), ctx->peer_flag(P2P_ABORT_SLOT),
            ctx->host_abort_dev, rows, dim, epsilon, constant_bias, constant_scale,
            contrib, ctx->timeout_ns, ctx->rank, ctx->local_dev, ctx->peer_dev
        );
    } else {
        TORCH_CHECK(false, "p2p_fp16_all_reduce_rmsnorm: unsupported weight dtype");
    }
}

#endif  // !defined(USE_ROCM)
