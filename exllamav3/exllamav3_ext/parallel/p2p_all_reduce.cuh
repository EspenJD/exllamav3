#pragma once

#include <cstdint>
#include <tuple>
#include <ATen/Tensor.h>
#include <pybind11/pybind11.h>

// Direct GPU-to-GPU PCIe P2P FP16 all-reduce for TP2 (world_size == 2):
//   - Decode path (<= 256 KB): zero-flag payload-ready peer push (+0.0 -> -0.0 encoding)
//     with fixed 16-CTA grid and 4-slot rotating IPC ring; supports fused RMSNorm epilogue
//     (replacing clamp + half + NCCL + float + rms_norm = 5 launches with 1 launch).
//   - Prefill path (> 256 KB, up to 32 MB): pipelined Copy-Engine (cudaMemcpyAsync D2D)
//     2-hop TP2 Reduce-Scatter + All-Gather ring with monotonic system-scope flags.
// Decode one-shot / fused RMSNorm are CUDA-graph capturable; the prefill DMA ring is
// eager-only and refuses CUDA graph capture. Both paths are rank-symmetric bit-exact and
// bounded by a TR8 globaltimer watchdog timeout.

constexpr size_t P2P_DECODE_SLOT_BYTES = 262144;    // 256 KB (42 rows @ D=3072)
constexpr size_t P2P_DMA_MAX_BYTES = 33554432;      // 32 MB (5461 rows @ D=3072)

std::tuple<uintptr_t, pybind11::bytes> p2p_init(
    int local_dev,
    int peer_dev,
    int rank,
    double timeout_s
);

bool p2p_attach(uintptr_t ctx_ptr, const pybind11::bytes& peer_handle_bytes);
void p2p_detach(uintptr_t ctx_ptr);
void p2p_free(uintptr_t ctx_ptr);
bool p2p_timed_out(uintptr_t ctx_ptr);

uintptr_t cuda_stream_create_nonpooled(int dev);
void cuda_stream_destroy_nonpooled(int dev, uintptr_t handle);

void p2p_all_reduce_f16(uintptr_t ctx_ptr, at::Tensor& h_f16, bool contrib, int dma_pieces);
void p2p_fp16_all_reduce_f32(uintptr_t ctx_ptr, const at::Tensor& y_f32, at::Tensor& out_f32, bool contrib, int dma_pieces);
void p2p_fp16_all_reduce_rmsnorm(
    uintptr_t ctx_ptr,
    const at::Tensor& y_f32,
    const at::Tensor& weight,
    at::Tensor& out_f32,
    float epsilon,
    float constant_bias,
    float constant_scale,
    bool contrib
);
