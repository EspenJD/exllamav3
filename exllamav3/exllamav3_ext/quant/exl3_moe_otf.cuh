#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

// Zero-spinlock, zero-temp_w, on-the-fly SM120 EXL3 MoE prefill engine.
// Adaptive BM=128 (count > 64) + BM=64 (count <= 64 and remainder <= 64) with
// fused SMEM Hadamard epilogues (had_guad + had_d), aliasing temp_state_g/u inside output_scratch.
int64_t exl3_moe_otf_ws_ints(int64_t num_experts, int64_t max_assignments);

void exl3_moe_otf
(
    const at::Tensor& hidden_state,       // (bsz, hidden_dim) fp16
    const at::Tensor& expert_count,       // (num_experts + 1,) int64
    const at::Tensor& expert_order,       // (num_experts,) int64
    const at::Tensor& expert_start,       // (num_experts + 1,) int64
    const at::Tensor& token_sorted,       // (a_total,) int64
    const at::Tensor& weight_sorted,      // (a_total,) fp16
    const at::Tensor& temp_inter_g,       // (a_total, intermediate_dim) fp16
    const at::Tensor& output_scratch,     // (a_total, hidden_dim) fp32 (aliased for temp_state_g/u in Phase 1!)
    const at::Tensor& tile_ws,            // (>= exl3_moe_otf_ws_ints) int32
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
);

int64_t exl3_moe_otf_direct_ws_ints(int64_t num_experts, int64_t max_assignments);

void exl3_moe_otf_direct
(
    const at::Tensor& hidden_state,       // (bsz, hidden_dim) fp16
    const at::Tensor& sel,                // (bsz, topk) int64
    const at::Tensor& rw,                 // (bsz, topk) fp16
    const at::Tensor& temp_inter_g,       // (a_total, intermediate_dim) fp16
    const at::Tensor& temp_state_gu,      // (a_total, hidden_dim) fp32 (aliased as temp_state_g/u fp16!)
    const at::Tensor& out_f32,            // (bsz, hidden_dim) fp32
    at::Tensor& out_cast,                 // (bsz, hidden_dim) bf16 or fp16
    const at::Tensor& ws,                 // (>= exl3_moe_otf_direct_ws_ints) int32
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
);

void exl3_moe_otf_decode
(
    const at::Tensor& hidden_state,       // (bsz, hidden_dim) fp16, bsz <= 64
    const at::Tensor& sel,                // (bsz, topk) int64
    const at::Tensor& rw,                 // (bsz, topk) fp16
    const at::Tensor& temp_inter_g,       // (a_total, intermediate_dim) fp16
    const at::Tensor& temp_state_gu,      // (a_total, hidden_dim) fp32 (aliased as temp_state_g/u fp16!)
    at::Tensor& out_f32,                  // (bsz, hidden_dim) fp32
    const at::Tensor& ws,                 // int32 workspace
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
);
