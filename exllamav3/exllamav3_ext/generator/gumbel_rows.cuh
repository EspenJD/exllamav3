#pragma once

#include <ATen/Tensor.h>

// Per-row Gumbel-max with device-side seeds (DFly2 coupled drafts, design P6):
//   out[r] = argmax_i( flag[r] ? x[r, i] * inv_temp[r] + G(seeds[r], i) : x[r, i] ),  i < size
// G is the noise stream of gumbel_noise_* and fused_sampler for one row (Philox keyed on
// (seed, token id)); ties go to the lowest index, as fused_sampler. Seeds, temperatures and flags
// are device tensors, so a captured CUDA graph replays with new values. ws: (R,) int64 scratch.
void gumbel_argmax_rows
(
    const at::Tensor& logits,
    const at::Tensor& inv_temp,
    const at::Tensor& seeds,
    const at::Tensor& flag,
    at::Tensor& ws,
    at::Tensor& out,
    int size,
    const c10::optional<at::Tensor>& cols = c10::nullopt
);
