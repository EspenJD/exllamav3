#pragma once

#include <ATen/Tensor.h>
#include <vector>

// Small-M fp16 GEMV y (M, N) = x (M, K) @ w (K, N), M <= 4, fp32 accumulation, y fp16 or fp32
// (hgemv.cu). Deterministic fixed-order split-k; partial (fp32) and ctr (int32, zeroed once) are
// per-device scratch, used only when K > 256. Returns false, launching nothing, for any shape,
// dtype, layout or scratch size it does not cover: the caller then runs hgemm / torch.matmul.
bool hgemv_small
(
    at::Tensor x,
    at::Tensor w,
    at::Tensor y,
    at::Tensor partial,
    at::Tensor ctr
);

// Several weights that read the same x (equal K) in one launch: ys[i] (M, N_i) = x @ ws[i], up to
// 6 segments, each output bit-exact to hgemv_small(x, ws[i], ys[i]). ys[i] may be narrower than
// ws[i] (M, n <= N_i): it gets the first n columns (a Linear that trims its padded output). Scratch
// as hgemv_small, sized for all segments' column tiles. Returns false, launching nothing, if any
// segment does not fit
bool hgemv_small_multi
(
    at::Tensor x,
    std::vector<at::Tensor> ws,
    std::vector<at::Tensor> ys,
    at::Tensor partial,
    at::Tensor ctr
);

// hgemv_small_multi with x before an RMSNorm (half rows, K % 4 == 0, K <= 4096): every block norms
// x as rms_norm_kernel would (weight half / bf16 or none, eps, constant_bias, constant_scale; half
// output), so each output is bit-exact to rms_norm then hgemv_small_multi
bool hgemv_small_multi_norm
(
    at::Tensor x,
    std::vector<at::Tensor> ws,
    std::vector<at::Tensor> ys,
    at::Tensor partial,
    at::Tensor ctr,
    c10::optional<at::Tensor> norm_w,
    double eps,
    double bias,
    double scale
);
