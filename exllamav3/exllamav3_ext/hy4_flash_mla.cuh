#pragma once

#include <ATen/Tensor.h>

void hy4_paged_dsa_mla_prefill
(
    const at::Tensor& q_lat,
    const at::Tensor& q_pe,
    const at::Tensor& ckv_q,
    const at::Tensor& ckv_s,
    const at::Tensor& kpe_q,
    const at::Tensor& kpe_s,
    const at::Tensor& sinks,
    const at::Tensor& tok_bt,
    const at::Tensor& cand_pos,
    const at::Tensor& live_i8,
    at::Tensor& out,
    const float sm_scale,
    const int page_tokens
);

void hy4_sliding_mla_prefill
(
    const at::Tensor& q_lat,
    const at::Tensor& q_pe,
    const at::Tensor& ckv,
    const at::Tensor& kpe,
    const at::Tensor& win_ckv,
    const at::Tensor& win_kpe,
    const at::Tensor& sinks,
    const at::Tensor& rows,
    const at::Tensor& starts,
    const at::Tensor& qstart,
    const at::Tensor& req,
    const at::Tensor& pos,
    const at::Tensor& live_i8,
    at::Tensor& out,
    const float sm_scale,
    const int window,
    const bool has_chunk_keys
);
