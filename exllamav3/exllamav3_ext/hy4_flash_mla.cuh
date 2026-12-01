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
);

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
);

void hy4_paged_dsa_mla_decode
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
    at::Tensor& acc,
    at::Tensor& lse,
    at::Tensor& out,
    const float sm_scale,
    const int page_tokens,
    const int split_k
);

void hy4_dfly_paged_mla_decode
(
    const at::Tensor& q_lat,
    const at::Tensor& q_pe,
    const at::Tensor& block_ckv,
    const at::Tensor& block_kpe,
    const at::Tensor& ckv_q,
    const at::Tensor& ckv_s,
    const at::Tensor& kpe_q,
    const at::Tensor& kpe_s,
    const at::Tensor& sinks,
    const at::Tensor& page_tables,
    const at::Tensor& snaps,
    const at::Tensor& starts,
    const at::Tensor& act_i8,
    const at::Tensor& live_tok_i8,
    at::Tensor& acc,
    at::Tensor& lse,
    at::Tensor& out,
    const float sm_scale,
    const int page_tokens,
    const int width,
    const int split_k
);

void hy4_sliding_mla_decode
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
    at::Tensor& acc,
    at::Tensor& lse,
    at::Tensor& out,
    const float sm_scale,
    const int window,
    const bool has_chunk_keys,
    const int split_k
);
