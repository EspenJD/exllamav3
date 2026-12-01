#pragma once

#include <ATen/Tensor.h>

void hy4_ihc_fused_step_decode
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
    at::Tensor& part_buf,
    const float rms_eps,
    const float hc_eps,
    const float magnitude
);

void hy4_moe_pre_proj_decode
(
    const at::Tensor& x,
    const at::Tensor& w_router,
    const at::Tensor& w_sh_gu_lat,
    at::Tensor& logits,
    at::Tensor& s_act,
    at::Tensor& lat_in,
    const int li_sh
);

void hy4_moe_post_proj_decode
(
    const at::Tensor& s_act,
    const at::Tensor& cs_out,
    const at::Tensor& w_sh_down,
    const at::Tensor& w_lat_out,
    at::Tensor& out_bf16,
    const int li_sh
);

void hy4_mla_uv_gate_decode
(
    const at::Tensor& o_lat_ht,
    const at::Tensor& w_uv_nk,
    const at::Tensor& gate,
    at::Tensor& out
);

void hy4_mla_q_rope_uk_decode
(
    const at::Tensor& q,
    const at::Tensor& w_uk_nk,
    const at::Tensor& pos,
    const at::Tensor& inv_freq,
    at::Tensor& q_lat,
    at::Tensor& q_pe
);


void hy4_group_keys_write_kpool
(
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
);

void hy4_dfly_res_postnorm_prenorm
(
    const at::Tensor& h_in,
    const at::Tensor& sub_bf16,
    const at::Tensor& w_post,
    const at::Tensor& w_next_pre,
    at::Tensor& h_out,
    at::Tensor& u_out_fp16,
    const float eps
);

void hy4_dfly_res_add_prenorm
(
    const at::Tensor& h_in,
    const at::Tensor& sub_bf16,
    const at::Tensor& w_next_pre,
    at::Tensor& h_out,
    at::Tensor& u_out_fp16,
    const float eps
);
