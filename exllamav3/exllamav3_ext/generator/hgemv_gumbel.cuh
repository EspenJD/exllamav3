#pragma once

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cstdint>

bool hgemv_gumbel_argmax
(
    const at::Tensor& x,
    const at::Tensor& w,
    const c10::optional<at::Tensor>& inv_temp,
    const c10::optional<at::Tensor>& seeds,
    const c10::optional<at::Tensor>& flag,
    at::Tensor& ws,
    at::Tensor& out,
    int vocab_size,
    int vocab_offset
);

uintptr_t hgemv_gumbel_tp2_create(int dev0, int dev1);
void hgemv_gumbel_tp2_destroy(uintptr_t handle);

bool hgemv_gumbel_argmax_tp2
(
    uintptr_t handle,
    const at::Tensor& x1,
    const at::Tensor& w0,
    const at::Tensor& w1,
    const c10::optional<at::Tensor>& inv_temp1,
    const c10::optional<at::Tensor>& seeds1,
    const c10::optional<at::Tensor>& flag1,
    at::Tensor& out1,
    int vocab_size
);
