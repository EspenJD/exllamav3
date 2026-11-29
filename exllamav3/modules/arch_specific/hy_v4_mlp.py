from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from ..module import Module
from ...model.config import Config
from .hy_v4_attn import hy_rms

# Hy4-flash MLP parts, torch reference path. Reference: transformers models/hy_v4_flash
# HYV4FlashMoE / HYV4FlashTopkRouter / HYV4FlashExperts (grouped_mm experts implementation, the
# from_pretrained default: per-expert grouped GEMM, routing weights applied in FP32 and the top-k
# sum in FP32) / HYV4FlashMLP / HYV4FlashHyperHead (c2ec850). Ops follow the reference in order
# and dtype, so outputs match bit for bit on the same GPU. Parity baseline, not the serving path.


def _grouped_mm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """x (S, in) sorted by expert, w (E, in, out) -> (S, out); the transformers dispatcher on CUDA"""
    if hasattr(F, "grouped_mm"):
        return F.grouped_mm(x.to(w.dtype), w, offs = offs)
    return torch._grouped_mm(x.to(w.dtype), w, offs = offs)


class HyV4MoE(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        hidden_size: int,
        latent_size: int,
        intermediate_size: int,
        shared_intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        routed_scaling_factor: float,
        swiglu_limit: float,
        rms_norm_eps: float,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.intermediate_size = intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.top_k = num_experts_per_tok
        self.scaling = routed_scaling_factor
        self.limit = swiglu_limit
        self.eps = rms_norm_eps
        self.compute_dtype = compute_dtype
        self.w = {}

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        dt = self.compute_dtype
        def get(name, dtype = dt):
            t = stc.get_tensor(f"{self.key}.{name}", device, allow_bf16 = True, no_defer = True, arena = False)
            return t.to(dtype).contiguous()
        self.w = {
            "router": get("gate.weight"),
            "bias": get("gate.e_score_correction_bias", torch.float32),
            "down_latent": get("routed_expert_down_proj.weight"),
            "up_latent": get("routed_expert_up_proj.weight"),
            "gate_up": get("experts.gate_up_proj"),     # (E, 2I, L)
            "down": get("experts.down_proj"),           # (E, L, I)
            "sh_gate": get("shared_experts.gate_proj.weight"),
            "sh_up": get("shared_experts.up_proj.weight"),
            "sh_down": get("shared_experts.down_proj.weight"),
            "norm": get("combine_output_norm.weight"),
        }

    @override
    def unload(self):
        super().unload()
        self.w = {}

    @override
    def optimizer_targets(self):
        return []

    def route(self, h: torch.Tensor):
        """h (n, D) -> (topk_weights (n, k) fp32, topk_indices (n, k)). n_group = topk_group = 1,
        so the reference's group mask is the identity and is left out."""
        logits = F.linear(h.type(torch.float32), self.w["router"].type(torch.float32))
        scores = logits.sigmoid()
        choice = scores + self.w["bias"]
        idx = torch.topk(choice, k = self.top_k, dim = -1, sorted = False)[1]
        weights = scores.gather(1, idx)
        weights /= weights.sum(dim = -1, keepdim = True) + 1e-20
        return weights * self.scaling, idx

    def experts(self, x: torch.Tensor, idx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """grouped_mm experts: x (n, L) latent input -> (n, L)"""
        n, k = idx.shape
        sample_weights = weights.reshape(-1)
        expert_ids = idx.reshape(-1)
        expert_ids_g, perm = torch.sort(expert_ids)
        xs = x[perm // k]
        sw = sample_weights[perm]
        counts = torch.histc(expert_ids_g.int(), bins = self.num_experts, min = 0, max = self.num_experts - 1)
        offs = torch.cumsum(counts, dim = 0, dtype = torch.int32)
        gu = _grouped_mm(xs, self.w["gate_up"].transpose(-2, -1), offs)
        gate, up = gu.chunk(2, dim = -1)
        gate = gate.clamp(min = None, max = self.limit)
        up = up.clamp(min = -self.limit, max = self.limit)
        act = F.silu(gate) * up
        out = _grouped_mm(act, self.w["down"].transpose(-2, -1), offs)
        weighted = out * sw.unsqueeze(-1)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.size(0), device = perm.device)
        weighted = weighted[inv]
        return weighted.view(n, k, -1).sum(dim = 1).to(x.dtype)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        """x (..., D) in compute dtype -> (..., D)"""
        w = self.w
        shape = x.shape
        h = x.view(-1, shape[-1])
        weights, idx = self.route(h)
        routed = self.experts(F.linear(h, w["down_latent"]), idx, weights)
        routed = F.linear(routed, w["up_latent"])
        shared = F.linear(F.silu(F.linear(h, w["sh_gate"])) * F.linear(h, w["sh_up"]), w["sh_down"])
        return hy_rms(routed + shared, w["norm"], self.eps).view(*shape)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        y = self.mlp(x.to(self.compute_dtype))
        return y.to(out_dtype) if out_dtype is not None else y


class HyV4DenseMLP(Module):
    """Layer 0: SwiGLU MLP + post_fc2_norm (sandwich norm of a residual sublayer)"""

    def __init__(self, config: Config | None, key: str, rms_norm_eps: float, compute_dtype = torch.bfloat16):
        super().__init__(config = config, key = key, qmap = None)
        self.eps = rms_norm_eps
        self.compute_dtype = compute_dtype
        self.w = {}

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        get = lambda n: stc.get_tensor(f"{self.key}.{n}", device, allow_bf16 = True, no_defer = True,
                                       arena = False).to(self.compute_dtype).contiguous()
        self.w = {n: get(f"{n}.weight") for n in ("gate_proj", "up_proj", "down_proj", "post_fc2_norm")}

    @override
    def unload(self):
        super().unload()
        self.w = {}

    @override
    def optimizer_targets(self):
        return []

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        w = self.w
        y = F.linear(F.silu(F.linear(x, w["gate_proj"])) * F.linear(x, w["up_proj"]), w["down_proj"])
        return hy_rms(y, w["post_fc2_norm"], self.eps)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        y = self.mlp(x.to(self.compute_dtype))
        return y.to(out_dtype) if out_dtype is not None else y


class HyV4Head(Module):
    """hc_head (stream collapse, FP32) -> model.norm -> lm_head in FP32 (enable_lm_head_fp32)"""

    def __init__(self, config: Config | None, hc_mult: int, hidden_size: int, rms_norm_eps: float,
                 hc_eps: float, compute_dtype = torch.bfloat16):
        super().__init__(config = config, key = "model.hc_head", qmap = None)
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.eps = rms_norm_eps
        self.hc_eps = hc_eps
        self.compute_dtype = compute_dtype
        self.w = {}

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        get = lambda k, dt: stc.get_tensor(k, device, allow_bf16 = True, no_defer = True,
                                           arena = False).to(dt).contiguous()
        self.w = {
            "fn": get("model.hc_head.hc_head_fn", torch.float32),
            "base": get("model.hc_head.hc_head_base", torch.float32),
            "scale": get("model.hc_head.hc_head_scale", torch.float32),
            "norm": get("model.norm.weight", self.compute_dtype),
            "lm_head": get("lm_head.weight", torch.float32),
        }

    @override
    def unload(self):
        super().unload()
        self.w = {}

    @override
    def optimizer_targets(self):
        return []

    def collapse(self, streams: torch.Tensor) -> torch.Tensor:
        """(b, s, H, D) streams -> (b, s, D) in the streams' dtype"""
        flat = streams.flatten(2).float()
        inv = torch.rsqrt(flat.square().mean(-1, keepdim = True) + self.eps)
        mixes = F.linear(flat, self.w["fn"]) * inv
        pre = torch.sigmoid(mixes * self.w["scale"] + self.w["base"]) + self.hc_eps
        return (pre.unsqueeze(-1) * streams).sum(dim = 2).to(streams.dtype)

    def logits(self, streams: torch.Tensor) -> torch.Tensor:
        h = hy_rms(self.collapse(streams), self.w["norm"], self.eps)
        return F.linear(h.to(torch.float32), self.w["lm_head"])

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        return self.logits(x.to(self.compute_dtype))
