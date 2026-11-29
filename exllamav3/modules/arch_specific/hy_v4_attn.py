from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from ..module import Module
from ...model.config import Config
from .hy_v4_mrope import P3, rope_cos_sin3

# Hy4-flash attention, torch reference path. Reference: transformers models/hy_v4_flash
# HYV4FlashAttention / HYV4FlashCompressedIndexer / eager_attention_forward (c2ec850).
# Every op follows the reference in order and dtype (BF16 activations, FP32 norms/rope math,
# FP32 sinks and indexer pooling), so per-layer outputs match bit for bit on the same GPU. This
# is the parity baseline for the fast path (latent cache + kernels), not the serving path.
#
# Layer kinds: "indexed" (32 heads, rope theta 1e7, dense up to candidate_topk keys, then the
# compressed indexer recalls group_topk - 1 groups + the own group) and "sliding" (64 heads,
# rope theta 1e4, window of sliding_window keys including self). Both: gated MLA (q_lora,
# kv_lora + shared rope key), learned sinks, element-wise output gate, o_proj, post_proj_norm.

def hy_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """HYV4FlashRMSNorm: FP32 statistics, back to the input dtype, then * weight."""
    dt = x.dtype
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim = True) + eps)
    return w * h.to(dt)


def rope_inv_freq(theta: float, dim: int, device) -> torch.Tensor:
    # Computed on the CPU like the reference module init: CPU and GPU pow can differ by one
    # ulp, and the angle error then grows with the position
    return (1.0 / (theta ** (torch.arange(0, dim, 2, dtype = torch.float) / dim))).to(device)


def rope_cos_sin(positions: torch.Tensor | P3, inv_freq: torch.Tensor, dtype: torch.dtype):
    """positions (b, s) -> cos, sin (b, s, dim) in `dtype` (the reference casts them to the
    activation dtype). Text tokens carry one position on all three M-RoPE planes, so the
    plane interleave is the identity here. 3-plane positions (P3, image prompts) take the
    interleaved M-RoPE form (hy_v4_mrope.rope_cos_sin3; equal planes give the same bits)."""
    if isinstance(positions, P3):
        return rope_cos_sin3(positions.t, inv_freq, dtype)
    freqs = positions[..., None].float() * inv_freq
    cos = freqs.cos() * 1.0
    sin = freqs.sin() * 1.0
    return torch.cat((cos, cos), dim = -1).to(dtype), torch.cat((sin, sin), dim = -1).to(dtype)


def _rotate_half(x):
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim = -1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    """Interleaved (GPT-J pair) rope in FP32, result in the input dtype."""
    dt = x.dtype
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    cos = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, dim = -1)
    sin = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, dim = -1)
    return ((x.float() * cos) + (_rotate_half(x).float() * sin)).to(dt)


def apply_partial_rope(x, cos, sin, rope_dim, unsqueeze_dim):
    passthrough, rotary = torch.split(x, [x.shape[-1] - rope_dim, rope_dim], dim = -1)
    return torch.cat((passthrough, apply_rope(rotary, cos, sin, unsqueeze_dim)), dim = -1)


class HyV4Attention(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        layer_idx: int,
        kind: str,
        hidden_size: int,
        num_heads: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        sliding_window: int | None = None,
        index_ratio: int | None = None,
        index_n_heads: int | None = None,
        index_head_dim: int | None = None,
        index_group_topk: int | None = None,
        index_candidate_topk: int | None = None,
        index_rope_theta: float | None = None,
        compute_dtype: torch.dtype = torch.bfloat16,
    ):
        super().__init__(config = config, key = key, qmap = None)
        assert kind in ("indexed", "sliding")
        self.layer_idx = layer_idx
        self.kind = kind
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.nope = qk_nope_head_dim
        self.rope = qk_rope_head_dim
        self.qk_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_dim = v_head_dim
        self.scaling = self.qk_dim ** (-0.5)
        self.rope_theta = rope_theta
        self.eps = rms_norm_eps
        self.sliding_window = sliding_window
        self.index_ratio = index_ratio
        self.index_n_heads = index_n_heads
        self.index_head_dim = index_head_dim
        self.index_group_topk = index_group_topk
        self.index_candidate_topk = index_candidate_topk
        self.index_rope_theta = index_rope_theta
        self.compute_dtype = compute_dtype
        if kind == "sliding":
            assert sliding_window is not None
        else:
            assert None not in (index_ratio, index_n_heads, index_head_dim, index_group_topk, index_candidate_topk)
        self.w = {}

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        dt = self.compute_dtype
        def get(name, dtype = dt):
            t = stc.get_tensor(f"{self.key}.{name}", device, allow_bf16 = True, no_defer = True, arena = False)
            return t.to(dtype).contiguous()
        w = {
            "q_a": get("q_a_proj.weight"), "q_a_norm": get("q_a_layernorm.weight"),
            "q_b": get("q_b_proj.weight"),
            "kv_a": get("kv_a_proj_with_mqa.weight"), "kv_a_norm": get("kv_a_layernorm.weight"),
            "kv_b": get("kv_b_proj.weight"),
            "gate": get("linear_gate.weight"), "o": get("o_proj.weight"),
            "post_norm": get("post_proj_norm.weight"),
            "sinks": get("learnable_sink_param", torch.float32),
            "inv_freq": rope_inv_freq(self.rope_theta, self.rope, device),
        }
        if self.kind == "indexed":
            c = "compressed_indexer"
            w.update({
                "ix_q": get(f"{c}.query_projection.weight"),
                "ix_hw": get(f"{c}.head_weight_projection.weight"),
                "ix_tk": get(f"{c}.token_key_projection.weight"),
                "ix_tk_norm": get(f"{c}.token_key_norm.weight"),
                "ix_kv": get(f"{c}.key_value_projection.weight", torch.float32),
                "ix_kg": get(f"{c}.key_gate_projection.weight", torch.float32),
                "ix_k_norm": get(f"{c}.key_norm.weight"),
                "ix_ape": get(f"{c}.intra_group_ape", torch.float32),
                "ix_inv_freq": rope_inv_freq(self.index_rope_theta, self.rope, device),
            })
        self.w = w

    @override
    def unload(self):
        super().unload()
        self.w = {}

    @override
    def optimizer_targets(self):
        return []

    # ---- indexer ----

    def token_keys(self, x: torch.Tensor) -> torch.Tensor:
        """(b, s, D) -> (b, s, index_head_dim): the per-token keys the indexer caches"""
        return hy_rms(F.linear(x, self.w["ix_tk"]), self.w["ix_tk_norm"], self.eps)

    def pool_groups(self, token_keys: torch.Tensor) -> torch.Tensor:
        b, n, _ = token_keys.shape
        r, d = self.index_ratio, self.index_head_dim
        g = n // r
        grouped = token_keys[:, : g * r].reshape(b, g, r, d).to(torch.float32)
        values = F.linear(grouped, self.w["ix_kv"])
        gates = F.linear(grouped, self.w["ix_kg"]) + self.w["ix_ape"]
        pooled = (values * gates.softmax(dim = 2)).sum(dim = 2)
        return hy_rms(pooled, self.w["ix_k_norm"], self.eps).to(token_keys.dtype)

    def recall(self, x, q_resid, group_keys, group_positions, positions, query_group_index):
        """-> (b, s, group_topk) recalled group indices (complete earlier groups + own group)"""
        b, s, _ = x.shape
        g = group_keys.shape[1]
        nh, hd = self.index_n_heads, self.index_head_dim
        query = F.linear(q_resid, self.w["ix_q"]).view(b, s, nh, hd)
        qc, qs = rope_cos_sin(positions, self.w["ix_inv_freq"], query.dtype)
        query = apply_partial_rope(query, qc, qs, self.rope, unsqueeze_dim = 2)
        gc, gs = rope_cos_sin(group_positions, self.w["ix_inv_freq"], group_keys.dtype)
        keys = apply_partial_rope(group_keys.unsqueeze(2), gc, gs, self.rope, unsqueeze_dim = 2).squeeze(2)
        head_weights = F.linear(x, self.w["ix_hw"]).float() * (nh ** -0.5 * hd ** -0.5)
        scores = F.relu(torch.matmul(query.float(), keys.float().unsqueeze(1).transpose(-1, -2)))
        logits = torch.matmul(head_weights.unsqueeze(-2), scores).squeeze(-2)
        group_ids = torch.arange(g, device = logits.device)
        logits = logits.masked_fill(group_ids >= query_group_index.unsqueeze(-1), float("-inf"))
        k = min(self.index_group_topk - 1, g)
        recalled = logits.topk(k, dim = -1).indices
        return torch.cat((recalled, query_group_index.unsqueeze(-1)), dim = -1)

    # ---- attention ----

    def _base_mask(self, s: int, kv: int, device, dtype) -> torch.Tensor:
        """Additive (1, 1, s, kv) mask: 0 where allowed, finfo.min elsewhere (reference form)"""
        q_pos = torch.arange(kv - s, kv, device = device)[:, None]
        k_pos = torch.arange(kv, device = device)[None, :]
        allowed = k_pos <= q_pos
        if self.kind == "sliding":
            allowed &= k_pos > q_pos - self.sliding_window
        mask = torch.zeros((s, kv), dtype = dtype, device = device)
        mask.masked_fill_(~allowed, torch.finfo(dtype).min)
        return mask[None, None]

    def attend(self, x: torch.Tensor, positions: torch.Tensor | P3) -> torch.Tensor:
        """No-cache prefill from position 0. x (b, s, D) in compute dtype, positions (b, s): the
        rope positions (P3 (3, b, s) for an image prompt: HF position_ids; the mask and the
        indexer groups stay slot-indexed)."""
        w = self.w
        b, s, _ = x.shape
        nh = self.num_heads
        gate = F.linear(x, w["gate"]).view(b, s, -1, self.v_dim)
        q_resid = hy_rms(F.linear(x, w["q_a"]), w["q_a_norm"], self.eps)
        q = F.linear(q_resid, w["q_b"]).view(b, s, -1, self.qk_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(q, [self.nope, self.rope], dim = -1)
        ckv = F.linear(x, w["kv_a"])
        kv_pass, k_rot = torch.split(ckv, [self.kv_lora_rank, self.rope], dim = -1)
        k_pass = hy_rms(kv_pass, w["kv_a_norm"], self.eps).view(b, 1, s, self.kv_lora_rank)
        k_rot = k_rot.view(b, 1, s, self.rope)
        cos, sin = rope_cos_sin(positions, w["inv_freq"], x.dtype)
        q_rot = apply_rope(q_rot, cos, sin, unsqueeze_dim = 1)
        k_rot = apply_rope(k_rot, cos, sin, unsqueeze_dim = 1)

        query = torch.cat((q_pass, q_rot), dim = -1)
        kv = F.linear(k_pass, w["kv_b"]).view(b, s, -1, self.nope + self.v_dim).transpose(1, 2)
        k_nope, value = torch.split(kv, [self.nope, self.v_dim], dim = -1)
        key = kv.new_empty(*kv.shape[:-1], self.qk_dim)
        key[..., : self.nope].copy_(k_nope)
        key[..., self.nope :].copy_(k_rot.expand(-1, nh, -1, -1))
        kv_len = key.shape[2]

        mask = self._base_mask(s, kv_len, x.device, x.dtype).expand(b, 1, s, kv_len)
        if self.kind == "indexed":
            tk = self.token_keys(x)
            if kv_len > self.index_candidate_topk:
                r = self.index_ratio
                group_keys = self.pool_groups(tk)
                query_slots = torch.arange(kv_len - s, kv_len, device = x.device)
                group_positions = positions[:, : group_keys.shape[1] * r : r]
                recalled = self.recall(x, q_resid, group_keys, group_positions, positions,
                                       (query_slots // r).expand(b, -1))
                offsets = torch.arange(r, device = x.device)
                tokens = (recalled.unsqueeze(-1) * r + offsets).flatten(-2).clamp(max = kv_len - 1)
                unrecalled = mask.new_ones((b, s, kv_len), dtype = torch.bool)
                unrecalled.scatter_(-1, tokens, False)
                mask = mask.masked_fill(unrecalled.unsqueeze(1), torch.finfo(mask.dtype).min)

        attn = torch.matmul(query, key.transpose(2, 3)) * self.scaling
        attn = attn + mask
        sinks = w["sinks"].reshape(1, -1, 1, 1).expand(b, -1, s, -1)
        attn = torch.cat([attn, sinks], dim = -1)
        attn = attn - attn.max(dim = -1, keepdim = True).values
        probs = F.softmax(attn, dim = -1, dtype = attn.dtype)[..., :-1].to(value.dtype)
        out = torch.matmul(probs, value).transpose(1, 2).contiguous()
        out = (out * torch.sigmoid(gate)).reshape(b, s, -1).contiguous()
        return hy_rms(F.linear(out, w["o"]), w["post_norm"], self.eps)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        assert params.get("cache") is None and params.get("position", 0) == 0, \
            "HyV4Attention reference path: no-cache prefill from position 0"
        b, s, _ = x.shape
        # params["hy4_ref_positions"]: explicit rope positions ((b, s) or P3 (3, b, s), gate MM-G1)
        positions = params.get("hy4_ref_positions")
        if positions is None:
            positions = torch.arange(s, device = x.device).unsqueeze(0).expand(b, -1)
        y = self.attend(x.to(self.compute_dtype), positions)
        return y.to(out_dtype) if out_dtype is not None else y
