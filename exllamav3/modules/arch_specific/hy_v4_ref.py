from __future__ import annotations
import torch
from .hy_v4_attn import HyV4Attention, hy_rms
from .hy_v4_engram import HyV4Engram
from .hy_v4_ihc import IHyperConnection
from .hy_v4_mlp import HyV4MoE, HyV4DenseMLP, HyV4Head

# Hy4-flash reference-path decoder layer: the port's modules wired exactly like the transformers
# HYV4FlashDecoderLayer (BF16 streams, FP32 stream updates rounded back to BF16 per sublayer).
# Used for per-layer parity (G1) and as the correctness baseline of the fast path, which keeps
# FP32 streams in exllamav3's TransformerBlock instead.


def build_attention(cfg, i: int) -> HyV4Attention:
    kind = cfg.layer_kinds[i]
    sl = kind == "sliding"
    return HyV4Attention(
        config = cfg, key = f"model.layers.{i}.self_attn", layer_idx = i, kind = kind,
        hidden_size = cfg.hidden_size,
        num_heads = cfg.swa_num_q_heads if sl else cfg.num_q_heads,
        q_lora_rank = cfg.q_lora_rank, kv_lora_rank = cfg.kv_lora_rank,
        qk_nope_head_dim = cfg.swa_qk_nope_head_dim if sl else cfg.qk_nope_head_dim,
        qk_rope_head_dim = cfg.swa_qk_rope_head_dim if sl else cfg.qk_rope_head_dim,
        v_head_dim = cfg.swa_v_head_dim if sl else cfg.v_head_dim,
        rope_theta = cfg.rope_theta[kind], rms_norm_eps = cfg.rms_norm_eps,
        sliding_window = cfg.sliding_window,
        index_ratio = cfg.index_ratio, index_n_heads = cfg.index_n_heads, index_head_dim = cfg.index_head_dim,
        index_group_topk = cfg.index_group_topk, index_candidate_topk = cfg.index_candidate_topk,
        index_rope_theta = cfg.rope_theta["indexed"],
    )


def build_mlp(cfg, i: int):
    key = f"model.layers.{i}.mlp"
    if cfg.mlp_layer_types[i] == "dense":
        return HyV4DenseMLP(cfg, key, cfg.rms_norm_eps)
    return HyV4MoE(
        cfg, key, hidden_size = cfg.hidden_size, latent_size = cfg.routed_expert_hidden_size,
        intermediate_size = cfg.moe_intermediate_size,
        shared_intermediate_size = cfg.moe_intermediate_size * cfg.num_shared_experts,
        num_experts = cfg.num_experts, num_experts_per_tok = cfg.num_experts_per_tok,
        routed_scaling_factor = cfg.routed_scaling_factor, swiglu_limit = cfg.swiglu_limit,
        rms_norm_eps = cfg.rms_norm_eps,
    )


def build_engram(cfg, i: int) -> HyV4Engram | None:
    if i not in cfg.engram_layer_ids:
        return None
    return HyV4Engram(
        config = cfg, key = f"model.layers.{i}.engram_layer", layer_idx = i, hidden_size = cfg.hidden_size,
        hc_mult = cfg.hc_mult, ngram_size = cfg.engram_ngram_size, heads_per_ngram = cfg.engram_heads_per_ngram,
        head_dim = cfg.engram_head_dim, head_vocab_sizes = cfg.engram_head_vocab_sizes[i],
        pad_id = cfg.engram_pad_id, seed = cfg.engram_seed, fp8_rows = cfg.engram_fp8,
        masked_ids = cfg.engram_masked_ids, norm_eps = None,
    )


def build_head(cfg) -> HyV4Head:
    return HyV4Head(cfg, cfg.hc_mult, cfg.hidden_size, cfg.rms_norm_eps, cfg.hc_eps)


class HyV4RefLayer:

    def __init__(self, cfg, i: int):
        self.cfg = cfg
        self.i = i
        p = f"model.layers.{i}"
        hc = lambda site: IHyperConnection(cfg, f"{p}.{site}.hc_pre", cfg.hc_mult, cfg.hidden_size,
                                           cfg.hc_eps, cfg.rms_norm_eps, cfg.hc_magnitude)
        self.engram = build_engram(cfg, i)
        self.attn_hc = hc("hc_attn_layer")
        self.attn = build_attention(cfg, i)
        self.ffn_hc = hc("hc_mlp_layer")
        self.mlp = build_mlp(cfg, i)
        self.norm_keys = (f"{p}.input_layernorm.weight", f"{p}.post_attention_layernorm.weight")
        self.norms = None

    def modules(self):
        return [m for m in (self.engram, self.attn_hc, self.attn, self.ffn_hc, self.mlp) if m is not None]

    def load(self, device):
        for m in self.modules():
            m.load(device)
        stc = self.cfg.stc
        self.norms = [stc.get_tensor(k, device, allow_bf16 = True, no_defer = True, arena = False)
                      .to(torch.bfloat16).contiguous() for k in self.norm_keys]

    def unload(self):
        for m in self.modules():
            m.unload()
        self.norms = None

    def _collapse(self, hc: IHyperConnection, streams: torch.Tensor):
        """Reference HYV4FlashHyperConnection: (post fp32, collapsed in the streams' dtype)"""
        pre, post = hc.weights(streams)
        return post, torch.sum(pre.unsqueeze(-1) * streams, dim = 2).to(streams.dtype)

    def forward(self, streams: torch.Tensor, history: torch.Tensor, positions = None) -> torch.Tensor:
        """streams (b, s, H, D) BF16; history (b, ngram_size - 1 + s) ids, pad-filled in front (Engram ids: MM
        placeholders already <img_pad>, hy_v4_mrope.engram_ids); positions: rope positions (b, s), or P3
        (3, b, s) for an image prompt (gate MM-G1); None = 0 .. s - 1"""
        dtype = streams.dtype
        eps = self.cfg.rms_norm_eps
        if self.engram is not None:
            streams = streams + self.engram.delta(streams, history)
        residual = streams
        post, h = self._collapse(self.attn_hc, streams)
        b, s = h.shape[:2]
        if positions is None:
            positions = torch.arange(s, device = h.device).unsqueeze(0).expand(b, -1)
        h = self.attn.attend(hy_rms(h, self.norms[0], eps), positions)
        streams = (post.float().unsqueeze(-1) * h.float().unsqueeze(-2) + residual.float()).to(dtype)
        residual = streams
        post, h = self._collapse(self.ffn_hc, streams)
        h = self.mlp.mlp(hy_rms(h, self.norms[1], eps))
        return (post.float().unsqueeze(-1) * h.float().unsqueeze(-2) + residual.float()).to(dtype)
