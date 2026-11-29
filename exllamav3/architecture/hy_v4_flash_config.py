from __future__ import annotations
import os
import torch
from ..model.config import Config, no_default

# Hy4-flash (HYV4FlashForConditionalGeneration, tencent/Hy4-flash): text settings and the tensor
# key plan. Reference: transformers PR #50903 (models/hy_v4_flash, commit c2ec850) and the
# released checkpoint layout (model.layers.*, vit.*, model.dfly_layers.*).
#
# Layer kinds: "indexed" = DeepSeek-style sparse layers (config spelling deepseek_sparse_attention)
# with the compressed indexer, 32 heads, rope theta 1e7; "sliding" = 512-token window, 64 heads,
# rope theta 1e4. Engram ids in the config are 1-based (2, 12, 22, 32 -> layers 1, 11, 21, 31).

LAYER_KIND = {
    "deepseek_sparse_attention": "indexed",
    "indexed_attention": "indexed",
    "full_attention": "indexed",
    "sliding_attention": "sliding",
}


class HyV4FlashConfig(Config):
    arch_string = "HYV4FlashForConditionalGeneration"

    def __init__(self, directory: str, **kwargs):
        from .hy_v4_flash import HyV4FlashModel
        from .hy_v4_dfly import HyV4DFlyModel
        super().__init__(directory, {"text": HyV4FlashModel, "dfly": HyV4DFlyModel}, **kwargs)
        t = "text_config->"
        r = self.read_cfg

        # Shapes
        self.hidden_size = r(int, t + "hidden_size", no_default)
        self.num_hidden_layers = r(int, t + "num_hidden_layers", no_default)
        self.vocab_size = r(int, t + "vocab_size", no_default)
        self.rms_norm_eps = r(float, t + "rms_norm_eps", no_default)
        self.max_position_embeddings = r(int, t + "max_position_embeddings", 1048576)

        # Layer schedule
        types = r(list, t + "layer_types", no_default)[: self.num_hidden_layers]
        assert all(x in LAYER_KIND for x in types), f"HyV4Flash: unknown layer type in {set(types)}"
        self.layer_kinds = [LAYER_KIND[x] for x in types]
        self.mlp_layer_types = r(list, t + "mlp_layer_types", no_default)[: self.num_hidden_layers]
        assert all(x in ("dense", "sparse") for x in self.mlp_layer_types)

        # Attention (gated MLA with sinks and a sandwich norm)
        self.q_lora_rank = r(int, t + "q_lora_rank", no_default)
        self.kv_lora_rank = r(int, t + "kv_lora_rank", no_default)
        self.num_q_heads = r(int, t + "num_attention_heads", no_default)
        self.qk_nope_head_dim = r(int, t + "qk_nope_head_dim", no_default)
        self.qk_rope_head_dim = r(int, t + "qk_rope_head_dim", no_default)
        self.v_head_dim = r(int, t + "v_head_dim", no_default)
        self.swa_num_q_heads = r(int, t + "swa_num_attention_heads", no_default)
        self.swa_qk_nope_head_dim = r(int, t + "swa_qk_nope_head_dim", self.qk_nope_head_dim)
        self.swa_qk_rope_head_dim = r(int, t + "swa_qk_rope_head_dim", self.qk_rope_head_dim)
        self.swa_v_head_dim = r(int, t + "swa_v_head_dim", self.v_head_dim)
        self.sliding_window = r(int, t + "sliding_window", no_default)
        self.assert_cfg(bool, t + "gated_mla", True, True)
        self.assert_cfg(str, t + "gating_type", "elementwise", True)
        self.assert_cfg(bool, t + "learnable_sink", True, True)
        self.assert_cfg(bool, t + "sandwich_norm", True, True)
        self.assert_cfg(bool, t + "attention_bias", False, True)
        rope = r(dict, t + "rope_parameters", no_default)
        self.rope_theta = {}
        for name, p in rope.items():
            kind = LAYER_KIND[name]
            assert p.get("rope_type", "default") == "default", f"HyV4Flash: rope type {p.get('rope_type')}"
            self.rope_theta[kind] = float(p["rope_theta"])
            self.mrope_section = p.get("mrope_section")
        assert set(self.rope_theta) == {"indexed", "sliding"}
        # The model's head_dim for reporting is the unabsorbed q/k width
        self.head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.num_kv_heads = 1

        # Compressed indexer
        self.index_ratio = r(int, t + "compressed_indexer_compress_ratio", no_default)
        self.index_n_heads = r(int, t + "compressed_indexer_num_attention_heads", no_default)
        self.index_head_dim = r(int, t + "compressed_indexer_head_dim", no_default)
        self.index_group_topk = r(int, t + "compressed_indexer_group_topk", no_default)
        self.index_candidate_topk = r(int, t + "compressed_indexer_candidate_topk", no_default)
        # The reference derives the dense/sparse switch as group_topk * ratio (a property)
        assert self.index_candidate_topk == self.index_group_topk * self.index_ratio, \
            "compressed_indexer_candidate_topk must equal group_topk * compress_ratio"
        self.assert_cfg(str, t + "compressed_indexer_key_pooling", "gated", True)

        # Hyper-connections (iHC: pre/post only, no combine matrix)
        self.hc_mult = r(int, t + "hc_mult", no_default)
        self.hc_eps = r(float, t + "hc_eps", 1e-6)
        self.hc_magnitude = r(float, t + "hc_magnitude", 2.0)
        self.assert_cfg(bool, t + "enable_ihc", True, True)

        # MLP / MoE
        self.assert_cfg(str, t + "hidden_act", "silu", True)
        self.intermediate_size = r(int, t + "intermediate_size", no_default)
        self.moe_intermediate_size = r(int, t + "moe_intermediate_size", no_default)
        self.routed_expert_hidden_size = r(int, t + "routed_expert_hidden_size", no_default)
        self.num_experts = r(int, t + "n_routed_experts", no_default)
        self.num_experts_per_tok = r(int, t + "num_experts_per_tok", no_default)
        self.num_shared_experts = r(int, t + "n_shared_experts", 1)
        self.routed_scaling_factor = r(float, t + "routed_scaling_factor", 1.0)
        self.swiglu_limit = r(float, t + "swiglu_limit", 0.0)
        self.assert_cfg(bool, t + "moe_router_use_sigmoid", True, True)
        self.assert_cfg(bool, t + "moe_router_enable_expert_bias", True, True)
        self.assert_cfg(bool, t + "norm_topk_prob", True, True)
        assert r(int, t + "n_group", 1) == 1 and r(int, t + "topk_group", 1) == 1, \
            "HyV4Flash: group-limited routing is not supported"
        # 16-bit Linears take the small-M fp16 GEMV (ext.hgemv_small) for 1-row (bsz 1 decode)
        # inputs: faster than cuBLAS on 15 of the 17 shapes, equal on 2 (G1, RTX PRO 6000)
        self.fp16_small_m_gemv = 1

        # Engram
        self.engram_layer_ids = [i - 1 for i in r(list, t + "engram_layer_ids", [])]
        self.engram_ngram_size = r(int, t + "engram_max_ngram_size", no_default)
        self.engram_n_embed_per_ngram = r(int, t + "engram_n_embed_per_ngram", no_default)
        self.engram_heads_per_ngram = r(int, t + "engram_n_head_per_ngram", no_default)
        self.engram_head_dim = self.engram_n_embed_per_ngram // self.engram_heads_per_ngram
        self.engram_pad_id = r(int, t + "engram_pad_id", no_default)
        self.engram_seed = r(int, t + "engram_seed", 0)
        self.engram_fp8 = r(bool, t + "engram_fp8_embedding", True)
        # Positions holding these ids own no n-gram: the Engram output is zero there (reference
        # build_engram_inputs: image, video and the Engram pad id)
        self.image_token_id = r(int, "image_token_id", None)
        self.video_token_id = r(int, "video_token_id", None)
        self.engram_masked_ids = [
            x for x in (self.engram_pad_id, self.image_token_id, self.video_token_id) if x is not None
        ]
        sizes = r(dict, t + "engram_layer_head_vocab_sizes", no_default)
        self.engram_head_vocab_sizes = {int(k) - 1: [s for order in v for s in order] for k, v in sizes.items()}

        # Head
        self.lm_head_fp32 = r(bool, t + "enable_lm_head_fp32", False)
        self.tie_word_embeddings = r(bool, "tie_word_embeddings", False)

        # DFly2 drafter (top-level dfly_* keys, tensors model.dfly_layers.*; component "dfly",
        # hy_v4_dfly.py). Block = bonus token + num_speculative_tokens masks. Field reads only: the
        # drafter checks what it supports when it is built (HyV4DFlyModel), a text load never does
        self.dfly_num_layers = r(int, "dfly_num_hidden_layers", 0)
        self.dfly_target_layers = r(list, "dfly_target_kv_layers", [])
        self.dfly_mask_token_id = r(int, "dfly_mask_token_id", 0)
        spec = self.config_dict.get("speculative_config") or {}
        self.dfly_block_size = int(spec.get("num_speculative_tokens", 5)) + 1
        # The Generator's DFlash-family draft path sizes its block table by config.block_size (as
        # DeepSeek-V4 + DSpark). DFly2 writes at most window + 1 rows (it drafts at the window)
        self.block_size = self.dfly_block_size

        # Sliding-window ring (hy_v4_ring.py), read once here and fixed at model construction:
        # EXL3_HY4_RING unset/0 (today), 1 (ring), shadow, dual (proof arms); EXL3_HY4_RING_CANARY=1
        self.hy4_ring = os.environ.get("EXL3_HY4_RING") or "0"
        if self.hy4_ring not in ("0", "1", "shadow", "dual"):
            # an error, not an assert: under python -O a wrong value would run as an unnamed arm
            raise ValueError(f"EXL3_HY4_RING={self.hy4_ring}: 0, 1, shadow or dual")
        self.hy4_ring_canary = (os.environ.get("EXL3_HY4_RING_CANARY") or "0") != "0"

        # P1 (docs/tp2-design.md 6.3): EXL3_HY4_PIPE_PREFILL=1 lets a layer-split Generator pipeline its
        # prefill with the DFly2 drafter attached (cap draft_prefill_noop). Default off until gate P1-G
        # passes. Empty counts as unset
        self.hy4_pipe_prefill = (os.environ.get("EXL3_HY4_PIPE_PREFILL") or "0") != "0"

        # Vision tower (vit.*, component "vision", docs/vision-design.md 2.1). Opt-in only (ruling D5):
        # Config.from_directory(..., enable_vision = True) or EXL3_HY4_VISION=1; never from file presence.
        # Enabled on a checkpoint without the tower: an error, not a text-only load
        self.hy4_vision = None
        want = kwargs.get("enable_vision")
        if want is None:
            want = (os.environ.get("EXL3_HY4_VISION") or "0") != "0"
        if want:
            if not self.stc.has_tensor("vit.embeddings.patch_embedding.weight"):
                raise ValueError(f"{directory}: vision enabled, but the checkpoint has no vit.* tensors "
                                 f"(vision sidecar missing)")
            from .hy_v4_flash_vision import HyV4FlashVisionModel, read_hy4_vision_config
            self.hy4_vision = read_hy4_vision_config(self)
            self.model_classes["vision"] = HyV4FlashVisionModel

    def default_max_position_embeddings(self):
        return 1048576


def text_tensor_plan(cfg: HyV4FlashConfig) -> dict[str, tuple]:
    """Every text-model checkpoint tensor the port loads, with its expected shape. Gate G0
    checks this plan against the checkpoint: each tensor mapped once, shapes equal."""
    H, D = cfg.hc_mult, cfg.hidden_size
    plan = {
        "model.embed_tokens.weight": (cfg.vocab_size, D),
        "model.norm.weight": (D,),
        "lm_head.weight": (cfg.vocab_size, D),
        "model.hc_head.hc_head_fn": (H, H * D),
        "model.hc_head.hc_head_base": (H,),
        "model.hc_head.hc_head_scale": (1,),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        sliding = cfg.layer_kinds[i] == "sliding"
        nh = cfg.swa_num_q_heads if sliding else cfg.num_q_heads
        nope = cfg.swa_qk_nope_head_dim if sliding else cfg.qk_nope_head_dim
        rope = cfg.swa_qk_rope_head_dim if sliding else cfg.qk_rope_head_dim
        vd = cfg.swa_v_head_dim if sliding else cfg.v_head_dim
        a = f"{p}.self_attn"
        plan.update({
            f"{p}.input_layernorm.weight": (D,),
            f"{p}.post_attention_layernorm.weight": (D,),
            f"{a}.q_a_proj.weight": (cfg.q_lora_rank, D),
            f"{a}.q_a_layernorm.weight": (cfg.q_lora_rank,),
            f"{a}.q_b_proj.weight": (nh * (nope + rope), cfg.q_lora_rank),
            f"{a}.kv_a_proj_with_mqa.weight": (cfg.kv_lora_rank + rope, D),
            f"{a}.kv_a_layernorm.weight": (cfg.kv_lora_rank,),
            f"{a}.kv_b_proj.weight": (nh * (nope + vd), cfg.kv_lora_rank),
            f"{a}.linear_gate.weight": (nh * vd, D),
            f"{a}.o_proj.weight": (D, nh * vd),
            f"{a}.post_proj_norm.weight": (D,),
            f"{a}.learnable_sink_param": (nh,),
        })
        for site in ("hc_attn_layer", "hc_mlp_layer"):
            plan.update({
                f"{p}.{site}.hc_pre.hc_fn": (2 * H, H * D),
                f"{p}.{site}.hc_pre.hc_base": (2 * H,),
                f"{p}.{site}.hc_pre.hc_scale": (2,),
            })
        if not sliding:
            c, ih = f"{a}.compressed_indexer", cfg.index_head_dim
            plan.update({
                f"{c}.query_projection.weight": (cfg.index_n_heads * ih, cfg.q_lora_rank),
                f"{c}.head_weight_projection.weight": (cfg.index_n_heads, D),
                f"{c}.token_key_projection.weight": (ih, D),
                f"{c}.token_key_norm.weight": (ih,),
                f"{c}.key_value_projection.weight": (ih, ih),
                f"{c}.key_gate_projection.weight": (ih, ih),
                f"{c}.key_norm.weight": (ih,),
                f"{c}.intra_group_ape": (cfg.index_ratio, ih),
            })
        m = f"{p}.mlp"
        if cfg.mlp_layer_types[i] == "dense":
            plan.update({
                f"{m}.gate_proj.weight": (cfg.intermediate_size, D),
                f"{m}.up_proj.weight": (cfg.intermediate_size, D),
                f"{m}.down_proj.weight": (D, cfg.intermediate_size),
                f"{m}.post_fc2_norm.weight": (D,),
            })
        else:
            E, L, I = cfg.num_experts, cfg.routed_expert_hidden_size, cfg.moe_intermediate_size
            S = cfg.moe_intermediate_size * cfg.num_shared_experts
            plan.update({
                f"{m}.gate.weight": (E, D),
                f"{m}.gate.e_score_correction_bias": (E,),
                f"{m}.routed_expert_down_proj.weight": (L, D),
                f"{m}.routed_expert_up_proj.weight": (D, L),
                f"{m}.experts.gate_up_proj": (E, 2 * I, L),
                f"{m}.experts.down_proj": (E, L, I),
                f"{m}.shared_experts.gate_proj.weight": (S, D),
                f"{m}.shared_experts.up_proj.weight": (S, D),
                f"{m}.shared_experts.down_proj.weight": (D, S),
                f"{m}.combine_output_norm.weight": (D,),
            })
        if i in cfg.engram_layer_ids:
            e = f"{p}.engram_layer"
            sizes = cfg.engram_head_vocab_sizes[i]
            esize = (cfg.engram_ngram_size - 1) * cfg.engram_n_embed_per_ngram
            plan.update({
                f"{e}.multi_head_embedding.embedding.weight": (sum(sizes), cfg.engram_head_dim),
                f"{e}.lookup_table": None,          # int32 token map; length checked separately
                f"{e}.value_proj.weight": (D, esize),
                f"{e}.value_proj.bias": (D,),
                f"{e}.unified_pre_gamma": (D,),
            })
            for h in range(len(sizes)):
                plan[f"{e}.lookup_per_head_norms.{h}.weight"] = (cfg.engram_head_dim,)
            for h in range(H):
                plan.update({
                    f"{e}.key_projs.{h}.weight": (D, esize),
                    f"{e}.key_projs.{h}.bias": (D,),
                    f"{e}.norm_key.{h}.weight": (D,),
                    f"{e}.norm_query.{h}.weight": (D,),
                    f"{e}.unified_per_hc_scales.{h}": (D,),
                })
    return plan


# Checkpoint parts outside the text plan: the vision tower (component "vision", opt-in) and the DFly2 drafter
# (component "dfly")
NON_TEXT_PREFIXES = ("vit.", "model.dfly_layers.")
