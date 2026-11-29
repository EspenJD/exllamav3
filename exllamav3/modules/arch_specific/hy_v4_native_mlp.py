from __future__ import annotations
from typing_extensions import override
import os
import torch
from ..module import Module
from ..rmsnorm import RMSNorm
from ..mlp import GatedMLP
from ..block_sparse_mlp import BlockSparseMLP
from ...model.config import Config
from ...model.model_tp_alloc import TPAllocation
from ...model.model_tp_plan import check_plan_matches
from . import hy_v4_tp_audit as tpa_
from .hy_v4_tp_audit import (  # noqa: F401  (re-exported: the TP2-A gates import them from here)
    TP_AUDIT_FIELDS, FP16_MAX, FP16_MIN_NORMAL, tp_audit, mp_tp_audit, tp_audit_verdict,
)

# Hy4-flash MLP sublayer on exllamav3's own MLP modules (fast path, quantizable). Reference:
# transformers models/hy_v4_flash HYV4FlashMLP / HYV4FlashMoE (c2ec850).
#
# Both MLP kinds end in a "sandwich" RMSNorm on the sublayer output, which no stock module has:
#   dense (layer 0):   post_fc2_norm(down(silu(gate(x)) * up(x)))
#   sparse (1..41):    combine_output_norm(latent_out(sum_k w_k * expert_k(latent_in(x))) + shared(x))
# HyV4NormedMLP is that norm around a GatedMLP or a BlockSparseMLP. The inner module returns
# FP32 (exl3 convention); the norm keeps FP32 for the stream update.
#
# Sparse layer mapping onto BlockSparseMLP:
#   latent MoE: routed_expert_down_proj (D -> L), routed_expert_up_proj (L -> D), experts at L
#   experts: fused checkpoint tensors experts.gate_up_proj (E, 2I, L) [gate rows first] and
#     experts.down_proj (E, L, I), both (out, in) per expert
#   router "ds3": FP32 logits, sigmoid, + e_score_correction_bias for the choice, top k of one
#     group, weights = unbiased scores normalized, x routed_scaling_factor
#   act_limit = swiglu_limit: up clamped to +-limit, silu(gate) clamped to max limit. The
#     reference clamps the gate before silu: silu(min(g, 10)) <= 9.99955 against
#     min(silu(g), 10) <= 10. The two differ only for g > 10, by at most 4.6e-4 absolute, which
#     is below FP16 resolution at 10 (0.0078)
#   shared expert: full width, no clamp (the reference clamps the routed experts only)
#
# Tensor parallel (TP2, docs/tp2-design.md section 2): the inner module splits its channels evenly over the
# ranks (dense L0 13,824 -> 6,912 per rank; MoE 1,536 -> 768 = 6 x 128 per rank with moe_tensor_split; the
# shared expert whole on one rank) and is imported without its own reduction. The sandwich norm is nonlinear,
# so it runs after the reduction, on the complete sum: hy_v4_tp_audit.fp16_reduce (FP16 partials, TR5; the
# TP audit counters of M5 / M9 / S6, the field list and the rules are there).
#
# MoE routing under TP (EXL3_HY4_TP_REP_ROUTE, read at the TP export): "1" (default) every rank holds the ds3
# router and routes for itself on the rank-identical residual stream: no selection broadcast, 82 collectives
# fewer per decode step (41 layers x int64 ids + FP16 weights). "0" keeps the broadcast from the output rank
# (the TP2-A arm, for the A/B). Rank identity of routing_ds3 (block_sparse_mlp_routing.py), given bit-identical
# input rows and the same gate / e_score_correction_bias bytes on every rank:
#   bsz 1     ext.routing_gemv_f32: fixed-order FP32 FMA chain + shuffle tree, no atomics
#   bsz > 1   torch.matmul FP32 (cuBLAS SGEMM; TF32 off unless the process enables it): bit-wise reproducible
#             on GPUs of the same architecture and SM count with the same library and operands (cuBLAS
#             contract, atomics mode off): both ranks are RTX PRO 6000 (SM120, 188 SMs) in one process tree
#   select    ext.routing_ds3_group: sigmoid, + bias, group scores, fixed-order warp top-k; a tie goes to the
#             lowest expert (and group) index, so identical inputs break a tie the same way on every rank (a
#             tie can still break differently from the PP2 run when the logits differ there)
#   weights   unbiased scores / their sum x routed_scaling_factor, FP16
# The bsz > 1 matmul is the one rank-identity assumption the code cannot prove by construction: gate G1 checks
# it (EXL3_TP_ROUTING_CHECK=1, block_sparse_mlp.py: every rank routes AND the output rank's selection is
# broadcast, compared and used; mp_routing_check reads the counts, pass = zero mismatches, weight max diff 0).
#
# coop_ksplit_b (EXL3_HY4_COOP_KSPLIT_B, default 2, read at model construction): the MoE down stage's k-split at
# bsz 1. 2 is the measured PP2 win (P7); a TP rank holds 768 of the 1,536 expert channels, so the G7 A/B may
# want 1. Unset keeps PP2 exactly as it was.
COOP_KSPLIT_B = int(os.environ.get("EXL3_HY4_COOP_KSPLIT_B") or 2)


def tp_rep_route() -> bool:
    v = os.environ.get("EXL3_HY4_TP_REP_ROUTE") or "1"
    if v not in ("0", "1"):
        raise ValueError(f"EXL3_HY4_TP_REP_ROUTE={v!r}: 0 or 1")
    return v == "1"


class HyV4NormedMLP(Module):

    tp_audit_kind = "mlp"

    def __init__(self, config: Config | None, key: str, mlp: GatedMLP | BlockSparseMLP, norm: RMSNorm):
        super().__init__(config = config, key = key, qmap = None)
        self.mlp = mlp
        self.norm = norm
        self.register_submodule(mlp)
        self.register_submodule(norm)
        self.num_slices = mlp.num_slices
        self.out_dtype = torch.float
        self.tp_reduce = False
        self.tp_contrib = True
        self.tp_audit_acc = None

    @override
    def optimizer_targets(self):
        return self.mlp.optimizer_targets()

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        y = self.mlp.forward(x, params)
        od = out_dtype or self.out_dtype
        if self.tp_reduce:
            return tpa_.fp16_reduce_rmsnorm(
                self, y, params["backend"], self.norm, params,
                out_dtype = od, contrib = self.tp_contrib,
                count_partial = self.tp_owner in (None, self.device),
            )
        return self.norm.forward(y, params, out_dtype = od)

    def enable_tp_audit(self):
        tpa_.enable_tp_audit(self)

    def reset_tp_audit(self):
        tpa_.reset_tp_audit(self)

    def get_tp_audit(self) -> dict | None:
        return tpa_.get_tp_audit(self)

    def _tp_keys(self) -> list[str]:
        keys = [self.mlp.key]
        sh = getattr(self.mlp, "shared_experts", None)
        if sh is not None:
            keys.append(sh.key)
        return keys

    @override
    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        sparse = isinstance(self.mlp, BlockSparseMLP)
        opts = dict(options)
        if sparse:
            opts["moe_tensor_split"] = options.get("moe_tensor_split", True)
        tpa = self.mlp.make_tp_allocation(opts)
        # Equal halves (TR2: the shard table then holds two shards of the same width on any two cards);
        # the shared expert stays whole on one rank
        tpa[0].even_split = True
        for t in tpa[1:]:
            t.max_devices = 1
        return tpa + self.norm.make_tp_allocation(options)

    @override
    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": HyV4NormedMLP,
            "key": self.key,
            "keys": self._tp_keys(),
            "mlp": self._export_mlp(plan, producer),
            "norm": self.norm.tp_export(plan, producer),
        }

    def _export_mlp(self, plan, producer) -> dict:
        e = self.mlp.tp_export(plan, producer)
        if isinstance(self.mlp, BlockSparseMLP):
            e["replicate_routing"] = tp_rep_route()
        return e

    @staticmethod
    def tp_import(local_context, exported, plan, **kwargs):
        device = local_context["device"]
        table = local_context.get("shard_table")
        if table is not None:
            for k in exported["keys"]:
                if k in table:
                    check_plan_matches(table, k, device, plan[k])
        mlp = exported["mlp"]["cls"].tp_import(local_context, exported["mlp"], plan, skip_reduction = True)
        norm = exported["norm"]["cls"].tp_import(local_context, exported["norm"], plan)
        module = HyV4NormedMLP(None, exported["key"], mlp, norm)
        module.device = device
        if isinstance(mlp, BlockSparseMLP):
            module.tp_contrib = (mlp.intermediate_size > 0 and mlp.num_local_experts > 0) or \
                                mlp.shared_experts is not None
        else:
            module.tp_contrib = mlp.num_slices > 0
        module.tp_reduce = True
        module.tp_owner = Module.tp_single_owner(local_context, *exported["keys"])
        if os.environ.get("EXL3_HY4_TP_AUDIT", "0") != "0":
            module.enable_tp_audit()
        return module


def mp_routing_check(local_context: dict, reset: bool = False) -> dict:
    """TP worker command: this rank's EXL3_TP_ROUTING_CHECK counts (block_sparse_mlp._routing_check_stats) per
    row class (bsz1 / decode / prefill): rows compared, selection mismatches, weight max diff, layers; None
    when the check is off. Gate G1 reads it per rank (pass: zero mismatches, weight max diff 0). reset zeroes
    the counts in place (the keys stay, so the exit report is not registered twice)"""
    from .. import block_sparse_mlp as bsm
    if not bsm._routing_check:
        return {"device": local_context["device"], "routing_check": None}
    out = {}
    for (_, cls), v in bsm._routing_check_stats.items():
        o = out.setdefault(cls, {"rows": 0, "sel_mismatch": 0, "w_maxdiff": 0.0, "calls": 0, "layers": 0})
        o["rows"] += v["rows"]; o["sel_mismatch"] += v["sel_mismatch"]; o["calls"] += v["calls"]
        o["w_maxdiff"] = max(o["w_maxdiff"], v["w_maxdiff"]); o["layers"] += 1
    if reset:
        for v in bsm._routing_check_stats.values():
            v.update(rows = 0, sel_mismatch = 0, w_maxdiff = 0.0, calls = 0)
    return {"device": local_context["device"], "routing_check": out}


def build_dense_mlp(cfg, i: int) -> HyV4NormedMLP:
    key = f"model.layers.{i}.mlp"
    return HyV4NormedMLP(
        cfg, f"{key}.normed",
        GatedMLP(
            config = cfg,
            key = key,
            hidden_size = cfg.hidden_size,
            intermediate_size = cfg.intermediate_size,
            key_up = "up_proj",
            key_gate = "gate_proj",
            key_down = "down_proj",
            activation_fn = "silu",
            qmap = "block.mlp",
            interm_dtype = torch.half,
            out_dtype = torch.float,
            select_hq_bits = 1,
        ),
        RMSNorm(cfg, f"{key}.post_fc2_norm", cfg.rms_norm_eps, out_dtype = torch.float),
    )


def build_sparse_mlp(cfg, i: int) -> HyV4NormedMLP:
    key = f"model.layers.{i}.mlp"
    return HyV4NormedMLP(
        cfg, f"{key}.normed",
        BlockSparseMLP(
            config = cfg,
            key = key,
            hidden_size = cfg.hidden_size,
            intermediate_size = cfg.moe_intermediate_size,
            num_experts = cfg.num_experts,
            num_experts_per_tok = cfg.num_experts_per_tok,
            latent_size = cfg.routed_expert_hidden_size,
            key_latent_in = "routed_expert_down_proj",
            key_latent_out = "routed_expert_up_proj",
            latent_hq_bits = 2,
            key_up = "experts.{expert_idx}.up_proj",
            key_gate = "experts.{expert_idx}.gate_proj",
            key_down = "experts.{expert_idx}.down_proj",
            key_gate_up_split = "experts.gate_up_proj",
            key_down_split = "experts.down_proj",
            transpose_fused_weights = False,
            key_routing_gate = "gate",
            key_e_score_bias = "gate.e_score_correction_bias",
            activation_fn = "silu",
            act_limit = cfg.swiglu_limit,
            qmap = "block.mlp",
            interm_dtype = torch.half,
            out_dtype = torch.float,
            router_type = "ds3",
            routed_scaling_factor = cfg.routed_scaling_factor,
            n_group = 1,
            topk_group = 1,
            # 1536-wide experts: the wide tile wins both stages on Blackwell too (P7 sweep
            # 2026-11-18: K8 bsz 1 stage a 72.7 -> 60.9 us, bsz 8 308.5 -> 218.1 us per layer)
            coop_wide = (1, 1),
            # bsz 1 (top-16): the down stage is 192 blocks on 188 SMs, one wave plus a 4-block
            # tail behind kernel A's last wave; a 2-way k-split halves that tail (P7 2026-11-18:
            # coop span K8 82.2 -> 76.3 us, K5 67.7 -> 63.9 us per layer; bsz >= 2 keeps the rule)
            coop_ksplit_b = COOP_KSPLIT_B,
            # Shared expert on a side stream, overlapped with the routed experts' kernels
            shared_overlap = True,
            shared_experts = GatedMLP(
                config = cfg,
                key = f"{key}.shared_experts",
                hidden_size = cfg.hidden_size,
                intermediate_size = cfg.moe_intermediate_size * cfg.num_shared_experts,
                key_up = "up_proj",
                key_gate = "gate_proj",
                key_down = "down_proj",
                activation_fn = "silu",
                qmap = "block.mlp",
                interm_dtype = torch.half,
                out_dtype = torch.float,
                select_hq_bits = 2,
            ),
        ),
        RMSNorm(cfg, f"{key}.combine_output_norm", cfg.rms_norm_eps, out_dtype = torch.float),
    )


def build_native_mlp(cfg, i: int) -> HyV4NormedMLP:
    return build_dense_mlp(cfg, i) if cfg.mlp_layer_types[i] == "dense" else build_sparse_mlp(cfg, i)
