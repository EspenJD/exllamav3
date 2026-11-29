from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from ...model.config import Config
from ...util.device_copy import to_device
from .. import Module, Linear, RMSNorm, GatedMLP
from .hy_v4_mla import HyV4MLA

# DFly2, the drafter built into the Hy4-flash checkpoint (model.dfly_layers.*): modules.
# Design: ~/ai/hy4-flash-port/docs/dfly2-design.md (P3); formulas: docs/dfly2-facts.md A4/A5;
# torch reference: tests/dfly_ref.py. Weights are the checkpoint's BF16 tensors loaded as FP16
# Linears (qmap None, not quantized); activations FP16, the residual stream and norms' math FP32.
# The drafter has no cache of its own: draft layer i writes its block rows into, and reads the
# history from, the cache layer of TARGET layer L[i].

K_TILE = 128                                 # draft index width is padded to a multiple of this


class HyV4DFlyAttention(HyV4MLA):
    """Draft attention of layer i: absorbed MLA with sinks, the element-wise output gate and
    post_proj_norm, as a target indexed layer but with kind "dfly" (no indexer). For a block of
    n rows at positions a..a+n-1 per sequence it writes the rows' latent and rope key into the
    cache layer of target layer target_layer_idx, then row j attends to the target's selection
    S at a - 1 (filtered to t < a) plus the block rows a..a+j. No target query reads those rows
    before the target writes them: a decode or verify row appends its own position first and
    reads only positions <= it (a shorter verify or none leaves rows above the K/V position,
    which the next target row at that position overwrites)."""

    def __init__(self, config: Config, key: str, draft_idx: int, target_layer_idx: int):
        super().__init__(
            config = config, key = key, layer_idx = target_layer_idx, kind = "dfly",
            hidden_size = config.hidden_size, num_q_heads = config.num_q_heads,
            q_lora_rank = config.q_lora_rank, kv_lora_rank = config.kv_lora_rank,
            qk_nope_head_dim = config.qk_nope_head_dim, qk_rope_head_dim = config.qk_rope_head_dim,
            v_head_dim = config.v_head_dim, rope_theta = config.rope_theta["indexed"],
            rms_norm_eps = config.rms_norm_eps, qmap = None, out_dtype = torch.float,
        )
        self.draft_idx = draft_idx
        self.target_layer_idx = target_layer_idx
        # Never a cache module of its own (a Cache built on the drafter allocates nothing here)
        self.caps.pop("kv_cache", None)

    @staticmethod
    def draft_indices(S: torch.Tensor, a: torch.Tensor, n: int) -> torch.Tensor:
        """S (bsz, K) int32, the target selection at a - 1 (-1 padded); a (bsz,) int32 -> (bsz * n,
        K_pad) int32: row j holds S filtered to 0 <= t < a, then a..a+j, -1 elsewhere (dsa_attn
        skips -1 entries anywhere). K_pad = K + n rounded up to K_TILE (2176 for 2048 + 6)."""
        bsz, K = S.shape
        a = a.to(device = S.device, dtype = S.dtype)
        j = torch.arange(n, device = S.device, dtype = S.dtype)
        blk = (a[:, None, None] + j[None, None, :]).expand(bsz, n, n)
        blk = torch.where(j[None, None, :] <= j[None, :, None], blk, -1)
        k_pad = -(-(K + n) // K_TILE) * K_TILE
        idx = torch.full((bsz, n, k_pad), -1, dtype = torch.int32, device = S.device)
        idx[:, :, :K] = torch.where((S >= 0) & (S < a[:, None]), S, -1)[:, None]
        idx[:, :, K: K + n] = blk
        return idx.view(bsz * n, k_pad)

    def draft_forward(self, u: torch.Tensor, params: dict) -> torch.Tensor:
        """u (bsz, n, D) FP16, the input-normed block rows -> (bsz, n, D) FP32. params: "cache" (the
        TARGET cache), "dfly_bt" (bsz, pages) int32, "dfly_a" (bsz,) int32 = position of row 0,
        "dfly_snap" {target layer: (bsz, K) int32}, optional "dfly_delta" (bsz,) int32 = the rows'
        3D M-RoPE delta (image prompts, VM7: every block row sits past the prompt, a >= L, so its
        rope position is slot + delta on all planes); tensors on any device"""
        from ..attention_fn.dsa_triton import dsa_attn
        from ..attention_fn.mla_triton import mla_kv_append
        bsz, n, _ = u.shape
        dev = u.device
        layer = params["cache"].layers[self.target_layer_idx, 0]
        # Block table, positions and per-row table once per device and pass (params["dfly_dev"],
        # reset by HyV4DFlyModel.forward)
        memo = params.setdefault("dfly_dev", {})
        t = memo.get((dev, n))
        if t is None:
            bt = to_device(params["dfly_bt"], dev).to(torch.int32).contiguous()
            a = to_device(params["dfly_a"], dev).to(torch.int32).contiguous()
            rpos = a.long()[:, None] + torch.arange(n, device = dev)[None]
            dl = params.get("dfly_delta")
            if dl is not None:
                rpos = rpos + to_device(dl, dev).long()[:, None]
            t = memo[(dev, n)] = (bt, a, rpos, bt.repeat_interleave(n, dim = 0))
        bt, a, rpos, bt_rows = t
        S = to_device(params["dfly_snap"][self.target_layer_idx], dev)
        q_packed, _, ckv, k_pe = self._project(u, {}, rpos)
        mla_kv_append(ckv.contiguous(), k_pe.contiguous(), layer.k, layer.v, bt, a)
        idx = self.draft_indices(S, a, n)
        page = layer.k.shape[1]
        o_lat = dsa_attn(q_packed, layer.k, layer.v, bt_rows, sinks = self.sinks,
                         indices = idx, k_len = idx.shape[1], pool_len = bt.shape[1] * page,
                         scale = self.sm_scale, page_size = page, out_latent = True)
        return self._output(o_lat, u, {})

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        y = self.draft_forward(x.half(), params)
        return y if out_dtype is None else y.to(out_dtype)


class HyV4DFlyBlock(Module):
    """One pre-norm draft layer: h += attn(input_layernorm(h)); h += mlp(post_attention_layernorm(h))
    (SwiGLU 3072 -> 9216 -> 3072, no clamp, no post-norm, no hyper-connection streams)"""

    def __init__(self, config: Config, key: str, draft_idx: int, target_layer_idx: int, intermediate_size: int):
        super().__init__(config, key, None)
        eps = config.rms_norm_eps
        self.layer_idx = target_layer_idx
        self.attn_norm = RMSNorm(config, f"{key}.input_layernorm", eps, out_dtype = torch.half)
        self.attn = HyV4DFlyAttention(config, f"{key}.self_attn", draft_idx, target_layer_idx)
        self.mlp_norm = RMSNorm(config, f"{key}.post_attention_layernorm", eps, out_dtype = torch.half)
        self.mlp = GatedMLP(
            config = config, key = f"{key}.mlp", hidden_size = config.hidden_size,
            intermediate_size = intermediate_size, key_up = "up_proj", key_gate = "gate_proj",
            key_down = "down_proj", qmap = None, out_dtype = torch.float, interm_dtype = torch.half,
            intermediate_split_size = None, activation_fn = "silu",
        )
        for m in (self.attn_norm, self.attn, self.mlp_norm, self.mlp):
            self.register_submodule(m)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        h = x.float()
        h = h + self.attn.draft_forward(self.attn_norm.forward(h, params, out_dtype = torch.half), params)
        h = h + self.mlp.forward(self.mlp_norm.forward(h, params, out_dtype = torch.half), params).float()
        return h

    @override
    def optimizer_targets(self):
        return []


class HyV4DFlyFusion(Module):
    """slot0 MTP fusion on the block's row 0: x0 + gate * eh_proj(cat(enorm(x0), hnorm(h_t)))"""

    def __init__(self, config: Config, key: str):
        super().__init__(config, key, None)
        D, eps = config.hidden_size, config.rms_norm_eps
        self.enorm = RMSNorm(config, f"{key}.enorm", eps, out_dtype = torch.half)
        self.hnorm = RMSNorm(config, f"{key}.hnorm", eps, out_dtype = torch.half)
        self.eh_proj = Linear(config, f"{key}.eh_proj", 2 * D, D, qmap = None, out_dtype = torch.float)
        for m in (self.enorm, self.hnorm, self.eh_proj):
            self.register_submodule(m)
        self.gate = None

    @override
    def load(self, device, **kwargs):
        super().load(device, **kwargs)
        self.gate = self.config.stc.get_tensor(f"{self.key}.gate", device, allow_bf16 = True, no_defer = True,
                                               arena = False).float().contiguous()

    @override
    def unload(self):
        super().unload()
        self.gate = None

    @override
    def get_tensors(self):
        t = super().get_tensors()
        if self.gate is not None:
            t[f"{self.key}.gate"] = self.gate
        return t

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """x (bsz, D) row 0 (FP32), params["dfly_hidden"] (bsz, D) the target hidden -> (bsz, D) FP32"""
        h = to_device(params["dfly_hidden"], x.device)
        v = torch.cat((self.enorm.forward(x, params, out_dtype = torch.half),
                       self.hnorm.forward(h, params, out_dtype = torch.half)), dim = -1)
        return x.float() + self.gate * self.eh_proj.forward(v[:, None], params)[:, 0].float()

    @override
    def optimizer_targets(self):
        return []


class HyV4DFlyCorrection(Module):
    """Hidden correction before the head, per draft row k:
    c = z + down(silu(gate(v)) * up(v)), v = cat(hidden_norm(z), embed_norm(E(prev)))"""

    def __init__(self, config: Config, key: str):
        super().__init__(config, key, None)
        D, eps = config.hidden_size, config.rms_norm_eps
        self.hidden_norm = RMSNorm(config, f"{key}.hidden_norm", eps, out_dtype = torch.half)
        self.embed_norm = RMSNorm(config, f"{key}.embed_norm", eps, out_dtype = torch.half)
        self.gate_proj = Linear(config, f"{key}.gate_proj", 2 * D, D, qmap = None, out_dtype = torch.half)
        self.up_proj = Linear(config, f"{key}.up_proj", 2 * D, D, qmap = None, out_dtype = torch.half)
        self.down_proj = Linear(config, f"{key}.down_proj", D, D, qmap = None, out_dtype = torch.float)
        for m in (self.hidden_norm, self.embed_norm, self.gate_proj, self.up_proj, self.down_proj):
            self.register_submodule(m)

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """x (bsz, D) FP16 final-normed draft row, params["dfly_prev_emb"] (bsz, D) FP16 -> (bsz, D) FP32"""
        e = to_device(params["dfly_prev_emb"], x.device)
        v = torch.cat((self.hidden_norm.forward(x, params, out_dtype = torch.half),
                       self.embed_norm.forward(e, params, out_dtype = torch.half)), dim = -1)[:, None]
        g = self.gate_proj.forward(v, params)
        u = self.up_proj.forward(v, params)
        act = (F.silu(g.float()) * u.float()).half()
        return x.float() + self.down_proj.forward(act, params)[:, 0].float()

    @override
    def optimizer_targets(self):
        return []


class HyV4DFlyEmbed(Module):
    """FP16 device copy of the target's token embedding (model.embed_tokens, 742 MB), so every
    draft-pass gather (bonus, mask and each drafted token) runs on the device with no host round
    trip (design decision 4). Loaded with the head."""

    def __init__(self, config: Config, key: str = "model.embed_tokens"):
        super().__init__(config, key, None)
        self.weight = None

    @override
    def load(self, device, **kwargs):
        self.device = device
        self.weight = self.config.stc.get_tensor(f"{self.key}.weight", device, allow_bf16 = True, float2half = True,
                                                 no_defer = True, arena = False).half().contiguous()

    @override
    def unload(self):
        self.device = None
        self.weight = None

    @override
    def weights_numel(self):
        return self.config.vocab_size * self.config.hidden_size

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        """ids (...) long -> (..., D) FP16"""
        return F.embedding(to_device(x, self.device).long(), self.weight)

    @override
    def optimizer_targets(self):
        return []
