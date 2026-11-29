from __future__ import annotations
from typing_extensions import override
import torch
import torch.nn.functional as F
from ..module import Module
from ...model.config import Config
from ...ext import exllamav3_ext as ext
from ..hyperconnections import hc_flush, HC_MAX_ROWS
from . import hy_v4_fused as fz

# Hy4-flash "independent hyper-connection" (iHC) site. Reference: transformers
# models/hy_v4_flash HYV4FlashHyperConnection (c2ec850). Like DeepSeek-V4 mHC without the
# combine matrix: the residual update is streams += post (x) y.
#
#   flat   = streams.flatten(-2)                       (fp32, H * D)
#   mixes  = linear(flat, fn) * rsqrt(mean(flat^2) + rms_eps)
#   pre    = sigmoid(mixes[:H] * scale[0] + base[:H]) + hc_eps
#   post   = magnitude * sigmoid(mixes[H:] * scale[1] + base[H:]) + hc_eps
#   y      = sum_h pre[h] * streams[h]                 (fp32; the block normalizes it)
#
# Tensors (checkpoint names): {key}.hc_fn (2H, H * D) fp32, {key}.hc_base (2H,), {key}.hc_scale (2,)
# where key = "model.layers.{i}.hc_attn_layer.hc_pre" (or hc_mlp_layer). The torch path is the
# reference; a fused kernel can replace mix() later without changing the interface.


class IHyperConnection(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        hc_mult: int,
        hidden_size: int,
        hc_eps: float,
        rms_norm_eps: float,
        magnitude: float = 2.0,
    ):
        super().__init__(config = config, key = key, qmap = None)
        self.hc_mult = hc_mult
        self.hidden_size = hidden_size
        self.hc_eps = hc_eps
        self.rms_eps = rms_norm_eps
        self.magnitude = magnitude
        self.fn = None
        self.base = None
        self.scale = None

    @override
    def load(self, device: torch.device, **kwargs):
        super().load(device, **kwargs)
        stc = self.config.stc
        get = lambda n: stc.get_tensor(f"{self.key}.{n}", device, allow_bf16 = True, no_defer = True, arena = False).float().contiguous()
        self.fn, self.base, self.scale = get("hc_fn"), get("hc_base"), get("hc_scale")
        H = self.hc_mult
        assert self.fn.shape == (2 * H, H * self.hidden_size), f"{self.key}: fn shape {tuple(self.fn.shape)}"
        assert self.base.shape == (2 * H,) and self.scale.shape == (2,)

    @override
    def unload(self):
        super().unload()
        self.fn = self.base = self.scale = None

    @override
    def get_tensors(self):
        return {
            f"{self.key}.hc_fn": self.fn.contiguous(),
            f"{self.key}.hc_base": self.base.contiguous(),
            f"{self.key}.hc_scale": self.scale.contiguous(),
        }

    @override
    def weights_numel(self):
        H = self.hc_mult
        return 2 * H * H * self.hidden_size + 2 * H + 2

    @override
    def optimizer_targets(self):
        return []

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        raise RuntimeError("IHyperConnection is not a standalone module; use mix_norm()/apply_()")

    def weights(self, streams: torch.Tensor):
        """streams (b, s, H, D) -> (pre (b, s, H), post (b, s, H)), fp32"""
        H = self.hc_mult
        flat = streams.flatten(-2).float()
        inv = torch.rsqrt(flat.square().mean(-1, keepdim = True) + self.rms_eps)
        mixes = F.linear(flat, self.fn) * inv
        pre_l, post_l = mixes.split(H, dim = -1)
        pre = torch.sigmoid(pre_l * self.scale[0] + self.base[:H]) + self.hc_eps
        post = self.magnitude * torch.sigmoid(post_l * self.scale[1] + self.base[H:]) + self.hc_eps
        return pre, post

    def mix_norm(self, streams: torch.Tensor, params: dict, norm):
        """TransformerBlock interface: (post, comb = None, collapsed fp32, normed = False)"""
        hc_flush(params)
        if fz.FUSED and streams.dtype == torch.float and streams.is_contiguous():
            b, s, H, D = streams.shape
            if fz.FUSED_NX and 0 < b * s <= 16:
                # Decode rows, EXL3_HY4_FUSED=2: the whole site head in two launches (reductions in
                # their own order, not bit-exact; hy_v4_fused.ihc_pre)
                post, y = fz.ihc_pre(streams.view(b * s, H, D), self.fn, self.scale, self.base,
                                     self.rms_eps, self.hc_eps, self.magnitude)
                return post.view(b, s, H), None, y.view(b, s, D), False
            # Under FUSED_NX (EXL3_HY4_FUSED=2), b * s > 16 uses fz.ihc_ms_linear (one HBM read,
            # non-bit-exact reductions); under FUSED=1 (or unaligned shapes), reductions stay
            # bit-exact torch calls. In both cases the tail and weighted sum run in fz.ihc_mix.
            flat = streams.flatten(-2)
            if fz.FUSED_NX and b * s > 16 and flat.is_contiguous() and self.fn.is_contiguous() \
                    and flat.shape[-1] % 256 == 0 and (2 * H) & (2 * H - 1) == 0:
                ms, raw = fz.ihc_ms_linear(flat.view(b * s, H * D), self.fn)
            else:
                ms = flat.square().mean(-1, keepdim = True)
                raw = F.linear(flat, self.fn)
            post, y = fz.ihc_mix(ms, raw.view(b * s, 2 * H), streams.view(b * s, H, D), self.scale, self.base,
                                 self.rms_eps, self.hc_eps, self.magnitude)
            return post.view(b, s, H), None, y.view(b, s, D), False
        pre, post = self.weights(streams)
        y = (pre.unsqueeze(-1) * streams.float()).sum(dim = -2)
        return post, None, y, False

    def mix(self, streams: torch.Tensor, params: dict):
        post, comb, y, _ = self.mix_norm(streams, params, None)
        return post, comb, y

    def apply_(self, x: torch.Tensor, y: torch.Tensor, post: torch.Tensor, comb, params: dict):
        """streams += post (x) y. Conversion passes forward the same stored states twice, so they
        get a new tensor; otherwise the update runs in place (ext.hc_apply without a comb)."""
        assert comb is None
        if "quant_preserve" in params or "capture" in params or x.dtype != torch.float or not x.is_contiguous():
            return x.float() + post.unsqueeze(-1) * y.float().unsqueeze(-2)
        b, s, H, D = x.shape
        R = b * s
        y2 = y.reshape(R, D)
        if y2.dtype not in (torch.half, torch.float):
            y2 = y2.float()
        xs, ys, ps = x.view(R, H, D), y2.contiguous(), post.reshape(R, H).contiguous()
        # hc_apply launches one grid row per token (gridDim.y <= 65,535): longer forwards (a
        # no-cache pass over a long sequence, a large max_chunk_size) go in row blocks
        for r in range(0, R, HC_MAX_ROWS):
            e = min(R, r + HC_MAX_ROWS)
            ext.hc_apply(xs[r:e], ys[r:e], ps[r:e], None, None, None)
        return x

    def tp_export(self, plan, producer):
        return {
            "cls": IHyperConnection,
            "kwargs": {
                "key": self.key,
                "hc_mult": self.hc_mult,
                "hidden_size": self.hidden_size,
                "hc_eps": self.hc_eps,
                "rms_norm_eps": self.rms_eps,
                "magnitude": self.magnitude,
            },
            "fn": producer.send(self.fn),
            "base": producer.send(self.base),
            "scale": producer.send(self.scale),
            "device": self.device,
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = IHyperConnection(config = None, **exported["kwargs"])
        module.fn = consumer.recv(exported["fn"], cuda = True)
        module.base = consumer.recv(exported["base"], cuda = True)
        module.scale = consumer.recv(exported["scale"], cuda = True)
        module.device = local_context["device"]
        return module
