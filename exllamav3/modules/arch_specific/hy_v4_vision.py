from __future__ import annotations
import math
import torch
import torch.nn.functional as F
from ...model.config import Config

# Hy4-flash vision tower parts (vit.*), docs/vision-design.md 1.1, 1.3, 2.1. Reference: transformers
# models/hy_v4_flash HYV4FlashVisionPatchEmbed / HYV4FlashVisionPatchMerger / HYV4FlashVisionTransformer
# and image_processing_hy_v4_flash.py (c2ec850), processor_config.json of tencent/Hy4-flash.
#
#   pixels -> raster 16x16 patches (C, 16, 16) -> patch_embedding (Conv2d k16 s16 = Linear 768 -> 1152)
#   + learned 128x128 position grid, bilinear with scale_factor (h + 0.1) / 128 in FP32
#   -> 27 pre-LN blocks (LayerNorm eps 1e-5, 16 x 72 heads, biases, no rope, non-causal; MLP 4304, exact GELU)
#   -> perceive: RMSNorm -> Conv2d k2 s2 (= Linear 4608 -> 4608 on 2x2 gathers) -> exact GELU
#      -> Conv2d k1 (= Linear 4608 -> 3072) -> image_newline after each merged row -> row-major tokens
#
# Module path (HyV4FlashVisionModel): patch embed and perceive in FP32 here (both small next to the
# blocks), blocks as exllamav3 modules with FP16 weights and an FP32 residual. Reference path
# (HyV4VisionTorch): HF's own BF16 math, F.conv2d and eager or SDPA attention, for gate V-ENC-R and the
# BF16 compute mode (ruling D3).

PATCH = 16
MERGE = 2
CHANNELS = 3
PATCH_DIM = CHANNELS * PATCH * PATCH
MIN_PIXELS = 4096
MAX_PIXELS = 4194304
MAX_RATIO = 200


# ---- image processing (HYV4VLImageProcessor, D1 / D2) ----

def smart_resize(height: int, width: int, factor: int = PATCH * MERGE, min_pixels: int = MIN_PIXELS,
                 max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    """HF smart_resize, statement for statement (Python round: half to even)"""
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(f"absolute aspect ratio must be smaller than {MAX_RATIO}, "
                         f"got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def to_rgb(image):
    """D1: EXIF orientation applied, then HF convert_to_rgb (alpha composited onto white)"""
    from PIL import Image, ImageOps
    image = ImageOps.exif_transpose(image)
    if image.mode == "RGB":
        return image
    if "A" in image.getbands() or image.info.get("transparency") is not None:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def preprocess(image, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS) -> tuple[torch.Tensor, int, int]:
    """Decoded PIL image -> (patches (gh * gw, 768) FP32 in raster order, gh, gw). HF TorchvisionBackend:
    uint8 CHW -> tvF.resize BICUBIC antialias (smart_resize size) -> (x - 127.5) / 127.5 (mean = std = 0.5,
    rescale and normalize fused) -> patches (C, 16, 16) row-major over the patch grid"""
    import numpy as np
    from torchvision.transforms.v2 import functional as tvF
    from torchvision.transforms import InterpolationMode
    image = to_rgb(image)
    x = torch.from_numpy(np.asarray(image, dtype = np.uint8).copy()).permute(2, 0, 1).contiguous()
    h, w = smart_resize(x.shape[-2], x.shape[-1], PATCH * MERGE, min_pixels, max_pixels)
    x = tvF.resize(x, [h, w], interpolation = InterpolationMode.BICUBIC, antialias = True)
    return patchify((x.float() - 127.5) / 127.5)


def patchify(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """(C, H, W) normalized pixels -> (gh * gw, C * 16 * 16), gh, gw (HF patchify with merge blocks, which
    is plain raster order for one frame)"""
    c, h, w = x.shape
    gh, gw = h // PATCH, w // PATCH
    assert gh * PATCH == h and gw * PATCH == w and gh % MERGE == 0 and gw % MERGE == 0, f"pixels {h} x {w}"
    p = x.reshape(c, gh, PATCH, gw, PATCH).permute(1, 3, 0, 2, 4)
    return p.reshape(gh * gw, c * PATCH * PATCH).contiguous(), gh, gw


def image_tokens(gh: int, gw: int) -> int:
    """Tokens per image: merged rows x (merged cols + the newline column)"""
    return (gh // MERGE) * (gw // MERGE + 1)


# ---- tower math shared by both paths ----

def pos_grid(table: torch.Tensor, gh: int, gw: int, edge: int) -> torch.Tensor:
    """HF interpolate_pos_encoding: table (edge * edge + 1, C) (row 0 = unused CLS) -> (gh * gw, C) FP32,
    bilinear, align_corners False, with the explicit scale_factor ((gh + 0.1) / edge, (gw + 0.1) / edge)
    (it shifts the sampling grid; size = (gh, gw) would not)"""
    c = table.shape[-1]
    grid = table[1 : edge * edge + 1].reshape(1, edge, edge, c).permute(0, 3, 1, 2).float()
    grid = F.interpolate(grid, scale_factor = ((int(gh) + 0.1) / edge, (int(gw) + 0.1) / edge),
                         mode = "bilinear", align_corners = False)
    assert grid.shape[-2:] == (gh, gw), f"pos grid {tuple(grid.shape)} for {gh} x {gw}"
    return grid.permute(0, 2, 3, 1).reshape(gh * gw, c)


def append_newline(y: torch.Tensor, newline: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """(gh / 2 * gw / 2, D) merged rows -> (gh / 2 * (gw / 2 + 1), D): image_newline after every merged row"""
    rows, cols = gh // MERGE, gw // MERGE
    y = y.reshape(rows, cols, -1)
    nl = newline.to(y.dtype).reshape(1, 1, -1).expand(rows, 1, -1)
    return torch.cat((y, nl), dim = 1).reshape(rows * (cols + 1), -1)


# ---- reference path (HF BF16 math) ----

class HyV4VisionTorch:
    """The tower as HF runs it, from the vit.* tensors as stored (BF16): Conv2d patch embed, BF16
    LayerNorm / Linear / GELU, eager attention (matmul * scale, max subtracted, softmax in BF16) or SDPA,
    the merger with BF16 RMSNorm output and Conv2d. mode "ref": eager, gate V-ENC-R (capped at 4,096
    patches: eager attention holds 16 x N x N scores); mode "bf16": SDPA, the BF16 compute mode (D3)"""

    def __init__(self, config: Config, v, device, mode: str = "bf16"):
        assert mode in ("ref", "bf16"), f"HyV4VisionTorch: mode {mode}"
        self.config, self.v, self.device, self.mode = config, v, torch.device(device), mode
        self.t = None

    def load(self):
        stc = self.config.stc
        self.t = {k: stc.get_tensor(k, self.device, allow_bf16 = True).to(torch.bfloat16)
                  for k in stc.list_tensors(prefix = "vit.")}

    def unload(self):
        self.t = None

    @torch.inference_mode()
    def forward(self, patches: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        """(gh * gw, 768) patches -> (tokens, 3072) BF16, as HF's pooler_output for one image"""
        if self.t is None:
            self.load()
        v, t, dt = self.v, self.t, torch.bfloat16
        n = gh * gw
        if self.mode == "ref" and n > 4096:
            raise ValueError(f"HyV4VisionTorch ref mode: {n} patches > 4,096 (eager scores)")
        px = patches.to(self.device).reshape(n, CHANNELS, PATCH, PATCH).to(dt)
        e = F.conv2d(px, t["vit.embeddings.patch_embedding.weight"], t["vit.embeddings.patch_embedding.bias"],
                     stride = PATCH).reshape(n, -1)
        h = e + pos_grid(t["vit.embeddings.position_embedding.weight"], gh, gw, v.edge).to(dt)
        h = h[None]
        nh, hd = v.num_heads, v.head_dim
        for i in range(v.num_layers):
            p = f"vit.layers.{i}."
            r = h
            x = F.layer_norm(h, (v.hidden_size,), t[p + "input_layernorm.weight"], t[p + "input_layernorm.bias"],
                             v.eps)
            q, k, val = (F.linear(x, t[p + f"self_attn.{n_}_proj.weight"], t[p + f"self_attn.{n_}_proj.bias"])
                         .view(1, n, nh, hd).transpose(1, 2) for n_ in ("q", "k", "v"))
            if self.mode == "ref":
                w = torch.matmul(q, k.transpose(2, 3)) * hd ** -0.5
                w = w - w.max(dim = -1, keepdim = True).values
                o = torch.matmul(F.softmax(w, dim = -1, dtype = w.dtype).to(val.dtype), val)
            else:
                o = F.scaled_dot_product_attention(q, k, val, is_causal = False, scale = hd ** -0.5)
            o = o.transpose(1, 2).reshape(1, n, nh * hd)
            h = r + F.linear(o, t[p + "self_attn.o_proj.weight"], t[p + "self_attn.o_proj.bias"])
            r = h
            x = F.layer_norm(h, (v.hidden_size,), t[p + "post_attention_layernorm.weight"],
                             t[p + "post_attention_layernorm.bias"], v.eps)
            x = F.gelu(F.linear(x, t[p + "mlp.dense_h_to_4h.weight"], t[p + "mlp.dense_h_to_4h.bias"]))
            h = r + F.linear(x, t[p + "mlp.dense_4h_to_h.weight"], t[p + "mlp.dense_4h_to_h.bias"])
        # merger: HYV4FlashRMSNorm (FP32 statistics, cast back, weight * h), Conv2d k2 s2, GELU, Conv2d k1
        x = h[0].float()
        x = t["vit.perceive.norm.weight"] * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim = True) + v.eps)).to(dt)
        x = x.reshape(1, gh, gw, -1).permute(0, 3, 1, 2)
        x = F.gelu(F.conv2d(x, t["vit.perceive.proj.0.weight"], t["vit.perceive.proj.0.bias"], stride = MERGE))
        x = F.conv2d(x, t["vit.perceive.proj.2.weight"], t["vit.perceive.proj.2.bias"])
        y = x[0].permute(1, 2, 0).reshape((gh // MERGE) * (gw // MERGE), -1)
        return append_newline(y, t["vit.perceive.image_newline"], gh, gw)
