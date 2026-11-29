from __future__ import annotations
from typing_extensions import override
import os
from types import SimpleNamespace
import torch
from ..model.model import Model
from ..modules.arch_specific.hy_v4_vision import (
    HyV4VisionTorch, preprocess, image_tokens, PATCH, PATCH_DIM, MERGE,
    MIN_PIXELS, MAX_PIXELS,
)
from ..tokenizer import Tokenizer, MMEmbedding

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .hy_v4_flash_config import HyV4FlashConfig

# Hy4-flash vision tower (vit.*) as component "vision", docs/vision-design.md 2.1. Opt-in only (ruling D5):
# HyV4FlashConfig registers it with enable_vision = True or EXL3_HY4_VISION=1, and only then, never from file
# presence. One image per forward (no cu_seqlens batching): attention over that image's patches only.
#
# EXL3_HY4_VISION_COMPUTE: "bf16" (default, D3 / A-M1: HyV4VisionTorch, HF's BF16 math with SDPA), or "ref"
# (HyV4VisionTorch, eager attention: gate V-ENC-R, <= 4,096 patches). The former "fp16" module path was removed
# after failing V-ENC-F / D3 (A-M2) and now raises ValueError. The tensors stay BF16 as stored (D4: no quantization).

def default_vision_compute() -> str:
    return os.environ.get("EXL3_HY4_VISION_COMPUTE") or "bf16"


def read_hy4_vision_config(config) -> SimpleNamespace:
    """vision_config of the checkpoint -> the tower's settings, checked against what the port implements"""
    r = config.read_cfg
    p = "vision_config->"
    v = SimpleNamespace(
        hidden_size = r(int, p + "hidden_size", 1152),
        num_layers = r(int, p + "num_hidden_layers", 27),
        num_heads = r(int, p + "num_attention_heads", 16),
        intermediate_size = r(int, p + "intermediate_size", 4304),
        eps = r(float, p + "rms_norm_eps", 1e-5),
        patch_size = r(int, p + "patch_size", PATCH),
        merge_size = r(int, p + "spatial_merge_size", MERGE),
        max_image_size = r(int, p + "max_image_size", 2048),
        out_size = r(int, p + "out_hidden_size", 3072),
        hidden_act = r(str, p + "hidden_act", "gelu"),
        num_channels = r(int, p + "num_channels", 3),
        interpolate_mode = r(str, p + "interpolate_mode", "bilinear"),
        temporal_patch_size = r(int, p + "temporal_patch_size", 1),
    )
    v.head_dim = v.hidden_size // v.num_heads
    v.edge = v.max_image_size // v.patch_size
    want = dict(patch_size = PATCH, merge_size = MERGE, hidden_act = "gelu", num_channels = 3,
                interpolate_mode = "bilinear", temporal_patch_size = 1, out_size = config.hidden_size)
    bad = {k: (getattr(v, k), x) for k, x in want.items() if getattr(v, k) != x}
    if bad or v.head_dim * v.num_heads != v.hidden_size:
        raise ValueError(f"Hy4 vision_config: unsupported settings (have, want) {bad}")
    return v


class HyV4FlashVisionModel(Model):

    @staticmethod
    @override
    def get_additional_compiled_tensors(config: HyV4FlashConfig) -> dict:
        # carried as stored (BF16), never quantized (D4)
        return config.stc.list_tensors(prefix = "vit.")

    def __init__(self, config: HyV4FlashConfig, compute: str | None = None, **kwargs):
        super().__init__(config, **kwargs)
        self.config = config
        v = config.hy4_vision
        assert v is not None, "HyV4FlashVisionModel: vision not enabled in the config"
        mode = compute if compute is not None else default_vision_compute()
        if mode not in ("bf16", "ref"):
            raise ValueError(f"EXL3_HY4_VISION_COMPUTE={mode!r}: unsupported (use 'bf16' or 'ref'; "
                             "the fp16 module path was removed after D3 / V-ENC-F)")
        self.v = v
        self.compute = mode
        self.torch_tower = None
        self.caps.update({"image_input": True, "supports_tp": False})

    @override
    def load(self, *args, **kwargs):
        """VM10: an explicit single device (device = "cuda:1" on the PP2 lane), never an autosplit or TP:
        a split could place the tower on the card the text model fills"""
        device = kwargs.get("device", args[0] if args else None)
        if device is None or kwargs.get("tensor_p") or kwargs.get("reserve_per_device") is not None \
                or kwargs.get("use_per_device") is not None:
            raise ValueError("HyV4FlashVisionModel.load: pass one explicit device (device = 'cuda:N'), no split or TP")
        self.torch_tower = HyV4VisionTorch(self.config, self.v, device, self.compute)
        self.torch_tower.load()
        self.output_device = torch.device(device)
        self.active_devices = [self.output_device]

    @override
    def unload(self):
        if self.torch_tower is not None:
            self.torch_tower.unload()
            self.torch_tower = None
        self.output_device = None
        self.active_devices = []

    def default_load_shape_dtype(self, chunk_size):
        n = (self.v.edge // 2) ** 2
        return (1, n, PATCH_DIM), torch.float

    def default_load_params(self, max_chunk_size):
        return self.vision_params(self.v.edge // 2, self.v.edge // 2)

    @staticmethod
    def vision_params(gh: int, gw: int) -> dict:
        return {"attn_mode": "flash_attn_nc", "causal": False, "grid_hw": (gh, gw)}

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return input_ids

    def encode(self, patches: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        """(gh * gw, 768) FP32 patches -> (tokens, 3072) BF16 image rows (HF R:1829 casts the features to the
        LM's BF16 before the scatter; the Embedding then takes them as stored, exactly)"""
        if self.torch_tower is None:
            raise RuntimeError("HyV4FlashVisionModel.encode: load() must be called first")
        y = self.torch_tower.forward(patches, gh, gw)
        y = y.to(torch.bfloat16)
        # VM14 + A-S1: nothing non-finite or all-zero reaches an embedding (or the server's image cache)
        if not bool(torch.isfinite(y).all()):
            raise ValueError(f"Hy4 vision: non-finite features for a {gh} x {gw} patch grid")
        if not bool(y.any()):
            raise ValueError(f"Hy4 vision: all-zero features for a {gh} x {gw} patch grid")
        assert y.shape[0] == image_tokens(gh, gw)
        return y.cpu()

    def get_image_embeddings(self, tokenizer: Tokenizer, image = None, text_alias: str | None = None,
                             min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS,
                             pixel_values: torch.Tensor | None = None, image_grid_thw: torch.Tensor | None = None):
        """One MMEmbedding per image: rows = merged rows x (merged cols + newline), token_string all placeholders
        (VM9; the caller wraps <img_start> .. <img_end> around the alias), grid_thw (1, gh, gw) and merge size 2
        for the 3D M-RoPE positions (hy_v4_mrope.py). Input: the HF processor's output for ONE image
        (pixel_values (gh * gw, 768) FP32, image_grid_thw [[1, gh, gw]]; hy4serve builds the processor from the
        checkpoint, D2), or a decoded PIL image (never a path or URL: VM11), preprocessed here as HF does"""
        if pixel_values is not None:
            assert image is None, "Hy4 vision: an image or pixel_values, not both"
            thw = [int(x) for x in torch.as_tensor(image_grid_thw).reshape(-1)]
            if len(thw) != 3 or thw[0] != 1:
                raise ValueError(f"Hy4 vision: one image (grid_thw [1, gh, gw]) per call, got {thw}")
            gh, gw = thw[1], thw[2]
            patches = torch.as_tensor(pixel_values).float()
            if tuple(patches.shape) != (gh * gw, PATCH_DIM) or gh % MERGE or gw % MERGE:
                raise ValueError(f"Hy4 vision: pixel_values {tuple(patches.shape)} for grid {gh} x {gw}")
            size = None
        else:
            if isinstance(image, list):
                assert text_alias is None, "Cannot apply a single alias to a list of images"
                return [self.get_image_embeddings(tokenizer, i, None, min_pixels, max_pixels) for i in image]
            from PIL import Image
            if not isinstance(image, Image.Image):
                raise TypeError(f"Hy4 vision: a decoded PIL image, got {type(image).__name__}")
            patches, gh, gw = preprocess(image, min_pixels, max_pixels)
            size = image.size
        emb = self.encode(patches, gh, gw)
        mme = MMEmbedding(
            embeddings = emb,
            token_string = torch.full((1, emb.shape[0]), -1, dtype = torch.long),
            text_alias = text_alias,
            grid_thw = (1, gh, gw),
            mrope_merge_size = MERGE,
        )
        mme.metadata.update({
            "original_size": size,
            "preprocessed_size": (gw * PATCH, gh * PATCH),
            "grid_thw": (1, gh, gw),
            "compute": self.compute,
            "model_architecture": self.config.architecture,
        })
        return mme
