from __future__ import annotations
from typing_extensions import override
import torch
from ...constants import PAGE_SIZE
from ...cache.mla import CacheLayer_MLA_fp16

# Hy4-flash attention cache layer (fp16). Every layer keeps the MLA latent (512) and the shared
# rope key (64) per token in the regular paged k/v slots. Indexed layers add two side planes on
# the same pages:
#   k_idx   (pages, PAGE_SIZE, index_head_dim)          normed token keys, NOT roped (the
#                                                       compressed indexer pools raw keys)
#   k_pool  (pages, PAGE_SIZE // ratio, index_head_dim) pooled group keys, normed and roped at
#                                                       the group's first position; written
#                                                       once, when the group completes
# Groups never straddle pages (PAGE_SIZE % ratio == 0), so page copies carry whole groups.
# Layer 0 also holds the token ids per position (Engram n-gram history):
#   ids     (pages, PAGE_SIZE) int32, on the device     in get_tensors(), so defrag
#                                                       (cache_rotate) and the CPU/disk page
#                                                       tiers move it with the other planes
# Reads return CPU ids (the hash runs on the CPU): one small device-to-host copy per forward.
# Being paged like the latent, all planes stay right under page sharing, partial-page reuse and
# rewind. Sliding layers keep the full paged history for now (a 512-row ring is a later cut).


class CacheLayer_HyV4_fp16(CacheLayer_MLA_fp16):

    def __init__(self, config, attention, cache_id: int, max_num_tokens: int, **kwargs):
        super().__init__(config, attention, cache_id, max_num_tokens)
        self.pages = max_num_tokens // PAGE_SIZE
        if attention is not None and attention.kind == "indexed":
            r, d = attention.index_ratio, attention.hy_index_head_dim
            assert PAGE_SIZE % r == 0
            self.kpool = r
            self.shape_i = (self.pages, PAGE_SIZE, d)
            self.shape_p = (self.pages, PAGE_SIZE // r, d)
        self.holds_ids = attention is not None and attention.layer_idx == 0
        self.ids = None
        # The MLA/DSA Triton kernels address the planes with int32 element offsets (page *
        # page_size * width): a plane above 2^31 elements faults on its upper pages (seen at
        # 4.19 M tokens with the 512-wide latent). Fail at construction instead
        if attention is not None:
            for name, width in (("latent", attention.kv_lora_rank), ("token keys", getattr(attention, "hy_index_head_dim", 0))):
                assert self.pages * PAGE_SIZE * width <= 2 ** 31, \
                    f"Hy4 cache layer: {max_num_tokens} tokens x {width} ({name}) exceeds the int32 offsets of the " \
                    f"MLA/DSA kernels; at most {2 ** 31 // (width * PAGE_SIZE) * PAGE_SIZE} tokens per cache"

    @override
    def alloc(self, device: torch.device):
        super().alloc(device)
        if self.holds_ids:
            self.ids = torch.zeros((self.pages, PAGE_SIZE), dtype = torch.int32, device = device)

    @override
    def free(self):
        # Graphs captured against this layer's tensors must go before the tensors do
        drop = getattr(self.attention, "drop_graphs", None)
        if drop is not None:
            drop(self)
        super().free()
        self.ids = None

    @override
    def get_tensors(self):
        return super().get_tensors() + ([self.ids] if self.ids is not None else [])

    @override
    def storage_size(self):
        return super().storage_size() + (self.pages * PAGE_SIZE * 4 if self.holds_ids else 0)

    def _rows(self, block_table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """(bsz, pages) block table, (bsz, k) positions >= 0 -> (bsz, k) flat rows of the id plane"""
        dev = self.ids.device
        bt = block_table.to(dev).long()
        positions = positions.to(dev)
        return bt.gather(1, positions // PAGE_SIZE) * PAGE_SIZE + positions % PAGE_SIZE

    def update_ids_direct(self, cache_seqlens: torch.Tensor, block_table: torch.Tensor,
                          ids: torch.Tensor, length: int):
        """Store the chunk's token ids (bsz, length) at positions cache_seqlens .. + length. MM
        placeholder ids (>= 1e9) raise (VM8): the plane holds the ids Engram hashes, <img_pad> for
        image rows (HyV4FlashModel.prepare_inputs remaps them)"""
        from .hy_v4_mrope import check_no_mm
        check_no_mm(ids, "id plane update_ids_direct")
        dev = self.ids.device
        pos = cache_seqlens.to(dev).long()[:, None] + torch.arange(length, device = dev)[None]
        self.ids.view(-1)[self._rows(block_table, pos).flatten()] = ids.to(dev, torch.int32).flatten()

    def read_ids(self, block_table: torch.Tensor, positions: torch.Tensor, pad_id: int) -> torch.Tensor:
        """(bsz, k) absolute positions -> (bsz, k) int64 ids on the CPU; pad_id where position < 0"""
        positions = positions.to(self.ids.device).long()
        valid = positions >= 0
        rows = self._rows(block_table, positions.clamp_min(0))
        out = self.ids.view(-1)[rows.flatten()].view(positions.shape).long()
        return torch.where(valid, out, pad_id).cpu()

    @override
    def copy_page(self, source: CacheLayer_HyV4_fp16, from_page: int, to_page: int, num_tokens: int):
        super().copy_page(source, from_page, to_page, num_tokens)
        if self.ids is not None:
            self.ids[to_page, :num_tokens].copy_(source.ids[from_page, :num_tokens], non_blocking = True)

    @override
    def tp_export(self, plan):
        return {
            "cls": CacheLayer_HyV4_fp16,
            "args": {"cache_id": self.cache_id, "max_num_tokens": self.max_num_tokens},
        }
