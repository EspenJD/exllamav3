"""Hy4-flash 3D M-RoPE (docs/vision-design.md 1.5, 2.2, 6 VM1-VM4, VM8): positions of image prompts, the rope
position of a physical slot (rp, VM2), decode deltas (VM1), the graph threshold (VM3) and the Engram id remap (VM8).
Pure torch, CPU or device. Same code as ~/ai/hy4-flash-port/tests/hy4_mrope_core.py, which
tests/test_hy4_mrope_cpu.py checks against the HF reference math (gates V-POS / V-ROPE) and, with
HY4_MROPE_FORK=<this file>, statement for statement against this copy. Change both together.

Physical KV slots stay the index for paging, the sliding window, the causal mask and the 4-token indexer groups;
only the rope angle uses the 3D position rp(slot):
  prompt slot s < L:   rp(s) = table[:, s]          (int32 (3, L), planes T, H, W)
  later slot s >= L:   rp(s) = s + delta            (the same on all 3 planes; delta <= 0; rewind replay too)
  text-only prompt:    table = None, delta = 0      (rp(s) = s: the 1D path, bit-identical)
"""
from __future__ import annotations
import torch

FIRST_MM_EMBEDDING_INDEX = 1000000000        # exllamav3/tokenizer/mm_embedding.py
IMAGE_TOKEN_ID = 120120                      # <img_pad>: replaced by MM ids before positions are built
VIDEO_TOKEN_IDS = (120122, 120123, 120124)   # <video_start>, <video_end>, <video_pad>
MROPE_SECTION = (12, 10, 10)                 # rope_parameters[*].mrope_section, both layer kinds
INDEX_RATIO = 4                              # compressed indexer group size
MIN_IMAGE_SLOT = 2                           # VM8: no image at slot 0 or 1


class MRopeError(ValueError):
    """The prompt cannot get HF-exact 3D positions (bad embedding, video, raw image id, ...)"""


class P3:
    """3-plane rope positions: a (3, *shape) integer tensor, indexed and expanded like a tensor of `shape` (the
    plane axis stays first). The rope helpers take it where they take a 1D position tensor."""
    __slots__ = ("t",)

    def __init__(self, t: torch.Tensor):
        assert t.dim() >= 1 and t.shape[0] == 3, f"P3: planes first, got shape {tuple(t.shape)}"
        self.t = t

    @property
    def shape(self):
        return self.t.shape[1:]

    @property
    def device(self):
        return self.t.device

    def __getitem__(self, idx):
        return P3(self.t[(slice(None),) + (idx if isinstance(idx, tuple) else (idx,))])

    def expand(self, *shape):
        return P3(self.t.expand(3, *shape))

    def to(self, *args, **kwargs):
        return P3(self.t.to(*args, **kwargs))


def mrope_plane_index(n_pairs: int, section = MROPE_SECTION, device = None) -> torch.Tensor:
    """(n_pairs,) long: the plane (0 T, 1 H, 2 W) whose position rotates pair i. HF
    recomposition_frequencies: plane d in (1, 2) takes pairs range(d, 3 * section[d], 3), T the rest
    (interleaved layout, Qwen3-VL style)."""
    plane = torch.zeros(n_pairs, dtype = torch.long, device = device)
    for d in (1, 2):
        plane[d : 3 * section[d] : 3] = d
    return plane


def rope_cos_sin3(pos3: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype, section = MROPE_SECTION):
    """3-plane positions (3, ...) -> cos, sin (..., 2 * len(inv_freq)) in `dtype`, bit-equal to HF
    HYV4FlashRotaryEmbedding: fp32 angles pos * inv_freq for all 3 planes, cos / sin in fp32,
    * attention_scaling (1.0), each pair takes its own plane's value, [c, c] layout, cast to the
    activation dtype. Equal planes give exactly hy_v4_attn.rope_cos_sin.
    The angles are computed per plane in HF's (3, b, s, n) layout, not gathered per pair first:
    CPU vector cos / sin (SLEEF) picks its range reduction per vector from the largest lane, so a
    gathered layout differs from HF by 1 ulp (fp32) at a few elements. Device kernels are per
    element; the 3x angle work is small (prompt chunks with images only)."""
    freqs = pos3[..., None].float() * inv_freq        # (3, ..., n_pairs)
    cos = freqs.cos() * 1.0
    sin = freqs.sin() * 1.0
    plane = mrope_plane_index(inv_freq.shape[-1], section, pos3.device)
    cos = torch.where(plane == 0, cos[0], torch.where(plane == 1, cos[1], cos[2]))
    sin = torch.where(plane == 0, sin[0], torch.where(plane == 1, sin[1], sin[2]))
    return torch.cat((cos, cos), dim = -1).to(dtype), torch.cat((sin, sin), dim = -1).to(dtype)


def image_grid(emb) -> tuple[int, int]:
    """MMEmbedding -> merged (rows, cols) of one image; MRopeError when it is not a Hy4 image"""
    thw = getattr(emb, "grid_thw", None)
    m = getattr(emb, "mrope_merge_size", None)
    if thw is None or m is None:
        raise MRopeError(f"embedding {emb.first_index}: no grid_thw / mrope_merge_size")
    t, gh, gw = (int(x) for x in thw)
    if t != 1:
        raise MRopeError(f"embedding {emb.first_index}: grid t = {t}: video is not supported")
    if m < 1 or gh % m or gw % m:
        raise MRopeError(f"embedding {emb.first_index}: grid {gh} x {gw} not divisible by merge size {m}")
    if getattr(emb, "align", 0):
        raise MRopeError(f"embedding {emb.first_index}: aligned embeddings are not a Hy4 layout")
    rows, cols = gh // m, gw // m
    if emb.mm_length != rows * (cols + 1):
        raise MRopeError(f"embedding {emb.first_index}: {emb.mm_length} rows != {rows} x ({cols} + 1)")
    return rows, cols


def _check_ids(ids: torch.Tensor):
    raw = (ids == IMAGE_TOKEN_ID) | torch.isin(ids, torch.tensor(VIDEO_TOKEN_IDS, device = ids.device))
    if raw.any():
        s = int(raw.nonzero()[0, 0])
        kind = "video" if int(ids[s]) in VIDEO_TOKEN_IDS else "raw <img_pad> (no embedding)"
        raise MRopeError(f"slot {s}: token id {int(ids[s])} is {kind}")


def mm_spans(ids: torch.Tensor, embeddings) -> list[tuple[int, int, object]]:
    """Image runs (a, b, emb) in slot order: each run is exactly emb's ids first..last - 1"""
    mm = ids >= FIRST_MM_EMBEDDING_INDEX
    if not mm.any():
        return []
    by_first = {e.first_index: e for e in embeddings}
    edge = torch.diff(mm.to(torch.int8), prepend = mm.new_zeros(1, dtype = torch.int8),
                      append = mm.new_zeros(1, dtype = torch.int8))
    starts = edge.eq(1).nonzero().flatten().tolist()
    ends = edge.eq(-1).nonzero().flatten().tolist()
    spans = []
    for a, b in zip(starts, ends):
        emb = by_first.get(int(ids[a]))
        if emb is None:
            raise MRopeError(f"slot {a}: MM id {int(ids[a])} is not the first row of any embedding")
        n = emb.mm_length
        if b - a != n:
            nxt = int(ids[a + n]) if a + n < b else None
            if nxt in by_first:
                # HF groups adjacent image runs into one and reads one grid: no exact positions
                raise MRopeError(f"slot {a + n}: two images without a text token between them")
            raise MRopeError(f"slot {a}: image run of {b - a} ids, embedding {emb.first_index} has {n}")
        want = torch.arange(emb.first_index, emb.first_index + n, device = ids.device)
        if not torch.equal(ids[a:b], want):
            raise MRopeError(f"slot {a}: ids of embedding {emb.first_index} are not in order")
        spans.append((a, b, emb))
    return spans


def hy4_mrope_positions(ids: torch.Tensor, embeddings) -> tuple[torch.Tensor | None, int, int]:
    """Prompt ids (L,) or (1, L) with MM ids for image rows + their MMEmbeddings -> (table int32 (3, L) on
    ids.device, delta, last image slot). Text-only: (None, 0, -1). Matches HF get_rope_index (the
    `max(pos) + 1 - L` delta, get_vision_position_ids with merge size and newline column)."""
    ids = ids.reshape(-1)
    _check_ids(ids)
    spans = mm_spans(ids, embeddings)
    if not spans:
        return None, 0, -1
    if spans[0][0] < MIN_IMAGE_SLOT:
        raise MRopeError(f"slot {spans[0][0]}: an image may not start before slot {MIN_IMAGE_SLOT}")
    L = ids.numel()
    table = torch.arange(L, dtype = torch.long, device = ids.device).expand(3, L).clone()
    shift, prev = 0, 0
    for a, b, emb in spans:
        rows, cols = image_grid(emb)
        table[:, prev:a] += shift
        p = a + shift
        k = torch.arange(b - a, device = ids.device)
        table[0, a:b] = p
        table[1, a:b] = p + k // (cols + 1)
        table[2, a:b] = p + k % (cols + 1)
        shift = p + max(rows, cols + 1) - b
        prev = b
    table[:, prev:] += shift
    delta = int(table.max()) + 1 - L
    assert delta == shift and delta <= 0
    return table.to(torch.int32), delta, spans[-1][1] - 1


def last_mm_slot(ids: torch.Tensor) -> int:
    """Slot of the last image row, -1 without images"""
    mm = (ids.reshape(-1) >= FIRST_MM_EMBEDDING_INDEX).nonzero()
    return int(mm[-1, 0]) if mm.numel() else -1


def graph_min_slot(last_mm: int, ratio: int = INDEX_RATIO) -> int:
    """VM3: the first slot whose own `ratio`-token group starts after the last image slot. From it on a decode
    step's rope positions are slot + delta for its row and its own group's key (no table): it may run in a CUDA
    graph. 0 without images"""
    return (last_mm // ratio + 1) * ratio if last_mm >= 0 else 0


def check_decode_invariant(first_decode_slot: int, last_mm: int, ratio: int = INDEX_RATIO):
    """Admission check: the group of every decode slot P >= first_decode_slot starts after the last
    image slot (floor(P / ratio) * ratio > last_mm), so decode group keys rope at slot + delta.
    The chat template puts >= 5 tokens after the last <img_pad>, so a template prompt passes."""
    if first_decode_slot < graph_min_slot(last_mm, ratio):
        raise MRopeError(f"decode slot {first_decode_slot}: its {ratio}-token group starts at "
                         f"{first_decode_slot // ratio * ratio} <= last image slot {last_mm}")


def rp(slots: torch.Tensor, table: torch.Tensor | None, delta) -> torch.Tensor:
    """VM2: physical slots (any shape) -> 3-plane rope positions (3, *slots.shape) long: table[:, s] for prompt
    slots s < L, s + delta from L on (decode, rewind replay past the prompt). delta: an int or a tensor that
    broadcasts against slots (per-row deltas)"""
    slots = slots.long()
    out = slots + (delta.long() if isinstance(delta, torch.Tensor) else delta)
    out = out.expand(3, *out.shape).clone()
    if table is not None:
        L = table.shape[1]
        inside = slots < L
        out = torch.where(inside, table.to(slots.device).long()[:, slots.clamp(0, L - 1)], out)
    return out


def rope_deltas(positions: torch.Tensor, cache_seqlens: torch.Tensor) -> torch.Tensor:
    """VM1: per-row rope delta of a decode pass, before any per-row expansion (VR verify): positions (rows,)
    absolute rope positions (kv_position + rope offset, ext.generator_stage_decode) minus cache_seqlens (rows,)
    -> int32 (rows,)"""
    if positions.shape != cache_seqlens.shape:
        raise MRopeError(f"positions {tuple(positions.shape)} vs cache_seqlens {tuple(cache_seqlens.shape)}")
    return (positions.to(torch.int32) - cache_seqlens.to(positions.device, torch.int32)).contiguous()


def engram_ids(ids: torch.Tensor, image_token_id: int = IMAGE_TOKEN_ID) -> torch.Tensor:
    """VM8: the ids Engram hashes and the id plane stores: MM placeholder ids -> <img_pad>, as HF sees them. The
    Embedding keeps the raw ids (it scatters the image rows by them). A host tensor without MM ids comes back as it is"""
    if ids.device.type == "cpu" and not bool((ids >= FIRST_MM_EMBEDDING_INDEX).any()):
        return ids
    return torch.where(ids >= FIRST_MM_EMBEDDING_INDEX, torch.full_like(ids, image_token_id), ids)


def check_no_mm(ids: torch.Tensor, where: str):
    """VM8: raise when an MM placeholder id reaches Engram hashing or the id plane (a missing remap)"""
    if ids.numel() and int(ids.max()) >= FIRST_MM_EMBEDDING_INDEX:
        raise MRopeError(f"{where}: MM placeholder id {int(ids.max())} (>= {FIRST_MM_EMBEDDING_INDEX}): "
                         f"remap to <img_pad> first (hy_v4_mrope.engram_ids)")
