from __future__ import annotations
from typing_extensions import override
import os, weakref
import torch
from ..model.model import Model
from ..modules import Embedding, RMSNorm, Linear, TransformerBlock
from ..modules.hyperconnections import ExpandStreams, HyperHead
from ..modules.attn import prepare_for_attn
from ..modules.arch_specific.hy_v4_ihc import IHyperConnection
from ..modules.arch_specific.hy_v4_engram import HyV4Engram
from ..modules.arch_specific.hy_v4_mla import HyV4MLA
from ..modules.arch_specific.hy_v4_native_mlp import build_native_mlp
from ..modules.arch_specific.hy_v4_step_graph import StepGraphs, _MAX_ROWS
from ..modules.arch_specific.hy_v4_step_graph_tp import TPStepGraphs
from ..modules.arch_specific import hy_v4_ring as ring
from ..modules.arch_specific import hy_v4_mrope as mr
from ..modules.arch_specific import hy_v4_mla_tp as mla_tp
from ..tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX
from ..model.model_tp_plan import OUTPUT_PIN
from .hy_v4_flash_config import HyV4FlashConfig

# Hy4-flash text model (HYV4FlashForConditionalGeneration, tencent/Hy4-flash) as an exllamav3
# module graph. Reference: transformers PR #50903 (models/hy_v4_flash, c2ec850). Port design:
# ~/ai/hy4-flash-port/DESIGN.md.
#
#   Embedding -> ExpandStreams (4 FP32 streams)
#   per layer: [HyV4Engram on layers 1/11/21/31: streams += engram(streams, token ids)]
#              TransformerBlock(iHC collapse -> input_layernorm -> attention -> iHC update,
#                               iHC collapse -> post_attention_layernorm -> MLP -> iHC update)
#   HyperHead (learned collapse) -> model.norm -> lm_head with FP32 logits
#
# Attention is the native HyV4MLA (absorbed MLA over the latent cache, sinks, sliding window or
# compressed indexer, output gate and post_proj_norm in one module). MLP is exllamav3's GatedMLP
# (layer 0) or latent BlockSparseMLP (layers 1..41) inside HyV4NormedMLP (the sandwich norm).
# Streams are FP32, where the reference rounds them to BF16 after every sublayer; activations
# inside a block are FP16. The Engram module is the torch reference form (BF16 math, rows from
# disk). With a cache, the ngram_size - 1 token ids before a chunk come from the id plane of the
# layer-0 cache layer (CacheLayer_HyV4_fp16, paged like the latent): prepare_inputs builds the
# history once per forward and all Engram layers read it from params["engram_history"].
#
# Conversion: the routed experts are quantized (recipe), every other Linear is stored FP16, the
# FP32 tensors stay FP32. The Engram tables never pass through the module loop (4 x 31.7 GB):
# prepare_conversion copies them into the output file to file, as the packed FP8 store when
# --ngram_file names it (tools/engram_fp8_store.py), else as the BF16 table. The small Engram
# tensors are carried by get_additional_compiled_tensors, and so are the DFly2 drafter's tensors
# (model.dfly_layers.*, BF16 as stored; component "dfly", hy_v4_dfly.py). The vision tower (vit.*)
# is its own component ("vision", hy_v4_flash_vision.py, opt-in: docs/vision-design.md 2), never
# converted: its BF16 tensors load as stored.
#
# Image prompts (vision loaded, cap mrope_positions): image rows carry MM placeholder ids (>= 1e9)
# that the Embedding replaces by the tower's rows. Positions: physical slots stay the index for
# the pages, the window, the causal mask and the 4-token indexer groups; only rope angles take
# the 3D M-RoPE position rp(slot) (hy_v4_mrope.py): the prompt's table for prompt slots, slot +
# delta past it. Engram hashes and the id plane see <img_pad> for image rows, as HF does.

# EXL3_HY4_VR (default 1; 0 = the chunk path, the A/B base): a draft verify (n > 1 tokens per
# sequence against the cache, params["recurrent_history"] set by the Generator) runs as bsz * n
# decode rows: row j of a sequence has the sequence's block table and position a + j. The decode
# step appends every row's latent, rope key, token key and own-group pooled key before any row
# reads, and its indices are causal per row (window <= pos, complete groups < own, own group <=
# pos), so row j sees exactly positions <= a + j. So the verify runs in the decode step graph.
# Design: ~/ai/hy4-flash-port/docs/dfly2-design.md, P1. Empty counts as unset.
VR = (os.environ.get("EXL3_HY4_VR") or "1") != "0"

# EXL3_HY4_TP=1: tensor-parallel load allowed (~/ai/hy4-flash-port/docs/tp2-design.md; default off until its
# gates pass). Dense L0 / MoE channels and the Engram heads split in halves; model.norm and lm_head on the
# output rank (TR1). Attention (EXL3_HY4_TP_ATTN, hy_v4_mla_tp.py): "heads" (TP2-B, default) splits every
# layer's query heads evenly and replicates the latent cache, the indexer and the ring on every rank;
# "whole" (the TP2-A arm) runs each layer whole on one rank, layer 0 (id plane) and the DFly2 target layers
# pinned to the output rank. A TP decode step runs as one CUDA graph per rank (hy_v4_step_graph_tp.py,
# EXL3_HY4_TP_STEP_GRAPH); VR rows are formed before the dispatch
TP = os.environ.get("EXL3_HY4_TP", "0") == "1"

ENGRAM_TABLE = "multi_head_embedding.embedding.weight"
ENGRAM_PACKED = "multi_head_embedding.embedding.fp8_rows"


def mp_drop_attn_graphs(local_context: dict):
    """TP rank: drop the decode graphs of the attention layers this rank holds (HyV4FlashModel.drop_graphs)"""
    for top in local_context["modules"]:
        for m in top:
            if isinstance(m, HyV4MLA):
                m.drop_graphs()


class HyV4FlashModel(Model):
    config_class = HyV4FlashConfig

    def __init__(self, config: HyV4FlashConfig, **kwargs):
        super().__init__(config, **kwargs)

        self.modules += [
            Embedding(
                config = config,
                key = "model.embed_tokens",
                vocab_size = config.vocab_size,
                hidden_size = config.hidden_size,
            ),
            ExpandStreams(
                config = config,
                key = "hc_expand",
                hc_mult = config.hc_mult,
            ),
        ]

        self.first_block_idx = len(self.modules)

        for idx in range(config.num_hidden_layers):
            key = f"model.layers.{idx}"
            if idx in config.engram_layer_ids:
                self.modules.append(self.make_engram(idx))
            self.modules.append(
                TransformerBlock(
                    config = config,
                    key = key,
                    layer_idx = idx,
                    attn_norm = RMSNorm(config, f"{key}.input_layernorm", config.rms_norm_eps),
                    attn = self.make_attn(idx),
                    attn_hc = self.make_hc(f"{key}.hc_attn_layer.hc_pre"),
                    mlp_norm = RMSNorm(config, f"{key}.post_attention_layernorm", config.rms_norm_eps),
                    mlp = build_native_mlp(config, idx),
                    mlp_hc = self.make_hc(f"{key}.hc_mlp_layer.hc_pre"),
                )
            )

        self.last_kv_module_idx = len(self.modules) - 1

        self.modules += [
            HyperHead(
                config = config,
                key = "model.hc_head.hc_head",
                hc_mult = config.hc_mult,
                rms_norm_eps = config.rms_norm_eps,
                hc_eps = config.hc_eps,
            ),
            RMSNorm(
                config = config,
                key = "model.norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            Linear(
                config = config,
                key = "lm_head",
                qbits_key = "head_bits",
                alt_key = "model.embed_tokens" if config.tie_word_embeddings else None,
                in_features = config.hidden_size,
                out_features = config.vocab_size,
                qmap = "block",
                # enable_lm_head_fp32: FP32 accumulation and FP32 logits from the FP16 final state
                out_dtype = torch.float if config.lm_head_fp32 else None,
                caps = {"logits_output": True},
            ),
        ]

        self.logit_layer_idx = len(self.modules) - 1
        self.calibration_all_experts = True
        self.caps.update({"supports_tp": TP})
        # TP: the head whole on the output rank (TR1; the DFly2 drafter runs there). RMSNorm imports on
        # every rank (6 KB), so the pin on model.norm only books it there; the output rank's copy gives
        # the DFly2 h_t export
        self.modules[-2].tp_pin = OUTPUT_PIN
        self.modules[-1].tp_pin = OUTPUT_PIN
        self.step_graphs = StepGraphs(self)
        self.tp_step_graphs = TPStepGraphs(self)

        # Sliding-window ring (EXL3_HY4_RING, hy_v4_ring.py): the sliding layers become recurrent
        # layers, one HyV4RingState per sequence. Off: no recurrent caps, today's paged path
        self.ring_mode = config.hy4_ring
        if self.ring_mode != "0":
            kinds = config.layer_kinds
            # layer 0 holds the Engram id plane in its pages; the DFly2 drafter reads target pages.
            # ring.need raises RingError (also under python -O)
            ring.need(kinds[0] == "indexed", "layer 0 must be an indexed (paged) layer")
            ring.need(all(kinds[i] == "indexed" for i in config.dfly_target_layers),
                      f"every DFly2 target layer must be indexed ({config.dfly_target_layers})")
            ring.need(config.sliding_window == ring.WINDOW, f"sized for a {ring.WINDOW} window")
            self.caps.update({"recurrent_states": True, "hy4_ring": self.ring_mode})
            self.recurrent_state_cls = ring.HyV4RingState

        # Vision (opt-in: config enable_vision / EXL3_HY4_VISION=1 with vit.* in the checkpoint):
        # image prompts with 3D M-RoPE (job.py, cap mrope_positions; not cap "mrope", which builds
        # inv_freq tables) and the Engram id remap. Off: the text model as before, bit for bit
        self.vision_on = config.hy4_vision is not None
        assert mr.FIRST_MM_EMBEDDING_INDEX == FIRST_MM_EMBEDDING_INDEX
        assert mr.IMAGE_TOKEN_ID == config.image_token_id or not self.vision_on, \
            f"image_token_id {config.image_token_id}, hy_v4_mrope expects {mr.IMAGE_TOKEN_ID}"
        if self.vision_on:
            # VM7: the table uses absolute slots, so no atomic or exact-chunk MM prefill
            assert not self.caps.get("atomic_mm_prefill") and not self.caps.get("mm_exact_chunks")
            self.caps.update({"mrope_positions": True})

    def make_engram(self, idx: int) -> HyV4Engram:
        config = self.config
        return HyV4Engram(
            config = config,
            key = f"model.layers.{idx}.engram_layer",
            # Own module index, apart from the block's layer_idx (as the DSV4.1 Engram layers);
            # the hash seed uses the 1-based decoder layer
            layer_idx = -(idx + 1),
            hash_layer_id = idx + 1,
            hidden_size = config.hidden_size,
            hc_mult = config.hc_mult,
            ngram_size = config.engram_ngram_size,
            heads_per_ngram = config.engram_heads_per_ngram,
            head_dim = config.engram_head_dim,
            head_vocab_sizes = config.engram_head_vocab_sizes[idx],
            pad_id = config.engram_pad_id,
            seed = config.engram_seed,
            fp8_rows = config.engram_fp8,
            masked_ids = config.engram_masked_ids,
            norm_eps = None,
        )

    def make_attn(self, idx: int) -> HyV4MLA:
        config = self.config
        kind = config.layer_kinds[idx]
        sl = kind == "sliding"
        m = HyV4MLA(
            config = config,
            key = f"model.layers.{idx}.self_attn",
            layer_idx = idx,
            kind = kind,
            hidden_size = config.hidden_size,
            num_q_heads = config.swa_num_q_heads if sl else config.num_q_heads,
            q_lora_rank = config.q_lora_rank,
            kv_lora_rank = config.kv_lora_rank,
            qk_nope_head_dim = config.swa_qk_nope_head_dim if sl else config.qk_nope_head_dim,
            qk_rope_head_dim = config.swa_qk_rope_head_dim if sl else config.qk_rope_head_dim,
            v_head_dim = config.swa_v_head_dim if sl else config.v_head_dim,
            rope_theta = config.rope_theta[kind],
            rms_norm_eps = config.rms_norm_eps,
            sliding_window = config.sliding_window,
            index_ratio = config.index_ratio,
            index_n_heads = config.index_n_heads,
            index_head_dim = config.index_head_dim,
            index_group_topk = config.index_group_topk,
            index_candidate_topk = config.index_candidate_topk,
            index_rope_theta = config.rope_theta["indexed"],
            qmap = "block.attn",
            out_dtype = torch.float,
            ring = config.hy4_ring if sl else "0",
            ring_canary = config.hy4_ring_canary,
        )
        # TP2-A arm: layer 0 holds the Engram id plane, the DFly2 drafter reads the target layers' pages.
        # TP2-B (heads) needs no pin: every rank holds every layer, the output rank included
        if mla_tp.TP_ATTN == "whole" and (idx == 0 or idx in config.dfly_target_layers):
            m.tp_pin = OUTPUT_PIN
        return m

    def make_hc(self, key: str) -> IHyperConnection:
        config = self.config
        return IHyperConnection(
            config = config,
            key = key,
            hc_mult = config.hc_mult,
            hidden_size = config.hidden_size,
            hc_eps = config.hc_eps,
            rms_norm_eps = config.rms_norm_eps,
            magnitude = config.hc_magnitude,
        )

    @staticmethod
    @override
    def get_additional_compiled_tensors(config: HyV4FlashConfig) -> dict:
        # The Engram layers' own tensors (lookup table, norms, projections), copied as stored.
        # The row tables are placed by prepare_conversion
        t = {}
        for idx in config.engram_layer_ids:
            if idx >= config.num_hidden_layers:
                continue
            t.update(config.stc.list_tensors(prefix = f"model.layers.{idx}.engram_layer"))
        t = {k: v for k, v in t.items() if not k.endswith((ENGRAM_TABLE, ENGRAM_PACKED))}
        # DFly2 drafter, unquantized (design decision 6)
        t.update(config.stc.list_tensors(prefix = "model.dfly_layers"))
        return t

    @override
    def prepare_conversion(self, args: dict):
        from ..conversion.ngram import copy_tensors_streamed
        stc = self.config.stc
        if args.get("ngram_file"):
            print(f" -- Engram row store: {args['ngram_file']}")
            stc.add_tensor_files(args["ngram_file"], warn_if_override = False)
        os.makedirs(args["out_dir"], exist_ok = True)
        last = args.get("max_module")
        for idx, m in enumerate(self.modules):
            if not isinstance(m, HyV4Engram) or (last is not None and idx > last):
                continue
            packed = f"{m.key}.{ENGRAM_PACKED}"
            name = packed if stc.has_tensor(packed) else f"{m.key}.{ENGRAM_TABLE}"
            assert not args.get("ngram_file") or name == packed, f"--ngram_file has no {packed}"
            layer = m.hash_layer_id - 1
            copy_tensors_streamed(stc, [name], os.path.join(args["out_dir"], f"engram_L{layer}.safetensors"))

    @override
    def forward_ls(self, x: torch.Tensor, params: dict):
        # Decode steps as CUDA graphs per device segment (EXL3_HY4_STEP_GRAPH, default on; hy_v4_step_graph.py)
        if self.step_graphs.eligible(x, params):
            return self.step_graphs.forward(x, params)
        if self._vr_eligible(x, params):
            return self._verify_rows(x, params)
        return super().forward_ls(x, params)

    @override
    def forward_tp(self, x: torch.Tensor, params: dict, last_kv_module_idx: int, modules: list):
        # VR rows formed here, before the dispatch, so every rank runs the same rows (design 6.2); then the
        # step, as a TP decode step graph when it takes it
        if self._vr_eligible(x, params):
            p, xr, bsz, n = self._vr_rows(x, params)
            y = self._tp_step(xr, p, last_kv_module_idx, modules)
            return self._vr_finish(params, p, y, bsz, n)
        return self._tp_step(x, params, last_kv_module_idx, modules)

    def _tp_step(self, x: torch.Tensor, params: dict, last_kv_module_idx: int, modules: list):
        """One TP forward: the decode step graph of every rank (P5, hy_v4_step_graph_tp.py) when the main
        process's TPStepGraphs takes the step, else the eager TP forward (Model_TPMixin.forward_tp)"""
        if self.tp_step_graphs.eligible(x, params):
            return self.tp_step_graphs.forward(x, params)
        return Model.forward_tp(self, x, params, last_kv_module_idx, modules)

    @staticmethod
    def _vr_eligible(x: torch.Tensor, params: dict) -> bool:
        return VR and x.dim() == 2 and 1 < x.shape[1] and x.shape[0] * x.shape[1] <= _MAX_ROWS \
            and bool(params.get("recurrent_history")) and params.get("cache") is not None \
            and params.get("block_table") is not None and params.get("cache_seqlens") is not None

    def _verify_rows(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        """VR verify (see VR): x (bsz, n) token ids at positions cache_seqlens .. + n -> logits
        (bsz, n, vocab) from bsz * n decode rows, in the step graph when it takes them, else the
        eager decode step. The caller's params are not changed: the rows run on a copy, with
        their own per-device tensor cache (its tables are new tensors)"""
        p, xr, bsz, n = self._vr_rows(x, params)
        if self.step_graphs.eligible(xr, p):
            y = self.step_graphs.forward(xr, p)
        else:
            y = super().forward_ls(xr, p)
        return self._vr_finish(params, p, y, bsz, n)

    def _vr_rows(self, x: torch.Tensor, params: dict) -> tuple:
        """The VR rows of a verify pass: (params copy, x (bsz * n, 1), bsz, n)"""
        bsz, n = x.shape
        sl, bt = params["cache_seqlens"], params["block_table"]
        p = dict(params)
        p["dev_cache"] = {}
        p["recurrent_history"] = False
        p["cache_seqlens"] = (sl[:, None] + torch.arange(n, dtype = sl.dtype, device = sl.device)[None]).flatten()
        p["block_table"] = bt.repeat_interleave(n, dim = 0)
        p.pop("_mla_host_seqlens", None)   # the ring plan's host copy is of the (bsz,) seqlens
        if params.get("hy4_ring") is not None:
            # the rows of a sequence share its ring slot and window_beg
            p["hy4_ring"] = params["hy4_ring"].expand(n)
            p["recurrent_states"] = [s for s in params["recurrent_states"] for _ in range(n)]
        if isinstance(params.get("positions"), torch.Tensor):
            p["positions"] = params["positions"].repeat_interleave(n, dim = 0)
        # VM1: prepare_inputs took the rows' rope deltas from the (bsz,) positions; each sequence's
        # n rows share its delta and its last image slot
        if params.get("hy4_rope_delta") is not None:
            p["hy4_rope_delta"] = params["hy4_rope_delta"].repeat_interleave(n, dim = 0)
        if params.get("hy4_last_mm_slot") is not None:
            p["hy4_last_mm_slot"] = [m for m in params["hy4_last_mm_slot"] for _ in range(n)]
        p.pop("_hy4_rows_ok", None)
        if isinstance(params.get("input_ids"), torch.Tensor):
            p["input_ids"] = params["input_ids"].reshape(bsz * n, 1)
        history = params.get("engram_history")
        if history is not None:
            # (bsz, ngram - 1 + n) -> per row its own ngram - 1 previous ids and its id
            k = self.config.engram_ngram_size
            p["engram_history"] = history.unfold(1, k, 1).reshape(bsz * n, k)
        return p, x.reshape(bsz * n, 1), bsz, n

    @staticmethod
    def _vr_finish(params: dict, p: dict, y: torch.Tensor, bsz: int, n: int) -> torch.Tensor:
        if p.get("export_states") is not None:
            # rows of a sequence back together: (bsz * n, 1, D) -> (bsz, n, D)
            params["export_states"] = [t.view(bsz, n, -1) for t in p["export_states"]]
        return y.view(bsz, n, -1)

    def dfly_hooks(self, layers: tuple | None, drafter = None):
        """DFly2 target hooks (docs/dfly2-design.md P2): the decode step of each attention layer
        in layers keeps its selection snapshot (HyV4MLA.snap); None turns them off. Captured
        graphs go, so the next steps capture again with (or without) the snapshot. The final
        hidden export is per forward: params["export_state_norm_keys"] = {"model.norm"}.
        drafter (weakly held): its draft graphs and carry go with this model's graphs and unload"""
        self._dfly_drafter = weakref.ref(drafter) if drafter is not None else None
        on = set(layers or ())
        for m in self._attn_modules():
            m.snap = m.layer_idx in on
            m._snap = None
        self.drop_graphs()

    def _attn_modules(self) -> list:
        """The attention layers that run in this process: under TP the output rank's live layers (TR1; TP2-B:
        every layer has a head share there; TP2-A arm: the DFly2 target layers are pinned there), not the
        main-process modules, which hold no tensors"""
        if not self.loaded_tp:
            return [m for m in self if isinstance(m, HyV4MLA)]
        return [s for top in self.tp_output_context()["modules"] for s in top if isinstance(s, HyV4MLA)]

    def _drafter(self):
        r = getattr(self, "_dfly_drafter", None)
        return r() if r is not None else None

    @override
    def unload(self):
        self.step_graphs.clear()
        self.tp_step_graphs.clear(unload = True)     # every rank's step graphs, while the ranks are still up
        d = self._drafter()
        if d is not None:
            d.drop_graphs()
            d.carry = None
        super().unload()

    def hy4_ring_replicas(self) -> int:
        """Copies of each sliding layer's ring (and its checkpoints): one per rank under TP2-B (replicated),
        else 1. HyV4RingState books its checkpoint size times this (host RAM of the checkpoint LRU)"""
        if not self.loaded_tp or mla_tp.TP_ATTN != "heads":
            return 1
        return len(self.active_devices)

    def drop_graphs(self):
        """Forget every captured decode graph: the step graphs and the attention layers' own. The
        next decode steps capture again. LoRA load and unload call this (model/lora.py): a graph
        replays the Linear ops it saw at capture, with or without an adapter."""
        self.step_graphs.clear()
        self.tp_step_graphs.clear()                     # TP: every rank's decode step graphs
        if self.loaded_tp:
            self.tp_dispatch_all(mp_drop_attn_graphs, ())       # every rank's own attention graphs
        else:
            for m in self:
                if isinstance(m, HyV4MLA):
                    m.drop_graphs()
        d = self._drafter()
        if d is not None:
            d.drop_graphs()

    def mrope_positions(self, ids: torch.Tensor, embeddings: list) -> tuple:
        """Job admission (cap mrope_positions, docs/vision-design.md 2.2): prompt ids (1, L) with MM
        ids -> (table int32 (3, L), delta, last image slot), (None, 0, -1) for a text prompt. Raises
        MRopeError when the prompt cannot get HF-exact positions (video, raw <img_pad>, an image at
        slot 0 or 1, ...) or when its first decode slot L - 1 sits below graph_min_slot (VM3: its own
        4-token group would start inside the image)"""
        table, delta, last = mr.hy4_mrope_positions(ids, embeddings)
        if table is not None:
            mr.check_decode_invariant(ids.shape[-1] - 1, last)
        return table, delta, last

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        # The Engram layers hash the token ids. Without a cache they run from position 0 on
        # params["input_ids"] alone. Image rows: the Embedding takes the raw MM ids (prepare_for_attn),
        # Engram and the id plane <img_pad> (VM8; HF hashes the expanded <img_pad> ids)
        eng = mr.engram_ids(input_ids, self.config.image_token_id) if self.vision_on else input_ids
        params["input_ids"] = eng
        x = prepare_for_attn(input_ids, params)
        if self.vision_on:
            self._rope_params(input_ids, params)
        cache = params.get("cache")
        if cache is not None and self.ring_mode != "0":
            # the ring's plan of this pass from the states (asserts I1-I5); its kind follows the path
            # the sliding layers take: in place for decode and VR rows, the chunk path otherwise
            bsz, n = input_ids.shape
            inplace = n == 1 or (VR and bool(params.get("recurrent_history")) and bsz * n <= _MAX_ROWS)
            params["hy4_ring"] = ring.plan_pass(params, n, inplace)
        if cache is not None and self.config.engram_layer_ids:
            config = self.config
            layer = self._ids_layer(cache)
            seqlens, block_table = params["cache_seqlens"], params["block_table"]
            before = torch.arange(1 - config.engram_ngram_size, 0)[None]
            prev = layer.read_ids(block_table, seqlens.cpu().long()[:, None] + before, config.engram_pad_id)
            layer.update_ids_direct(seqlens, block_table, eng, eng.shape[-1])
            params["engram_history"] = torch.cat((prev, eng.cpu().long()), dim = 1)
        return x

    def _rope_params(self, input_ids: torch.Tensor, params: dict):
        """3D M-RoPE params of a forward (vision loaded; hy_v4_mrope.py). A prefill chunk of an
        image prompt (job.py: params["mrope_table"] (3, L), "mrope_delta"): "hy4_rp3" = the rope
        positions rp of its slots from the first slot of its first slot's 4-token group on (VM4: a
        group that started in the chunk before ropes its key at its own first slot), "hy4_rp3_base"
        that slot. Decode / verify rows (Generator, params["positions"] = kv_position + rope offset):
        "hy4_rope_delta" (bsz,) int32 per sequence (VM1, before _verify_rows repeats it), set only
        when a row has a delta (text-only batches keep today's graphs)"""
        table = params.get("mrope_table")
        if table is not None:
            bsz, n = input_ids.shape
            if bsz != 1:
                raise mr.MRopeError(f"an image prompt chunk is one sequence, got {bsz}")
            sl = params.get("cache_seqlens")
            p0 = int(sl.reshape(-1)[0]) if isinstance(sl, torch.Tensor) else 0
            base = p0 - p0 % mr.INDEX_RATIO
            params["hy4_rp3"] = mr.rp(torch.arange(base, p0 + n), table.cpu(), int(params["mrope_delta"]))
            params["hy4_rp3_base"] = base
            return
        pos, sl = params.get("positions"), params.get("cache_seqlens")
        if isinstance(pos, torch.Tensor) and isinstance(sl, torch.Tensor) and pos.dim() == 1 and pos is not sl:
            d = mr.rope_deltas(pos.cpu() if pos.device.type != "cpu" else pos,
                               sl.cpu() if sl.device.type != "cpu" else sl)
            if bool((d != 0).any()):
                params["hy4_rope_delta"] = d

    def _ids_layer(self, cache):
        """The cache layer holding the token id plane (layer 0). Under TP the output rank runs in this process
        and holds layer 0 (TP2-B: every rank holds a head share and a full cache replica; the main process
        reads and writes the output rank's id plane, the other replicas' id planes stay unused; TP2-A arm:
        layer 0 is pinned there): its live cache layer, not the main-process stub's"""
        if not self.loaded_tp:
            return cache.layers[0, 0]
        for m in self.tp_output_context()["kv_modules"]:
            if isinstance(m, HyV4MLA) and m.layer_idx == 0:
                return m.tp_cache_lookup[id(cache)]
        raise RuntimeError("TP: attention layer 0 (the Engram id plane) is not on the output rank")

    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        # The checkpoint's chat template without reasoning (reasoning_effort no_think)
        s, m, e = "<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>"
        p = f"{s}system{m}{system_prompt or ''}<｜reasoning_mode:opensource｜>reasoning_effort:no_think{e}"
        p += f"{s}user{m}{prompt}{e}"
        p += f"{s}assistant{m}<think:opensource></think:opensource>"
        return p
