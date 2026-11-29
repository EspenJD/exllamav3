from __future__ import annotations
from typing_extensions import override
import os, weakref
import torch
from ..model.model import Model
from ..modules import RMSNorm, Linear
from ..modules.attn import prepare_for_attn
from ..modules.arch_specific.hy_v4_mla import HyV4MLA
from ..modules.arch_specific.hy_v4_dfly import HyV4DFlyBlock, HyV4DFlyFusion, HyV4DFlyCorrection, HyV4DFlyEmbed
from ..util.device_copy import to_device, needs_bounce
from ..util.tensor import g_tensor_cache
from ..ext import exllamav3_ext as ext
from ..constants import PAGE_SIZE
from ..modules.arch_specific.hy_v4_step_graph import _MAX_ROWS
from ..modules.arch_specific.hy_v4_mrope import MRopeError
from .hy_v4_flash_config import HyV4FlashConfig

# P5: a Generator draft round (block pass + greedy loop) as one CUDA graph per (bsz, w, block-table
# width) when every drafter module, the shared LM head and the target cache layers L sit on one
# device; two eager rounds per new key first. EXL3_HY4_DFLY_GRAPH=0: eager only
DFLY_GRAPH = (os.environ.get("EXL3_HY4_DFLY_GRAPH") or "1") != "0"
MAX_DFLY_GRAPHS = int(os.environ.get("EXL3_HY4_DFLY_MAX_GRAPHS") or "0")

# P6: coupled drafts at T > 0 (cap draft_coupled_sampling): the Generator peeks the seeds the
# verify will draw (Generator._draft_coupling) and the greedy loop picks with the target
# sampler's own Gumbel noise (ext.gumbel_argmax_rows). EXL3_HY4_DFLY_COUPLED=0: greedy drafts
DFLY_COUPLED = (os.environ.get("EXL3_HY4_DFLY_COUPLED") or "1") != "0"

# Fused FP16 lm_head GEMV + Philox Gumbel-Argmax for DFly2 greedy/coupled sampling (lossless).
# Under TP2 (EXL3_HY4_DFLY_TP_HEAD=1), shards vocab columns 50/50 across both GPUs inside the
# captured draft CUDA graph (~2x faster lm_head, zero extra VRAM on output GPU, ~354 MiB on peer).
DFLY_FUSED_HEAD = (os.environ.get("EXL3_HY4_DFLY_FUSED_HEAD") or "1") != "0"
DFLY_TP_HEAD = (os.environ.get("EXL3_HY4_DFLY_TP_HEAD") or "1") != "0"


# DFly2 drafter of Hy4-flash: component "dfly" of HyV4FlashConfig (Model.from_config(config,
# component = "dfly")), loaded by the target's load (pass it as draft_model): each draft layer i
# sits on the device of target layer L[i], whose cache layer it reads and writes; the fusion
# goes with layer 0; final_norm, correction, confidence head and the device embedding copy go
# with the target's LM head, which the drafter shares. Design: ~/ai/hy4-flash-port/docs/
# dfly2-design.md (P3; Generator integration P4). One draft pass per round, per sequence:
#   ids [b, M x w] at positions a..a+w (b = bonus token at a, M = mask id), x = E(ids)
#   x[0] = fusion(x[0], h_t)            h_t = target model.norm output at a - 1
#   5 layers (attention over the target's selection at a - 1 + the block, causal)
#   z = final_norm(h); for k = 1..w: c_k = correction(z[k], E(d_{k-1})), d_k = argmax(head(c_k))
# The target hooks (HyV4FlashModel.dfly_hooks) keep h_t (the model.norm export) and the
# selection snapshots of layers L at every decode / verify row. After each target forward the
# Generator calls update_kv_from_target, which copies the accepted row's h_t and S per job into
# the carry; the next draft round starts from it (P4). Pass an EMPTY Cache(drafter) as the
# Generator's draft_cache (the page table defrags target and draft caches in lockstep: the target
# cache under both names would be rotated twice); the draft pass gets the target cache through
# the cap draft_uses_target_cache.


class HyV4DFlyModel(Model):
    config_class = HyV4FlashConfig

    def __init__(self, config: HyV4FlashConfig, **kwargs):
        super().__init__(config, **kwargs)
        assert config.dfly_num_layers, "Hy4-flash: this checkpoint has no DFly2 drafter"
        cd = config.config_dict
        L = config.dfly_target_layers
        assert len(L) == config.dfly_num_layers, "dfly_target_kv_layers: one per draft layer"
        assert (cd.get("dfly_target_index_layer") or L) == L, "DFly2: index layers other than the KV layers"
        assert cd.get("dfly_mtp_fusion", "slot0") == "slot0", "DFly2: only the slot0 MTP fusion"
        assert cd.get("dfly_enable_hidden_correction", True) is True, "DFly2: needs the hidden correction"
        assert cd.get("dfly_context_local_window") in (None, 0), "DFly2: local window not supported"
        assert cd.get("dfly_target_index_topk", 2048) == config.index_candidate_topk, \
            "DFly2: index topk != target selection width"
        P = "model.dfly_layers"
        width = config.stc.get_tensor_meta(f"{P}.0.mlp.gate_proj.weight", optional = False)
        width = next(iter(width.values()))["shape"][0]              # 9216, not the config's 13824
        self.fusion = HyV4DFlyFusion(config, f"{P}.mtp_fusion")
        self.blocks = [HyV4DFlyBlock(config, f"{P}.{i}", i, L, width)
                       for i, L in enumerate(config.dfly_target_layers)]
        self.final_norm = RMSNorm(config, f"{P}.final_norm", config.rms_norm_eps, out_dtype = torch.half)
        self.correction = HyV4DFlyCorrection(config, f"{P}.hidden_correction")
        self.confidence = Linear(config, f"{P}.confidence_head.proj", config.hidden_size, 1, qmap = None,
                                 pad_to = 1, out_dtype = torch.float)
        self.embed = HyV4DFlyEmbed(config)
        self.modules = [self.fusion, *self.blocks, self.final_norm, self.correction, self.confidence, self.embed]
        self.logit_layer_idx = None
        self.caps.update({
            "supports_tp": False,
            "autosplit_load_fwd": False,
            "attach_target": True,
            "dflash_draft": True,
            # Reads and writes the target's cache layers in place: loaded by the target's load
            "load_with_target": True,
            "draft_uses_target_cache": True,
            "default_draft_size": config.dfly_block_size - 1,
            "draft_coupled_sampling": DFLY_COUPLED,
            # P1: prefill() is a no-op (the target's prefill leaves nothing to carry; a new job's first
            # round is a plain decode), so a PrefillPipeline needs no draft stage for it. Opt-in
            # (EXL3_HY4_PIPE_PREFILL=1) until gate P1-G passes
            "draft_prefill_noop": config.hy4_pipe_prefill,
            # TP2: runs whole on the target's output rank, where the target pins the layers it reads
            "tp_output_rank_only": True,
        })
        self.draft_verifier_params.update({"export_state_norm_keys": {"model.norm"}})
        self.attached_model = None
        self.snap_modules = {}
        # Per-job state from the last target forward (update_kv_from_target): the drafting round
        # after it starts from it. None: no draft this round (a plain decode refreshes it)
        self.carry = None
        self.carry_misses = 0
        # Plain rounds by cause (carry_misses is their sum): no_room (w < 1 at this bsz, or the VR
        # verify off), no_carry (no carry for a job: its first round, a batch change, a rewind),
        # page_check (a..a+w not in pages the sequence owns alone)
        self.miss_counts = {"no_room": 0, "no_carry": 0, "page_check": 0}
        self.caps["sparse_head_ar_steps"] = True
        self._graphs = {}
        self._pools = {}
        self._cap_stream = None
        self._cap_stream_raw = None
        self._graph_off = None
        self._proxies = {}
        self._fused_head = None

    def attach_to(self, target):
        if self.attached_model is not None and self.attached_model() is target:
            self.carry = None           # Model.load and the Generator both attach: a new run
            return
        kinds = target.config.layer_kinds
        Ls = self.config.dfly_target_layers
        for L in Ls:
            assert kinds[L] == "indexed", f"DFly2: target layer {L} is {kinds[L]}, needs an indexed layer"
        tp = getattr(target, "loaded_tp", False)
        if tp:
            # TP2: the output rank's live layers (the target pins layers L there); stubs hold no heads
            lc = target.tp_output_context()
            mods = [s for top in lc["modules"] for s in top if isinstance(s, HyV4MLA) and s.num_q_heads]
            dev = torch.device("cuda", target.tp_output_device)
            off = [m.key for m in self.modules if m.device is None or torch.device(m.device) != dev]
            assert not off, f"DFly2 under TP: modules {off} not on the output device {dev}"
        else:
            mods = [m for m in target if isinstance(m, HyV4MLA)]
        self.attached_model = weakref.ref(target)
        self._proxies = {}
        target.dfly_hooks(tuple(Ls), drafter = self)
        self.snap_modules = {m.layer_idx: m for m in mods if m.kind == "indexed" and m.layer_idx in Ls}
        assert len(self.snap_modules) == len(Ls), \
            f"DFly2: target layers {sorted(set(Ls) - set(self.snap_modules))} not in this process (TP: not pinned " \
            f"to the output rank)"
        self.carry = None

    def modules_for_tp(self, target) -> list:
        """The drafter's modules for a TP target load: all on the output device (TP2, cap tp_output_rank_only).
        attach_to(target) follows the load"""
        self.drop_graphs()
        self.carry = None
        self.attached_model = None
        return list(self.modules)

    def _lm(self):
        """The shared LM head: under TP the output rank's (pinned whole there), not the main-process stub"""
        t = self.target()
        if getattr(t, "loaded_tp", False):
            return t.tp_output_context()["logits_module"]
        return t.modules[t.logit_layer_idx]

    def sparse_head_linear(self):
        return self._lm()

    def _free_fused_head(self):
        fh = self._fused_head
        if fh is not None:
            self._fused_head = None
            h = fh.get("handle", 0)
            if h and hasattr(ext, "hgemv_gumbel_tp2_destroy"):
                ext.hgemv_gumbel_tp2_destroy(h)

    def __del__(self):
        try:
            self._free_fused_head()
        except Exception:
            pass

    def _get_fused_head(self, lm):
        if not DFLY_FUSED_HEAD or getattr(torch.version, "hip", None) is not None or not hasattr(ext, "hgemv_gumbel_argmax"):
            return None
        # Linear wrapper transforms (LoRA, pre/post scale, softcap, input padding) require stock forward
        if getattr(lm, "lora_a_tensors", None) or getattr(lm, "pre_scale", 1.0) != 1.0                 or getattr(lm, "softcap", 0.0) != 0.0 or getattr(lm, "post_scale", 1.0) != 1.0:
            return None
        inner = getattr(lm, "inner", None)
        if inner is None or type(inner).__name__ != "LinearFP16" or inner.bias is not None:
            return None
        w = inner.weight
        if w is None or not w.is_cuda or w.dim() != 2 or w.dtype != torch.float16                 or w.stride(1) != 1 or (w.shape[1] & 7) != 0 or (w.stride(0) & 7) != 0                 or (w.data_ptr() & 15) != 0 or getattr(lm, "in_features", w.shape[0]) != w.shape[0]:
            return None
        dev1 = torch.device(w.device)
        t = self.target()
        tp = getattr(t, "loaded_tp", False)
        active = list(getattr(t, "active_devices", []) or []) if tp else []
        peers = [d for d in active if d != dev1.index] if (DFLY_TP_HEAD and hasattr(ext, "hgemv_gumbel_argmax_tp2")) else []
        dev0_idx = peers[0] if (len(peers) == 1 and w.shape[1] >= 128 and w.shape[0] <= 16384
                                and not needs_bounce(dev1, torch.device("cuda", peers[0]))) else -1
        key = (w.data_ptr(), dev1.index, dev0_idx, int(w.shape[0]), int(w.shape[1]))
        fh = self._fused_head
        if fh is not None and fh["key"] == key:
            return fh
        # Never allocate/sync/destroy inside an active CUDA graph capture
        if torch.cuda.is_current_stream_capturing():
            return None
        if fh is not None:
            self.drop_graphs()
        self._free_fused_head()
        K, V = int(w.shape[0]), int(w.shape[1])
        fh = {
            "key": key,
            "dev1": dev1,
            "w_full": w,
            "ws1": torch.empty((8,), dtype = torch.long, device = dev1),
            "pick": torch.empty((8,), dtype = torch.long, device = dev1),
            "handle": 0,
        }
        if dev0_idx >= 0:
            n0 = ((V // 2) // 64) * 64
            if n0 > 0 and (V - n0) > 0 and ((V - n0) & 7) == 0:
                h = ext.hgemv_gumbel_tp2_create(dev0_idx, dev1.index)
                if h:
                    dev0 = torch.device("cuda", dev0_idx)
                    fh["w0"] = w[:, :n0].contiguous().to(dev0)
                    fh["w1"] = w[:, n0:]
                    fh["handle"] = h
        self._fused_head = fh
        return fh

    def _tp_cache(self, cache):
        """Under TP the target cache's layers L as the output rank holds them (the main-process cache layers
        hold no tensors); None for a layer-split target. One proxy per cache, kept with the draft graphs"""
        t = self.target()
        if cache is None or not getattr(t, "loaded_tp", False):
            return None
        p = self._proxies.get(id(cache))
        if p is None or p.cache is not cache:
            layers = {(L, 0): m.tp_cache_lookup[id(cache)] for L, m in self.snap_modules.items()}
            p = self._proxies[id(cache)] = _TPCacheProxy(cache, layers)
        return p

    def modules_with_target(self, target) -> dict[int, list]:
        """Placement for the target's loader (Model.load): {target module index: modules loaded
        right after it, on its device}. Call after attach_to()"""
        assert self.attached_model is not None and self.attached_model() is target, \
            "DFly2: attach_to(target) before planning its placement"
        # Once per target load: graphs and carry of an earlier load hold freed tensors (review S2)
        self.drop_graphs()
        self.carry = None
        where = {}
        for i, m in enumerate(target.modules):
            attn = getattr(m, "attn", None)
            if isinstance(attn, HyV4MLA):
                where[attn.layer_idx] = i
        plan = {}
        place = lambda t, *ms: plan.setdefault(t, []).extend(ms)
        place(where[self.config.dfly_target_layers[0]], self.fusion)
        for blk in self.blocks:
            place(where[blk.layer_idx], blk)
        place(target.logit_layer_idx, self.final_norm, self.correction, self.confidence, self.embed)
        return plan

    def target(self):
        am = self.attached_model() if self.attached_model is not None else None
        assert am is not None, "DFly2: not attached to a target"
        return am

    @override
    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, params: dict, **kwargs) -> torch.Tensor:
        """Draft pass. input_ids (bsz, >= 1): the last column is the bonus token b at position a.
        params: "cache" = the TARGET cache, "block_table" (bsz, pages) int32 covering a..a+w,
        "cache_seqlens" (bsz,) int32 = a, "dfly_hidden" (bsz, D) FP16 = the target's model.norm
        output at a - 1, "dfly_snap" {L: (bsz, 2048) int32} = the target layer L selection at
        a - 1, "dfly_draft_len" w (the block has w + 1 rows; the caller owns the pages).
        Returns z (bsz, w + 1, D) FP16 (final_norm output) for sample_from_state.
        From the Generator (params["draft_jobs"], design P4): h_t and S come from the carry, w is
        the round's window (params["draft_window"]) capped so the verify's bsz * (w + 1) rows take
        the graphed VR path (the carry needs its snapshots); with no valid carry or no room it sets
        params["draft_confidence_len"] = 0 (no draft this round) and returns None."""
        cache = params.get("cache")
        proxy = self._tp_cache(cache)
        if proxy is None:
            return self._forward(input_ids, params)
        params["cache"] = proxy
        try:
            return self._forward(input_ids, params)
        finally:
            params["cache"] = cache

    def _forward(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        bsz = input_ids.shape[0]
        if "draft_jobs" in params:
            w = self._round_setup(params, bsz)
            if not w:
                params["draft_confidence_len"] = 0
                return None
            ids = self._graph_round(input_ids, params, bsz, w)
            if ids is not None:
                params["dfly_ids"] = ids
                return ids
        else:
            # Direct call (tests): the caller owns the block table and states w
            w = int(params["dfly_draft_len"])
        return self._pass(input_ids, params, w)

    def _pass(self, input_ids: torch.Tensor, params: dict, w: int) -> torch.Tensor:
        """The block forward: bonus + w masks -> z (bsz, w + 1, D) FP16"""
        bsz = input_ids.shape[0]
        params["dfly_dev"] = {}
        emb = self.embed
        ids = torch.full((bsz, w + 1), self.config.dfly_mask_token_id, dtype = torch.long, device = emb.device)
        ids[:, 0] = to_device(input_ids[:, -1], emb.device)
        params["dfly_bonus"] = ids[:, 0]
        params["dfly_bt"] = params["block_table"]
        params["dfly_a"] = params["cache_seqlens"]
        x = to_device(emb.forward(ids, params), self.fusion.device).float()
        x[:, 0] = self.fusion.forward(x[:, 0].contiguous(), params)
        for blk in self.blocks:
            x = blk.forward(to_device(x, blk.device), params)
        return self.final_norm.forward(to_device(x, self.final_norm.device), params, out_dtype = torch.half)

    @torch.inference_mode()
    def sample_from_state(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        """state z (bsz, w + 1, D) FP16 -> ids (bsz, w + 1) = [b, d_1..d_w] (the Generator crops
        column 0). Greedy: d_k = argmax(head(correction(z[k], E(d_{k-1})))), on device, no host
        sync. With params["dfly_conf"] = True, the confidence s_k (bsz, w) FP32 replaces it.
        None (a round forward skipped) gives None; a graphed round's forward already returned the ids"""
        if state is None:
            return None
        if params.get("dfly_ids") is state:
            return state
        return self._greedy(state, params)

    def _greedy(self, state: torch.Tensor, params: dict) -> torch.Tensor:
        lm = self._lm()
        dev = self.correction.device
        z = to_device(state, dev)
        bsz, n, _ = z.shape
        out = torch.empty((bsz, n), dtype = torch.long, device = dev)
        out[:, 0] = to_device(params["dfly_bonus"], dev)
        want_conf = params.get("dfly_conf") is True
        conf = []
        coupled = params.get("draft_seeds") is not None
        sh = getattr(lm, "sparse_head", None)
        sh_flag = params.get("sparse_head") if sh is not None else None
        use_sh = sh_flag is True and sh.ready
        probe_sh = sh_flag == "probe" and sh.ready and not coupled and not torch.cuda.is_current_stream_capturing()
        probe_picks = []
        if coupled:
            # P6: d_k = argmax(l * inv_temp + G(seed_{k-1}, id)) where flag 1, else argmax; seed
            # k - 1 is the draw the verify's row k - 1 (which checks d_k) takes
            ld = torch.device(lm.device)
            seeds = to_device(params["draft_seeds"], ld)
            it = to_device(params["draft_inv_temp"], ld)
            fl = to_device(params["draft_flag"], ld)
            ws = torch.empty((bsz,), dtype = torch.long, device = ld)
            pick = torch.empty((bsz,), dtype = torch.long, device = ld)
        for k in range(1, n):
            params["dfly_prev_emb"] = self.embed.forward(out[:, k - 1], params)
            c = self.correction.forward(z[:, k].contiguous(), params).half()[:, None]
            if use_sh:
                c2 = to_device(c[:, 0], lm.device)
                if coupled:
                    lk = sh._transform(sh._logits(c2, use_alloc = True))
                    ext.gumbel_argmax_rows(lk, it, seeds[:, k - 1].contiguous(), fl, ws, pick,
                                           sh.n_alloc, sh.cols)
                    out[:, k] = to_device(pick, dev)
                else:
                    sp_pick, _ = sh.argmax(c2, use_alloc = True)
                    out[:, k] = to_device(sp_pick, dev)
            else:
                fh = self._get_fused_head(lm) if (not probe_sh and bsz <= 8) else None
                used_fh = False
                if fh is not None:
                    c_lm = to_device(c[:, 0], lm.device).contiguous()
                    n_unpad = int(lm.out_features_unpadded) if getattr(lm, "trim_padded_out", False) else int(fh["w_full"].shape[1])
                    vlim = min(int(params["draft_vocab"]), n_unpad) if coupled else n_unpad
                    sd_k = seeds[:, k - 1].contiguous() if coupled else None
                    it_k = it if coupled else None
                    fl_k = fl if coupled else None
                    pk = fh["pick"][:bsz]
                    if fh["handle"]:
                        used_fh = ext.hgemv_gumbel_argmax_tp2(
                            fh["handle"], c_lm, fh["w0"], fh["w1"],
                            it_k, sd_k, fl_k, pk, vlim,
                        )
                    else:
                        used_fh = ext.hgemv_gumbel_argmax(
                            c_lm, fh["w_full"], it_k, sd_k, fl_k, fh["ws1"][:bsz], pk, vlim, 0,
                        )
                    if used_fh:
                        out[:, k] = to_device(pk, dev)
                if not used_fh:
                    logits = lm.forward(to_device(c, lm.device), {})
                    if coupled:
                        lk = logits[:, 0]
                        ext.gumbel_argmax_rows(lk, it, seeds[:, k - 1].contiguous(), fl, ws, pick,
                                               min(int(params["draft_vocab"]), lk.shape[-1]))
                        out[:, k] = to_device(pick, dev)
                    else:
                        out[:, k] = to_device(logits[:, 0].argmax(dim = -1), dev)
                        if probe_sh:
                            sp_pick, _ = sh.argmax(to_device(c[:, 0], lm.device), use_alloc = True)
                            probe_picks.append(sp_pick)
            if want_conf:
                cc = to_device(c, self.confidence.device)
                conf.append(torch.sigmoid(self.confidence.forward(cc, {})[:, 0, 0].float()))
        params.pop("dfly_prev_emb", None)
        if probe_sh and probe_picks:
            sh.record_probe(out[:, 1:].to(lm.device), torch.stack(probe_picks, dim = 1))
        if want_conf:
            params["dfly_conf"] = torch.stack(conf, dim = 1)
        return out

    def _graph_round(self, input_ids: torch.Tensor, params: dict, bsz: int, w: int) -> torch.Tensor | None:
        """P5: the round (block pass + greedy loop) as a CUDA graph; returns the ids (bsz, w + 1) (a
        copy of the graph's static output, which the next replay overwrites), or None (eager).
        Inputs go into the key's static buffers first: bonus ids, block table and a from the pinned
        staging (stream-ordered), h_t and S from the carry. The block table is padded to a power
        of two pages (page 0 in the pad; the round touches only pages up to (a + w) // PAGE_SIZE,
        which _round_setup checked are owned), so the graph count grows with log2 of the context
        as the target's decode graphs (HyV4MLA._decode). The graph keeps references to the
        g_tensor_cache scratch it captured (as the target's decode graphs)"""
        if not DFLY_GRAPH or self._graph_off is not None or params.get("dfly_conf") is True \
                or torch.cuda.is_current_stream_capturing():
            return None
        dev = torch.device(self.embed.device)
        cache = params["cache"]
        layers = [cache.layers[L, 0] for L in self.config.dfly_target_layers]
        lm = self._lm()
        on = [m.device for m in self.modules] + [lm.device] + [l.k.device for l in layers]
        if any(d is None or torch.device(d) != dev for d in on):
            self._graph_off = "the drafter, the LM head and target cache layers " + \
                f"{self.config.dfly_target_layers} are not on one device ({sorted(set(str(d) for d in on))})"
            print(f" -- DFly2 draft graph: off for this load: {self._graph_off}")
            return None
        bt, a, h, S = params["block_table"], params["cache_seqlens"], params["dfly_hidden"], params["dfly_snap"]
        K = next(iter(S.values())).shape[1]
        W = bt.shape[1]
        Wp = 1 << max(W - 1, 0).bit_length()
        if Wp != W:
            pad = bt.new_zeros((bsz, Wp))
            pad[:, :W] = bt
            bt = pad
        coupled = params.get("draft_seeds") is not None
        vocab = int(params["draft_vocab"]) if coupled else None
        dl = params.get("dfly_delta")
        sh = getattr(lm, "sparse_head", None)
        sh_flag = params.get("sparse_head") if sh is not None else None
        if sh_flag == "probe":
            return None
        use_sh = sh_flag is True and sh.ready
        sh_key = (
            id(sh),
            sh.weight.data_ptr(),
            sh.cols.data_ptr(),
            sh._scratch.data_ptr() if sh._scratch is not None else 0,
            sh.bias.data_ptr() if sh.bias is not None else 0,
            sh.n_alloc,
            sh.fused,
        ) if use_sh else None
        # Whole-pool reset if any cached graph holds a freed or reallocated SparseHead (never partially evict from a shared CUDA graph pool!)
        stale_sh = any(
            v.get("sh_ref") is not None and (
                v["sh_ref"]() is None
                or (use_sh and v["sh_ref"]() is sh and v.get("sh_key") != sh_key)
            )
            for v in self._graphs.values()
        )
        if stale_sh:
            self.drop_graphs()
        # a round with the rows' rope delta (image prompts, VM7) is another graph than one without
        key = (id(cache), bsz, w, Wp, K, h.dtype, vocab, dl is not None, sh_key) + \
              tuple(t.data_ptr() for l in layers for t in (l.k, l.v))
        st = self._graphs.get(key)
        if st is not None and (not use_sh or (st.get("sh_ref") is not None and st["sh_ref"]() is sh)):
            self._graphs[key] = self._graphs.pop(key)
        else:
            if st is not None or (MAX_DFLY_GRAPHS > 0 and len(self._graphs) >= MAX_DFLY_GRAPHS):
                self.drop_graphs()
            st = self._graphs[key] = {
                "warm": 0, "sh_ref": weakref.ref(sh) if use_sh else None, "sh_key": sh_key, "ids": torch.zeros((bsz, 1), dtype = torch.long, device = dev),
                "bt": torch.zeros((bsz, Wp), dtype = torch.int32, device = dev),
                "a": torch.zeros((bsz,), dtype = torch.int32, device = dev),
                "h": torch.empty((bsz, h.shape[-1]), dtype = h.dtype, device = dev),
                "S": {L: torch.empty((bsz, K), dtype = torch.int32, device = dev) for L in S},
            }
            if coupled:
                st["sd"] = torch.zeros((bsz, w), dtype = torch.long, device = dev)
                st["it"] = torch.ones((bsz,), dtype = torch.float, device = dev)
                st["fl"] = torch.zeros((bsz,), dtype = torch.int, device = dev)
            if dl is not None:
                st["delta"] = torch.zeros((bsz,), dtype = torch.int32, device = dev)
        with torch.cuda.device(dev):
            st["ids"].copy_(input_ids[:, -1:], non_blocking = True)
            st["bt"].copy_(bt, non_blocking = True)
            st["a"].copy_(a, non_blocking = True)
            if dl is not None:
                st["delta"].copy_(dl)
            st["h"].copy_(h)
            for L, s in S.items():
                st["S"][L].copy_(s)
            if coupled:
                st["sd"].copy_(params["draft_seeds"][:, :w])
                st["it"].copy_(params["draft_inv_temp"])
                st["fl"].copy_(params["draft_flag"])
            if "graph" in st:
                st["graph"].replay()
                return st["out"].clone()
            p = {"cache": cache, "block_table": st["bt"], "cache_seqlens": st["a"], "dfly_hidden": st["h"],
                 "dfly_snap": st["S"]}
            if use_sh:
                p["sparse_head"] = True
            if dl is not None:
                p["dfly_delta"] = st["delta"]
            if coupled:
                p.update(draft_seeds = st["sd"], draft_inv_temp = st["it"], draft_flag = st["fl"], draft_vocab = vocab)
            if st["warm"] < 2:
                st["warm"] += 1
                return self._greedy(self._pass(st["ids"], p, w), p)
            if self._cap_stream is None:
                if hasattr(ext, "cuda_stream_create_nonpooled"):
                    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
                    raw = ext.cuda_stream_create_nonpooled(dev_idx)
                    self._cap_stream = torch.cuda.ExternalStream(raw, device = dev)
                    self._cap_stream_raw = (dev_idx, raw)
                else:
                    self._cap_stream = torch.cuda.Stream(device = dev)
                with torch.cuda.stream(self._cap_stream):
                    a = torch.zeros((16, 16), dtype = torch.half, device = dev)
                    torch.mm(a, a)
                self._cap_stream.synchronize()
            # One memory pool per device for all draft graphs (as StepGraphs): rounds replay one at a
            # time on one stream and each hands out a copy of its output (review S5)
            pool = self._pools.get(dev)
            if pool is None:
                pool = self._pools[dev] = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g, pool = pool, stream = self._cap_stream, capture_error_mode = "thread_local"):
                    st["out"] = self._greedy(self._pass(st["ids"], p, w), p)
            except Exception:
                # No retry each round (review S6): eager rounds until the next load, said once
                self.drop_graphs()
                self._graph_off = "capture failed"
                print(" !! DFly2 draft graph: capture failed, draft graphs off until the next load")
                raise
            st["graph"] = g
            st["keep"] = [v for _, v in g_tensor_cache.cache.values() if v.device == dev]
            g.replay()
            return st["out"].clone()

    def drop_graphs(self):
        """Forget the draft graphs and their pool: the target was reloaded or its graphs dropped
        (LoRA load/unload calls HyV4FlashModel.drop_graphs, which calls this)"""
        if self._graphs and torch.cuda.is_available():
            for dev in list(self._pools):
                torch.cuda.synchronize(dev)
        self._graphs.clear()
        self._pools.clear()
        self._proxies = {}
        self._free_fused_head()

    @override
    def unload(self):
        self.drop_graphs()
        self._free_fused_head()
        self._graph_off = None
        if self._cap_stream_raw is not None:
            dev_idx, raw = self._cap_stream_raw
            self._cap_stream_raw = None
            self._cap_stream = None
            if hasattr(ext, "cuda_stream_destroy_nonpooled"):
                ext.cuda_stream_destroy_nonpooled(dev_idx, raw)
        else:
            self._cap_stream = None
        self.carry = None
        super().unload()

    def _miss(self, kind: str) -> int:
        self.carry_misses += 1
        self.miss_counts[kind] += 1
        return 0

    def _round_setup(self, params: dict, bsz: int) -> int:
        """Generator round (design P4): this round's draft length w, 0 for no draft. Sets
        params "dfly_hidden" and "dfly_snap" from the carry. A row's carry is valid when the last
        target forward left it for the same job at the job's current K/V position a (the bonus
        token sits at a, h_t and S belong to a - 1) and the job was not rewound in it. Page check
        (decision 10): a..a+w lie in pages of the sequence (its block table row is the
        sequence's own, the Generator copies it). w: the window, at most the trained block, and
        bsz * (w + 1) <= the step graph's row cap, so the verify takes the VR path whose
        snapshots give the next carry.
        3D M-RoPE (VM7): with an image prompt in the batch, params["dfly_delta"] = the rows' rope
        deltas (int32 host); a round of a job still inside its prompt (a < L) raises MRopeError"""
        from .hy_v4_flash import VR
        jobs = params["draft_jobs"]
        window = int(params.get("draft_window") or 0)
        w = min(window, self.caps["default_draft_size"], _MAX_ROWS // max(bsz, 1) - 1)
        c = self.carry
        if w < 1 or not VR:
            return self._miss("no_room")
        if c is None or len(jobs) != bsz:
            return self._miss("no_carry")
        rows, pages = [], []
        for job in jobs:
            if len(job.sequences) != 1:
                return self._miss("no_carry")
            seq = job.sequences[0]
            i = c["row"].get(id(job))
            if i is None or c["a"][i] != seq.kv_position:
                return self._miss("no_carry")
            first, last = seq.kv_position // PAGE_SIZE, (seq.kv_position + w) // PAGE_SIZE
            if last >= len(seq.allocated_pages) or last >= seq.block_index_tensor.shape[-1] or \
                    any(seq.allocated_pages[p].ref_count != 1 for p in range(first, last + 1)):
                return self._miss("page_check")
            rows.append(i)
            pages += seq.allocated_pages[first:last + 1]
        if self.target().caps.get("mrope_positions"):
            ds = []
            for job in jobs:
                table = getattr(job, "alt_rope_pos", None)
                L = table.shape[-1] if table is not None else 0
                a = job.sequences[0].kv_position
                if a < L:
                    raise MRopeError(f"DFly2 round at position {a}, inside the image prompt of {L} slots "
                                     f"(VM7: the draft ropes at slot + delta)")
                ds.append(int(job.alt_rope_offset))
            if any(ds):
                params["dfly_delta"] = torch.tensor(ds, dtype = torch.int32)
        # The draft overwrites rows a..a+w: a page there may still hold a finished sequence's K/V
        # it would revert to (add_ref_unique backs it up) when the job ends before the target writes
        # it. That content is gone now, so it must not come back as valid cache (review S1)
        for page in pages:
            page.can_revert = False
        h, S = c["h"], c["S"]
        if rows != list(range(len(c["a"]))):
            # The batch lost jobs since the carry (finished, requeued): keep the rows of the rest
            idx = torch.tensor(rows, dtype = torch.long)
            h = h.index_select(0, idx.to(h.device))
            S = {L: s.index_select(0, idx.to(s.device)) for L, s in S.items()}
        params["dfly_hidden"] = h
        params["dfly_snap"] = S
        if w < window:
            params["draft_confidence_len"] = w
        return w

    @torch.inference_mode()
    def update_kv_from_target(self, target_hidden: list | None, cache, params: dict, lengths: list[int] = None):
        """The carry for the next draft round (design P4). No K/V to write: the draft pass writes its
        block into the target's cache layers and the verify rewrites those rows. After a decode or
        verify forward (lengths: accepted length per batch row, 1 for a plain decode row), row
        r = length - 1 of each job sits at a' - 1, a' its new K/V position: h_t = the model.norm
        export at [b, r], S = layer L's selection snapshot at [b, r]. One index op per tensor; the
        result is a copy (both are step-graph tensors the next replay overwrites). Prefill (lengths
        None) changes nothing: a new job is not in the carry, its first round is a plain decode"""
        if lengths is None:
            return
        self.carry = None
        jobs = params.get("draft_jobs")
        if not jobs or not target_hidden or target_hidden[0] is None or len(jobs) != len(lengths) \
                or any(len(job.sequences) != 1 for job in jobs):
            return
        bsz = len(jobs)
        h = target_hidden[0]
        if h.numel() % (bsz * h.shape[-1]):
            return
        n = h.numel() // (bsz * h.shape[-1])
        if not all(1 <= l <= n for l in lengths):
            return
        snaps = {}
        for L, m in self.snap_modules.items():
            s = m._snap
            if s is None or s.shape[0] != bsz * n:
                return
            snaps[L] = s
        flat = torch.tensor([b * n + l - 1 for b, l in enumerate(lengths)], dtype = torch.long)
        on_dev = {}
        def take(t):
            i = on_dev.get(t.device)
            if i is None:
                i = on_dev[t.device] = flat.to(t.device)
            return t.index_select(0, i)
        rewound = params.get("rewound_jobs") or ()
        self.carry = {
            "jobs": list(jobs),         # keeps the job objects alive, so their ids stay unique
            "row": {id(job): i for i, job in enumerate(jobs) if id(job) not in rewound},
            "a": [job.sequences[0].kv_position for job in jobs],
            "h": take(h.reshape(bsz * n, h.shape[-1])),
            "S": {L: take(s) for L, s in snaps.items()},
        }

    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return prepare_for_attn(input_ids, params)

    @override
    def prefill(self, input_ids: torch.Tensor, params: dict | None = None):
        # No cache of its own; the target's prefill leaves h_t and S for the first round (P4). Cap
        # draft_prefill_noop relies on this staying a no-op
        return


class _TPCacheProxy:
    """The target cache as the draft pass sees it under TP2: layers (L, 0) are the output rank's live cache
    layers of the target layers L; every other attribute is the cache's own"""

    def __init__(self, cache, layers: dict):
        self.cache = cache
        self.layers = layers

    def __getattr__(self, name):
        return getattr(self.cache, name)
