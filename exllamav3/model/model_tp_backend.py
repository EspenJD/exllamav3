import os
import math
import datetime
from urllib.parse import urlparse
import torch
import torch.distributed as dist
import time
import numpy as np
from .model_tp_cuda import (
    cuda_host_register,
    cuda_host_unregister,
    cuda_host_get_device_pointer,
    cuda_device_get_attribute,
    CUDA_HOST_REGISTER_PORTABLE,
    CUDA_HOST_REGISTER_MAPPED,
    CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
)
from ..ext import exllamav3_ext as ext
from multiprocessing import shared_memory
from ..util import log_tp
from .model_tp_plan import TPCollectiveError, CollectiveTrace, refuse_in_capture, rank_order_from_devices

GLOBALS_SIZE = 128*1024
SHBUF_SIZE = 16 * 1024 ** 2
_nccl_fp32 = os.environ.get("EXL3_TP_NCCL_FP32", "0") != "0"
# EXL3_TP_NCCL_STRICT=1 (Hy4 TP2, TR5 / TR6): the nccl backend runs broadcast and all_gather as NCCL
# device collectives (capturable) and raises on any collective that would fall back to the native
# shared-memory path; off (default): broadcast and gather fall back as before, counted, and refused
# inside a CUDA graph capture
_nccl_strict = os.environ.get("EXL3_TP_NCCL_STRICT", "0") != "0"
# EXL3_TP_NO_FP32_REDUCE=1 (TR5): an fp32 all-reduce raises (the Hy4 path reduces fp16 partials only)
_no_fp32_reduce = os.environ.get("EXL3_TP_NO_FP32_REDUCE", "0") != "0"
# Per-pass collective trace (TR4): on with EXL3_TP_STREAM_HASH (the stream-hash debug passes) or
# EXL3_TP_COLL_TRACE=1
_coll_trace = os.environ.get("EXL3_TP_COLL_TRACE", "0") != "0" or int(os.environ.get("EXL3_TP_STREAM_HASH", "0") or "0") > 0
# Direct PCIe P2P FP16 all-reduce for TP2 (world_size == 2): zero-flag one-shot push (+ fused RMSNorm)
# for decode (<= 256 KB) and Copy-Engine 2-hop ring DMA for prefill (<= 32 MB). Opt-in: EXL3_TP_P2P=1 enables.
_tp_p2p = (os.environ.get("EXL3_TP_P2P") or "0") != "0"
_tp_p2p_fused_norm = (os.environ.get("EXL3_TP_P2P_FUSED_NORM") or "1") != "0"
_tp_p2p_dma = (os.environ.get("EXL3_TP_P2P_DMA") or "1") != "0"
_tp_p2p_dma_pieces = int(os.environ.get("EXL3_TP_P2P_DMA_PIECES") or "0")
_P2P_DECODE_SLOT_BYTES = int(getattr(ext, "P2P_DECODE_SLOT_BYTES", 262144))
_P2P_DMA_MAX_BYTES = int(getattr(ext, "P2P_DMA_MAX_BYTES", 33554432))


def _nccl_timeout() -> datetime.timedelta | None:
    """TR8: EXL3_TP_NCCL_TIMEOUT_S, seconds a NCCL collective may wait for its peers (the process group's timeout;
    with TORCH_NCCL_ASYNC_ERROR_HANDLING=1 the NCCL watchdog then aborts the rank). Unset or empty: torch's
    default. Read when the process group starts (every rank process inherits the server's environment)"""
    v = (os.environ.get("EXL3_TP_NCCL_TIMEOUT_S") or "").strip()
    if not v:
        return None
    try:
        s = float(v)
    except ValueError:
        s = float("nan")
    if not (math.isfinite(s) and s > 0):
        raise ValueError(f"EXL3_TP_NCCL_TIMEOUT_S={v!r}: a positive, finite number of seconds")
    return datetime.timedelta(seconds = s)


def _nbytes(t: torch.Tensor | None) -> int:
    return 0 if t is None else t.numel() * t.element_size()


def _check_fp32_reduce(tensor: torch.Tensor):
    if _no_fp32_reduce and tensor.dtype == torch.float32:
        raise TPCollectiveError(f"fp32 all-reduce of {tuple(tensor.shape)} with EXL3_TP_NO_FP32_REDUCE=1 (TR5: the "
                                f"Hy4 path reduces fp16 partials)")


def _rank_chunks_from_device_order(flat: torch.Tensor, active_devices: list[int], out: torch.Tensor):
    """flat: (world * n) bytes gathered in ascending device-id order -> out in rank (active_devices) order"""
    world = len(active_devices)
    src = list(flat.view(world, -1).unbind(0))
    dst = out.view(torch.uint8).view(world, -1)
    for r, c in enumerate(rank_order_from_devices(src, active_devices)):
        dst[r].copy_(c)


# 17 slots (16 devices + accumulator) x 2MB: 8 ring stages of the 256KB reduce chunk size
SHBUF_SIZE_R = 17 * 8 * 256 * 1024
SHBUF_SIZE_S = 16 * 1024
SHBUF_SIZE_LL = 16 * 1024
# MAX_CPU_REDUCE = SHBUF_SIZE_R // 17 // 256 * 256

class TPBackend:

    def __init__(self):
        pass

    def close(self):
        pass

    def fwd_barrier(self):
        raise NotImplementedError()


class TPBackendNull:
    """
    Collective-free stand-in used by Model.warmup() in TP mode: every rank walks its module list
    on its own and compiles/tunes its kernels concurrently with the others, never waiting in a
    collective (a rank cold-compiling Triton kernels can hold a real reduce past its sync deadline).
    Reductions leave the local partial sums in place and the output gather leaves the output
    buffer untouched: the values are garbage but finite, which is all a warmup pass needs.
    """

    def close(self):
        pass

    def fwd_barrier(self):
        pass

    def broadcast(self, tensor: torch.Tensor, src_device: int):
        pass

    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        pass

    def gather(self, tensor, out_tensor, gather_devices, output_device, ldims):
        pass

    def gather_small(self, tensor, out_tensor, gather_devices, output_device, ldims):
        pass

    def all_gather(self, tensor, out_tensor, mode: str | None = None):
        # Warmup passes: every chunk a copy of the local one, so the bytes downstream are defined
        n = out_tensor.numel() // tensor.numel()
        out_tensor.view(n, -1).copy_(tensor.reshape(1, -1).expand(n, -1))

    def run_cpu_reduce_jobs(self):
        pass

    def end_cpu_reduce_jobs(self):
        pass


class TPBackendNCCL:

    def __init__(
        self,
        device: int,
        active_devices: list[int],
        output_device: int,
        init_method: str,
        master: bool,
        uuid: str,
        shbuf_size: int = SHBUF_SIZE,
    ):
        """
        NCCL-backed tensor-parallel communication backend.

        CUDA worker processes join a torch.distributed NCCL process group for barriers and all-reduce operations.
        The CPU helper process skips NCCL initialization. Operations not currently implemented directly with NCCL,
        such as broadcast and gather variants, delegate to a native shared-memory fallback backend so the rest of
        the TP code can use one backend interface.
        """
        self.device = device
        if device < 0:
            log_tp(device, f"NCCL init: skip CPU process")
            return

        self.active_devices = active_devices
        self.world_size = len(active_devices)
        self.rank = active_devices.index(device)
        self.output_device = output_device
        self.strict = _nccl_strict
        # Collectives that went the native shared-memory way (non-strict mode), by kind
        self.fallbacks = {}
        self.trace = CollectiveTrace() if _coll_trace else None

        log_tp(device, f"NCCL init: world_size {self.world_size}, rank {self.rank}, device {device}, init_method {init_method}")
        print(f" -- NCCL init: world_size {self.world_size}, rank {self.rank}, device {device}, init_method {init_method}")
        # TR8: an explicit time bound on every collective (a device kernel waiting on a dead peer has no native
        # SYNC_TIMEOUT); unset keeps torch's default
        td = _nccl_timeout()
        # Host TCPStore on the main process (master=True, the output rank) so SIGSTOP on a spawned child
        # rank cannot stall TCPStore writes during NCCL watchdog abort (TR8 / G6).
        if init_method.startswith("tcp://"):
            u = urlparse(init_method)
            store_td = td if (td is not None and td.total_seconds() >= 60) else datetime.timedelta(seconds = 60)
            store = dist.TCPStore(u.hostname, u.port, self.world_size, is_master = master, timeout = store_td)
            dist.init_process_group(
                "nccl",
                rank = self.rank,
                world_size = self.world_size,
                store = store,
                **({"timeout": td} if td is not None else {}),
            )
        else:
            dist.init_process_group(
                "nccl",
                rank = self.rank,
                world_size = self.world_size,
                init_method = init_method,
                **({"timeout": td} if td is not None else {}),
            )
        self.mp_warmup_nccl(device)
        self._p2p_ctx = 0
        self._p2p_fused_norm = False
        self._p2p_dma = False
        self._p2p_dma_pieces = _tp_p2p_dma_pieces
        self._init_p2p(td)
        self.fallback = TPBackendNative(
            device,
            active_devices,
            output_device,
            init_method,
            master,
            uuid,
            shbuf_size
        )


    def mp_warmup_nccl(self, device):
        """
        NCCL does lazy initialization which causes the first reduction operation to take an exceedingly long time
        (20+ seconds). This seems to lead to race conditions or timeouts if it happens during a forward pass. Called
        by TP loader as soon as processes are spawned and process group is initialized.
        """
        print(f" -- NCCL warmup, device {device}, please wait...")
        x = torch.ones((6,), device = device)
        dist.all_reduce(x)
        print(f" -- Finished NCCL warmup, device {device}")


    def _init_p2p(self, td: datetime.timedelta | None):
        if not _tp_p2p:
            return
        if self.world_size != 2 or not hasattr(ext, "p2p_init"):
            if self.strict:
                raise RuntimeError(
                    f"EXL3_TP_P2P=1 requires world_size == 2 and ext.p2p_init "
                    f"(world_size={self.world_size}, has_ext={hasattr(ext, 'p2p_init')})"
                )
            self.fallbacks["p2p"] = self.fallbacks.get("p2p", 0) + 1
            return
        peer_device = self.active_devices[1 - self.rank]
        timeout_s = float(td.total_seconds()) if td is not None else 120.0
        ctx = 0
        handle = b""
        try:
            ctx, handle = ext.p2p_init(self.device, peer_device, self.rank, timeout_s)
        except Exception as e:
            print(f" !! P2P init failed on device {self.device}: {e!r}", flush = True)
            ctx, handle = 0, b""
        handles = [None, None]
        dist.all_gather_object(handles, handle)
        attached = False
        if ctx and handles[0] and handles[1]:
            try:
                attached = bool(ext.p2p_attach(ctx, handles[1 - self.rank]))
            except Exception as e:
                print(f" !! P2P attach failed on device {self.device}: {e!r}", flush = True)
                attached = False
        flags = [False, False]
        dist.all_gather_object(flags, attached)
        if not all(flags):
            dist.barrier()
            if ctx:
                ext.p2p_detach(ctx)
            dist.barrier()
            if ctx:
                ext.p2p_free(ctx)
            if self.strict:
                raise RuntimeError(
                    f"EXL3_TP_P2P=1 strict mode: P2P init/attach failed on device {self.device} (flags={flags})"
                )
            self.fallbacks["p2p"] = self.fallbacks.get("p2p", 0) + 1
            return
        # Startup bit-exact self-test across f16/f32 (decode + DMA) and fused RMSNorm.
        # Run ALL dist.all_reduce reference passes first so a failure on one rank never
        # strands the peer inside a subsequent dist.all_reduce (Fable MUST 6 + SHOULD 2).
        ok = False
        try:
            with torch.cuda.device(self.device):
                def _canon_f16(t: torch.Tensor) -> torch.Tensor:
                    u = t.view(torch.uint16)
                    return torch.where(u == 0x8000, torch.zeros_like(u), u).view(torch.float16)

                tests = []
                # (1) f16 decode 3072, (2) f16 DMA 262144
                for n_elems in (3072, 262144):
                    gen = torch.Generator(device = self.device).manual_seed(12345 + self.rank + n_elems)
                    x = (torch.randn((n_elems,), generator = gen, device = self.device, dtype = torch.float32) * 2.0).half()
                    ref = x.clone()
                    dist.all_reduce(ref)
                    ref = _canon_f16(ref)
                    def _run_f16(_x = x):
                        g = _x.clone()
                        ext.p2p_all_reduce_f16(ctx, g, True, self._p2p_dma_pieces)
                        return g
                    tests.append((f"f16_{n_elems}", _run_f16, ref, torch.uint16))

                # (3) f32 decode 3072, (4) f32 DMA 262144
                for n_elems in (3072, 262144):
                    gen = torch.Generator(device = self.device).manual_seed(23456 + self.rank + n_elems)
                    y = torch.randn((n_elems,), generator = gen, device = self.device, dtype = torch.float32) * 2.0
                    ref_h = y.clamp(-65504.0, 65504.0).half()
                    dist.all_reduce(ref_h)
                    ref = _canon_f16(ref_h).float()
                    def _run_f32(_y = y):
                        g = torch.empty_like(_y)
                        ext.p2p_fp16_all_reduce_f32(ctx, _y, g, True, self._p2p_dma_pieces)
                        return g
                    tests.append((f"f32_{n_elems}", _run_f32, ref, torch.uint32))

                # (5) fused RMSNorm decode (1, 3072) with non-zero bias and non-unit scale
                gen = torch.Generator(device = self.device).manual_seed(34567 + self.rank)
                y_rn = torch.randn((1, 3072), generator = gen, device = self.device, dtype = torch.float32) * 2.0
                w_gen = torch.Generator(device = self.device).manual_seed(98765)
                w_rn = torch.randn((3072,), generator = w_gen, device = self.device, dtype = torch.float32).half()
                rn_eps, rn_bias, rn_scale = 1e-6, 0.25, 1.5
                ref_h = y_rn.clamp(-65504.0, 65504.0).half()
                dist.all_reduce(ref_h)
                ref_in = _canon_f16(ref_h).float()
                ref_rn = torch.empty_like(ref_in)
                ext.rms_norm(ref_in, w_rn, ref_rn, rn_eps, rn_bias, rn_scale, False, False)
                def _run_rn(_y = y_rn, _w = w_rn):
                    g = torch.empty_like(_y)
                    ext.p2p_fp16_all_reduce_rmsnorm(ctx, _y, _w, g, rn_eps, rn_bias, rn_scale, True)
                    return g
                tests.append(("rmsnorm_1x3072", _run_rn, ref_rn, torch.uint32))

                # Run all P2P kernels in lockstep before checking outputs so peers stay aligned
                gots = [(name, fn(), ref, view_dt) for name, fn, ref, view_dt in tests]
                torch.cuda.synchronize(self.device)
                if hasattr(ext, "p2p_timed_out") and ext.p2p_timed_out(ctx):
                    raise RuntimeError("P2P self-test timed out")
                for name, got, ref, view_dt in gots:
                    if not torch.equal(got.view(view_dt), ref.view(view_dt)):
                        raise RuntimeError(f"P2P self-test mismatch in {name}")
            ok = True
        except Exception as e:
            print(f" !! P2P self-test failed on device {self.device}: {e!r}", flush = True)
            ok = False
        oks = [False, False]
        dist.all_gather_object(oks, ok)
        if not all(oks):
            torch.cuda.synchronize(self.device)
            dist.barrier()
            ext.p2p_detach(ctx)
            dist.barrier()
            ext.p2p_free(ctx)
            if self.strict:
                raise RuntimeError(
                    f"EXL3_TP_P2P=1 strict mode: P2P startup self-test failed on device {self.device} (oks={oks})"
                )
            self.fallbacks["p2p"] = self.fallbacks.get("p2p", 0) + 1
            return
        self._p2p_ctx = ctx
        self._p2p_fused_norm = _tp_p2p_fused_norm
        self._p2p_dma = _tp_p2p_dma
        print(
            f" -- P2P all-reduce enabled: device {self.device} <-> {peer_device} "
            f"(fused_norm={int(self._p2p_fused_norm)}, dma={int(self._p2p_dma)})",
            flush = True,
        )

    def p2p_fault(self) -> str | None:
        if self._p2p_ctx and hasattr(ext, "p2p_timed_out") and ext.p2p_timed_out(self._p2p_ctx):
            return f"P2P all-reduce timeout on rank {self.rank} (device {self.device})"
        return None

    def _p2p_limit_bytes(self) -> int:
        if not self._p2p_ctx:
            return 0
        return _P2P_DMA_MAX_BYTES if self._p2p_dma else _P2P_DECODE_SLOT_BYTES

    def can_p2p_f32(self, y: torch.Tensor) -> bool:
        if not self._p2p_ctx or y.dtype != torch.float32 or not y.is_contiguous() or not y.is_cuda:
            return False
        n = y.numel()
        if n == 0:
            return False
        wb = n * 2
        if wb <= _P2P_DECODE_SLOT_BYTES:
            return (n % 8) == 0
        return self._p2p_dma and wb <= _P2P_DMA_MAX_BYTES and (n % 16) == 0

    def can_p2p_fused_rmsnorm(self, y: torch.Tensor, norm) -> bool:
        if not (self._p2p_ctx and self._p2p_fused_norm):
            return False
        if y.dtype != torch.float32 or not y.is_contiguous() or not y.is_cuda:
            return False
        if norm is None or getattr(norm, "unweighted", True) or getattr(norm, "span_heads", False) or getattr(norm, "groups", 1) != 1:
            return False
        w = getattr(norm, "weight", None)
        if w is None or not w.is_contiguous() or w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        d = y.shape[-1]
        n = y.numel()
        return n > 0 and (d % 8) == 0 and (d // 8) <= 512 and w.numel() == d and (n * 2) <= _P2P_DECODE_SLOT_BYTES

    def fp16_all_reduce_f32(self, y: torch.Tensor, contribution: bool = True) -> torch.Tensor:
        if self.trace is not None:
            self.trace.record("all_reduce", torch.float16, y.numel() * 2)
        out = torch.empty_like(y)
        ext.p2p_fp16_all_reduce_f32(self._p2p_ctx, y, out, contribution, self._p2p_dma_pieces)
        return out

    def fp16_all_reduce_rmsnorm(
        self,
        y: torch.Tensor,
        weight: torch.Tensor,
        epsilon: float,
        constant_bias: float,
        constant_scale: float,
        contribution: bool = True,
    ) -> torch.Tensor:
        if self.trace is not None:
            self.trace.record("all_reduce", torch.float16, y.numel() * 2)
        out = torch.empty_like(y)
        ext.p2p_fp16_all_reduce_rmsnorm(
            self._p2p_ctx, y, weight, out,
            float(epsilon), float(constant_bias), float(constant_scale), contribution,
        )
        return out

    def close(self):
        if self.device < 0:
            log_tp(self.device, f"NCCL close: skip CPU process")
            return

        if self._p2p_ctx:
            timed_out = hasattr(ext, "p2p_timed_out") and ext.p2p_timed_out(self._p2p_ctx)
            torch.cuda.synchronize(self.device)
            if not timed_out:
                dist.barrier()
            ext.p2p_detach(self._p2p_ctx)
            if not timed_out:
                dist.barrier()
            ext.p2p_free(self._p2p_ctx)
            self._p2p_ctx = 0
        dist.barrier()
        self.fallback.close()
        dist.destroy_process_group()


    def fwd_barrier(self):
        dist.barrier()


    def _fallback(self, kind: str):
        """A collective about to take the native shared-memory path: refused inside a capture (TR6) and in
        strict mode (TR5: no silent fallback), else counted"""
        if self.strict:
            raise TPCollectiveError(f"nccl backend, EXL3_TP_NCCL_STRICT=1: {kind} has no NCCL path here and would fall "
                                    f"back to the native shared-memory backend (TR5)")
        refuse_in_capture(f"nccl backend: {kind} (native fallback)")
        self.fallbacks[kind] = self.fallbacks.get(kind, 0) + 1


    def _record(self, kind: str, tensor: torch.Tensor):
        if self.trace is not None:
            self.trace.record(kind, tensor.dtype, _nbytes(tensor))


    def broadcast(self, tensor: torch.Tensor, src_device: int):
        self._record("broadcast", tensor)
        if self.strict:
            # NCCL device collective: exact bytes, capturable
            dist.broadcast(tensor, src = self.active_devices.index(src_device))
            return
        self._fallback("broadcast")
        self.fallback.broadcast(tensor, src_device)


    def all_gather(self, tensor: torch.Tensor, out_tensor: torch.Tensor, mode: str | None = None):
        """
        Every rank's tensor, joined along dim 0 in NCCL RANK order (= active_devices order, the output device
        last) into out_tensor (world * tensor rows, preallocated, contiguous, same dtype), on every rank. The
        caller reorders the rank chunks to shard order with the shard table (model_tp_plan.reorder_rank_chunks,
        TR2). One NCCL all_gather_single: capturable. mode is for the native backend; nccl has one path
        """
        assert tensor.is_contiguous() and out_tensor.is_contiguous(), "all_gather: contiguous tensors only"
        assert out_tensor.dtype == tensor.dtype and _nbytes(out_tensor) == self.world_size * _nbytes(tensor), \
            f"all_gather: out {tuple(out_tensor.shape)} {out_tensor.dtype} != {self.world_size} x {tuple(tensor.shape)} {tensor.dtype}"
        self._record("all_gather", tensor)
        dist.all_gather_single(out_tensor, tensor)


    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        _check_fp32_reduce(tensor)
        self._record("all_reduce", tensor)
        # fp32 payloads normally go over a bf16 wire like the native backend; EXL3_TP_NCCL_FP32=1
        # reduces them in fp32 (A/B testing of the wire rounding)
        if (
            self._p2p_ctx
            and tensor.dtype == torch.float16
            and tensor.is_contiguous()
            and tensor.is_cuda
            and 0 < (nb := tensor.numel() * 2) <= self._p2p_limit_bytes()
            and (tensor.numel() % (8 if nb <= _P2P_DECODE_SLOT_BYTES else 16)) == 0
        ):
            ext.p2p_all_reduce_f16(self._p2p_ctx, tensor, contribution, self._p2p_dma_pieces)
        elif tensor.dtype == torch.float32 and not _nccl_fp32:
            temp = tensor.to(torch.bfloat16)
            dist.all_reduce(temp, async_op = False)
            temp = temp.to(torch.float32)
            tensor.copy_(temp)
        else:
            dist.all_reduce(tensor, async_op = False)


    def gather(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        self._record("gather", tensor)
        self._fallback("gather")
        self.fallback.gather(tensor, out_tensor, gather_devices, out_device, ldims)

        # dst_rank = self.active_devices.index(out_device)
        # d_ldims = [0] * (max(self.active_devices) + 1)
        # for d, m in zip(gather_devices, ldims):
        #     d_ldims[d] = m
        # ldims = [d_ldims[d] for d in self.active_devices]
        #
        # if self.rank == dst_rank:
        #     od = 0
        #     for src, ldim in enumerate(ldims):
        #         if ldim == 0:
        #             continue
        #         out_slice = out_tensor[..., od : od + ldim]
        #         od += ldim
        #         if src == self.rank:
        #             out_slice.copy(tensor)
        #         else:
        #             # print(f"rank {self.rank} recv {out_slice.shape[-1]} from {src}")
        #             rbuf = torch.empty_like(out_slice)
        #             dist.recv(rbuf, src = src)
        #             out_slice.copy_(rbuf)
        # elif tensor.shape[-1] > 0:
        #     # print(f"rank {self.rank} send {tensor.shape[-1]} to {dst_rank}")
        #     dist.send(tensor, dst = dst_rank)


    def gather_small(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        self._record("gather_small", tensor)
        self._fallback("gather_small")
        self.fallback.gather_small(tensor, out_tensor, gather_devices, out_device, ldims)


    def run_cpu_reduce_jobs(self):
        pass


    def end_cpu_reduce_jobs(self):
        pass


class TPBackendNative:

    def __init__(
        self,
        device: int,
        active_devices: list[int],
        output_device: int,
        init_method: str,
        master: bool,
        uuid: str,
        shbuf_size: int = SHBUF_SIZE,
        cpu: bool = False
    ):
        """
        Native shared-memory tensor-parallel communication backend.

        The master process creates five named shared-memory regions and all other workers open them by UUID:
        G stores global synchronization state for the custom process-group primitives, B is the main bulk transfer
        buffer for large broadcast/gather payloads, R is reserved for CPU-assisted all-reduce staging, and S is a
        small buffer for tiny gathers. LL is dedicated to low-latency broadcasts so consumers can acknowledge and
        exit without blocking other collectives. CUDA workers register these buffers as pinned host memory.

        all_reduce() currently routes through pg_all_reduce_cpu(): GPU workers publish their contributions into the
        R buffer, a designated CPU helper performs the reduction over host memory, and workers copy the reduced
        result back. This avoids relying on NCCL for the native backend, at the cost of PCIe traffic and CPU work.
        """

        self.uuid = uuid
        self.shm_g_name = uuid + "_g"
        self.shm_b_name = uuid + "_b"
        self.shm_r_name = uuid + "_r"
        self.shm_s_name = uuid + "_s"
        self.shm_ll_name = uuid + "_ll"
        self.device = device
        self.max_num_devices = max(active_devices) + 1
        self.active_devices = active_devices
        self.shbuf_size = shbuf_size
        self.master = master
        self.cpu = cpu
        self.cpu_is_pinned = False
        self.output_device = output_device
        self.trace = CollectiveTrace() if _coll_trace and not cpu else None

        size_g = GLOBALS_SIZE
        size_b = self.shbuf_size
        size_r = SHBUF_SIZE_R
        size_s = SHBUF_SIZE_S
        size_ll = SHBUF_SIZE_LL

        if master:
            log_tp(device, f"Creating SHMs")
            self.shm_g = shared_memory.SharedMemory(create = True, size = size_g, name = self.shm_g_name)
            log_tp(device, f"Created SHM: {self.shm_g_name}, {size_g} bytes")
            self.shm_b = shared_memory.SharedMemory(create = True, size = size_b, name = self.shm_b_name)
            log_tp(device, f"Created SHM: {self.shm_b_name}, {size_b} bytes")
            self.shm_r = shared_memory.SharedMemory(create = True, size = size_r, name = self.shm_r_name)
            log_tp(device, f"Created SHM: {self.shm_r_name}, {size_r} bytes")
            self.shm_s = shared_memory.SharedMemory(create = True, size = size_s, name = self.shm_s_name)
            log_tp(device, f"Created SHM: {self.shm_s_name}, {size_s} bytes")
            self.shm_ll = shared_memory.SharedMemory(create = True, size = size_ll, name = self.shm_ll_name)
            log_tp(device, f"Created SHM: {self.shm_ll_name}, {size_ll} bytes")
            self.buf_g = np.ndarray((size_g,), dtype = np.uint8, buffer = self.shm_g.buf)
            self.buf_b = np.ndarray((size_b,), dtype = np.uint8, buffer = self.shm_b.buf)
            self.buf_r = np.ndarray((size_r,), dtype = np.uint8, buffer = self.shm_r.buf)
            self.buf_s = np.ndarray((size_s,), dtype = np.uint8, buffer = self.shm_s.buf)
            self.buf_ll = np.ndarray((size_ll,), dtype = np.uint8, buffer = self.shm_ll.buf)
            self.buf_g[:] = 0
            self.buf_b[: size_b: 4096] = 0
            self.buf_r[:] = 0
            self.buf_s[:] = 0
            self.buf_ll[:] = 0
        else:
            self.shm_g = None
            self.shm_b = None
            self.shm_r = None
            self.shm_s = None
            self.shm_ll = None
            deadline = time.time() + 15
            log_tp(device, f"Opening SHMs")
            first_fnf = True
            while True:
                try:
                    if self.shm_g is None:
                        self.shm_g = shared_memory.SharedMemory(name = self.shm_g_name)
                        log_tp(device, f"Opened SHM {self.shm_g_name}")
                    if self.shm_b is None:
                        self.shm_b = shared_memory.SharedMemory(name = self.shm_b_name)
                        log_tp(device, f"Opened SHM {self.shm_b_name}")
                    if self.shm_r is None:
                        self.shm_r = shared_memory.SharedMemory(name = self.shm_r_name)
                        log_tp(device, f"Opened SHM {self.shm_r_name}")
                    if self.shm_s is None:
                        self.shm_s = shared_memory.SharedMemory(name = self.shm_s_name)
                        log_tp(device, f"Opened SHM {self.shm_s_name}")
                    if self.shm_ll is None:
                        self.shm_ll = shared_memory.SharedMemory(name = self.shm_ll_name)
                        log_tp(device, f"Opened SHM {self.shm_ll_name}")
                    break
                except FileNotFoundError:
                    if first_fnf:
                        log_tp(device, f"Waiting for SHM to appear")
                        first_fnf = False
                    if time.time() > deadline:
                        log_tp(device, f"Timeout opening SHM")
                        raise TimeoutError("Timeout waiting for master process to create SHM")
                    time.sleep(0.05)

        # Create local tensors/flags
        if self.device >= 0:
            self.abort_flag = torch.zeros((1,), device = self.device, dtype = torch.int)
        else:
            self.abort_flag = None

        # Create pinned, shared tensors
        def get_local_tensor(shm_buf, _buffer_size):
            np_view = np.ndarray(
                shape = (_buffer_size,),
                dtype = np.uint8,
                buffer = shm_buf,
                offset = 0,
            )
            return torch.as_tensor(np_view)
        self.tensor_g = get_local_tensor(self.shm_g.buf, size_g)
        self.tensor_b = get_local_tensor(self.shm_b.buf, size_b)
        self.tensor_r = get_local_tensor(self.shm_r.buf, size_r)
        self.tensor_s = get_local_tensor(self.shm_s.buf, size_s)
        self.tensor_ll = get_local_tensor(self.shm_ll.buf, size_ll)
        self.ptr_g = self.tensor_g.data_ptr()
        self.ptr_b = self.tensor_b.data_ptr()
        self.ptr_r = self.tensor_r.data_ptr()
        self.ptr_s = self.tensor_s.data_ptr()
        self.ptr_ll = self.tensor_ll.data_ptr()
        # Register the shared regions as pinned, mapped host memory and get the device-side aliases to pass to
        # kernels. On Linux desktop the alias equals the host pointer, but under WDDM (native Windows, and
        # potentially WSL2) the host pointer is not directly usable in kernels and the alias must be used instead.
        # The CPU helper process keeps the host pointers; it never launches kernels.
        self.dev_g = self.ptr_g
        self.dev_b = self.ptr_b
        self.dev_r = self.ptr_r
        self.dev_s = self.ptr_s
        self.dev_ll = self.ptr_ll
        if not self.cpu:
            def register(name, ptr, nbytes):
                log_tp(device, f"Host register {name}")
                cuda_host_register(ptr, nbytes, flags = CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_MAPPED)
                try:
                    dev_ptr = cuda_host_get_device_pointer(ptr)
                except RuntimeError as e:
                    raise RuntimeError(
                        f"Tensor-parallel shared buffer {name} ({nbytes} bytes) was pinned but could not be mapped "
                        f"for GPU access. The native TP collectives require GPU-mappable shared host memory, which "
                        f"this platform/driver does not provide for this region."
                    ) from e
                if dev_ptr != ptr:
                    log_tp(device, f"Host register {name}: device alias {hex(dev_ptr)} != host ptr {hex(ptr)}")
                return dev_ptr

            if self.device >= 0:
                attr = cuda_device_get_attribute(CUDA_DEV_ATTR_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, self.device)
                log_tp(device, f"canUseHostPointerForRegisteredMem = {attr}")

            self.dev_g = register("G", self.ptr_g, self.tensor_g.numel())
            self.dev_b = register("B", self.ptr_b, self.tensor_b.numel())
            self.dev_r = register("R", self.ptr_r, self.tensor_r.numel())
            self.dev_s = register("S", self.ptr_s, self.tensor_s.numel())
            self.dev_ll = register("LL", self.ptr_ll, self.tensor_ll.numel())

        # Init global context
        if master:
            log_tp(device, f"Initializing global context")
            ext.pg_init_context(self.ptr_g)


    def close(self):
        if not self.cpu:
            log_tp(self.device, f"Host unregister G")
            cuda_host_unregister(self.ptr_g)
            log_tp(self.device, f"Host unregister B")
            cuda_host_unregister(self.ptr_b)
            log_tp(self.device, f"Host unregister R")
            cuda_host_unregister(self.ptr_r)
            log_tp(self.device, f"Host unregister S")
            cuda_host_unregister(self.ptr_s)
            log_tp(self.device, f"Host unregister LL")
            cuda_host_unregister(self.ptr_ll)
        self.shm_g.close()
        log_tp(self.device, f"Closed {self.shm_g_name}")
        self.shm_b.close()
        log_tp(self.device, f"Closed {self.shm_b_name}")
        self.shm_r.close()
        log_tp(self.device, f"Closed {self.shm_r_name}")
        self.shm_s.close()
        log_tp(self.device, f"Closed {self.shm_s_name}")
        self.shm_ll.close()
        log_tp(self.device, f"Closed {self.shm_ll_name}")
        if self.master:
            log_tp(self.device, f"Master unlink G")
            self.shm_g.unlink()
            log_tp(self.device, f"Master unlink B")
            self.shm_b.unlink()
            log_tp(self.device, f"Master unlink R")
            self.shm_r.unlink()
            log_tp(self.device, f"Master unlink S")
            self.shm_s.unlink()
            log_tp(self.device, f"Master unlink LL")
            self.shm_ll.unlink()


    def fwd_barrier(self):
        refuse_in_capture("native barrier")
        ext.pg_barrier(self.ptr_g, self.dev_g, self.active_devices, self.device, self.abort_flag)


    def _record(self, kind: str, tensor: torch.Tensor | None):
        if self.trace is not None and tensor is not None:
            self.trace.record(kind, tensor.dtype, _nbytes(tensor))


    def broadcast(self, tensor: torch.Tensor, src_device: int):
        refuse_in_capture("native broadcast")
        self._record("broadcast", tensor)
        if tensor.numel() * tensor.element_size() <= 2048:
            ext.pg_broadcast_ll(
                self.ptr_g,
                self.dev_g,
                self.active_devices,
                self.device,
                src_device,
                tensor,
                self.dev_ll,
                SHBUF_SIZE_LL,
                self.abort_flag
            )
        else:
            ext.pg_broadcast(
                self.ptr_g,
                self.dev_g,
                self.active_devices,
                self.device,
                src_device,
                tensor,
                self.dev_b,
                self.shbuf_size,
                self.abort_flag
            )


    def all_reduce(self, tensor: torch.Tensor, contribution: bool = True):
        refuse_in_capture("native all_reduce")
        _check_fp32_reduce(tensor)
        self._record("all_reduce", tensor)
        # if tensor.numel() * 2 < MAX_CPU_REDUCE:
        ext.pg_all_reduce_cpu(
            self.ptr_g,
            self.dev_g,
            self.active_devices,
            self.device,
            self.active_devices[0],
            tensor,
            contribution,
            self.dev_r,
            SHBUF_SIZE_R,
            self.master,
            self.abort_flag
        )
        # else:
        #     ext.pg_all_reduce(
        #         self.ptr_g,
        #         self.dev_g,
        #         self.active_devices,
        #         self.device,
        #         self.active_devices[0],
        #         tensor,
        #         self.dev_b,
        #         self.shbuf_size,
        #         self.abort_flag
        #     )


    def gather(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        refuse_in_capture("native gather")
        self._record("gather", tensor)
        if out_device == self.device:
            assert out_tensor is not None, \
                f"Gather: Output device must supply output tensor"
            assert out_tensor.shape[-1] == sum(ldims), \
                f"Gather: Output tensor must match size of concatenated slices: {sum(ldims)}"

        ext.pg_gather(
            self.ptr_g,
            self.dev_g,
            gather_devices,
            self.device,
            out_device,
            tensor,
            out_tensor,
            ldims,
            self.dev_b,
            self.shbuf_size,
            self.abort_flag
        )


    def gather_small(
        self,
        tensor: torch.Tensor,
        out_tensor: torch.Tensor | None,
        gather_devices: torch.Tensor | None,
        out_device: int,
        ldims: list[int]
    ):
        refuse_in_capture("native gather_small")
        self._record("gather_small", tensor)
        if out_device == self.device:
            assert out_tensor is not None, \
                f"Gather small: Output device must supply output tensor"
            assert out_tensor.shape[-1] == sum(ldims), \
                f"Gather small: Output tensor must match size of concatenated slices: {sum(ldims)}"

        ext.pg_gather_small(
            self.ptr_g,
            self.dev_g,
            gather_devices,
            self.device,
            out_device,
            tensor,
            out_tensor,
            ldims,
            self.dev_s,
            SHBUF_SIZE_S,
            self.abort_flag
        )


    def all_gather(self, tensor: torch.Tensor, out_tensor: torch.Tensor, mode: str | None = None):
        """
        The nccl backend's all_gather contract (every rank's tensor joined along dim 0 in RANK order into
        out_tensor on every rank) from native collectives: a gather of every rank's bytes to the output device
        (pg_gather_small through the 16 KB S buffer, or pg_gather through the B buffer for larger payloads;
        both write slices in ascending device-id order), a broadcast of the joined bytes from the output device,
        then a reorder from device order to rank order. mode "small" / "bulk" forces one gather path (G0b);
        None picks small when the joined bytes fit SHBUF_SIZE_S. Not capturable (host-driven, TR6)
        """
        refuse_in_capture("native all_gather")
        assert tensor.is_contiguous() and out_tensor.is_contiguous(), "all_gather: contiguous tensors only"
        world = len(self.active_devices)
        nb = _nbytes(tensor)
        assert out_tensor.dtype == tensor.dtype and _nbytes(out_tensor) == world * nb, \
            f"all_gather: out {tuple(out_tensor.shape)} {out_tensor.dtype} != {world} x {tuple(tensor.shape)} {tensor.dtype}"
        if mode is None:
            mode = "small" if world * nb <= SHBUF_SIZE_S else "bulk"
        assert mode in ("small", "bulk"), f"all_gather: mode {mode}"
        assert mode == "bulk" or world * nb <= SHBUF_SIZE_S, \
            f"all_gather: {world} x {nb} B is over the small path's {SHBUF_SIZE_S} B buffer"
        self._record("all_gather", tensor)
        trace, self.trace = self.trace, None          # the inner collectives are part of this one
        try:
            # ext.pg_gather requires send_ldim % 128 == 0 (gather.cu); pad each rank slice on the bulk path and strip after broadcast
            if mode == "bulk" and nb % 128:
                nb_g = (nb + 127) // 128 * 128
                src = torch.zeros((1, nb_g), dtype = torch.uint8, device = tensor.device)
                src[0, :nb].copy_(tensor.view(-1).view(torch.uint8))
            else:
                nb_g = nb
                src = tensor.view(-1).view(torch.uint8).view(1, nb)
            joined = torch.empty((1, world * nb_g), dtype = torch.uint8, device = tensor.device)
            out = joined if self.device == self.output_device else None
            devices = sorted(self.active_devices)
            (self.gather_small if mode == "small" else self.gather)(src, out, devices, self.output_device, [nb_g] * world)
            self.broadcast(joined, self.output_device)
            flat = joined.view(world, nb_g)[:, :nb].contiguous().view(-1) if nb_g != nb else joined.view(-1)
            _rank_chunks_from_device_order(flat, self.active_devices, out_tensor)
        finally:
            self.trace = trace


    def run_cpu_reduce_jobs(self):
        # if not self.cpu_is_pinned:
        #     set_process_priority_and_affinity()
        #     self.cpu_is_pinned = True
        ext.run_cpu_reduce_jobs(
            self.ptr_g,
            self.ptr_r,
            SHBUF_SIZE_R,
        )


    def end_cpu_reduce_jobs(self):
        if self.master:
            ext.end_cpu_reduce_jobs(
                self.ptr_g,
            )
