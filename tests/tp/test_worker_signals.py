"""
A TP worker process must ignore SIGINT and SIGTERM (terminal Ctrl-C and container SIGTERM hit the
whole process group; the parent decides when workers stop), request SIGKILL on parent death, and
still close its consumer and backend when told to quit. mp_model_worker is run in process with its
process-group, shared-memory and logging dependencies patched out, against the recorded signal and
close() calls. Also checks that _install_triton_signal_guard() re-applies Python's SIGINT/SIGTERM
handlers after triton.compiler.compiler.compile runs on the main thread.
"""

import signal
import sys
import types
from unittest.mock import call, patch

import pytest

import exllamav3.model.model_tp_fn as model_tp_fn

pytestmark = pytest.mark.nogpu


class FakeConnection:

    def recv(self):
        return "quit"


class CloseTracker:

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_worker_ignores_terminal_sigint():
    backend = CloseTracker()
    consumer = CloseTracker()

    with (
        patch.object(model_tp_fn, "set_t0"),
        patch.object(model_tp_fn, "log_tp"),
        patch.object(model_tp_fn, "install_parent_death_signal", return_value = False) as pdeath,
        patch.object(model_tp_fn, "init_pg", return_value = {"backend": backend}),
        patch.object(model_tp_fn, "SMConsumer", return_value = consumer),
        patch.object(model_tp_fn.torch.cuda, "synchronize"),
        patch.object(signal, "signal") as set_signal,
    ):
        model_tp_fn.mp_model_worker(
            FakeConnection(),
            device = 0,
            active_devices = [0, 1],
            output_device = 1,
            backend_args = {"type": "nccl"},
            producer = {},
            dbg_t0_ = 0.0,
        )

    assert set_signal.call_args_list == [
        call(signal.SIGINT, signal.SIG_IGN),
        call(signal.SIGTERM, signal.SIG_IGN),
    ]
    pdeath.assert_called_once_with(signal.SIGKILL)
    assert consumer.closed
    assert backend.closed


def test_triton_signal_guard_restores_handlers():
    calls = []

    def fake_compile(*args, **kwargs):
        calls.append(("compile", args, kwargs))
        return "compiled"

    triton_mod = types.ModuleType("triton")
    compiler_pkg = types.ModuleType("triton.compiler")
    compiler_mod = types.ModuleType("triton.compiler.compiler")
    triton_mod.compile = fake_compile
    compiler_pkg.compile = fake_compile
    compiler_mod.compile = fake_compile
    compiler_pkg.compiler = compiler_mod
    triton_mod.compiler = compiler_pkg

    fake_term_handler = lambda s, f: None
    fake_handlers = {signal.SIGINT: signal.SIG_IGN, signal.SIGTERM: fake_term_handler}

    with (
        patch.dict(
            sys.modules,
            {"triton": triton_mod, "triton.compiler": compiler_pkg, "triton.compiler.compiler": compiler_mod},
        ),
        patch.object(signal, "getsignal", side_effect = lambda sig: fake_handlers[sig]),
        patch.object(signal, "signal") as set_signal,
    ):
        model_tp_fn._install_triton_signal_guard()
        assert triton_mod.compile is compiler_pkg.compile is compiler_mod.compile
        assert triton_mod.compile("k", opt = 1) == "compiled"
        # Idempotent: calling again must not double-wrap
        wrapped = compiler_mod.compile
        model_tp_fn._install_triton_signal_guard()
        assert compiler_mod.compile is wrapped

    assert calls == [("compile", ("k",), {"opt": 1})]
    assert set_signal.call_args_list == [
        call(signal.SIGINT, signal.SIG_IGN),
        call(signal.SIGTERM, fake_term_handler),
    ]
