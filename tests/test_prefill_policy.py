"""CPU unit tests for Generator prefill scheduling policies (Fable MUST 8 + SHOULD 11)."""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from exllamav3.generator.generator import Generator

pytestmark = pytest.mark.nogpu


class _DummyCache:
    def __init__(self, max_num_tokens: int = 8192):
        self.max_num_tokens = max_num_tokens
        self.initialized = True
        self.layers = {}


class _DummyModel:
    def __init__(self):
        self.config = SimpleNamespace(vocab_size=1024)
        self.caps = {"recurrent_states": False}
        self.loaded_tp = False
        self.pipeline = None
        self.modules = []


class _DummySeq:
    def __init__(self, total_tokens: int, kv_position: int = 0):
        # _rem_prefill uses len(sequence_ids) - 1 - kv_position
        self.sequence_ids = [0] * (total_tokens + 1)
        self.kv_position = kv_position
        self.page_hashes = []
        self.max_cached_pages = None


class _DummyJob:
    def __init__(self, name: str, rem_tokens: int, step_tokens: int = 512):
        self.name = name
        self.sequences = [_DummySeq(rem_tokens, 0)]
        self.step_tokens = step_tokens
        self.serial_number = None
        self.prefill_calls = 0

    def prepare_for_queue(self, generator, serial: int):
        self.serial_number = serial

    def is_prefill_done(self) -> bool:
        s = self.sequences[0]
        return s.kv_position >= len(s.sequence_ids) - 1

    def prefill(self, results: list, chunk_size: int | None):
        if self.is_prefill_done():
            return
        self.prefill_calls += 1
        s = self.sequences[0]
        step = chunk_size if chunk_size is not None else self.step_tokens
        s.kv_position = min(len(s.sequence_ids) - 1, s.kv_position + step)
        results.append({"job": self.name, "stage": "prefill", "kv_position": s.kv_position})


def _make_generator(
    prefill_policy: str | None = "round_robin",
    prefill_max_skips: int = 8,
    max_chunk_size: int = 1024,
    shared_chunk_size: int = 512,
    prefill_cooldown: int = 0,
) -> Generator:
    g = Generator(
        model=_DummyModel(),
        cache=_DummyCache(),
        tokenizer=SimpleNamespace(),
        max_batch_size=8,
        max_chunk_size=max_chunk_size,
        shared_chunk_size=shared_chunk_size,
        prefill_cooldown=prefill_cooldown,
        pipelined_prefill=False,
        prefill_policy=prefill_policy,
        prefill_max_skips=prefill_max_skips,
    )
    # Bypass page allocation and model forward in iterate() so tests exercise
    # the exact prefill scheduling logic on CPU.
    def _start_pending(results):
        while g.pending_jobs:
            g.active_jobs.append(g.pending_jobs.pop(0))
    g.iterate_start_jobs = _start_pending
    g.iterate_gen = lambda results, draft_tokens: None
    return g


def test_invalid_prefill_policy_raises_value_error(monkeypatch):
    with pytest.raises(ValueError, match="prefill_policy"):
        _make_generator(prefill_policy="bogus")

    monkeypatch.setenv("EXL3_PREFILL_POLICY", "not_a_policy")
    with pytest.raises(ValueError, match="prefill_policy"):
        _make_generator(prefill_policy=None)

    monkeypatch.delenv("EXL3_PREFILL_POLICY", raising=False)
    with pytest.raises(ValueError, match="prefill_max_skips"):
        _make_generator(prefill_policy="srpt", prefill_max_skips=0)


def test_fifo_runs_earlier_long_job_before_later_short_job():
    # All-prefilling branch
    g = _make_generator(prefill_policy="fifo", max_chunk_size=1024, shared_chunk_size=512, prefill_cooldown=0)
    try:
        long_job = _DummyJob("long_first", rem_tokens=2048, step_tokens=1024)
        short_job = _DummyJob("short_second", rem_tokens=256, step_tokens=1024)
        g.enqueue(long_job)
        g.enqueue(short_job)
        assert long_job._enqueue_order < short_job._enqueue_order

        r1 = g.iterate()
        assert [x["job"] for x in r1] == ["long_first"]
        assert short_job.prefill_calls == 0

        r2 = g.iterate()
        assert [x["job"] for x in r2] == ["long_first"]
        assert long_job.is_prefill_done()
        assert short_job.prefill_calls == 0

        # Mixed decode + prefill branch: enqueue a new long job before a newer short job
        long2 = _DummyJob("long_third", rem_tokens=2048, step_tokens=512)
        short2 = _DummyJob("short_fourth", rem_tokens=128, step_tokens=512)
        g.enqueue(long2)
        g.enqueue(short2)
        # short_second has the earliest _enqueue_order among remaining prefilling jobs
        r3 = g.iterate()
        assert [x["job"] for x in r3] == ["short_second"]
        assert short_job.is_prefill_done()
        # Next, long_third (enqueued before short_fourth) must run before short_fourth
        r4 = g.iterate()
        assert [x["job"] for x in r4] == ["long_third"]
        assert short2.prefill_calls == 0
    finally:
        g.close()


def test_srpt_prefers_shorter_and_prevents_starvation():
    g = _make_generator(
        prefill_policy="srpt",
        prefill_max_skips=3,
        max_chunk_size=1024,
        shared_chunk_size=512,
        prefill_cooldown=0,
    )
    try:
        # One already-decoding job so mixed decode+prefill scheduling is active
        decoding = _DummyJob("decoding", rem_tokens=0)
        long_job = _DummyJob("long", rem_tokens=4096)
        g.enqueue([decoding, long_job])

        picked = []
        skips = []
        for i in range(6):
            # Feed a fresh short job every turn so pure SRPT would starve long_job forever
            short_job = _DummyJob(f"short_{i}", rem_tokens=256)
            g.enqueue(short_job)
            res = g.iterate()
            assert len(res) == 1
            picked.append(res[0]["job"])
            skips.append(long_job._prefill_skips)

        # Turns 0, 1, 2: short jobs win (long_job skips = 1, 2, 3)
        assert picked[:3] == ["short_0", "short_1", "short_2"]
        # Turn 3: long_job hit prefill_max_skips == 3 and MUST be selected (resetting skips to 0)
        assert picked[3] == "long"
        assert long_job.prefill_calls == 1
        assert skips == [1, 2, 3, 0, 1, 2]
        # Turns 4, 5: short jobs win again
        assert picked[4].startswith("short_")
        assert picked[5].startswith("short_")
    finally:
        g.close()


def test_srpt_cooldown_does_not_increment_skips():
    g = _make_generator(
        prefill_policy="srpt",
        prefill_max_skips=2,
        max_chunk_size=1024,
        shared_chunk_size=512,
        prefill_cooldown=2,
    )
    try:
        decoding = _DummyJob("decoding", rem_tokens=0)
        long_job = _DummyJob("long", rem_tokens=4096)
        short_job = _DummyJob("short", rem_tokens=256)
        g.enqueue([decoding, long_job, short_job])

        # Iteration 1: cooldown_left == 0 -> short picked, long_job._prefill_skips becomes 1
        r1 = g.iterate()
        assert [x["job"] for x in r1] == ["short"]
        assert long_job._prefill_skips == 1

        # Iterations 2 and 3: pure cooldown deferrals -> _prefill_skips must NOT change
        assert g.iterate() == []
        assert long_job._prefill_skips == 1
        assert g.iterate() == []
        assert long_job._prefill_skips == 1
    finally:
        g.close()


def test_round_robin_rotates_across_prefilling_jobs():
    g = _make_generator(
        prefill_policy="round_robin",
        max_chunk_size=1024,
        shared_chunk_size=512,
        prefill_cooldown=0,
    )
    try:
        decoding = _DummyJob("decoding", rem_tokens=0)
        j0 = _DummyJob("j0", rem_tokens=2048)
        j1 = _DummyJob("j1", rem_tokens=2048)
        j2 = _DummyJob("j2", rem_tokens=2048)
        g.enqueue([decoding, j0, j1, j2])

        order = [g.iterate()[0]["job"] for _ in range(6)]
        assert order == ["j0", "j1", "j2", "j0", "j1", "j2"]
    finally:
        g.close()
