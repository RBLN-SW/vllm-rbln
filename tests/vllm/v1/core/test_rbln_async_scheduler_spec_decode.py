# Copyright 2026 Rebellions Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""RBLNAsyncScheduler under speculative decoding, behind the engine's batch queue.

The scheduler is the real one. The runner is a model that keeps what a worker
holds -- each request's tokens, its block table, and what every KV slot
contains -- and executes outputs in the order they were scheduled, at the
position its own state gives. It accepts a number of drafts the scheduler only
learns one step late, and never hands draft ids back.

Every schedule() and update_from_output() is followed by the bookkeeping
checks in _Sim; the runner checks on each step that the KV it is told to read
is the KV of that request's tokens.
"""

from __future__ import annotations

import os
import random
import zlib
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

import pytest
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput

from tests.vllm.v1.core.utils import (
    EOS_TOKEN_ID,
    create_rbln_scheduler,
    make_request,
)
from vllm_rbln.v1.core.rbln_kv_cache_manager import RBLNKVCacheManager
from vllm_rbln.v1.core.rbln_scheduler import (
    RBLNAsyncScheduler,
    RBLNScheduler,
    RBLNSchedulerOutput,
)
from vllm_rbln.v1.core.utils import step_is_prefill

NUM_SPEC = 4
BLOCK = 16
CHUNK = 32
MAX_SEQS = 4

# (request id, tokens generated so far, drafts scheduled) -> drafts accepted
Accept = Callable[[str, int, int], int]


def _random_accept(seed: int) -> Accept:
    """Keyed by how far the request has generated, so a sync and an async run
    that reach the same point accept the same number of drafts."""
    return lambda req_id, index, num_drafts: random.Random(
        f"{seed}/{req_id}/{index}"
    ).randint(0, num_drafts)


def _accept_all(req_id: str, index: int, num_drafts: int) -> int:
    return num_drafts


def _accept_none(req_id: str, index: int, num_drafts: int) -> int:
    return 0


_ACCEPTS = [
    pytest.param(_random_accept(0), id="random0"),
    pytest.param(_random_accept(1), id="random1"),
    pytest.param(_random_accept(2), id="random2"),
    pytest.param(_accept_all, id="all"),
    pytest.param(_accept_none, id="none"),
]


def _token(req_id: str, index: int, eos_at: int | None = None) -> int:
    """The ``index``-th token ``req_id`` generates, whichever step produces it."""
    if index == eos_at:
        return EOS_TOKEN_ID
    return 1000 + zlib.crc32(f"{req_id}:{index}".encode()) % 30000


def _prompt(seed: int, length: int) -> list[int]:
    return random.Random(seed).choices(range(1, 1000), k=length)


@dataclass(frozen=True)
class _Arrival:
    step: int
    req_id: str
    prompt: list[int]
    max_tokens: int
    eos_at: int | None = None
    priority: int = 0

    def expected(self, max_model_len: int) -> tuple[list[int], str]:
        """The stream and finish reason, from check_stop()'s rules alone."""
        num_tokens, reason = (
            min(self.max_tokens, max_model_len - len(self.prompt)),
            "length",
        )
        if self.eos_at is not None and self.eos_at < num_tokens:
            num_tokens, reason = self.eos_at + 1, "stop"
        return [_token(self.req_id, i, self.eos_at) for i in range(num_tokens)], reason


@dataclass
class _Held:
    """What the runner holds for one request."""

    prompt_len: int
    blocks: list[int]
    # Leading positions whose KV this request's block table holds.
    kv_len: int
    tokens: list[int] = field(default_factory=list)
    # marks[p] identifies tokens[: p + 1]; a KV slot is valid for this request
    # at position p only if it holds that mark.
    marks: list[int] = field(default_factory=list)
    # Sampled since it was last admitted, so its next step carries drafts.
    drafting: bool = False

    def append(self, token: int) -> None:
        self.tokens.append(token)
        self.marks.append(hash((self.marks[-1] if self.marks else 0, token)))


@dataclass
class _Ran:
    """One request's share of an executed step."""

    scheduled: int
    drafts: int
    accepted: int
    sampled: list[int]
    kv_after: int
    # Preempted while this step was in flight.
    stale: bool = False


@dataclass
class _Frame:
    """A scheduled step and what running it returned."""

    out: RBLNSchedulerOutput
    runner_output: ModelRunnerOutput
    ran: dict[str, _Ran]


@dataclass(frozen=True)
class _SatOut:
    """A decode request left out of a prefill step, as schedule() left it."""

    req_id: str
    in_flight: bool
    placeholders: int
    num_spec_token_ids: int
    confirmed: int
    kv_len: int


class _Runner:
    """Keeps what a worker holds and executes outputs in the order scheduled.

    A step lands at the position this runner's own state gives, never at the
    scheduler's count, which under async assumes drafts still unverified.
    """

    def __init__(self, accept: Accept, eos_at: dict[str, int | None]) -> None:
        self.accept = accept
        self.eos_at = eos_at
        self.held: dict[str, _Held] = {}
        # (block id, offset) -> mark of the token prefix whose KV the slot holds.
        self.slots: dict[tuple[int, int], int | None] = {}

    @staticmethod
    def _slot(req_id: str, held: _Held, position: int) -> tuple[int, int]:
        assert position < len(held.blocks) * BLOCK, (
            f"{req_id}: position {position} is past its {len(held.blocks)} blocks"
        )
        return held.blocks[position // BLOCK], position % BLOCK

    def execute(self, out: RBLNSchedulerOutput) -> _Frame:
        assert not out.kv_cache_block_copies
        for req_id in out.finished_req_ids:
            self.held.pop(req_id, None)
        for req_id in out.preempted_req_ids:
            self.held[req_id].blocks = []
            self.held[req_id].kv_len = 0
        for op in out.kv_cache_copy_ops:
            for offset in range(op.num_tokens):
                self.slots[op.dst_block_id, offset] = self.slots.get(
                    (op.src_block_id, offset)
                )
        for new in out.scheduled_new_reqs:
            held = _Held(
                prompt_len=len(new.prompt_token_ids),
                blocks=list(new.block_ids[0]),
                kv_len=new.num_computed_tokens,
            )
            for token in new.prompt_token_ids:
                held.append(token)
            self.held[new.req_id] = held
        cached = out.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            held = self.held[req_id]
            block_ids = cached.new_block_ids[i]
            if req_id in cached.resumed_req_ids:
                held.blocks = list(block_ids[0])
                held.kv_len = cached.num_computed_tokens[i]
                held.drafting = False
            elif block_ids is not None:
                held.blocks.extend(block_ids[0])

        ran: dict[str, _Ran] = {}
        for req_id, num_scheduled in out.num_scheduled_tokens.items():
            held = self.held[req_id]
            num_drafts = len(out.scheduled_spec_decode_tokens.get(req_id, ()))
            for position in range(held.kv_len):
                assert (
                    self.slots.get(self._slot(req_id, held, position))
                    == (held.marks[position])
                ), f"{req_id}: the KV at position {position} is not of its tokens"

            end = held.kv_len + num_scheduled - num_drafts
            assert end <= len(held.tokens), (
                f"{req_id}: scheduled past the {len(held.tokens)} tokens it has"
            )
            for position in range(held.kv_len, end):
                self.slots[self._slot(req_id, held, position)] = held.marks[position]
            accepted, sampled = 0, []
            if end < len(held.tokens):
                assert not num_drafts, f"{req_id}: drafts in a prefill chunk"
            else:
                # The last known token is in: sample the next, verify the drafts.
                index = len(held.tokens) - held.prompt_len
                accepted = self.accept(req_id, index, num_drafts)
                sampled = [
                    _token(req_id, index + i, self.eos_at[req_id])
                    for i in range(accepted + 1)
                ]
                for token in sampled:
                    held.append(token)
                for i in range(num_drafts):
                    self.slots[self._slot(req_id, held, end + i)] = (
                        held.marks[end + i] if i < accepted else None
                    )
                held.drafting = True
            held.kv_len = end + accepted
            ran[req_id] = _Ran(
                num_scheduled, num_drafts, accepted, sampled, held.kv_len
            )

        req_ids = list(ran)
        runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=[list(ran[req_id].sampled) for req_id in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        return _Frame(out, runner_output, ran)


class _Sim:
    """EngineCore's step loop around a scheduler and a _Runner.

    Async scheduling keeps max_concurrent_batches == 2 steps in the batch
    queue: step N+1 is scheduled, then step N's output is delivered.
    """

    def __init__(
        self, sched: RBLNScheduler, accept: Accept, eos_at: dict[str, int | None]
    ) -> None:
        self.sched = sched
        self.runner = _Runner(accept, eos_at)
        self.is_async = isinstance(sched, RBLNAsyncScheduler)
        self.queue: deque[_Frame] = deque()
        # KV-valid tokens per request as of the outputs delivered so far.
        self.settled: dict[str, int] = {}
        self.emitted: dict[str, list[int]] = defaultdict(list)
        self.finish_reason: dict[str, str] = {}
        # Cached tokens each request was first admitted with, and how much of
        # its prompt a running request then held confirmed KV for.
        self.hits: dict[str, int] = {}
        self.confirmed_prefix: dict[str, int] = {}
        self.sat_out: list[_SatOut] = []
        self.num_stale_frames = 0
        self.num_short_windows = 0
        self.num_trimmed_outputs = 0
        self.num_prefill_steps = 0
        self.trace: list[str] = []

    def _in_flight(self, req_id: str) -> list[_Ran]:
        return [
            ran
            for frame in self.queue
            if (ran := frame.ran.get(req_id)) is not None and not ran.stale
        ]

    def run(self, arrivals: list[_Arrival], max_steps: int = 4000) -> None:
        sched, runner = self.sched, self.runner
        depth = sched.vllm_config.max_concurrent_batches
        assert depth == (2 if self.is_async else 1)
        pool = sched.kv_cache_manager.block_pool
        num_free_blocks = pool.get_num_free_blocks()
        by_step: dict[int, list[_Arrival]] = defaultdict(list)
        for arrival in arrivals:
            by_step[arrival.step].append(arrival)
        step = 0
        try:
            while step <= max(by_step) or sched.has_requests() or self.queue:
                for arrival in by_step.get(step, ()):
                    sched.add_request(
                        make_request(
                            arrival.req_id,
                            list(arrival.prompt),
                            BLOCK,
                            max_tokens=arrival.max_tokens,
                            eos_token_id=EOS_TOKEN_ID,
                            priority=arrival.priority,
                        )
                    )
                step += 1
                assert step < max_steps, "the run did not converge"

                # EngineCore.step_with_batch_queue(), or step() at depth 1:
                # schedule while the queue has room, else take the oldest output.
                deliver = bool(self.queue)
                if sched.has_requests():
                    frame = self._schedule()
                    self.queue.appendleft(frame)
                    self._check_counters()
                    deliver = len(self.queue) == depth or not (
                        frame.out.total_num_scheduled_tokens or sched.has_requests()
                    )
                if not deliver:
                    continue

                frame = self.queue.pop()
                outputs = sched.update_from_output(frame.out, frame.runner_output)
                delivered: dict[str, list[int]] = {}
                for engine_outputs in outputs.values():
                    for output in engine_outputs.outputs:
                        req_id = output.request_id
                        delivered[req_id] = output.new_token_ids
                        self.emitted[req_id].extend(output.new_token_ids)
                        if output.finish_reason is not None:
                            self.finish_reason[req_id] = str(output.finish_reason)
                self.trace.append(
                    f"deliver { {r: len(t) for r, t in delivered.items()} }"
                )
                for req_id, ran in frame.ran.items():
                    if not ran.stale:
                        self.settled[req_id] = ran.kv_after
                    self.num_trimmed_outputs += len(delivered.get(req_id, ())) < len(
                        ran.sampled
                    )
                if not self.is_async:
                    # EngineCore.post_step(): only sync takes the drafts back.
                    drafted = [r for r, ran in frame.ran.items() if ran.sampled]
                    sched.update_draft_token_ids(
                        DraftTokenIds(drafted, [[7] * NUM_SPEC for _ in drafted])
                    )
                self._check_counters()

            assert not sched.running and not runner.held
            assert pool.get_num_free_blocks() == num_free_blocks
            assert not sched._pending_runner_block_deltas
        except AssertionError as error:
            tail = "\n".join(self.trace[-24:])
            raise AssertionError(f"{error}\n--- last steps ---\n{tail}") from error

    def _schedule(self) -> _Frame:
        """schedule(), run the step, and check the window and the blocks."""
        sched, runner = self.sched, self.runner
        max_model_len = sched.max_model_len
        starts = {req.request_id: req.num_computed_tokens for req in sched.running}
        confirmed = [
            runner.held[req.request_id].tokens[: self.settled[req.request_id]]
            for req in sched.running
        ]
        out = sched.schedule()
        self.trace.append(
            f"schedule {dict(out.num_scheduled_tokens)} drafts "
            f"{ {r: len(d) for r, d in out.scheduled_spec_decode_tokens.items()} } "
            f"preempted {sorted(out.preempted_req_ids)}"
        )

        for req_id in out.preempted_req_ids:
            self.settled[req_id] = 0
            for ran in self._in_flight(req_id):
                ran.stale = True
                self.num_stale_frames += 1
        cached = out.scheduled_cached_reqs
        admitted = {
            new.req_id: new.num_computed_tokens for new in out.scheduled_new_reqs
        }
        for new in out.scheduled_new_reqs:
            self.hits[new.req_id] = new.num_computed_tokens
            self.confirmed_prefix[new.req_id] = max(
                (
                    len(os.path.commonprefix([new.prompt_token_ids, tokens]))
                    for tokens in confirmed
                ),
                default=0,
            )
        admitted.update(
            (req_id, cached.num_computed_tokens[i])
            for i, req_id in enumerate(cached.req_ids)
            if req_id in cached.resumed_req_ids
        )
        self.settled.update(admitted)

        is_prefill_step = step_is_prefill(out, strict_kv_producer=False)
        if is_prefill_step:
            self.num_prefill_steps += 1
            assert len(out.num_scheduled_tokens) == 1, "a prefill shares its step"
        for req in sched.running:
            req_id = req.request_id
            held = runner.held.get(req_id)
            if held is None or req_id in admitted or not held.drafting:
                continue
            if req_id not in out.num_scheduled_tokens:
                if is_prefill_step:
                    self.sat_out.append(
                        _SatOut(
                            req_id,
                            in_flight=bool(self._in_flight(req_id)),
                            placeholders=req.num_output_placeholders,
                            num_spec_token_ids=len(req.spec_token_ids),
                            confirmed=req.num_computed_tokens
                            - req.num_output_placeholders,
                            kv_len=held.kv_len,
                        )
                    )
                continue
            # A decode step: the window opens where the request would be had
            # every draft still in flight been accepted, and is 1 + NUM_SPEC
            # tokens unless max_model_len cuts it.
            num_scheduled = out.num_scheduled_tokens[req_id]
            unseen_rejections = sum(
                ran.drafts - ran.accepted for ran in self._in_flight(req_id)
            )
            assert starts[req_id] == held.kv_len + unseen_rejections, (
                f"{req_id}: decode window opens at {starts[req_id]}, the runner is "
                f"at {held.kv_len} with {unseen_rejections} rejections unseen"
            )
            window = min(1 + NUM_SPEC, max_model_len - 1 - starts[req_id])
            assert num_scheduled == window, (
                f"{req_id}: decode step of {num_scheduled} tokens, expected {window}"
            )
            num_drafts = len(out.scheduled_spec_decode_tokens.get(req_id, ()))
            assert num_drafts == num_scheduled - 1
            self.num_short_windows += window < 1 + NUM_SPEC

        frame = runner.execute(out)
        for req_id in out.num_scheduled_tokens:
            block_ids = sched.kv_cache_manager.get_block_ids(req_id)[0]
            assert runner.held[req_id].blocks == block_ids, (
                f"{req_id}: the runner's block table differs from the scheduler's"
            )
            window_end = sched.requests[req_id].num_computed_tokens
            assert len(block_ids) * BLOCK >= min(
                window_end + sched.num_lookahead_tokens, max_model_len
            ), f"{req_id}: {len(block_ids)} blocks do not cover {window_end}"
        return frame

    def _check_counters(self) -> None:
        for req in self.sched.requests.values():
            req_id = req.request_id
            state = (
                f"{req_id}: computed {req.num_computed_tokens}, placeholders "
                f"{req.num_output_placeholders}, tokens {req.num_tokens}"
            )
            assert req.num_output_placeholders >= 0, state
            in_flight = self._in_flight(req_id)
            # A scheduled token counts as computed at once; under async, each
            # output the step will return is discounted until it arrives.
            awaited = (
                sum(1 + ran.drafts for ran in in_flight if ran.sampled)
                if self.is_async
                else 0
            )
            confirmed = req.num_computed_tokens - req.num_output_placeholders
            expected = (
                self.settled.get(req_id, 0)
                + sum(ran.scheduled for ran in in_flight)
                - awaited
            )
            assert confirmed == expected, f"{state}; confirmed should be {expected}"
            held = self.runner.held.get(req_id)
            if held is None:
                continue
            assert list(req.all_token_ids) == held.tokens[: req.num_tokens], state
            # Sync scheduling has no placeholders to discount the drafts with,
            # so its count runs ahead until the step's output is in.
            if self.is_async or not in_flight:
                assert confirmed <= req.num_tokens, state
                assert confirmed <= held.kv_len, f"{state}; KV-valid {held.kv_len}"
            if not in_flight:
                assert confirmed == held.kv_len, f"{state}; KV-valid {held.kv_len}"


def _simulate(
    arrivals: list[_Arrival],
    accept: Accept,
    *,
    async_scheduling: bool,
    **config,
) -> _Sim:
    sched = create_rbln_scheduler(
        async_scheduling=async_scheduling,
        num_speculative_tokens=NUM_SPEC,
        speculative_method="draft_model",
        max_num_seqs=MAX_SEQS,
        max_num_batched_tokens=CHUNK,
        block_size=BLOCK,
        **{"num_blocks": 1000, **config},
    )
    sim = _Sim(sched, accept, {a.req_id: a.eos_at for a in arrivals})
    sim.run(arrivals)
    return sim


def _simulate_both(
    arrivals: list[_Arrival], accept: Accept, **config
) -> tuple[_Sim, _Sim]:
    """Run sync and async on the same arrivals and accept counts, and hold both
    to the same stream. Returns ``(sync, async)``."""
    sync = _simulate(arrivals, accept, async_scheduling=False, **config)
    async_ = _simulate(arrivals, accept, async_scheduling=True, **config)
    for arrival in arrivals:
        req_id = arrival.req_id
        expected = arrival.expected(sync.sched.max_model_len)
        assert (sync.emitted[req_id], sync.finish_reason[req_id]) == expected
        assert (async_.emitted[req_id], async_.finish_reason[req_id]) == expected
    return sync, async_


def test_the_shipped_scheduler_schedules_drafts():
    # One request, one decode step: the step after the prefill has to carry
    # NUM_SPEC drafts.
    _simulate(
        [_Arrival(0, "a", _prompt(0, 20), max_tokens=12)],
        _accept_all,
        async_scheduling=True,
    )


@pytest.mark.parametrize("accept", _ACCEPTS)
def test_steady_decode(accept):
    arrivals = [
        _Arrival(0, f"r{i}", _prompt(i, length), max_tokens=40)
        for i, length in enumerate([20, 31, 32, 45])
    ]
    _, async_ = _simulate_both(arrivals, accept)
    assert not async_.num_short_windows


@pytest.mark.parametrize("accept", _ACCEPTS)
def test_max_tokens_stops_a_request(accept):
    # max_tokens from 1 to 8 against steps of up to 5 tokens: some stop inside an
    # accepted run, some on the step that is still in flight.
    arrivals = [
        _Arrival(i // MAX_SEQS, f"r{i}", _prompt(i, 18 + i), max_tokens=i + 1)
        for i in range(8)
    ]
    _, async_ = _simulate_both(arrivals, accept)
    if accept is _accept_all:
        assert async_.num_trimmed_outputs


@pytest.mark.parametrize("eos_at", [0, 1, 3, 5, 6])
@pytest.mark.parametrize("accept", _ACCEPTS)
def test_eos_stops_a_request(accept, eos_at):
    # With every draft accepted the steps emit tokens 0, 1-5, 6-10: an EOS at 3
    # falls inside an accepted run and the tokens after it are dropped.
    arrivals = [
        _Arrival(0, "eos", _prompt(0, 20), max_tokens=40, eos_at=eos_at),
        _Arrival(0, "other", _prompt(1, 25), max_tokens=20),
    ]
    _, async_ = _simulate_both(arrivals, accept)
    assert async_.finish_reason["eos"] == "stop"
    if accept is _accept_all and eos_at == 3:
        assert async_.num_trimmed_outputs


@pytest.mark.parametrize("accept", _ACCEPTS)
def test_a_request_reaches_max_model_len(accept):
    # The scheduler takes the limit from the model config, 2048 for opt-125m.
    arrivals = [
        _Arrival(0, f"r{i}", _prompt(i, 2048 - room), max_tokens=64)
        for i, room in enumerate([34, 19, 6])
    ]
    sync, async_ = _simulate_both(arrivals, accept)
    assert sync.sched.max_model_len == 2048
    assert [len(async_.emitted[f"r{i}"]) for i in range(3)] == [34, 19, 6]
    assert async_.num_short_windows


@pytest.mark.parametrize("accept", _ACCEPTS)
def test_arrivals_interleave_prefill_steps_with_decode(accept):
    # 70 tokens prefill in three chunks, 33 leave a one-token tail, and the
    # fifth request waits for a running slot.
    arrivals = [
        _Arrival(0, "a", _prompt(0, 20), max_tokens=40),
        _Arrival(0, "b", _prompt(1, 28), max_tokens=40),
        _Arrival(6, "c", _prompt(2, 70), max_tokens=30),
        _Arrival(9, "d", _prompt(3, 10), max_tokens=30),
        _Arrival(14, "e", _prompt(4, 33), max_tokens=30),
    ]
    _, async_ = _simulate_both(arrivals, accept)
    # Seven chunks; the one-token tail reads as a decode step and joins them.
    assert async_.num_prefill_steps == 7
    assert any(s.in_flight for s in async_.sat_out)
    assert any(not s.in_flight for s in async_.sat_out)
    for sat_out in async_.sat_out:
        # The drafts taken back from the evicted step stay on the request, so
        # it returns with a full window.
        assert sat_out.num_spec_token_ids == NUM_SPEC, sat_out
        if not sat_out.in_flight:
            assert sat_out.placeholders == 0, sat_out
            assert sat_out.confirmed == sat_out.kv_len, sat_out


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("accept", _ACCEPTS)
def test_preemption_with_an_output_in_flight(accept, policy):
    # Requests growing to five blocks and more each do not fit fifteen. Under
    # the priority policy the victim may already be in the step being built.
    arrivals = [
        _Arrival(step, f"r{i}", _prompt(i, length), max_tokens=60, priority=priority)
        for i, (step, length, priority) in enumerate(
            [(0, 20, 2), (0, 40, 1), (3, 70, 0), (8, 25, 1), (20, 33, 0)]
        )
    ]
    _, async_ = _simulate_both(arrivals, accept, num_blocks=16, policy=policy)
    assert async_.num_stale_frames


@pytest.mark.usefixtures("cr13")
@pytest.mark.parametrize("num_blocks", [1000, 20])
@pytest.mark.parametrize("accept", _ACCEPTS)
def test_prefix_caching_with_sub_block_indexing(accept, num_blocks):
    base = _prompt(0, 37)
    generated = [_token("a", i) for i in range(60)]
    arrivals = [
        _Arrival(0, "a", base, max_tokens=60),
        # One block and two sub-blocks of a's prompt.
        _Arrival(4, "b", base[:26] + _prompt(1, 10), max_tokens=20),
        # Into what a's decode steps wrote, while a is still running: its own
        # tokens end inside the third sub-block of a's third block.
        _Arrival(12, "c", base + generated[:6] + _prompt(2, 6), max_tokens=20),
        # The whole of a, after it finished and its blocks went back to the pool.
        _Arrival(200, "d", base + generated + _prompt(3, 5), max_tokens=20),
    ]
    sync, async_ = _simulate_both(
        arrivals,
        accept,
        enable_prefix_caching=True,
        sub_block_size=4,
        num_blocks=num_blocks,
    )
    for sim in (sync, async_):
        manager = sim.sched.kv_cache_manager
        assert isinstance(manager, RBLNKVCacheManager)
        assert not manager._req_sub_hashes and not manager._pending_indexing
        assert (sim.hits["b"], sim.hits["c"]) == (24, 40)
        assert sim.hits["d"] > len(base)


@pytest.mark.usefixtures("cr13")
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_a_hit_reaches_what_a_running_request_has_confirmed(async_scheduling):
    # "a" decodes one token a step (every draft rejected) while a reader of its
    # whole sequence arrives, at each of twenty steps in turn. The reader should
    # hit every sub-block "a" holds confirmed KV for.
    base = _prompt(0, 37)
    generated = [_token("a", i) for i in range(60)]
    short = {}
    for step in range(4, 24):
        sim = _simulate(
            [
                _Arrival(0, "a", base, max_tokens=60),
                _Arrival(step, "c", base + generated + _prompt(2, 6), max_tokens=8),
            ],
            _accept_none,
            async_scheduling=async_scheduling,
            enable_prefix_caching=True,
            sub_block_size=4,
        )
        reachable = sim.confirmed_prefix["c"] // 4 * 4
        if sim.hits["c"] < reachable:
            short[step] = (sim.hits["c"], reachable)
    assert not short, f"arrival step -> (hit, confirmed sub-blocks): {short}"


@pytest.mark.usefixtures("cr13")
def test_a_hit_reaches_the_tail_of_a_request_that_stopped_with_a_step_in_flight():
    # With every draft accepted, max_tokens stops "a" while the step scheduled
    # after its last one is still in flight, and its blocks are freed in that
    # state. A later reader should hit every sub-block below a's last token.
    # Sync is no control: its count at that point keeps the drafts max_tokens
    # trimmed.
    base = _prompt(0, 37)
    short = {}
    for max_tokens in range(8, 28):
        tail = [_token("a", i) for i in range(max_tokens)]
        sim = _simulate(
            [
                _Arrival(0, "a", base, max_tokens=max_tokens),
                _Arrival(100, "d", base + tail + _prompt(2, 6), max_tokens=4),
            ],
            _accept_all,
            async_scheduling=True,
            enable_prefix_caching=True,
            sub_block_size=4,
        )
        reachable = (len(base) + max_tokens - 1) // 4 * 4
        if sim.hits["d"] < reachable:
            short[max_tokens] = (sim.hits["d"], reachable)
    assert not short, f"max_tokens -> (hit, sub-blocks below the last token): {short}"


@pytest.mark.usefixtures("cr13")
@pytest.mark.parametrize("seed", range(40))
def test_random_workloads(seed):
    rng = random.Random(seed)
    stems = [_prompt(1000 * seed + i, 90) for i in range(2)]
    arrivals = [
        _Arrival(
            step=rng.randint(0, 40),
            req_id=f"r{i}",
            # Prompts share stems, so later ones hit what earlier ones computed.
            prompt=rng.choice(stems)[: rng.randint(0, 90)]
            + _prompt(1000 * seed + 10 + i, rng.randint(1, 12)),
            max_tokens=rng.randint(1, 50),
            eos_at=rng.choice([None, None, rng.randint(0, 30)]),
            priority=rng.randint(0, 2),
        )
        for i in range(rng.randint(3, 8))
    ]
    config: dict = {
        "num_blocks": rng.choice([16, 20, 40, 1000]),
        "policy": rng.choice(["fcfs", "priority"]),
    }
    if rng.random() < 0.7:
        config.update(enable_prefix_caching=True, sub_block_size=4)
    _simulate_both(arrivals, _random_accept(seed), **config)
