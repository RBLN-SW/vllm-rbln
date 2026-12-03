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
learns one step late. Its draft ids reach the scheduler where the engine asks
for them: after a sync step, and before an async step deferred for a grammar.

Every schedule() and update_from_output() is followed by the bookkeeping
checks in EngineSim; the runner checks on each step that the KV it is told to
read is the KV of that request's tokens. Every step's grammar bitmask is built
when the engine would build it, and has to constrain every row of a structured
request.
"""

from __future__ import annotations

import sys

import pytest

from tests.vllm.v1.core.utils import (
    ACCEPTS,
    PREEMPTION_WITH_AN_OUTPUT_IN_FLIGHT,
    PREFILLS_BETWEEN_DECODE_STEPS,
    SIM_MAX_SEQS,
    SIM_NUM_SPEC,
    UP_TO_MAX_MODEL_LEN,
    Accept,
    Arrival,
    EngineSim,
    accept_all,
    accept_none,
    create_sim_scheduler,
    generated_token,
    random_accept,
    random_prompt,
    random_workload,
)
from vllm_rbln.v1.core.rbln_kv_cache_manager import RBLNKVCacheManager

# Whether the simulated drafter drafts on a prefill step. RBLNGemma4Proposer does
# not; the other proposers async scheduling runs with do.
_drafts_on_prefill = False


@pytest.fixture(
    autouse=True, params=[False, True], ids=["skips_prefill", "drafts_on_prefill"]
)
def _drafter(request, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_drafts_on_prefill", request.param)


def _simulate(
    arrivals: list[Arrival],
    accept: Accept,
    *,
    async_scheduling: bool,
    **config,
) -> EngineSim:
    sched = create_sim_scheduler(
        async_scheduling=async_scheduling,
        drafts_on_prefill=_drafts_on_prefill,
        **config,
    )
    sim = EngineSim(sched, accept, {a.req_id: a for a in arrivals})
    sim.run(arrivals)
    return sim


def _simulate_both(
    arrivals: list[Arrival], accept: Accept, **config
) -> tuple[EngineSim, EngineSim]:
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
    # One request: the step after the prefill carries no drafts from a drafter
    # that skips a prefill step, and the step after that SIM_NUM_SPEC.
    _simulate(
        [Arrival(0, "a", random_prompt(0, 20), max_tokens=12)],
        accept_all,
        async_scheduling=True,
    )


@pytest.mark.parametrize("accept", ACCEPTS)
def test_steady_decode(accept):
    arrivals = [
        Arrival(0, f"r{i}", random_prompt(i, length), max_tokens=40)
        for i, length in enumerate([20, 31, 32, 45])
    ]
    _, async_ = _simulate_both(arrivals, accept)
    assert not async_.num_short_windows


@pytest.mark.parametrize("accept", ACCEPTS)
def test_max_tokens_stops_a_request(accept):
    # max_tokens from 1 to 8 against steps of up to 5 tokens: some stop inside an
    # accepted run, some on the step that is still in flight.
    arrivals = [
        Arrival(i // SIM_MAX_SEQS, f"r{i}", random_prompt(i, 18 + i), max_tokens=i + 1)
        for i in range(8)
    ]
    _, async_ = _simulate_both(arrivals, accept)
    if accept is accept_all:
        assert async_.num_trimmed_outputs


@pytest.mark.parametrize("eos_at", [0, 1, 3, 5, 6])
@pytest.mark.parametrize("accept", ACCEPTS)
def test_eos_stops_a_request(accept, eos_at):
    # With every draft accepted the steps emit tokens 0, 1-5, 6-10: an EOS at 3
    # falls inside an accepted run and the tokens after it are dropped.
    arrivals = [
        Arrival(0, "eos", random_prompt(0, 20), max_tokens=40, eos_at=eos_at),
        Arrival(0, "other", random_prompt(1, 25), max_tokens=20),
    ]
    _, async_ = _simulate_both(arrivals, accept)
    assert async_.finish_reason["eos"] == "stop"
    if accept is accept_all and eos_at == 3:
        assert async_.num_trimmed_outputs


@pytest.mark.parametrize("accept", ACCEPTS)
def test_a_request_reaches_max_model_len(accept):
    arrivals, config = UP_TO_MAX_MODEL_LEN
    sync, async_ = _simulate_both(arrivals, accept, **config)
    assert sync.sched.max_model_len == 2048
    assert [len(async_.emitted[f"r{i}"]) for i in range(3)] == [34, 19, 6]
    assert async_.num_short_windows


@pytest.mark.parametrize("accept", ACCEPTS)
def test_arrivals_interleave_prefill_steps_with_decode(accept):
    arrivals, config = PREFILLS_BETWEEN_DECODE_STEPS
    _, async_ = _simulate_both(arrivals, accept, **config)
    # Seven chunks; the one-token tail reads as a decode step and joins them.
    assert async_.num_prefill_steps == 7
    assert any(s.in_flight for s in async_.sat_out)
    assert any(not s.in_flight for s in async_.sat_out)
    for sat_out in async_.sat_out:
        # The drafts taken back from the evicted step stay on the request, so
        # it returns with a full window.
        assert sat_out.num_spec_token_ids == SIM_NUM_SPEC, sat_out
        if not sat_out.in_flight:
            assert sat_out.placeholders == 0, sat_out
            assert sat_out.confirmed == sat_out.kv_len, sat_out


@pytest.mark.parametrize("accept", ACCEPTS)
def test_a_structured_request_returns_from_a_prefill_step(accept):
    # "a" decodes under a grammar when "b"'s prefill evicts it. a's output lands
    # while b prefills, so a returns with nothing in flight, and the engine
    # builds the bitmask of that step without waiting for any step before it.
    arrivals = [
        Arrival(0, "a", random_prompt(0, 20), max_tokens=30, structured=True),
        Arrival(4, "b", random_prompt(1, 28), max_tokens=20),
    ]
    _, async_ = _simulate_both(arrivals, accept)
    assert async_.num_undeferred_structured_decodes


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("accept", ACCEPTS)
def test_preemption_with_an_output_in_flight(accept, policy):
    arrivals, config = PREEMPTION_WITH_AN_OUTPUT_IN_FLIGHT
    _, async_ = _simulate_both(arrivals, accept, **{**config, "policy": policy})
    assert async_.num_stale_frames


@pytest.mark.usefixtures("cr13")
@pytest.mark.parametrize("num_blocks", [1000, 20])
@pytest.mark.parametrize("accept", ACCEPTS)
def test_prefix_caching_with_sub_block_indexing(accept, num_blocks):
    base = random_prompt(0, 37)
    generated = [generated_token("a", i) for i in range(60)]
    arrivals = [
        Arrival(0, "a", base, max_tokens=60),
        # One block and two sub-blocks of a's prompt.
        Arrival(4, "b", base[:26] + random_prompt(1, 10), max_tokens=20),
        # Into what a's decode steps wrote, while a is still running: its own
        # tokens end inside the third sub-block of a's third block.
        Arrival(12, "c", base + generated[:6] + random_prompt(2, 6), max_tokens=20),
        # The whole of a, after it finished and its blocks went back to the pool.
        Arrival(200, "d", base + generated + random_prompt(3, 5), max_tokens=20),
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
    base = random_prompt(0, 37)
    generated = [generated_token("a", i) for i in range(60)]
    short = {}
    for step in range(4, 24):
        sim = _simulate(
            [
                Arrival(0, "a", base, max_tokens=60),
                Arrival(
                    step, "c", base + generated + random_prompt(2, 6), max_tokens=8
                ),
            ],
            accept_none,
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
    base = random_prompt(0, 37)
    short = {}
    for max_tokens in range(8, 28):
        tail = [generated_token("a", i) for i in range(max_tokens)]
        sim = _simulate(
            [
                Arrival(0, "a", base, max_tokens=max_tokens),
                Arrival(100, "d", base + tail + random_prompt(2, 6), max_tokens=4),
            ],
            accept_all,
            async_scheduling=True,
            enable_prefix_caching=True,
            sub_block_size=4,
        )
        reachable = (len(base) + max_tokens - 1) // 4 * 4
        if sim.hits["d"] < reachable:
            short[max_tokens] = (sim.hits["d"], reachable)
    assert not short, f"max_tokens -> (hit, sub-blocks below the last token): {short}"


@pytest.mark.usefixtures("cr13")
@pytest.mark.parametrize("structured", [False, True], ids=["plain", "structured"])
@pytest.mark.parametrize("seed", range(40))
def test_random_workloads(seed, structured):
    arrivals, config = random_workload(seed, structured=structured)
    _simulate_both(arrivals, random_accept(seed), **config)
