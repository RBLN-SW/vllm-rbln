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

import pytest

from tests.vllm.v1.core.utils import (
    ACCEPTS,
    PREFILLS_BETWEEN_DECODE_STEPS,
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


def _simulate(
    arrivals: list[Arrival],
    accept: Accept,
    *,
    async_scheduling: bool,
    **config,
) -> EngineSim:
    sched = create_sim_scheduler(async_scheduling=async_scheduling, **config)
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


@pytest.mark.parametrize("accept", ACCEPTS)
def test_the_first_decode_after_a_gemma4_mtp_prefill_step_verifies_no_drafts(accept):
    # Gemma4Speculator drafts nothing on a prefill step, so a request's first
    # decode is one token, beside requests that verify a full set.
    arrivals, config = PREFILLS_BETWEEN_DECODE_STEPS
    _simulate_both(arrivals, accept, gemma4_mtp=True, **config)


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
@pytest.mark.parametrize("gemma4_mtp", [False, True], ids=["drafts", "skips_prefill"])
@pytest.mark.parametrize("structured", [False, True], ids=["plain", "structured"])
@pytest.mark.parametrize("seed", range(40))
def test_random_workloads(seed, structured, gemma4_mtp):
    arrivals, config = random_workload(seed, structured=structured)
    _simulate_both(arrivals, random_accept(seed), gemma4_mtp=gemma4_mtp, **config)
