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

# The scheduler side of P/D disaggregation: a request whose KV lives on a remote
# prefill engine waits, then rejoins as decode (full match) or as a remainder
# prefill (partial). Only reachable with a KV connector attached.

import pytest
from vllm.v1.request import RequestStatus

from tests.vllm.v1.core.utils import (
    MockKVConfig,
    create_rbln_scheduler,
    make_model_runner_output,
    make_request,
)
from vllm_rbln.v1.core.utils import step_is_prefill

BLOCK_SIZE = 16
PROMPT_LEN = 2 * BLOCK_SIZE
MAX_LEN = BLOCK_SIZE * 100


def _scheduler(matched_tokens: int, *, is_async: bool = True, **kwargs):
    return create_rbln_scheduler(
        block_size=BLOCK_SIZE,
        num_blocks=100,
        max_num_batched_tokens=BLOCK_SIZE,
        max_model_len=MAX_LEN,
        enable_prefix_caching=True,
        use_kv_connector=MockKVConfig(matched_tokens=matched_tokens, is_async=is_async),
        **kwargs,
    )


def _remote_request(req_id: str, num_tokens: int = PROMPT_LEN, *, base: int = 0):
    req = make_request(
        req_id, [base + i for i in range(num_tokens)], BLOCK_SIZE, max_tokens=8
    )
    req.kv_transfer_params = {"do_remote_prefill": True}
    return req


def _local_request(req_id: str, num_tokens: int = PROMPT_LEN, *, base: int = 500):
    return make_request(
        req_id, [base + i for i in range(num_tokens)], BLOCK_SIZE, max_tokens=8
    )


def _park_awaiting_remote_kv(sched, req):
    sched.add_request(req)
    out = sched.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    return out


def _signal_kv_arrived(sched, out, *req_ids: str, token: int | None = None):
    sched.update_from_output(
        out, make_model_runner_output(out, token, finished_recving=set(req_ids))
    )


def _run_local_decode(sched, req):
    """Prefill a connector-less request and advance it into decode."""
    sched.add_request(req)
    out = sched.schedule()
    sched.update_from_output(out, make_model_runner_output(out, 0))
    return out


class TestAwaitingRemoteKV:
    def test_async_load_parks_the_request_without_scheduling_it(self):
        # An async remote match consumes no token budget, but its reserved KV
        # blocks keep it in the KV-holding queue while the load is deferred.
        sched = _scheduler(matched_tokens=BLOCK_SIZE)
        req = _remote_request("0")
        out = _park_awaiting_remote_kv(sched, req)

        assert out.num_scheduled_tokens == {}
        assert len(sched.waiting) == 0
        assert list(sched.kv_holding_waiting) == [req]
        assert sched.deferred_waiting == {req}
        # Set even though the KV has not landed yet, so the eventual promotion
        # knows where to resume.
        assert req.num_computed_tokens == BLOCK_SIZE

    def test_promotion_waits_for_the_worker_signal(self):
        # Without finished_recving the request stays parked: promotion is driven
        # by the worker's connector output, not by time passing.
        sched = _scheduler(matched_tokens=BLOCK_SIZE)
        req = _remote_request("0")
        out = _park_awaiting_remote_kv(sched, req)

        sched.update_from_output(out, make_model_runner_output(out))
        out2 = sched.schedule()

        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert out2.num_scheduled_tokens == {}

    def test_async_load_parks_under_mamba_block_aligned_split(self):
        # Prefix caching on a hybrid model turns the Mamba split on. The async
        # load schedules no tokens, so the split must not gate it.
        sched = _scheduler(matched_tokens=BLOCK_SIZE)
        sched.need_mamba_block_aligned_split = True
        req = _remote_request("0")
        out = _park_awaiting_remote_kv(sched, req)

        assert out.num_scheduled_tokens == {}
        assert list(sched.kv_holding_waiting) == [req]


class TestPartialMatchRemainder:
    def test_remainder_runs_alone_evicting_decodes_then_reaches_decode(self):
        # The remainder is a real prefill, so RBLN's no-mixed-batching rule
        # applies: the running decode is dropped from this step's output.
        sched = _scheduler(matched_tokens=BLOCK_SIZE)
        running = _local_request("R", num_tokens=BLOCK_SIZE)
        _run_local_decode(sched, running)

        req = _remote_request("0")
        sched.add_request(req)
        out = sched.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        _signal_kv_arrived(sched, out, "0", token=0)
        out2 = sched.schedule()

        assert out2.num_scheduled_tokens["0"] == PROMPT_LEN - BLOCK_SIZE
        assert "R" not in out2.num_scheduled_tokens

        # Only after that remainder step does the request reach decode.
        sched.update_from_output(out2, make_model_runner_output(out2, 0))
        out3 = sched.schedule()
        assert out3.num_scheduled_tokens["0"] == 1


class TestCoexistenceWithDecodes:
    def test_full_match_does_not_evict_running_decodes(self):
        # A decode-ready promotion is not a prefill, so it joins the batch
        # instead of taking the lone-prefill path.
        sched = _scheduler(matched_tokens=PROMPT_LEN - 1)
        running = _local_request("R", num_tokens=BLOCK_SIZE)
        _run_local_decode(sched, running)

        req = _remote_request("0")
        sched.add_request(req)
        out = sched.schedule()
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        _signal_kv_arrived(sched, out, "0", token=0)
        out2 = sched.schedule()

        assert out2.num_scheduled_tokens["0"] == 1
        assert out2.num_scheduled_tokens["R"] == 1
        # The promoted request brought its whole prompt with it, so the step the
        # runner sees is a plain decode step.
        assert step_is_prefill(out2, strict_kv_producer=False, pooling=False) is False

    def test_local_prefill_is_deferred_behind_a_promoted_request(self):
        # A promotion was admitted this step, so a local prefill must wait:
        # running it would mix it with decode reqs the eviction cannot reach.
        sched = _scheduler(matched_tokens=PROMPT_LEN - 1)
        remote = _remote_request("0")
        out = _park_awaiting_remote_kv(sched, remote)

        local = _local_request("L")
        sched.add_request(local)
        _signal_kv_arrived(sched, out, "0")
        out2 = sched.schedule()

        assert out2.num_scheduled_tokens["0"] == 1
        assert "L" not in out2.num_scheduled_tokens
        assert local.status == RequestStatus.WAITING


class TestStrictProducerPhase:
    """A producer reads a 1-token step as a prefill so it can run the prefill
    graph."""

    def test_a_one_token_remainder_is_a_prefill_step(self):
        # A remote match leaves the prompt one token, a step every other role
        # reads as decode. A producer compiled no decode graph, so it has to read
        # prefill.
        sched = create_rbln_scheduler(
            block_size=BLOCK_SIZE,
            num_blocks=100,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=MAX_LEN,
            use_kv_connector=MockKVConfig(
                matched_tokens=PROMPT_LEN - 1, kv_role="kv_producer"
            ),
        )
        sched.add_request(_remote_request("a"))
        out = sched.schedule()
        assert out.num_scheduled_tokens == {"a": 1}
        assert step_is_prefill(out, strict_kv_producer=True, pooling=False) is True
        assert step_is_prefill(out, strict_kv_producer=False, pooling=False) is False

    @pytest.mark.parametrize(
        ("kv_role", "scheduled"),
        [("kv_producer", {"a": 1}), ("kv_both", {"a": 1, "b": 1})],
    )
    def test_one_token_remainders_run_one_per_step(self, kv_role, scheduled):
        # Two loads land together, each leaving one prompt token. A decoding role
        # batches them as decode; a producer has only the batch-1 prefill graph.
        sched = create_rbln_scheduler(
            block_size=BLOCK_SIZE,
            num_blocks=100,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=MAX_LEN,
            use_kv_connector=MockKVConfig(
                matched_tokens=PROMPT_LEN - 1, is_async=True, kv_role=kv_role
            ),
        )
        sched.add_request(_remote_request("a"))
        sched.add_request(_remote_request("b", base=600))
        out = sched.schedule()
        _signal_kv_arrived(sched, out, "a", "b")

        assert sched.schedule().num_scheduled_tokens == scheduled

    def test_a_one_token_tail_finishes_before_a_waiting_prefill(self):
        # The tail of a 17-token prompt is the producer's prefill, not a decode
        # that a newly admitted prefill would evict, step after step.
        sched = create_rbln_scheduler(
            block_size=BLOCK_SIZE,
            num_blocks=100,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=MAX_LEN,
            use_kv_connector=MockKVConfig(kv_role="kv_producer"),
        )
        sched.add_request(_local_request("0", num_tokens=BLOCK_SIZE + 1))
        sched.add_request(_local_request("1", num_tokens=BLOCK_SIZE + 1, base=600))
        out = sched.schedule()
        assert out.num_scheduled_tokens == {"0": BLOCK_SIZE}
        # A partial chunk samples nothing.
        sched.update_from_output(out, make_model_runner_output(out))

        assert sched.schedule().num_scheduled_tokens == {"0": 1}
