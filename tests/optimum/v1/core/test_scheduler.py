# Copyright 2025 Rebellions Inc. All rights reserved.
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

from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler.embedding_cache import (
    EmbeddingCache,
)
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.outputs import make_empty_encoder_model_runner_output
from vllm.v1.request import RequestStatus

from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
    RblnECCPUConnector,
    RblnECCPUScheduler,
)

from .utils import create_model_runner_output, create_requests, create_scheduler


def test_add_requests():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)

    for i, request in enumerate(requests):
        scheduler.add_request(request)
        assert request.request_id in scheduler.requests
        assert len(scheduler.waiting) == i + 1


def test_finish_request():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    for i, request in enumerate(requests):
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        assert request.request_id not in scheduler.requests
        assert len(scheduler.waiting) == 9 - i


@pytest.mark.parametrize("policy", ["fcfs", "priority"])
@pytest.mark.parametrize("abort", [False, True])
def test_blocked_request_requeued_until_grammar_ready(policy, abort):
    scheduler = create_scheduler(policy=policy)
    blocked, ready = create_requests(
        num_requests=2, sample_json_schema='{"type":"object"}'
    )
    grammar: Future[Mock] = Future()
    blocked.structured_output_request.grammar = grammar
    ready.status = RequestStatus.WAITING
    ready.structured_output_request = None
    for request in (blocked, ready):
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert [req.req_id for req in output.scheduled_new_reqs] == [ready.request_id]
    assert scheduler.get_request_counts() == (1, 1)
    assert list(scheduler.waiting) == [blocked]
    assert scheduler.deferred_waiting == {blocked}
    stats = scheduler.make_stats()
    assert stats.num_waiting_reqs == 0
    assert stats.num_skipped_waiting_reqs == 1

    if abort:
        scheduler.finish_requests(blocked.request_id, RequestStatus.FINISHED_ABORTED)
        assert scheduler.get_request_counts() == (1, 0)
        assert blocked.request_id not in scheduler.requests
    else:
        grammar.set_result(Mock())
        output = scheduler.schedule()
        assert [req.req_id for req in output.scheduled_new_reqs] == [blocked.request_id]
        assert output.cache_slot_id_dict == {blocked.request_id: 1}
        assert scheduler.get_request_counts() == (2, 0)
    assert not scheduler.deferred_waiting


def test_a_shared_image_is_freed_with_the_last_request_using_it():
    scheduler = create_scheduler()
    first, second = create_requests(num_requests=2)
    first.mm_features = [SimpleNamespace(identifier="img")] * 2
    second.mm_features = [SimpleNamespace(identifier="img")]
    for request in (first, second):
        scheduler.add_request(request)

    # The second request may still need img; an EC consumer cannot re-encode it.
    scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler._pending_free_mm_hashes == []

    scheduler.finish_requests(second.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler._pending_free_mm_hashes == ["img"]


def test_a_queued_free_is_dropped_when_a_new_request_uses_the_image():
    scheduler = create_scheduler()
    first, second = create_requests(num_requests=2)
    first.mm_features = [SimpleNamespace(identifier="img")]
    second.mm_features = [SimpleNamespace(identifier="img")]
    scheduler.add_request(first)
    scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler._pending_free_mm_hashes == ["img"]

    # second arrives before the free reaches the worker.
    scheduler.add_request(second)
    assert scheduler.schedule().free_encoder_mm_hashes == []

    scheduler.finish_requests(second.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().free_encoder_mm_hashes == ["img"]


def _ec_connector(ec_role: str, capacity_blocks: int = 16) -> Mock:
    connector = Mock(spec=RblnECCPUConnector)
    connector.is_producer = ec_role == "ec_producer"
    connector.is_consumer = ec_role == "ec_consumer"
    ec_config = ECTransferConfig(
        ec_connector="RblnECCPUConnector",
        ec_role=ec_role,
        ec_connector_extra_config={"ec_cpu_bytes": capacity_blocks * 4},
    )
    ec_config.mm_encoder_output_widths = {"image": 1}
    delegate = RblnECCPUScheduler.__new__(RblnECCPUScheduler)
    delegate._vllm_config = SimpleNamespace(ec_transfer_config=ec_config)
    delegate._is_producer = connector.is_producer
    delegate._is_consumer = connector.is_consumer
    delegate._dtype = torch.float32
    delegate._region = SimpleNamespace(num_blocks=capacity_blocks, block_size_bytes=4)
    delegate._cache = EmbeddingCache(capacity_blocks)
    delegate._pending_saves = {}
    connector.connector_scheduler = delegate
    connector.get_cache_capacity_error.side_effect = partial(
        RblnECCPUConnector.get_cache_capacity_error, connector
    )
    connector.can_allocate_request.side_effect = partial(
        RblnECCPUConnector.can_allocate_request, connector
    )
    connector.protect_cache_entries.side_effect = partial(
        RblnECCPUConnector.protect_cache_entries, connector
    )
    connector.ensure_cache_available.return_value = True
    connector.has_cache_item.return_value = True
    connector.take_unavailable_requests.return_value = set()
    connector.request_finished.return_value = (False, None)
    return connector


def _image_requests(*mm_hashes: str | None):
    """One request per entry: with that image, or text-only for None."""
    return create_requests(
        num_requests=len(mm_hashes),
        mm_hashes_list=[[h] if h else [] for h in mm_hashes],
        mm_positions=[
            [PlaceholderRange(offset=0, length=4)] if h else [] for h in mm_hashes
        ],
    )


def _scheduled(output):
    return [req.req_id for req in output.scheduled_new_reqs]


def test_an_encoder_only_instance_saves_each_image_and_stops_once_encoded():
    scheduler = create_scheduler(num_blocks=1, encoder_only=True)
    connector = scheduler.ec_connector = _ec_connector("ec_producer")
    announced = {"img": {"peer_host": "producer"}}
    connector.request_finished.return_value = (False, announced)
    (request,) = _image_requests("img")
    scheduler.add_request(request)

    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {request.request_id: request.num_tokens}
    connector.update_state_after_alloc.assert_called_once_with(request, 0)

    outputs = scheduler.update_from_output(
        output, make_empty_encoder_model_runner_output(output)
    )
    assert request.status == RequestStatus.FINISHED_STOPPED
    connector.request_finished.assert_called_once_with(request)
    assert [o.ec_transfer_params for o in outputs[0].outputs] == [announced]


def test_an_ec_consumer_admits_a_request_once_its_image_arrives():
    scheduler = create_scheduler()
    connector = scheduler.ec_connector = _ec_connector("ec_consumer")
    connector.ensure_cache_available.return_value = False
    pending, text_only = _image_requests("img", None)
    for request in (pending, text_only):
        scheduler.add_request(request)

    assert _scheduled(scheduler.schedule()) == [text_only.request_id]
    connector.update_state_after_alloc.assert_not_called()

    connector.ensure_cache_available.return_value = True
    assert _scheduled(scheduler.schedule()) == [pending.request_id]
    connector.update_state_after_alloc.assert_called_once_with(pending, 0)


def test_an_ec_consumer_polls_once_per_step_when_its_only_slot_fills(monkeypatch):
    scheduler = create_scheduler(max_num_seqs=1)
    connector = scheduler.ec_connector = _ec_connector("ec_consumer")
    delegate = connector.connector_scheduler
    transport = Mock()
    transport.poll.return_value = {}
    transport.poll_dead.return_value = []
    delegate._nixl_enabled = True
    delegate._first_in_batch = True
    delegate._transport = transport
    delegate._sessions = {}
    delegate._step_completed = set()
    delegate._pending_loads = {}
    monkeypatch.setattr(delegate, "_nixl_consumer_admit", lambda *_: False)
    connector.ensure_cache_available.side_effect = delegate.ensure_cache_available
    connector.build_connector_meta.side_effect = delegate.build_connector_meta

    pending, text_only = _image_requests("img", None)
    scheduler.add_request(pending)
    scheduler.add_request(text_only)

    output = scheduler.schedule()
    assert _scheduled(output) == [text_only.request_id]
    transport.poll.assert_called_once()
    scheduler.update_from_output(output, create_model_runner_output(output))

    transport.poll.reset_mock()
    connector.ensure_cache_available.reset_mock()
    output = scheduler.schedule()
    assert text_only.request_id in output.num_scheduled_tokens
    assert pending.status == RequestStatus.WAITING
    connector.ensure_cache_available.assert_not_called()
    transport.poll.assert_called_once()


def test_an_ec_consumer_fails_a_request_whose_image_it_cannot_get():
    scheduler = create_scheduler()
    connector = scheduler.ec_connector = _ec_connector("ec_consumer")
    connector.has_cache_item.return_value = False
    failed, text_only = _image_requests("img", None)
    for request in (failed, text_only):
        scheduler.add_request(request)

    output = scheduler.schedule()
    assert _scheduled(output) == [text_only.request_id]
    scheduler.update_from_output(output, create_model_runner_output(output))
    assert failed.status == RequestStatus.FINISHED_ERROR


def test_an_ec_consumer_reuses_an_image_the_worker_holds_until_it_is_freed():
    scheduler = create_scheduler()
    connector = scheduler.ec_connector = _ec_connector("ec_consumer")
    first, second, third = _image_requests("img", "img", "img")
    for request in (first, second):
        scheduler.add_request(request)
    assert _scheduled(scheduler.schedule()) == [first.request_id]

    # Shared memory evicted img, but the worker still holds the copy it loaded.
    connector.has_cache_item.return_value = False
    assert _scheduled(scheduler.schedule()) == [second.request_id]
    connector.ensure_cache_available.assert_called_with(
        second, 0, local_cache_hashes={"img"}
    )
    connector.update_state_after_cache_hit.assert_called_once_with(second, 0)

    for request in (first, second):
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().free_encoder_mm_hashes == ["img"]
    scheduler.add_request(third)
    output = scheduler.schedule()
    assert _scheduled(output) == []
    scheduler.update_from_output(output, create_model_runner_output(output))
    assert third.status == RequestStatus.FINISHED_ERROR


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_consumer"])
def test_ec_cache_queries_do_not_allocate_or_reject_requests(ec_role):
    connector = _ec_connector(ec_role, capacity_blocks=8)
    (request,) = create_requests(
        num_requests=1,
        mm_hashes_list=[["img"]],
        mm_positions=[[PlaceholderRange(offset=0, length=9)]],
    )
    request.ec_transfer_params = {"img": {"peer_host": "producer", "size_bytes": 36}}

    error = connector.get_cache_capacity_error(request)
    assert error is not None and "requires 36 bytes" in error.message
    assert not connector.can_allocate_request(request)
    assert request.status == RequestStatus.WAITING
    assert not connector.connector_scheduler._cache.has_held_entries()
    assert connector.connector_scheduler._cache.get("img") is None

    error = connector.get_cache_capacity_error(request, worker_cache_hashes={"img"})
    assert (error is None) == (ec_role == "ec_consumer")


def test_ec_producer_admission_combines_free_and_evictable_blocks():
    connector = _ec_connector("ec_producer", capacity_blocks=5)
    cache = connector.connector_scheduler._cache
    cache.alloc("old", 3, (3, 1))
    cache.alloc("writing", 1, (1, 1))
    (request,) = _image_requests("img")

    assert not connector.can_allocate_request(request)

    cache.mark_ready("old")
    assert connector.can_allocate_request(request)

    cache.pin("old")
    assert not connector.can_allocate_request(request)

    cache.unpin("old")
    assert connector.can_allocate_request(request)
    assert cache.get("old") is not None
    assert cache.get("img") is None


@pytest.mark.parametrize("ec_role", ["ec_producer", "ec_consumer"])
@pytest.mark.parametrize("lengths", [[9], [5, 4]], ids=["one-item", "whole-request"])
def test_ec_capacity_errors_explain_how_to_increase_ec_cpu_bytes(
    ec_role, lengths, caplog, monkeypatch
):
    scheduler = create_scheduler(encoder_only=ec_role == "ec_producer")
    connector = scheduler.ec_connector = _ec_connector(ec_role, capacity_blocks=8)
    transfer_pending = Mock(return_value=False)
    monkeypatch.setattr(scheduler, "_ec_transfer_pending", transfer_pending)
    hashes = [f"img-{i}" for i in range(len(lengths))]
    positions = []
    offset = 0
    for length in lengths:
        positions.append(PlaceholderRange(offset=offset, length=length))
        offset += length
    failed, text_only = create_requests(
        num_requests=2,
        num_tokens=12,
        mm_hashes_list=[hashes, []],
        mm_positions=[positions, []],
    )
    failed.ec_transfer_params = {
        h: {"peer_host": "producer", "size_bytes": length * 4}
        for h, length in zip(hashes, lengths, strict=True)
    }
    for request in (failed, text_only):
        scheduler.add_request(request)

    step = scheduler.schedule()
    assert _scheduled(step) == [text_only.request_id]
    outputs = scheduler.update_from_output(step, create_model_runner_output(step))
    error = next(
        output.error
        for output in outputs[0].outputs
        if output.request_id == failed.request_id
    )
    assert failed.status == RequestStatus.FINISHED_ERROR
    assert error is not None and not error.retryable
    assert "requires 36 bytes" in error.message
    assert "ec_cpu_bytes=32" in error.message
    assert "Increase ec_cpu_bytes" in error.message
    assert "at least 36 bytes" in error.message
    assert error.message in caplog.text
    transfer_pending.assert_called_once_with(text_only, 0)
    connector.update_state_after_alloc.assert_not_called()
    assert not connector.connector_scheduler._cache.has_held_entries()


@pytest.mark.parametrize(
    "normal_client_index", [7, 0], ids=["same-client", "two-clients"]
)
@pytest.mark.parametrize("include_finished_set", [False, True])
@pytest.mark.parametrize(
    "capacity_exceeded", [True, False], ids=["capacity", "missing"]
)
def test_ec_rejection_merges_with_normal_scheduler_output(
    normal_client_index, include_finished_set, capacity_exceeded
):
    scheduler = create_scheduler(include_finished_set=include_finished_set)
    connector = scheduler.ec_connector = _ec_connector("ec_consumer", capacity_blocks=8)
    connector.has_cache_item.return_value = False
    length = 9 if capacity_exceeded else 4
    rejected, normal = create_requests(
        num_requests=2,
        mm_hashes_list=[["img"], []],
        mm_positions=[[PlaceholderRange(offset=0, length=length)], []],
    )
    rejected.client_index = 7
    normal.client_index = normal_client_index
    rejected.ec_transfer_params = {
        "img": {"peer_host": "producer", "size_bytes": length * 4}
    }
    for request in (rejected, normal):
        scheduler.add_request(request)
    step = scheduler.schedule()
    assert _scheduled(step) == [normal.request_id]
    assert not scheduler.encoder_cache_mismatch_reqs
    assert not scheduler.grammar_compile_error_reqs
    # A connector failure drained in the same step must not emit a second error.
    connector.take_unavailable_requests.return_value = {rejected.request_id}

    outputs = scheduler.update_from_output(step, create_model_runner_output(step))

    connector.take_unavailable_requests.assert_called_once_with()
    assert rejected.status == RequestStatus.FINISHED_ERROR
    assert rejected.request_id not in scheduler.requests
    output_clients = sorted(
        (client, output.request_id)
        for client, batch in outputs.items()
        for output in batch.outputs
    )
    assert output_clients == sorted(
        [
            (normal.client_index, normal.request_id),
            (rejected.client_index, rejected.request_id),
        ]
    )
    normal_output = next(
        output
        for output in outputs[normal.client_index].outputs
        if output.request_id == normal.request_id
    )
    assert normal_output.new_token_ids == [0]
    assert normal_output.finish_reason is None
    rejected_batch = outputs[rejected.client_index]
    expected_finished = {rejected.request_id} if include_finished_set else None
    assert rejected_batch.finished_requests == expected_finished
    output = next(
        output
        for output in rejected_batch.outputs
        if output.request_id == rejected.request_id
    )
    assert output.new_token_ids == []
    assert output.finish_reason == rejected.get_finished_reason()
    assert output.error is not None
    if capacity_exceeded:
        assert "Increase ec_cpu_bytes" in output.error.message
    else:
        assert output.error.retryable
        assert "EC connector could not supply" in output.error.message
        assert "consumer has no local encoder" in output.error.message


def test_an_ec_producer_waits_for_space_without_partially_allocating_a_request(
    monkeypatch,
):
    scheduler = create_scheduler(encoder_only=True)
    connector = scheduler.ec_connector = _ec_connector("ec_producer", capacity_blocks=8)
    transfer_pending = Mock(return_value=False)
    monkeypatch.setattr(scheduler, "_ec_transfer_pending", transfer_pending)
    delegate = connector.connector_scheduler
    connector.update_state_after_alloc.side_effect = delegate.update_state_after_alloc
    delegate._cache.alloc("busy", 4, (4, 1))
    (request,) = create_requests(
        num_requests=1,
        mm_hashes_list=[["a", "b"]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=3), PlaceholderRange(offset=3, length=3)]
        ],
    )
    scheduler.add_request(request)

    assert _scheduled(scheduler.schedule()) == []
    transfer_pending.assert_not_called()
    connector.update_state_after_alloc.assert_not_called()
    assert delegate._cache.get("a") is None
    assert delegate._cache.get("b") is None

    delegate._cache.mark_ready("busy")
    assert _scheduled(scheduler.schedule()) == [request.request_id]
    transfer_pending.assert_called_once_with(request, 0)
    assert set(delegate._pending_saves) == {"a", "b"}


def test_an_ec_producer_keeps_requested_cache_hits_while_allocating_new_outputs():
    scheduler = create_scheduler(encoder_only=True)
    connector = scheduler.ec_connector = _ec_connector("ec_producer", capacity_blocks=8)
    delegate = connector.connector_scheduler
    connector.update_state_after_alloc.side_effect = delegate.update_state_after_alloc
    for mm_hash in ("a", "old"):
        delegate._cache.alloc(mm_hash, 3, (3, 1))
        delegate._cache.mark_ready(mm_hash)
    (request,) = create_requests(
        num_requests=1,
        mm_hashes_list=[["a", "b"]],
        mm_positions=[
            [PlaceholderRange(offset=0, length=3), PlaceholderRange(offset=3, length=4)]
        ],
    )
    scheduler.add_request(request)

    assert _scheduled(scheduler.schedule()) == [request.request_id]
    assert delegate._cache.get("a") is not None
    assert delegate._cache.get("b") is not None
    assert delegate._cache.get("old") is None
    assert delegate._cache.get("a").evictable


def test_get_num_unfinished_requests():
    scheduler = create_scheduler()
    requests = create_requests(num_requests=10)
    for request in requests:
        scheduler.add_request(request)

    for i, request in enumerate(requests):
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_STOPPED)
        assert scheduler.get_num_unfinished_requests() == len(requests) - i - 1


@pytest.mark.parametrize("active_cap", [1, 2, None])
def test_active_request_limit_preserves_capacity_and_admits_waiting_requests(
    active_cap,
):
    scheduler = create_scheduler(
        max_num_seqs=4, max_num_active_seqs=active_cap, num_blocks=32
    )
    requests = create_requests(num_requests=5, max_tokens=2)
    for request in requests:
        scheduler.add_request(request)

    expected_cap = active_cap if active_cap is not None else 4
    peak = 0
    for _ in range(20):
        if not scheduler.get_num_unfinished_requests():
            break
        output = scheduler.schedule()
        active = len(scheduler.running)
        assert active <= expected_cap
        peak = max(peak, active)
        scheduler.update_from_output(output, create_model_runner_output(output))

    assert peak == expected_cap
    assert all(request.is_finished() for request in requests)
    assert scheduler.max_num_running_reqs == 4
    assert not scheduler._cache_slot_ids


def test_schedule_single_seq():
    """Test scheduling.
    Only one case: no prompt logprobs
    """
    scheduler = create_scheduler(max_num_seqs=1)
    requests = create_requests(num_requests=8, num_tokens=16)

    # Add requests to the waiting queue
    for request in requests:
        scheduler.add_request(request)

    # Test initial scheduling
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 1
    assert output.scheduled_cached_reqs.num_reqs == 0
    assert len(output.finished_req_ids) == 0

    # Verify all tokens in the request are scheduled.
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == len(requests) - 1
    assert len(scheduler.running) == 1
    assert requests[0] == scheduler.running[0]


def test_schedule_multi_seq():
    """Test scheduling.
    Only one case: no prompt logprobs
    """
    scheduler = create_scheduler(max_num_seqs=2)
    requests = create_requests(num_requests=2)

    # Add requests to the waiting queue
    for request in requests:
        scheduler.add_request(request)

    # Test initial scheduling
    for _ in range(scheduler.max_num_running_reqs):
        output = scheduler.schedule()
        assert len(output.scheduled_new_reqs) == 1
        assert output.scheduled_cached_reqs.num_reqs == 0
        assert len(output.finished_req_ids) == 0

    # Verify all tokens in the request are scheduled.
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == len(requests) - scheduler.max_num_running_reqs
    assert len(scheduler.running) == scheduler.max_num_running_reqs

    for i, running_request in enumerate(scheduler.running):
        assert requests[i] == running_request


@pytest.mark.parametrize(
    "max_num_seqs, block_size, max_model_len, "
    "num_blocks, num_tokens_per_batch, "
    "exp_new_req0_blocks, exp_cached0_new, "
    "exp_new_req1_blocks, exp_cached1_new, ",
    [
        # Scenario (block_size=16, 32-token prompt -> 2 full prefill blocks +
        # 1 block on the first decode; block 0 is the null block so ids start
        # at 1; prefix caching off -> blocks stay unhashed):
        #   req0 prefill -> [1, 2], decode -> [3]; req0 finishes and frees
        #   [1, 2, 3]. vLLM 0.24 returns freed *unhashed* blocks to the HEAD of
        #   the free queue in reverse-free order (prepend_n([3, 2, 1])), so they
        #   are reused FIRST -> req1 prefill pops [3, 2], decode pops [1].
        #   (<=0.22 appended freed blocks to the tail -> reused last, so this
        #    case gave [4, 5]/[6].)
        pytest.param(2, 16, 64, 7, 32, [1, 2], [3], [3, 2], [1], id="kv16-len32-blk7"),
        # Same request sequence with a tighter pool (4 usable blocks). Because
        # 0.24 reuses freed blocks first, the outcome no longer depends on pool
        # size and matches blk7. (<=0.22 gave [4, 3]/[2] here.)
        pytest.param(3, 16, 64, 5, 32, [1, 2], [3], [3, 2], [1], id="kv16-len32-blk5"),
    ],
)
def test_schedule_alloc_block_policy(
    max_num_seqs: int,
    block_size: int,
    max_model_len: int,
    num_blocks: int,
    num_tokens_per_batch: int,
    exp_new_req0_blocks: list[int],
    exp_cached0_new: list[int],
    exp_new_req1_blocks: list[int],
    exp_cached1_new: list[int],
):
    scheduler = create_scheduler(
        max_num_seqs=max_num_seqs,
        block_size=block_size,
        max_model_len=max_model_len,
        num_blocks=num_blocks,
    )
    requests = create_requests(
        num_requests=max_num_seqs,
        num_tokens=num_tokens_per_batch,
        block_size=block_size,
    )

    # [Prefill] Schedule the first request.
    scheduler.add_request(requests[0])
    scheduler_output0 = scheduler.schedule()
    assert scheduler_output0.scheduled_new_reqs[0].block_ids[0] == exp_new_req0_blocks

    # Model output of the first request.
    model_runner_output = create_model_runner_output(scheduler_output0)
    # first request status update
    scheduler.update_from_output(scheduler_output0, model_runner_output)

    # [Decode] Schedule again the first request.
    scheduler_output1 = scheduler.schedule()
    scheduled_cached_reqs = scheduler_output1.scheduled_cached_reqs
    assert scheduled_cached_reqs.new_block_ids[0][0] == exp_cached0_new

    # finish the first request
    scheduler.finish_requests(requests[0].request_id, RequestStatus.FINISHED_STOPPED)

    # [Prefill] Schedule the second request.
    scheduler.add_request(requests[1])
    scheduler_output2 = scheduler.schedule()
    assert scheduler_output2.scheduled_new_reqs[0].block_ids[0] == exp_new_req1_blocks

    # Model output of the second request.
    model_runner_output = create_model_runner_output(scheduler_output2)
    # second request status update
    scheduler.update_from_output(scheduler_output2, model_runner_output)

    # [Decode] Schedule again the first request.
    scheduler_output3 = scheduler.schedule()
    scheduled_cached_reqs = scheduler_output3.scheduled_cached_reqs
    assert scheduled_cached_reqs.new_block_ids[0][0] == exp_cached1_new


def test_cache_slot_id_lifecycle():
    """One cache slot id from admission through reuse by another request.

    Three ids exist and only two are ever in use at once, so when the middle
    request finishes, the next admission chooses between the id it just
    released and an id never handed out: the lowest wins. Each decode step in
    between carries the id every scheduled request was admitted with.
    """
    scheduler = create_scheduler(max_num_seqs=3)
    requests = create_requests(num_requests=3, num_tokens=16)

    # Admit two requests, one prefill per step; id 2 is never handed out.
    scheduler.add_request(requests[0])
    scheduler.add_request(requests[1])
    for expected in ({"0": 0}, {"1": 1}):
        output = scheduler.schedule()
        assert output.cache_slot_id_dict == expected
        scheduler.update_from_output(output, create_model_runner_output(output))

    output = scheduler.schedule()
    assert output.cache_slot_id_dict == {"0": 0, "1": 1}
    scheduler.update_from_output(output, create_model_runner_output(output))

    # Finishing releases id 1, leaving it and the never-used id 2 free.
    scheduler.finish_requests(requests[1].request_id, RequestStatus.FINISHED_STOPPED)
    scheduler.add_request(requests[2])
    output = scheduler.schedule()
    assert output.cache_slot_id_dict == {"2": 1}
    scheduler.update_from_output(output, create_model_runner_output(output))

    # The request that never finished still holds the id it started with.
    output = scheduler.schedule()
    assert output.cache_slot_id_dict == {"0": 0, "2": 1}


def test_cache_slot_id_freed_on_preemption():
    """A preempted request releases its cache slot id immediately and is
    re-admitted with a freshly allocated one."""
    # 32-token prompts fill 2 blocks each; num_blocks=6 leaves 5 usable blocks
    # (block 0 is the null block), so the first decode step preempts request 1:
    # request 0 takes the fifth block and request 1 finds the pool empty.
    scheduler = create_scheduler(
        max_num_seqs=2,
        max_num_batched_tokens=64,
        num_blocks=6,
    )
    requests = create_requests(num_requests=2, num_tokens=32)

    for request in requests:
        scheduler.add_request(request)
    for _ in range(2):
        output = scheduler.schedule()
        scheduler.update_from_output(output, create_model_runner_output(output))

    output = scheduler.schedule()
    assert output.preempted_req_ids == {"1"}
    assert output.cache_slot_id_dict == {"0": 0}
    assert scheduler._cache_slot_ids == {"0": 0}
    scheduler.update_from_output(output, create_model_runner_output(output))

    # Once request 0 finishes, the preempted request resumes from prefill with
    # the lowest free id, not its old one.
    scheduler.finish_requests(requests[0].request_id, RequestStatus.FINISHED_STOPPED)
    output = scheduler.schedule()
    assert output.cache_slot_id_dict == {"1": 0}


def test_full_prompt_is_scheduled_with_a_smaller_prefill_graph(monkeypatch):
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = create_scheduler(
        max_model_len=8192,
        max_num_batched_tokens=8192,
        block_size=128,
        outer_block_size=128,
        num_blocks=128,
    )
    request = create_requests(num_requests=1, num_tokens=4096)[0]
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert scheduler.vllm_config.additional_config.prefill_chunk_size == [128]
    assert output.num_scheduled_tokens[request.request_id] == 4096


@pytest.mark.parametrize(
    "arch", ["Gemma3ForConditionalGeneration", "Gemma4ForConditionalGeneration"]
)
def test_scheduler_passes_compiled_chunks_to_gemma_cache_manager(arch):
    scheduler = create_scheduler(
        max_model_len=1024,
        max_num_batched_tokens=1024,
        block_size=128,
        outer_block_size=1024,
        num_blocks=32,
    )
    cfg = scheduler.vllm_config
    cfg.model_config.hf_config.architectures = [arch]
    cfg.additional_config.image_prefill_chunk_size = [512, 256]
    scheduler = type(scheduler)(
        vllm_config=cfg,
        kv_cache_config=scheduler.kv_cache_config,
        structured_output_manager=scheduler.structured_output_manager,
        block_size=scheduler.block_size,
    )
    manager = scheduler.kv_cache_manager
    assert scheduler.max_num_scheduled_tokens == 1024
    assert manager.prefill_chunk_size == 128
    assert manager.image_prefill_chunk_size == [512, 256]
