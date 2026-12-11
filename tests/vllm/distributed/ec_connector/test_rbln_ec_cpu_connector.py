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

import uuid
from types import SimpleNamespace
from unittest.mock import Mock, call

import msgspec
import pytest
import torch
import vllm.distributed.ec_transfer.ec_connector.cpu.worker as cpu_worker
from vllm.config import ECTransferConfig
from vllm.config.ec_manager_config import EncoderCacheManagerConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    XferAck,
    XferReq,
    XferStatus,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.outputs import ECConnectorOutput

from tests.vllm.v1.core.utils import (
    advance_to_decode,
    create_rbln_scheduler,
    image_at,
    make_model_runner_output,
    make_request,
)
from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
    RblnECCPUConnector,
    RblnECCPUWorker,
)

HIDDEN = 4


@pytest.fixture
def instance_id():
    return uuid.uuid4().hex


@pytest.fixture
def connect(monkeypatch, instance_id):
    """Build connectors that share one region, and clean it up."""
    connectors = []

    def build(*, ec_role, tp_rank=0, role=ECConnectorRole.WORKER):
        monkeypatch.setattr(
            cpu_worker, "get_tensor_model_parallel_rank", lambda: tp_rank
        )
        monkeypatch.setattr(
            cpu_worker, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0)
        )
        ec_config = ECTransferConfig(
            ec_connector="RblnECCPUConnector",
            ec_role=ec_role,
            ec_connector_extra_config={"ec_cpu_bytes": 8 * HIDDEN * 2},
        )
        # What a producer records at startup, and what a consumer never reads.
        ec_config.mm_encoder_output_widths = {"image": HIDDEN}
        vllm_config = SimpleNamespace(
            instance_id=instance_id,
            use_v2_model_runner=False,
            parallel_config=SimpleNamespace(
                data_parallel_index=0,
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
                distributed_executor_backend="uni",
            ),
            model_config=SimpleNamespace(
                model="ec-test-model",
                dtype=torch.bfloat16,
                hf_config=SimpleNamespace(),
                get_inputs_embeds_size=lambda: HIDDEN,
            ),
            ec_transfer_config=ec_config,
        )
        connector = RblnECCPUConnector(vllm_config, role)
        connectors.append(connector)
        return connector

    yield build
    for connector in connectors:
        connector.shutdown()


@pytest.fixture
def ec_consumer(connect, monkeypatch):
    import vllm.distributed.ec_transfer.ec_connector.cpu.control.zmq as control
    import vllm.distributed.ec_transfer.ec_connector.cpu.data.nixl as data
    import vllm.distributed.nixl_utils as nixl

    transport = Mock()
    transport.poll.return_value = {}
    transport.poll_dead.return_value = []
    transport.connect.side_effect = RuntimeError("producer unavailable")
    monkeypatch.setattr(nixl, "NixlWrapper", object())
    monkeypatch.setattr(nixl, "nixl_agent_config", object())
    monkeypatch.setattr(data, "NixlDataTransport", lambda **kwargs: Mock())
    monkeypatch.setattr(control, "ZmqClientTransport", lambda: transport)
    connector = connect(ec_role="ec_consumer", role=ECConnectorRole.SCHEDULER)
    monkeypatch.setattr(
        ECConnectorFactory, "create_connector", lambda config, role: connector
    )
    scheduler = create_rbln_scheduler(
        max_num_seqs=4,
        max_num_batched_tokens=8,
        max_model_len=64,
        ec_transfer_config=ECTransferConfig(
            ec_connector="RblnECCPUConnector", ec_role="ec_consumer"
        ),
    )
    scheduler.max_num_encoder_input_tokens = 16
    scheduler.encoder_cache_manager = type(scheduler.encoder_cache_manager)(
        cache_size=8
    )
    return scheduler, transport


def _remote_request(features):
    for feature in features:
        feature.data = None
    request = make_request("remote", list(range(24)), 16, mm_features=features)
    request.ec_transfer_params = {
        feature.identifier: {
            "peer_host": feature.identifier,
            "peer_port": 1234,
            "size_bytes": feature.mm_position.length * HIDDEN * 2,
            "shape": [feature.mm_position.length, HIDDEN],
        }
        for feature in features
    }
    return request


@pytest.fixture(params=[False, True], ids=["sync", "async"])
def ec_producer_scheduler(connect, request):
    connector = connect(ec_role="ec_both", role=ECConnectorRole.SCHEDULER)
    scheduler = create_rbln_scheduler(
        max_num_seqs=4,
        max_num_batched_tokens=8,
        max_model_len=64,
        async_scheduling=request.param,
    )
    scheduler.ec_connector = connector
    scheduler.max_num_encoder_input_tokens = 16
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=16)
    return scheduler


def _step(connector, metadata, run):
    connector.bind_connector_metadata(metadata)
    run()
    connector.get_finished(set())
    reported = connector.build_connector_worker_meta()
    connector.clear_connector_metadata()
    return reported


def test_the_rbln_runner_gets_the_host_copy_worker(connect):
    assert isinstance(connect(ec_role="ec_producer").connector_worker, RblnECCPUWorker)


@pytest.mark.parametrize(
    ("ec_role", "nixl"),
    [("ec_producer", True), ("ec_consumer", True), ("ec_both", False)],
)
def test_nixl_without_ec_enable_nixl(connect, monkeypatch, ec_role, nixl):
    setups = []
    monkeypatch.setattr(
        ECCPUScheduler, "_setup_nixl", lambda self, cfg: setups.append(cfg)
    )

    connect(ec_role=ec_role, role=ECConnectorRole.SCHEDULER)

    assert len(setups) == int(nixl)


def test_a_saved_output_loads_back_as_is(connect):
    producer, consumer = connect(ec_role="ec_producer"), connect(ec_role="ec_consumer")
    embeds = torch.arange(3 * HIDDEN, dtype=torch.bfloat16).reshape(3, HIDDEN)
    block_ids = [5, 2, 3]
    encoder_cache: dict[str, torch.Tensor] = {}

    saved = _step(
        producer,
        ECCPUConnectorMetadata(saves={"img": block_ids}),
        lambda: producer.save_caches({"img": embeds}, "img"),
    )
    loaded = _step(
        consumer,
        ECCPUConnectorMetadata(loads={"img": (9, block_ids, (3, HIDDEN))}),
        lambda: consumer.start_load_caches(encoder_cache),
    )

    assert torch.equal(encoder_cache["img"], embeds)
    assert saved == ECCPUWorkerMetadata(completed_saves=["img"])
    assert loaded == ECCPUWorkerMetadata(completed_loads=[9])
    assert producer.build_connector_worker_meta() is None


def test_only_tp_rank_0_saves(connect):
    producer = connect(ec_role="ec_producer", tp_rank=1)
    embeds = torch.ones(1, HIDDEN, dtype=torch.bfloat16)

    saved = _step(
        producer,
        ECCPUConnectorMetadata(saves={"img": [0]}),
        lambda: producer.save_caches({"img": embeds}, "img"),
    )

    assert saved is None
    assert not producer.connector_worker._region.blocks.any()


def test_a_cached_output_is_saved_at_step_entry(connect):
    producer, consumer = connect(ec_role="ec_producer"), connect(ec_role="ec_consumer")
    embeds = torch.arange(3 * HIDDEN, dtype=torch.bfloat16).reshape(3, HIDDEN)
    saved = _step(
        producer,
        ECCPUConnectorMetadata(saves={"img": [0, 1, 2], "new": [3]}),
        lambda: producer.start_save_caches(encoder_cache={"img": embeds}),
    )
    cache: dict[str, torch.Tensor] = {}
    _step(
        consumer,
        ECCPUConnectorMetadata(loads={"img": (1, [0, 1, 2], (3, HIDDEN))}),
        lambda: consumer.start_load_caches(cache),
    )

    assert torch.equal(cache["img"], embeds)
    assert saved == ECCPUWorkerMetadata(completed_saves=["img"])


def test_a_runner_hit_is_republished_after_shared_memory_eviction(connect):
    connector = connect(ec_role="ec_both", role=ECConnectorRole.SCHEDULER)
    producer, consumer = connect(ec_role="ec_both"), connect(ec_role="ec_consumer")
    request = make_request("repeat", list(range(8)), 16, mm_features=[image_at(0, 3)])
    replacement = make_request(
        "replacement", list(range(8)), 16, mm_features=[image_at(0, 8)]
    )
    replacement.mm_features[0].identifier = "replacement"
    mm_hash = request.mm_features[0].identifier
    embeds = torch.arange(3 * HIDDEN, dtype=torch.bfloat16).reshape(3, HIDDEN)
    runner_cache = {mm_hash: embeds}

    for req, tensor in (
        (request, embeds),
        (replacement, torch.full((8, HIDDEN), 7, dtype=torch.bfloat16)),
    ):
        key = req.mm_features[0].identifier
        connector.update_state_after_alloc(req, 0)
        metadata = connector.build_connector_meta(None)
        reported = _step(
            producer,
            metadata,
            lambda key=key, tensor=tensor: producer.save_caches({key: tensor}, key),
        )
        connector.update_connector_output(
            ECConnectorOutput(ec_connector_worker_meta=reported)
        )
    assert connector.connector_scheduler._cache.get(mm_hash) is None

    scheduler = create_rbln_scheduler(
        max_num_seqs=4, max_num_batched_tokens=8, max_model_len=64
    )
    scheduler.ec_connector = connector
    scheduler.max_num_encoder_input_tokens = 16
    scheduler.encoder_cache_manager = EncoderCacheManager(cache_size=16)
    scheduler.encoder_cache_manager.allocate(request, 0)
    scheduler.encoder_cache_manager.free(request)
    scheduler.add_request(request)
    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {request.request_id: 8}
    assert output.scheduled_encoder_inputs == {}
    metadata = output.ec_connector_metadata
    assert mm_hash in metadata.saves
    assert metadata.loads == {}
    connector.update_state_after_cache_hit(request, 0)
    assert connector.build_connector_meta(None).saves == {}
    reported = _step(
        producer,
        metadata,
        lambda: producer.start_save_caches(encoder_cache=runner_cache),
    )
    connector.update_connector_output(
        ECConnectorOutput(ec_connector_worker_meta=reported)
    )
    assert connector.connector_scheduler._cache.get(mm_hash).ready
    connector.update_state_after_cache_hit(request, 0)
    repeated = connector.build_connector_meta(None)
    assert repeated.saves == {}
    assert repeated.loads == {}

    cache: dict[str, torch.Tensor] = {}
    _step(
        consumer,
        ECCPUConnectorMetadata(
            loads={mm_hash: (1, metadata.saves[mm_hash], (3, HIDDEN))}
        ),
        lambda: consumer.start_load_caches(cache),
    )
    assert torch.equal(cache[mm_hash], embeds)


@pytest.mark.parametrize("running", [False, True])
def test_consumer_reuses_runner_hit_without_contacting_producer(ec_consumer, running):
    scheduler, transport = ec_consumer
    request = _remote_request([image_at(8, 3)])
    params = request.ec_transfer_params
    request.ec_transfer_params = None
    scheduler.add_request(request)
    if running:
        first = scheduler.schedule()
        scheduler.update_from_output(first, make_model_runner_output(first))
    request.ec_transfer_params = params
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    manager.free(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {request.request_id: 8}
    assert output.scheduled_encoder_inputs == {}
    assert transport.connect.call_count == 0
    if not running:
        assert (
            request.request_id not in manager.cached[request.mm_features[0].identifier]
        )


def test_ec_capacity_rejection_merges_with_normal_output(ec_producer_scheduler):
    scheduler = ec_producer_scheduler
    too_large = make_request("large", list(range(16)), 16, mm_features=[image_at(0, 9)])
    text = make_request("text", list(range(8)), 16)
    scheduler.add_request(too_large)
    scheduler.add_request(text)

    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {text.request_id: 8}
    assert not step.ec_connector_metadata.saves
    result = scheduler.update_from_output(step, make_model_runner_output(step, 7))

    outputs = result[0].outputs
    assert len(outputs) == 2
    by_id = {output.request_id: output for output in outputs}
    assert by_id[text.request_id].new_token_ids == [7]
    assert by_id[too_large.request_id].error is not None
    assert "Increase ec_cpu_bytes" in by_id[too_large.request_id].error.message


def test_ec_producer_waits_for_space_before_reserving_saves(ec_producer_scheduler):
    scheduler = ec_producer_scheduler
    cache = scheduler.ec_connector.connector_scheduler._cache
    cache.alloc("in-flight", 4, (4, HIDDEN))
    request = make_request(
        "images", list(range(8)), 16, mm_features=[image_at(0, 2), image_at(2, 3)]
    )
    scheduler.add_request(request)

    blocked = scheduler.schedule()
    assert not blocked.num_scheduled_tokens
    assert not blocked.ec_connector_metadata.saves
    cache.mark_ready("in-flight")

    admitted = scheduler.schedule()
    assert admitted.num_scheduled_tokens == {request.request_id: 8}
    assert set(admitted.ec_connector_metadata.saves) == {
        feature.identifier for feature in request.mm_features
    }


def test_ec_producer_protects_a_requested_hit_during_allocation(ec_producer_scheduler):
    scheduler = ec_producer_scheduler
    cache = scheduler.ec_connector.connector_scheduler._cache
    new_image, hit = image_at(0, 3), image_at(3, 4)
    cache.alloc(hit.identifier, 4, (4, HIDDEN))
    cache.mark_ready(hit.identifier)
    cache.alloc("unrelated", 3, (3, HIDDEN))
    cache.mark_ready("unrelated")
    request = make_request("images", list(range(8)), 16, mm_features=[new_image, hit])
    scheduler.add_request(request)

    step = scheduler.schedule()

    assert step.scheduled_encoder_inputs == {request.request_id: [0]}
    assert set(step.ec_connector_metadata.saves) == {new_image.identifier}
    assert cache.get(hit.identifier).ready
    assert cache.get("unrelated") is None


def test_ec_consumer_reports_when_it_cannot_encode_locally(ec_consumer):
    scheduler, _ = ec_consumer
    request = make_request("missing", list(range(8)), 16, mm_features=[image_at(0, 2)])
    text = make_request("text", list(range(8)), 16)
    scheduler.add_request(request)
    scheduler.add_request(text)

    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {text.request_id: 8}
    result = scheduler.update_from_output(step, make_model_runner_output(step, 7))

    normal, output = result[0].outputs
    assert normal.request_id == text.request_id
    assert normal.new_token_ids == [7]
    assert output.request_id == request.request_id
    assert output.error is not None and output.error.retryable
    assert "consumer has no local encoder" in output.error.message


def test_consumer_polls_when_text_decode_fills_the_batch(ec_consumer):
    scheduler, transport = ec_consumer
    scheduler.max_num_active_reqs = 1
    text = make_request("text", list(range(8)), 16)
    advance_to_decode(scheduler, text)

    remote = _remote_request([image_at(0, 2)])
    scheduler.add_request(remote)
    transport.poll.reset_mock()

    decode = scheduler.schedule()

    assert decode.num_scheduled_tokens == {text.request_id: 1}
    assert list(scheduler.waiting) == [remote]
    transport.connect.assert_not_called()
    transport.poll.assert_called_once_with()


def test_consumer_reads_only_after_a_fresh_grant_on_retry(ec_consumer):
    scheduler, transport = ec_consumer
    transport.connect.side_effect = None
    connector = scheduler.ec_connector
    delegate = connector.connector_scheduler
    delegate._data.check_xfer_state.return_value = "PROC"
    request = _remote_request([image_at(0, 2)])
    mm_hash = request.mm_features[0].identifier
    addr = (mm_hash, 1234)
    decoder = msgspec.msgpack.Decoder(XferReq)
    send = transport.connect.return_value.send

    def grant(session_id, block_indices):
        return msgspec.msgpack.encode(
            XferAck(
                mm_hash,
                XferStatus.OK,
                session_id=session_id,
                src_block_indices=block_indices,
            )
        )

    assert not connector.ensure_cache_available(request, 0)
    first = decoder.decode(send.call_args.args[0])
    session = delegate._sessions[addr]
    session._xfers[mm_hash].deadline = 0
    stale_ack = grant(first.session_id, [0, 1])
    connector.build_connector_meta(None)
    transport.poll.return_value = {addr: [stale_ack]}

    assert not connector.ensure_cache_available(request, 0)
    delegate._data.post_read.assert_not_called()
    assert send.call_count == 2
    second = decoder.decode(send.call_args.args[0])
    assert second.session_id != first.session_id

    def slow_peer_registration(*_):
        session._xfers[mm_hash].deadline = 0
        return "producer"

    delegate._data.add_remote_peer.side_effect = slow_peer_registration
    connector.build_connector_meta(None)
    second_ack = grant(second.session_id, [2, 3])
    transport.poll.return_value = {addr: [stale_ack, second_ack]}

    assert not connector.ensure_cache_available(request, 0)
    delegate._data.post_read.assert_not_called()
    assert send.call_count == 3
    third = decoder.decode(send.call_args.args[0])
    assert third.session_id not in (first.session_id, second.session_id)
    connector.build_connector_meta(None)
    transport.poll.return_value = {addr: [second_ack, grant(third.session_id, [4, 5])]}

    assert not connector.ensure_cache_available(request, 0)
    delegate._data.post_read.assert_called_once()
    assert delegate._data.post_read.call_args.args[2] == [4, 5]
    assert delegate._data.post_read.call_args.kwargs["notif_msg"] == (
        f"{third.session_id}:{mm_hash}".encode()
    )


def test_consumer_still_fetches_uncached_inputs_in_a_mixed_request(ec_consumer):
    scheduler, transport = ec_consumer
    request = _remote_request([image_at(0, 2), image_at(2, 2)])
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    manager.free(request)

    assert scheduler._ec_transfer_pending(request, 0)
    assert transport.connect.call_args_list == [call(("image@2", 1234))]
    assert scheduler.ec_connector.take_unavailable_requests() == {request.request_id}


def test_consumer_preserves_explicit_manager_and_uses_connector_admission(ec_consumer):
    original, transport = ec_consumer
    scheduler = create_rbln_scheduler(
        ec_transfer_config=original.vllm_config.ec_transfer_config,
        ec_manager_config=EncoderCacheManagerConfig(
            encoder_cache_manager_cls=(
                "vllm.v1.core.encoder_cache_manager.EncoderCacheManager"
            )
        ),
    )
    assert type(scheduler.encoder_cache_manager) is EncoderCacheManager
    scheduler.encoder_cache_manager = type(scheduler.encoder_cache_manager)(
        cache_size=8
    )
    request = _remote_request([image_at(0, 3)])
    scheduler.encoder_cache_manager.allocate(request, 0)
    scheduler.encoder_cache_manager.free(request)

    assert scheduler._ec_transfer_pending(request, 0)
    assert transport.connect.call_count == 1


def test_consumer_refetches_a_runner_hit_evicted_before_readmission(ec_consumer):
    scheduler, transport = ec_consumer
    request = _remote_request([image_at(0, 3)])
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    manager.free(request)
    assert not scheduler._ec_transfer_pending(request, 0)
    assert transport.connect.call_count == 0

    replacement = make_request(
        "replacement", list(range(24)), 16, mm_features=[image_at(8, 8)]
    )
    assert manager.can_allocate(replacement, 0, 16, 0)
    manager.allocate(replacement, 0)
    assert scheduler._ec_transfer_pending(request, 0)
    assert transport.connect.call_count == 1


def test_consumer_rechecks_embedding_count_before_reusing_a_runner_hit(ec_consumer):
    scheduler, transport = ec_consumer
    request = _remote_request([image_at(0, 3)])
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    manager.free(request)
    assert not scheduler._ec_transfer_pending(request, 0)
    assert transport.connect.call_count == 0

    request = _remote_request([image_at(0, 4)])
    assert scheduler._ec_transfer_pending(request, 0)
    assert transport.connect.call_count == 1


def test_consumer_defers_a_runner_hit_evicted_during_scheduling(ec_consumer):
    scheduler, transport = ec_consumer
    request = _remote_request([image_at(0, 2), image_at(2, 2)])
    other = make_request("other", list(range(8)), 16, mm_features=[image_at(8, 2)])
    manager = type(scheduler.encoder_cache_manager)(cache_size=4)
    scheduler.encoder_cache_manager = manager
    manager.allocate(request, 1)
    manager.free(request)
    manager.allocate(other, 0)
    manager.free(other)
    cpu_cache = scheduler.ec_connector.connector_scheduler._cache
    first_hash = request.mm_features[0].identifier
    cpu_cache.alloc(first_hash, 2, (2, HIDDEN))
    cpu_cache.mark_ready(first_hash)
    scheduler.add_request(request)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {request.request_id: 2}
    assert output.scheduled_encoder_inputs == {}
    assert request.request_id not in scheduler.encoder_cache_mismatch_reqs
    assert transport.connect.call_count == 0
    assert manager.can_allocate(request, 1, 16, 0)
    assert scheduler._ec_transfer_pending(request, 2)
    assert transport.connect.call_count == 1


def test_an_output_in_another_dtype_is_refused(connect):
    # A load reads the bytes back in the model dtype.
    producer = connect(ec_role="ec_producer")
    embeds = torch.ones(1, HIDDEN // 2, dtype=torch.float32)
    producer.bind_connector_metadata(ECCPUConnectorMetadata(saves={"img": [0]}))

    with pytest.raises(AssertionError, match="dtype torch.float32.*torch.bfloat16"):
        producer.save_caches({"img": embeds}, "img")


def test_a_save_with_extra_allocated_blocks_is_refused(connect):
    producer = connect(ec_role="ec_producer")
    embeds = torch.ones(2, HIDDEN // 2, dtype=torch.bfloat16)
    producer.bind_connector_metadata(ECCPUConnectorMetadata(saves={"img": [0, 1]}))

    with pytest.raises(AssertionError, match="expected 1, allocated 2"):
        producer.save_caches({"img": embeds}, "img")

    assert producer.build_connector_worker_meta() is None


def test_the_vllm_path_registers_the_connector():
    cls = ECConnectorFactory._registry["RblnECCPUConnector"]()
    assert cls is RblnECCPUConnector


def test_a_runner_hit_restarts_the_remote_wait_budget(ec_consumer):
    # A wait that already ran out before the runner hit must not carry over to
    # the fetch that follows the hit's eviction.
    scheduler, transport = ec_consumer
    request = _remote_request([image_at(0, 3)])
    key = (request.request_id, request.mm_features[0].identifier)
    scheduler.ec_connector.connector_scheduler._deferred_since[key] = 0.0
    manager = scheduler.encoder_cache_manager
    manager.allocate(request, 0)
    manager.free(request)
    assert not scheduler._ec_transfer_pending(request, 0)

    replacement = make_request(
        "replacement", list(range(24)), 16, mm_features=[image_at(8, 8)]
    )
    assert manager.can_allocate(replacement, 0, 16, 0)
    manager.allocate(replacement, 0)

    assert scheduler._ec_transfer_pending(request, 0)
    assert transport.connect.call_count == 1
