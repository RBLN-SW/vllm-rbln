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

import ctypes
import itertools
import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
import torch
import zmq
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems

from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_nixl_connector import (
    ECNixlAck,
    ECNixlConnectorMetadata,
    ECNixlMetadata,
    ECNixlReadRequest,
    RblnECNixlConnectorScheduler,
    RblnECNixlConnectorWorker,
    _allocate_transfer_buffer,
)
from vllm_rbln.model_executor.models.optimum.gemma4_processing import (
    RBLNGemma4MultiModalDataParser,
)


@pytest.mark.parametrize("producer", [True, False])
@pytest.mark.parametrize(
    "modality, metadata",
    [
        ("image", {"image_num_tokens": [256]}),
        ("video", {"video_num_soft_tokens": [70, 63], "video_timestamps": [0.0, 62.5]}),
    ],
)
def test_request_finished_reports_placeholder_metadata(producer, modality, metadata):
    scheduler = object.__new__(RblnECNixlConnectorScheduler)
    scheduler._is_producer = producer
    scheduler._metadata_resolver = SimpleNamespace(
        fields_for=RBLNGemma4MultiModalDataParser.placeholder_metadata_fields
    )
    items = MultiModalKwargsItems.from_hf_inputs(
        {key: [value] for key, value in metadata.items()},
        {key: MultiModalFieldConfig.batched(modality) for key in metadata},
    )
    request = SimpleNamespace(
        mm_features=[
            SimpleNamespace(
                identifier="item-a", modality=modality, data=items[modality][0]
            )
        ]
    )

    delay_free, params = scheduler.request_finished(request)

    assert not delay_free
    assert params == (
        {"item-a": {"item_indices": [0], "metadata": metadata}} if producer else None
    )


def test_allocate_transfer_buffer_rejects_unsupported_dtype():
    with pytest.raises(ValueError, match="Unsupported dtype"):
        _allocate_transfer_buffer(8, "torch.float64")


def test_allocate_transfer_buffer_rejects_partial_element():
    with pytest.raises(ValueError, match="Invalid transfer size"):
        _allocate_transfer_buffer(9, "torch.float32")


class _FakeNixlAgent:
    """Enough of the NIXL agent for one CPU-to-CPU pull: descriptors are the
    (addr, nbytes, ...) tuples themselves and transfer() is a memmove."""

    def get_reg_descs(self, data, _mem_type):
        return data

    def register_memory(self, descs, backends):
        pass

    def deregister_memory(self, descs):
        pass

    def get_agent_metadata(self):
        return b"encoder-agent"

    def add_remote_agent(self, agent_metadata):
        return "encoder"

    def remove_remote_agent(self, name):
        pass

    def prep_xfer_dlist(self, _agent, xfer_data, _mem_type):
        return xfer_data

    def make_prepped_xfer(self, _op, local, _li, remote, _ri, notif_msg):
        return (local, remote)

    def transfer(self, handle):
        local, remote = handle
        for (dst, nbytes, _), (src, _, _) in zip(local, remote):
            ctypes.memmove(dst, src, nbytes)
        return "DONE"

    def check_xfer_state(self, handle):
        return "DONE"

    def release_xfer_handle(self, handle):
        pass


class _Sink:
    def __init__(self):
        self.messages = []

    def send(self, data, flags=0):
        self.messages.append(data)


def _producer(agent):
    w = object.__new__(RblnECNixlConnectorWorker)
    w._is_producer = True
    w._is_consumer = False
    w._nixl_agent = agent
    w._backends = ["UCX"]
    w._engine_id = "encoder"
    w._incoming_acks = queue.Queue()
    w._registrations = {}
    w._registrations_lock = threading.Lock()
    w._read_grant_port = 0
    w._generations = itertools.count(1)
    w._producer_cache_capacity = 4
    w._producer_cache_ttl_s = 60.0
    w._ack_host = "encoder-host"
    w._ack_port = 1
    w._push_sock = _Sink()
    return w


def _consumer(agent):
    w = object.__new__(RblnECNixlConnectorWorker)
    w._is_producer = False
    w._is_consumer = True
    w._nixl_agent = agent
    w._backends = ["UCX"]
    w._engine_id = "llm"
    w._incoming_metadata = queue.Queue()
    w._remote_agents = {}
    w._tensor_registry = {}
    w._ack_push_sockets = {("encoder-host", 1): _Sink()}
    w._known_ack_addrs = {}
    w._known_ack_addrs_lock = threading.Lock()
    w._cache_events = {}
    w._cache_events_lock = threading.Lock()
    w._pending_loads = {}
    w._read_grants = False
    w._read_errors = ()
    w._timed_out_reads = set()
    return w


def _decode_pushes(producer):
    decoder = msgspec.msgpack.Decoder(ECNixlMetadata)
    return [decoder.decode(m) for m in producer._push_sock.messages]


def _acks(consumer):
    decoder = msgspec.msgpack.Decoder(ECNixlAck)
    sink = consumer._ack_push_sockets[("encoder-host", 1)]
    return [
        (a.mm_hash, a.generation, a.status) for a in map(decoder.decode, sink.messages)
    ]


def _pull(consumer, meta, encoder_cache):
    consumer._incoming_metadata.put(meta)
    assert consumer._process_pending_metadata() == {meta.mm_hash}
    consumer._pending_loads[meta.mm_hash] = consumer._initiate_pull(meta.mm_hash)
    consumer._wait_for_pulls(encoder_cache)


def _ack(meta):
    return ECNixlAck(
        mm_hash=meta.mm_hash, engine_id=meta.engine_id, generation=meta.generation
    )


@pytest.mark.parametrize(
    "dtype, values",
    [
        (torch.float16, [0.5, -0.0, 2.0, 3.0]),
        (torch.bfloat16, [0.5, -0.0, 65536.0, 1e-8]),
        (torch.float32, [0.5, -0.0, 65536.0, 1e-8]),
        (torch.int32, [0, -1, 2**24 + 1, 3]),
        (torch.int64, [0, -1, 2**53 + 1, 3]),
    ],
)
def test_pull_delivers_the_cached_tensor_as_is(dtype, values):
    # The runner caches one tensor per mm_hash; the consumer must find the
    # same tensor (shape, dtype, values) in its encoder cache, not a wrapper.
    agent = _FakeNixlAgent()
    producer, consumer = _producer(agent), _consumer(agent)
    embeds = torch.tensor(values, dtype=dtype).reshape(2, 2)

    producer.save_caches({"img": embeds}, "img")

    (pushed,) = producer._push_sock.messages
    meta = msgspec.msgpack.Decoder(ECNixlMetadata).decode(pushed)
    assert meta.mm_hash == "img"
    assert meta.tensor.shape == [2, 2]
    assert meta.tensor.dtype_str == str(dtype)
    assert meta.tensor.nbytes == embeds.numel() * embeds.element_size()

    encoder_cache: dict[str, torch.Tensor] = {}
    _pull(consumer, meta, encoder_cache)

    assert not consumer._pending_loads
    received = encoder_cache["img"]
    assert received.dtype == embeds.dtype
    assert received.shape == embeds.shape
    assert torch.equal(received.view(torch.uint8), embeds.view(torch.uint8))


def test_producer_holds_a_repushed_buffer_until_every_push_is_acked():
    producer = _producer(_FakeNixlAgent())
    embeds = torch.ones(2, 2)

    producer.save_caches({"img": embeds}, "img")
    producer.save_caches({"img": embeds}, "img")

    first, second = _decode_pushes(producer)
    assert first.tensor.base_addr == second.tensor.base_addr

    producer._incoming_acks.put(_ack(first))
    producer._drain_acks()
    assert "img" in producer._registrations

    producer._incoming_acks.put(_ack(second))
    producer._drain_acks()
    assert "img" not in producer._registrations


def test_an_ack_for_an_evicted_registration_does_not_free_its_successor():
    producer = _producer(_FakeNixlAgent())
    embeds = torch.ones(2, 2)
    producer.save_caches({"img": embeds}, "img")
    producer._evict_producer_entry("img")  # e.g. TTL with a push still unACKed
    producer.save_caches({"img": embeds}, "img")
    stale, fresh = _decode_pushes(producer)
    assert stale.generation != fresh.generation

    producer._incoming_acks.put(_ack(stale))
    producer._drain_acks()

    assert "img" in producer._registrations


def test_producer_scheduler_lists_the_items_of_newly_scheduled_requests():
    sched = object.__new__(RblnECNixlConnectorScheduler)
    sched._is_producer, sched._is_consumer = True, False
    sched._mm_datas_need_loads = {}
    feature = lambda h: SimpleNamespace(identifier=h)  # noqa: E731
    new_reqs = [
        SimpleNamespace(mm_features=[feature("a"), feature("b"), feature("a")]),
        SimpleNamespace(mm_features=[feature("a")]),
    ]

    meta = sched.build_connector_meta(SimpleNamespace(scheduled_new_reqs=new_reqs))

    # One push per distinct item per request: each request is its own pull.
    assert meta.mm_hashes_to_publish == ["a", "b", "a"]


def test_start_save_caches_publishes_only_the_items_already_cached():
    producer = _producer(_FakeNixlAgent())
    producer._connector_metadata = ECNixlConnectorMetadata(
        mm_hashes_to_publish=["cached", "to_encode"]
    )

    producer.start_save_caches(encoder_cache={"cached": torch.ones(2, 2)})

    # "to_encode" is pushed by save_caches once the runner encodes it.
    assert [m.mm_hash for m in _decode_pushes(producer)] == ["cached"]


def test_consumer_pulls_each_push_once_and_acks_every_pull():
    agent = _FakeNixlAgent()
    producer, consumer = _producer(agent), _consumer(agent)
    embeds = torch.ones(2, 2)

    sink = consumer._ack_push_sockets[("encoder-host", 1)]
    for _ in range(2):
        producer.save_caches({"img": embeds}, "img")
        _pull(consumer, _decode_pushes(producer)[-1], {})
        # The next request for img must wait for its own push.
        assert "img" not in consumer._tensor_registry
        # The ACK reaches the producer and frees exactly that registration.
        decoder = msgspec.msgpack.Decoder(ECNixlAck)
        producer._incoming_acks.put(decoder.decode(sink.messages[-1]))
        producer._drain_acks()
        assert "img" not in producer._registrations

    first, second = _decode_pushes(producer)
    assert _acks(consumer) == [
        ("img", first.generation, "ok"),
        ("img", second.generation, "ok"),
    ]


def test_consumer_acks_a_push_replaced_before_it_was_pulled():
    agent = _FakeNixlAgent()
    producer, consumer = _producer(agent), _consumer(agent)
    embeds = torch.ones(2, 2)
    producer.save_caches({"img": embeds}, "img")
    producer.save_caches({"img": embeds}, "img")
    first, second = _decode_pushes(producer)

    consumer._incoming_metadata.put(first)
    consumer._incoming_metadata.put(second)
    consumer._process_pending_metadata()

    assert _acks(consumer) == [("img", first.generation, "fail")]
    assert consumer._tensor_registry["img"] == second


@pytest.mark.parametrize("ttl_expired", [True, False])
def test_a_read_grant_protects_the_buffer_until_completion(ttl_expired):
    producer = _producer(_FakeNixlAgent())
    producer._producer_cache_capacity = 1
    producer._read_grant_port = 2
    embeds = torch.ones(2, 2)
    producer.save_caches({"img": embeds}, "img")
    (meta,) = _decode_pushes(producer)
    read = ECNixlReadRequest(
        meta.engine_id, meta.mm_hash, meta.generation, meta.read_id
    )
    grant = producer._grant_read(read)
    assert grant.read_id
    if ttl_expired:
        producer._registrations["img"].last_push -= producer._producer_cache_ttl_s * 2

    producer.save_caches({"other": embeds}, "other")
    assert list(producer._registrations) == ["img"]
    assert len(_decode_pushes(producer)) == 1

    ack = msgspec.structs.replace(_ack(meta), read_id=grant.read_id)
    producer._incoming_acks.put(ack)
    producer.save_caches({"other": embeds}, "other")
    assert list(producer._registrations) == ["other"]
    assert not producer._grant_read(read).read_id


def test_grant_during_registration_protects_current_buffer(monkeypatch):
    agent = _FakeNixlAgent()
    producer = _producer(agent)
    producer._producer_cache_capacity = 1
    producer._read_grant_port = 2
    embeds = torch.ones(2, 2)
    producer.save_caches({"img": embeds}, "img")
    (meta,) = _decode_pushes(producer)
    request = ECNixlReadRequest(
        meta.engine_id, meta.mm_hash, meta.generation, meta.read_id
    )

    def register_memory(descs, backends):
        assert not producer._registrations_lock.locked()
        assert producer._grant_read(request).read_id == meta.read_id

    register = Mock(side_effect=register_memory)
    deregister = Mock()
    monkeypatch.setattr(agent, "register_memory", register)
    monkeypatch.setattr(agent, "deregister_memory", deregister)
    producer.save_caches({"other": embeds}, "other")

    assert list(producer._registrations) == ["img"]
    assert _decode_pushes(producer) == [meta]
    assert register.call_count == 1
    deregister.assert_called_once_with(register.call_args.args[0])


def test_consumer_does_not_read_an_evicted_registration(monkeypatch):
    agent = _FakeNixlAgent()
    producer, consumer = _producer(agent), _consumer(agent)
    producer._read_grant_port = 2
    producer.save_caches({"img": torch.ones(2, 2)}, "img")
    (stale,) = _decode_pushes(producer)
    producer._evict_producer_entry("img")
    producer.save_caches({"img": torch.ones(2, 2)}, "img")
    consumer._read_grants = True
    consumer._tensor_registry["img"] = stale

    def request_grant(meta):
        request = ECNixlReadRequest(
            meta.engine_id, meta.mm_hash, meta.generation, meta.read_id
        )
        return bool(producer._grant_read(request).read_id)

    monkeypatch.setattr(consumer, "_request_read_grant", request_grant)
    post = Mock()
    monkeypatch.setattr(consumer, "_post_pull", post)
    cache: dict[str, torch.Tensor] = {}
    consumer._load_granted_caches(
        cache,
        ECNixlConnectorMetadata(mm_datas_to_load=[SimpleNamespace(mm_hash="img")]),
    )
    post.assert_not_called()
    assert not cache
    assert not consumer._tensor_registry


@pytest.mark.parametrize("grant_before_ack", [False, True])
def test_a_grant_timeout_closes_only_its_own_push(monkeypatch, grant_before_ack):
    agent = _FakeNixlAgent()
    producer, consumer = _producer(agent), _consumer(agent)
    producer._read_grant_port = 2
    consumer._read_grants = True
    cache = {"img": torch.ones(2, 2)}
    producer.save_caches(cache, "img")
    producer.save_caches(cache, "img")
    first, second = _decode_pushes(producer)
    request = ECNixlReadRequest(
        first.engine_id, first.mm_hash, first.generation, first.read_id
    )
    if grant_before_ack:
        assert producer._grant_read(request).read_id == first.read_id

    consumer._tensor_registry["img"] = first
    monkeypatch.setattr(consumer, "_request_read_grant", Mock(return_value=False))
    consumer._load_granted_caches(
        {}, ECNixlConnectorMetadata(mm_datas_to_load=[SimpleNamespace(mm_hash="img")])
    )
    (message,) = consumer._ack_push_sockets[(first.ack_host, first.ack_port)].messages
    ack = msgspec.msgpack.decode(message, type=ECNixlAck)
    assert (ack.status, ack.read_id) == ("fail", first.read_id)
    producer._incoming_acks.put(ack)
    producer._incoming_acks.put(ack)
    producer._drain_acks()

    reg = producer._registrations["img"]
    assert reg.refcount == 1
    assert not reg.read_leases
    assert not producer._grant_read(request).read_id
    second_request = msgspec.structs.replace(request, read_id=second.read_id)
    assert producer._grant_read(second_request).read_id == second.read_id


@pytest.mark.parametrize("lease_expired", [False, True])
def test_read_grant_round_trip_releases_the_pin_on_ack(monkeypatch, lease_expired):
    agent = _FakeNixlAgent()
    producer, consumer = _producer(agent), _consumer(agent)
    producer._stop_event = threading.Event()
    consumer._read_grants = True
    monkeypatch.setattr(producer, "_check_engine_liveness", lambda: None)
    with zmq.Context() as context:
        producer._ack_pull_sock = context.socket(zmq.PULL)
        producer._read_grant_sock = context.socket(zmq.REP)
        producer._ack_host = "127.0.0.1"
        producer._read_grant_port = producer._read_grant_sock.bind_to_random_port(
            "tcp://127.0.0.1"
        )
        consumer._zmq_ctx = context
        sink = _Sink()
        consumer._ack_push_sockets[("127.0.0.1", producer._ack_port)] = sink
        server = threading.Thread(target=producer._ack_receiver_loop)
        server.start()
        try:
            embeddings = torch.ones(2, 2)
            producer.save_caches({"img": embeddings}, "img")
            (meta,) = _decode_pushes(producer)
            consumer._tensor_registry["img"] = meta
            cache: dict[str, torch.Tensor] = {}
            consumer._load_granted_caches(
                cache,
                ECNixlConnectorMetadata(
                    mm_datas_to_load=[SimpleNamespace(mm_hash="img")]
                ),
            )
            torch.testing.assert_close(cache["img"], embeddings)
            (message,) = sink.messages
            ack = msgspec.msgpack.decode(message, type=ECNixlAck)
            assert ack.status == "ok"
            reg = producer._registrations["img"]
            assert ack.read_id in reg.read_leases
            if lease_expired:
                producer._expire_read_grants(reg, float("inf"))
            producer._incoming_acks.put(ack)
            producer._drain_acks()
            assert "img" not in producer._registrations
        finally:
            producer._stop_event.set()
            server.join()
            producer._read_grant_sock.close(0)
            producer._ack_pull_sock.close(0)
