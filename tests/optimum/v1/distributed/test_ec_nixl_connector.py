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
import time
from types import SimpleNamespace

import msgspec
import pytest
import torch

from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_nixl_connector import (
    ECNixlAck,
    ECNixlConnectorMetadata,
    ECNixlMetadata,
    RblnECNixlConnectorScheduler,
    RblnECNixlConnectorWorker,
    _allocate_transfer_buffer,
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
    consumer._incoming_metadata.put((meta, time.monotonic()))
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

    consumer._incoming_metadata.put((first, time.monotonic()))
    consumer._incoming_metadata.put((second, time.monotonic()))
    consumer._process_pending_metadata()

    assert _acks(consumer) == [("img", first.generation, "fail")]
    assert consumer._tensor_registry["img"][0] == second


def test_consumer_drops_a_push_past_half_the_producer_ttl():
    agent = _FakeNixlAgent()
    producer, consumer = _producer(agent), _consumer(agent)
    producer._producer_cache_ttl_s = 2.0
    producer.save_caches({"img": torch.ones(2, 2)}, "img")
    (meta,) = _decode_pushes(producer)

    consumer._incoming_metadata.put((meta, time.monotonic() - 1.5))

    assert consumer._process_pending_metadata() == set()
    assert "img" not in consumer._tensor_registry
    assert _acks(consumer) == [("img", meta.generation, "fail")]
