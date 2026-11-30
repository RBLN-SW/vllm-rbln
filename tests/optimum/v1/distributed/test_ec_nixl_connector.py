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
import queue
import threading

import msgspec
import pytest
import torch

from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_nixl_connector import (
    ECNixlMetadata,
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

    def send(self, data):
        self.messages.append(data)


def _producer(agent):
    w = object.__new__(RblnECNixlConnectorWorker)
    w._is_producer = True
    w._is_consumer = False
    w._nixl_agent = agent
    w._backends = ["UCX"]
    w._engine_id = "encoder"
    w._incoming_acks = queue.Queue()
    w._registered_caches = {}
    w._registered_descs = {}
    w._registered_timestamps = {}
    w._producer_cache_capacity = 4
    w._producer_cache_ttl_s = 60.0
    w._ack_host = ""
    w._ack_port = 0
    w._push_sock = _Sink()
    return w


def _consumer(agent):
    w = object.__new__(RblnECNixlConnectorWorker)
    w._is_producer = False
    w._is_consumer = True
    w._nixl_agent = agent
    w._backends = ["UCX"]
    w._incoming_metadata = queue.Queue()
    w._remote_agents = {}
    w._tensor_registry = {}
    w._mm_hash_ack_addr = {}
    w._known_ack_addrs = {}
    w._known_ack_addrs_lock = threading.Lock()
    w._cache_events = {}
    w._cache_events_lock = threading.Lock()
    w._pending_loads = {}
    w._ack_sent = set()
    return w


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

    consumer._incoming_metadata.put(meta)
    assert consumer._process_pending_metadata() == {"img"}
    consumer._pending_loads["img"] = consumer._initiate_pull("img")
    encoder_cache: dict[str, torch.Tensor] = {}
    consumer._wait_for_pulls(encoder_cache)

    assert not consumer._pending_loads
    received = encoder_cache["img"]
    assert received.dtype == embeds.dtype
    assert received.shape == embeds.shape
    assert torch.equal(received.view(torch.uint8), embeds.view(torch.uint8))
