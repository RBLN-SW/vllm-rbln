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


from unittest.mock import Mock

import pytest
import torch

from vllm_rbln.v1.worker.encoder_output_pool import EncoderOutputBufferPool


@pytest.fixture
def rbln_pool_runtime(monkeypatch):
    bind = Mock()
    stream = Mock()
    stream.record_event.side_effect = lambda: Mock(**{"query.return_value": True})
    monkeypatch.setattr(torch.rbln, "bind_device_memory", bind)
    monkeypatch.setattr(torch.rbln, "current_stream", lambda device: stream)
    return bind, stream


def test_reuses_only_released_matching_buffers(rbln_pool_runtime):
    bind, stream = rbln_pool_runtime
    pool = EncoderOutputBufferPool(256)
    source = torch.empty(2, 4)

    first = pool.acquire(source, 2)
    second = pool.acquire(source, 2)
    assert second is not first

    pool.release(first)
    different_shape = pool.acquire(source, 1)
    different_dtype = pool.acquire(source.to(torch.bfloat16), 2)
    assert different_shape.shape == (1, 4)
    assert different_dtype.dtype == torch.bfloat16
    assert pool.acquire(source, 2) is first
    assert bind.call_count == 4
    stream.record_event.assert_called_once()


def test_pending_event_blocks_reuse_without_waiting(rbln_pool_runtime):
    _, stream = rbln_pool_runtime
    event = Mock(**{"query.side_effect": [False, True]})
    stream.record_event.side_effect = [event]
    pool = EncoderOutputBufferPool(256)
    source = torch.empty(2, 4)

    first = pool.acquire(source, 2)
    pool.release(first)

    assert pool.acquire(source, 2) is not first
    assert pool.acquire(source, 2) is first
    assert event.query.call_count == 2
    event.synchronize.assert_not_called()


def test_direct_outputs_charge_only_live_padding_and_reuse_storage(rbln_pool_runtime):
    bind, stream = rbln_pool_runtime
    pool = EncoderOutputBufferPool(128, padding_bytes=16)
    args = ((4, 4), torch.float32, torch.device("cpu"))

    first = pool.acquire_direct(*args, valid_rows=3)
    assert first is not None
    assert pool.acquire_direct(*args, valid_rows=3) is None
    full = pool.acquire_direct(*args, valid_rows=4)
    assert full is not None and full is not first

    pool.release(first)
    assert pool.acquire_direct(*args, valid_rows=3) is first
    assert bind.call_count == 2
    stream.record_event.assert_called_once()


def test_drops_idle_storage_to_keep_room_for_new_shape(rbln_pool_runtime):
    pool = EncoderOutputBufferPool(48)
    source = torch.empty(2, 4)

    first = pool.acquire(source, 2)
    third = pool.acquire(source, 1)
    pool.release(first)

    pool.release(third)
    wider = pool.acquire(source, 3)
    assert wider.nbytes == 48
    del wider
    assert pool.acquire(source, 2) is not first
    assert pool.acquire(source, 1) is not third


def test_clear_and_foreign_buffer_release(rbln_pool_runtime):
    _, stream = rbln_pool_runtime
    pool = EncoderOutputBufferPool(256)
    foreign = torch.empty(2, 4)
    pool.release(foreign)
    stream.record_event.assert_not_called()

    first = pool.acquire(foreign, 2)
    pool.release(first)
    pool.clear()

    assert pool.acquire(foreign, 2) is not first
