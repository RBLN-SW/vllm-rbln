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

from unittest.mock import MagicMock

import pytest
import vllm.v1.worker.gpu.kv_connector as upstream
from vllm.distributed.kv_events import BlockStored
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import (
    LMCacheKVEvents,
)

from vllm_rbln.v1.worker.kv_connector import RBLNKVConnector


@pytest.mark.parametrize("early_store", [True, False])
def test_a_deferred_save_s_events_land_in_its_own_step(monkeypatch, early_store):
    # The draft's save completes a store the target's forward already began.
    event = BlockStored([7], None, [1, 2], 2, None, "rds", None)
    early = LMCacheKVEvents(num_workers=1)
    early.add_events([event] if early_store else [])
    late = LMCacheKVEvents(num_workers=1)
    late.add_events([event])
    group = MagicMock()
    group.get_kv_connector_kv_cache_events.side_effect = [early, late]
    monkeypatch.setattr(upstream, "get_kv_transfer_group", lambda: group)
    connector = RBLNKVConnector(MagicMock(), {})

    output = connector.post_forward({"a"}, defer_finalize=True)
    group.reset_mock()
    connector.finalize_step()

    assert [name for name, _, _ in group.mock_calls] == [
        "wait_for_save",
        "get_kv_connector_kv_cache_events",
        "clear_connector_metadata",
    ]
    events = output.kv_cache_events
    assert events.get_number_of_workers() == 1
    assert events.aggregate().get_all_events() == [event]


def test_a_disabled_step_finalizes_nothing(monkeypatch):
    # A dummy run disables the connector, so its post_forward defers no output.
    group = MagicMock()
    monkeypatch.setattr(upstream, "get_kv_transfer_group", lambda: group)
    connector = RBLNKVConnector(MagicMock(), {})
    connector.set_disabled(True)
    group.reset_mock()

    assert connector.post_forward({"a"}, defer_finalize=True) is None
    connector.finalize_step()

    assert group.mock_calls == []
