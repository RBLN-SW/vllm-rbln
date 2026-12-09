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

"""The KV connector patches: the RBLN transfer topology reaches upstream's own
construction sites, and MultiConnector forwards its child connectors'
worker-side KV events.

Upstream builds ``TransferTopology`` inside its NIXL ``register_kv_caches``,
which the host-bounce path delegates to, so the substitution has to be a patch
rather than a call this side owns. The MultiConnector and backported
``on_kv_cache_ready`` (vllm-project/vllm#66574) tests use stub children and
event configuration only; no worker or scheduler is started.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_transfer_topology import (
    RblnTransferTopology,
)
from vllm_rbln.patches.kv_connector import (
    _build_init,
    get_kv_connector_kv_cache_events,
    multi_connector_on_kv_cache_ready,
    on_kv_cache_ready,
)
from vllm_rbln.patches.registry import get_registered_patch_descriptors


def test_one_registration_installs_it():
    # Duplicate targets raise, but two registrations of this class against
    # different targets would both apply and the later one would decide what
    # upstream reads.
    assert (
        sum(
            d.replacement is RblnTransferTopology
            for d in get_registered_patch_descriptors()
        )
        == 1
    )


def test_the_name_nixl_binds_later_is_the_patched_one():
    # The target is the module that defines the class, not the one that reads
    # it: upstream's worker binds it with `from ... import`, and what that name
    # ends up holding is the part the registry's identity check cannot see.
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        base_worker as upstream_nixl,
    )

    assert upstream_nixl.TransferTopology is RblnTransferTopology


class _Child:
    def __init__(self, events=None):
        self.events = events
        self.calls = 0

    def get_kv_connector_kv_cache_events(self):
        self.calls += 1
        return self.events


def _multi(*children):
    return SimpleNamespace(_connectors=list(children))


def test_the_patch_is_the_one_installed():
    assert (
        MultiConnector.get_kv_connector_kv_cache_events
        is get_kv_connector_kv_cache_events
    )


def test_the_one_child_with_events_is_forwarded():
    events = object()

    assert get_kv_connector_kv_cache_events(_multi(_Child(), _Child(events))) is events


def test_no_child_with_events_gives_none():
    assert get_kv_connector_kv_cache_events(_multi(_Child(), _Child())) is None


def test_every_child_is_called_even_when_none_reports():
    children = [_Child(), _Child()]

    get_kv_connector_kv_cache_events(_multi(*children))

    assert [child.calls for child in children] == [1, 1]


@pytest.mark.parametrize("reporting_child", [0, 1, 2])
def test_reporting_child_does_not_skip_later_children(reporting_child):
    events = object()
    children = [_Child() for _ in range(3)]
    children[reporting_child].events = events

    assert get_kv_connector_kv_cache_events(_multi(*children)) is events
    assert [child.calls for child in children] == [1, 1, 1]


class _Silent:
    get_kv_connector_kv_cache_events = (
        KVConnectorBase_V1.get_kv_connector_kv_cache_events
    )


def _construct(monkeypatch, *children, enable_events=True, config_as_keyword=False):
    def upstream_init(self, vllm_config, connectors):
        self._connectors = connectors

    monkeypatch.setattr(MultiConnector, "__init__", upstream_init)
    config = SimpleNamespace(
        kv_events_config=(
            None
            if enable_events is None
            else SimpleNamespace(enable_kv_cache_events=enable_events)
        )
    )
    multi = SimpleNamespace()
    init = _build_init()
    if config_as_keyword:
        init(multi, vllm_config=config, connectors=list(children))
    else:
        init(multi, config, list(children))
    return multi


def test_the_init_guard_is_installed():
    assert MultiConnector.__init__.__wrapped__ is not None


def test_one_reporting_child_constructs(monkeypatch):
    children = [_Silent(), _Child()]

    assert _construct(monkeypatch, *children)._connectors == children


@pytest.mark.parametrize("config_as_keyword", [False, True])
def test_two_reporting_children_are_refused_at_construction(
    monkeypatch, config_as_keyword
):
    with pytest.raises(NotImplementedError, match="more than one child"):
        _construct(
            monkeypatch,
            _Child(),
            _Silent(),
            _Child(),
            config_as_keyword=config_as_keyword,
        )


@pytest.mark.parametrize("enable_events", [None, False], ids=["absent", "disabled"])
@pytest.mark.parametrize("config_as_keyword", [False, True])
def test_two_reporting_children_construct_without_events(
    monkeypatch, enable_events, config_as_keyword
):
    children = [_Child(), _Silent(), _Child()]

    assert (
        _construct(
            monkeypatch,
            *children,
            enable_events=enable_events,
            config_as_keyword=config_as_keyword,
        )._connectors
        == children
    )


def test_every_connector_has_the_hook():
    # LMCache's multiprocess connector refuses a worker whose base class lacks
    # the attribute, so its presence is the contract, not an implementation.
    assert KVConnectorBase_V1.on_kv_cache_ready is on_kv_cache_ready
    assert MultiConnector.on_kv_cache_ready is multi_connector_on_kv_cache_ready


def test_multi_connector_tells_every_child_in_order():
    calls: list[int] = []
    multi = SimpleNamespace(
        _connectors=[
            SimpleNamespace(on_kv_cache_ready=lambda i=i: calls.append(i))
            for i in range(3)
        ]
    )

    multi_connector_on_kv_cache_ready(multi)

    assert calls == [0, 1, 2]
