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
"""The order the runner's KV connector drives a connector in within one step."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT
from vllm.v1.worker.gpu import kv_connector as upstream_connector

from vllm_rbln.v1.worker import kv_connector as runner_connector
from vllm_rbln.v1.worker.kv_connector import (
    NoOpKVConnector,
    RBLNKVConnector,
    get_kv_connector,
)


class _RecordingConnector(MagicMock):
    """A connector that defers its load, naming each call it receives."""

    def flush_deferred_load(self) -> None:
        self.calls.append("flush_deferred_load")


def _connector() -> _RecordingConnector:
    connector = _RecordingConnector(spec=KVConnectorBase_V1)
    connector.calls = []
    for name in (
        "handle_preemptions",
        "bind_connector_metadata",
        "start_load_kv",
        "finish_forward",
        "wait_for_save",
        "clear_connector_metadata",
        "register_kv_caches",
    ):
        getattr(connector, name).side_effect = (
            lambda *_, _name=name, **__: connector.calls.append(_name)
        )
    return connector


@pytest.fixture
def connector(monkeypatch):
    connector = _connector()
    monkeypatch.setattr(runner_connector, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(runner_connector, "get_kv_transfer_group", lambda: connector)
    # Upstream starts a load under a forward context, which needs a real config.
    monkeypatch.setattr(
        upstream_connector, "is_forward_context_available", lambda: True
    )
    monkeypatch.setattr(upstream_connector, "get_forward_context", object)
    return connector


def _step(finished=()):
    return SimpleNamespace(
        kv_connector_metadata=object(), finished_req_ids=set(finished)
    )


class TestGetKvConnector:
    def test_no_transfer_group_gives_the_no_op(self, monkeypatch):
        monkeypatch.setattr(runner_connector, "has_kv_transfer_group", lambda: False)

        runner = get_kv_connector(MagicMock())

        assert type(runner) is NoOpKVConnector
        assert runner.no_forward(_step()) is EMPTY_MODEL_RUNNER_OUTPUT

    def test_construction_leaves_registration_to_the_worker(self, connector):
        # A dynamic-KV resize replaces the caches after warm-up, so the caches
        # upstream registers on construction would be the ones it frees.
        runner = get_kv_connector(MagicMock())

        assert isinstance(runner, RBLNKVConnector)
        assert connector.calls == []


class TestStepOrder:
    def test_the_step_opens_with_preemptions_then_a_held_load(self, connector):
        get_kv_connector(MagicMock()).begin_step(_step())

        assert connector.calls == ["handle_preemptions", "flush_deferred_load"]

    def test_the_load_is_handed_over_before_the_forward_and_issued_after(
        self, connector
    ):
        runner = get_kv_connector(MagicMock())

        runner.pre_forward(_step(), input_batch=MagicMock())
        before_forward = list(connector.calls)
        runner.finish_forward()

        assert before_forward == ["bind_connector_metadata", "start_load_kv"]
        assert connector.calls[len(before_forward) :] == [
            "flush_deferred_load",
            "finish_forward",
        ]

    def test_a_step_without_a_forward_holds_the_load_for_the_next(self, connector):
        runner = get_kv_connector(MagicMock())

        output = runner.no_forward(_step(finished={"r0"}))

        assert "flush_deferred_load" not in connector.calls
        assert connector.calls == [
            "bind_connector_metadata",
            "start_load_kv",
            "finish_forward",
            "wait_for_save",
            "clear_connector_metadata",
        ]
        connector.get_transfer_results.assert_called_once_with({"r0"})
        assert output.kv_connector_output is not None

    def test_a_disabled_connector_is_not_driven(self, connector):
        runner = get_kv_connector(MagicMock())
        runner._disabled = True

        runner.begin_step(_step())
        runner.pre_forward(_step())
        runner.finish_forward()

        assert runner.no_forward(_step()) is EMPTY_MODEL_RUNNER_OUTPUT
        assert connector.calls == []
