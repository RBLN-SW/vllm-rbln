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
"""The runner's KV connector: upstream's `gpu/kv_connector.ActiveKVConnector`
with RBLN's registration and load order. The KV caches are registered by the
worker, not on construction: a dynamic-KV resize replaces them after warm-up.
A load is handed to the connector before the forward and issued after it, as
the RBLN connectors hold it (`SupportsDeferredLoad`)."""

from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector, KVConnector

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import (
    flush_deferred_loads,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

    from vllm_rbln.v1.worker.input_batch import InputBatch


class NoOpKVConnector(KVConnector):
    def begin_step(self, scheduler_output: "SchedulerOutput") -> None:
        pass


class RBLNKVConnector(ActiveKVConnector, NoOpKVConnector):
    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self.kv_connector = get_kv_transfer_group()
        self._pending_load_kwargs: dict[str, Any] | None = None
        self._disabled = False

    def begin_step(self, scheduler_output: "SchedulerOutput") -> None:
        """Ahead of every write the step makes to a KV block, the block copies
        of `update_requests` included: a preempted request's blocks are still
        the source of a push until the connector has drained it."""
        if self._disabled:
            return
        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.handle_preemptions(kv_connector_metadata)
        # A load the last step held, when that step ran no forward to issue it.
        flush_deferred_loads(self.kv_connector)

    def pre_forward(
        self,
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None" = None,
        attn_metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._disabled:
            return
        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
        self._pending_load_kwargs = {}
        self._start_load_kv()

    def finish_forward(self) -> None:
        if self._disabled:
            return
        # Submitted behind the forward, so a held read runs against an idle host
        # and a held push releases blocks the forward has retired.
        flush_deferred_loads(self.kv_connector)
        self.kv_connector.finish_forward()

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        if self._disabled:
            return EMPTY_MODEL_RUNNER_OUTPUT
        # No forward retires behind this step, so what it holds waits for the
        # next step's entry.
        self.pre_forward(scheduler_output)
        self.kv_connector.finish_forward()
        kv_connector_output = self.post_forward(scheduler_output.finished_req_ids)
        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)


def get_kv_connector(vllm_config: VllmConfig) -> NoOpKVConnector:
    if not has_kv_transfer_group():
        return NoOpKVConnector()
    return RBLNKVConnector(vllm_config)
