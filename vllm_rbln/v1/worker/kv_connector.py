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

from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector


class RBLNKVConnector(ActiveKVConnector):
    """Upstream's `ActiveKVConnector`, with the KV cache events of a step's
    deferred saves reported in that step (#1208).

    With a speculator, `post_forward` collects the step's events before the
    draft has saved its KV, and `finalize_step` waits for the saves but never
    collects again. The stores those saves complete, a connector such as
    LMCache's emits as events only then, so upstream reports them a step late,
    and a KV-event consumer such as a KV-aware router sees the prefix cache
    behind. The V1 runner collected them between `wait_for_save` and
    `clear_connector_metadata`, as `finalize_step` does here.

    TODO(vllm): delete once upstream's `finalize_step` collects them.
    """

    _deferred_output: KVConnectorOutput | None = None

    def post_forward(
        self, finished_req_ids: set[str], defer_finalize: bool = False
    ) -> KVConnectorOutput | None:
        output = super().post_forward(finished_req_ids, defer_finalize)
        self._deferred_output = output if defer_finalize else None
        return output

    def finalize_step(self) -> None:
        if self._disabled:
            return
        output, self._deferred_output = self._deferred_output, None
        assert output is not None, "finalize_step follows a deferred post_forward"
        self.kv_connector.wait_for_save()
        late_events = self.kv_connector.get_kv_connector_kv_cache_events()
        if late_events is not None:
            early_events = output.kv_cache_events
            if early_events is not None:
                # Both collections belong to this rank and this step. Each
                # occurrence counts as a rank vote, so replace the batch with
                # the deduplicated union; clear_events() keeps it one worker's.
                events = list(
                    dict.fromkeys(
                        early_events.get_all_events() + late_events.get_all_events()
                    )
                )
                late_events.clear_events()
                late_events.add_events(events)
            output.kv_cache_events = late_events
        self.kv_connector.clear_connector_metadata()
