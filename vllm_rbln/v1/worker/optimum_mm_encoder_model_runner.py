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

from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.sequence import IntermediateTensors
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    ModelRunnerOutput,
    make_empty_encoder_model_runner_output,
)

from vllm_rbln.v1.worker.optimum_model_runner import RBLNOptimumModelRunner

if TYPE_CHECKING:
    from vllm_rbln.v1.core.optimum_scheduler import RBLNSchedulerOutput


class RBLNOptimumMMEncoderModelRunner(RBLNOptimumModelRunner):
    """Upstream's `MMEncoderModelRunner` on the optimum model path: the runner
    of an EC producer, whose model loads only its encoder. Each step encodes the
    media of the scheduled windows into the encoder cache, from which the EC
    connector publishes them; there is no KV cache, sampling or language model."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        # Upstream's encoder output width measurement reads it at start-up.
        self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
        assert self.supports_mm_inputs, (
            "An encoder-only instance must serve a multimodal model."
        )

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "RBLNSchedulerOutput",
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
    ) -> ModelRunnerOutput:
        assert not dummy_run, "An encoder-only instance runs no dummy batch."
        assert self.encoder_cache is not None
        self.finish_requests(scheduler_output)
        self.free_states(scheduler_output)
        self.add_requests(scheduler_output)
        self.update_requests(scheduler_output)
        if scheduler_output.total_num_scheduled_tokens == 0:
            return self._merge_ec_connector_no_forward(
                scheduler_output, EMPTY_MODEL_RUNNER_OUTPUT
            )

        # The optimum scheduler schedules no encoder inputs: a step encodes the
        # media its windows overlap, as the generation runner's prefill does.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            req_index = self.req_states.req_id_to_index[req_id]
            start = int(self.req_states.num_computed_tokens_np[req_index])
            lo, hi = get_mm_features_in_window(
                self.encoder_cache.mm_features[req_id], start, start + num_tokens
            )
            scheduled_encoder_inputs[req_id] = list(range(lo, hi))
        with self.ec_connector.maybe_get_output(
            scheduler_output
        ) as ec_connector_output:
            self.model_state.execute_mm_encoder(scheduled_encoder_inputs)
        return ModelRunnerOutput.with_ec_conn_output(
            make_empty_encoder_model_runner_output(scheduler_output),
            ec_connector_output,
        )
