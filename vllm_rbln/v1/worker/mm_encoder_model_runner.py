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

import torch
from vllm.config import VllmConfig
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.outputs import ModelRunnerOutput, make_empty_encoder_model_runner_output

from vllm_rbln.v1.worker.model_runner import RBLNModelRunner


class RBLNMMEncoderModelRunner(RBLNModelRunner):
    """Upstream's `MMEncoderModelRunner`: the runner of an encoder-only
    instance, the encoder of an E/P split, which an EC producer becomes. Each
    step encodes the scheduled items into the encoder cache, from which the EC
    connector publishes them; the language model never runs, so there is no KV
    cache, no sampling and no model graph but the encoder's."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        assert self.encoder_cache is not None, (
            "An encoder-only instance must serve a multimodal model."
        )

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return {}

    def run_model_graphs(self) -> list[torch.Tensor]:
        # Warm-up compiles the encoder graphs alone.
        return []

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        dp_idle: bool = False,
        pinned_num_tokens_padded: int | None = None,
    ) -> ModelRunnerOutput:
        assert not dummy_run, "An encoder-only instance runs no dummy batch."
        assert self.encoder_cache is not None
        self.finish_requests(scheduler_output)
        self.add_requests(scheduler_output)
        self.update_requests(scheduler_output)
        for req_id, updates in scheduler_output.encoder_input_updates.items():
            self.encoder_cache.update_encoder_inputs(req_id, updates)
        if scheduler_output.total_num_scheduled_tokens == 0:
            return ModelRunnerOutput.with_ec_conn_output(
                self.kv_connector.no_forward(scheduler_output),
                self.ec_connector.no_forward(scheduler_output).ec_connector_output,
            )
        with self.ec_connector.maybe_get_output(
            scheduler_output
        ) as ec_connector_output:
            self.model_state.execute_mm_encoder(
                scheduler_output.scheduled_encoder_inputs
            )
        return ModelRunnerOutput.with_ec_conn_output(
            make_empty_encoder_model_runner_output(scheduler_output),
            ec_connector_output,
        )
