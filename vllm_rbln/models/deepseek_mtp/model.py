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

"""DeepSeek's MTP draft for the RBLN model runner: upstream's, with each MTP
block built as the RBLN DeepSeek target builds its decoder layers."""

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models import deepseek_mtp

from vllm_rbln.models.deepseek_v2.model import use_rbln_layers


class DeepSeekMultiTokenPredictorLayer(deepseek_mtp.DeepSeekMultiTokenPredictorLayer):
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Upstream's without its position-0 embedding mask, whose
        position-conditional select the RBLN compiler rejects
        ([UNEXPECTED_GRAPH])."""
        assert inputs_embeds is not None
        assert not self.mtp_block.use_sequence_parallel_moe
        inputs_embeds = self.enorm(inputs_embeds)
        previous_hidden_states = self.hnorm(previous_hidden_states)
        hidden_states = self.eh_proj(
            torch.cat([inputs_embeds, previous_hidden_states], dim=-1)
        )
        hidden_states, residual = self.mtp_block(
            positions=positions, hidden_states=hidden_states, residual=None
        )
        hidden_states = residual + hidden_states
        return hidden_states, self.shared_head(hidden_states)


class DeepSeekMTP(deepseek_mtp.DeepSeekMTP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for layer in self.model.layers.values():
            layer.__class__ = DeepSeekMultiTokenPredictorLayer
            use_rbln_layers(layer.mtp_block, vllm_config)
