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
"""Qwen3-VL-MoE for the RBLN model runner: Qwen3-VL's path over upstream's
MoE constructor, which builds the language model itself.

Upstream builds the decoder layer's attention and MoE block with no hook to
swap them, so once the model is built, the attention layer and each sparse MoE
block are made the RBLN classes, and the layers take their deepstack level
inside their own region as the dense model's do.
"""

import torch
from vllm.model_executor.models import qwen3_moe, qwen3_vl, qwen3_vl_moe
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.qwen3_moe.model import Qwen3MoeSparseMoeBlock
from vllm_rbln.models.qwen3_vl.model import (
    Qwen3VLForConditionalGeneration,
    RBLNQwen3VLMultiModalProcessor,
    add_deepstack_level,
    deepstack_forward,
)


class _RBLNQwen3VLMoeDecoderLayer(qwen3_vl_moe.Qwen3VLMoeDecoderLayer):
    """Upstream's MoE layer, adding its deepstack level inside its own region
    (see the dense _RBLNQwen3VLDecoderLayer)."""

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        deepstack: torch.Tensor | None = None,
        deepstack_row: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states, residual = super().forward(positions, hidden_states, residual)
        return add_deepstack_level(hidden_states, deepstack, deepstack_row), residual


class _RBLNQwen3MoeLLMModel(qwen3_vl_moe.Qwen3MoeLLMModel):
    """Upstream's MoE language model, taking the stacked deepstack levels for
    its _RBLNQwen3VLMoeDecoderLayer layers (see the dense _RBLNQwen3LLMModel)."""

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: torch.Tensor | IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if not isinstance(deepstack_input_embeds, torch.Tensor):
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                deepstack_input_embeds,
            )
        return deepstack_forward(self, positions, inputs_embeds, deepstack_input_embeds)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
    info=qwen3_vl_moe.Qwen3VLMoeProcessingInfo,
    dummy_inputs=qwen3_vl.Qwen3VLDummyInputsBuilder,
)
class Qwen3VLMoeForConditionalGeneration(
    Qwen3VLForConditionalGeneration, qwen3_vl_moe.Qwen3VLMoeForConditionalGeneration
):
    def use_rbln_layers(self) -> None:
        model = self.language_model.model
        layers = model.layers[model.start_layer : model.end_layer]
        for layer in layers:
            layer.self_attn.attn.__class__ = RBLNAttention
            if isinstance(layer.mlp, qwen3_moe.Qwen3MoeSparseMoeBlock):
                layer.mlp.__class__ = Qwen3MoeSparseMoeBlock
        if self.use_deepstack:
            model.__class__ = _RBLNQwen3MoeLLMModel
            for layer in layers:
                layer.__class__ = _RBLNQwen3VLMoeDecoderLayer
