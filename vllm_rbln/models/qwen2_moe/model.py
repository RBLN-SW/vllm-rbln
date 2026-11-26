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

"""Qwen2-MoE for the RBLN model runner: upstream's, with RBLN forwards.

Upstream builds the decoder layer's attention and MoE block with no hook to
swap them, so once upstream's model is built, the attention layer and each
sparse MoE block are made the RBLN classes, which replace `forward` only.
"""

import torch
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.models import qwen2_moe

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class Qwen2MoeSparseMoeBlock(qwen2_moe.Qwen2MoeSparseMoeBlock):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The RBLN MoE runner keeps [B, L, H], takes the router itself, and runs
        # the routed experts only, so the gated shared expert is added here.
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router=lambda x: self.gate(x)[0]
        )
        if self.shared_expert is not None:
            final_hidden_states = final_hidden_states + self.shared_expert(
                hidden_states
            )
        if self.tp_size > 1:
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states


class Qwen2MoeForCausalLM(qwen2_moe.Qwen2MoeForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            layer.self_attn.attn.__class__ = RBLNAttention
            if isinstance(layer.mlp, qwen2_moe.Qwen2MoeSparseMoeBlock):
                layer.mlp.__class__ = Qwen2MoeSparseMoeBlock
