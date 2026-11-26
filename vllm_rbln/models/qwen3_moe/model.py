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
"""Qwen3-MoE for the RBLN model runner: upstream's, with RBLN forwards.

Upstream builds the decoder layer's attention and MoE block with no hook to
swap them, so once upstream's model is built, the attention layer and each
sparse MoE block are made the RBLN classes, which replace `forward` only.
"""

import torch
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.models import qwen3_moe

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class Qwen3MoeSparseMoeBlock(qwen3_moe.Qwen3MoeSparseMoeBlock):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The RBLN MoE runner keeps [B, L, H] and takes the router itself, to
        # route after the RBLN DP multicast. Under EP each rank holds its own
        # experts' share, so the TP all-reduce also sums across experts.
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router=lambda x: self.gate(x)[0]
        )
        if self.tp_size > 1:
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states


class Qwen3MoeForCausalLM(qwen3_moe.Qwen3MoeForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_text_config
        if getattr(config, "shared_expert_intermediate_size", 0) > 0:
            raise NotImplementedError(
                "RBLN Qwen3-MoE does not support shared experts yet."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            layer.self_attn.attn.__class__ = RBLNAttention
            if isinstance(layer.mlp, qwen3_moe.Qwen3MoeSparseMoeBlock):
                layer.mlp.__class__ = Qwen3MoeSparseMoeBlock
