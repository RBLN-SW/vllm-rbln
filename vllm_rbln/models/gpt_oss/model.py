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
"""gpt-oss for the RBLN model runner: upstream's, with an RBLN attention layer.

The attention layer upstream builds is made an `RBLNAttention`, and the MLP,
the block and the model are swapped in through upstream's `attention_cls`,
`mlp_cls` and `block_cls` hooks. `GptOssForCausalLM` builds its model with no
hook, so its `__init__` is upstream's with this module's `GptOssModel`.
"""

import torch
from torch import nn
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models import gpt_oss
from vllm.model_executor.models.utils import maybe_prefix

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class OAIAttention(gpt_oss.OAIAttention):
    def _build_attention(
        self,
        config,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> Attention:
        attn = super()._build_attention(config, cache_config, quant_config, prefix)
        # RBLNAttention only replaces forward, so the built layer is kept.
        attn.__class__ = RBLNAttention
        return attn


class MLPBlock(gpt_oss.MLPBlock):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The RBLN MoE runner takes the router itself, to route after the RBLN
        # DP multicast, and leaves the TP all-reduce to the block.
        hidden_states = self.experts(hidden_states=hidden_states, router=self.router)
        if get_tensor_model_parallel_world_size() > 1:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return hidden_states


class TransformerBlock(gpt_oss.TransformerBlock):
    attention_cls = OAIAttention
    mlp_cls = MLPBlock


class GptOssModel(gpt_oss.GptOssModel):
    block_cls = TransformerBlock


class GptOssForCausalLM(gpt_oss.GptOssForCausalLM):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.model = GptOssModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
