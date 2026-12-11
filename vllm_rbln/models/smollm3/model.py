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

"""SmolLM3 for the RBLN model runner: RBLN's Llama with NoPE layers.

Upstream serves SmolLM3 through its Transformers modeling backend only. The
architecture is Llama, weight names included, except that
`config.no_rope_layers` marks the layers whose attention skips the rotary
embedding (every fourth by default), so the attention here honours that flag.
"""

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models import llama
from vllm.model_executor.models.utils import extract_layer_index

from vllm_rbln.models.llama.model import LlamaAttention


class SmolLM3Attention(LlamaAttention):
    def __init__(self, config, *args, prefix: str = "", **kwargs) -> None:
        super().__init__(config, *args, prefix=prefix, **kwargs)
        self.use_rope = bool(config.no_rope_layers[extract_layer_index(prefix)])

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.use_rope:
            q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class SmolLM3DecoderLayer(llama.LlamaDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "", config=None) -> None:
        super().__init__(
            vllm_config, prefix, config=config, attn_layer_type=SmolLM3Attention
        )


class SmolLM3ForCausalLM(llama.LlamaForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, layer_type=SmolLM3DecoderLayer
        )
