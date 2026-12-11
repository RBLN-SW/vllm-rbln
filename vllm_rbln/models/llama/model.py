# Copyright 2025 Rebellions Inc. All rights reserved.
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
"""Llama for the RBLN model runner: upstream's, with an RBLN attention layer.

Upstream's `LlamaAttention` builds its `Attention` with no hook to swap it, so
the built layer is made an `RBLNAttention`; the decoder layer, the model and
the head are upstream's, reached through their `attn_layer_type` and
`layer_type` hooks.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models import llama
from vllm.v1.attention.backend import AttentionType

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class LlamaAttention(llama.LlamaAttention):
    def __init__(
        self, config, *args, attn_type: str = AttentionType.DECODER, **kwargs
    ) -> None:
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                f"RBLN Llama supports decoder attention only, got {attn_type}."
            )
        if "sliding_attention" in (getattr(config, "layer_types", None) or ()):
            raise NotImplementedError(
                "RBLN Llama does not support sliding-window attention layers yet."
            )
        super().__init__(config, *args, attn_type=attn_type, **kwargs)
        # RBLNAttention only replaces forward, so the built layer is kept.
        self.attn.__class__ = RBLNAttention


class LlamaDecoderLayer(llama.LlamaDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "", config=None) -> None:
        super().__init__(
            vllm_config, prefix, config=config, attn_layer_type=LlamaAttention
        )


class LlamaForCausalLM(llama.LlamaForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config, prefix=prefix, layer_type=LlamaDecoderLayer
        )
