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
"""EXAONE-4 for the RBLN model runner: upstream's, with an RBLN attention layer.

Upstream's `Exaone4Attention` builds its `Attention` with no hook to swap it, so
once upstream's model is built, each attention layer is made an
`RBLNAttention`, which replaces `forward` only. EXAONE-4.5 builds its language
model through the registry, so it gets the swap from here.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models import exaone4

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class Exaone4ForCausalLM(exaone4.Exaone4ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            layer.self_attn.attn.__class__ = RBLNAttention
