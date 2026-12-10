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

"""XLM-RoBERTa encoders for the RBLN model runner: upstream's, with an RBLN
encoder-only attention layer.

Upstream's `BertSelfAttention` builds its `EncoderOnlyAttention` with no hook
to swap it, so once upstream's model is built, each attention layer is made an
`RBLNEncoderOnlyAttention`, which replaces `forward` only.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models import bert, roberta

from vllm_rbln.model_executor.layers.attention import RBLNEncoderOnlyAttention


def _swap_attention(model: bert.BertModel) -> None:
    for layer in model.encoder.layer:
        layer.attention.self.attn.__class__ = RBLNEncoderOnlyAttention


class RobertaEmbeddingModel(roberta.RobertaEmbeddingModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _swap_attention(self.model)


class RobertaForSequenceClassification(roberta.RobertaForSequenceClassification):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        _swap_attention(self.roberta)
