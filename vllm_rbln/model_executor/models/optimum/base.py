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

from vllm.config import ModelConfig
from vllm.model_executor.layers.pooler.activations import PoolerNormalize
from vllm.model_executor.layers.pooler.seqwise import (
    EmbeddingPoolerHead,
    SequencePooler,
    get_seq_pooling_method,
)

from vllm_rbln.model_executor.models.optimum_model_input import (
    ModelInputForRBLN as ModelInputForRBLN,
)


def build_embedding_pooler(model_config: ModelConfig) -> SequencePooler:
    """Pool Optimum hidden states without a sentence-transformers projector."""
    pooler_config = model_config.pooler_config
    assert pooler_config is not None
    return SequencePooler(
        pooling=get_seq_pooling_method(pooler_config.get_seq_pooling_type()),
        head=EmbeddingPoolerHead(
            head_dtype=model_config.head_dtype,
            projector=None,
            activation=PoolerNormalize(),
        ),
    )


version_error = RuntimeError(
    "Incompatible vLLM version detected. "
    "This vLLM version is not compatible with optimum-rbln. "
    "Please verify that you are using a supported version."
)
