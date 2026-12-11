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

"""Upstream's Qwen3 DSpark backbone and Markov head with RBLN attention.

Context projection is shared with DFlash; DSpark keeps its own weights,
target-state projection, vocabulary mapping and checkpoint loader.
"""

from vllm.config import VllmConfig
from vllm.model_executor.models import qwen3_dspark

from vllm_rbln.models.qwen3_dflash.model import (
    DFlashQwen3ForCausalLM,
    adapt_draft_attention,
)


class Qwen3DSparkForCausalLM(qwen3_dspark.Qwen3DSparkForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        adapt_draft_attention(self)

    process_weights_after_loading = DFlashQwen3ForCausalLM.process_weights_after_loading
    project_context_kv = DFlashQwen3ForCausalLM.project_context_kv
