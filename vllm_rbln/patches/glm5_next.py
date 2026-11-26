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

from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)

from vllm_rbln.patches.model_arch_config import register_convertor
from vllm_rbln.patches.registry import add_registration


class Glm5NextMTPConvertor(ModelArchConfigConvertorBase):
    def get_num_hidden_layers(self) -> int:
        return self.hf_text_config.num_nextn_predict_layers


@add_registration(
    reason=(
        "Upstream has no model arch config convertor for glm5_next_mtp, the type "
        "SpeculativeConfig gives a GLM-5.3 MTP draft, so the base convertor reports "
        "the target's num_hidden_layers as the draft's layer count. Report "
        "num_nextn_predict_layers, as upstream's DeepSeek and GLM-4 MoE MTP "
        "convertors do."
    )
)
def register_glm5_next_mtp_convertor() -> None:
    # TODO(vllm): delete once upstream registers a glm5_next_mtp convertor;
    # register_convertor raises from then on.
    register_convertor("glm5_next_mtp", Glm5NextMTPConvertor)


@add_registration(
    reason=(
        "The RBLN GLM-5.3 model is not IsHybrid (its KDA states are MambaSpec head "
        "groups on MLA latent blocks), so vLLM skips the Mamba cache setup a hybrid "
        "model gets. Mapping its architectures to MambaModelConfig gives prefix "
        "caching the 'align' mode and a Mamba block of block_size."
    )
)
def register_glm5_next_mamba_config() -> None:
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP, MambaModelConfig

    for arch in ("Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"):
        MODELS_CONFIG_MAP[arch] = MambaModelConfig
