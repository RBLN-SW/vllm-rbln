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

from vllm_rbln.patches.registry import add_registration


@add_registration(
    reason=(
        "Serve each architecture RBLN implements with its RBLN model class, "
        "which takes its KV caches and attention metadata as forward inputs."
    )
)
def register_rbln_models() -> None:
    from vllm import ModelRegistry

    from vllm_rbln.models import SUPPORTED_MODELS

    for architecture, model_cls in SUPPORTED_MODELS.items():
        ModelRegistry.register_model(architecture, model_cls)


@add_registration(
    reason=(
        "A.X K2, A.X K3 and Inkling2 are vendored here until upstream vLLM "
        "ships them. "
        "Registering their configs and MLA convertors through upstream's "
        "registries keeps the architectures resolvable the way upstream "
        "resolves every other one."
    )
)
def register_vendored_model_configs() -> None:
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from vllm_rbln.models.axk2.config import AXK2Config
    from vllm_rbln.models.axk3.config import AXK3Config
    from vllm_rbln.models.inkling2.config import Inkling2LoopMMConfig, Inkling2MMConfig
    from vllm_rbln.patches.model_arch_config import register_mla_convertor

    for model_type, config_cls in (("axk2", AXK2Config), ("axk3", AXK3Config)):
        _CONFIG_REGISTRY[model_type] = config_cls
        register_mla_convertor(model_type)
    # TODO(vllm>=0.35): delete the vendored configs; upstream registers them.
    _CONFIG_REGISTRY["inkling2"] = Inkling2MMConfig
    _CONFIG_REGISTRY["inkling2_loop"] = Inkling2LoopMMConfig
