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

from vllm_rbln.patches.model_arch_config import register_mla_convertor
from vllm_rbln.patches.registry import add_registration

ARCH = "AXK2ForCausalLM"
MODEL_TYPE = "axk2"


@add_registration(
    reason=(
        "A.X K2 is vendored here until upstream vLLM ships it. Registering its "
        "config and MLA convertor through upstream's registries keeps the "
        "architecture resolvable the way upstream resolves every other one."
    )
)
def register_axk2() -> None:
    from vllm.model_executor.models import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from vllm_rbln.models import SUPPORTED_MODELS
    from vllm_rbln.models.axk2.config import AXK2Config

    # Once upstream registers the architecture our copy would shadow it, so fail
    # loudly to get this vendored path removed instead of silently overriding it.
    registered = ModelRegistry.models.get(ARCH)
    if registered is not None and (
        f"{registered.module_name}:{registered.class_name}" != SUPPORTED_MODELS[ARCH]
    ):
        raise RuntimeError(
            "upstream vLLM now ships the axk2 architecture; delete "
            "vllm_rbln/models/axk2/ and this registration."
        )

    _CONFIG_REGISTRY[MODEL_TYPE] = AXK2Config
    # Upstream decides MLA-ness from a hardcoded model_type tuple; register the
    # convertor that answers for this model instead of patching the base one.
    register_mla_convertor(MODEL_TYPE)


__all__ = ["ARCH", "MODEL_TYPE"]
