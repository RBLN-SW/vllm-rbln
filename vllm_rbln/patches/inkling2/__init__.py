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

from vllm_rbln.patches.inkling2.config import (
    INKLING2_ARCHITECTURES,
    Inkling2LoopMMConfig,
    Inkling2MMConfig,
)
from vllm_rbln.patches.registry import add_registration

_MODEL = "vllm_rbln.model_executor.models.inkling2:RBLNInkling2ForConditionalGeneration"


@add_registration(
    reason=(
        "Upstream's Inkling2 binds NVIDIA kernels (Triton, CUDA, FlashInfer), and "
        "vLLM before 0.35 ships neither its configs nor its quantization method. "
        "The RBLN model replaces the architectures; the vendored configs fill in "
        "only where upstream has none."
    )
)
def register_inkling2() -> None:
    from vllm.model_executor.layers.quantization import register_quantization_config
    from vllm.model_executor.models import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    from vllm_rbln.model_executor.layers.quantization.inkling2 import (
        RBLNInkling2QuantConfig,
    )

    # TODO(vllm>=0.35): delete the vendored configs; upstream registers them.
    if "inkling2_loop" not in _CONFIG_REGISTRY:
        _CONFIG_REGISTRY["inkling2"] = Inkling2MMConfig
        _CONFIG_REGISTRY["inkling2_loop"] = Inkling2LoopMMConfig
    register_quantization_config("inkling2")(RBLNInkling2QuantConfig)
    for arch in INKLING2_ARCHITECTURES:
        ModelRegistry.register_model(arch, _MODEL)
