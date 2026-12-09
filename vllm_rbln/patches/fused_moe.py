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

import functools

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig

from vllm_rbln.patches import register_patch


@register_patch(
    target="vllm.model_executor.layers.fused_moe.config.FusedMoEConfig.__post_init__",
    reason=(
        "Upstream refuses a non-gated activation (Nemotron-H's relu2_no_mul) on "
        "any platform but CUDA, XPU and ROCm, while RBLN's custom_moe runs it "
        "with no gate weight. is_act_and_mul is read off the activation, so "
        "upstream's body runs under a gated one, whose only other branch reads "
        "the ROCm AITER flags, off on RBLN."
    ),
    build=True,
)
def _build_post_init():
    original = FusedMoEConfig.__post_init__

    @functools.wraps(original)
    def __post_init__(self: FusedMoEConfig) -> None:
        activation = self.activation
        if activation.is_gated:
            original(self)
            return
        self.activation = MoEActivation.SILU
        try:
            original(self)
        finally:
            self.activation = activation

    return __post_init__
