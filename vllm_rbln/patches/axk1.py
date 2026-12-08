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
from vllm_rbln.patches.registry import add_registration, register_patch


@register_patch(
    target="vllm.model_executor.models.AXK1.AXK1MLP",
    reason=(
        "Upstream merges an MLP's gate and up into one gate_up_proj, which "
        "rebel_compiler could not convert under the weight-only fp8 linear "
        "kernel's dequantize-then-linear when A.X-K1 was brought up. The decoder "
        "layer and the MoE block build AXK1MLP by name with no hook, so the split "
        "MLP replaces the symbol. TODO: drop once rebel_compiler converts the "
        "merged form."
    ),
    build=True,
)
def _build_axk1_mlp():
    from vllm_rbln.models.axk1.model import AXK1MLP

    return AXK1MLP


@add_registration(
    reason=(
        "SKT's A.X-K1 checkpoints say model_type AXK1 and load their own config "
        "class under trust_remote_code, while upstream lists its MLA model types "
        "in lowercase (vllm#49727), so the model would build without MLA and "
        "cache K/V per head. Register the checkpoint's spelling as an MLA type. "
        "TODO: drop once the checkpoints ship model_type axk1."
    )
)
def register_axk1_mla_convertor() -> None:
    register_mla_convertor("AXK1")
