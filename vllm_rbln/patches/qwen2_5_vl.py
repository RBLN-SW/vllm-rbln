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

from vllm_rbln.patches.registry import add_registration


@add_registration(
    reason=(
        "Upstream's Qwen2.5-VL merges image embeddings outside forward() and runs "
        "its vision tower with cu_seqlens window and full attention; the RBLN class "
        "merges them inside the compiled graph and compiles the tower at fixed "
        "patch buckets, with window attention as a mask."
    )
)
def register_qwen2_5_vl() -> None:
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(
        "Qwen2_5_VLForConditionalGeneration",
        "vllm_rbln.model_executor.models.qwen2_5_vl:"
        "RBLNQwen2_5_VLForConditionalGeneration",
    )
