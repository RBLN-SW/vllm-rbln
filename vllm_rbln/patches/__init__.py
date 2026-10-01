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

# NOTE(RBLN): Runtime monkey-patches applied when the RBLN plugin is loaded.

from vllm_rbln.patches.registry import (
    PatchDescriptor,
    RegistrationDescriptor,
    add_registration,
    apply_registered_patches,
    apply_registrations,
    register_patch,
)

# ruff: noqa: F401
from . import (
    afmoe,
    attention,
    ax_k1,
    axk2,
    axk3,
    compressed_tensors_config,
    compressed_tensors_moe_method,
    deepseek_mtp,
    deepseek_v2,
    deepseek_v4,
    distributed_utils,
    dynamic_kv,
    ec_connector_factory,
    engine_core,
    fp8_moe_method,
    gemma4,
    glm5_next,
    gpt_oss,
    gpt_oss_mxfp4_config,
    harmony,
    inkling,
    inkling2,
    kv_cache_ready,
    kv_connector_factory,
    kv_connector_utils,
    metrics,
    minimax_m2,
    minimax_m3,
    minimax_m3_reasoning,
    mla,
    model_arch_config,
    modelopt_mixed_config,
    models_utils,
    multi_connector,
    multiproc_executor,
    muse_glimmer,
    nan_logprobs,
    nemotron_h,
    oot,
    qwen2_moe,
    qwen3_moe,
    qwen3_next,
    rotary_embedding,
    sampler,
    speculative_config,
)

__all__ = (
    "PatchDescriptor",
    "RegistrationDescriptor",
    "add_registration",
    "apply_registered_patches",
    "apply_registrations",
    "register_patch",
)
