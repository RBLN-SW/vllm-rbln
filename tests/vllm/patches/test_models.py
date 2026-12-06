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

from vllm import ModelRegistry

from vllm_rbln.models import SUPPORTED_MODELS
from vllm_rbln.patches.models import register_rbln_models


def test_each_supported_architecture_resolves_to_its_rbln_class():
    # Upstream registers most of these names itself, so a missed registration
    # serves upstream's CUDA-shaped model rather than failing.
    register_rbln_models()
    for architecture, model_cls in SUPPORTED_MODELS.items():
        registered = ModelRegistry.models[architecture]
        assert f"{registered.module_name}:{registered.class_name}" == model_cls
