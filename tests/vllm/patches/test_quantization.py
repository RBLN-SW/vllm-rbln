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

import pickle

from vllm.model_executor.layers.quantization import get_quantization_config

from vllm_rbln.patches.quantization import register_rbln_fp8_config


def test_the_fp8_config_pickles_to_reach_a_spawned_engine_core():
    register_rbln_fp8_config()
    config_cls = get_quantization_config("fp8")
    assert config_cls.__name__ == "RBLNFp8Config"
    assert pickle.loads(pickle.dumps(config_cls)) is config_cls
