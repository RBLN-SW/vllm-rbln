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

from types import SimpleNamespace

import pytest
from vllm import ModelRegistry
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.model_arch_config_convertor import (
    MODEL_ARCH_CONFIG_CONVERTORS,
)

from vllm_rbln.models import SUPPORTED_MODELS
from vllm_rbln.patches.axk1 import register_axk1_mla_convertor
from vllm_rbln.patches.model_arch_config import KvLoraRankMLAConvertor
from vllm_rbln.patches.models import (
    register_rbln_models,
    register_vendored_model_configs,
)


def test_each_supported_architecture_resolves_to_its_rbln_class():
    # Upstream registers most of these names itself, so a missed registration
    # serves upstream's CUDA-shaped model rather than failing.
    register_rbln_models()
    for architecture, model_cls in SUPPORTED_MODELS.items():
        registered = ModelRegistry.models[architecture]
        assert f"{registered.module_name}:{registered.class_name}" == model_cls


@pytest.mark.parametrize("model_type", ["axk2", "axk3"])
def test_vendored_model_registers_its_config_and_mla_convertor(model_type, monkeypatch):
    # MLA-ness is decided at config time from a model_type tuple upstream owns;
    # the registration hands vLLM a convertor instead of patching the base one.
    monkeypatch.delitem(_CONFIG_REGISTRY, model_type, raising=False)
    monkeypatch.delitem(MODEL_ARCH_CONFIG_CONVERTORS, model_type, raising=False)

    register_vendored_model_configs()

    assert _CONFIG_REGISTRY[model_type].model_type == model_type
    convertor_cls = MODEL_ARCH_CONFIG_CONVERTORS[model_type]
    assert convertor_cls is KvLoraRankMLAConvertor
    config = SimpleNamespace(model_type=model_type, kv_lora_rank=512)
    assert convertor_cls(config, config).is_deepseek_mla()


def test_the_axk1_checkpoint_model_type_is_an_mla_model(monkeypatch):
    # SKT's checkpoints spell the type AXK1; upstream's MLA tuple has axk1.
    monkeypatch.delitem(MODEL_ARCH_CONFIG_CONVERTORS, "AXK1", raising=False)

    register_axk1_mla_convertor()

    config = SimpleNamespace(model_type="AXK1", kv_lora_rank=512)
    assert MODEL_ARCH_CONFIG_CONVERTORS["AXK1"](config, config).is_deepseek_mla()
