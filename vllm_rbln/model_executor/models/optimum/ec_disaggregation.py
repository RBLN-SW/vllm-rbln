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

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from transformers import PretrainedConfig
from vllm.config import VllmConfig

from optimum.rbln.modeling_base import RBLNBaseModel
from vllm_rbln.utils.optimum.configuration.compile_config import merge_overrides

if TYPE_CHECKING:
    from optimum.rbln import RBLNQwen3VLForConditionalGeneration

_QWEN3_VL_MODEL = "RBLNQwen3VLForConditionalGeneration"

_EC_RUNTIME_OVERRIDES: dict[str, dict[str, dict[str, Any]]] = {
    _QWEN3_VL_MODEL: {
        "consumer": {"visual": {"create_runtimes": False}},
    },
    "RBLNGemma4ForConditionalGeneration": {
        "producer": {"language_model": {"create_runtimes": False}},
        "consumer": {
            "create_runtimes": False,
            "vision_tower": {"create_runtimes": False},
            "language_model": {"create_runtimes": True},
        },
    },
}


def is_ec_producer_only(vllm_config: VllmConfig) -> bool:
    ec = getattr(vllm_config, "ec_transfer_config", None)
    return ec is not None and ec.is_ec_producer and not ec.is_ec_consumer


class _ProducerOptimumModelProxy:
    """Represent a producer whose only loaded component is its vision encoder."""

    def __init__(self, visual: Any, rbln_config: Any) -> None:
        self.visual = visual
        self.rbln_config = rbln_config

    def get_kvcache_num_blocks(self) -> int:
        return getattr(self.rbln_config, "kvcache_num_blocks", 1)

    def get_attn_impl(self) -> None:
        return None


def load_ec_model(
    model_cls: type[RBLNBaseModel],
    artifact_path: str,
    optimum_overrides: dict[str, Any],
    *,
    producer_only: bool,
) -> RBLNBaseModel | _ProducerOptimumModelProxy:
    model_name = model_cls.__name__
    if model_name not in _EC_RUNTIME_OVERRIDES:
        raise ValueError(f"Encoder disaggregation is not supported for {model_name}.")

    if model_name == _QWEN3_VL_MODEL and producer_only:
        qwen3_vl_cls = cast("type[RBLNQwen3VLForConditionalGeneration]", model_cls)
        visual_path = Path(artifact_path) / "visual"
        visual_overrides = dict(optimum_overrides.get("visual", {}))
        if "device" in optimum_overrides:
            visual_overrides.setdefault("device", optimum_overrides["device"])
        # Match optimum-rbln's submodule loader for vision-only HF configs.
        visual = qwen3_vl_cls.load_visual_encoder(
            artifact_path,
            export=False,
            config=PretrainedConfig.from_json_file(visual_path / "config.json"),
            rbln_config=visual_overrides,
        )
        return _ProducerOptimumModelProxy(visual, visual.rbln_config)

    role = "producer" if producer_only else "consumer"
    runtime_overrides = _EC_RUNTIME_OVERRIDES[model_name][role]
    rbln_config = deepcopy(optimum_overrides)
    merge_overrides(rbln_config, deepcopy(runtime_overrides))
    return model_cls.from_pretrained(artifact_path, rbln_config=rbln_config)
