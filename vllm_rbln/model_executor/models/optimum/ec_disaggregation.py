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

from pathlib import Path
from typing import Any

from transformers import PretrainedConfig
from vllm.config import VllmConfig

from optimum.rbln import RBLNAutoConfig
from optimum.rbln.configuration_utils import RBLNModelConfig
from optimum.rbln.modeling_base import RBLNBaseModel
from optimum.rbln.transformers.models.decoderonly.configuration_decoderonly import (
    RBLNDecoderOnlyModelConfig,
)
from vllm_rbln.utils.optimum.configuration.rbln_config import LANGUAGE_MODEL_SUBMODULES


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


def _get_ec_submodules(config_cls: type[RBLNModelConfig]) -> tuple[str, str | None]:
    """Return the vision submodule and the text submodule, if the decoder is nested."""
    submodules = config_cls.submodules
    text_submodules = [name for name in submodules if name in LANGUAGE_MODEL_SUBMODULES]
    vision_submodules = [
        name for name in submodules if name not in LANGUAGE_MODEL_SUBMODULES
    ]
    expected_text_submodules = (
        0 if issubclass(config_cls, RBLNDecoderOnlyModelConfig) else 1
    )
    if len(vision_submodules) != 1 or len(text_submodules) != expected_text_submodules:
        raise ValueError(
            f"Unsupported encoder disaggregation layout for "
            f"{config_cls.__name__}: {submodules}."
        )
    return vision_submodules[0], text_submodules[0] if text_submodules else None


def load_ec_model(
    model_cls: type[RBLNBaseModel],
    artifact_path: str,
    optimum_overrides: dict[str, Any],
    *,
    producer_only: bool,
) -> RBLNBaseModel | _ProducerOptimumModelProxy:
    if model_cls.__name__ not in (
        "RBLNQwen3VLForConditionalGeneration",
        "RBLNGemma4ForConditionalGeneration",
    ):
        raise ValueError(
            f"Encoder disaggregation is not supported for {model_cls.__name__}."
        )

    vision_submodule, text_submodule = _get_ec_submodules(
        model_cls.get_rbln_config_class()
    )
    if producer_only and text_submodule is None:
        visual_path = Path(artifact_path) / vision_submodule
        visual_config = RBLNAutoConfig.from_pretrained(visual_path)
        # Match optimum-rbln's submodule loader for vision-only HF configs.
        visual = visual_config.rbln_model_cls.from_pretrained(
            artifact_path,
            export=False,
            subfolder=vision_submodule,
            config=PretrainedConfig.from_json_file(visual_path / "config.json"),
            rbln_config=optimum_overrides.get(vision_submodule, {}),
        )
        return _ProducerOptimumModelProxy(visual, visual.rbln_config)

    disabled_submodule = text_submodule if producer_only else vision_submodule
    assert disabled_submodule is not None
    rbln_config = {
        **optimum_overrides,
        disabled_submodule: {
            **optimum_overrides.get(disabled_submodule, {}),
            "create_runtimes": False,
        },
    }
    if not producer_only and text_submodule is not None:
        # Disabling the parent projector also disables its submodules by default.
        rbln_config["create_runtimes"] = False
        rbln_config[text_submodule] = {
            **optimum_overrides.get(text_submodule, {}),
            "create_runtimes": True,
        }
    return model_cls.from_pretrained(artifact_path, rbln_config=rbln_config)
