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

from typing import Any

import torch
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from vllm_rbln.patches.inkling2.config import INKLING2_ARCHITECTURES

_COMPUTE_DTYPES = ("float32", "bfloat16", "mxfp8", "nvfp4")
_CONFIG_FILE = "hf_quant_config.json"


class RBLNInkling2QuantConfig(QuantizationConfig):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        # vLLM before 0.35 hands over config.json's ModelOpt stub, which has no
        # "model" key; maybe_update_config then reads the file.
        self.mxfp8_weights: set[str] | None = None
        if "model" in config:
            self._read(config)

    def _read(self, config: dict[str, Any]) -> None:
        self.mxfp8_weights = set()
        for group in config["model"]["parameter_groups"]:
            compute = group["compute_dtype"]
            if compute not in _COMPUTE_DTYPES:
                raise ValueError(f"Unsupported Inkling2 compute dtype: {compute}")
            if compute == "mxfp8":
                self.mxfp8_weights.update(group["tensors"])

    @classmethod
    def get_name(cls) -> str:
        return "inkling2"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return [_CONFIG_FILE]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RBLNInkling2QuantConfig":
        return cls(config)

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> str | None:
        # The released checkpoints also declare a ModelOpt quantization_config.
        architectures = getattr(hf_config, "architectures", None) or []
        if INKLING2_ARCHITECTURES & set(architectures):
            return "inkling2"
        return None

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: Any = None,
        revision: str | None = None,
    ) -> None:
        if self.mxfp8_weights is None:
            config = get_hf_file_to_dict(_CONFIG_FILE, model_name, revision)
            if config is None:
                raise ValueError(f"{model_name} has no {_CONFIG_FILE}")
            self._read(config)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        return None

    def is_mxfp8_layer(self, layer_id: int) -> bool:
        assert self.mxfp8_weights is not None
        name = f"model.llm.layers.{layer_id}.mlp.experts.w13_weight"
        return name in self.mxfp8_weights
