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

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM
from vllm.model_executor.models.nemotron_h_mtp import NemotronHMTP


class RBLNNemotronHForCausalLM(NemotronHForCausalLM):
    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype]:
        return (vllm_config.model_config.dtype,)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...]]:
        hf_config = vllm_config.model_config.hf_config
        return (
            (
                hf_config.mamba_num_heads
                // vllm_config.parallel_config.tensor_parallel_size,
                hf_config.ssm_state_size,
                hf_config.mamba_head_dim,
            ),
        )


class RBLNNemotronHMTP(NemotronHMTP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        layers = vllm_config.compilation_config.static_forward_context
        start = self.model.mtp_start_layer_idx
        for idx, layer in self.model.layers.items():
            attn = getattr(layer.mixer, "attn", None)
            if attn is None:
                continue
            del layers[attn.layer_name]
            attn.layer_name = attn.layer_name.replace(
                f".layers.{idx}.", f".layers.{start + int(idx)}."
            )
            layers[attn.layer_name] = attn

    @staticmethod
    def _find_quant_config(*args, **kwargs):
        # Dynamo builds a module proxy with a bare `__new__(cls)`, which upstream's
        # version asserts against; that copy needs no quant config.
        if kwargs.get("vllm_config") is None:
            return None
        return NemotronHMTP._find_quant_config(*args, **kwargs)
