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
import torch.nn as nn
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm_rbln.v1.worker.model_states.interface import ModelState


def init_model_state(
    vllm_config: VllmConfig,
    model: nn.Module,
    encoder_cache: EncoderCache | None,
    device: torch.device,
) -> ModelState:
    # As upstream, a model may name its own state.
    if hasattr(model, "get_model_state_cls"):
        cls = model.get_model_state_cls()
        # An upstream model names upstream's GPU state, which cannot run here.
        assert issubclass(cls, ModelState), f"{cls.__qualname__} is not an RBLN state"
    elif any(
        layer.attn_type == AttentionType.ENCODER_ONLY
        for layer in get_layers_from_vllm_config(vllm_config, Attention).values()
    ):
        from vllm_rbln.v1.worker.model_states.encoder_only import (
            EncoderOnlyModelState,
        )

        cls = EncoderOnlyModelState
    elif vllm_config.model_config.is_hybrid:
        from vllm_rbln.v1.worker.model_states.mamba_hybrid import (
            RBLNMambaHybridModelState,
        )

        cls = RBLNMambaHybridModelState
    else:
        from vllm_rbln.v1.worker.model_states.default import DefaultModelState

        cls = DefaultModelState
    return cls(vllm_config, model, encoder_cache, device)
