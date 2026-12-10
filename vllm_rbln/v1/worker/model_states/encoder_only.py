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

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.utils import AttentionGroup

from vllm_rbln.v1.worker.attn_utils import KVCaches
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.model_states.default import DefaultModelState

# What a padded key adds to its attention score.
_MASKED_KEY_BIAS = -30000.0


@dataclass
class EncoderOnlyAttentionMetadata:
    # [num_reqs, 1, 1, query_len], on the device: 0 at a request's tokens.
    key_bias: torch.Tensor
    # Read by the graph dispatcher, as every RBLN attention metadata's.
    is_prefill: bool


class EncoderOnlyModelState(DefaultModelState):
    """A BERT-style encoder, as upstream's state of the same name: a request's
    whole prompt runs in one step under bidirectional attention, with no KV
    cache. No KV cache group holds its layers, so the runner neither builds nor
    stages their metadata; this state does both.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.layer_names = [
            name
            for name, layer in get_layers_from_vllm_config(
                vllm_config, Attention
            ).items()
            if layer.attn_type == AttentionType.ENCODER_ONLY
        ]
        # One device buffer a graph shape, which the graph takes as an input.
        self.key_bias: dict[tuple[int, int], torch.Tensor] = {}

    def prepare_attn(
        self,
        input_batch: InputBatch,
        block_tables: tuple[np.ndarray, ...],
        attn_groups: list[list[AttentionGroup]],
        kv_caches: KVCaches,
    ) -> dict[str, Any]:
        shape = (
            input_batch.num_reqs_after_padding,
            input_batch.query_len_after_padding,
        )
        key_bias = torch.full(
            (shape[0], 1, 1, shape[1]), _MASKED_KEY_BIAS, dtype=self.model_config.dtype
        )
        for i, num_tokens in enumerate(input_batch.num_scheduled_tokens.tolist()):
            key_bias[i, :, :, :num_tokens] = 0
        if shape not in self.key_bias:
            self.key_bias[shape] = torch.empty_like(key_bias, device=self.device)
        self.key_bias[shape].copy_(key_bias)
        metadata = EncoderOnlyAttentionMetadata(
            self.key_bias[shape], is_prefill=not input_batch.decode_graph_eligible
        )
        return dict.fromkeys(self.layer_names, metadata)
