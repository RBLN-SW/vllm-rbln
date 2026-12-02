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
"""Qwen3.5 (Qwen3_5ForConditionalGeneration, and its MoE member
Qwen3_5MoeForConditionalGeneration) on the vllm model path: Qwen3-VL's RBLN
vision tower and in-graph merge over a GatedDeltaNet language model."""

from collections.abc import Iterable
from typing import ClassVar

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeProcessingInfo,
    Qwen3_5ProcessingInfo,
)
from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MoeMTP, Qwen3_5MTP
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_rbln.model_executor.models.qwen3_vl import (
    RBLNQwen3VLForConditionalGeneration,
    RBLNQwen3VLMultiModalProcessor,
)
from vllm_rbln.v1.attention.backends.gdn_attn import grouped_qkv_rows


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
    info=Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class RBLNQwen3_5ForConditionalGeneration(
    RBLNQwen3VLForConditionalGeneration, Qwen3_5ForConditionalGeneration
):
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        # The checkpoint's [q | k | v] rows in key-head groups, the order the
        # GatedDeltaNet conv runs them in (RBLNQwenGatedDeltaNetAttention).
        for layer in self.language_model.model.layers:
            attn = getattr(layer, "linear_attn", None)
            if attn is None:
                continue
            rows = grouped_qkv_rows(
                attn.num_k_heads // attn.tp_size,
                attn.num_v_heads // attn.num_k_heads,
                attn.head_k_dim,
            )
            for weight in (attn.in_proj_qkvz.weight, attn.conv1d.weight):
                weight.data[: rows.numel()] = weight.data[rows]
            # Block-quantized: a head is whole rows of scales, which move along.
            scale = getattr(attn.in_proj_qkvz, "weight_scale_inv", None)
            if scale is not None:
                block_rows = attn.in_proj_qkvz.weight_block_size[0]
                assert attn.head_k_dim % block_rows == 0, (attn.head_k_dim, block_rows)
                scale_rows = rows[::block_rows] // block_rows
                scale.data[: scale_rows.numel()] = scale.data[scale_rows]
        return loaded

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype]:
        return (vllm_config.model_config.dtype,)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...]]:
        model_config = vllm_config.model_config
        text_config = model_config.hf_text_config
        return (
            (
                text_config.linear_num_value_heads
                // vllm_config.parallel_config.tensor_parallel_size,
                text_config.linear_key_head_dim,
                text_config.linear_value_head_dim,
            ),
        )


class RBLNQwen3_5MTP(Qwen3_5MTP):
    """Upstream's drafter with its layers numbered past the target's: the runner
    orders the KV caches by the number in a layer's name, one layer a number."""

    supports_rbln_multimodal_embeddings: ClassVar[bool] = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        layers = vllm_config.compilation_config.static_forward_context
        start = self.model.mtp_start_layer_idx
        for idx, layer in enumerate(self.model.layers):
            attn = layer.self_attn.attn
            del layers[attn.layer_name]
            attn.layer_name = attn.layer_name.replace(
                f".layers.{idx}.", f".layers.{start + idx}."
            )
            layers[attn.layer_name] = attn


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
    info=Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class RBLNQwen3_5MoeForConditionalGeneration(
    RBLNQwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration
):
    """The MoE member (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B): upstream's MoE model
    with the RBLN additions of the dense one. The MRO runs the RBLN __init__
    and weight regrouping over upstream's MoE constructor and loader."""


class RBLNQwen3_5MoeMTP(RBLNQwen3_5MTP, Qwen3_5MoeMTP):
    """Upstream's MoE drafter, numbered past the target's layers as the dense one."""
