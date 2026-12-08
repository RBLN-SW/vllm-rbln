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
"""Qwen2-VL for the RBLN model runner: upstream's model over the RBLN language
model it builds through the registry, with a compiled vision encoder.

The vision tower runs as Qwen2.5-VL's does, one image or video temporal patch
a run at fixed token budgets, with full attention in every block.
"""

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.model_executor.models import qwen2_vl
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems

from vllm_rbln.models.interfaces import EncoderInput, SupportsRBLNEncoderGraph
from vllm_rbln.models.qwen2_5_vl.model import (
    image_frame_tokens,
    qwen_vision_blocks,
    qwen_vl_encoder_token_budgets,
    refuse_frames_above_budget,
    rotary_rows,
)


class _RBLNQwen2VisionEncoder(nn.Module):
    """Run Qwen2-VL's vision transformer on one frame, with padded keys
    masked."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        self.blocks = qwen_vision_blocks(visual)
        proj = visual.patch_embed.proj
        self.patch_weight = proj.weight.view(proj.weight.shape[0], -1)
        self.patch_bias = proj.bias

    def forward(
        self,
        patches: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            patches: [N, C * T * P * P] the frame's patches, padded to N rows
            cos, sin: [N, head_dim / 2] the 2-D rotary embedding
            key_bias: [1, 1, N] 0 on the frame's patches, -30000 on the padding

        Returns:
            [N / merge**2, out_hidden]
        """
        x = F.linear(patches, self.patch_weight, self.patch_bias)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        for block in self.blocks:
            x = block(x, cos, sin, key_bias)
        return self.visual.merger(x)


class RBLNQwen2VLMultiModalProcessor(qwen2_vl.Qwen2VLMultiModalProcessor):
    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        refuse_frames_above_budget(self.info, outputs, image_frame_tokens)
        return outputs


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen2VLMultiModalProcessor,
    info=qwen2_vl.Qwen2VLProcessingInfo,
    dummy_inputs=qwen2_vl.Qwen2VLDummyInputsBuilder,
)
class Qwen2VLForConditionalGeneration(
    qwen2_vl.Qwen2VLForConditionalGeneration, SupportsRBLNEncoderGraph
):
    # The compiled vision encoder takes the patches normalized, as the
    # processor emits them when the device does not normalize.
    supports_mm_device_do_normalize = False

    # The encoder graph manager's: item specs and selection are upstream's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        return qwen_vl_encoder_token_budgets(vllm_config, image_frame_tokens)

    def get_rbln_encoder_module(self) -> nn.Module:
        return _RBLNQwen2VisionEncoder(self.visual)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        visual = self.visual
        num_patches = token_budget * visual.spatial_merge_size**2
        patch_dim = math.prod(visual.patch_embed.proj.weight.shape[1:])
        rotary_dim = visual.blocks[0].attn.hidden_size_per_attention_head // 2
        return [
            EncoderInput(
                "patches",
                (num_patches, patch_dim),
                axis=0,
                pad=0.0,
                use_registered_host_buffer=True,
            ),
            EncoderInput("cos", (num_patches, rotary_dim), axis=0, pad=1.0),
            EncoderInput("sin", (num_patches, rotary_dim), axis=0, pad=0.0),
            EncoderInput(
                "key_bias",
                (1, 1, num_patches),
                axis=2,
                pad=-30000.0,
                allow_prefix_copy=False,
            ),
        ]

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """Each temporal patch of the item is a frame of its own, as the RBLN
        encoder keeps attention inside one."""
        ((_, h, w),) = self._get_grid_thw_by_modality(mm_kwargs)
        cos, sin = rotary_rows(self.visual, h, w)
        key_bias = torch.zeros(1, 1, h * w)
        return [
            [frame, cos, sin, key_bias]
            for frame in self._get_pixel_values_by_modality(mm_kwargs).split(h * w)
        ]
