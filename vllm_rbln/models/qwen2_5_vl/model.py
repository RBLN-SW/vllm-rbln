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
"""Qwen2.5-VL for the RBLN model runner: upstream's model over the RBLN
language model it builds through the registry, with a compiled vision encoder.

The vision tower runs as its own compiled graph at fixed token budgets, one
image or video temporal patch a run, its rotary embedding built on the host
and a key mask hiding the padding. Window attention is a mask the graph builds
from each patch's window id, so the patches keep the processor's order and the
merger reads them as upstream does once it has undone its window order.
"""

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.model_executor.models import qwen2_5_vl
from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems

from vllm_rbln.models.interfaces import EncoderInput, SupportsRBLNEncoderGraph
from vllm_rbln.models.vision import (
    qwen_vision_blocks,
    qwen_vl_encoder_token_budgets,
    refuse_frames_above_budget,
)


def image_frame_tokens(info: Qwen2VLProcessingInfo, modality: str, seq_len: int) -> int:
    # Upstream's video bound covers a whole clip; a frame is held to an image's.
    return info.get_max_image_tokens()


def rotary_rows(visual: nn.Module, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The 2-D rotary cos and sin of one frame's patches in the processor's
    order: each merge unit's patches together, row and column interleaved."""
    merge = visual.spatial_merge_size
    rows = torch.arange(h).unsqueeze(1).expand(-1, w)
    cols = torch.arange(w).unsqueeze(0).expand(h, -1)
    pos_ids = torch.stack(
        [
            x.reshape(h // merge, merge, w // merge, merge)
            .permute(0, 2, 1, 3)
            .flatten()
            for x in (rows, cols)
        ],
        dim=-1,
    )
    cos_table, sin_table = visual.rotary_pos_emb.get_cos_sin(max(h, w))
    return cos_table.cpu()[pos_ids].flatten(1), sin_table.cpu()[pos_ids].flatten(1)


def window_ids(visual: nn.Module, h: int, w: int) -> torch.Tensor:
    """Each patch's window, in the processor's order. Upstream's window index
    lists the merge units window by window, with the windows' ends."""
    unit = visual.spatial_merge_size**2
    order, ends = visual.get_window_index_thw(1, h, w)
    lengths = torch.diff(ends, prepend=ends.new_zeros(1)).long() // unit
    ids = torch.empty(order.numel(), dtype=torch.int32)
    ids[order] = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32), lengths
    )
    return ids.repeat_interleave(unit)


class _RBLNQwen2_5_VisionEncoder(nn.Module):
    """Run Qwen2.5-VL's vision transformer on one frame in the processor's
    order, with padded keys masked and window attention as a mask on the
    patches' window ids."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        self.blocks = qwen_vision_blocks(visual)
        self.full_attention = set(visual.fullatt_block_indexes)
        proj = visual.patch_embed.proj
        self.patch_weight = proj.weight.view(proj.weight.shape[0], -1)
        self.patch_bias = proj.bias

    def forward(
        self,
        patches: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
        window_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            patches: [N, C * T * P * P] the frame's patches, padded to N rows
            cos, sin: [N, head_dim / 2] the 2-D rotary embedding
            key_bias: [1, 1, N] 0 on the frame's patches, -30000 on the padding
            window_ids: [N] the window each patch belongs to

        Returns:
            [N / merge**2, out_hidden]
        """
        x = F.linear(patches, self.patch_weight, self.patch_bias)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        same_window = window_ids.unsqueeze(1) == window_ids.unsqueeze(0)
        window_bias = torch.where(same_window, key_bias, -30000.0)
        # The same shape as window_bias, so every block runs one body.
        full_bias = key_bias + torch.zeros_like(window_bias)
        for idx, block in enumerate(self.blocks):
            x = block(
                x, cos, sin, full_bias if idx in self.full_attention else window_bias
            )
        return self.visual.merger(x)


class RBLNQwen2_5_VLMultiModalProcessor(qwen2_5_vl.Qwen2_5_VLMultiModalProcessor):
    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        refuse_frames_above_budget(self.info, outputs, image_frame_tokens)
        return outputs


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen2_5_VLMultiModalProcessor,
    info=qwen2_5_vl.Qwen2_5_VLProcessingInfo,
    dummy_inputs=qwen2_5_vl.Qwen2_5_VLDummyInputsBuilder,
)
class Qwen2_5_VLForConditionalGeneration(
    qwen2_5_vl.Qwen2_5_VLForConditionalGeneration, SupportsRBLNEncoderGraph
):
    # The compiled vision encoder takes the patches normalized, as the
    # processor emits them when the device does not normalize.
    supports_mm_device_do_normalize = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Pruning changes the embeddings' width and a video's token count and
        # positions after the encoder, none of which the RBLN runner follows.
        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.is_multimodal_pruning_enabled():
            raise NotImplementedError(
                "Video pruning is not supported on RBLN. Leave "
                "--video-pruning-rate unset."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    # The encoder graph manager's: item specs and selection are upstream's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        return qwen_vl_encoder_token_budgets(vllm_config, image_frame_tokens)

    def get_rbln_encoder_module(self) -> nn.Module:
        return _RBLNQwen2_5_VisionEncoder(self.visual)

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
            # Padding keys are masked by key_bias whatever window they claim.
            EncoderInput(
                "window_ids", (num_patches,), axis=0, pad=-1, dtype=torch.int32
            ),
        ]

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """Each temporal patch of the item is a frame of its own, as the RBLN
        encoder keeps attention inside one."""
        visual = self.visual
        ((_, h, w),) = self._get_grid_thw_by_modality(mm_kwargs)
        cos, sin = rotary_rows(visual, h, w)
        ids = window_ids(visual, h, w)
        key_bias = torch.zeros(1, 1, h * w)
        return [
            [frame, cos, sin, key_bias, ids]
            for frame in self._get_pixel_values_by_modality(mm_kwargs).split(h * w)
        ]
