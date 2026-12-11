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
and a key mask hiding the padding. The host lays the patches out in upstream's
window order, unpadded; the graph runs window attention over fixed tiles of
one window's size, each tile's queries against its own and its two neighbours'
keys, which hold every window the tile touches. The merged tokens go back to
the processor's order inside the graph.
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
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems

from vllm_rbln.models.interfaces import EncoderInput, SupportsRBLNEncoderGraph
from vllm_rbln.models.qwen2_vl.model import (
    QwenVisionBlock,
    image_frame_tokens,
    qwen_vision_blocks,
    qwen_vl_encoder_token_budgets,
    refuse_frames_above_budget,
    rotary_rows,
)


def window_layout(
    visual: nn.Module, h: int, w: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One frame in upstream's window order: the processor-order row of each
    patch, each patch's window, and each merged token's row back in the
    processor's order."""
    unit = visual.spatial_merge_size**2
    order, ends = visual.get_window_index_thw(1, h, w)
    lengths = torch.diff(ends, prepend=ends.new_zeros(1)).long()
    rows = (order.unsqueeze(1) * unit + torch.arange(unit)).flatten()
    ids = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32), lengths
    )
    return rows, ids, torch.argsort(order).to(torch.int32)


def neighbour_tiles(x: torch.Tensor, dim: int, tile: int, pad: float) -> torch.Tensor:
    """Split `dim` into tiles of `tile` rows and give each tile the previous
    tile's rows, its own and the next's: [..., N, ...] to
    [..., N / tile, 3 * tile, ...], `pad` past either end."""
    trailing = x.dim() - 1 - dim
    x = F.pad(x, [0, 0] * trailing + [tile, tile], value=pad)
    x = x.unflatten(dim, (x.shape[dim] // tile, tile))
    count = x.shape[dim] - 2
    return torch.cat([x.narrow(dim, i, count) for i in range(3)], dim=dim + 1)


class QwenWindowVisionBlock(QwenVisionBlock):
    """A window-attention block over tiles of one window's size: a window is
    contiguous in window order and no longer than a tile, so the windows a
    tile's queries belong to lie within it and its neighbours."""

    def attend(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        """bias: [N / tile, tile, 3 * tile] over each tile's neighbour keys."""
        heads, n, head_dim = q.shape
        tile = bias.shape[1]
        q = q.unflatten(1, (n // tile, tile))
        k = neighbour_tiles(k, 1, tile, 0.0)
        v = neighbour_tiles(v, 1, tile, 0.0)
        scores = torch.matmul(q, k.transpose(2, 3)) * head_dim**-0.5 + bias
        return torch.matmul(torch.softmax(scores, dim=-1), v).flatten(1, 2)


class _RBLNQwen2_5_VisionEncoder(nn.Module):
    """Run Qwen2.5-VL's vision transformer on one frame in window order, with
    padded keys masked, and return its tokens in the processor's order."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        full_attention = set(visual.fullatt_block_indexes)
        self.blocks = qwen_vision_blocks(
            visual,
            lambda idx: (
                QwenVisionBlock if idx in full_attention else QwenWindowVisionBlock
            ),
        )
        self.tile = (visual.window_size // visual.patch_size) ** 2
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
        token_order: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            patches: [N, C * T * P * P] the frame's patches in window order,
                padded to N rows
            cos, sin: [N, head_dim / 2] the 2-D rotary embedding, in that order
            key_bias: [1, 1, N] 0 on the frame's patches, -30000 on the padding
            window_ids: [N] the window each patch belongs to
            token_order: [N] each output token's merged row, in the first
                N / merge**2

        Returns:
            [N / merge**2, out_hidden] in the processor's order
        """
        x = F.linear(patches, self.patch_weight, self.patch_bias)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        tile = self.tile
        same_window = window_ids.unflatten(0, (-1, tile)).unsqueeze(
            2
        ) == neighbour_tiles(window_ids, 0, tile, -1).unsqueeze(1)
        window_bias = torch.where(
            same_window,
            neighbour_tiles(key_bias.flatten(), 0, tile, -30000.0).unsqueeze(1),
            -30000.0,
        )
        for block in self.blocks:
            bias = window_bias if isinstance(block, QwenWindowVisionBlock) else key_bias
            x = block(x, cos, sin, bias)
        x = self.visual.merger(x)
        return x.index_select(0, token_order[: x.shape[0]])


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
        tile = (visual.window_size // visual.patch_size) ** 2
        if num_patches % tile:
            raise ValueError(
                f"An encoder token budget of {token_budget} is {num_patches} "
                f"patches, not a multiple of the {tile}-patch attention window."
            )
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
            # Patch rows like every input; the first num_patches / merge**2
            # hold the token order.
            EncoderInput(
                "token_order", (num_patches,), axis=0, pad=0, dtype=torch.int32
            ),
        ]

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """Each temporal patch of the item is a frame of its own, as the RBLN
        encoder keeps attention inside one."""
        visual = self.visual
        ((_, h, w),) = self._get_grid_thw_by_modality(mm_kwargs)
        rows, ids, token_order = window_layout(visual, h, w)
        token_order = F.pad(token_order, (0, h * w - token_order.numel()))
        cos, sin = rotary_rows(visual, h, w)
        cos, sin = cos[rows], sin[rows]
        key_bias = torch.zeros(1, 1, h * w)
        return [
            [frame[rows], cos, sin, key_bias, ids, token_order]
            for frame in self._get_pixel_values_by_modality(mm_kwargs).split(h * w)
        ]
