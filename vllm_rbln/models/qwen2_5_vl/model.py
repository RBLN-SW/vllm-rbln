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
language model it builds through the registry, with a compiled vision encoder;
and the vision path Qwen3-VL and EXAONE-4.5 share with it.

The vision tower runs as its own compiled graph at fixed token budgets, one
image or video temporal patch a run, its rotary embedding built on the host
and a key mask hiding the padding. Window attention is a mask the graph builds
from each patch's window id, so the patches keep the processor's order and the
merger reads them as upstream does once it has undone its window order.
"""

import math
from collections.abc import Callable, Mapping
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
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS

# The most output tokens one frame of a modality can have, from the processor.
FrameTokens = Callable[[Qwen2VLProcessingInfo, str, int], int]


def image_frame_tokens(info: Qwen2VLProcessingInfo, modality: str, seq_len: int) -> int:
    # Upstream's video bound covers a whole clip; a frame is held to an image's.
    return info.get_max_image_tokens()


class RBLNQwenVisionBlock(nn.Module):
    """A Qwen2.5-VL, Qwen3-VL or EXAONE-4.5 vision block with dense, masked
    attention; EXAONE's is grouped-query."""

    def __init__(
        self, block: nn.Module, num_heads: int, num_kv_heads: int, head_dim: int
    ):
        super().__init__()
        self.block = block
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    @torch.compiler.nested_compile_region
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        n = x.shape[0]
        block = self.block
        qkv, _ = block.attn.qkv(block.norm1(x))
        heads, kv_heads = self.num_heads, self.num_kv_heads
        q, k, v = qkv.view(n, heads + 2 * kv_heads, self.head_dim).split(
            [heads, kv_heads, kv_heads], dim=1
        )
        q = self._rotate(q, cos, sin).transpose(0, 1)
        k = self._rotate(k, cos, sin).transpose(0, 1)
        v = v.transpose(0, 1)
        if kv_heads != heads:
            k = k.repeat_interleave(heads // kv_heads, dim=0)
            v = v.repeat_interleave(heads // kv_heads, dim=0)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.head_dim**-0.5 + key_bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out, _ = block.attn.proj(out.transpose(0, 1).reshape(n, -1))
        x = x + out
        return x + block.mlp(block.norm2(x))


def vision_blocks(visual: nn.Module) -> nn.ModuleList:
    attn = visual.blocks[0].attn
    num_heads = attn.num_attention_heads_per_partition
    head_dim = attn.hidden_size_per_attention_head
    # The fused projection is [q | k | v] rows: the key heads are what is left
    # past the query heads, halved.
    num_kv_heads = (attn.qkv.output_size_per_partition // head_dim - num_heads) // 2
    return nn.ModuleList(
        RBLNQwenVisionBlock(block, num_heads, num_kv_heads, head_dim)
        for block in visual.blocks
    )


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


class RBLNQwenVLProcessorMixin:
    """Refuses per request an image or a video frame above the engine's
    start-up limit, which the vision encoder budgets are sized to hold."""

    info: Qwen2VLProcessingInfo
    _max_frame_tokens: FrameTokens

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)  # type: ignore[misc]
        merge = self.info.get_hf_config().vision_config.spatial_merge_size
        seq_len = self.info.ctx.model_config.max_model_len
        for modality, pixels in (
            ("image", "pixel_values"),
            ("video", "pixel_values_videos"),
        ):
            # An input sent as embeddings has a grid too, but skips the encoder.
            if pixels not in outputs:
                continue
            limit = self._max_frame_tokens(self.info, modality, seq_len) * merge**2
            for grid in outputs[f"{modality}_grid_thw"].tolist():
                if grid[1] * grid[2] > limit:
                    raise ValueError(
                        f"The {modality} grid {grid} has {grid[1] * grid[2]} patches "
                        f"per frame, more than the {limit} the RBLN vision encoder "
                        "is compiled for. Lower the request's max_pixels, or raise "
                        "it at start-up in --mm-processor-kwargs (and add a budget "
                        "that reaches it if encoder_token_budgets is set)."
                    )
        return outputs


class RBLNQwenVLMixin:
    """The RBLN vision path of a Qwen-VL model under the encoder graph manager:
    the token budgets, and a hook for the language model's layers.

    A model names its per-frame token bound (`_max_frame_tokens`) and supplies
    the encoder module, its input specs and its replay buffers.
    """

    # The compiled vision encoder takes the patches normalized, as the
    # processor emits them when the device does not normalize.
    supports_mm_device_do_normalize = False
    _max_frame_tokens: FrameTokens

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        # Pruning changes the embeddings' width and a video's token count and
        # positions after the encoder, none of which the RBLN runner follows.
        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.is_multimodal_pruning_enabled():
            raise NotImplementedError(
                "Video pruning is not supported on RBLN. Leave "
                "--video-pruning-rate unset."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)  # type: ignore[call-arg]
        self.use_rbln_layers()

    def use_rbln_layers(self) -> None:
        """Make the language model's layers RBLN's. A language model built
        through the registry already is."""
        return None

    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """The output tokens of a frame the encoder compiles one graph each
        for, which must reach the largest frame the processor emits. Unset,
        powers of two from the default prefill chunk counted in patches up to
        the longest prefill chunk, none above that largest frame, the last."""
        model_config = vllm_config.model_config
        mm_config = model_config.get_multimodal_config()
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        if not modalities:
            return []
        info = MULTIMODAL_REGISTRY.get_processing_info(model_config)
        seq_len = model_config.max_model_len
        max_tokens = max(cls._max_frame_tokens(info, m, seq_len) for m in modalities)
        rbln_config = vllm_config.additional_config
        budgets = sorted(rbln_config.encoder_token_budgets)
        if not budgets:
            merge = model_config.hf_config.vision_config.spatial_merge_size
            top = max(
                RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS, rbln_config.max_prefill_chunk_size
            )
            budgets = [RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS // merge**2]
            while budgets[-1] * 2 < top:
                budgets.append(budgets[-1] * 2)
            budgets.append(top)
            budgets = [b for b in budgets if b < max_tokens] + [max_tokens]
        if budgets[-1] < max_tokens:
            raise ValueError(
                f"encoder_token_budgets {budgets} must reach {max_tokens} output "
                "tokens, the processor's upper bound for an image or a video "
                "frame. Add a budget that large, or lower max_pixels in "
                "--mm-processor-kwargs."
            )
        return budgets


class _RBLNQwen2_5_VisionEncoder(nn.Module):
    """Run Qwen2.5-VL's vision transformer on one frame in the processor's
    order, with padded keys masked and window attention as a mask on the
    patches' window ids."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        self.blocks = vision_blocks(visual)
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


class RBLNQwen2_5_VLMultiModalProcessor(
    RBLNQwenVLProcessorMixin, qwen2_5_vl.Qwen2_5_VLMultiModalProcessor
):
    _max_frame_tokens = staticmethod(image_frame_tokens)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen2_5_VLMultiModalProcessor,
    info=qwen2_5_vl.Qwen2_5_VLProcessingInfo,
    dummy_inputs=qwen2_5_vl.Qwen2_5_VLDummyInputsBuilder,
)
class Qwen2_5_VLForConditionalGeneration(
    RBLNQwenVLMixin,
    qwen2_5_vl.Qwen2_5_VLForConditionalGeneration,
    SupportsRBLNEncoderGraph,
):
    _max_frame_tokens = staticmethod(image_frame_tokens)

    # The encoder graph manager's: item specs and selection are upstream's.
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
