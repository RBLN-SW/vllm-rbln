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

"""Vision helpers the RBLN multimodal models share."""

import math
from collections.abc import Callable
from typing import Any, ClassVar

import torch
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS


class GridThwEncoderItems:
    """Upstream's `SupportsEncoderCudaGraph` item methods for a vision tower fed
    flattened patches with a `[t, h, w]` grid an item, as upstream's Qwen-VL
    implements them, for models that do not inherit upstream's VL class. The
    tower is the model's attribute `vision_tower_attr`, its spatial merge the
    tower's attribute `merge_size_attr`."""

    vision_tower_attr: ClassVar[str]
    merge_size_attr: ClassVar[str] = "spatial_merge_size"

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        modality = "image" if "pixel_values" in mm_kwargs else "video"
        merge = getattr(getattr(self, self.vision_tower_attr), self.merge_size_attr)
        return [
            EncoderItemSpec(input_size=t * h * w, output_tokens=t * h * w // merge**2)
            for t, h, w in mm_kwargs[f"{modality}_grid_thw"].tolist()
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        key = "pixel_values" if "pixel_values" in mm_kwargs else "pixel_values_videos"
        grid_key = "image_grid_thw" if key == "pixel_values" else "video_grid_thw"
        grid_thw = mm_kwargs[grid_key]
        items = mm_kwargs[key].split([math.prod(g) for g in grid_thw.tolist()])
        return {
            key: torch.cat([items[i] for i in indices]),
            grid_key: grid_thw[indices],
        }


class RotaryTable:
    """Cache RoPE cosine and sine rows by position in CPU float32.

    The table grows on demand when a caller requests more positions.
    """

    def __init__(self, inv_freq: torch.Tensor, num_positions: int = 256):
        self.inv_freq = inv_freq.detach().to(device="cpu", dtype=torch.float32)
        self._build(num_positions)

    def _build(self, num_positions: int) -> None:
        positions = torch.arange(
            num_positions, device=self.inv_freq.device, dtype=torch.float32
        )
        freqs = torch.outer(positions, self.inv_freq)
        self.cos, self.sin = freqs.cos(), freqs.sin()

    def rows(self, num_positions: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The `[num_positions, dim]` cos and sin rows of positions 0 to
        `num_positions - 1`, to index with a frame's position ids."""
        if num_positions > self.cos.shape[0]:
            self._build(max(num_positions, 2 * self.cos.shape[0]))
        return self.cos[:num_positions], self.sin[:num_positions]


# The most output tokens one frame of a modality can have, from the processor.
FrameTokens = Callable[[Qwen2VLProcessingInfo, str, int], int]


class QwenVisionBlock(nn.Module):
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


def qwen_vision_blocks(visual: nn.Module) -> nn.ModuleList:
    attn = visual.blocks[0].attn
    num_heads = attn.num_attention_heads_per_partition
    head_dim = attn.hidden_size_per_attention_head
    # The fused projection is [q | k | v] rows: the key heads are what is left
    # past the query heads, halved.
    num_kv_heads = (attn.qkv.output_size_per_partition // head_dim - num_heads) // 2
    return nn.ModuleList(
        QwenVisionBlock(block, num_heads, num_kv_heads, head_dim)
        for block in visual.blocks
    )


def qwen_vl_encoder_token_budgets(
    vllm_config: VllmConfig, frame_tokens: FrameTokens
) -> list[int]:
    """The output tokens of a frame a Qwen-VL encoder compiles one graph each
    for, which must reach the largest frame the processor emits. Unset, powers
    of two from the default prefill chunk counted in patches up to the longest
    prefill chunk, none above that largest frame, the last."""
    model_config = vllm_config.model_config
    mm_config = model_config.get_multimodal_config()
    modalities = [
        m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
    ]
    if not modalities:
        return []
    info = MULTIMODAL_REGISTRY.get_processing_info(model_config)
    seq_len = model_config.max_model_len
    max_tokens = max(frame_tokens(info, m, seq_len) for m in modalities)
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


def refuse_frames_above_budget(
    info: Qwen2VLProcessingInfo, outputs: BatchFeature, frame_tokens: FrameTokens
) -> None:
    """Refuse a request's image or video frame above the engine's start-up
    limit, which the vision encoder budgets are sized to hold."""
    merge = info.get_hf_config().vision_config.spatial_merge_size
    seq_len = info.ctx.model_config.max_model_len
    for modality, pixels in (
        ("image", "pixel_values"),
        ("video", "pixel_values_videos"),
    ):
        # An input sent as embeddings has a grid too, but skips the encoder.
        if pixels not in outputs:
            continue
        limit = frame_tokens(info, modality, seq_len) * merge**2
        for grid in outputs[f"{modality}_grid_thw"].tolist():
            if grid[1] * grid[2] > limit:
                raise ValueError(
                    f"The {modality} grid {grid} has {grid[1] * grid[2]} patches "
                    f"per frame, more than the {limit} the RBLN vision encoder "
                    "is compiled for. Lower the request's max_pixels, or raise "
                    "it at start-up in --mm-processor-kwargs (and add a budget "
                    "that reaches it if encoder_token_budgets is set)."
                )
