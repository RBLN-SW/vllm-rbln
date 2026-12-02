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
"""Qwen2.5-VL (Qwen2_5_VLForConditionalGeneration) with images and video on the
vllm model path, and the vision path Qwen3-VL and Qwen3.5 share with it.

The vision tower runs as its own compiled graph at fixed patch buckets
(`encoder_token_budgets`): an image is padded to the smallest bucket that holds
it, its rotary embedding is built on the host, and a key mask hides the
padding. A video runs one temporal patch at a time, each as an image of its
grid. The embeddings reach the language model through the runner's staged
`mm_embeds` / `mm_mask` (SupportsRBLNMultiModal), merged inside the compiled
graph. Qwen2.5-VL's window attention runs on patches the host put in window
order, with a mask built from their window ids; the host restores the order of
the merged tokens.
"""

import math
from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLDummyInputsBuilder,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLMultiModalProcessor,
    Qwen2_5_VLProcessingInfo,
)
from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems
from vllm.sequence import IntermediateTensors

import vllm_rbln.utils as rbln_utils
from vllm_rbln.logger import init_logger
from vllm_rbln.model_executor.models.interfaces import SupportsRBLNMultiModal
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS

logger = init_logger(__name__)

# The most output tokens one frame of a modality can have, from the processor.
FrameTokens = Callable[[Qwen2VLProcessingInfo, str, int], int]


class _RBLNQwenVisionBlock(nn.Module):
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


def _vision_blocks(visual: nn.Module) -> nn.ModuleList:
    attn = visual.blocks[0].attn
    num_heads = attn.num_attention_heads_per_partition
    head_dim = attn.hidden_size_per_attention_head
    # The fused projection is [q | k | v] rows: the key heads are what is left
    # past the query heads, halved.
    num_kv_heads = (attn.qkv.output_size_per_partition // head_dim - num_heads) // 2
    return nn.ModuleList(
        _RBLNQwenVisionBlock(block, num_heads, num_kv_heads, head_dim)
        for block in visual.blocks
    )


class RBLNQwenVLProcessorMixin:
    """Refuses per request an image or a video frame above the engine's start-up
    limit, which the vision encoder buckets are sized to hold."""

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
    """The RBLN vision path of a Qwen-VL model: encoder buckets, one compiled
    encoder run per frame, and the image merge inside the compiled graph.

    A model supplies the per-frame token bound, the encoder module, its input
    specs per bucket, and `_encode_frame`: the merged tokens of one frame of
    h x w patches, on the host.
    """

    visual: nn.Module
    language_model: nn.Module
    _max_frame_tokens: FrameTokens
    _make_mm_encoder: Callable[[], nn.Module]
    _mm_input_specs: Callable[[int], list[rbln_utils.EncoderInput]]
    _encode_frame: Callable[
        [rbln_utils.BufferedVisionEncoder, torch.Tensor, int, int], torch.Tensor
    ]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # Pruning changes the embeddings' width and a video's token count and
        # positions after the encoder, none of which the RBLN runner follows.
        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.is_multimodal_pruning_enabled():
            raise NotImplementedError(
                "Video pruning is not supported on RBLN. Leave "
                "--video-pruning-rate unset."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)  # type: ignore[call-arg]
        self._mm_encoder: rbln_utils.BufferedVisionEncoder | None = None
        # Upstream builds no vision tower when images and video are off (a
        # placeholder stands in for it).
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        self.has_vision = bool(modalities)
        self.mm_encoder_patch_buckets: list[int] = []
        if not self.has_vision:
            return
        info = MULTIMODAL_REGISTRY.get_processing_info(vllm_config.model_config)
        merge = self.visual.spatial_merge_size
        seq_len = vllm_config.model_config.max_model_len
        max_tokens = max(self._max_frame_tokens(info, m, seq_len) for m in modalities)
        rbln_config = vllm_config.additional_config
        # One compiled encoder shape per budget; an image is padded to the
        # smallest that holds its patches.
        budgets = sorted(rbln_config.encoder_token_budgets)
        if not budgets:
            # Unset: powers of two from the default prefill chunk counted in
            # patches up to the longest prefill chunk in output tokens (the
            # default one at least).
            default_chunk = RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
            top = max(default_chunk, rbln_config.max_prefill_chunk_size)
            budgets = [default_chunk // merge**2]
            while budgets[-1] * 2 < top:
                budgets.append(budgets[-1] * 2)
            budgets.append(top)
            # No budget above the largest frame, which is the last one.
            budgets = [b for b in budgets if b < max_tokens] + [max_tokens]
        if budgets[-1] < max_tokens:
            raise ValueError(
                f"encoder_token_budgets {budgets} must reach {max_tokens} output "
                "tokens, the processor's upper bound for an image or a video "
                "frame. Add a budget that large, or lower max_pixels in "
                "--mm-processor-kwargs."
            )
        self.mm_encoder_patch_buckets = [b * merge**2 for b in budgets]
        logger.info(
            "Vision encoder buckets: patches=%s",
            self.mm_encoder_patch_buckets,
        )

    def compile_mm_encoder(self, compile_fn: Callable[[nn.Module], nn.Module]) -> None:
        if not self.has_vision:
            return
        self._mm_encoder = rbln_utils.BufferedVisionEncoder(
            compile_fn(self._make_mm_encoder().eval()),
            specs_by_bucket={
                size: self._mm_input_specs(size)
                for size in self.mm_encoder_patch_buckets
            },
            device=self.visual.device,
            dtype=self.visual.dtype,
        )

    def warmup_mm_encoder(self) -> None:
        if not self.has_vision:
            return
        buffered_encoder = self._mm_encoder
        assert buffered_encoder is not None
        with torch.inference_mode():
            for bucket_size in self.mm_encoder_patch_buckets:
                # Every entry valid: the warm-up never masks a key.
                inputs = buffered_encoder.input_buffers.warmup_inputs(
                    bucket_size, fill_overrides={"key_bias": 0.0}
                )
                buffered_encoder.encoder(*inputs)

    def _bucket_for(self, num_patches: int, grid_thw: list[int]) -> int:
        fits = [b for b in self.mm_encoder_patch_buckets if b >= num_patches]
        assert fits, (
            f"a frame of {num_patches} patches (grid {grid_thw}) exceeds the "
            f"vision encoder's {self.mm_encoder_patch_buckets[-1]}-patch bucket"
        )
        return fits[0]

    def _encode(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Encode each temporal patch independently to preserve attention boundaries."""
        buffered_encoder = self._mm_encoder
        assert buffered_encoder is not None
        grids = grid_thw.tolist()
        sizes = [math.prod(g) for g in grids]
        embeds = []
        with torch.inference_mode():
            # TODO: a video's temporal patches share h and w, so their position
            # embeddings and key mask could be built once per video.
            for pixels, (_, h, w) in zip(pixel_values.split(sizes), grids):
                frames = [
                    self._encode_frame(buffered_encoder, frame, h, w)
                    for frame in pixels.split(h * w)
                ]
                embeds.append(torch.cat(frames))
        return tuple(embeds)

    def _process_image_input(self, image_input) -> tuple[torch.Tensor, ...]:
        if image_input["type"] == "image_embeds":
            return super()._process_image_input(image_input)  # type: ignore[misc]
        return self._encode(image_input["pixel_values"], image_input["image_grid_thw"])

    def _process_video_input(self, video_input) -> tuple[torch.Tensor, ...]:
        if video_input["type"] == "video_embeds":
            return super()._process_video_input(video_input)  # type: ignore[misc]
        return self._encode(
            video_input["pixel_values_videos"], video_input["video_grid_thw"]
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mm_embeds: torch.Tensor | None = None,
        mm_mask: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if mm_embeds is not None and inputs_embeds is None:
            assert mm_mask is not None
            text_embeds = self.language_model.embed_input_ids(input_ids)
            inputs_embeds = torch.where(mm_mask > 0.5, mm_embeds, text_embeds)
            input_ids = None
        return super().forward(  # type: ignore[misc]
            input_ids, positions, intermediate_tensors, inputs_embeds
        )


def _image_frame_tokens(
    info: Qwen2VLProcessingInfo, modality: str, seq_len: int
) -> int:
    # Upstream's video bound covers a whole clip; a frame is held to an image's.
    return info.get_max_image_tokens()


class _RBLNQwen2_5_VisionEncoder(nn.Module):
    """Run Qwen2.5-VL's vision transformer on one frame in window order, with
    padded keys masked and window attention as a mask on its window ids."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        self.blocks = _vision_blocks(visual)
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
            patches: [N, C * T * P * P] the frame's patches in window order,
                padded to N rows
            cos, sin: [N, head_dim / 2] the 2-D rotary embedding, in window order
            key_bias: [1, 1, N] 0 on the frame's patches, -30000 on the padding
            window_ids: [N] the window each patch belongs to

        Returns:
            [N / merge**2, out_hidden], in window order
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
    RBLNQwenVLProcessorMixin, Qwen2_5_VLMultiModalProcessor
):
    _max_frame_tokens = staticmethod(_image_frame_tokens)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen2_5_VLMultiModalProcessor,
    info=Qwen2_5_VLProcessingInfo,
    dummy_inputs=Qwen2_5_VLDummyInputsBuilder,
)
class RBLNQwen2_5_VLForConditionalGeneration(
    RBLNQwenVLMixin, Qwen2_5_VLForConditionalGeneration, SupportsRBLNMultiModal
):
    # The processor normalizes the pixels on the host, as the encoder graph
    # takes them; upstream's device-side input norm is not compiled.
    supports_mm_device_do_normalize = False
    _max_frame_tokens = staticmethod(_image_frame_tokens)

    def _make_mm_encoder(self) -> nn.Module:
        return _RBLNQwen2_5_VisionEncoder(self.visual)

    def _mm_input_specs(self, bucket_size: int) -> list[rbln_utils.EncoderInput]:
        visual = self.visual
        patch_dim = math.prod(visual.patch_embed.proj.weight.shape[1:])
        rotary_dim = visual.blocks[0].attn.hidden_size_per_attention_head // 2
        return [
            rbln_utils.EncoderInput(
                "patches",
                (bucket_size, patch_dim),
                axis=0,
                pad=0.0,
                use_registered_host_buffer=True,
            ),
            rbln_utils.EncoderInput("cos", (bucket_size, rotary_dim), axis=0, pad=1.0),
            rbln_utils.EncoderInput("sin", (bucket_size, rotary_dim), axis=0, pad=0.0),
            rbln_utils.EncoderInput(
                "key_bias",
                (1, 1, bucket_size),
                axis=2,
                pad=-30000.0,
                allow_prefix_copy=False,
            ),
            # Padding keys are masked by key_bias whatever window they claim.
            rbln_utils.EncoderInput(
                "window_ids", (bucket_size,), axis=0, pad=-1, dtype=torch.int32
            ),
        ]

    def _encode_frame(
        self,
        buffered_encoder: rbln_utils.BufferedVisionEncoder,
        pixel_values: torch.Tensor,
        h: int,
        w: int,
    ) -> torch.Tensor:
        visual = self.visual
        merge = visual.spatial_merge_size
        unit = merge**2
        num_patches = h * w
        bucket_size = self._bucket_for(num_patches, [1, h, w])
        # Merge units in window order, and where each window ends in patches.
        window_order, window_ends = visual.get_window_index_thw(1, h, w)
        lengths = torch.diff(window_ends, prepend=window_ends.new_zeros(1))
        window_ids = torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int32), lengths
        )

        def in_window_order(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(-1, unit, x.shape[-1])[window_order].flatten(0, 1)

        # Upstream's rotary positions: (row, column) of each patch, merge unit
        # by merge unit.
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
        cos = in_window_order(cos_table.cpu()[pos_ids].flatten(1))
        sin = in_window_order(sin_table.cpu()[pos_ids].flatten(1))
        key_bias = torch.zeros(1, 1, bucket_size)
        key_bias[..., num_patches:] = -30000.0
        inputs = buffered_encoder.input_buffers.stage(
            bucket_size,
            [in_window_order(pixel_values), cos, sin, key_bias, window_ids],
            num_patches,
        )
        embeds = rbln_utils.run_mm_encoder(
            buffered_encoder.encoder, inputs, num_patches // unit
        )
        return embeds[torch.argsort(window_order)]
