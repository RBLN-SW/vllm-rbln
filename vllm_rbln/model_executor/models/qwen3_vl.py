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
"""Qwen3-VL (Qwen3VLForConditionalGeneration) with images and video on the vllm
model path, and the vision tower Qwen3.5 shares with it.

The vision tower runs as its own compiled graph at fixed patch buckets
(`encoder_token_budgets`): an image is padded to the smallest bucket that holds
it, its rotary and learned position embeddings are built on the host, and a key
mask hides the padding. A video runs one temporal patch at a time, each as an
image of its grid. The embeddings reach the language model through the runner's
staged `mm_embeds` / `mm_mask` (SupportsRBLNMultiModal), merged inside the
compiled graph. Qwen3-VL's deepstack levels ride in the same row, past the main
embedding, and each decoder layer adds its level inside its own region.
"""

import math
from collections.abc import Callable, Mapping
from itertools import islice

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from vllm.config import ModelConfig, VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.models.qwen3 import Qwen3DecoderLayer
from vllm.model_executor.models.qwen3_vl import (
    Qwen3LLMModel,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
    pos_embed_interpolate_native,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems
from vllm.sequence import IntermediateTensors

import vllm_rbln.utils as rbln_utils
from vllm_rbln.logger import init_logger
from vllm_rbln.model_executor.models.interfaces import SupportsRBLNMultiModal
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS

logger = init_logger(__name__)


class _RBLNQwen3VisionBlock(nn.Module):
    def __init__(self, block: nn.Module, num_heads: int, head_dim: int):
        super().__init__()
        self.block = block
        self.num_heads = num_heads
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
        qkv = qkv.view(n, 3, self.num_heads, self.head_dim)
        q = self._rotate(qkv[:, 0], cos, sin).transpose(0, 1)
        k = self._rotate(qkv[:, 1], cos, sin).transpose(0, 1)
        v = qkv[:, 2].transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.head_dim**-0.5 + key_bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out, _ = block.attn.proj(out.transpose(0, 1).reshape(n, -1))
        x = x + out
        return x + block.mlp(block.norm2(x))


class _RBLNQwen3VisionEncoder(nn.Module):
    """Run Qwen3-VL's vision transformer on one frame with padded keys masked."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        attn = visual.blocks[0].attn
        num_heads = attn.num_attention_heads_per_partition
        head_dim = attn.hidden_size_per_attention_head
        self.blocks = nn.ModuleList(
            _RBLNQwen3VisionBlock(block, num_heads, head_dim) for block in visual.blocks
        )
        self.deepstack_mergers = dict(
            zip(visual.deepstack_visual_indexes, visual.deepstack_merger_list)
        )
        proj = visual.patch_embed.proj
        self.patch_weight = proj.weight.view(proj.weight.shape[0], -1)
        self.patch_bias = proj.bias

    def forward(
        self,
        patches: torch.Tensor,
        pos_embeds: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            patches: [N, C * T * P * P] the image's patches, padded to N rows
            pos_embeds: [N, hidden] the interpolated learned position embedding
            cos, sin: [N, head_dim / 2] the 2-D rotary embedding
            key_bias: [1, 1, N] 0 on the image's patches, -30000 on the padding

        Returns:
            [N / merge**2, out_hidden * (1 + deepstack levels)], upstream's layout
        """
        x = F.linear(patches, self.patch_weight, self.patch_bias) + pos_embeds
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        deepstack = []
        for idx, block in enumerate(self.blocks):
            x = block(x, cos, sin, key_bias)
            if idx in self.deepstack_mergers:
                deepstack.append(self.deepstack_mergers[idx](x))
        x = self.visual.merger(x)
        return torch.cat([x, *deepstack], dim=-1) if deepstack else x


class _RBLNQwen3VLDecoderLayer(Qwen3DecoderLayer):
    """Upstream's layer, adding its deepstack level inside its own region.

    The compiler rolls the decoder layers into one loop only when every call
    runs the same body, so each layer takes all the levels and its row, a zero
    row past the last level, rather than an add between two calls.
    """

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        deepstack: torch.Tensor | None = None,
        deepstack_row: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states, residual = super().forward(positions, hidden_states, residual)
        if deepstack is not None:
            assert deepstack_row is not None
            hidden_states = hidden_states + deepstack.index_select(0, deepstack_row)[0]
        return hidden_states, residual


class _RBLNQwen3LLMModel(Qwen3LLMModel):
    """Upstream's language model, with the deepstack levels for its
    _RBLNQwen3VLDecoderLayer layers stacked as [levels + 1, B, S, H]."""

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if deepstack_input_embeds is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        # The runner stages images on the first rank only.
        assert inputs_embeds is not None and get_pp_group().is_first_rank
        hidden_states, residual = inputs_embeds, None
        zero_row = deepstack_input_embeds.shape[0] - 1
        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for layer_idx, layer in islice(
            enumerate(self.layers), self.start_layer, self.end_layer
        ):
            row = torch.tensor(
                [min(layer_idx, zero_row)],
                dtype=torch.int32,
                device=deepstack_input_embeds.device,
            )
            hidden_states, residual = layer(
                positions, hidden_states, residual, deepstack_input_embeds, row
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class RBLNQwen3VLMultiModalProcessor(Qwen3VLMultiModalProcessor):
    """Upstream's processor, refusing per request an image or a video frame
    above the engine's start-up limit, which the vision encoder buckets are
    sized to hold."""

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        merge = self.info.get_hf_config().vision_config.spatial_merge_size
        for modality, pixels in (
            ("image", "pixel_values"),
            ("video", "pixel_values_videos"),
        ):
            # An input sent as embeddings has a grid too, but skips the encoder.
            if pixels not in outputs:
                continue
            # NOTE: upstream's video bound is the token count of one 3:4 frame,
            # so with a start-up max_pixels other than the default a frame of
            # another shape can exceed it and is refused here.
            limit = (
                self.info.get_mm_max_tokens_per_item(
                    seq_len=self.info.ctx.model_config.max_model_len,
                    mm_counts={modality: 1},
                )[modality]
                * merge**2
            )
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


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
    info=Qwen3VLProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class RBLNQwen3VLForConditionalGeneration(
    Qwen3VLForConditionalGeneration, SupportsRBLNMultiModal
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        # Pruning changes the embeddings' width and a video's token count and
        # positions after the encoder, none of which the RBLN runner follows.
        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.is_multimodal_pruning_enabled():
            raise NotImplementedError(
                "Video pruning is not supported on RBLN. Leave "
                "--video-pruning-rate unset."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.use_deepstack:
            language_model = self.language_model.model
            language_model.__class__ = _RBLNQwen3LLMModel
            for layer in islice(
                language_model.layers,
                language_model.start_layer,
                language_model.end_layer,
            ):
                layer.__class__ = _RBLNQwen3VLDecoderLayer
        self._mm_encoder: rbln_utils.BufferedVisionEncoder | None = None
        # Upstream builds no vision tower when images and video are off (a
        # placeholder stands in for it).
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        self.has_vision = bool(modalities)
        self.mm_encoder_patch_buckets: list[int] = []
        if self.has_vision:
            info = MULTIMODAL_REGISTRY.get_processing_info(vllm_config.model_config)
            merge = self.visual.spatial_merge_size
            max_tokens_per_item = info.get_mm_max_tokens_per_item(
                seq_len=vllm_config.model_config.max_model_len,
                mm_counts=dict.fromkeys(modalities, 1),
            )
            max_tokens = max(max_tokens_per_item[m] for m in modalities)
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

    def get_mm_embeds_size(self, model_config: ModelConfig) -> int:
        return self.visual_dim + self.multiscale_dim

    def compile_mm_encoder(self, compile_fn: Callable[[nn.Module], nn.Module]) -> None:
        if not self.has_vision:
            return
        encoder = _RBLNQwen3VisionEncoder(self.visual).eval()
        self._mm_encoder = rbln_utils.BufferedVisionEncoder(
            compile_fn(encoder),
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
            rbln_utils.EncoderInput(
                "pos_embeds",
                (bucket_size, visual.hidden_size),
                axis=0,
                pad=0.0,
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
        ]

    def _encoder_inputs(
        self,
        buffered_encoder: rbln_utils.BufferedVisionEncoder,
        pixel_values: torch.Tensor,
        grid_thw: list[int],
    ) -> list[torch.Tensor]:
        """Stage one frame's patches and host-built position and mask tensors.

        See EncoderInputBuffers for the lifetime of the returned tensors.
        """
        visual = self.visual
        num_patches = math.prod(grid_thw)
        fits = [b for b in self.mm_encoder_patch_buckets if b >= num_patches]
        assert fits, (
            f"a frame of {num_patches} patches (grid {grid_thw}) exceeds the "
            f"vision encoder's {self.mm_encoder_patch_buckets[-1]}-patch bucket"
        )
        bucket_size = fits[0]
        t, h, w = grid_thw
        pos_embeds = pos_embed_interpolate_native(
            visual.pos_embed.weight.cpu(),
            t,
            h,
            w,
            visual.num_grid_per_side,
            visual.spatial_merge_size,
            visual.dtype,
        )
        pos_ids = visual.rot_pos_ids(h, w, visual.spatial_merge_size).repeat(t, 1)
        cos_table, sin_table = visual.rotary_pos_emb.get_cos_sin(max(h, w))
        cos = cos_table.cpu()[pos_ids].flatten(1)
        sin = sin_table.cpu()[pos_ids].flatten(1)
        key_bias = torch.zeros(1, 1, bucket_size)
        key_bias[..., num_patches:] = -30000.0
        return buffered_encoder.input_buffers.stage(
            bucket_size,
            [pixel_values, pos_embeds, cos, sin, key_bias],
            num_patches,
        )

    def _encode(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        """Encode each temporal patch independently to preserve attention boundaries."""
        buffered_encoder = self._mm_encoder
        assert buffered_encoder is not None
        grids = grid_thw.tolist()
        sizes = [math.prod(g) for g in grids]
        tokens = [h * w // self.visual.spatial_merge_size**2 for _, h, w in grids]
        embeds = []
        with torch.inference_mode():
            # TODO: a video's temporal patches share h and w, so their position
            # embeddings and key mask could be built once per video.
            for pixels, (_, h, w), n in zip(pixel_values.split(sizes), grids, tokens):
                frames = [
                    rbln_utils.run_mm_encoder(
                        buffered_encoder.encoder,
                        self._encoder_inputs(buffered_encoder, frame, [1, h, w]),
                        n,
                    )
                    for frame in pixels.split(h * w)
                ]
                embeds.append(torch.cat(frames))
        return tuple(embeds)

    def _process_image_input(self, image_input) -> tuple[torch.Tensor, ...]:
        if image_input["type"] == "image_embeds":
            return super()._process_image_input(image_input)
        return self._encode(image_input["pixel_values"], image_input["image_grid_thw"])

    def _process_video_input(self, video_input) -> tuple[torch.Tensor, ...]:
        if video_input["type"] == "video_embeds":
            return super()._process_video_input(video_input)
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
        if mm_embeds is None or inputs_embeds is not None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        assert mm_mask is not None
        is_mm = mm_mask > 0.5
        main, *levels = mm_embeds.split(self.visual_dim, dim=-1)
        text_embeds = self.language_model.embed_input_ids(input_ids)
        inputs_embeds = torch.where(is_mm, main, text_embeds)
        if not levels:
            # Qwen3.5's language model takes no deepstack argument.
            return super().forward(None, positions, intermediate_tensors, inputs_embeds)
        # Upstream's levels are zero on text tokens.
        deepstack = torch.stack(
            [torch.where(is_mm, level, 0.0) for level in levels]
            + [torch.zeros_like(main)]
        )
        return self.language_model.model(
            input_ids=None,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack,
        )
