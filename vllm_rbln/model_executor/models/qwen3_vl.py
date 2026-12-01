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

The vision path is Qwen2.5-VL's (qwen2_5_vl.RBLNQwenVLMixin), with the learned
position embedding built on the host next to the rotary one. Qwen3-VL's
deepstack levels ride in the same row as the main embedding, past it, and each
decoder layer adds its level inside its own region.
"""

import math
from itertools import islice

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import ModelConfig, VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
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
from vllm.sequence import IntermediateTensors

import vllm_rbln.utils as rbln_utils
from vllm_rbln.model_executor.models.interfaces import SupportsRBLNMultiModal
from vllm_rbln.model_executor.models.qwen2_5_vl import (
    RBLNQwenVLMixin,
    RBLNQwenVLProcessorMixin,
    _vision_blocks,
)


class _RBLNQwen3VisionEncoder(nn.Module):
    """Run Qwen3-VL's vision transformer on one frame with padded keys masked."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        self.blocks = _vision_blocks(visual)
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


def _qwen3_frame_tokens(
    info: Qwen2VLProcessingInfo, modality: str, seq_len: int
) -> int:
    # Upstream's video bound is the token count of one 3:4 frame, so with a
    # start-up max_pixels other than the default a frame of another shape can
    # exceed it and is refused.
    return info.get_mm_max_tokens_per_item(seq_len=seq_len, mm_counts={modality: 1})[
        modality
    ]


class RBLNQwen3VLMultiModalProcessor(
    RBLNQwenVLProcessorMixin, Qwen3VLMultiModalProcessor
):
    _max_frame_tokens = staticmethod(_qwen3_frame_tokens)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
    info=Qwen3VLProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class RBLNQwen3VLForConditionalGeneration(
    RBLNQwenVLMixin, Qwen3VLForConditionalGeneration, SupportsRBLNMultiModal
):
    _max_frame_tokens = staticmethod(_qwen3_frame_tokens)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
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

    def get_mm_embeds_size(self, model_config: ModelConfig) -> int:
        return self.visual_dim + self.multiscale_dim

    def _make_mm_encoder(self) -> nn.Module:
        return _RBLNQwen3VisionEncoder(self.visual)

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
        bucket_size = self._bucket_for(num_patches, grid_thw)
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

    def _encode_frame(
        self,
        buffered_encoder: rbln_utils.BufferedVisionEncoder,
        pixel_values: torch.Tensor,
        h: int,
        w: int,
    ) -> torch.Tensor:
        return rbln_utils.run_mm_encoder(
            buffered_encoder.encoder,
            self._encoder_inputs(buffered_encoder, pixel_values, [1, h, w]),
            h * w // self.visual.spatial_merge_size**2,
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
        if mm_embeds is None or inputs_embeds is not None or not self.multiscale_dim:
            # Without deepstack levels (Qwen3.5, or no image on this step) the
            # merge is Qwen2.5-VL's.
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                mm_embeds=mm_embeds,
                mm_mask=mm_mask,
            )
        assert mm_mask is not None
        is_mm = mm_mask > 0.5
        main, *levels = mm_embeds.split(self.visual_dim, dim=-1)
        text_embeds = self.language_model.embed_input_ids(input_ids)
        inputs_embeds = torch.where(is_mm, main, text_embeds)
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
