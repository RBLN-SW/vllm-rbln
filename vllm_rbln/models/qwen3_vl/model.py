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
"""Qwen3-VL for the RBLN model runner: upstream's model with RBLN attention in
the language model and a compiled vision encoder; Qwen3.5 builds on it.

Upstream builds the language model itself, not through the registry, so its
attention is made RBLN's here. The encoder emits the deepstack levels in the
same row as the main embedding, past it (upstream's layout), so they ride
through the encoder cache and the staged `mm_embeds`; the model's state splits
them off at the merge, and each decoder layer adds its level inside its own
region, so the prefill graph rolls the layers as the decode graph does.
"""

import math
from collections.abc import Mapping
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.models import qwen3_vl
from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
from vllm.model_executor.models.qwen3_vl import pos_embed_interpolate_native
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems
from vllm.sequence import IntermediateTensors

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.interfaces import EncoderInput, SupportsRBLNEncoderGraph
from vllm_rbln.models.qwen2_vl.model import (
    qwen_vision_blocks,
    qwen_vl_encoder_token_budgets,
    refuse_frames_above_budget,
)
from vllm_rbln.v1.worker.model_states.default import DefaultModelState


def qwen3_frame_tokens(info: Qwen2VLProcessingInfo, modality: str, seq_len: int) -> int:
    # Upstream's video bound is the token count of one 3:4 frame, so with a
    # start-up max_pixels other than the default a frame of another shape can
    # exceed it and is refused.
    return info.get_mm_max_tokens_per_item(seq_len=seq_len, mm_counts={modality: 1})[
        modality
    ]


class _RBLNQwen3VisionEncoder(nn.Module):
    """Run Qwen3-VL's vision transformer on one frame with padded keys masked."""

    def __init__(self, visual: nn.Module):
        super().__init__()
        self.visual = visual
        self.blocks = qwen_vision_blocks(visual)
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


def add_deepstack_level(
    hidden_states: torch.Tensor,
    deepstack: torch.Tensor | None,
    deepstack_row: torch.Tensor | None,
) -> torch.Tensor:
    """The layer's add of `deepstack_forward`."""
    if deepstack is None:
        return hidden_states
    assert deepstack_row is not None
    return hidden_states + deepstack.index_select(0, deepstack_row)[0]


def deepstack_forward(
    model: nn.Module,
    positions: torch.Tensor,
    inputs_embeds: torch.Tensor | None,
    deepstack_input_embeds: torch.Tensor,
) -> torch.Tensor | IntermediateTensors:
    """Upstream's language model forward, the deepstack levels stacked as one
    [levels + 1, B, S, H] tensor. The compiler rolls the decoder layers into one
    loop only when every call runs the same body, so each layer adds a row of
    the stack inside its own region, the row chosen by a tensor rather than an
    index baked into the graph: its level, or the zero row last past them."""
    # The runner stages images on the first rank only.
    assert inputs_embeds is not None and get_pp_group().is_first_rank
    hidden_states, residual = inputs_embeds, None
    zero_row = deepstack_input_embeds.shape[0] - 1
    aux_hidden_states = model._maybe_add_hidden_state([], 0, hidden_states, residual)
    for layer_idx, layer in islice(
        enumerate(model.layers), model.start_layer, model.end_layer
    ):
        row = torch.tensor(
            [min(layer_idx, zero_row)],
            dtype=torch.int32,
            device=deepstack_input_embeds.device,
        )
        hidden_states, residual = layer(
            positions, hidden_states, residual, deepstack_input_embeds, row
        )
        model._maybe_add_hidden_state(
            aux_hidden_states, layer_idx + 1, hidden_states, residual
        )
    if not get_pp_group().is_last_rank:
        return IntermediateTensors(
            {"hidden_states": hidden_states, "residual": residual}
        )
    hidden_states, _ = model.norm(hidden_states, residual)
    if aux_hidden_states:
        return hidden_states, aux_hidden_states
    return hidden_states


class _RBLNQwen3VLDecoderLayer(qwen3_vl.Qwen3VLDecoderLayer):
    """Upstream's layer, with the add of `deepstack_forward`."""

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        deepstack: torch.Tensor | None = None,
        deepstack_row: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states, residual = super().forward(positions, hidden_states, residual)
        return add_deepstack_level(hidden_states, deepstack, deepstack_row), residual


class _RBLNQwen3LLMModel(qwen3_vl.Qwen3LLMModel):
    """Upstream's language model over _RBLNQwen3VLDecoderLayer layers: the
    stacked levels take `deepstack_forward`, upstream's own per-level buffers
    pass through as they are."""

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: torch.Tensor | IntermediateTensors | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if not isinstance(deepstack_input_embeds, torch.Tensor):
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                deepstack_input_embeds,
            )
        return deepstack_forward(self, positions, inputs_embeds, deepstack_input_embeds)


class RBLNQwen3VLMultiModalProcessor(qwen3_vl.Qwen3VLMultiModalProcessor):
    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        refuse_frames_above_budget(self.info, outputs, qwen3_frame_tokens)
        return outputs


class Qwen3VLModelState(DefaultModelState):
    """Qwen3-VL: the encoder's rows carry the deepstack levels past the main
    embedding, so the merge splits them off and hands the model the levels
    stacked, a zero row last for the layers past the last level."""

    def mm_embeds_size(self) -> int:
        return self.model.visual_dim + self.model.multiscale_dim

    def merge_mm_embeds(
        self, model: nn.Module, model_inputs: dict[str, Any]
    ) -> dict[str, Any]:
        mm_embeds = model_inputs.pop("mm_embeds", None)
        if mm_embeds is None:
            return model_inputs
        is_mm = model_inputs.pop("mm_mask") > 0.5
        main, *levels = mm_embeds.split(model.visual_dim, dim=-1)
        text_embeds = self.text_embeds(model, model_inputs["input_ids"])
        model_inputs["inputs_embeds"] = torch.where(is_mm, main, text_embeds)
        model_inputs["input_ids"] = None
        if levels:
            # Upstream's levels are zero on text tokens.
            model_inputs["deepstack_input_embeds"] = torch.stack(
                [torch.where(is_mm, level, 0.0) for level in levels]
                + [torch.zeros_like(main)]
            )
        return model_inputs


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
    info=qwen3_vl.Qwen3VLProcessingInfo,
    dummy_inputs=qwen3_vl.Qwen3VLDummyInputsBuilder,
)
class Qwen3VLForConditionalGeneration(
    qwen3_vl.Qwen3VLForConditionalGeneration, SupportsRBLNEncoderGraph
):
    # The compiled vision encoder takes the patches normalized, as the
    # processor emits them when the device does not normalize.
    supports_mm_device_do_normalize = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        # Pruning changes the embeddings' width and a video's token count and
        # positions after the encoder, none of which the RBLN runner follows.
        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.is_multimodal_pruning_enabled():
            raise NotImplementedError(
                "Video pruning is not supported on RBLN. Leave "
                "--video-pruning-rate unset."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.use_rbln_layers()

    def use_rbln_layers(self) -> None:
        """Make the language model's layers RBLN's: upstream builds it itself,
        not through the registry."""
        model = self.language_model.model
        layers = model.layers[model.start_layer : model.end_layer]
        for layer in layers:
            layer.self_attn.attn.__class__ = RBLNAttention
        if self.use_deepstack:
            model.__class__ = _RBLNQwen3LLMModel
            for layer in layers:
                layer.__class__ = _RBLNQwen3VLDecoderLayer

    @staticmethod
    def get_model_state_cls():
        return Qwen3VLModelState

    # The encoder graph manager's: item specs and selection are upstream's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        return qwen_vl_encoder_token_budgets(vllm_config, qwen3_frame_tokens)

    def get_rbln_encoder_module(self) -> nn.Module:
        return _RBLNQwen3VisionEncoder(self.visual)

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
            EncoderInput(
                "pos_embeds", (num_patches, visual.hidden_size), axis=0, pad=0.0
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
        visual = self.visual
        merge = visual.spatial_merge_size
        ((_, h, w),) = self._get_grid_thw_by_modality(mm_kwargs)
        pos_embeds = pos_embed_interpolate_native(
            visual.pos_embed.weight.cpu(),
            1,
            h,
            w,
            visual.num_grid_per_side,
            merge,
            visual.dtype,
        )
        pos_ids = visual.rot_pos_ids(h, w, merge)
        cos_table, sin_table = visual.rotary_pos_emb.get_cos_sin(max(h, w))
        cos = cos_table.cpu()[pos_ids].flatten(1)
        sin = sin_table.cpu()[pos_ids].flatten(1)
        key_bias = torch.zeros(1, 1, h * w)
        return [
            [frame, pos_embeds, cos, sin, key_bias]
            for frame in self._get_pixel_values_by_modality(mm_kwargs).split(h * w)
        ]

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if deepstack_input_embeds is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        return self.language_model.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
        )
