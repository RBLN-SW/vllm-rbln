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

"""Qwen3.5 (and its MoE member) for the RBLN model runner: upstream's models,
with RBLN forwards and a compiled vision encoder.

Upstream builds the full-attention layer and the sparse MoE block with no hook
to swap them, so once the model is built, each is made the RBLN class below,
which replaces one method, and the attention layer is RBLN's. The GatedDeltaNet
layer is the RBLN one upstream builds through the plugin registry.

The vision tower runs as its own compiled graph at fixed token budgets, one
image or video temporal patch a run, its rotary and learned position
embeddings built on the host and a key mask hiding the padding.
"""

import math
from collections.abc import Iterable, Mapping
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.models import qwen3_5, qwen3_5_mtp, qwen3_next
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    pos_embed_interpolate_native,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
from vllm_rbln.utils import EncoderInput
from vllm_rbln.v1.attention.backends.gdn_attn import grouped_qkv_rows


class Qwen3NextAttention(qwen3_next.Qwen3NextAttention):
    def _project_qkv_gate(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The eager split + QK-RMSNorm + RoPE path, with every tensor kept in
        the leading dims of `qkv`: upstream flattens q and k to [tokens, ...]
        around the norms, and the gated product then broadcasts [batch, hidden]
        against [batch, 1, hidden]. The fused Triton path is CUDA/XPU only."""
        lead = qkv.shape[:-1]
        if self.attn_output_gate:
            q_gate, k, v = qkv.split(
                [self.q_size * 2, self.kv_size, self.kv_size], dim=-1
            )
            q, gate = torch.chunk(q_gate.view(*lead, self.num_heads, -1), 2, dim=-1)
            q = q.reshape(*lead, -1)
            gate = gate.reshape(*lead, -1)
        else:
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            gate = None
        q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(*lead, -1)
        k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(*lead, -1)
        q, k = self.rotary_emb(positions, q, k)
        return q, k, v, gate


class Qwen3NextSparseMoeBlock(qwen3_next.Qwen3NextSparseMoeBlock):
    def forward(
        self, hidden_states: torch.Tensor, already_sequence_parallel: bool = False
    ) -> torch.Tensor:
        # The RBLN MoE runner keeps [B, L, H], takes the router itself, and runs
        # the routed experts only, so the shared expert is added here.
        assert hidden_states.dim() == 3
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router=lambda h: self.gate(h)[0]
        )
        if self.shared_expert is not None:
            # Qwen2MoeMLP applies the shared expert's sigmoid gate itself.
            final_hidden_states = final_hidden_states + self.shared_expert(
                hidden_states
            )
        if self.tp_size > 1:
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states


def use_rbln_layers(layer: nn.Module) -> None:
    """Make a decoder layer's full attention and sparse MoE block the RBLN
    ones. The MTP drafter's layers are built as the target's."""
    if layer.layer_type == "full_attention":
        layer.self_attn.__class__ = Qwen3NextAttention
        layer.self_attn.attn.__class__ = RBLNAttention
    if isinstance(layer.mlp, qwen3_next.Qwen3NextSparseMoeBlock):
        layer.mlp.__class__ = Qwen3NextSparseMoeBlock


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
        """
        x = F.linear(patches, self.patch_weight, self.patch_bias) + pos_embeds
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        for block in self.blocks:
            x = block(x, cos, sin, key_bias)
        return self.visual.merger(x)


class RBLNQwen3_5MultiModalProcessor(Qwen3VLMultiModalProcessor):
    """Upstream's processor, refusing per request an image or a video frame
    above the engine's start-up limit, which the vision encoder budgets are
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
    RBLNQwen3_5MultiModalProcessor,
    info=qwen3_5.Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5ForConditionalGeneration(
    qwen3_5.Qwen3_5ForConditionalGeneration, SupportsRBLNEncoderGraph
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
                "Qwen3.5 video pruning is not supported on RBLN. Leave "
                "--video-pruning-rate unset."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.language_model.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            use_rbln_layers(layer)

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

    # The encoder graph manager's: item specs and selection are upstream's.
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
        per_item = MULTIMODAL_REGISTRY.get_processing_info(
            model_config
        ).get_mm_max_tokens_per_item(
            seq_len=model_config.max_model_len, mm_counts=dict.fromkeys(modalities, 1)
        )
        max_tokens = max(per_item[m] for m in modalities)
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


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3_5MultiModalProcessor,
    info=qwen3_5.Qwen3_5MoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5MoeForConditionalGeneration(
    Qwen3_5ForConditionalGeneration, qwen3_5.Qwen3_5MoeForConditionalGeneration
):
    """The MoE member (Qwen3.5-35B-A3B, Qwen3.6-35B-A3B): upstream's MoE model
    under the RBLN swaps and weight regrouping of the dense one."""


class Qwen3_5MTP(qwen3_5_mtp.Qwen3_5MTP):
    """Upstream's drafter with its layers numbered past the target's (the runner
    orders the KV caches by the number in a layer's name, one layer a number),
    built as the target's layers."""

    supports_rbln_multimodal_embeddings: ClassVar[bool] = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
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
            use_rbln_layers(layer)


class Qwen3_5MoeMTP(Qwen3_5MTP, qwen3_5_mtp.Qwen3_5MoeMTP):
    """Upstream's MoE drafter, numbered past the target's layers and built as
    the dense one."""
