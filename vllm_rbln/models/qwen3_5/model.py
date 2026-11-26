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

"""Qwen3.5 for the RBLN model runner: the RBLN multimodal class, with RBLN forwards.

Upstream builds the full-attention layer and the sparse MoE block with no hook
to swap them, so once the model is built, each is made the RBLN class below,
which replaces one method, and the attention layer is RBLN's. The GatedDeltaNet
layer is the RBLN one upstream builds through the plugin registry.
"""

from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.models import qwen3_next
from vllm.model_executor.models.qwen3_vl import pos_embed_interpolate_native
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.models.qwen3_5 import modeling as qwen3_5
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
from vllm_rbln.utils import EncoderInput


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


class Qwen3_5ForConditionalGeneration(
    qwen3_5.RBLNQwen3_5ForConditionalGeneration, SupportsRBLNEncoderGraph
):
    # The compiled vision encoder takes the patches normalized, as the
    # processor emits them when the device does not normalize.
    supports_mm_device_do_normalize = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.language_model.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            use_rbln_layers(layer)
        # The RBLN class derives its buckets apart, until the two merge.
        merge = vllm_config.model_config.hf_config.vision_config.spatial_merge_size
        assert self.mm_encoder_patch_buckets == [
            budget * merge**2
            for budget in self.get_rbln_encoder_token_budgets(vllm_config)
        ]

    # The encoder graph manager's: item specs and selection are upstream's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """Unset, powers of two from the default prefill chunk counted in
        patches up to the longest prefill chunk, none above the largest frame
        the processor emits, which is the last."""
        model_config = vllm_config.model_config
        mm_config = model_config.get_multimodal_config()
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        if not modalities:
            return []
        rbln_config = vllm_config.additional_config
        if rbln_config.encoder_token_budgets:
            return sorted(rbln_config.encoder_token_budgets)
        per_item = MULTIMODAL_REGISTRY.get_processing_info(
            model_config
        ).get_mm_max_tokens_per_item(
            seq_len=model_config.max_model_len, mm_counts=dict.fromkeys(modalities, 1)
        )
        max_tokens = max(per_item[m] for m in modalities)
        merge = model_config.hf_config.vision_config.spatial_merge_size
        top = max(
            RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS, rbln_config.max_prefill_chunk_size
        )
        budgets = [RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS // merge**2]
        while budgets[-1] * 2 < top:
            budgets.append(budgets[-1] * 2)
        budgets.append(top)
        return [b for b in budgets if b < max_tokens] + [max_tokens]

    def get_rbln_encoder_module(self) -> nn.Module:
        return qwen3_5._RBLNQwen3VisionEncoder(self.visual)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        return self._mm_input_specs(token_budget * self.visual.spatial_merge_size**2)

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


class Qwen3_5MoeForConditionalGeneration(
    Qwen3_5ForConditionalGeneration, qwen3_5.RBLNQwen3_5MoeForConditionalGeneration
):
    """The MoE member: the RBLN class's MoE constructor and loader under the
    swaps of the dense one."""


class Qwen3_5MTP(qwen3_5.RBLNQwen3_5MTP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for layer in self.model.layers:
            use_rbln_layers(layer)


class Qwen3_5MoeMTP(Qwen3_5MTP, qwen3_5.RBLNQwen3_5MoeMTP):
    """The MoE drafter: the RBLN class's MoE constructor under the swaps of
    the dense one."""
