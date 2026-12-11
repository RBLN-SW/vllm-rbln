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

"""Qwen3.5 (and its MoE member) for the RBLN model runner: Qwen3-VL's RBLN
vision path and in-graph merge over upstream's GatedDeltaNet models.

Upstream builds the full-attention layer and the sparse MoE block with no hook
to swap them, so once the model is built, each is made the RBLN class below,
which replaces one method, and the attention layer is RBLN's. The GatedDeltaNet
layer is the RBLN one upstream builds through the plugin registry.
"""

from collections.abc import Iterable
from typing import ClassVar

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.models import qwen3_5, qwen3_5_mtp, qwen3_next
from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.qwen3_vl.model import (
    Qwen3VLForConditionalGeneration,
    RBLNQwen3VLMultiModalProcessor,
)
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


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
    info=qwen3_5.Qwen3_5ProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class Qwen3_5ForConditionalGeneration(
    Qwen3VLForConditionalGeneration, qwen3_5.Qwen3_5ForConditionalGeneration
):
    def use_rbln_layers(self) -> None:
        model = self.language_model.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            use_rbln_layers(layer)

    @staticmethod
    def get_model_state_cls():
        from vllm_rbln.v1.worker.model_states.mamba_hybrid import (
            RBLNMambaHybridModelState,
        )

        return RBLNMambaHybridModelState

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


@MULTIMODAL_REGISTRY.register_processor(
    RBLNQwen3VLMultiModalProcessor,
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
