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

"""A.X-K2 for the RBLN model runner: the vendored model, with RBLN forwards.

The vendored copy builds its MoE block, DSA indexer and gated MLA wrapper with
no hook to swap them, so once it has built the model, each is made the RBLN
class below, as DeepSeek-V3's are. Its MLA wrapper subclasses upstream's, which
the RBLN wrapper replaces by name only, so its MLA layer is swapped here too.
"""

from itertools import islice
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.layernorm import LayerNorm
from vllm.model_executor.models.interfaces import EagleModelMixin
from vllm.sequence import IntermediateTensors

from vllm_rbln.model_executor.layers.attention import RBLNMLAAttention

# Aliases the config module the vendored model imports by its upstream name.
from vllm_rbln.models.axk2 import config as _config  # noqa: F401
from vllm_rbln.models.axk2.loader import load_frozen_module
from vllm_rbln.models.deepseek_v2.model import (
    DeepseekV2MoE,
    indexer_topk,
    use_rbln_key_cache,
)

_k2: Any = load_frozen_module("vllm.model_executor.models.axk2", "_skt_model.py")


class AXK2MoE(_k2.AXK2MoE):
    # DeepSeek-V3's block under other names: the same routed scale, shared
    # experts and TP all-reduce around the RBLN MoE runner.
    forward = DeepseekV2MoE.forward


class Indexer(_k2.Indexer):
    def forward(
        self,
        hidden_states: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb: torch.nn.Module,
    ) -> torch.Tensor:
        """[B, L, hidden] -> the top-k token indices the sparse MLA reads."""
        batch_size, seq_len, _ = hidden_states.shape

        q, _ = self.wq_b(qr)
        q = q.view(batch_size, seq_len, self.n_head, self.head_dim)
        q_pe, q_nope = torch.split(
            q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
        )

        k, _ = self.wk(hidden_states)
        k = self.k_norm(k)
        k_pe, k_nope = torch.split(
            k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
        )
        q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(2))
        q = torch.cat([q_pe, q_nope], dim=-1)
        k = torch.cat([k_pe.squeeze(2), k_nope], dim=-1)

        weights, _ = self.weights_proj(hidden_states)
        return indexer_topk(self, q, k, weights * (self.n_head**-0.5))


class AXK2GatedMultiHeadLatentAttentionWrapper(
    _k2.AXK2GatedMultiHeadLatentAttentionWrapper
):
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        llama_4_scaling: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[B, L, hidden] -> [B, L, hidden], q kept [B, L, heads, dim]."""
        assert not self.dsv3_pad, "RBLN runs A.X-K2 at its native MLA dims"
        batch_size, seq_len, _ = hidden_states.shape

        q_c_prenorm, kv_lora = self.fused_qkv_a_proj(hidden_states)[0].split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1
        )
        q_c = self.q_a_layernorm(q_c_prenorm)

        if self.attn_gate_fused:
            # q_b_proj takes [post-norm | pre-norm] and emits per head [q | gate].
            q_gate = self.q_b_proj(torch.cat([q_c, q_c_prenorm], dim=-1))[0].view(
                batch_size, seq_len, self.num_heads, self.qk_head_dim + self.v_head_dim
            )
            q, gate = q_gate.split([self.qk_head_dim, self.v_head_dim], dim=-1)
            attn_gate = gate.reshape(batch_size, seq_len, -1)
        else:
            q = self.q_b_proj(q_c)[0].view(
                batch_size, seq_len, self.num_heads, self.qk_head_dim
            )
            attn_gate = None

        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_c_normed = self.kv_a_layernorm(kv_c)

        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe.unsqueeze(2))
        q = torch.cat([q_nope, q_pe], dim=-1)

        topk_indices = None
        if self.indexer is not None:
            topk_indices = self.indexer(
                hidden_states, q_c, positions, self.indexer_rope_emb
            )

        if llama_4_scaling is not None:
            q *= llama_4_scaling

        attn_out = self.mla_attn(
            q, kv_c_normed, k_pe.squeeze(2), topk_indices=topk_indices
        )
        if attn_gate is not None:
            attn_out = attn_out * torch.sigmoid(attn_gate)
        return self.o_proj(attn_out)[0]


def use_rbln_layers(model: torch.nn.Module, vllm_config: VllmConfig) -> None:
    """Make the MoE block, the MLA layer and the indexer of each decoder layer
    this rank built the RBLN ones. A.X-K3 builds its layers on A.X-K2's."""
    for layer in islice(model.layers, model.start_layer, model.end_layer):
        if isinstance(layer.mlp, _k2.AXK2MoE):
            layer.mlp.__class__ = AXK2MoE
        mla = layer.self_attn.mla_attn
        mla.__class__ = AXK2GatedMultiHeadLatentAttentionWrapper
        mla.mla_attn.__class__ = RBLNMLAAttention
        indexer = layer.self_attn.indexer
        if indexer is None:
            continue
        indexer.__class__ = Indexer
        # Upstream's LayerNorm now defaults its weight to the model dtype; the
        # checkpoint's and the reference's key norm are fp32 (vllm#57172).
        indexer.k_norm = LayerNorm(indexer.head_dim, eps=1e-6, dtype=torch.float32)
        use_rbln_key_cache(indexer, vllm_config)


class AXK2Model(_k2.AXK2Model, EagleModelMixin):
    """The vendored model, with EAGLE3's aux states carried across pipeline
    stages as upstream's models carry them."""

    supports_aux_hidden_states_over_pp = True

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        remote_aux = self.collect_remote_aux_hidden_states(intermediate_tensors)

        llama_4_scaling_config = getattr(self.config, "llama_4_scaling", None)
        llama_4_scaling = None
        if llama_4_scaling_config is not None:
            llama_4_scaling = _k2._get_llama_4_scaling(
                original_max_position_embeddings=llama_4_scaling_config[
                    "original_max_position_embeddings"
                ],
                scaling_beta=llama_4_scaling_config["beta"],
                positions=positions,
            )

        aux_hidden_states: list[torch.Tensor] = []
        if get_pp_group().is_first_rank:
            self._maybe_add_hidden_state(
                aux_hidden_states, self.start_layer, hidden_states, residual
            )
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(
                positions, hidden_states, residual, llama_4_scaling
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )

        hidden_states, _ = self.norm(hidden_states, residual)

        aux_hidden_states = remote_aux + aux_hidden_states
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


class AXK2ForCausalLM(_k2.AXK2ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.model.__class__ = AXK2Model
        use_rbln_layers(self.model, vllm_config)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        # The vendored setter writes the tuple alone; the mixin's also lays
        # out the pipeline slots.
        self.model._set_aux_hidden_state_layers(layers)
