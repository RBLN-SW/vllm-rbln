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
"""MiniMax-M2 for the RBLN model runner: upstream's, with RBLN forwards.

Upstream builds the model, and its decoder layer's attention and MoE, with no
hook to swap them, so once upstream's model is built, each of them and the
attention layer are made the RBLN classes below, which replace `forward` only.
"""

from itertools import islice

import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group, tensor_model_parallel_all_reduce
from vllm.model_executor.layers.minimax_rms_norm.rms_norm_tp import (
    MiniMaxText01RMSNormTP,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models import minimax_m2
from vllm.model_executor.models.utils import (
    PPMissingLayer,
    maybe_prefix,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class MiniMaxM2MoE(minimax_m2.MiniMaxM2MoE):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The RBLN MoE runner keeps [B, L, H] and takes the router itself, to
        # route after the RBLN DP multicast; the TP all-reduce is left here.
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            router=lambda x: self.gate(x.to(torch.float32))[0],
        )
        if self.tp_size > 1:
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states.to(hidden_states.dtype)


def _forward_qk(
    q_norm: MiniMaxText01RMSNormTP,
    k_norm: MiniMaxText01RMSNormTP,
    q: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RMSNorm over the last dim of q and k, its variance all-reduced across
    TP ranks. Upstream's `forward_qkv` takes 2D qkv and runs a fused CUDA
    all-reduce kernel instead."""
    orig_dtype = q.dtype
    q = q.to(torch.float32)
    k = k.to(torch.float32)
    q_var = q.pow(2).mean(dim=-1, keepdim=True)
    k_var = k.pow(2).mean(dim=-1, keepdim=True)
    if q_norm.tp_world > 1:
        qk_var = torch.cat([q_var, k_var], dim=-1)
        qk_var = tensor_model_parallel_all_reduce(qk_var) / q_norm.tp_world
        q_var, k_var = qk_var.chunk(2, dim=-1)
    q = q * torch.rsqrt(q_var + q_norm.variance_epsilon) * q_norm.weight
    k = k * torch.rsqrt(k_var + k_norm.variance_epsilon) * k_norm.weight
    return q.to(orig_dtype), k.to(orig_dtype)


class MiniMaxM2Attention(minimax_m2.MiniMaxM2Attention):
    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        # qkv is split on its last dim, not flattened to 2D: reshaping around
        # the [B, L, H] layout corrupts the compiled rotary and attention.
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = _forward_qk(self.q_norm, self.k_norm, q, k)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class MiniMaxM2Model(minimax_m2.MiniMaxM2Model):
    """Upstream's, with EAGLE3's aux states carried across pipeline stages as
    upstream's `LlamaModel` carries them; with one stage, upstream's forward."""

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

        aux_hidden_states: list[torch.Tensor] = []
        if get_pp_group().is_first_rank:
            self._maybe_add_hidden_state(
                aux_hidden_states, self.start_layer, hidden_states, residual
            )
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(positions, hidden_states, residual)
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


class MiniMaxM2ForCausalLM(minimax_m2.MiniMaxM2ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        model.__class__ = MiniMaxM2Model
        # As upstream's LlamaModel: the last stage keeps the input embedding
        # for a drafter that shares it.
        if isinstance(model.embed_tokens, PPMissingLayer) and (
            spec_decode_needs_target_embed(vllm_config)
        ):
            model.embed_tokens = VocabParallelEmbedding(
                model.config.vocab_size,
                model.config.hidden_size,
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "model.embed_tokens"),
            )
        for layer in model.layers[model.start_layer : model.end_layer]:
            layer.self_attn.__class__ = MiniMaxM2Attention
            layer.self_attn.attn.__class__ = RBLNAttention
            layer.block_sparse_moe.__class__ = MiniMaxM2MoE
