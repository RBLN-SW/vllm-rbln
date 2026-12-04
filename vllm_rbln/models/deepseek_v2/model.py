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

"""DeepSeek-V3 and V3.2 for the RBLN model runner: upstream's, with RBLN forwards.

Upstream builds the MoE block and the DSA indexer with no hook to swap them,
so once upstream's model is built, each is made the RBLN class below, which
replaces `forward` only, and the indexer's key cache takes the RBLN layout.
The MLA layer is the RBLN wrapper upstream builds through the plugin registry.
"""

import torch
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.model_executor.models import deepseek_v2
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_rbln.v1.attention.backends.mla.indexer import (
    RBLNDeepseekV32IndexerBackend,
    RBLNDeepseekV32IndexerScaleBackend,
)
from vllm_rbln.v1.attention.indexer_kv_dtype import is_fp8_rbln_indexer
from vllm_rbln.v1.attention.kv_cache_bindings import resolve_kv_cache


class DeepseekV2MoE(deepseek_v2.DeepseekV2MoE):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The RBLN MoE runner keeps [B, L, H], takes the router itself, and runs
        # the routed experts only: the routed scale, the shared experts and the
        # TP all-reduce are left here. Under fp16 the decoder layer keeps the
        # residual stream divided by the routed scale.
        final_hidden_states = self.experts(
            hidden_states=hidden_states, router=lambda x: self.gate(x)[0]
        )
        if hidden_states.dtype != torch.float16:
            final_hidden_states *= self.routed_scaling_factor
        if self.shared_experts is not None:
            shared_output = self.shared_experts(hidden_states)
            if hidden_states.dtype == torch.float16:
                shared_output *= 1.0 / self.routed_scaling_factor
            final_hidden_states = final_hidden_states + shared_output
        if self.tp_size > 1:
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states


class DeepseekV32IndexerCache(deepseek_v2.DeepseekV32IndexerCache):
    def get_attn_backend(self) -> type[RBLNDeepseekV32IndexerBackend]:
        return RBLNDeepseekV32IndexerBackend


class DeepseekV32IndexerScaleCache(deepseek_v2.DeepseekV32IndexerCache):
    """The per-token scale of an fp8 indexer key cache, a cache of its own."""

    def get_attn_backend(self) -> type[RBLNDeepseekV32IndexerScaleBackend]:
        return RBLNDeepseekV32IndexerScaleBackend


def indexer_topk(
    indexer: torch.nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """The top-k token indices the sparse MLA reads, from an indexer's q
    [B, L, heads, dim], k [B, L, dim] and head weights [B, L, heads]. The A.X
    indexers project these differently and score them the same way."""
    k_cache_layer = indexer.k_cache
    attn_metadata = get_forward_context().attn_metadata[k_cache_layer.prefix]
    scale_cache = k_cache_layer.scale_cache
    return torch.ops.rbln_custom_ops.sparse_attn_deepseek_indexer(
        q.transpose(1, 2).contiguous(),
        k.contiguous(),
        resolve_kv_cache(attn_metadata, k_cache_layer.prefix),
        torch.tensor(indexer.softmax_scale, dtype=torch.float32, device=q.device),
        weights.contiguous(),
        attn_metadata.seq_lens.to(torch.int32),
        attn_metadata.block_tables,
        indexer.topk_tokens,
        None
        if scale_cache is None
        else resolve_kv_cache(attn_metadata, scale_cache.prefix),
        is_prompt_sorted=attn_metadata.is_prompt_sorted,
        null_block_id=NULL_BLOCK_ID,
    )


def use_rbln_key_cache(indexer: torch.nn.Module, vllm_config: VllmConfig) -> None:
    """Give `indexer` the RBLN key cache: its keys in a cache of their own
    dtype, with an fp8 key's scale in a second cache beside it."""
    cache_config = vllm_config.cache_config
    # --attention-config indexer_kv_dtype, else --kv-cache-dtype ("auto").
    fp8_cache = is_fp8_rbln_indexer(
        cache_config.cache_dtype, vllm_config.attention_config
    )
    k_cache = indexer.k_cache
    k_cache.__class__ = DeepseekV32IndexerCache
    k_cache.head_dim = indexer.head_dim
    k_cache.dtype = torch.float8_e4m3fn if fp8_cache else torch.bfloat16
    k_cache.scale_cache = (
        DeepseekV32IndexerScaleCache(
            head_dim=1,
            dtype=RBLNDeepseekV32IndexerScaleBackend.cache_dtype(
                vllm_config.model_config.dtype
            ),
            prefix=f"{k_cache.prefix}.scale_cache",
            cache_config=cache_config,
        )
        if fp8_cache
        else None
    )


class Indexer(deepseek_v2.Indexer):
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

        kw, _ = self.wk_weights_proj(hidden_states)
        k = self.k_norm(kw[..., : self.head_dim])
        weights = kw[..., self.head_dim :] * (self.n_head**-0.5)
        k_pe, k_nope = torch.split(
            k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1
        )
        q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(2))
        q = torch.cat([q_pe, q_nope], dim=-1)
        k = torch.cat([k_pe.squeeze(2), k_nope], dim=-1)

        return indexer_topk(self, q, k, weights)


def use_rbln_layers(
    layer: deepseek_v2.DeepseekV2DecoderLayer, vllm_config: VllmConfig
) -> None:
    """Make a decoder layer's MoE block and indexer the RBLN ones. The MTP
    draft builds its block as the target builds its layers."""
    # Sequence-parallel MoE's dim-0 reduce_scatter assumes 2-D hidden states;
    # RBLN keeps them 3-D, so the layer runs unsplit and o_proj reduces again.
    if layer.use_sequence_parallel_moe:
        layer.use_sequence_parallel_moe = False
        layer.self_attn.o_proj.reduce_results = True
    if isinstance(layer.mlp, deepseek_v2.DeepseekV2MoE):
        layer.mlp.__class__ = DeepseekV2MoE
    indexer = layer.self_attn.indexer
    if indexer is not None:
        indexer.__class__ = Indexer
        use_rbln_key_cache(indexer, vllm_config)


class DeepseekV3ForCausalLM(deepseek_v2.DeepseekV3ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if not vllm_config.model_config.use_mla:
            raise NotImplementedError("RBLN runs DeepSeek-V3 only through MLA.")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            use_rbln_layers(layer, vllm_config)
