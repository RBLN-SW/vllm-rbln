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

"""MiniMax-M3 for the RBLN model runner: its language model and the
multimodal class that builds it around a compiled vision encoder.

Upstream's MiniMax-M3 binds FlashInfer, CUDA and Triton kernels in its layers
and routes the NVFP4 experts through a per-token activation scale, so the
language model is RBLN's own: the MSA sparse attention and its lightning
indexer run as RBLN custom ops, and the MoE runs on the RBLN MoE runner. The
multimodal class reuses upstream's vision tower and processor.
"""

import math
from collections.abc import Iterable, Mapping
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature, PretrainedConfig
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.forward_context import get_forward_context
from vllm.inputs import ModalityData
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    MinimaxM3QKVParallelLinearWithIndexer,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    init_vllm_registered_model,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.models.minimax_m3.common import mm_preprocess
from vllm.models.minimax_m3.common.vision_tower import MiniMaxVLVisionModel
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import ImageItem, MultiModalFieldConfig
from vllm.multimodal.parse import (
    DictEmbeddingItems,
    ModalityDataItems,
    MultiModalDataParser,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.processors.minimax_m3 import (
    MiniMaxM3VLImageProcessor,
    MiniMaxM3VLVideoProcessor,
    resolve_max_long_side_pixel,
)
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype, set_default_torch_dtype
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheSpec,
    MLAAttentionSpec,
)

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.interfaces import EncoderInput, SupportsRBLNEncoderGraph
from vllm_rbln.models.minimax_m3.attention import (
    MSA_SPARSE_BLOCK_SIZE,
    RBLNMiniMaxM3IndexerBackend,
    RBLNMiniMaxM3SparseBackend,
)
from vllm_rbln.models.vision import GridThwEncoderItems, RotaryTable
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
from vllm_rbln.v1.attention.backends.flash_attention import _fp8_cache_dtype
from vllm_rbln.v1.attention.indexer_kv_dtype import is_fp8_rbln_indexer
from vllm_rbln.v1.attention.kv_cache_bindings import resolve_kv_cache
from vllm_rbln.v1.kv_cache import register_kv_cache
from vllm_rbln.v1.worker.model_states.default import DefaultModelState


class MiniMaxM3ModelState(DefaultModelState):
    def init_attn_backend(self, kv_cache_config):
        from math import gcd

        from vllm.v1.worker.utils import select_common_block_size

        groups, cg_support, sizes = super().init_attn_backend(kv_cache_config)
        msa_ids = [
            gid
            for gid, group_list in enumerate(groups)
            if any(
                group.backend
                in (RBLNMiniMaxM3SparseBackend, RBLNMiniMaxM3IndexerBackend)
                for group in group_list
            )
        ]
        if msa_ids:
            # The indexer's top-k indices address the MSA cache: both must
            # use the same kernel block, even if their manager pages differ.
            related = [group for gid in msa_ids for group in groups[gid]]
            common = select_common_block_size(
                gcd(*(sizes[gid] for gid in msa_ids)),
                [group.backend for group in related],
                [group.kv_cache_spec for group in related],
            )
            for gid in msa_ids:
                if sizes[gid] == common:
                    continue
                sizes[gid] = common
                for group in groups[gid]:
                    group.create_metadata_builders(
                        self.vllm_config, self.device, kernel_block_size=common
                    )
        return groups, cg_support, sizes


def _per_head_norm(
    x: torch.Tensor, norm: GemmaRMSNorm, num_heads: int, head_dim: int
) -> torch.Tensor:
    shape = x.shape
    x = x.view(*shape[:-1], num_heads, head_dim)
    return norm(x).view(shape)


class RBLNMiniMaxM3MLP(nn.Module):
    """Dense SwiGLU-OAI MLP (the leading dense layers and the shared expert)."""

    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.swiglu_alpha = float(config.swiglu_alpha)
        self.swiglu_beta = float(getattr(config, "swiglu_beta", 1.0))
        self.swiglu_limit = float(config.swiglu_limit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        gate = gate.clamp(max=self.swiglu_limit)
        up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        x = gate * torch.sigmoid(gate * self.swiglu_alpha) * (up + self.swiglu_beta)
        x, _ = self.down_proj(x)
        return x


class RBLNMiniMaxM3MoE(nn.Module):
    """Sigmoid-routed MoE with a routing-bias correction and a shared expert."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        if self.tp_size > config.num_local_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_local_experts}."
            )

        self.routed_scaling_factor = float(
            getattr(config, "routed_scaling_factor", 1.0)
        )
        self.n_shared_experts = getattr(config, "n_shared_experts", None)

        self.use_routing_bias = getattr(config, "use_routing_bias", False)
        if self.use_routing_bias:
            self.e_score_correction_bias = nn.Parameter(
                torch.empty(config.num_local_experts, dtype=torch.float32)
            )
            self.e_score_correction_bias.weight_loader = (
                RBLNMiniMaxM3MoE.ebias_weight_loader
            )
        else:
            self.e_score_correction_bias = None

        self.gate = GateLinear(
            config.hidden_size,
            config.num_local_experts,
            bias=False,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )

        self.shared_experts: RBLNMiniMaxM3MLP | None = None
        if self.n_shared_experts:
            self.shared_experts = RBLNMiniMaxM3MLP(
                config=config,
                intermediate_size=config.intermediate_size * self.n_shared_experts,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )

        self.experts = FusedMoEFactory(
            num_experts=config.num_local_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.e_score_correction_bias,
            renormalize=True,
            activation="swigluoai_uninterleave",
            swiglu_limit=config.swiglu_limit,
            swiglu_alpha=config.swiglu_alpha,
            swiglu_beta=getattr(config, "swiglu_beta", 1.0),
            routed_scaling_factor=self.routed_scaling_factor,
            router_logits_dtype=self.gate.out_dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
        )

    @staticmethod
    def ebias_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight.to(torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            router=lambda x: self.gate(x.to(torch.float32))[0],
        )
        final_hidden_states = final_hidden_states * self.routed_scaling_factor
        if self.shared_experts is not None:
            final_hidden_states = final_hidden_states + self.shared_experts(
                hidden_states
            )
        if self.tp_size > 1:
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)
        return final_hidden_states.to(hidden_states.dtype)


class RBLNMiniMaxM3Attention(nn.Module):
    """Dense attention with per-head Gemma QK norm and partial RoPE."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        cache_config: CacheConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )

        self.attn = RBLNAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = _per_head_norm(q, self.q_norm, self.num_heads, self.head_dim)
        k = _per_head_norm(k, self.k_norm, self.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        output, _ = self.o_proj(attn_output)
        return output


class RBLNMiniMaxM3IndexerCache(nn.Module, AttentionLayerBase):
    """Key-only side cache of the lightning indexer"""

    def __init__(
        self,
        head_dim: int,
        prefix: str,
        cache_config: CacheConfig | None = None,
    ) -> None:
        super().__init__()
        self.kv_cache = torch.tensor([])
        self.head_dim = head_dim
        vllm_config = get_current_vllm_config()
        cache_dtype = cache_config.cache_dtype if cache_config is not None else "auto"
        # An explicit fp8 index cache is e4m3, as upstream's and the DSA one;
        # "auto" under an fp8 K/V cache keeps that cache's fp8 format.
        if not is_fp8_rbln_indexer(cache_dtype, vllm_config.attention_config):
            cache_dtype = "auto"
        elif vllm_config.attention_config.indexer_kv_dtype == "fp8":
            cache_dtype = "fp8"
        self.fp8_dtype = _fp8_cache_dtype(cache_dtype)
        self.dtype = (
            kv_cache_dtype_str_to_dtype(cache_dtype, vllm_config.model_config)
            if self.fp8_dtype is not None
            else torch.bfloat16
        )
        self.prefix = prefix
        self.cache_config = cache_config
        context = vllm_config.compilation_config.static_forward_context
        register_kv_cache(context, prefix, self)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # Key-only: MLAAttentionSpec budgets one vector per token (not K + V).
        return MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_dim,
            dtype=self.dtype,
        )

    def forward(self) -> None: ...

    def get_attn_backend(self) -> type[RBLNMiniMaxM3IndexerBackend]:
        return RBLNMiniMaxM3IndexerBackend


class RBLNMiniMaxM3SparseAttention(nn.Module, AttentionLayerBase):
    """Block-sparse attention layer with the lightning-indexer"""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        cache_config: CacheConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.total_idx_heads = config.index_n_heads
        # index_q has one head per kv head and shards like K/V.
        self.num_idx_heads = self.num_kv_heads
        self.idx_head_dim = config.index_head_dim
        self.index_q_size = self.num_idx_heads * self.idx_head_dim
        self.topk_blocks = config.index_topk_blocks
        # The runner sorts every batch longest first (sort_batch_req_ids), which
        # the MSA indexer needs: it stops its partition loop at batch 0's last
        # partition.
        self.is_prompt_sorted = True
        if config.index_block_size != MSA_SPARSE_BLOCK_SIZE:
            raise NotImplementedError(
                "the RBLN MSA kernels are fixed to a 128-token sparse block; got "
                f"index_block_size={config.index_block_size}"
            )
        if config.index_local_blocks != 1:
            raise NotImplementedError("the kernels always attend the local block")

        self.qkv_proj = MinimaxM3QKVParallelLinearWithIndexer(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            self.total_idx_heads,
            self.idx_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
        )
        self.index_q_norm = GemmaRMSNorm(self.idx_head_dim, eps=config.rms_norm_eps)
        self.index_k_norm = GemmaRMSNorm(self.idx_head_dim, eps=config.rms_norm_eps)
        # index_dim == head_dim for M3, so the index branch shares the RoPE.
        assert self.idx_head_dim == self.head_dim
        self.index_rotary_emb = self.rotary_emb

        vllm_config = get_current_vllm_config()
        self.layer_name = f"{prefix}.attn"
        self.kv_cache_dtype = (
            cache_config.cache_dtype if cache_config is not None else "auto"
        )
        self.kv_cache_fp8_dtype = _fp8_cache_dtype(self.kv_cache_dtype)
        if (
            self.kv_cache_dtype not in ("auto", "bfloat16")
            and self.kv_cache_fp8_dtype is None
        ):
            raise NotImplementedError(
                "the RBLN MSA attention kernel reads a bf16 or fp8 K/V cache; got "
                f"kv_cache_dtype={self.kv_cache_dtype!r}"
            )
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, vllm_config.model_config
        )
        compilation_config = vllm_config.compilation_config
        if self.layer_name in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        compilation_config.static_forward_context[self.layer_name] = self
        self.kv_cache = torch.tensor([])  # replaced by the runner's bind

        self.indexer_cache = RBLNMiniMaxM3IndexerCache(
            head_dim=self.idx_head_dim,
            prefix=f"{self.layer_name}.indexer",
            cache_config=cache_config,
        )

        self.scale_tensor = torch.tensor(
            self.scaling, dtype=torch.float32, device=vllm_config.device_config.device
        )
        self.k_scale_tensor = torch.tensor(
            1.0, dtype=torch.float32, device=vllm_config.device_config.device
        )
        self.v_scale_tensor = torch.tensor(
            1.0, dtype=torch.float32, device=vllm_config.device_config.device
        )

    def get_attn_backend(self) -> type[RBLNMiniMaxM3SparseBackend]:
        return RBLNMiniMaxM3SparseBackend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return FullAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        num_heads, num_kv, groups, head_dim = (
            self.num_heads,
            self.num_kv_heads,
            self.num_queries_per_kv,
            self.head_dim,
        )

        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, index_q, index_k = qkv.split(
            [
                self.q_size,
                self.kv_size,
                self.kv_size,
                self.index_q_size,
                self.idx_head_dim,
            ],
            dim=-1,
        )
        q = _per_head_norm(q, self.q_norm, num_heads, head_dim)
        k = _per_head_norm(k, self.k_norm, num_kv, head_dim)
        q, k = self.rotary_emb(positions, q, k)
        index_q = _per_head_norm(
            index_q, self.index_q_norm, self.num_idx_heads, self.idx_head_dim
        )
        index_k = self.index_k_norm(index_k)
        index_q, index_k = self.index_rotary_emb(positions, index_q, index_k)

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if isinstance(attn_metadata, dict):
            main_metadata = attn_metadata[self.layer_name]
            index_metadata = attn_metadata[self.indexer_cache.prefix]
        else:
            main_metadata = index_metadata = attn_metadata
        kv_cache = resolve_kv_cache(main_metadata, self.layer_name)
        index_cache = resolve_kv_cache(index_metadata, self.indexer_cache.prefix)

        q5 = q.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
        q5 = q5.view(batch, num_kv, groups, seq_len, head_dim)
        k5 = k.view(batch, seq_len, num_kv, head_dim).transpose(1, 2)
        k5 = k5.view(batch, num_kv, 1, seq_len, head_dim)
        v5 = v.view(batch, seq_len, num_kv, head_dim).transpose(1, 2)
        v5 = v5.view(batch, num_kv, 1, seq_len, head_dim)
        index_q4 = (
            index_q.view(batch, seq_len, self.num_idx_heads, self.idx_head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        index_k3 = index_k.contiguous()

        topk_index = torch.ops.rbln_custom_ops.sparse_attn_minimax_m3_indexer(
            index_q4,
            index_k3,
            index_cache,
            self.scale_tensor,
            index_metadata.seq_lens.to(torch.int32),
            index_metadata.block_tables,
            self.topk_blocks,
            *(
                (self.k_scale_tensor, self.indexer_cache.fp8_dtype)
                if self.indexer_cache.fp8_dtype is not None
                else ()
            ),
            is_prompt_sorted=self.is_prompt_sorted,
            null_block_id=NULL_BLOCK_ID,
        )
        attn_output = torch.ops.rbln_custom_ops.sparse_attn_minimax_m3_msa(
            q5,
            k5,
            v5,
            kv_cache,
            self.scale_tensor,
            main_metadata.seq_lens.to(torch.int32),
            main_metadata.block_tables,
            topk_index,
            *(
                (self.k_scale_tensor, self.v_scale_tensor, self.kv_cache_fp8_dtype)
                if self.kv_cache_fp8_dtype is not None
                else ()
            ),
            is_prompt_sorted=self.is_prompt_sorted,
            null_block_id=NULL_BLOCK_ID,
        )
        # [B, H_kv, G, L, D] -> [B, L, H * D]
        attn_output = attn_output.view(batch, num_heads, seq_len, head_dim).transpose(
            1, 2
        )
        attn_output = attn_output.reshape(batch, seq_len, num_heads * head_dim)
        output, _ = self.o_proj(attn_output)
        return output


class RBLNMiniMaxM3DecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.hidden_size = config.hidden_size
        layer_id = int(prefix.split(sep=".")[-1])
        self.layer_id = layer_id

        if config.layer_types[layer_id] == "minimax_m3_sparse":
            self.self_attn = RBLNMiniMaxM3SparseAttention(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                cache_config=cache_config,
            )
        else:
            self.self_attn = RBLNMiniMaxM3Attention(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
                cache_config=cache_config,
            )

        self.is_moe_layer = config.mlp_layer_types[layer_id] == "sparse"
        if self.is_moe_layer:
            self.block_sparse_moe = RBLNMiniMaxM3MoE(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"{prefix}.block_sparse_moe",
            )
        else:
            self.mlp = RBLNMiniMaxM3MLP(
                config=config,
                intermediate_size=config.dense_intermediate_size,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )

        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        if self.is_moe_layer:
            hidden_states = self.block_sparse_moe(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class RBLNMiniMaxM3Model(nn.Module, EagleModelMixin):
    fall_back_to_pt_during_load = False
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: RBLNMiniMaxM3DecoderLayer(
                vllm_config=vllm_config, prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )

        if get_pp_group().is_last_rank:
            self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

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
        # islice, not a slice: on torch >= 2.12 Dynamo lifts the parameters of a
        # sliced ModuleList into graph inputs, and the compiler then sees no
        # constant weights (an MXFP8 dense cannot pack).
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

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return fused_moe_make_expert_params_mapping(
            self,
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.num_local_experts,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping: list[tuple[str, str, int | str]] = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".qkv_proj", ".index_q_proj", "index_q"),
            (".qkv_proj", ".index_k_proj", "index_k"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]
        expert_params_mapping = self.get_expert_mapping()

        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()
        for name, loaded_weight in weights:
            # The MTP module is not modeled.
            if "mtp." in name:
                continue
            # The checkpoint stores the MXFP8 block scales as `weight_scale_inv`;
            # the linear methods expose them as `weight_scale`.
            if "weight_scale_inv" in name:
                name = name.replace("weight_scale_inv", "weight_scale")

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if ("block_sparse_moe.experts." in name) and name not in params_dict:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for (
                    param_name,
                    weight_name,
                    expert_id,
                    expert_shard_id,
                ) in expert_params_mapping:
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=expert_shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    remapped = maybe_remap_kv_scale_name(name, params_dict)
                    if remapped is None:
                        continue
                    name = remapped
                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


class RBLNMiniMaxM3SparseForCausalLM(nn.Module, SupportsPP, SupportsEagle3):
    """MiniMax M3 (sparse/dense backbone) for causal language modeling."""

    @staticmethod
    def get_model_state_cls():
        return MiniMaxM3ModelState

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = RBLNMiniMaxM3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights)


class _RBLNMiniMaxM3VLProcessingInfo(mm_preprocess.MiniMaxM3VLProcessingInfo):
    def get_data_parser(self) -> MultiModalDataParser:
        return _RBLNMiniMaxM3VLDataParser(
            self.get_image_processor().merge_size,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_max_image_tokens(self) -> int:
        return self._max_frame_tokens(self.get_image_processor(), "image")

    def get_max_video_frame_tokens(self) -> int:
        return self._max_frame_tokens(self.get_video_processor(), "video")

    def _max_frame_tokens(
        self,
        processor: MiniMaxM3VLImageProcessor | MiniMaxM3VLVideoProcessor,
        modality: str,
    ) -> int:
        """The most tokens a frame resizes to under the start-up kwargs, which
        the compiled encoder is sized to: upstream's bound is the largest a
        request's `detail` can reach. `compute_aligned_size` caps both sides at
        the resolved long side, so the largest frame is that square."""
        merged = self.ctx.get_merged_mm_kwargs({})
        scoped = merged.get("images_kwargs" if modality == "image" else "videos_kwargs")
        if isinstance(scoped, Mapping):
            merged = {**merged, **scoped}
        long_side = resolve_max_long_side_pixel(
            merged.get("detail", processor.detail),
            merged.get("max_long_side_pixel", processor.max_long_side_pixel),
            modality=modality,
        )
        return (long_side // (processor.patch_size * processor.merge_size)) ** 2


class _RBLNMiniMaxM3VLMultiModalProcessor(mm_preprocess.MiniMaxM3VLMultiModalProcessor):
    def _call_hf_processor(
        self, hf_data: Mapping[str, object], hf_kwargs: Mapping[str, object]
    ) -> BatchFeature:
        outputs = super()._call_hf_processor(hf_data, hf_kwargs)

        merge = self.info.get_image_processor().merge_size
        for modality, max_frame_tokens in (
            ("image", self.info.get_max_image_tokens),
            ("video", self.info.get_max_video_frame_tokens),
        ):
            if f"{modality}_grid_thw" not in outputs:
                continue
            limit = max_frame_tokens() * merge**2
            for grid in outputs[f"{modality}_grid_thw"].tolist():
                if grid[1] * grid[2] > limit:
                    raise ValueError(
                        f"The {modality} grid {grid} has {grid[1] * grid[2]} patches "
                        f"a frame, more than the {limit} the RBLN vision encoder is "
                        "compiled for. Lower the request's resize limits, or raise "
                        "the startup limits in --mm-processor-kwargs."
                    )
        return outputs


class _RBLNMiniMaxM3VisionBlock(nn.Module):
    def __init__(self, layer, num_heads, head_dim) -> None:
        super().__init__()
        self.layer = layer
        self.num_heads = num_heads
        self.head_dim = head_dim

    @torch.compiler.nested_compile_region
    def forward(self, hidden, cos, sin, key_bias, rot):
        n = hidden.shape[0]
        layer, attn = self.layer, self.layer.self_attn
        qkv, _ = attn.qkv_proj(layer.layer_norm1(hidden))
        qkv = qkv.view(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q * cos + torch.matmul(q, rot) * sin
        k = k * cos + torch.matmul(k, rot) * sin
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.head_dim**-0.5 + key_bias[0]
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out, _ = attn.out_proj(out.transpose(0, 1).reshape(n, -1))
        hidden = hidden + out
        mlp, _ = layer.fc1(layer.layer_norm2(hidden))
        mlp, _ = layer.fc2(layer.act(mlp))
        return hidden + mlp


class _RBLNVisionEncoder(nn.Module):
    def __init__(self, tower: nn.Module, out_dtype: torch.dtype):
        super().__init__()
        vm = tower.vision_model
        attn = vm.encoder.layers[0].self_attn
        self.tower = tower
        self.out_dtype = out_dtype
        self.num_heads = attn.num_heads_per_partition
        self.head_dim = attn.head_dim
        self.blocks = nn.ModuleList(
            _RBLNMiniMaxM3VisionBlock(layer, self.num_heads, self.head_dim)
            for layer in vm.encoder.layers
        )
        w = vm.embeddings.patch_embedding.weight
        self.patch_weight = w.reshape(w.shape[0], -1)
        half = (vm.t_dim + vm.h_dim + vm.w_dim) // 2
        rot = torch.zeros(self.head_dim, self.head_dim)
        for j in range(half):
            rot[j + half, j] = -1.0
            rot[j, j + half] = 1.0
        self.rot = rot.to(device=w.device, dtype=w.dtype)

    def forward(
        self,
        pixel_values: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        vm = self.tower.vision_model
        hidden = vm.pre_layrnorm(F.linear(pixel_values, self.patch_weight))
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        for block in self.blocks:
            hidden = block(hidden, cos, sin, key_bias, self.rot)
        hidden = self.tower.multi_modal_projector(hidden)
        return self.tower.patch_merge_mlp(hidden).to(self.out_dtype)


class _RBLNMiniMaxM3VLDataParser(MultiModalDataParser):
    # NOTE(RBLN): upstream declares none for MiniMax-M3, so an EC producer
    # publishes no grid and an image cannot reach a consumer as a metadata-only
    # reference. Declared as Qwen2-VL does for image transfers.
    embedding_fields = {
        "image": {"image_embeds": "values", "image_grid_thw": "metadata"},
    }

    def __init__(self, merge_size: int, *args, **kwargs) -> None:
        self._merge_size = merge_size
        super().__init__(*args, **kwargs)

    def _parse_image_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[ImageItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if not isinstance(data, dict):
            return super()._parse_image_data(data)

        def fields_config(
            hf_inputs: Mapping[str, torch.Tensor],
        ) -> Mapping[str, MultiModalFieldConfig]:
            grid_thw = hf_inputs["image_grid_thw"]
            return {
                "image_embeds": MultiModalFieldConfig.flat_from_sizes(
                    "image", grid_thw.prod(-1) // self._merge_size**2
                ),
                "image_grid_thw": MultiModalFieldConfig.batched(
                    "image", keep_on_cpu=True
                ),
            }

        required, optional = self.embedding_field_sets("image")
        return DictEmbeddingItems(
            data,
            modality="image",
            required_fields=required,
            optional_fields=optional,
            fields_factory=fields_config,
        )


@MULTIMODAL_REGISTRY.register_processor(
    _RBLNMiniMaxM3VLMultiModalProcessor,
    info=_RBLNMiniMaxM3VLProcessingInfo,
    dummy_inputs=mm_preprocess.MiniMaxM3VLDummyInputsBuilder,
)
class MiniMaxM3SparseForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsPP,
    SupportsEagle3,
    GridThwEncoderItems,
    SupportsRBLNEncoderGraph,
):
    """Upstream's vision tower and processor around the RBLN language model,
    with the tower compiled for the encoder graph manager: one image, or one
    video segment of at most `vision_segment_max_frames` temporal patches, a
    run."""

    get_model_state_cls = staticmethod(
        RBLNMiniMaxM3SparseForCausalLM.get_model_state_cls
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "multi_modal_projector.": "vision_tower.multi_modal_projector.",
            "patch_merge_mlp.": "vision_tower.patch_merge_mlp.",
        },
        orig_to_new_substr={
            ".mlp.fc1.": ".fc1.",
            ".mlp.fc2.": ".fc2.",
        },
    )

    vision_tower_attr = "vision_tower"

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        # The chat parser asks with "image_embeds" for an image sent as embeddings,
        # as the EPD proxy sends one to an EC consumer. Qwen2-VL matches it the
        # same way.
        if modality.startswith("image"):
            return mm_preprocess.MiniMaxM3VLProcessingInfo.IMAGE_TOKEN
        if modality == "video":
            return mm_preprocess.MiniMaxM3VLProcessingInfo.VIDEO_TOKEN
        raise ValueError(f"Unsupported modality: {modality!r}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.vision_tower = None
        self.mm_embeds_dtype = vllm_config.model_config.dtype
        mm_config = vllm_config.model_config.multimodal_config
        if (
            mm_config.get_limit_per_prompt("video") > 0
            and getattr(config.vision_config, "vision_segment_max_frames", None) is None
        ):
            raise ValueError(
                "RBLN MiniMax-M3 video encoding does not support "
                "vision_segment_max_frames=None. Disable video with "
                "--limit-mm-per-prompt '{\"video\": 0}' to serve images or text."
            )
        if get_pp_group().is_first_rank and self.get_rbln_encoder_token_budgets(
            vllm_config
        ):
            with set_default_torch_dtype(torch.float32):
                self.vision_tower = MiniMaxVLVisionModel(
                    config=config.vision_config,
                    text_hidden_size=config.text_config.hidden_size,
                    projector_hidden_size=getattr(
                        config, "projector_hidden_size", None
                    ),
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "vision_tower"),
                )
            vm = self.vision_tower.vision_model
            # One cos/sin table per 3D-RoPE axis.
            self._rotary_tables = tuple(
                RotaryTable(inv_freq)
                for inv_freq in (vm.inv_freq_t, vm.inv_freq_h, vm.inv_freq_w)
            )

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["MiniMaxM3SparseForCausalLM"],
            )
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )

    @property
    def model(self) -> nn.Module:
        return self.language_model.model

    @property
    def lm_head(self) -> nn.Module:
        return self.language_model.lm_head

    @property
    def logits_processor(self) -> nn.Module:
        return self.language_model.logits_processor

    # The encoder graph manager's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """Unset, powers of two from the default prefill chunk counted in
        patches up to the longest prefill chunk, none above the largest input,
        then the processor's largest image and its largest video segment (as
        many frames at the largest as a segment holds). A set list must reach
        both."""
        model_config = vllm_config.model_config
        mm_config = model_config.get_multimodal_config()
        limits = {m: mm_config.get_limit_per_prompt(m) > 0 for m in ("image", "video")}
        if not any(limits.values()):
            return []
        info = MULTIMODAL_REGISTRY.create_processor(model_config).info
        bounds = set()
        if limits["image"]:
            bounds.add(info.get_max_image_tokens())
        if limits["video"]:
            frames = model_config.hf_config.vision_config.vision_segment_max_frames
            bounds.add(frames * info.get_max_video_frame_tokens())
        rbln_config = vllm_config.additional_config
        budgets = sorted(rbln_config.encoder_token_budgets)
        if not budgets:
            merge = info.get_image_processor().merge_size
            top = max(
                RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS, rbln_config.max_prefill_chunk_size
            )
            budgets = [RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS // merge**2]
            while budgets[-1] * 2 < top:
                budgets.append(budgets[-1] * 2)
            budgets.append(top)
            # Each modality's own bound is a budget: an image and a video
            # segment differ.
            return sorted({b for b in budgets if b < max(bounds)} | bounds)
        if budgets[-1] < max(bounds):
            raise ValueError(
                f"encoder_token_budgets {budgets} must reach {max(bounds)} output "
                "tokens, the processor's upper bound for an image or video "
                "segment. Add a budget that large, or lower the resize limits in "
                "--mm-processor-kwargs."
            )
        return budgets

    def get_rbln_encoder_module(self) -> nn.Module:
        assert self.vision_tower is not None
        return _RBLNVisionEncoder(self.vision_tower, self.mm_embeds_dtype)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        tower = self.vision_tower
        assert tower is not None
        vm = tower.vision_model
        num_patches = token_budget * tower.spatial_merge_size**2
        patch_dim = math.prod(vm.embeddings.patch_embedding.weight.shape[1:])
        head_dim = vm.encoder.layers[0].self_attn.head_dim
        return [
            EncoderInput(
                "pixel_values",
                (num_patches, patch_dim),
                axis=0,
                pad=0.0,
                use_registered_host_buffer=True,
            ),
            EncoderInput("cos", (num_patches, head_dim), axis=0, pad=1.0),
            EncoderInput("sin", (num_patches, head_dim), axis=0, pad=0.0),
            EncoderInput(
                "key_bias",
                (1, 1, 1, num_patches),
                axis=3,
                pad=-30000.0,
                allow_prefix_copy=False,
            ),
        ]

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """One run a segment of at most `vision_segment_max_frames` temporal
        patches. The 3D RoPE layout is `[t, h, w, t, h, w]` in the rotary
        prefix of each head, time from zero within each segment; an identity
        rotation keeps the head's other channels."""
        tower = self.vision_tower
        assert tower is not None
        key = "pixel_values" if "pixel_values" in mm_kwargs else "pixel_values_videos"
        grid_key = "image_grid_thw" if key == "pixel_values" else "video_grid_thw"
        ((t, h, w),) = mm_kwargs[grid_key].tolist()
        pixels = mm_kwargs[key]
        merge = tower.spatial_merge_size
        frames = tower.vision_model.vision_segment_max_frames or t
        head_dim = tower.vision_model.encoder.layers[0].self_attn.head_dim
        time_table, height_table, width_table = self._rotary_tables
        # A frame's patch positions in the order the patches arrive.
        frame_h_ids, frame_w_ids = (
            ids.reshape(h // merge, merge, w // merge, merge)
            .permute(0, 2, 1, 3)
            .flatten()
            for ids in (
                torch.arange(h).unsqueeze(1).expand(-1, w),
                torch.arange(w).unsqueeze(0).expand(h, -1),
            )
        )
        runs = []
        for start in range(0, t, frames):
            seg_t = min(frames, t - start)
            num_patches = seg_t * h * w
            t_ids = torch.arange(seg_t).unsqueeze(1).expand(-1, h * w).flatten()
            h_ids, w_ids = frame_h_ids.repeat(seg_t), frame_w_ids.repeat(seg_t)
            time_cos, time_sin = time_table.rows(seg_t)
            height_cos, height_sin = height_table.rows(h)
            width_cos, width_sin = width_table.rows(w)
            cos_half = torch.cat(
                [time_cos[t_ids], height_cos[h_ids], width_cos[w_ids]], dim=-1
            )
            sin_half = torch.cat(
                [time_sin[t_ids], height_sin[h_ids], width_sin[w_ids]], dim=-1
            )
            half = cos_half.shape[-1]
            cos = torch.ones(num_patches, head_dim)
            sin = torch.zeros(num_patches, head_dim)
            cos[:, :half] = cos[:, half : 2 * half] = cos_half
            sin[:, :half] = sin[:, half : 2 * half] = sin_half
            runs.append(
                [
                    pixels[start * h * w : start * h * w + num_patches],
                    cos,
                    sin,
                    torch.zeros(1, 1, 1, num_patches),
                ]
            )
        return runs

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        """Embeddings sent in place of an image, one tensor an image: the
        encoder graph manager runs every image and video it is sent."""
        image_embeds = kwargs.get("image_embeds")
        assert isinstance(image_embeds, torch.Tensor), sorted(kwargs)
        grid_thw = kwargs["image_grid_thw"]
        assert isinstance(grid_thw, torch.Tensor)
        assert self.vision_tower is not None
        merge = self.vision_tower.spatial_merge_size
        sizes = (grid_thw.prod(-1) // merge**2).tolist()
        return tuple(image_embeds.split(sizes))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def maybe_text_only():
            for name, weight in self.hf_to_vllm_mapper.apply(weights):
                if self.vision_tower is None and name.startswith("vision_tower."):
                    continue
                yield name, weight

        loader = AutoWeightsLoader(self)
        return loader.load_weights(maybe_text_only())
