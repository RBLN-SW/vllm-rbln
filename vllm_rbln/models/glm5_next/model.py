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

"""GLM-5.3 for the RBLN model runner, on the Transformers config vLLM 0.34 builds.

The RBLN model is its own: the DSA attention keeps its latent, index-key,
index-scale and tail caches on the GLM-5.3 RBLN backend, and each KDA layer its
state, conv and draft caches, none of which upstream's MLA wrapper or Mamba
layer can carry, so upstream's language model is not subclassed. The vision
tower, processor and the Transformers config are upstream's.

The model groups its caches itself (upstream's SupportsKVCacheGrouping): the
MLA latent and indexer caches share one block table, and the KDA states are
groups whose pages the RBLN KV cache config builder lays on the MLA latent
blocks.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from rebel.ops.torch_custom_ops.kda import CHUNK as KDA_CHUNK
from rebel.ops.torch_custom_ops.kda import CONV_LANES
from rebel.ops.torch_custom_ops.sparse_attn_glm5 import hadamard_128
from torch import nn
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.utils import divide, get_pp_indices
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    fused_moe_make_expert_params_mapping,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import (
    default_weight_loader,
    sharded_weight_loader,
)
from vllm.model_executor.models.glm4_1v import (
    Glm4vDummyInputsBuilder,
    Glm4vForConditionalGeneration,
)
from vllm.model_executor.models.interfaces import (
    SupportsKVCacheGrouping,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.glm5next.common.model import (
    _MHC_POST_MULT_VALUE,
    _VISION_RMS_NORM_EPS,
)
from vllm.models.glm5next.common.multimodal import (
    Glm5NextMultiModalProcessor,
    Glm5NextProcessingInfo,
    Glm5NextVisionTransformer,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_planning import create_kv_cache_group_specs
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

import vllm_rbln.utils as rbln_utils
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.models.vision import GridThwEncoderItems
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
from vllm_rbln.utils import EncoderInput, is_prefill_step
from vllm_rbln.v1.attention.backends.flash_attention import (
    RBLNFlashAttentionMetadata,
)
from vllm_rbln.v1.attention.backends.glm5_next import (
    KDA_CONV,
    KDA_DRAFT,
    KDA_RESIDUAL,
    KDA_STATE,
    RBLNGlm5NextCacheBackend,
    RBLNGlm5NextIndexerBackend,
    RBLNGlm5NextStateMetadata,
    kda_cache_name,
)
from vllm_rbln.v1.attention.kv_cache_bindings import resolve_kv_cache
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec, RBLNMambaSpec

SLOT_DSA_LATENT, SLOT_DSA_INDEX_KEY, SLOT_DSA_INDEX_SCALE, SLOT_DSA_INDEX_TAIL = range(
    4
)
# The 3 taps before a step's first token, and room for one MTP draft.
KDA_CONV_RING = 4
# The KDA q / k L2 norm's eps (the reference modeling's l2norm):
# x * rsqrt(sum(x^2) + eps).
KDA_QK_NORM_EPS = 1e-6


class _RBLNGlm5NextCache(nn.Module, AttentionLayerBase):
    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix
        self.kv_cache = torch.tensor([])
        vllm_config = get_current_vllm_config()
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def forward(self) -> None: ...


class RBLNGlm5NextStateCache(_RBLNGlm5NextCache):
    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        # A state a request, or with prefix caching ("align") a checkpoint a KV
        # block. The extent of an fp8 MLA latent block: [block_size, kv_lora_rank]
        # bytes.
        latent_block = (
            vllm_config.cache_config.block_size,
            vllm_config.model_config.hf_text_config.kv_lora_rank,
        )
        return RBLNMambaSpec(
            block_size=vllm_config.cache_config.mamba_block_size,
            shapes=(latent_block,),
            dtypes=(torch.uint8,),
            mamba_cache_mode=vllm_config.cache_config.mamba_cache_mode,
        )

    def get_attn_backend(self) -> type[RBLNGlm5NextCacheBackend]:
        return RBLNGlm5NextCacheBackend

    def inputs(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, RBLNGlm5NextStateMetadata]:
        metadata = get_forward_context().attn_metadata[self.prefix]
        assert isinstance(metadata, RBLNGlm5NextStateMetadata), type(metadata)
        assert metadata.load_blocks is not None and metadata.store_blocks is not None
        state = resolve_kv_cache(metadata, self.prefix)
        return (
            state,
            metadata.load_blocks.view(-1),
            metadata.store_blocks.view(-1),
            metadata,
        )


class RBLNGlm5NextPagedCache(_RBLNGlm5NextCache):
    def __init__(
        self,
        prefix: str,
        head_size: int,
        dtype: torch.dtype,
        tokens_per_state: int,
        backend: type,
    ) -> None:
        super().__init__(prefix)
        self.head_size = head_size
        self.dtype = dtype
        self.tokens_per_state = tokens_per_state
        self.backend = backend

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=self.dtype,
            tokens_per_state=self.tokens_per_state,
        )

    def get_attn_backend(self) -> type:
        return self.backend

    def inputs(self) -> tuple[torch.Tensor, torch.Tensor, RBLNFlashAttentionMetadata]:
        """(cache, block_table, metadata)."""
        metadata = get_forward_context().attn_metadata[self.prefix]
        return (
            resolve_kv_cache(metadata, self.prefix),
            metadata.block_tables,
            metadata,
        )


class RBLNGlm5NextAuxCache(_RBLNGlm5NextCache):
    def __init__(
        self,
        prefix: str,
        owner: str,
        block_shape: tuple[int, ...],
        dtype: torch.dtype,
        prefix_cacheable: bool = True,
        head_axis: int | None = None,
        verify_only: bool = False,
    ) -> None:
        super().__init__(prefix)
        self.owner = owner
        self.block_shape = block_shape
        self.dtype = dtype
        self.prefix_cacheable = prefix_cacheable
        self.head_axis = head_axis
        self.verify_only = verify_only

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> None:
        return None

    def get_aux_cache_spec(self, vllm_config: VllmConfig) -> RBLNBlockAuxSpec:
        return RBLNBlockAuxSpec(
            self.owner,
            self.block_shape,
            self.dtype,
            prefix_cacheable=self.prefix_cacheable,
            head_axis=self.head_axis,
            verify_only=self.verify_only,
        )

    def get_attn_backend(self) -> type[RBLNGlm5NextCacheBackend]:
        return RBLNGlm5NextCacheBackend

    def inputs(self) -> torch.Tensor:
        metadata = get_forward_context().attn_metadata[self.owner]
        return resolve_kv_cache(metadata, self.prefix)


def _swiglu_clamped(
    gate: torch.Tensor, up: torch.Tensor, limit: float | None
) -> torch.Tensor:
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


class RBLNGlm5NextMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        swiglu_limit: float | None,
        quant_config: QuantizationConfig | None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.swiglu_limit = swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        x, _ = self.down_proj(_swiglu_clamped(gate, up, self.swiglu_limit))
        return x


class RBLNGlm5NextMoE(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert config.hidden_act == "silu"
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            params_dtype=torch.float32,
            out_dtype=torch.float32,
            prefix=f"{prefix}.gate",
        )
        assert config.topk_method == "noaux_tc"
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.shared_experts = RBLNGlm5NextMLP(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            config.swiglu_limit,
            quant_config,
            reduce_results=False,
            prefix=f"{prefix}.shared_experts",
        )
        self.experts = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=config.n_group > 1,
            num_expert_group=config.n_group if config.n_group > 1 else None,
            topk_group=config.topk_group if config.n_group > 1 else None,
            prefix=f"{prefix}.experts",
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            router_logits_dtype=torch.float32,
            swiglu_limit=config.swiglu_limit,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        routed = self.experts(
            hidden_states=hidden_states,
            router=lambda x: self.gate(x.to(torch.float32))[0],
        )
        out = routed * self.routed_scaling_factor + self.shared_experts(hidden_states)
        if self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out


class RBLNGlm5NextKDA(nn.Module):
    def __init__(self, config: PretrainedConfig, prefix: str) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_heads = divide(config.linear_num_heads, self.tp_size)
        self.head_dim = config.linear_head_dim
        self.lower_bound = config.linear_lower_bound
        proj = self.num_heads * self.head_dim
        full_proj = config.linear_num_heads * self.head_dim
        taps = config.linear_conv_kernel_dim

        def linear(name: str, in_size: int, out_size: int) -> ColumnParallelLinear:
            return ColumnParallelLinear(
                in_size, out_size, bias=False, prefix=f"{prefix}.{name}"
            )

        self.q_proj = linear("q_proj", hidden_size, full_proj)
        self.k_proj = linear("k_proj", hidden_size, full_proj)
        self.v_proj = linear("v_proj", hidden_size, full_proj)
        self.b_proj = linear("b_proj", hidden_size, config.linear_num_heads)
        self.f_a_proj = ReplicatedLinear(
            hidden_size, self.head_dim, bias=False, prefix=f"{prefix}.f_a_proj"
        )
        self.f_b_proj = linear("f_b_proj", self.head_dim, full_proj)
        self.g_a_proj = ReplicatedLinear(
            hidden_size, self.head_dim, bias=False, prefix=f"{prefix}.g_a_proj"
        )
        self.g_b_proj = linear("g_b_proj", self.head_dim, full_proj)
        self.q_conv1d = linear("q_conv1d", taps, full_proj)
        self.k_conv1d = linear("k_conv1d", taps, full_proj)
        self.v_conv1d = linear("v_conv1d", taps, full_proj)
        for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d):
            # The checkpoint's depthwise [C, 1, taps].
            conv.weight.data = conv.weight.data.unsqueeze(1)
        self.A_log = nn.Parameter(
            torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
        )
        self.dt_bias = nn.Parameter(
            torch.empty(proj, dtype=torch.float32), requires_grad=False
        )
        for param in (self.A_log, self.dt_bias):
            set_weight_attrs(param, {"weight_loader": sharded_weight_loader(0)})
        self.register_buffer(
            "f_weight", torch.empty(proj, hidden_size), persistent=False
        )
        self.register_buffer(
            "g_weight", torch.empty(proj, hidden_size), persistent=False
        )
        self.o_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = RowParallelLinear(
            full_proj, hidden_size, bias=False, prefix=f"{prefix}.o_proj"
        )

        vllm_config = get_current_vllm_config()
        dtype = vllm_config.model_config.dtype
        # g head groups, each group's state filling one fp8 MLA latent block.
        block_size = vllm_config.cache_config.block_size
        latent_bytes = block_size * config.kv_lora_rank
        state_bytes = self.head_dim * self.head_dim * dtype.itemsize
        assert latent_bytes % state_bytes == 0, (block_size, state_bytes)
        self.group_heads = latent_bytes // state_bytes
        assert self.num_heads % self.group_heads == 0, (block_size, self.num_heads)
        self.num_groups = self.num_heads // self.group_heads
        self.register_buffer(
            "conv_weight",
            torch.empty(3 * self.num_groups, proj // self.num_groups, taps),
            persistent=False,
        )
        self.states = nn.ModuleList(
            RBLNGlm5NextStateCache(
                kda_cache_name(prefix, KDA_STATE, j, self.num_groups)
            )
            for j in range(self.num_groups)
        )
        self.residuals = nn.ModuleList(
            RBLNGlm5NextStateCache(
                kda_cache_name(prefix, KDA_RESIDUAL, j, self.num_groups)
            )
            for j in range(self.num_groups)
        )
        self.positions_from = self.states[0].prefix
        spec = vllm_config.speculative_config
        self.num_drafts = spec.num_speculative_tokens if spec is not None else 0
        self.conv_ring_width = max(KDA_CONV_RING, taps - 1 + self.num_drafts)
        self.conv_state = RBLNGlm5NextAuxCache(
            kda_cache_name(prefix, KDA_CONV, 0, self.num_groups),
            self.states[0].prefix,
            (
                self.conv_ring_width,
                3 * self.num_groups,
                proj // self.num_groups // CONV_LANES,
                CONV_LANES,
            ),
            dtype,
            head_axis=2,
        )
        self.drafts = None
        if self.num_drafts:
            self.drafts = nn.ModuleList(
                RBLNGlm5NextAuxCache(
                    kda_cache_name(prefix, KDA_DRAFT, j, self.num_groups),
                    state.prefix,
                    (self.group_heads, self.num_drafts, 4, self.head_dim),
                    dtype,
                    prefix_cacheable=False,
                    head_axis=0,
                    verify_only=True,
                )
                for j, state in enumerate(self.states)
            )

    @torch.no_grad()
    def prepare_weights(self) -> None:
        for fused, a, b in (
            (self.f_weight, self.f_a_proj, self.f_b_proj),
            (self.g_weight, self.g_a_proj, self.g_b_proj),
        ):
            fused.copy_(
                (b.weight.cpu().float() @ a.weight.cpu().float()).to(fused.dtype)
            )
        q, k, v = (
            conv.weight.cpu().view(self.num_groups, -1, conv.weight.shape[-1])
            for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d)
        )
        stacked = torch.cat([torch.stack((q, k), dim=1).flatten(0, 1), v])
        self.conv_weight.copy_(stacked.to(self.conv_weight.dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = hidden_states.shape
        shape = (batch, tokens, self.num_heads, self.head_dim)

        group_states = [state.inputs() for state in self.states]
        metadata = group_states[0][3]
        positions = get_forward_context().attn_metadata[self.positions_from]
        seq_idx = positions.seq_lens.to(torch.int32)
        query_len = (positions.cache_offsets - positions.cache_seq_lens).to(torch.int32)
        has_initial_state = (seq_idx > 0).to(torch.int32).view(-1)
        conv_load, conv_store = group_states[0][1:3]

        qkv = tuple(
            proj(hidden_states)[0] for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        group_shape = (batch, tokens, self.group_heads, self.head_dim)
        group_channels = self.group_heads * self.head_dim
        q, k, v = qkv
        group = [
            slice(j * group_channels, (j + 1) * group_channels)
            for j in range(self.num_groups)
        ]
        inputs = [x[..., c] for c in group for x in (q, k)] + [v[..., c] for c in group]
        convolved = torch.ops.rbln_custom_ops.kda_conv(
            torch.stack(inputs, dim=2),
            self.conv_weight,
            self.conv_state.inputs(),
            conv_load,
            seq_idx.view(-1),
            query_len.view(-1),
            has_initial_state,
            self.conv_ring_width,
            2 * self.num_groups,
            conv_store,
            KDA_QK_NORM_EPS,
            self.head_dim,
        ).unbind(2)
        group_qkv = [
            tuple(
                x.view(group_shape).transpose(1, 2)
                for x in (
                    convolved[2 * j],
                    convolved[2 * j + 1],
                    convolved[2 * self.num_groups + j],
                )
            )
            for j in range(self.num_groups)
        ]

        f = F.linear(hidden_states, self.f_weight).view(shape)
        decay = self.A_log.exp().view(-1, 1) * (
            f.float() + self.dt_bias.view(shape[2:])
        )
        # Preserve the small negative log-decays that control long-lived KDA state.
        g = self.lower_bound * (
            torch.exp(torch.minimum(decay, torch.zeros_like(decay)))
            / (1.0 + torch.exp(-torch.abs(decay)))
        )  # [B, T, H, D] f32
        beta = torch.sigmoid(self.b_proj(hidden_states)[0].float())  # [B, T, H]

        g = g.transpose(1, 2)
        beta = beta.transpose(1, 2).to(hidden_states.dtype)
        pad = -tokens % KDA_CHUNK if metadata.is_prefill else 0
        if metadata.is_prefill:
            # Padding tokens carry the state through unchanged: no decay, no update.
            # TODO(RBLN): query_len - t > 0 goes through int16 (exact: query_len is
            # at most a prefill chunk) because the compiler runs an int32 broadcast or
            # a compare with a scalar int32 on the host only.
            ahead = query_len.to(torch.int16).view(-1, 1, 1).expand(-1, 1, tokens)
            ahead = ahead.to(torch.int32) - torch.arange(
                tokens, dtype=torch.int32, device=g.device
            ).view(1, 1, -1)
            valid = ahead.to(torch.int16) > 0
            g = g * valid.unsqueeze(-1)
            beta = beta * valid

        gate = F.linear(hidden_states, self.g_weight).view(shape)
        outs = []
        for j, ((state, load, store, _), (qj, kj, vj)) in enumerate(
            zip(group_states, group_qkv)
        ):
            state = state.view(
                state.shape[0],
                self.group_heads,
                state.shape[1] // self.group_heads,
                state.shape[2],
            )
            channels = slice(j * group_channels, (j + 1) * group_channels)
            heads = slice(j * self.group_heads, (j + 1) * self.group_heads)
            gj, bj = g[:, heads], beta[:, heads]
            if pad:
                qj, kj, vj, gj = (F.pad(x, (0, 0, 0, pad)) for x in (qj, kj, vj, gj))
                bj = F.pad(bj, (0, pad))
            residual, low_load, low_store, _ = self.residuals[j].inputs()
            residual = residual.view_as(state)
            if metadata.is_prefill:
                o = torch.ops.rbln_custom_ops.kda_prefill(
                    qj,
                    kj,
                    vj,
                    gj,
                    bj,
                    state,
                    load,
                    has_initial_state,
                    None,
                    store,
                    residual,
                    low_load,
                    low_store,
                )[:, :, :tokens]
            elif self.drafts is None:
                o = torch.ops.rbln_custom_ops.kda_decode(
                    qj,
                    kj,
                    vj,
                    gj,
                    bj,
                    state,
                    load,
                    None,
                    store,
                    residual,
                    low_load,
                    low_store,
                )
            else:
                assert tokens == self.num_drafts + 1, tokens
                o = torch.ops.rbln_custom_ops.kda_verify(
                    qj,
                    kj,
                    vj,
                    gj,
                    bj,
                    state,
                    self.drafts[j].inputs(),
                    load,
                    metadata.num_accepted.view(-1),
                    None,
                    load,
                    store,
                    store,
                    residual,
                    low_load,
                    low_store,
                )
            o = o.transpose(1, 2)  # [B, T, h, D]
            o = self.o_norm(o) * torch.sigmoid(gate[:, :, heads].float()).to(o.dtype)
            outs.append(
                F.linear(o.reshape(batch, tokens, -1), self.o_proj.weight[:, channels])
            )
        out = sum(outs[1:], outs[0])
        if self.tp_size > 1:
            out = tensor_model_parallel_all_reduce(out)
        return out


class RBLNGlm5NextIndexer(nn.Module):
    def __init__(self, config: PretrainedConfig, prefix: str) -> None:
        super().__init__()
        # The key cache holds a row a pool.
        assert config.index_kpool == RBLNGlm5NextIndexerBackend.compress_ratio
        kpool = config.index_kpool
        self.kpool = kpool
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk // kpool
        self.weights_scale = self.head_dim**-0.5 * self.n_head**-0.5
        hidden_size = config.hidden_size

        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_head * self.head_dim,
            bias=False,
            prefix=f"{prefix}.wq_b",
        )
        self.wk = ReplicatedLinear(
            hidden_size, self.head_dim, bias=False, prefix=f"{prefix}.wk"
        )
        self.weights_proj = ReplicatedLinear(
            hidden_size, self.n_head, bias=False, prefix=f"{prefix}.weights_proj"
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.index_kpool_compress_gate = nn.Parameter(
            torch.empty(self.head_dim, hidden_size), requires_grad=False
        )
        self.index_kpool_compress_ape = nn.Parameter(
            torch.empty(kpool, self.head_dim, dtype=torch.float32),
            requires_grad=False,
        )

        self.block_size = get_current_vllm_config().cache_config.block_size
        attn_prefix = prefix.rsplit(".indexer", 1)[0]
        self.key_cache = RBLNGlm5NextPagedCache(
            f"{attn_prefix}.attn.{SLOT_DSA_INDEX_KEY}",
            self.head_dim,
            torch.float8_e4m3fn,
            kpool,
            RBLNGlm5NextIndexerBackend,
        )
        self.scale_cache = RBLNGlm5NextAuxCache(
            f"{attn_prefix}.attn.{SLOT_DSA_INDEX_SCALE}",
            f"{attn_prefix}.attn.{SLOT_DSA_INDEX_KEY}",
            (self.block_size // kpool,),
            torch.float16,
        )
        # The tail ring: the raw (key | gate) rows of a request's latest positions,
        # slot p % ring. A verify with rejected drafts starts the next step back inside
        # a pool it passed, so with K drafts the ring keeps the last kpool - 1 + K
        # positions; the compressor takes a multiple of kpool (a pool then one segment
        # of the ring).
        spec = get_current_vllm_config().speculative_config
        num_drafts = spec.num_speculative_tokens if spec is not None else 0
        self.tail_ring = -(-(kpool - 1 + max(num_drafts, 1)) // kpool) * kpool
        self.tail_cache = RBLNGlm5NextAuxCache(
            f"{attn_prefix}.attn.{SLOT_DSA_INDEX_TAIL}",
            f"{attn_prefix}.attn.{SLOT_DSA_LATENT}",
            (self.tail_ring, 2 * self.head_dim),
            torch.bfloat16,
            prefix_cacheable=False,
        )

    @torch.no_grad()
    def fold_hadamard(self) -> None:
        weight = self.wq_b.weight
        w = weight.cpu().float().view(self.n_head, self.head_dim, -1)
        rotated = torch.einsum("ij,hjk->hik", hadamard_128().float(), w)
        weight.copy_(rotated.reshape(weight.shape).to(weight.dtype))

    def forward(self, hidden_states: torch.Tensor, qr: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = hidden_states.shape
        q = self.wq_b(qr)[0].view(batch, tokens, self.n_head, self.head_dim)
        key = self.wk(hidden_states)[0]
        key = F.layer_norm(
            key.float(),
            (self.head_dim,),
            self.k_norm.weight.float(),
            self.k_norm.bias.float(),
            self.k_norm.eps,
        ).to(hidden_states.dtype)
        gate = F.linear(hidden_states, self.index_kpool_compress_gate)
        weights = (
            F.linear(hidden_states.float(), self.weights_proj.weight.float())
            * self.weights_scale
        )

        key_cache, key_table, metadata = self.key_cache.inputs()
        assert metadata.cache_offsets is not None
        assert metadata.cache_seq_lens is not None
        seq_idx = metadata.seq_lens.to(torch.int32)
        query_len = (metadata.cache_offsets - metadata.cache_seq_lens).to(torch.int32)
        k_cur = torch.ops.rbln_custom_ops.glm5_kpool_compress(
            key,
            gate,
            self.index_kpool_compress_ape,
            self.tail_cache.inputs(),
            seq_idx,
            query_len,
            key_table.view(batch, -1),
            self.block_size,
            ring=self.tail_ring,
            kpool=self.kpool,
        )
        return torch.ops.rbln_custom_ops.sparse_attn_glm5_indexer(
            q.transpose(1, 2),
            k_cur,
            key_cache,
            self.scale_cache.inputs(),
            weights,
            seq_idx,
            query_len,
            key_table,
            self.topk,
            kpool=self.kpool,
            null_block_id=NULL_BLOCK_ID,
        )


class RBLNGlm5NextDSA(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.qk_rope_head_dim == 0
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        self.num_heads = divide(num_heads, get_tensor_model_parallel_world_size())
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank

        self.q_a_proj = ReplicatedLinear(
            hidden_size,
            config.q_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_a_proj",
        )
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            config.q_lora_rank,
            num_heads * self.qk_nope_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            hidden_size,
            self.kv_lora_rank,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_a_proj_with_mqa",
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * self.v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.indexer = RBLNGlm5NextIndexer(config, f"{prefix}.indexer")
        self.register_buffer(
            "_k_scale", torch.tensor(1.0, dtype=torch.float32), persistent=False
        )
        self.latent_cache = RBLNGlm5NextPagedCache(
            f"{prefix}.attn.{SLOT_DSA_LATENT}",
            self.kv_lora_rank,
            torch.uint8,
            1,
            RBLNGlm5NextCacheBackend,
        )
        self.scale = self.qk_nope_head_dim**-0.5

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = hidden_states.shape
        qr = self.q_a_layernorm(self.q_a_proj(hidden_states)[0])
        q = self.q_b_proj(qr)[0].view(
            batch, tokens, self.num_heads, self.qk_nope_head_dim
        )
        kv_c = self.kv_a_layernorm(self.kv_a_proj_with_mqa(hidden_states)[0])
        topk = self.indexer(hidden_states, qr)

        kv_b = self.kv_b_proj.weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        w_uk, w_uv = kv_b.unsqueeze(0).split(
            [self.qk_nope_head_dim, self.v_head_dim], dim=2
        )
        q_mla = torch.matmul(q.transpose(1, 2), w_uk)  # [B, H, T, L]
        latent_cache, block_table, metadata = self.latent_cache.inputs()
        o = torch.ops.rbln_custom_ops.sparse_attn_glm5_mla(
            q_mla,
            kv_c,
            latent_cache,
            self.scale,
            metadata.seq_lens.to(torch.int32),
            block_table,
            topk,
            k_scale=self._k_scale,
            cache_dtype=torch.float8_e4m3fn,
            kpool=self.indexer.kpool,
            is_prompt_sorted=metadata.is_prompt_sorted,
            null_block_id=NULL_BLOCK_ID,
        )
        o = torch.matmul(o, w_uv.transpose(2, 3))  # [B, H, T, V]
        o = o.transpose(1, 2).reshape(batch, tokens, -1)
        return self.o_proj(o)[0]


class RBLNGlm5NextDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_idx: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        self.rms_eps = config.rms_norm_eps
        self.hc_eps = config.hc_eps
        self.n = config.hc_mult
        self.sinkhorn_iters = config.hc_sinkhorn_iters
        self.post_mult = _MHC_POST_MULT_VALUE

        if config.layer_types[layer_idx] == "linear_attention":
            self.self_attn: nn.Module = RBLNGlm5NextKDA(config, f"{prefix}.self_attn")
        else:
            assert config.layer_types[layer_idx] == "indexed_attention"
            self.self_attn = RBLNGlm5NextDSA(
                config, quant_config, f"{prefix}.self_attn"
            )
        if config.mlp_layer_types[layer_idx] == "sparse":
            self.mlp: nn.Module = RBLNGlm5NextMoE(config, quant_config, f"{prefix}.mlp")
        else:
            self.mlp = RBLNGlm5NextMLP(
                config.hidden_size,
                config.intermediate_size,
                config.swiglu_limit,
                quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        mix = (2 + self.n) * self.n
        d_model = self.n * config.hidden_size
        for kind in ("attn", "ffn"):
            for name, shape in (
                ("fn", (mix, d_model)),
                ("base", (mix,)),
                ("scale", (3,)),
            ):
                self.register_parameter(
                    f"hc_{kind}_{name}",
                    nn.Parameter(
                        torch.empty(shape, dtype=torch.float32), requires_grad=False
                    ),
                )
            # TODO(RBLN): the 3 scales spread over the mix's lanes at load
            # (expand_hc_scales) because the compiler runs a slice of a small weight as
            # a host op whose constant gets no buffer slot.
            self.register_buffer(
                f"hc_{kind}_scale_lanes",
                torch.empty(mix, dtype=torch.float32),
                persistent=False,
            )

    @torch.no_grad()
    def expand_hc_scales(self) -> None:
        n = self.n
        lanes = torch.tensor([n, n, n * n])
        for kind in ("attn", "ffn"):
            scale = getattr(self, f"hc_{kind}_scale").cpu()
            getattr(self, f"hc_{kind}_scale_lanes").copy_(
                scale.repeat_interleave(lanes)
            )

    def _sublayer(self, streams, fn, scale, base, norm, sublayer) -> torch.Tensor:
        # The compiler cuts the mhc_* kernels over the chiplets, by tokens in
        # prefill and by batch rows in decode, so the streams stay split between
        # sublayers (fp32 holding bf16 values) and only the sublayer input is
        # gathered.
        ops = torch.ops.rbln_custom_ops
        streams_f32 = streams.float()
        logits = ops.mhc_mix(streams_f32, fn, scale, base, eps=self.rms_eps)
        x = ops.mhc_read(streams_f32, logits, eps=self.hc_eps).to(norm.weight.dtype)
        y = sublayer(norm(x))
        return ops.mhc_write(
            y.float(),
            streams_f32,
            logits,
            post_mult=self.post_mult,
            iters=self.sinkhorn_iters,
            eps=self.hc_eps,
        )

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        """streams [B, n, T, H] -> [B, n, T, H]."""
        streams = self._sublayer(
            streams,
            self.hc_attn_fn,
            self.hc_attn_scale_lanes,
            self.hc_attn_base,
            self.input_layernorm,
            self.self_attn,
        )
        return self._sublayer(
            streams,
            self.hc_ffn_fn,
            self.hc_ffn_scale_lanes,
            self.hc_ffn_base,
            self.post_attention_layernorm,
            self.mlp,
        )


def _load_glm5_next_weights(
    module: nn.Module,
    config: PretrainedConfig,
    weights: Iterable[tuple[str, torch.Tensor]],
    keep,
) -> set[str]:
    stacked_params_mapping = [
        (".gate_up_proj", ".gate_proj", 0),
        (".gate_up_proj", ".up_proj", 1),
    ]
    expert_params_mapping = fused_moe_make_expert_params_mapping(
        module,
        ckpt_gate_proj_name="gate_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="up_proj",
        num_experts=config.n_routed_experts,
    )
    params_dict = dict(module.named_parameters())
    loaded_params: set[str] = set()
    for name, loaded_weight in weights:
        if not keep(name):
            continue
        for param_name, weight_name, shard_id in stacked_params_mapping:
            if weight_name not in name or "mlp.experts." in name:
                continue
            name = name.replace(weight_name, param_name)
            param = params_dict[name]
            param.weight_loader(param, loaded_weight, shard_id)
            break
        else:
            for (
                param_name,
                weight_name,
                expert_id,
                shard_id,
            ) in expert_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                param.weight_loader(
                    param,
                    loaded_weight,
                    name,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
                break
            else:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
        loaded_params.add(name)
    return loaded_params


class RBLNGlm5NextModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        assert config.mhc
        quant_config = vllm_config.quant_config
        self.n = config.hc_mult

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: RBLNGlm5NextDecoderLayer(
                config, int(prefix.rsplit(".", 1)[1]), quant_config, prefix
            ),
            prefix=f"{prefix}.layers",
        )
        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        # A stage hands the next its residual streams [B, n, T, H] as [B, T, n * H].
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["streams"], self.n * config.hidden_size
        )
        kda = [
            layer.self_attn
            for layer in islice(self.layers, self.start_layer, self.end_layer)
            if isinstance(layer.self_attn, RBLNGlm5NextKDA)
        ]
        for attn in kda:
            attn.positions_from = kda[0].states[0].prefix

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            x = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            batch, tokens, hidden = x.shape
            streams = x.unsqueeze(1).expand(batch, self.n, tokens, hidden).contiguous()
        else:
            assert intermediate_tensors is not None
            flat = intermediate_tensors["streams"]
            batch, tokens, _ = flat.shape
            streams = flat.view(batch, tokens, self.n, -1).transpose(1, 2).contiguous()
        dtype = streams.dtype
        streams = streams.float()
        for layer in islice(self.layers, self.start_layer, self.end_layer):
            streams = layer(streams)
        # The streams stay fp32 between sublayers (bf16 values).
        streams = streams.to(dtype)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"streams": streams.transpose(1, 2).reshape(batch, tokens, -1)}
            )
        hidden = streams.mean(dim=1)
        if not is_prefill_step():
            # A read gathers the rows; left cut, they would reach lm_head, whose
            # weight takes the layout prefill gives it.
            return torch.ops.rbln_custom_ops.residual_read(
                hidden, self.norm.weight, self.norm.variance_epsilon
            )
        return self.norm(hidden)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return _load_glm5_next_weights(
            self,
            self.config,
            weights,
            lambda name: (
                (
                    not name.startswith("layers.")
                    or self.start_layer <= int(name.split(".", 2)[1]) < self.end_layer
                )
                and not is_pp_missing_parameter(name, self)
            ),
        )


def _layer_index(cache_name: str) -> int:
    # A cache name carries its slot after the layer's attention module.
    return extract_layer_index(cache_name.rsplit(".", 1)[0])


class Glm5NextKVCacheGrouping(SupportsKVCacheGrouping):
    @classmethod
    def get_kv_cache_groups(
        cls, vllm_config: VllmConfig, kv_cache_spec: dict[str, KVCacheSpec]
    ) -> list[KVCacheGroupSpec]:
        """One group of the MLA latent and indexer caches, then the KDA states
        on MLA latent pages: as many groups as the most states a pipeline stage
        holds per MLA latent cache, each state in the group of its layer's phase
        in the attention period and its head group."""
        state_specs = {
            name: spec
            for name, spec in kv_cache_spec.items()
            if isinstance(spec, MambaSpec)
        }
        attn_specs = {
            name: spec
            for name, spec in kv_cache_spec.items()
            if not isinstance(spec, MambaSpec)
        }
        assert all(type(spec) is MLAAttentionSpec for spec in attn_specs.values())
        attn_spec = UniformTypeKVCacheSpecs.from_specs(attn_specs)
        assert attn_spec is not None
        attn_group = KVCacheGroupSpec(list(attn_specs), attn_spec)
        if not state_specs:
            return [attn_group]
        mla_names = [
            name
            for name, spec in attn_specs.items()
            if isinstance(spec, MLAAttentionSpec) and spec.tokens_per_state == 1
        ]
        mla_pages = {attn_specs[name].page_size_bytes for name in mla_names}
        assert len(mla_pages) == 1, mla_pages
        mla_page = mla_pages.pop()
        state_spec = next(iter(state_specs.values()))
        assert all(spec == state_spec for spec in state_specs.values())
        if state_spec.real_page_size_bytes > mla_page:
            raise ValueError(
                f"the KDA state page ({state_spec.real_page_size_bytes} bytes) "
                f"does not fit the MLA latent page ({mla_page} bytes)"
            )

        # States by (layer, head group), and each pipeline stage's layers with
        # the draft's attention on the last.
        states = sorted(
            (_layer_index(name), int(name.rsplit(".", 1)[1]), name)
            for name in state_specs
        )
        mla_layers = [_layer_index(name) for name in mla_names]
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        total_layers = vllm_config.model_config.get_total_num_hidden_layers()
        stages = []
        for rank in range(pp_size):
            start, end = get_pp_indices(total_layers, rank, pp_size)
            if rank == pp_size - 1:
                end = max(end, max(mla_layers) + 1, states[-1][0] + 1)
            stages.append((start, end))
        num_groups = cdiv(len(states), len(mla_layers))
        for start, end in stages:
            num_states = sum(start <= layer < end for layer, _, _ in states)
            num_mla = sum(start <= layer < end for layer in mla_layers)
            if num_states and not num_mla:
                raise ValueError(
                    "a pipeline stage has KDA layers but no MLA layer to share "
                    "blocks with; realign the stage boundaries "
                    "(VLLM_PP_LAYER_PARTITION)"
                )
            if num_states:
                num_groups = max(num_groups, cdiv(num_states, num_mla))

        layer_types = vllm_config.model_config.hf_text_config.layer_types
        period = next(
            p
            for p in range(1, len(layer_types) + 1)
            if all(kind == layer_types[i % p] for i, kind in enumerate(layer_types))
        )
        phases = sorted({(layer % period, slot) for layer, slot, _ in states})
        # Residual slots follow the convolution and draft slots.
        slots = {slot for _, slot, _ in states}
        residual_slots = slots - set(range(len(slots)))
        names: list[list[str]] | None = None
        if len(phases) <= num_groups and (
            residual_slots or vllm_config.kv_transfer_config is None
        ):
            names = [[] for _ in range(num_groups)]
            phase_ids = {phase: i for i, phase in enumerate(phases)}
            extra_groups = num_groups - len(phases)
            for start, end in stages:
                capacity = sum(start <= layer < end for layer in mla_layers)
                by_phase: list[list[tuple[int, int, str]]] = [[] for _ in phases]
                for layer, slot, name in states:
                    if start <= layer < end:
                        by_phase[phase_ids[layer % period, slot]].append(
                            (layer, slot, name)
                        )
                excesses = [max(0, len(members) - capacity) for members in by_phase]
                if any(excess > capacity for excess in excesses) or (
                    any(excesses) and not extra_groups
                ):
                    names = None
                    break
                local: list[list[str]] = [[] for _ in range(num_groups)]
                overflow = []
                for group_id, ((_, slot), members, excess) in enumerate(
                    zip(phases, by_phase, excesses)
                ):
                    kept, spilled = members[:capacity], members[capacity:]
                    if slot in residual_slots and excess:
                        # Move residual overflow to the front and put the tail in
                        # its place. Interior layers keep matching high/low pools,
                        # and a tail's two planes still have distinct block tables.
                        kept = members[capacity:] + members[excess:capacity]
                        spilled = members[:excess]
                    overflow += spilled
                    local[group_id] = [name for _, _, name in kept]
                for i, (_, _, name) in enumerate(sorted(overflow)):
                    local[len(phases) + i % extra_groups].append(name)
                assert all(len(group) <= capacity for group in local)
                for selected, stage_names in zip(names, local):
                    selected.extend(stage_names)
        if names is None:
            # A layer's two planes sit next to each other in `states`, so the
            # stride puts them in different groups.
            order = (
                [name for _, _, name in states] if residual_slots else list(state_specs)
            )
            names = [order[i::num_groups] for i in range(num_groups)]
        padded = {
            name: replace(spec, page_size_padded=mla_page)
            for name, spec in state_specs.items()
        }
        return [attn_group] + create_kv_cache_group_specs(padded, names)


class Glm5NextForCausalLM(nn.Module, SupportsPP, Glm5NextKVCacheGrouping):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": None,
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.model = RBLNGlm5NextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.model.make_empty_intermediate_tensors
        )

    @staticmethod
    def get_model_state_cls():
        # The KDA states are recurrent, though the model is not IsHybrid: under
        # MTP a verify step replays the accepted drafts.
        from vllm_rbln.v1.worker.model_states.mamba_hybrid import (
            RBLNMambaHybridModelState,
        )

        return RBLNMambaHybridModelState

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded_params = AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
        model = self.model
        for layer in islice(model.layers, model.start_layer, model.end_layer):
            layer.expand_hc_scales()
            if isinstance(layer.self_attn, RBLNGlm5NextDSA):
                layer.self_attn.indexer.fold_hadamard()
            else:
                layer.self_attn.prepare_weights()
        return loaded_params


class _RBLNGlm5NextVisionBlock(nn.Module):
    def __init__(self, block, num_heads, head_dim, swiglu_limit) -> None:
        super().__init__()
        self.block = block
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.swiglu_limit = swiglu_limit

    @torch.compiler.nested_compile_region
    def forward(self, x, cos, sin, key_bias, rot):
        n = x.shape[0]
        block, attn = self.block, self.block.attn
        qkv = attn.qkv(block.norm1(x))[0]
        qkv = qkv.view(n, 3, self.num_heads, self.head_dim)
        q = attn.q_norm(qkv[:, 0])
        k = attn.k_norm(qkv[:, 1])
        v = qkv[:, 2]
        q = q * cos + torch.matmul(q, rot) * sin
        k = k * cos + torch.matmul(k, rot) * sin
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.head_dim**-0.5 + key_bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        x = x + attn.proj(out.transpose(0, 1).reshape(n, -1))[0]
        mlp = block.mlp
        gate, up = mlp.gate_up_proj(block.norm2(x))[0].chunk(2, dim=-1)
        return x + mlp.down_proj(_swiglu_clamped(gate, up, self.swiglu_limit))[0]


class _RBLNGlm5NextVisionEncoder(nn.Module):
    def __init__(self, tower: nn.Module, out_dtype: torch.dtype) -> None:
        super().__init__()
        self.tower = tower
        self.out_dtype = out_dtype
        attn = tower.blocks[0].attn
        self.num_heads = attn.num_attention_heads_per_partition
        self.head_dim = attn.head_dim
        self.swiglu_limit = tower.blocks[0].mlp.act_fn.swiglu_limit
        self.blocks = nn.ModuleList(
            _RBLNGlm5NextVisionBlock(
                block, self.num_heads, self.head_dim, self.swiglu_limit
            )
            for block in tower.blocks
        )
        half = self.head_dim // 2
        rot = torch.zeros(self.head_dim, self.head_dim)
        for j in range(half):
            rot[j + half, j] = -1.0
            rot[j, j + half] = 1.0
        self.rot = rot.to(device=tower.device, dtype=tower.dtype)

    def forward(
        self,
        pixel_values: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        tower = self.tower
        n = pixel_values.shape[0]
        w = tower.patch_embed.proj.weight
        x = F.linear(
            pixel_values, w.reshape(w.shape[0], -1), tower.patch_embed.proj.bias
        )
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        for block in self.blocks:
            x = block(x, cos, sin, key_bias, self.rot)
        x = tower.post_layernorm(x)
        merge2 = tower.spatial_merge_size**2
        d = tower.downsample.weight
        x = F.linear(
            x.reshape(n // merge2, merge2 * x.shape[-1]),
            d.permute(0, 2, 3, 1).reshape(d.shape[0], -1),
            tower.downsample.bias,
        )
        merger = tower.merger
        x = F.gelu(merger.post_projection_norm(merger.proj(x)[0]))
        gate, up = merger.gate_up_proj(x)[0].chunk(2, dim=-1)
        return merger.down_proj(_swiglu_clamped(gate, up, self.swiglu_limit))[0].to(
            self.out_dtype
        )


class RBLNGlm5NextProcessingInfo(Glm5NextProcessingInfo):
    def get_max_frame_tokens(self, modality: str) -> int:
        processor = getattr(self.get_hf_processor(), f"{modality}_processor")
        # vLLM 0.34 merges the processor kwargs without a modality, so a
        # modality's own `images_kwargs` / `videos_kwargs` are read here.
        kwargs = (
            self.ctx.model_config.get_multimodal_config().merge_mm_processor_kwargs({})
        )
        scoped = kwargs.get(f"{modality}s_kwargs")
        limit = {**kwargs, **(scoped or {})}.get("max_image_tokens")
        # The video budget covers the whole clip; a single temporal patch can
        # use it all. GLM attention never crosses temporal-patch boundaries.
        return processor.max_image_tokens if limit is None else int(limit)

    def get_max_image_tokens(self) -> int:
        return self.get_max_frame_tokens("image")

    def _get_image_max_pixels(self) -> int:
        processor = self.get_image_processor()
        return (
            self.get_max_frame_tokens("image")
            * processor.temporal_patch_size
            * (processor.patch_size * processor.merge_size) ** 2
        )

    def _get_video_max_pixels(self) -> int:
        processor = self.get_video_processor()
        return (
            self.get_max_frame_tokens("video")
            * processor.temporal_patch_size
            * (processor.patch_size * processor.merge_size) ** 2
        )


class _RBLNGlm5NextMultiModalProcessor(Glm5NextMultiModalProcessor):
    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        if "video_metadata" in outputs:
            temporal = self.info.get_video_processor().temporal_patch_size
            # Backport vllm-project/vllm#55647 and #64071: use the actual sampled
            # frames. Remove timestamp overrides when the minimum vLLM includes both.
            outputs["timestamps"] = [
                torch.tensor(
                    [int(i / meta.fps) for i in meta.frames_indices[::temporal]]
                )
                for meta in outputs.pop("video_metadata")
            ]
        merge = self.info.get_image_processor().merge_size
        for modality in ("image", "video"):
            pixels = "pixel_values" if modality == "image" else "pixel_values_videos"
            if outputs.get(pixels) is None:
                continue
            limit = self.info.get_max_frame_tokens(modality)
            for _, h, w in outputs[f"{modality}_grid_thw"].tolist():
                if h * w > limit * merge**2:
                    raise ValueError(
                        f"The {modality} has {h * w // merge**2} encoder output "
                        f"tokens per temporal group, more than the {limit} the "
                        "RBLN vision encoder is compiled for. "
                        "Lower the request's max_image_tokens, "
                        "or raise it at startup in --mm-processor-kwargs."
                    )
        return outputs

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            **super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs),
            "timestamps": MultiModalFieldConfig.batched("video", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        config = self.info.get_hf_config()
        tokenizer = self.info.get_tokenizer()
        merge2 = self.info.get_image_processor().merge_size ** 2

        def get_video_replacement(item_idx: int):
            item = out_mm_kwargs["video"][item_idx]
            grid = item["video_grid_thw"].data
            timestamps = item["timestamps"].data
            assert isinstance(grid, torch.Tensor)
            assert isinstance(timestamps, torch.Tensor)
            grid_t = int(grid[0])
            if len(timestamps) != grid_t:
                raise ValueError(
                    "Video timestamp count does not match video_grid_thw[0]: "
                    f"{len(timestamps)} timestamps for grid_t={grid_t}."
                )
            frame = [config.image_start_token_id]
            frame += [config.image_token_id] * (int(grid[1] * grid[2]) // merge2)
            frame += [config.image_end_token_id]
            placeholder = [config.video_start_token_id]
            for timestamp in timestamps.tolist():
                placeholder.extend(frame)
                placeholder.extend(
                    tokenizer.encode(
                        f"{timestamp:.1f} seconds", add_special_tokens=False
                    )
                )
            placeholder.append(config.video_end_token_id)
            return PromptUpdateDetails.select_token_id(
                placeholder, embed_token_id=config.image_token_id
            )

        updates = super()._get_prompt_updates(
            mm_items, hf_processor_mm_kwargs, out_mm_kwargs
        )
        return [
            replace(update, replacement=get_video_replacement)
            if isinstance(update, PromptReplacement) and update.modality == "video"
            else update
            for update in updates
        ]


def _rotary_table(visual: nn.Module) -> rbln_utils.RotaryTable:
    """The cos/sin table of the vision tower's 2D-RoPE, one axis at a time:
    upstream's inverse frequencies at even exponents over `rotary_dim`."""
    rope = visual.rotary_pos_emb
    exponents = torch.arange(0, rope.rotary_dim, 2, dtype=torch.float32)
    return rbln_utils.RotaryTable(1.0 / rope.base ** (exponents / rope.rotary_dim))


@MULTIMODAL_REGISTRY.register_processor(
    _RBLNGlm5NextMultiModalProcessor,
    info=RBLNGlm5NextProcessingInfo,
    dummy_inputs=Glm4vDummyInputsBuilder,
)
class Glm5NextForConditionalGeneration(
    Glm5NextForCausalLM,
    SupportsMultiModal,
    GridThwEncoderItems,
    SupportsRBLNEncoderGraph,
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.",
            "model.visual.": "visual.",
        }
    )

    get_placeholder_str = Glm4vForConditionalGeneration.get_placeholder_str
    vision_tower_attr = "visual"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        with self._mark_language_model(vllm_config):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        hf_config = vllm_config.model_config.hf_config
        self.mm_embeds_dtype = vllm_config.model_config.dtype
        self._rotary_table: rbln_utils.RotaryTable | None = None
        mm_config = vllm_config.model_config.multimodal_config
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        if get_pp_group().is_first_rank and modalities:
            # The tower was trained with this eps, not the checkpoint's, and its
            # post-layernorm reads it from the config.
            hf_config.vision_config.rms_norm_eps = _VISION_RMS_NORM_EPS
            with (
                self._mark_tower_model(vllm_config, {"image", "video"}),
                set_default_torch_dtype(torch.float32),
            ):
                self.visual = Glm5NextVisionTransformer(
                    hf_config.text_config,
                    hf_config.vision_config,
                    norm_eps=hf_config.vision_config.rms_norm_eps,
                    quant_config=None,
                    prefix=maybe_prefix(prefix, "visual"),
                )
            info = MULTIMODAL_REGISTRY.create_processor(vllm_config.model_config).info
            max_tokens = max(info.get_max_frame_tokens(m) for m in modalities)
            budgets = self.get_rbln_encoder_token_budgets(vllm_config)
            if budgets[-1] < max_tokens:
                raise ValueError(
                    f"encoder_token_budgets {budgets} must reach "
                    f"{max_tokens} output tokens, the processor's upper bound "
                    "for an image or temporal video frame. Add a budget that "
                    "large, or lower max_image_tokens in --mm-processor-kwargs."
                )
            self._rotary_table = _rotary_table(self.visual)
        else:
            self.visual = PPMissingLayer()
        self.config.image_token_index = hf_config.image_token_id

    def get_language_model(self) -> nn.Module:
        return self

    # The encoder graph manager's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """Unset, powers of two from the default prefill chunk counted in
        patches up to the longest prefill chunk, none above the largest frame,
        then the processor's largest frame of each modality served."""
        model_config = vllm_config.model_config
        mm_config = model_config.get_multimodal_config()
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        if not modalities:
            return []
        rbln_config = vllm_config.additional_config
        if budgets := rbln_config.encoder_token_budgets:
            return sorted(budgets)
        info = MULTIMODAL_REGISTRY.create_processor(model_config).info
        bounds = {info.get_max_frame_tokens(m) for m in modalities}
        merge = model_config.hf_config.vision_config.spatial_merge_size
        top = max(
            RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS, rbln_config.max_prefill_chunk_size
        )
        budgets = [RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS // merge**2]
        while budgets[-1] * 2 < top:
            budgets.append(budgets[-1] * 2)
        budgets.append(top)
        # Each modality's own bound is a budget: the image and video processors
        # differ.
        return sorted({b for b in budgets if b < max(bounds)} | bounds)

    def get_rbln_encoder_module(self) -> nn.Module:
        return _RBLNGlm5NextVisionEncoder(self.visual, self.mm_embeds_dtype)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        num_patches = token_budget * self.visual.spatial_merge_size**2
        visual = self.visual
        patch_dim = math.prod(visual.patch_embed.proj.weight.shape[1:])
        head_dim = visual.blocks[0].attn.head_dim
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
                (1, 1, num_patches),
                axis=2,
                pad=-30000.0,
                allow_prefix_copy=False,
            ),
        ]

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """One run a temporal patch, as upstream's cu_seqlens splits attention
        at each. The 2D RoPE layout is `[h, w, h, w]` across each head, from
        one table for both spatial axes."""
        key = "pixel_values" if "pixel_values" in mm_kwargs else "pixel_values_videos"
        grid_key = "image_grid_thw" if key == "pixel_values" else "video_grid_thw"
        ((_, h, w),) = mm_kwargs[grid_key].tolist()
        merge = self.visual.spatial_merge_size
        spatial_order = (
            torch.arange(h * w)
            .view(h // merge, merge, w // merge, merge)
            .permute(0, 2, 1, 3)
            .flatten()
        )
        assert self._rotary_table is not None
        cos_rows, sin_rows = self._rotary_table.rows(max(h, w))
        h_ids, w_ids = spatial_order // w, spatial_order % w
        cos_h, cos_w = cos_rows[h_ids], cos_rows[w_ids]
        sin_h, sin_w = sin_rows[h_ids], sin_rows[w_ids]
        cos = torch.cat([cos_h, cos_w, cos_h, cos_w], dim=-1)
        sin = torch.cat([sin_h, sin_w, sin_h, sin_w], dim=-1)
        key_bias = torch.zeros(1, 1, h * w)
        return [[frame, cos, sin, key_bias] for frame in mm_kwargs[key].split(h * w)]


class RBLNGlm5NextMTPLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        self.enorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        # bf16 in the checkpoint, so no quant_config.
        self.eh_proj = ReplicatedLinear(
            2 * hidden_size, hidden_size, bias=False, prefix=f"{prefix}.eh_proj"
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.self_attn = RBLNGlm5NextDSA(config, quant_config, f"{prefix}.self_attn")
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=config.rms_norm_eps)
        self.mlp = RBLNGlm5NextMoE(config, quant_config, f"{prefix}.mlp")
        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(hidden_size, eps=config.rms_norm_eps)

    def forward(
        self, inputs_embeds: torch.Tensor, previous_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        # NOTE(RBLN): upstream zeroes the embedding at position 0; dropped, as the
        # DeepSeek MTP patch does (the compiler rejects the position-conditional
        # select under device tensor). Only the drafter's position 0 (its hidden and
        # cache entries) differs, which can move the acceptance rate, not the output.
        x = torch.cat(
            [self.enorm(inputs_embeds), self.hnorm(previous_hidden_states)], dim=-1
        )
        x = self.eh_proj(x)[0]
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return self.shared_head.norm(x)


class RBLNGlm5NextMTPModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        quant_config = vllm_config.quant_config
        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = config.num_nextn_predict_layers
        self.layers = nn.ModuleDict(
            {
                str(idx): RBLNGlm5NextMTPLayer(
                    config, quant_config, f"{prefix}.layers.{idx}"
                )
                for idx in range(
                    self.mtp_start_layer_idx,
                    self.mtp_start_layer_idx + self.num_mtp_layers,
                )
            }
        )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        prefixes = tuple(f"layers.{idx}." for idx in self.layers)
        if get_pp_group().world_size > 1:
            prefixes += ("embed_tokens.",)
        return _load_glm5_next_weights(
            self, self.config, weights, lambda name: name.startswith(prefixes)
        )


class Glm5NextMTP(nn.Module):
    has_own_lm_head = False
    hf_to_vllm_mapper = Glm5NextForCausalLM.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        self.model = RBLNGlm5NextMTPModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self._mtp_layers = list(self.model.layers.values())
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_index: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        layer = self._mtp_layers[spec_step_index % len(self._mtp_layers)]
        out = layer(inputs_embeds, hidden_states)
        return out, out

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = ((n, w) for n, w in weights if not n.startswith("lm_head."))
        loaded_params = AutoWeightsLoader(self).load_weights(
            weights, mapper=self.hf_to_vllm_mapper
        )
        # Once every weight is in, as the target's (fold_hadamard rotates in place).
        for layer in self._mtp_layers:
            layer.self_attn.indexer.fold_hadamard()
        return loaded_params
