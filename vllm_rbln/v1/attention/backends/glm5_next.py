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

import math
from dataclasses import dataclass, fields
from typing import ClassVar

import torch
from rebel.ops.torch_custom_ops.kda import HEAD_DIM as KDA_HEAD_DIM
from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_rbln.utils as rbln_utils

from .flash_attention import (
    RBLNFlashAttentionBackend,
    RBLNFlashAttentionMetadata,
    RBLNFlashAttentionMetadataBuilder,
)


def kda_state_band(vllm_config: VllmConfig) -> tuple[int, int] | None:
    """(model-wide KDA heads, bytes one head's state takes), or None off GLM-5.3."""
    text_config = vllm_config.model_config.hf_text_config
    if text_config.model_type != "glm5_next_text":
        return None
    return (
        text_config.linear_num_heads,
        text_config.linear_head_dim**2 * vllm_config.model_config.dtype.itemsize,
    )


KDA_STATE, KDA_CONV, KDA_DRAFT = "state", "conv", "draft"


def kda_rank_groups(vllm_config: VllmConfig, tp_size: int) -> int:
    """KDA state caches a layer registers on a rank of TP `tp_size`."""
    text_config = vllm_config.model_config.hf_text_config
    band = kda_state_band(vllm_config)
    assert band is not None
    page_heads = (
        vllm_config.cache_config.block_size * text_config.kv_lora_rank // band[1]
    )
    return band[0] // tp_size // page_heads


def kda_cache_name(prefix: str, role: str, group: int, rank_groups: int) -> str:
    """The name a KDA layer gives its cache of `role` for its `group`-th state."""
    index = {
        KDA_STATE: group,
        KDA_CONV: rank_groups,
        KDA_DRAFT: rank_groups + 1 + group,
    }[role]
    return f"{prefix}.attn.{index}"


def kda_cache_role(name: str, rank_groups: int) -> tuple[str, str, int]:
    """(prefix, role, group) of a cache `kda_cache_name` named."""
    prefix, index = name.rsplit(".attn.", 1)
    k = int(index)
    if k < rank_groups:
        return prefix, KDA_STATE, k
    if k == rank_groups:
        return prefix, KDA_CONV, 0
    return prefix, KDA_DRAFT, k - rank_groups - 1


# Weyl sequences frac(position * a + channel * b), drawn here in float64: the device
# computes elementwise math in dlfloat16, which cannot resolve small draws.
_DITHER_POSITION = (math.sqrt(5.0) - 1.0) / 2.0
_DITHER_CHANNEL = math.sqrt(2.0) - 1.0


@dataclass
class RBLNGlm5NextStateMetadata(RBLNFlashAttentionMetadata):
    load_blocks: torch.Tensor | None = None
    store_blocks: torch.Tensor | None = None
    # [B, 1 + drafts, Dk] uniform draws of a decode or verify step's KDA decay dither.
    decay_dither: torch.Tensor | None = None


class RBLNGlm5NextMetadataBuilder(RBLNFlashAttentionMetadataBuilder):
    def build(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        positions: torch.Tensor,
        batch_pad: int,
        is_prefill: bool,
        skip_attn_masks: bool = False,
        back_pad: torch.Tensor | None = None,
        is_prompt_sorted: bool = False,
        num_accepted: torch.Tensor | None = None,
        state_load_pos: torch.Tensor | None = None,
        mm_prefix_row_ends: torch.Tensor | None = None,
        group_shared: dict[tuple, torch.Tensor] | None = None,
        defer_staging: bool = False,
    ) -> RBLNFlashAttentionMetadata:
        metadata = super().build(
            common_attn_metadata,
            positions,
            batch_pad,
            is_prefill,
            skip_attn_masks=skip_attn_masks,
            back_pad=back_pad,
            is_prompt_sorted=is_prompt_sorted,
            num_accepted=num_accepted,
            mm_prefix_row_ends=mm_prefix_row_ends,
            defer_staging=True,
        )
        num_reqs = common_attn_metadata.num_reqs
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens[:num_reqs].view(-1, 1)
        query_lens = (
            query_start_loc[1 : num_reqs + 1] - query_start_loc[:num_reqs]
        ).view(-1, 1)
        num_computed_tokens = seq_lens - query_lens
        if back_pad is not None:
            num_computed_tokens = num_computed_tokens + back_pad[:num_reqs].view(-1, 1)
        if not is_prefill:
            num_computed_tokens = rbln_utils.pad(num_computed_tokens, 0, batch_pad)
            seq_lens = rbln_utils.pad(seq_lens, 0, batch_pad)
        metadata.cache_seq_lens = num_computed_tokens
        metadata.cache_offsets = seq_lens
        if not isinstance(self.kv_cache_spec, MambaSpec):
            if not defer_staging:
                self.stage(metadata, group_shared)
            return metadata
        decay_dither = None
        if not is_prefill:
            spec = self.vllm_config.speculative_config
            tokens = 1 + (spec.num_speculative_tokens if spec is not None else 0)
            position = num_computed_tokens.double() + torch.arange(tokens)
            channel = torch.arange(KDA_HEAD_DIM, dtype=torch.float64) * _DITHER_CHANNEL
            decay_dither = torch.frac(
                position.unsqueeze(-1) * _DITHER_POSITION + channel
            ).float()
        num_computed_tokens = num_computed_tokens[:num_reqs]
        seq_lens = seq_lens[:num_reqs]
        load_pos = num_computed_tokens - 1
        if state_load_pos is not None:
            load_pos = state_load_pos[:num_reqs].view(-1, 1)
        store_pos = seq_lens - 1
        # A fresh request (no computed token) and a padding one (0 tokens) take column
        # 0; neither reads its state.
        cols = torch.cat([load_pos, store_pos], dim=1).clamp(min=0)
        cols = cols // self.kv_cache_spec.block_size
        block_table = common_attn_metadata.block_table_tensor[:num_reqs]
        load_blocks, store_blocks = (
            block_table.gather(1, cols.long()).to(torch.int32).split(1, dim=1)
        )
        if not is_prefill:
            load_blocks = rbln_utils.pad(load_blocks, 0, batch_pad)
            store_blocks = rbln_utils.pad(store_blocks, 0, batch_pad)
        metadata = RBLNGlm5NextStateMetadata(
            **{f.name: getattr(metadata, f.name) for f in fields(metadata)},
            load_blocks=load_blocks,
            store_blocks=store_blocks,
            decay_dither=decay_dither,
        )
        if not defer_staging:
            self.stage(metadata, group_shared)
        return metadata

    def stage(
        self,
        metadata: RBLNFlashAttentionMetadata,
        group_shared: dict[tuple, torch.Tensor] | None = None,
    ) -> None:
        super().stage(metadata, group_shared)
        if isinstance(metadata, RBLNGlm5NextStateMetadata):
            metadata.load_blocks = self._stage(metadata.load_blocks, "load_blocks")
            metadata.store_blocks = self._stage(metadata.store_blocks, "store_blocks")
            metadata.decay_dither = self._stage(
                metadata.decay_dither, "decay_dither", group_shared
            )


class RBLNGlm5NextCacheBackend(AttentionBackend):
    """A GLM-5.3 cache with no attention of its own: a KDA head group's state (one
    ``MambaSpec`` block a request, which the runner shapes from the spec), the MLA
    latent cache (one 512-wide row per token) and the block-aux caches."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["fp8", "fp8_e4m3"]
    compress_ratio: ClassVar[int] = 1

    @staticmethod
    def get_name() -> str:
        return "RBLN_GLM5_NEXT"

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return RBLNFlashAttentionBackend.supported_kv_cache_layouts()

    @staticmethod
    def get_builder_cls() -> type["RBLNFlashAttentionMetadataBuilder"]:
        return RBLNGlm5NextMetadataBuilder

    @classmethod
    def get_kv_cache_shape(
        cls,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        assert num_kv_heads == 1
        assert block_size % cls.compress_ratio == 0
        return (num_blocks, block_size // cls.compress_ratio, head_size)


class RBLNGlm5NextIndexerBackend(RBLNGlm5NextCacheBackend):
    compress_ratio: ClassVar[int] = 4

    @staticmethod
    def get_name() -> str:
        return "RBLN_GLM5_NEXT_INDEXER"
