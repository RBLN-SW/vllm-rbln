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

from dataclasses import dataclass
from typing import ClassVar

import torch
from vllm.v1.attention.backend import AttentionBackend, MultipleOf
from vllm.v1.attention.backends.utils import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import SlidingWindowSpec

import vllm_rbln.utils as rbln_utils

from .flash_attention import (
    RBLNFlashAttentionMetadata,
    RBLNFlashAttentionMetadataBuilder,
)

DSV4_KV8_ROW_BYTES = 768
DSV4_INDEX_HEAD_DIM = 128


@dataclass(frozen=True, kw_only=True)
class RBLNDeepseekV4WindowSpec(SlidingWindowSpec):
    num_state_slots: int
    blocks_per_request: int
    prefix_match_unit: int | None = None
    head_size_v: int = 0
    dcp_sharded: bool = False
    max_tp_shards: int | None = 1

    @property
    def max_requests(self) -> int:
        return (self.num_state_slots - 1) // self.blocks_per_request

    def max_memory_usage_bytes(self, vllm_config) -> int:
        return self.blocks_per_request * self.page_size_bytes


class RBLNDeepseekV4MetadataBuilder(RBLNFlashAttentionMetadataBuilder):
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
            state_load_pos=state_load_pos,
            mm_prefix_row_ends=mm_prefix_row_ends,
            group_shared=group_shared,
            defer_staging=defer_staging,
        )
        num_reqs = common_attn_metadata.num_reqs
        starts = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens[:num_reqs].view(-1, 1)
        query_lens = (starts[1 : num_reqs + 1] - starts[:num_reqs]).view(-1, 1)
        num_computed_tokens = seq_lens - query_lens
        if back_pad is not None:
            num_computed_tokens = num_computed_tokens + back_pad[:num_reqs].view(-1, 1)
        if not is_prefill:
            num_computed_tokens = rbln_utils.pad(num_computed_tokens, 0, batch_pad)
            seq_lens = rbln_utils.pad(seq_lens, 0, batch_pad)
        metadata.cache_seq_lens = self._stage(num_computed_tokens, "cache_seq_lens")
        metadata.cache_offsets = self._stage(seq_lens, "cache_offsets")
        return metadata


class _RBLNDeepseekV4CacheBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = ["fp8", "fp8_e4m3"]
    accept_output_buffer: bool = False
    compress_ratio: ClassVar[int] = 1

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return []

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return True

    @staticmethod
    def get_builder_cls() -> type["RBLNFlashAttentionMetadataBuilder"]:
        return RBLNDeepseekV4MetadataBuilder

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

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (0, 1, 2, 3)
        return (0, 1, 2)


class RBLNDeepseekV4WindowBackend(_RBLNDeepseekV4CacheBackend):
    @staticmethod
    def get_name() -> str:
        return "RBLN_DEEPSEEK_V4_WINDOW"


class RBLNDeepseekV4StateBackend(RBLNDeepseekV4WindowBackend):
    """Compressor state: [num_blocks, block_size, planes, head_dim].

    The last axis is the compressor's head dim, which the compiler cuts over
    the chiplets (a chiplet holds its channels of every plane).
    """

    @staticmethod
    def get_name() -> str:
        return "RBLN_DEEPSEEK_V4_STATE"

    @classmethod
    def get_kv_cache_shape(
        cls,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (num_blocks, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (0, 1, 2, 3, 4)
        return (0, 1, 2, 3)


class RBLNDeepseekV4CSABackend(_RBLNDeepseekV4CacheBackend):
    """CSA compressed KV / indexer key cache (ratio 4)."""

    compress_ratio: ClassVar[int] = 4

    @staticmethod
    def get_name() -> str:
        return "RBLN_DEEPSEEK_V4_CSA"


class RBLNDeepseekV4HCABackend(_RBLNDeepseekV4CacheBackend):
    """HCA compressed KV cache (ratio 128)."""

    compress_ratio: ClassVar[int] = 128

    @staticmethod
    def get_name() -> str:
        return "RBLN_DEEPSEEK_V4_HCA"


def dsv4_paged_backend(compress_ratio: int) -> type[_RBLNDeepseekV4CacheBackend]:
    if compress_ratio == 4:
        return RBLNDeepseekV4CSABackend
    if compress_ratio == 128:
        return RBLNDeepseekV4HCABackend
    raise ValueError(f"no paged DeepSeek-V4 cache for compress_ratio={compress_ratio}")
