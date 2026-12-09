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

"""MiniMax-M3 sparse attention (MSA) backends for RBLN."""

from copy import copy
from typing import ClassVar

import torch
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionBackend, MultipleOf
from vllm.v1.kv_cache_interface import KVCacheSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_rbln.v1.attention.backends.flash_attention import (
    RBLNFlashAttentionBackend,
    RBLNFlashAttentionMetadataBuilder,
)

MSA_SPARSE_BLOCK_SIZE = 128
_MSA_KERNEL_BLOCK_SIZE = MultipleOf(4 * MSA_SPARSE_BLOCK_SIZE)


class RBLNMiniMaxM3MetadataBuilder(RBLNFlashAttentionMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        # Manager pages may expand to more kernel blocks than max_model_len
        # needs. MSA and its indexer must agree on the physical table width.
        common_attn_metadata = copy(common_attn_metadata)
        common_attn_metadata.block_table_tensor = (
            common_attn_metadata.block_table_tensor[
                ..., : cdiv(self.model_config.max_model_len, self.block_size)
            ]
        )
        return super().build(common_prefix_len, common_attn_metadata, *args, **kwargs)


class RBLNMiniMaxM3SparseBackend(AttentionBackend):
    """Main GQA K/V cache of a MiniMax-M3 sparse attention layer."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = [
        "auto",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]
    accept_output_buffer: bool = False

    @staticmethod
    def get_name() -> str:
        return "RBLN_MINIMAX_M3_SPARSE"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [_MSA_KERNEL_BLOCK_SIZE]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return RBLNFlashAttentionBackend.supported_kv_cache_layouts()

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @staticmethod
    def get_builder_cls() -> type["RBLNFlashAttentionMetadataBuilder"]:
        return RBLNMiniMaxM3MetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        return (num_blocks, 2, num_kv_heads, 1, block_size, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (0, 1, 2, 3, 4, 5, 6)
        return (0, 1, 2, 3, 4, 5)


class RBLNMiniMaxM3IndexerBackend(AttentionBackend):
    """Key-only side cache of the MiniMax-M3 indexer (bf16, or fp8 in KV8)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[str]] = [
        "auto",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]
    accept_output_buffer: bool = False

    @staticmethod
    def get_name() -> str:
        return "RBLN_MINIMAX_M3_INDEXER"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [_MSA_KERNEL_BLOCK_SIZE]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return RBLNMiniMaxM3SparseBackend.supported_kv_cache_layouts()

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @staticmethod
    def get_builder_cls() -> type["RBLNFlashAttentionMetadataBuilder"]:
        return RBLNMiniMaxM3MetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        assert num_kv_heads == 1, "the indexer cache stores a single index key"
        return (num_blocks, block_size, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        if include_num_layers_dimension:
            return (0, 1, 2, 3)
        return (0, 1, 2)
