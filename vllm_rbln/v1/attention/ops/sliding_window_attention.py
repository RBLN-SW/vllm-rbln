# Copyright 2025 Rebellions Inc. All rights reserved.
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

import torch
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from ..ops import triton_sliding_window_attention_naive  # noqa: F401


def sliding_window_attention_naive_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seq_len: torch.Tensor,
    cache_offset: torch.Tensor,
    scale: torch.Tensor,
    block_tables: torch.Tensor,
    sinks: torch.Tensor | None = None,
    *,
    use_custom_kernel: bool,
    is_prompt_sorted: bool = False,
) -> torch.Tensor:
    if use_custom_kernel:
        return torch.ops.rbln_triton_ops.sliding_window_attention_naive_prefill(
            q,
            k,
            v,
            kv_cache,
            cache_seq_len,
            cache_offset,
            scale,
            block_tables,
            scale,  # dummy
        )
    else:
        return torch.ops.rbln_custom_ops.sliding_window_attention_naive_prefill(
            q,
            k,
            v,
            kv_cache,
            cache_seq_len,
            cache_offset,
            scale,
            block_tables,
            scale,  # dummy
            sinks,
            is_prompt_sorted=is_prompt_sorted,
        )


def sliding_window_attention_naive_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_cache: torch.Tensor,
    cache_seq_len: torch.Tensor,
    cache_offset: torch.Tensor,
    scale: torch.Tensor,
    block_tables: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    *,
    use_custom_kernel: bool,
    is_prompt_sorted: bool = False,
) -> torch.Tensor:
    if use_custom_kernel:
        return torch.ops.rbln_triton_ops.sliding_window_attention_naive_decode(
            q,
            k,
            v,
            kv_cache,
            cache_seq_len,
            cache_offset,
            scale,
            block_tables,
            scale,  # dummy
        )
    else:
        return torch.ops.rbln_custom_ops.sliding_window_attention_naive_decode(
            q,
            k,
            v,
            kv_cache,
            cache_seq_len,
            cache_offset,
            scale,
            block_tables,
            scale,  # dummy
            attn_mask,
            sinks,
            is_prompt_sorted=is_prompt_sorted,
        )


def sliding_window_attention_v1(
    q: torch.Tensor,
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    seq_idx: torch.Tensor,
    scale: torch.Tensor,
    block_tables: torch.Tensor,
    window_size: int,
    sinks: torch.Tensor | None = None,
    *,
    attn_mask: torch.Tensor | None = None,
    is_prompt_sorted: bool = False,
    cache_dtype: torch.dtype | None = None,
    k_quantize_scale: torch.Tensor | None = None,
    v_quantize_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    # Older 16-bit op schemas do not have the FP8 keywords.
    fp8_args = {}
    if cache_dtype is not None:
        fp8_args = dict(
            cache_dtype=cache_dtype,
            k_quantize_scale=k_quantize_scale,
            v_quantize_scale=v_quantize_scale,
        )
    # Without a mask the converter derives the causal window. Under sequence CP
    # (fewer KV heads than RSD nodes) the compiler writes the rows a node does not
    # own to vLLM's null block, so the cache store is one irregular_scatter per K/V
    # half.
    return torch.ops.rbln_custom_ops.sliding_window_attention_v1(
        q,
        k,
        v,
        kv_cache,
        seq_idx,
        scale,
        block_tables,
        window_size,
        attn_mask is None,  # is_causal
        attn_mask,
        sinks,
        is_prompt_sorted=is_prompt_sorted,
        null_block_id=NULL_BLOCK_ID,
        **fp8_args,
    )
