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

from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.encoder_only_attention import (
    EncoderOnlyAttention,
)
from vllm.model_executor.layers.attention.mla_attention import MLAAttention
from vllm.model_executor.utils import replace_parameter
from vllm.v1.kv_cache_interface import KVCacheSpec, KVQuantMode

from vllm_rbln.v1.attention.kv_cache_bindings import resolve_kv_cache

# The fp8 sparse MLA kernel's per-token scale field, in bytes.
_FP8_DSA_SCALE_BYTES = 128


class RBLNAttention(Attention):
    """Upstream's attention layer with the KV cache read from the metadata.

    The kernel writes the KV cache in place, so every graph has to take it as
    an input. Dynamo makes a tensor a module holds a `get_attr` constant and
    one reached through the forward context an input, so the cache is read
    from the forward context's attention metadata rather than the layer.
    The output keeps the [num_reqs, query_len] batch shape of the input.
    """

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
    ) -> torch.Tensor:
        """[..., heads * head_size] each -> [..., num_heads * head_size]. A
        layer reading another's KV (Gemma4 MTP's draft) passes no key or
        value."""
        attn_metadata = get_forward_context().attn_metadata[self.layer_name]
        kv_cache = resolve_kv_cache(attn_metadata, self.layer_name)
        *batch_shape, _ = query.shape
        num_tokens = query.numel() // (self.num_heads * self.head_size)
        kv_shape = (num_tokens, self.num_kv_heads, self.head_size)
        output = query.new_empty(num_tokens, self.num_heads, self.head_size)
        self.impl.forward(
            self,
            query.reshape(num_tokens, self.num_heads, self.head_size),
            None if key is None else key.reshape(kv_shape),
            None if value is None else value.reshape(kv_shape),
            kv_cache,
            attn_metadata,
            output,
        )
        return output.view(*batch_shape, -1)


class RBLNEncoderOnlyAttention(EncoderOnlyAttention):
    """Upstream's encoder attention, computed in the graph: with no KV cache
    there is nothing for a kernel to write. A request reads all of its own
    keys, and the step's metadata masks the padding after them.
    """

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """[num_reqs, query_len, heads * head_size] each -> the same shape."""
        attn_metadata = get_forward_context().attn_metadata[self.layer_name]
        num_reqs, query_len, _ = query.shape

        def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
            return x.view(num_reqs, query_len, num_heads, self.head_size).transpose(
                1, 2
            )

        q = split_heads(query, self.num_heads)
        k = split_heads(key, self.num_kv_heads)
        v = split_heads(value, self.num_kv_heads)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.impl.scale
        probs = torch.softmax(scores + attn_metadata.key_bias, dim=-1)
        return torch.matmul(probs, v).transpose(1, 2).reshape(num_reqs, query_len, -1)


class RBLNMLAAttention(MLAAttention):
    """Upstream's MLA layer with the latent cache read from the metadata, as
    `RBLNAttention` reads its cache, and the absorbed projections batched.

    The RBLN impl runs the whole attention, the cache write included, so the
    forward hands it the cache and the indexer's top-k directly.
    """

    def forward(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """q [B, L, H, qk_head_dim], kv_c_normed [B, L, kv_lora_rank], k_pe
        [B, L, rope_dim] -> [B, L, H * v_head_dim]."""
        attn_metadata = get_forward_context().attn_metadata[self.layer_name]
        kv_cache = resolve_kv_cache(attn_metadata, self.layer_name)
        return self.impl.forward(
            self,
            q,
            kv_c_normed,
            k_pe,
            kv_cache,
            attn_metadata,
            topk_indices=topk_indices,
        )

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        # The impl's batched matmuls take [1, N, P, L] and [1, N, L, V].
        replace_parameter(self, "W_UK_T", self.W_UK_T.unsqueeze(0))
        replace_parameter(self, "W_UV", self.W_UV.unsqueeze(0))

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        spec = super().get_kv_cache_spec(vllm_config)
        if not (self.use_sparse and self.kv_cache_dtype.startswith("fp8")):
            return spec
        # The fp8 sparse kernel quantizes in place into one uint8 row a token:
        # the fp8 latent, its scales, then the bf16 rope part. The compiler
        # tells it from the bf16 row by the width.
        return replace(
            spec,
            head_size=(
                self.kv_lora_rank + _FP8_DSA_SCALE_BYTES + self.qk_rope_head_dim * 2
            ),
            dtype=torch.uint8,
            cache_dtype_str="auto",
            kv_quant_mode=KVQuantMode.NONE,
        )
