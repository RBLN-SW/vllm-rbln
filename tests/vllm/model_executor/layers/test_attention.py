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

from types import SimpleNamespace
from typing import Any

import torch

import vllm_rbln.model_executor.layers.attention as attention

LAYER = "model.layers.0.self_attn.attn"


def test_the_kernel_takes_the_metadata_cache_and_per_head_views(monkeypatch):
    # The cache has to reach the graph as an input, so it comes from the
    # metadata the forward context carries, never from the layer.
    layer = attention.RBLNAttention.__new__(attention.RBLNAttention)
    torch.nn.Module.__init__(layer)
    layer.layer_name, layer.num_heads, layer.num_kv_heads, layer.head_size = (
        LAYER,
        4,
        2,
        8,
    )
    metadata, cache = object(), torch.zeros(1)
    seen: dict[str, Any] = {}

    def kernel(_, query, key, value, kv_cache, attn_metadata, output):
        seen.update(query=query, key=key, value=value, cache=kv_cache, md=attn_metadata)
        output.copy_(query)

    layer.impl = SimpleNamespace(forward=kernel)
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={LAYER: metadata}),
    )
    monkeypatch.setattr(
        attention,
        "resolve_kv_cache",
        lambda md, name: cache if (md, name) == (metadata, LAYER) else None,
    )
    query = torch.arange(2 * 3 * 32, dtype=torch.float32).view(2, 3, 32)
    key = torch.arange(2 * 3 * 16, dtype=torch.float32).view(2, 3, 16)

    out = layer(query, key, -key)

    assert seen["cache"] is cache and seen["md"] is metadata
    assert seen["query"].shape == (6, 4, 8)
    assert seen["key"].shape == seen["value"].shape == (6, 2, 8)
    assert torch.equal(seen["value"], -seen["key"])
    # The output keeps the [num_reqs, query_len] batch shape of the input.
    torch.testing.assert_close(out, query)


def test_encoder_attention_reads_a_request_s_tokens_both_ways_and_no_padding(
    monkeypatch,
):
    layer = attention.RBLNEncoderOnlyAttention.__new__(
        attention.RBLNEncoderOnlyAttention
    )
    torch.nn.Module.__init__(layer)
    layer.layer_name, layer.num_heads, layer.num_kv_heads, layer.head_size = (
        LAYER,
        2,
        2,
        4,
    )
    layer.impl = SimpleNamespace(scale=torch.tensor(4**-0.5))
    num_tokens, padded = 3, 5
    key_bias = torch.full((1, 1, 1, padded), -30000.0)
    key_bias[..., :num_tokens] = 0
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata={LAYER: SimpleNamespace(key_bias=key_bias)}
        ),
    )
    torch.manual_seed(0)
    query, key, value = (torch.randn(1, padded, 8) for _ in range(3))

    out = layer(query, key, value)

    def heads(x: torch.Tensor) -> torch.Tensor:
        return x[:, :num_tokens].view(1, num_tokens, 2, 4).transpose(1, 2)

    # Unmasked attention over the request's tokens alone.
    expected = torch.nn.functional.scaled_dot_product_attention(
        heads(query), heads(key), heads(value)
    )
    assert out.shape == (1, padded, 8)
    torch.testing.assert_close(
        out[:, :num_tokens], expected.transpose(1, 2).reshape(1, num_tokens, 8)
    )
