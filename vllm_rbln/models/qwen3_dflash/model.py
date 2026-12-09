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

"""The DFlash draft for the RBLN model runner: upstream's, with RBLN attention
and its context K/V projected in a compiled graph.

Upstream's `precompute_and_store_context_kv` runs CUDA RMSNorm and RoPE kernels
and writes through `do_kv_cache_update`, which no RBLN attention implements, so
the drafter projects the context with `project_context_kv` and the speculator
writes the cache.
"""

from dataclasses import fields

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.model_executor.models import qwen3_dflash
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.v1.kv_cache import RBLNDraftWindowSpec


class RBLNDraftWindowAttention(RBLNAttention):
    """A causal sliding draft layer, its cache on the draft's bounded pool."""

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        spec = super().get_kv_cache_spec(vllm_config)
        return RBLNDraftWindowSpec(
            **{f.name: getattr(spec, f.name) for f in fields(spec) if f.init}
        )


class DFlashQwen3ForCausalLM(qwen3_dflash.DFlashQwen3ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.use_rbln_attention()

    def use_rbln_attention(self) -> None:
        # Each non-causal sliding layer's window, by attention layer name. The
        # window lives in the draft block's mask: the layer is declared full
        # attention, so its cache keeps the whole context in one group. A causal
        # one keeps its window and runs the sliding-window kernel.
        self.sliding_layers: dict[str, int] = {}
        for layer in self.model.layers:
            attn = layer.self_attn.attn
            attn.__class__ = RBLNAttention
            if attn.sliding_window is None:
                continue
            if layer.self_attn.causal:
                attn.__class__ = RBLNDraftWindowAttention
            else:
                self.sliding_layers[attn.layer_name] = attn.sliding_window
                attn.sliding_window = attn.impl.sliding_window = None

    def process_weights_after_loading(self) -> None:
        # Upstream fuses the K/V projection weights for its CUDA precompute,
        # which `project_context_kv` does not read.
        return None

    def project_context_kv(
        self, states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each draft layer's context K and V from the target's combined hidden
        states [N, hidden] at `positions` [1, N]: [layers, kv_heads, N, head_dim]
        each, head-major so that a cache write a layer and head is contiguous."""
        model = self.model
        num_tokens = states.shape[0]
        normed = model.hidden_norm(states)
        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []
        for layer in model.layers:
            self_attn = layer.self_attn
            head_dim = self_attn.head_dim
            bias = self_attn.qkv_proj.bias
            kv = F.linear(
                normed,
                self_attn.qkv_proj.weight[self_attn.q_size :],
                None if bias is None else bias[self_attn.q_size :],
            )
            key, value = kv.split([self_attn.kv_size, self_attn.kv_size], dim=-1)
            k_shape = key.shape
            key = self_attn.k_norm(
                key.view(*k_shape[:-1], k_shape[-1] // head_dim, head_dim)
            ).view(k_shape)
            flat = key.view(1, num_tokens, -1)
            key, _ = self_attn.rotary_emb(positions, flat, flat)
            if self_attn.v_scale is not None:
                value = value * self_attn.v_scale
            keys.append(key.view(num_tokens, -1, head_dim).transpose(0, 1))
            values.append(value.view(num_tokens, -1, head_dim).transpose(0, 1))
        return torch.stack(keys).contiguous(), torch.stack(values).contiguous()
