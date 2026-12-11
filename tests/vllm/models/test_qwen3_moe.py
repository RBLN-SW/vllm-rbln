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

"""The RBLN Qwen3-MoE block."""

import pytest
import torch
from torch import nn

from vllm_rbln.models.qwen3_moe.model import Qwen3MoeSparseMoeBlock


@pytest.mark.parametrize("shared", [True, False])
def test_the_moe_block_keeps_the_layout_and_adds_the_shared_expert(shared):
    seen = {}

    def experts(hidden_states, router):
        seen["router_logits"] = router(hidden_states)
        return hidden_states * 10.0

    block = object.__new__(Qwen3MoeSparseMoeBlock)
    nn.Module.__init__(block)
    block.tp_size = 1
    block.gate = lambda h: (h.sum(-1, keepdim=True), None)
    block.experts = experts
    block.shared_expert = (lambda h: h + 1.0) if shared else None
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)

    out = block(hidden)

    assert out.shape == (2, 3, 4)
    assert torch.equal(out, hidden * 10.0 + ((hidden + 1.0) if shared else 0.0))
    assert torch.equal(seen["router_logits"], hidden.sum(-1, keepdim=True))


def test_the_attention_and_sparse_blocks_take_the_rbln_classes(monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.models import qwen3_moe as upstream

    from vllm_rbln.model_executor.layers.attention import RBLNAttention
    from vllm_rbln.models.qwen3_moe.model import Qwen3MoeForCausalLM

    def module(cls, **attrs):
        built = object.__new__(cls)
        nn.Module.__init__(built)
        for key, value in attrs.items():
            setattr(built, key, value)
        return built

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        layers = [
            module(
                nn.Module,
                self_attn=SimpleNamespace(attn=module(nn.Module)),
                mlp=module(upstream.Qwen3MoeSparseMoeBlock),
            ),
            # A layer in mlp_only_layers keeps its dense MLP.
            module(
                nn.Module,
                self_attn=SimpleNamespace(attn=module(nn.Module)),
                mlp=nn.Identity(),
            ),
        ]
        self.model = module(nn.Module, layers=layers, start_layer=0, end_layer=2)

    monkeypatch.setattr(upstream.Qwen3MoeForCausalLM, "__init__", upstream_init)
    layers = Qwen3MoeForCausalLM(vllm_config=None).model.layers

    assert all(type(layer.self_attn.attn) is RBLNAttention for layer in layers)
    assert type(layers[0].mlp) is Qwen3MoeSparseMoeBlock
    assert type(layers[1].mlp) is nn.Identity
