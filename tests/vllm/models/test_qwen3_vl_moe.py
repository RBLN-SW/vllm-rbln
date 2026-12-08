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
"""The RBLN Qwen3-VL-MoE language model takes the RBLN attention and MoE
classes and adds the deepstack levels as the dense model does."""

from types import SimpleNamespace

import torch
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models import qwen3_moe, qwen3_vl_moe

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.qwen3_moe.model import Qwen3MoeSparseMoeBlock
from vllm_rbln.models.qwen3_vl import model as qwen3_vl
from vllm_rbln.models.qwen3_vl_moe import model as qwen3_vl_moe_rbln
from vllm_rbln.models.qwen3_vl_moe.model import Qwen3VLMoeForConditionalGeneration

LAYERS, LEVELS, HIDDEN = 4, 2, 8


def _module(cls, **attrs):
    module = object.__new__(cls)
    torch.nn.Module.__init__(module)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _language_model():
    layers = torch.nn.ModuleList(
        _module(
            qwen3_vl_moe.Qwen3VLMoeDecoderLayer,
            self_attn=_module(torch.nn.Module, attn=_module(Attention)),
            mlp=_module(qwen3_moe.Qwen3MoeSparseMoeBlock),
        )
        for _ in range(LAYERS)
    )
    return _module(
        qwen3_vl_moe.Qwen3MoeLLMModel,
        layers=layers,
        start_layer=0,
        end_layer=LAYERS,
        norm=lambda hidden_states, residual: (hidden_states, residual),
        _maybe_add_hidden_state=lambda aux, idx, hidden_states, residual: aux,
    )


def _model():
    model = Qwen3VLMoeForConditionalGeneration.__new__(
        Qwen3VLMoeForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.language_model = SimpleNamespace(model=_language_model())
    model.use_deepstack = True
    return model


def test_the_layers_take_the_rbln_attention_moe_and_deepstack_classes():
    model = _model()
    model.use_rbln_layers()

    language_model = model.language_model.model
    assert type(language_model) is qwen3_vl_moe_rbln._RBLNQwen3MoeLLMModel
    for layer in language_model.layers:
        assert type(layer) is qwen3_vl_moe_rbln._RBLNQwen3VLMoeDecoderLayer
        assert type(layer.self_attn.attn) is RBLNAttention
        assert type(layer.mlp) is Qwen3MoeSparseMoeBlock


def test_each_layer_adds_its_level_and_the_rest_add_nothing(monkeypatch):
    # Upstream's MoE layer doubles the hidden states here; the RBLN layer adds
    # its level after it, and the layers past the levels add the zero row.
    monkeypatch.setattr(
        qwen3_vl_moe.Qwen3VLMoeDecoderLayer,
        "forward",
        lambda self, positions, hidden_states, residual: (hidden_states * 2, residual),
    )
    monkeypatch.setattr(
        qwen3_vl,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = _model()
    model.use_rbln_layers()
    inputs_embeds = torch.randn(1, 3, HIDDEN)
    levels = torch.randn(LEVELS, 1, 3, HIDDEN)
    stacked = torch.cat([levels, torch.zeros(1, 1, 3, HIDDEN)])

    # `forward`, as upstream's torch.compile wrapper on `__call__` needs a
    # built model.
    got = model.language_model.model.forward(
        None,
        torch.zeros(3, 1, 3),
        inputs_embeds=inputs_embeds,
        deepstack_input_embeds=stacked,
    )

    expected = inputs_embeds
    for layer_idx in range(LAYERS):
        expected = expected * 2
        if layer_idx < LEVELS:
            expected = expected + levels[layer_idx]
    torch.testing.assert_close(got, expected)
