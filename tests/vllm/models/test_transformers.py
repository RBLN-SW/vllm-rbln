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
"""The RBLN subclass of upstream's Transformers modeling backend traces HF's
modules as the native models do, with their weights as graph constants, and
keeps the runner's batch axis through the forward."""

import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import SmolLM3Config
from transformers.models.smollm3.modeling_smollm3 import SmolLM3Model

from vllm_rbln.compilation.compiler import compile
from vllm_rbln.models.transformers.model import (
    TransformersForCausalLM,
    _specialize,
    _unsliced,
)


@pytest.fixture
def hf_model():
    """A two-layer SmolLM3 decoder, one layer with RoPE and one without."""
    config = SmolLM3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=100,
        pad_token_id=0,
        max_position_embeddings=64,
        no_rope_layers=[1, 0],
    )
    config._attn_implementation = "eager"
    return SmolLM3Model(config).eval()


def _weight_inputs(model) -> int:
    """How many of the model's weights the traced graph takes as inputs rather
    than as constants."""
    graphs = []

    def capture(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    # A trace that unspecializes a module marks its class dynamic for good.
    torch._dynamo.reset()
    compiled = compile(model, backend=capture, fullgraph=True, use_cache=False)
    input_ids = torch.randint(0, 100, (2, 8))
    positions = torch.arange(8).expand(2, 8)
    with torch.inference_mode():
        compiled(
            input_ids=input_ids,
            position_ids=positions,
            use_cache=False,
            return_dict=False,
        )
    (graph,) = graphs
    return sum(
        1
        for node in graph.graph.nodes
        if node.op == "placeholder" and "weight" in node.name
    )


def test_the_layer_list_slice_is_taken_out_of_the_hf_forward(hf_model):
    assert _weight_inputs(hf_model) > 0
    hf_model.__class__ = _unsliced(type(hf_model))
    assert _weight_inputs(hf_model) == 0


def test_a_forward_bound_on_an_instance_is_moved_onto_its_class(hf_model):
    hf_model.__class__ = _unsliced(type(hf_model))
    norms = [layer.input_layernorm for layer in hf_model.layers]
    for norm in norms:
        norm.forward = types.MethodType(type(norm).forward, norm)
    assert _weight_inputs(hf_model) > 0
    _specialize(hf_model)
    assert _weight_inputs(hf_model) == 0
    # One class for both, as a rolled region needs.
    assert type(norms[0]) is type(norms[1])
    assert "forward" not in norms[0].__dict__


def test_the_forward_keeps_the_runners_batch_axis():
    model = TransformersForCausalLM.__new__(TransformersForCausalLM)
    torch.nn.Module.__init__(model)
    hidden_states = torch.randn(2, 3, 4)
    model.model = Mock(return_value=(hidden_states,))
    model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    model._output_aux_hidden_states_kwargs = {}
    input_ids = torch.zeros(2, 3, dtype=torch.long)
    positions = torch.arange(3).expand(2, 3)

    assert model.forward(input_ids, positions) is hidden_states
    kwargs = model.model.call_args.kwargs
    assert kwargs["input_ids"] is input_ids
    assert kwargs["position_ids"] is positions
    assert kwargs["use_cache"] is False
