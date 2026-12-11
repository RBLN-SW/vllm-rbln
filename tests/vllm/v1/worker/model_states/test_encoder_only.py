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
from unittest.mock import MagicMock

import numpy as np
import torch
from torch import nn
from vllm.v1.attention.backend import AttentionType

from vllm_rbln.model_executor.layers.attention import (
    RBLNAttention,
    RBLNEncoderOnlyAttention,
)
from vllm_rbln.v1.worker.model_states import init_model_state
from vllm_rbln.v1.worker.model_states.encoder_only import EncoderOnlyModelState

_LAYERS = ["encoder.layer.0.attn", "encoder.layer.1.attn"]


def _state() -> EncoderOnlyModelState:
    state = object.__new__(EncoderOnlyModelState)
    state.model_config = SimpleNamespace(dtype=torch.bfloat16)
    state.device = torch.device("cpu")
    state.layer_names = _LAYERS
    state.key_bias = {}
    return state


def _batch(num_scheduled: int, padded: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs_after_padding=1,
        query_len_after_padding=padded,
        num_scheduled_tokens=np.array([num_scheduled]),
        decode_graph_eligible=False,
    )


def _masked(metadata) -> list[bool]:
    return (metadata.key_bias.view(-1) < -1e4).tolist()


def test_a_request_s_tokens_are_read_and_the_padding_after_them_is_masked():
    attn_metadata = _state().prepare_attn(_batch(5, 8), (), [], None)

    assert list(attn_metadata) == _LAYERS
    metadata = attn_metadata[_LAYERS[0]]
    assert metadata.key_bias.shape == (1, 1, 1, 8)
    assert metadata.key_bias.dtype == torch.bfloat16
    assert _masked(metadata) == [False] * 5 + [True] * 3
    assert not metadata.key_bias.view(-1)[:5].any()
    assert metadata.is_prefill


def test_a_step_takes_its_own_mask_in_the_buffer_its_graph_already_reads():
    state = _state()
    first = state.prepare_attn(_batch(7, 8), (), [], None)[_LAYERS[0]]
    second = state.prepare_attn(_batch(3, 8), (), [], None)[_LAYERS[0]]
    other_graph = state.prepare_attn(_batch(3, 16), (), [], None)[_LAYERS[0]]

    # A compiled graph is bound to its input buffers, so a step restages them.
    assert second.key_bias is first.key_bias
    assert _masked(second) == [False] * 3 + [True] * 5
    assert other_graph.key_bias is not first.key_bias
    assert _masked(other_graph) == [False] * 3 + [True] * 13


def test_a_model_with_encoder_attention_takes_this_state_over_its_layers():
    def layer(cls, attn_type):
        built = object.__new__(cls)
        nn.Module.__init__(built)
        built.attn_type = attn_type
        return built

    config = MagicMock()
    config.model_config.is_hybrid = False
    config.compilation_config.static_forward_context = {
        "decoder": layer(RBLNAttention, AttentionType.DECODER),
        "encoder.0": layer(RBLNEncoderOnlyAttention, AttentionType.ENCODER_ONLY),
        "encoder.1": layer(RBLNEncoderOnlyAttention, AttentionType.ENCODER_ONLY),
    }

    state = init_model_state(config, nn.Module(), None, "cpu")

    assert type(state) is EncoderOnlyModelState
    assert state.layer_names == ["encoder.0", "encoder.1"]
