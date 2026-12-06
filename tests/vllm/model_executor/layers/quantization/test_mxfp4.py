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

from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization import get_quantization_config

from vllm_rbln.model_executor.layers.quantization.mxfp4 import (
    RBLNGptOssMxfp4Config,
    RBLNGptOssMxfp4MoEMethod,
)
from vllm_rbln.patches import apply_registrations

NUM_EXPERTS, INTERMEDIATE, PACKED_HIDDEN = 2, 4, 3


def _experts(with_bias: bool = True) -> RoutedExperts:
    """gpt-oss experts as loaded: w13 rows interleave gate and up."""
    layer = RoutedExperts.__new__(RoutedExperts)
    nn.Module.__init__(layer)
    layer.moe_config = MagicMock()
    layer.activation = MoEActivation.SWIGLUOAI
    rows = torch.arange(2 * INTERMEDIATE)
    w13 = rows[None, :, None].expand(NUM_EXPERTS, -1, PACKED_HIDDEN).to(torch.uint8)
    layer.w13_weight = nn.Parameter(w13.clone(), requires_grad=False)
    layer.w13_weight_scale = nn.Parameter(w13.clone() + 100, requires_grad=False)
    layer.w2_weight = nn.Parameter(
        torch.zeros(NUM_EXPERTS, 6, 2, dtype=torch.uint8), requires_grad=False
    )
    layer.w2_weight_scale = nn.Parameter(
        torch.zeros(NUM_EXPERTS, 6, 1, dtype=torch.uint8), requires_grad=False
    )
    if with_bias:
        bias = rows[None].expand(NUM_EXPERTS, -1).float()
        layer.w13_bias = nn.Parameter(bias.clone(), requires_grad=False)
        layer.w2_bias = nn.Parameter(torch.zeros(NUM_EXPERTS, 6), requires_grad=False)
    return layer


def test_gpt_oss_mxfp4_routes_the_experts_to_the_rbln_method():
    apply_registrations()
    config_cls = get_quantization_config("gpt_oss_mxfp4")
    assert config_cls is RBLNGptOssMxfp4Config

    method = config_cls().get_quant_method(_experts(), "model.layers.0.mlp.experts")

    assert isinstance(method, RBLNGptOssMxfp4MoEMethod)


def test_loading_splits_the_interleaved_gate_and_up_rows():
    layer = _experts()
    method = RBLNGptOssMxfp4MoEMethod.__new__(RBLNGptOssMxfp4MoEMethod)

    method.process_weights_after_loading(layer)

    # Even rows are the gate's, odd rows the up projection's.
    assert layer.gate_proj_blocks[0, :, 0].tolist() == [0, 2, 4, 6]
    assert layer.up_proj_blocks[0, :, 0].tolist() == [1, 3, 5, 7]
    assert layer.gate_proj_scales[0, :, 0].tolist() == [100, 102, 104, 106]
    assert layer.up_proj_scales[0, :, 0].tolist() == [101, 103, 105, 107]
    assert layer.gate_proj_bias[0].tolist() == [0.0, 2.0, 4.0, 6.0]
    assert layer.up_proj_bias[0].tolist() == [1.0, 3.0, 5.0, 7.0]
    assert layer.down_proj_blocks.data_ptr() == layer.w2_weight.data_ptr()
    assert layer.down_proj_bias.data_ptr() == layer.w2_bias.data_ptr()


def test_experts_without_biases_are_refused():
    layer = _experts(with_bias=False)
    method = RBLNGptOssMxfp4MoEMethod.__new__(RBLNGptOssMxfp4MoEMethod)

    with pytest.raises(NotImplementedError, match="bias"):
        method.process_weights_after_loading(layer)
