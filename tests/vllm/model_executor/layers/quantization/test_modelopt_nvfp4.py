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
from unittest.mock import patch

import pytest
import torch

from vllm_rbln.model_executor.layers.quantization.nvfp4 import (
    RBLNModelOptNvFp4LinearMethod,
)


@pytest.mark.skipif(
    not hasattr(torch.ops.rbln_custom_ops, "group_quant_linear"),
    reason="the locked rebel-compiler does not ship group_quant_linear yet",
)
def test_gate_up_preserves_each_weight_scale_and_bf16_input():
    method = RBLNModelOptNvFp4LinearMethod(
        SimpleNamespace(group_size=16, quant_method="NVFP4")
    )
    layer = torch.nn.Module()
    parameter = "vllm.model_executor.parameter"
    with (
        patch(f"{parameter}.get_tensor_model_parallel_rank", return_value=0),
        patch(f"{parameter}.get_tensor_model_parallel_world_size", return_value=1),
    ):
        method.create_weights(layer, 16, [2, 3], 16, 5, torch.bfloat16)

    layer.weight.data.fill_(0x22)  # Two E2M1 values of +1 in each byte.
    layer.weight_scale.data.fill_(2.0)
    for shard_id, scale in enumerate((0.25, 1.5)):
        layer.weight_scale_2.load_merged_column_weight(torch.tensor(scale), shard_id)
    layer.input_scale.data.fill_(0.001)
    method.process_weights_after_loading(layer)

    x = torch.zeros(1, 16, dtype=torch.bfloat16)
    x[0, 0] = 1.125
    bias = torch.arange(5, dtype=x.dtype)
    expected = x[:, :1] * torch.tensor([0.5, 0.5, 3, 3, 3], dtype=x.dtype) + bias
    torch.testing.assert_close(method.apply(layer, x, bias), expected, atol=0, rtol=0)
