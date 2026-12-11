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

# Compile parity for the W8A16 and W8A8 block-FP8 kernels: CPU eager is the
# oracle, and the rbln-compiled graph (plus device eager on the device lane)
# must agree.
#
# Two shapes here are dictated by what the compiler accepts, not by taste:
#
#   - The fp8 weight is a module buffer, never a graph argument: a 1-byte dtype
#     cannot be a graph input at all. It is also what a real model holds.
#   - The weight spans more than one block per axis: a 128x128 weight, a 1x1
#     scale grid, fails to compile.

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.platforms import current_platform

from tests.vllm.model_specs import REBEL
from tests.vllm.utils import host_chip
from vllm_rbln.compilation.compiler import compile as rbln_compile
from vllm_rbln.model_executor.kernels.linear.block_fp8 import (
    RBLNW8A8BlockFp8LinearKernel,
    RBLNW8A16BlockFp8LinearKernel,
)

pytestmark = pytest.mark.use_device

# How much room the device needs against the CPU eager oracle is not the same for
# every activation dtype or every target.
# TODO(rbln-bf16-parity-tol): revisit the REBEL entry.
_RTOL = {
    torch.float16: 1e-2,
    torch.bfloat16: 3e-2 if host_chip() in REBEL else 1e-2,
}
_ATOL = 1e-2

# Production-sized fp8 block; toy blocks hit an rbln-compiler reshape edge case.
_BLOCK_N = _BLOCK_K = 128
# Non-square, so a transposed view would not silently have the right numel.
_OUT_FEATURES, _IN_FEATURES = 2 * _BLOCK_N, 4 * _BLOCK_K
_NUM_TOKENS = 8
# One scale per (block_n, block_k) tile of the weight.
_SCALE = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]

_ACT_DTYPES = [torch.float16, torch.bfloat16]
_ACT_DTYPE_IDS = ["fp16", "bf16"]

# Built once outside any compiled region so torch.compile sees weight_group_shape
# as a constant instead of tracing the (untraceable) object construction.
_KERNEL: Any = object.__new__(RBLNW8A16BlockFp8LinearKernel)
_KERNEL.weight_group_shape = (_BLOCK_N, _BLOCK_K)


def _w8a8_kernel(out_dtype) -> Any:
    kernel: Any = object.__new__(RBLNW8A8BlockFp8LinearKernel)
    kernel.weight_group_shape = (_BLOCK_N, _BLOCK_K)
    kernel.config = SimpleNamespace(out_dtype=out_dtype)
    # The module below holds the params itself, in place of a vLLM layer.
    kernel._get_layer_params = lambda layer: layer
    return kernel


_W8A8_KERNELS = {dtype: _w8a8_kernel(dtype) for dtype in _ACT_DTYPES}


def _agrees(actual, reference) -> bool:
    return torch.allclose(
        actual.cpu().float(),
        reference.float(),
        rtol=_RTOL[reference.dtype],
        atol=_ATOL,
    )


def _to_session_device(args):
    dev = current_platform.device_type
    return tuple(a.to(dev) if torch.is_tensor(a) else a for a in args)


def _assert_parity(build, *cpu_args):
    # Each step gets its own module: a weight-free compile relays the weight
    # buffer into the hardware layout in place -- that buffer is the weight pool,
    # not a copy -- so a compiled module no longer reads back as a plain tensor.
    dev = current_platform.device_type
    # 1. CPU eager oracle.
    ref = build()(*cpu_args)
    # 2. rbln-compiled, on whichever tensors the lane selects.
    dev_args = _to_session_device(cpu_args)
    assert _agrees(rbln_compile(build().to(dev), fullgraph=True)(*dev_args), ref)
    assert _agrees(build().to(dev)(*dev_args), ref)


def _fp8_weight(out_features, in_features):
    return (
        torch.linspace(0.1, 2.0, out_features * in_features)
        .reshape(out_features, in_features)
        .to(torch.float8_e4m3fn)
    )


class _Apply(torch.nn.Module):
    def __init__(self, weight, scale):  # act dtype follows the activation
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("scale", scale)

    def forward(self, activation):
        return _KERNEL.apply_block_scaled_mm(activation, self.weight, None, self.scale)


@pytest.mark.parametrize("act_dtype", _ACT_DTYPES, ids=_ACT_DTYPE_IDS)
def test_apply_block_scaled_mm_matches_rbln_compiled(act_dtype):
    # Many tokens, the way a real decoder layer calls this.
    activation = (
        torch.linspace(0.5, 3.0, _NUM_TOKENS * _IN_FEATURES)
        .reshape(_NUM_TOKENS, _IN_FEATURES)
        .to(act_dtype)
    )
    _assert_parity(
        lambda: _Apply(_fp8_weight(_OUT_FEATURES, _IN_FEATURES), torch.tensor(_SCALE)),
        activation,
    )


class _ApplyW8A8(torch.nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", scale)
        self.weight_scale_inv = None

    def forward(self, activation):
        kernel = _W8A8_KERNELS[activation.dtype]
        return kernel.apply_weights(self, activation)


@pytest.mark.parametrize("act_dtype", _ACT_DTYPES, ids=_ACT_DTYPE_IDS)
def test_w8a8_apply_weights_matches_rbln_compiled(act_dtype):
    activation = (
        torch.linspace(-3.0, 3.0, _NUM_TOKENS * _IN_FEATURES)
        .reshape(_NUM_TOKENS, _IN_FEATURES)
        .to(act_dtype)
    )
    _assert_parity(
        lambda: _ApplyW8A8(
            _fp8_weight(_OUT_FEATURES, _IN_FEATURES), torch.tensor(_SCALE)
        ),
        activation,
    )
