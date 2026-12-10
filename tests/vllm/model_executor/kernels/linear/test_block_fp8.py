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

# No NPU: the shape/env guards and the W8A8/W8A16 forward through the
# rbln_custom_ops reference kernels. The base can_implement is stubbed so only
# the RBLN guards decide.

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.kernels.linear.scaled_mm import Fp8BlockScaledMMLinearKernel

from vllm_rbln.config import RBLNConfig
from vllm_rbln.model_executor.kernels.linear.block_fp8 import (
    RBLNW8A8BlockFp8LinearKernel,
    RBLNW8A16BlockFp8LinearKernel,
)


def _config(*, block_n, block_k, out=8, in_features=8):
    # Minimal stand-in for FP8ScaledMMLinearLayerConfig: only the fields
    # check_shape reads (the block group shape + weight shape).
    return SimpleNamespace(
        weight_quant_key=SimpleNamespace(
            scale=SimpleNamespace(group_shape=SimpleNamespace(row=block_n, col=block_k))
        ),
        weight_shape=(out, in_features),
    )


def _base_can_implement_ok():
    # Stub the upstream base check so only the RBLN guards decide the outcome.
    return patch.object(
        Fp8BlockScaledMMLinearKernel,
        "can_implement",
        classmethod(lambda cls, config: (True, None)),
    )


def _w8a8_requested(requested: bool):
    # Kernel selection reads the section off the config the model is built
    # under, which is the context upstream opens around model construction.
    return set_current_vllm_config(
        SimpleNamespace(additional_config=RBLNConfig(use_w8a8=requested))
    )


def _w8a16(block_n=2, block_k=2) -> Any:
    kernel: Any = object.__new__(RBLNW8A16BlockFp8LinearKernel)
    kernel.weight_group_shape = (block_n, block_k)
    return kernel


def _w8a8(block_n=2, block_k=2, out_dtype=torch.float32) -> Any:
    kernel: Any = object.__new__(RBLNW8A8BlockFp8LinearKernel)
    kernel.weight_group_shape = (block_n, block_k)
    kernel.config = SimpleNamespace(out_dtype=out_dtype)
    return kernel


def _fp8_ones(out_features, in_features):
    return torch.ones(out_features, in_features).to(torch.float8_e4m3fn)


def _patch_params(params):
    # Fake the base kernel's layer-param lookup so the forward path needs no layer.
    return patch.object(
        RBLNW8A8BlockFp8LinearKernel,
        "_get_layer_params",
        lambda self, layer: params,
    )


class TestApplyBlockScaledMm:
    def test_w8a16_runs_group_quant_linear(self):
        # W8A16 uses the activation directly (As is discarded) and hands the fp8
        # weight and its block scales to one group_quant_linear.
        kernel = _w8a16(2, 2)
        activation = torch.ones(1, 4)
        weight = torch.ones(4, 4).to(torch.float8_e4m3fn)
        weight_scale = torch.full((2, 2), 2.0)  # dequant weight -> all 2.0
        out = kernel.apply_block_scaled_mm(activation, weight, As=None, Bs=weight_scale)
        # linear(ones[1,4], 2*ones[4,4]) -> each output = 4 * 1 * 2 = 8.
        assert out.flatten().tolist() == pytest.approx([8.0, 8.0, 8.0, 8.0])

    def test_w8a16_ragged_block_runs_group_quant_linear(self):
        # 3 output rows in blocks of 2: the last block is ragged, and its scale
        # row still covers the third output row.
        kernel = _w8a16(2, 2)
        activation = torch.ones(1, 4)
        weight = torch.ones(3, 4).to(torch.float8_e4m3fn)
        weight_scale = torch.full((2, 2), 2.0)
        out = kernel.apply_block_scaled_mm(activation, weight, As=None, Bs=weight_scale)
        assert out.flatten().tolist() == pytest.approx([8.0, 8.0, 8.0])


class TestApplyWeights:
    def test_w8a8_quantizes_activation_and_runs_group_quant_linear(self):
        kernel = _w8a8(2, 2)
        params = SimpleNamespace(
            weight=_fp8_ones(4, 4),
            weight_scale=torch.ones(2, 2),
            weight_scale_inv=None,
        )
        # Every value lands on an fp8 code of its group's scale, so the
        # activation round-trips exactly.
        x = torch.tensor([[2.0, -4.0, 1.0, 2.0]])
        with _patch_params(params):
            out = kernel.apply_weights(layer=object(), x=x, bias=None)
        # Ones weight -> each output col is sum(x) = 1.0.
        assert out.dtype == torch.float32
        assert out.flatten().tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])

    def test_weight_scale_inv_takes_precedence_over_weight_scale(self):
        kernel = _w8a8(2, 2)
        params = SimpleNamespace(
            weight=_fp8_ones(4, 4),
            weight_scale=torch.ones(2, 2),
            weight_scale_inv=torch.full((2, 2), 3.0),
        )
        x = torch.ones(1, 4)
        with _patch_params(params):
            out = kernel.apply_weights(layer=object(), x=x, bias=None)
        # weight dequant uses scale_inv=3 -> weight 3.0; linear = 4 * 1 * 3 = 12.
        assert out.flatten().tolist() == pytest.approx([12.0, 12.0, 12.0, 12.0])

    def test_bias_is_added(self):
        kernel = _w8a8(2, 2)
        params = SimpleNamespace(
            weight=torch.zeros(4, 4).to(torch.float8_e4m3fn),
            weight_scale=torch.ones(2, 2),
            weight_scale_inv=None,
        )
        bias = torch.tensor([1.0, 2.0, 3.0, 4.0])
        with _patch_params(params):
            out = kernel.apply_weights(layer=object(), x=torch.ones(1, 4), bias=bias)
        # zero weight -> linear is 0, so the output is exactly the bias.
        assert out.flatten().tolist() == pytest.approx([1.0, 2.0, 3.0, 4.0])

    def test_out_dtype_and_leading_dims(self):
        kernel = _w8a8(2, 2, out_dtype=torch.bfloat16)
        params = SimpleNamespace(
            weight=_fp8_ones(3, 4),
            weight_scale=torch.ones(2, 2),
            weight_scale_inv=None,
        )
        x = torch.ones(2, 5, 4, dtype=torch.bfloat16)
        with _patch_params(params):
            out = kernel.apply_weights(layer=object(), x=x, bias=None)
        assert out.dtype == torch.bfloat16
        assert out.shape == (2, 5, 3)
        assert out.float().flatten().tolist() == pytest.approx([4.0] * 30)


class TestCheckShape:
    def test_propagates_base_rejection(self):
        # If the upstream base check fails, check_shape returns its verdict as-is
        # before running any RBLN-specific block guard.
        with patch.object(
            Fp8BlockScaledMMLinearKernel,
            "can_implement",
            classmethod(lambda cls, config: (False, "base says no")),
        ):
            ok, reason = RBLNW8A16BlockFp8LinearKernel.check_shape(
                _config(block_n=4, block_k=4)
            )
        assert (ok, reason) == (False, "base says no")

    def test_accepts_valid_block_shape(self):
        with _base_can_implement_ok():
            ok, reason = RBLNW8A16BlockFp8LinearKernel.check_shape(
                _config(block_n=4, block_k=4)
            )
        assert (ok, reason) == (True, None)

    def test_rejects_nonpositive_block(self):
        with _base_can_implement_ok():
            ok, reason = RBLNW8A16BlockFp8LinearKernel.check_shape(
                _config(block_n=0, block_k=4)
            )
        assert ok is False
        assert reason is not None and "positive block size" in reason

    def test_rejects_input_features_not_divisible_by_block_k(self):
        with _base_can_implement_ok():
            ok, reason = RBLNW8A16BlockFp8LinearKernel.check_shape(
                _config(block_n=4, block_k=3, in_features=8)
            )
        assert ok is False
        assert reason is not None and "divisible" in reason


class TestCanImplement:
    def test_w8a16_applies_unless_w8a8_requested(self):
        with _base_can_implement_ok(), _w8a8_requested(False):
            ok, _ = RBLNW8A16BlockFp8LinearKernel.can_implement(
                _config(block_n=4, block_k=4)
            )
        assert ok is True

    def test_w8a16_rejected_when_w8a8_requested(self):
        with _base_can_implement_ok(), _w8a8_requested(True):
            ok, reason = RBLNW8A16BlockFp8LinearKernel.can_implement(
                _config(block_n=4, block_k=4)
            )
        assert ok is False
        assert reason is not None and "W8A16" in reason

    def test_w8a8_applies_when_requested(self):
        with _base_can_implement_ok(), _w8a8_requested(True):
            ok, _ = RBLNW8A8BlockFp8LinearKernel.can_implement(
                _config(block_n=4, block_k=4)
            )
        assert ok is True

    def test_w8a8_rejected_by_default(self):
        with _base_can_implement_ok(), _w8a8_requested(False):
            ok, reason = RBLNW8A8BlockFp8LinearKernel.can_implement(
                _config(block_n=4, block_k=4)
            )
        assert ok is False
        assert reason is not None and "W8A8" in reason


class TestRegistration:
    def test_block_fp8_kernels_registered_for_oot_platform(self):
        # The suite conftest's plugin load inserts both RBLN block-fp8 kernels
        # into the OOT slot of vLLM's fp8-block-kernel registry.
        from vllm.model_executor.kernels import linear
        from vllm.platforms import PlatformEnum

        oot = linear._POSSIBLE_FP8_BLOCK_KERNELS.get(PlatformEnum.OOT, [])
        assert RBLNW8A16BlockFp8LinearKernel in oot
        assert RBLNW8A8BlockFp8LinearKernel in oot
