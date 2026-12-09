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

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.quantization.fp8 import Fp8Config

from vllm_rbln.config import RBLNConfig
from vllm_rbln.model_executor.layers.quantization import fp8
from vllm_rbln.model_executor.layers.quantization.fp8 import Fp8MoEMethod

EXPERTS, HIDDEN, INTER, TOKENS, BLOCK = 2, 128, 128, 8, 128


def _method(layer, use_w8a8: bool = False) -> Fp8MoEMethod:
    config = SimpleNamespace(additional_config=RBLNConfig(use_w8a8=use_w8a8))
    with set_current_vllm_config(config):
        return Fp8MoEMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True, weight_block_size=[BLOCK, BLOCK]
            ),
            layer,
        )


def _layer(swiglu_limit, activation="silu"):
    g = torch.Generator().manual_seed(0)

    def fp8(*shape):
        return (torch.randn(*shape, generator=g) * 0.5).to(torch.float8_e4m3fn)

    def scale(*shape):
        return torch.rand(*shape, generator=g) * 0.2 + 0.1

    return SimpleNamespace(
        moe_config=SimpleNamespace(swiglu_limit=swiglu_limit),
        w13_weight=fp8(EXPERTS, 2 * INTER, HIDDEN),
        w2_weight=fp8(EXPERTS, HIDDEN, INTER),
        w13_weight_scale_inv=scale(EXPERTS, 2 * INTER // BLOCK, HIDDEN // BLOCK),
        w2_weight_scale_inv=scale(EXPERTS, HIDDEN // BLOCK, INTER // BLOCK),
        activation=MoEActivation(activation),
        expert_map=None,
        swiglu_alpha=None,
        swiglu_limit=swiglu_limit,
        swiglu_beta=None,
    )


def _reference(layer, x, routing, limit, act=torch.nn.functional.silu, beta=0.0):
    def deq(w, s):
        s = s.repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2)
        return w.float() * s

    w13 = deq(layer.w13_weight, layer.w13_weight_scale_inv)
    w2 = deq(layer.w2_weight, layer.w2_weight_scale_inv)
    out = torch.zeros(TOKENS, HIDDEN)
    for e in range(EXPERTS):
        gate = x.float() @ w13[e, :INTER].T
        up = x.float() @ w13[e, INTER:].T
        if limit:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        out += (act(gate) * (up + beta) @ w2[e].T) * routing[e, :, None]
    return out


@pytest.mark.parametrize("limit", [None, 0.0, 0.25])
def test_apply_clamps_the_swiglu_when_the_layer_has_a_limit(limit):
    layer = _layer(limit)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(TOKENS, HIDDEN, generator=g)
    routing = torch.softmax(torch.randn(EXPERTS, TOKENS, generator=g), dim=0)
    out = _method(layer).apply(layer, x, routing)
    expected = _reference(layer, x, routing, limit)
    torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=1e-3)
    if limit:  # the limit bites: the unclamped result differs
        assert not torch.allclose(out.float(), _reference(layer, x, routing, None))


def test_apply_clamps_a_gelu_gate():
    layer = _layer(0.25, activation="gelu")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(TOKENS, HIDDEN, generator=g)
    routing = torch.softmax(torch.randn(EXPERTS, TOKENS, generator=g), dim=0)
    out = _method(layer).apply(layer, x, routing)
    gelu = torch.nn.functional.gelu
    expected = _reference(layer, x, routing, 0.25, act=gelu)
    torch.testing.assert_close(out.float(), expected, atol=1e-3, rtol=1e-3)
    assert not torch.allclose(out.float(), _reference(layer, x, routing, None, gelu))


def test_w8a8_apply_clamps_the_swiglu():
    layer = _layer(0.25)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(TOKENS, HIDDEN, generator=g)
    routing = torch.softmax(torch.randn(EXPERTS, TOKENS, generator=g), dim=0)
    out = _method(layer, use_w8a8=True).apply(layer, x, routing).float()
    clamped = _reference(layer, x, routing, 0.25)
    unclamped = _reference(layer, x, routing, None)
    # fp8 activations: closer to the clamped reference than to the unclamped one
    assert (out - clamped).norm() < 0.2 * (out - unclamped).norm()


def test_apply_adds_the_beta_on_up():
    """swiglu_beta reaches the op: act(gate.clamp(max=L)) * (up.clamp(+-L) + beta)."""
    layer = _layer(0.25)
    layer.swiglu_beta = 0.5
    g = torch.Generator().manual_seed(1)
    x = torch.randn(TOKENS, HIDDEN, generator=g)
    routing = torch.softmax(torch.randn(EXPERTS, TOKENS, generator=g), dim=0)
    out = _method(layer).apply(layer, x, routing).float()
    expected = _reference(layer, x, routing, 0.25, beta=0.5)
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)
    assert not torch.allclose(out, _reference(layer, x, routing, 0.25))


def test_apply_refuses_an_interleaved_w13():
    layer = _layer(None)
    layer.activation = MoEActivation.SWIGLUOAI
    x = torch.randn(TOKENS, HIDDEN)
    routing = torch.softmax(torch.randn(EXPERTS, TOKENS), dim=0)
    with pytest.raises(NotImplementedError, match="interleaves"):
        _method(layer).apply(layer, x, routing)


def test_apply_runs_a_non_gated_expert():
    """relu2_no_mul (Nemotron-H): w13 and its block scale are up alone, and the
    expert is relu(up)^2."""
    layer = _layer(None, activation="relu2_no_mul")
    layer.w13_weight = layer.w13_weight[:, :INTER]
    layer.w13_weight_scale_inv = layer.w13_weight_scale_inv[:, : INTER // BLOCK]
    g = torch.Generator().manual_seed(1)
    x = torch.randn(TOKENS, HIDDEN, generator=g)
    routing = torch.softmax(torch.randn(EXPERTS, TOKENS, generator=g), dim=0)
    out = _method(layer).apply(layer, x, routing).float()

    def deq(w, s):
        return w.float() * s.repeat_interleave(BLOCK, 1).repeat_interleave(BLOCK, 2)

    up_w = deq(layer.w13_weight, layer.w13_weight_scale_inv)
    w2 = deq(layer.w2_weight, layer.w2_weight_scale_inv)
    expected = torch.zeros(TOKENS, HIDDEN)
    for e in range(EXPERTS):
        up = x @ up_w[e].T
        expected += (torch.relu(up) ** 2 @ w2[e].T) * routing[e, :, None]
    torch.testing.assert_close(out, expected, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("shards", [2, 1])
def test_create_weights_sizes_w13_by_its_shards(monkeypatch, shards):
    """w13 and its block scale hold gate + up, or up alone when non-gated."""
    monkeypatch.setattr(fp8, "get_tensor_model_parallel_world_size", lambda: 1)
    layer = torch.nn.Module()
    layer.moe_config = SimpleNamespace(w13_num_shards=shards)
    _method(layer).create_weights(
        layer, EXPERTS, HIDDEN, INTER, torch.bfloat16, weight_loader=None
    )
    assert layer.w13_weight.shape == (EXPERTS, shards * INTER, HIDDEN)
    assert layer.w13_weight_scale_inv.shape == (
        EXPERTS,
        shards * INTER // BLOCK,
        HIDDEN // BLOCK,
    )


def test_the_rbln_config_gives_moe_layers_the_rbln_method(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.fp8 import (
        Fp8LinearMethod,
    )
    from vllm.model_executor.layers.quantization.fp8 import (
        Fp8MoEMethod as UpstreamFp8MoEMethod,
    )

    from tests.vllm.vllm_config import make_vllm_config

    # Upstream's MoE method picks a CUDA backend when built; only its type is read.
    monkeypatch.setattr(UpstreamFp8MoEMethod, "__init__", lambda self, *a: None)
    experts = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(experts)
    experts.moe_config = SimpleNamespace()
    config = fp8.RBLNFp8Config(
        is_checkpoint_fp8_serialized=True, weight_block_size=[BLOCK, BLOCK]
    )
    with set_current_vllm_config(make_vllm_config()):
        method = config.get_quant_method(experts, "model.layers.0.mlp.experts")
        linear = config.get_quant_method(
            ReplicatedLinear.__new__(ReplicatedLinear), "model.layers.0.o_proj"
        )
    assert type(method) is Fp8MoEMethod
    assert method.quant_config is config
    assert type(linear) is Fp8LinearMethod
