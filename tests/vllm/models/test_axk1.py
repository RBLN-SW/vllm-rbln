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

"""The RBLN A.X-K1 parts that run on the host, without a checkpoint: what
construction makes of upstream's model, and where the split MLP's weights go."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.models import AXK1 as upstream

from vllm_rbln.models.axk1.model import (
    AXK1MLP,
    AXK1ForCausalLM,
    AXK1Model,
    AXK1MoE,
)

HIDDEN, INTER = 8, 16


def _module(cls: type[nn.Module], **attrs) -> nn.Module:
    module = object.__new__(cls)
    nn.Module.__init__(module)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _build(monkeypatch, use_mla: bool) -> AXK1ForCausalLM:
    """Construct the RBLN model over upstream's layers as upstream builds them:
    a dense layer, then an MoE layer."""

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        layers = [
            _module(nn.Module, mlp=nn.Identity()),
            _module(nn.Module, mlp=_module(upstream.AXK1MoE)),
        ]
        self.model = _module(
            upstream.AXK1Model, layers=layers, start_layer=0, end_layer=2
        )

    monkeypatch.setattr(upstream.AXK1ForCausalLM, "__init__", upstream_init)
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(use_mla=use_mla))
    return AXK1ForCausalLM(vllm_config=vllm_config)


def test_construction_takes_the_rbln_model_and_moe_block(monkeypatch):
    model = _build(monkeypatch, use_mla=True).model

    assert type(model) is AXK1Model
    assert type(model.layers[0].mlp) is nn.Identity
    assert type(model.layers[1].mlp) is AXK1MoE


def test_a_model_built_without_mla_is_refused(monkeypatch):
    # What a checkpoint whose model type upstream does not list as MLA builds.
    with pytest.raises(NotImplementedError, match="MLA"):
        _build(monkeypatch, use_mla=False)


@pytest.fixture
def mlp(tmp_path):
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    from tests.vllm.vllm_config import make_vllm_config

    vllm_config = make_vllm_config(model="Qwen/Qwen3-30B-A3B", dtype="float32")
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path}/dist",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
        try:
            yield AXK1MLP(HIDDEN, INTER, "silu", prefix="layers.0.mlp")
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _weights() -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "layers.0.mlp.gate_proj.weight": torch.randn(INTER, HIDDEN, generator=g),
        "layers.0.mlp.up_proj.weight": torch.randn(INTER, HIDDEN, generator=g),
        "layers.0.mlp.down_proj.weight": torch.randn(HIDDEN, INTER, generator=g),
        # A routed expert's: no parameter has its name, so upstream maps it.
        "layers.1.mlp.experts.0.gate_proj.weight": torch.randn(4, generator=g),
    }


def test_gate_and_up_load_under_their_checkpoint_names(mlp, monkeypatch):
    left_to_upstream: list[str] = []

    def upstream_load_weights(self, weights):
        left_to_upstream.extend(name for name, _ in weights)
        return set(left_to_upstream)

    monkeypatch.setattr(upstream.AXK1Model, "load_weights", upstream_load_weights)
    model = _module(AXK1Model, layers=nn.ModuleList([_module(nn.Module, mlp=mlp)]))
    weights = _weights()

    loaded = model.load_weights(weights.items())

    assert torch.equal(mlp.gate_proj.weight, weights["layers.0.mlp.gate_proj.weight"])
    assert torch.equal(mlp.up_proj.weight, weights["layers.0.mlp.up_proj.weight"])
    assert left_to_upstream == [
        "layers.0.mlp.down_proj.weight",
        "layers.1.mlp.experts.0.gate_proj.weight",
    ]
    assert loaded == set(weights)


def test_the_mlp_gates_up_by_silu_of_gate(mlp):
    weights = _weights()
    for name in ("gate_proj", "up_proj", "down_proj"):
        getattr(mlp, name).weight.data = weights[f"layers.0.mlp.{name}.weight"]
    x = torch.randn(2, 3, HIDDEN, generator=torch.Generator().manual_seed(1))

    with torch.inference_mode():
        out = mlp(x)

    gate, up, down = (
        weights[f"layers.0.mlp.{name}.weight"]
        for name in ("gate_proj", "up_proj", "down_proj")
    )
    expected = (F.silu(x @ gate.T) * (x @ up.T)) @ down.T
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
