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

"""Gemma4 on RBLN: the attention backend choice, the decoder layer's MoE
routing and the per-expert scale folded into the experts at load.

Config objects and stand-in layers only -- no checkpoint, no device.
"""

from types import SimpleNamespace

import pytest
from vllm.model_executor.models.config import MODELS_CONFIG_MAP


class _Layers(list):
    """`model_arch_config` as the hook reads it: indexable per layer."""

    @property
    def total_num_hidden_layers(self) -> int:
        return len(self)


def _vllm_config() -> SimpleNamespace:
    """One sliding (256) and one full (512) layer, Gemma4's head sizes."""
    layers = _Layers([SimpleNamespace(head_size=256), SimpleNamespace(head_size=512)])
    model_config = SimpleNamespace(
        model_arch_config=layers,
        hf_text_config=SimpleNamespace(
            layer_types=["sliding_attention", "full_attention"]
        ),
    )
    return SimpleNamespace(
        model_config=model_config,
        attention_config=SimpleNamespace(backend=None, flash_attn_version=None),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )


@pytest.mark.parametrize(
    "arch", ["Gemma4ForCausalLM", "Gemma4ForConditionalGeneration"]
)
def test_the_backend_is_left_to_the_platform(arch):
    config = _vllm_config()
    MODELS_CONFIG_MAP[arch].verify_and_update_config(config)
    assert config.attention_config.backend is None


def test_the_moe_block_routes_the_runner_on_the_residual():
    import torch

    from vllm_rbln.models.gemma4.model import Gemma4DecoderLayer

    def same(x):
        return x

    seen = {}

    def experts(*, hidden_states, router):
        seen["logits"] = router(hidden_states)
        return hidden_states

    layer = SimpleNamespace(
        input_layernorm=same,
        self_attn=lambda positions, hidden_states: hidden_states,
        post_attention_layernorm=same,
        pre_feedforward_layernorm=same,
        mlp=same,
        enable_moe_block=True,
        post_feedforward_layernorm_1=same,
        pre_feedforward_layernorm_2=lambda x: x * 3,
        router=lambda x: x + 100,
        experts=experts,
        post_feedforward_layernorm_2=same,
        post_feedforward_layernorm=same,
        layer_scalar=torch.ones(1),
    )
    hidden_states = torch.randn(1, 2, 4)

    Gemma4DecoderLayer.forward(layer, torch.arange(2), hidden_states, None)

    # The residual after attention is 2x; the experts' input (6x) is ignored.
    torch.testing.assert_close(seen["logits"], hidden_states * 2 + 100)


@pytest.mark.parametrize("scale_first", [True, False])
def test_each_expert_down_projection_takes_its_per_expert_scale(
    monkeypatch, scale_first
):
    import torch
    from vllm.model_executor.models import gemma4

    from vllm_rbln.models.gemma4 import model as rbln_gemma4

    loaded = {}

    def upstream_load_weights(self, weights):
        loaded.update(weights)
        return set(loaded)

    monkeypatch.setattr(gemma4.Gemma4ForCausalLM, "load_weights", upstream_load_weights)
    monkeypatch.setattr(rbln_gemma4, "split_gate_up_weights", lambda model: set())
    prefix = "model.language_model.layers.0."
    down = torch.ones(2, 3, 4)
    scale = torch.tensor([2.0, 5.0])
    weights = [(prefix + "router.per_expert_scale", scale)]
    weights.insert(0 if not scale_first else 1, (prefix + "experts.down_proj", down))
    weights.append(("model.language_model.norm.weight", torch.ones(3)))

    model = object.__new__(rbln_gemma4.Gemma4ForCausalLM)
    # The top-level language model, the one that folds the scales.
    model.__dict__["prepares_weights"] = True
    rbln_gemma4.Gemma4ForCausalLM.load_weights(model, iter(weights))

    torch.testing.assert_close(loaded[prefix + "experts.down_proj"][0], down[0] * 2)
    torch.testing.assert_close(loaded[prefix + "experts.down_proj"][1], down[1] * 5)
    assert "model.language_model.norm.weight" in loaded
