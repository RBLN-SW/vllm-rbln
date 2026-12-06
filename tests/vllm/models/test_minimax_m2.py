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

"""EAGLE3 aux hidden states survive the pipeline split.

The stages run sequentially in one process with stub layers, so this needs no
checkpoint and no device. Each stub layer stamps its own global index into the
tensor it returns, which is what makes a stage-local index visible: the values
that reach the last stage are the layer numbers actually harvested.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import vllm.distributed.parallel_state as parallel_state
from vllm.v1.worker.gpu.spec_decode.eagle import eagle3_utils

import vllm_rbln.models.minimax_m2.model as model_module
from vllm_rbln.models.minimax_m2.model import MiniMaxM2Model

# The suite truncates models via VLLM_RBLN_NUM_HIDDEN_LAYERS, and the patched
# get_pp_indices honors it. These stages are stubs, so the truncation has nothing
# to shrink -- what the split must be is the real 62-layer one.
from vllm_rbln.patches.distributed_utils import (  # noqa: E402
    original_get_pp_indices as get_pp_indices,
)

NUM_LAYERS = 62
HIDDEN = 8
BATCH = 2
# What get_eagle3_default_aux_hidden_state_layers() returns for this depth. 31 is a
# stage boundary of the PP4 split, which is the case that can double-count.
AUX_LAYERS = (2, NUM_LAYERS // 2, NUM_LAYERS - 3)
# What MiniMax-M2.5-Eagle3 asks for in its eagle_config, one off the default. It
# lands one index in each of stages 0, 1 and 3, so the carry has to work for a set
# the model did not pick itself.
CHECKPOINT_AUX_LAYERS = (1, 30, 58)
# Every index sits exactly on a PP4 band boundary ([0,15) [15,31) [31,47) [47,62)).
# A boundary index is both one stage's last capture and the next stage's incoming
# hidden state, so an off-by-one in the split double-counts all three at once --
# and compiles, and passes a short probe, and only shows up as wrong output.
BOUNDARY_AUX_LAYERS = (15, 31, 47)


class _Group:
    def __init__(self, rank: int, size: int) -> None:
        self.rank_in_group = rank
        self.world_size = size

    @property
    def is_first_rank(self) -> bool:
        return self.rank_in_group == 0

    @property
    def is_last_rank(self) -> bool:
        return self.rank_in_group == self.world_size - 1


class _StampingLayer(torch.nn.Module):
    """Return a (hidden, residual) pair whose sum is this layer's output index.

    `forward` records `hidden_states + residual`, so making the two sum to
    `global_idx + 1` lets a caller read back which layer a captured tensor came
    from.
    """

    def __init__(self, global_idx: int) -> None:
        super().__init__()
        self.out_index = global_idx + 1

    def forward(self, positions, hidden_states, residual):
        return (
            torch.zeros_like(hidden_states),
            torch.full_like(hidden_states, float(self.out_index)),
        )


class _UnownedLayer(torch.nn.Module):
    """Stands in for PPMissingLayer: calling it means the stage band is wrong."""

    def forward(self, *args, **kwargs):
        raise AssertionError("a stage ran a layer outside its own band")


def _build_stage(rank: int, pp_size: int, monkeypatch) -> MiniMaxM2Model:
    """Assemble one stage's state with stub layers, real bands.

    The band comes from the real `get_pp_indices`, so a stage that reads outside
    its own band calls an `_UnownedLayer` rather than producing a tensor that still
    happens to fit.
    """
    model = MiniMaxM2Model.__new__(MiniMaxM2Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=HIDDEN, num_hidden_layers=NUM_LAYERS)
    start, end = get_pp_indices(NUM_LAYERS, rank, pp_size)
    model.start_layer, model.end_layer = start, end
    model.layers = torch.nn.ModuleList(
        [
            _StampingLayer(i) if start <= i < end else _UnownedLayer()
            for i in range(NUM_LAYERS)
        ]
    )
    model.embed_input_ids = lambda input_ids: torch.zeros(BATCH, HIDDEN)
    model.norm = lambda hidden, residual: (
        hidden if residual is None else hidden + residual,
        None,
    )
    model.aux_hidden_state_layers = ()

    # The forward reads the group directly; upstream's slot helpers read the
    # parallel state's.
    group = _Group(rank, pp_size)
    monkeypatch.setattr(model_module, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: True)
    return model


def _stamped_layers(aux: list[torch.Tensor]) -> list[int]:
    """Which layer each captured aux tensor came from."""
    return [int(t.flatten()[0].item()) for t in aux]


def _sent_aux(out) -> list[torch.Tensor]:
    """A stage's aux tensors, in slot order."""
    key = MiniMaxM2Model.AUX_HIDDEN_STATE_KEY
    slots = sorted(int(k[len(key) :]) for k in out.tensors if k.startswith(key))
    return [out.tensors[f"{key}{i}"] for i in slots]


def _run_pipeline(pp_size: int, aux_layers: tuple[int, ...], monkeypatch):
    """Drive every stage in order, a middle stage passing on what it received as
    the runner does; return the last output and the layers each stage sent."""
    carried = None
    layers_sent = []
    for rank in range(pp_size):
        model = _build_stage(rank, pp_size, monkeypatch)
        model._set_aux_hidden_state_layers(aux_layers)
        out = model.forward(
            input_ids=torch.zeros(BATCH, dtype=torch.long),
            positions=torch.zeros(BATCH, dtype=torch.long),
            intermediate_tensors=carried,
        )
        if rank < pp_size - 1:
            if carried is not None:
                outer = SimpleNamespace(model=model)
                for key in eagle3_utils.aux_hidden_state_relay_keys(outer):
                    out[key] = carried[key]
            layers_sent.append(_stamped_layers(_sent_aux(out)))
            carried = out
    return out, layers_sent


@pytest.mark.parametrize("pp_size", [2, 4])
@pytest.mark.parametrize(
    "aux_layers", [AUX_LAYERS, CHECKPOINT_AUX_LAYERS, BOUNDARY_AUX_LAYERS]
)
def test_last_stage_receives_every_aux_layer_in_order(pp_size, aux_layers, monkeypatch):
    out, _ = _run_pipeline(pp_size, aux_layers, monkeypatch)

    _, aux = out
    assert _stamped_layers(aux) == list(aux_layers)


def test_one_stage_captures_as_upstream_does(monkeypatch):
    # With one stage the forward is upstream's: the embedding output is layer 0.
    out, _ = _run_pipeline(1, (0, 2, 59), monkeypatch)

    _, aux = out
    assert _stamped_layers(aux) == [0, 2, 59]


def test_a_boundary_layer_is_captured_once(monkeypatch):
    # Layer 31 of the 62-layer PP4 split ([15, 16, 16, 15]) is both stage 1's
    # last capture and stage 2's incoming hidden state. Capturing at both would
    # duplicate it.
    assert get_pp_indices(NUM_LAYERS, 2, 4)[0] == 31

    out, layers_sent = _run_pipeline(4, AUX_LAYERS, monkeypatch)

    assert layers_sent == [[2], [2, 31], [2, 31]]
    _, aux = out
    assert len(_stamped_layers(aux)) == len(AUX_LAYERS)


def test_a_stage_owning_no_aux_layer_forwards_the_slots(monkeypatch):
    # Stage 2 spans [31, 47) and owns none of (1, 30, 58); it must still pass what
    # stage 1 sent, or the last stage comes up short.
    _, layers_sent = _run_pipeline(4, CHECKPOINT_AUX_LAYERS, monkeypatch)

    assert layers_sent[2] == layers_sent[1] == [1, 30]


def test_handoff_carries_no_aux_slots_when_eagle3_is_off(monkeypatch):
    model = _build_stage(0, 4, monkeypatch)

    out = model.forward(
        input_ids=torch.zeros(BATCH, dtype=torch.long),
        positions=torch.zeros(BATCH, dtype=torch.long),
        intermediate_tensors=None,
    )

    assert set(out.tensors) == {"hidden_states", "residual"}


def test_last_stage_returns_a_bare_tensor_when_eagle3_is_off(monkeypatch):
    carried = None
    for rank in range(4):
        model = _build_stage(rank, 4, monkeypatch)
        out = model.forward(
            input_ids=torch.zeros(BATCH, dtype=torch.long),
            positions=torch.zeros(BATCH, dtype=torch.long),
            intermediate_tensors=carried,
        )
        carried = out

    assert isinstance(out, torch.Tensor)


def test_a_receiving_stage_reserves_the_aux_slots_of_its_stage_band(monkeypatch):
    # Upstream refuses EAGLE3 over PP, and leaves the receiving placeholder
    # without aux slots, unless the decoder declares it carries them.
    expected = {1: 1, 2: 2, 3: 2}
    for rank, want in expected.items():
        model = _build_stage(rank, 4, monkeypatch)
        model._set_aux_hidden_state_layers(CHECKPOINT_AUX_LAYERS)
        outer = SimpleNamespace(
            model=model,
            make_empty_intermediate_tensors=lambda batch_size, dtype, device: {},
        )

        eagle3_utils.verify_supports_aux_hidden_states_over_pp(outer, "eagle3")
        eagle3_utils.reserve_aux_intermediate_tensor_slots(outer)

        placeholder = outer.make_empty_intermediate_tensors(
            batch_size=BATCH, dtype=torch.float32, device="cpu"
        )
        key = MiniMaxM2Model.AUX_HIDDEN_STATE_KEY
        assert sorted(placeholder) == [f"{key}{i}" for i in range(want)]


def _module(cls, **attrs):
    module = object.__new__(cls)
    torch.nn.Module.__init__(module)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.mark.parametrize("drafter_shares_embed", [False, True])
def test_construction_swaps_in_the_rbln_layers(monkeypatch, drafter_shares_embed):
    from vllm.model_executor.models import minimax_m2 as upstream
    from vllm.model_executor.models.utils import PPMissingLayer

    from vllm_rbln.model_executor.layers.attention import RBLNAttention

    def upstream_init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        layers = [
            _module(
                torch.nn.Module,
                self_attn=_module(
                    upstream.MiniMaxM2Attention, attn=_module(torch.nn.Module)
                ),
                block_sparse_moe=_module(upstream.MiniMaxM2MoE),
            )
            for _ in range(2)
        ]
        # The last stage of a pipeline builds no input embedding.
        self.model = _module(
            upstream.MiniMaxM2Model,
            layers=layers,
            start_layer=0,
            end_layer=2,
            embed_tokens=PPMissingLayer(),
            config=SimpleNamespace(vocab_size=16, hidden_size=HIDDEN),
        )

    monkeypatch.setattr(upstream.MiniMaxM2ForCausalLM, "__init__", upstream_init)
    monkeypatch.setattr(
        model_module,
        "spec_decode_needs_target_embed",
        lambda vllm_config: drafter_shares_embed,
    )
    embedding = torch.nn.Identity()
    monkeypatch.setattr(
        model_module, "VocabParallelEmbedding", lambda *args, **kwargs: embedding
    )
    model = model_module.MiniMaxM2ForCausalLM(
        vllm_config=SimpleNamespace(quant_config=None)
    ).model

    assert type(model) is MiniMaxM2Model
    for layer in model.layers:
        assert type(layer.self_attn) is model_module.MiniMaxM2Attention
        assert type(layer.self_attn.attn) is RBLNAttention
        assert type(layer.block_sparse_moe) is model_module.MiniMaxM2MoE
    assert (model.embed_tokens is embedding) is drafter_shares_embed


def test_the_qk_norm_runs_per_row_over_the_last_dim():
    torch.manual_seed(0)
    q, k = torch.randn(2, 3, 8), torch.randn(2, 3, 4)
    q_norm = SimpleNamespace(tp_world=1, variance_epsilon=1e-6, weight=torch.randn(8))
    k_norm = SimpleNamespace(tp_world=1, variance_epsilon=1e-6, weight=torch.randn(4))

    got_q, got_k = model_module._forward_qk(q_norm, k_norm, q, k)

    def rms_norm(x, norm):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * norm.weight

    torch.testing.assert_close(got_q, rms_norm(q, q_norm))
    torch.testing.assert_close(got_k, rms_norm(k, k_norm))


def test_the_moe_block_routes_on_fp32_and_returns_the_input_dtype():
    seen = {}

    def gate(x):
        seen["gate_dtype"] = x.dtype
        return x.sum(-1, keepdim=True), None

    def experts(hidden_states, router):
        seen["router_logits"] = router(hidden_states)
        return hidden_states.float() * 2

    moe = _module(model_module.MiniMaxM2MoE, tp_size=1, gate=gate, experts=experts)
    hidden = torch.ones(2, 3, 4, dtype=torch.bfloat16)

    out = moe(hidden)

    assert seen["gate_dtype"] == torch.float32
    assert seen["router_logits"].shape == (2, 3, 1)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, hidden * 2)
