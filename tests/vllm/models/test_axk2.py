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

"""The RBLN A.X-K2 parts that run on the host, without a checkpoint.

EAGLE3 aux hidden states survive the pipeline split: the stages run
sequentially in one process with stub layers, each stamping its own global
index into the tensor it returns, so the values that reach the last stage are
the layer numbers actually harvested.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import vllm.distributed.parallel_state as parallel_state
from torch import nn
from vllm.config import set_current_vllm_config
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.worker.gpu.spec_decode.eagle import eagle3_utils

import vllm_rbln.models.axk2.model as model_module
from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.model_executor.layers.attention import RBLNMLAAttention

# The suite truncates models via VLLM_RBLN_NUM_HIDDEN_LAYERS, and the patched
# get_pp_indices honors it. These stages are stubs, so the truncation has nothing
# to shrink -- what the split must be is the real 61-layer one.
from vllm_rbln.patches.distributed_utils import (  # noqa: E402
    original_get_pp_indices as get_pp_indices,
)

NUM_LAYERS = 61
HIDDEN = 8
BATCH = 2
# The variants ICR-49 is about run pp8; bands are [0,7) [7,14) [14,22) [22,30)
# [30,38) [38,46) [46,54) [54,61).
PP_SIZE = 8
# What skt/A.X-K2-EAGLE3 asks for in its eagle_config, which for this depth is also
# what get_eagle3_default_aux_hidden_state_layers() returns. 30 is stage 4's
# start_layer, the boundary an off-by-one in the split double-counts or drops.
CHECKPOINT_AUX_LAYERS = (2, 30, 58)
# Every index on a band boundary, so a widened capture range double-counts all
# three at once -- and compiles, and passes a short probe.
BOUNDARY_AUX_LAYERS = (7, 30, 54)
# None on a boundary, and one index in a stage that owns no other.
INTERIOR_AUX_LAYERS = (2, 31, 58)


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

    def forward(self, positions, hidden_states, residual, llama_4_scaling=None):
        return (
            torch.zeros_like(hidden_states),
            torch.full_like(hidden_states, float(self.out_index)),
        )


class _UnownedLayer(torch.nn.Module):
    """Stands in for PPMissingLayer: calling it means the stage band is wrong."""

    def forward(self, *args, **kwargs):
        raise AssertionError("a stage ran a layer outside its own band")


def _build_stage(rank: int, pp_size: int, monkeypatch):
    """Assemble one stage's state with stub layers, real bands.

    The band comes from the real `get_pp_indices`, so a stage that reads outside
    its own band calls an `_UnownedLayer` rather than producing a tensor that still
    happens to fit.
    """
    model = model_module.AXK2Model.__new__(model_module.AXK2Model)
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
    key = model_module.AXK2Model.AUX_HIDDEN_STATE_KEY
    slots = sorted(int(k[len(key) :]) for k in out.tensors if k.startswith(key))
    return [out.tensors[f"{key}{i}"] for i in slots]


def _run_pipeline(pp_size: int, aux_layers: tuple[int, ...], monkeypatch):
    """Drive every stage in order, a middle stage passing on what it received as
    the runner does; return the last output and the layers each stage sent."""
    carried = None
    layers_sent = []
    for rank in range(pp_size):
        model = _build_stage(rank, pp_size, monkeypatch)
        # What AXK2ForCausalLM.set_aux_hidden_state_layers calls.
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


@pytest.mark.parametrize("pp_size", [2, PP_SIZE])
@pytest.mark.parametrize(
    "aux_layers",
    [CHECKPOINT_AUX_LAYERS, BOUNDARY_AUX_LAYERS, INTERIOR_AUX_LAYERS],
)
def test_last_stage_receives_every_aux_layer_in_order(pp_size, aux_layers, monkeypatch):
    out, _ = _run_pipeline(pp_size, aux_layers, monkeypatch)

    _, aux = out
    assert _stamped_layers(aux) == list(aux_layers)


def test_a_boundary_layer_is_captured_once(monkeypatch):
    # 30 is both stage 3's last capture and stage 4's incoming hidden state on the
    # pp8 split. Capturing at both would duplicate it.
    assert get_pp_indices(NUM_LAYERS, 4, PP_SIZE)[0] == 30

    out, layers_sent = _run_pipeline(PP_SIZE, CHECKPOINT_AUX_LAYERS, monkeypatch)

    assert layers_sent == [[2], [2], [2], [2, 30], [2, 30], [2, 30], [2, 30]]
    _, aux = out
    assert len(_stamped_layers(aux)) == len(CHECKPOINT_AUX_LAYERS)


def test_a_stage_owning_no_aux_layer_forwards_what_it_received(monkeypatch):
    # Stages 5 and 6 span [38, 46) and [46, 54) and own none of (2, 31, 58); they
    # must still pass on what stage 4 sent, or the last stage comes up short.
    _, layers_sent = _run_pipeline(PP_SIZE, INTERIOR_AUX_LAYERS, monkeypatch)

    assert layers_sent[6] == layers_sent[5] == layers_sent[4] == [2, 31]


def test_handoff_carries_no_aux_slots_when_eagle3_is_off(monkeypatch):
    model = _build_stage(0, PP_SIZE, monkeypatch)

    out = model.forward(
        input_ids=torch.zeros(BATCH, dtype=torch.long),
        positions=torch.zeros(BATCH, dtype=torch.long),
        intermediate_tensors=None,
    )

    assert set(out.tensors) == {"hidden_states", "residual"}


def test_last_stage_returns_a_bare_tensor_when_eagle3_is_off(monkeypatch):
    carried = None
    for rank in range(PP_SIZE):
        model = _build_stage(rank, PP_SIZE, monkeypatch)
        out = model.forward(
            input_ids=torch.zeros(BATCH, dtype=torch.long),
            positions=torch.zeros(BATCH, dtype=torch.long),
            intermediate_tensors=carried,
        )
        carried = out

    assert isinstance(out, torch.Tensor)


def test_the_setter_lays_out_the_pipeline_slots(monkeypatch):
    # The vendored setter writes the layers alone, which leaves a later stage
    # expecting no aux slot from the ones before it.
    model = model_module.AXK2ForCausalLM.__new__(model_module.AXK2ForCausalLM)
    torch.nn.Module.__init__(model)
    model.model = _build_stage(4, PP_SIZE, monkeypatch)

    model.set_aux_hidden_state_layers(CHECKPOINT_AUX_LAYERS)

    assert model.model._aux_slot_base_cached == 2


def _module(cls: type[nn.Module], **attrs) -> nn.Module:
    module = object.__new__(cls)
    nn.Module.__init__(module)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def test_construction_swaps_in_the_rbln_layers(monkeypatch):
    # A dense layer that owns an indexer, then an MoE layer without one.
    built = []

    def use_rbln_key_cache(indexer, vllm_config):
        built.append(indexer)

    monkeypatch.setattr(model_module, "use_rbln_key_cache", use_rbln_key_cache)
    k2 = model_module._k2
    # The loader builds the model under the model dtype, the vendored key norm
    # included.
    with (
        set_current_vllm_config(make_vllm_config()),
        set_default_torch_dtype(torch.bfloat16),
    ):
        indexer = _module(k2.Indexer, head_dim=128, k_norm=k2.LayerNorm(128))
    layers = [
        _module(
            nn.Module,
            mlp=nn.Identity(),
            self_attn=_module(
                nn.Module,
                indexer=indexer,
                mla_attn=_module(
                    k2.AXK2GatedMultiHeadLatentAttentionWrapper,
                    mla_attn=_module(k2.MLAAttention),
                ),
            ),
        ),
        _module(
            nn.Module,
            mlp=_module(k2.AXK2MoE),
            self_attn=_module(
                nn.Module,
                indexer=None,
                mla_attn=_module(
                    k2.AXK2GatedMultiHeadLatentAttentionWrapper,
                    mla_attn=_module(k2.MLAAttention),
                ),
            ),
        ),
    ]
    model = _module(nn.Module, layers=layers, start_layer=0, end_layer=2)

    with (
        set_current_vllm_config(make_vllm_config()),
        set_default_torch_dtype(torch.bfloat16),
    ):
        model_module.use_rbln_layers(model, vllm_config=None)

    assert type(layers[0].mlp) is nn.Identity
    assert type(layers[1].mlp) is model_module.AXK2MoE
    for layer in layers:
        mla = layer.self_attn.mla_attn
        assert type(mla) is model_module.AXK2GatedMultiHeadLatentAttentionWrapper
        assert type(mla.mla_attn) is RBLNMLAAttention
    assert type(indexer) is model_module.Indexer
    assert built == [indexer]
    # The reference's key norm is fp32; upstream's LayerNorm now takes the
    # model dtype.
    assert indexer.k_norm.weight.dtype == torch.float32
    assert indexer.k_norm.bias.dtype == torch.float32


def test_config_unpickles_where_vllm_rbln_has_not_been_imported(tmp_path):
    # An engine core started under VLLM_WORKER_MULTIPROC_METHOD=spawn unpickles
    # VllmConfig, and with it this config, before the plugin is loaded there, so
    # the class has to name a module a bare interpreter can import.
    from vllm_rbln.models.axk2.config import AXK2Config

    blob = tmp_path / "axk2_config.pkl"
    blob.write_bytes(pickle.dumps(AXK2Config(num_hidden_layers=2)))

    child = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import pickle; pickle.loads(open({str(blob)!r}, 'rb').read())",
        ],
        capture_output=True,
        text=True,
    )

    assert child.returncode == 0, child.stderr


def test_model_loads_where_triton_is_not_installed():
    # The SKT copy defines a CUDA-only Triton kernel at module level. RBLN images
    # need not ship triton, so loading the model must not depend on it.
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['triton'] = None; "
            "import vllm_rbln.models.axk2.model",
        ],
        capture_output=True,
        text=True,
    )

    assert child.returncode == 0, child.stderr


def test_axk2_registers_its_mla_convertor(monkeypatch):
    """MLA-ness is decided at config time from a model_type tuple upstream owns.

    The registration hands vLLM a convertor for "axk2" instead of patching the
    base method, so nothing outside this package has to know the model."""
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
    )

    from vllm_rbln.patches.axk2 import register_axk2
    from vllm_rbln.patches.model_arch_config import KvLoraRankMLAConvertor

    # The registration may already have run in this process, and re-running it
    # has to stay harmless; only the registry writes are undone per test.
    monkeypatch.delitem(_CONFIG_REGISTRY, "axk2", raising=False)
    monkeypatch.delitem(MODEL_ARCH_CONFIG_CONVERTORS, "axk2", raising=False)

    register_axk2()

    convertor_cls = MODEL_ARCH_CONFIG_CONVERTORS["axk2"]
    assert convertor_cls is KvLoraRankMLAConvertor
    config = SimpleNamespace(model_type="axk2", kv_lora_rank=512)
    assert convertor_cls(config, config).is_deepseek_mla()


def test_the_indexer_ropes_the_leading_channels_and_scales_the_head_weights(
    monkeypatch,
):
    n_head, head_dim, rope_dim = 2, 8, 4
    seen: dict[str, torch.Tensor] = {}

    def indexer_topk(indexer, q, k, weights):
        seen.update(q=q, k=k, weights=weights)
        return "topk"

    def rotary_emb(positions, q_pe, k_pe):
        # Marks the channels the rotary embedding was handed.
        return q_pe + 100, k_pe + 200

    monkeypatch.setattr(model_module, "indexer_topk", indexer_topk)
    indexer = _module(
        model_module.Indexer,
        n_head=n_head,
        head_dim=head_dim,
        rope_dim=rope_dim,
        wq_b=lambda qr: (qr, None),
        wk=lambda h: (h[..., :head_dim], None),
        weights_proj=lambda h: (h[..., head_dim:], None),
        k_norm=lambda k: 2 * k,
    )
    hidden = torch.randn(2, 3, head_dim + n_head)
    qr = torch.randn(2, 3, n_head * head_dim)

    assert indexer(hidden, qr, torch.zeros(2, 3), rotary_emb) == "topk"

    q = qr.view(2, 3, n_head, head_dim)
    torch.testing.assert_close(seen["q"][..., :rope_dim], q[..., :rope_dim] + 100)
    torch.testing.assert_close(seen["q"][..., rope_dim:], q[..., rope_dim:])
    k = 2 * hidden[..., :head_dim]
    torch.testing.assert_close(seen["k"][..., :rope_dim], k[..., :rope_dim] + 200)
    torch.testing.assert_close(seen["k"][..., rope_dim:], k[..., rope_dim:])
    torch.testing.assert_close(seen["weights"], hidden[..., head_dim:] * n_head**-0.5)


@pytest.mark.parametrize("fused_gate", [False, True])
def test_a_fused_attention_gate_scales_the_mla_output(fused_gate):
    heads, nope, rope, v_dim, q_lora, kv_lora = 2, 3, 2, 4, 5, 6
    width = nope + rope + (v_dim if fused_gate else 0)
    q_b = torch.randn(2, 3, heads * width)
    attn_out = torch.randn(2, 3, heads * v_dim)
    mla = _module(
        model_module.AXK2GatedMultiHeadLatentAttentionWrapper,
        dsv3_pad=False,
        q_lora_rank=q_lora,
        kv_lora_rank=kv_lora,
        qk_rope_head_dim=rope,
        qk_nope_head_dim=nope,
        qk_head_dim=nope + rope,
        v_head_dim=v_dim,
        num_heads=heads,
        attn_gate_fused=fused_gate,
        fused_qkv_a_proj=lambda h: (h, None),
        q_a_layernorm=lambda x: x,
        kv_a_layernorm=lambda x: x,
        q_b_proj=lambda x: (q_b, None),
        rotary_emb=lambda positions, q_pe, k_pe: (q_pe, k_pe),
        indexer=None,
        mla_attn=lambda q, kv_c, k_pe, topk_indices: attn_out,
        o_proj=lambda x: (x, None),
    )

    out = mla(torch.zeros(2, 3), torch.randn(2, 3, q_lora + kv_lora + rope))

    expected = attn_out
    if fused_gate:
        gate = q_b.view(2, 3, heads, width)[..., nope + rope :].reshape(2, 3, -1)
        expected = attn_out * torch.sigmoid(gate)
    torch.testing.assert_close(out, expected)


def test_a_receiving_stage_reserves_the_aux_slots_of_its_stage_band(monkeypatch):
    # Upstream refuses EAGLE3 over PP, and leaves the receiving placeholder
    # without aux slots, unless the decoder declares it carries them.
    model = _build_stage(4, PP_SIZE, monkeypatch)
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
    key = model_module.AXK2Model.AUX_HIDDEN_STATE_KEY
    assert sorted(placeholder) == [f"{key}0", f"{key}1"]
