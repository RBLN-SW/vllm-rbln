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

from vllm.v1.kv_cache_interface import KVCacheGroupSpec

import vllm_rbln.models.nemotron_h.model as nemotron_h

# Nemotron-3.5-Transcribe's language model: M Mamba-2, E MoE, A attention.
TRANSCRIBE = "MEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMAEMEMEMEMAEMEMEMEME"
KINDS = {"M": "mamba", "E": "moe", "A": "attention"}


class _State:
    pass


class _Attention:
    pass


def _groups(pattern: str, monkeypatch, kv_transfer_config=None) -> tuple[list, list]:
    """Upstream's strided groups for `pattern`, and the groups the model
    declares from them."""
    mamba = [f"model.layers.{i}.mixer" for i, k in enumerate(pattern) if k == "M"]
    attn = [f"model.layers.{i}.mixer.attn" for i, k in enumerate(pattern) if k == "A"]
    size = len(attn)
    count = -(-len(mamba) // size)
    upstream = [KVCacheGroupSpec(mamba[i::count], _State()) for i in range(count)]
    upstream.append(KVCacheGroupSpec(attn, _Attention()))
    monkeypatch.setattr(
        nemotron_h,
        "get_kv_cache_groups",
        lambda config, spec: [
            KVCacheGroupSpec(list(g.layer_names), g.kv_cache_spec) for g in upstream
        ],
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layers_block_type=[KINDS[k] for k in pattern]
            )
        ),
        kv_transfer_config=kv_transfer_config,
    )
    return (
        upstream,
        nemotron_h.Nemotron3_5TranscribeForConditionalGeneration.get_kv_cache_groups(
            config, {}
        ),
    )


def _index(name: str) -> int:
    return int(name.split(".")[2])


def test_each_loop_iteration_owns_one_slot_no_other_layer_reads(monkeypatch):
    # Layers 34-51 (from 1) repeat A E M E M E M E M twice; 1-33 cannot loop
    # without a group past upstream's, so they stay outside.
    upstream, groups = _groups(TRANSCRIBE, monkeypatch)

    def iteration(name: str) -> int | None:
        return (_index(name) - 33) // 9 if 33 <= _index(name) < 51 else None

    slots = max(len(g.layer_names) for g in upstream)
    on_slot = [
        {iteration(g.layer_names[j]) for g in groups if j < len(g.layer_names)}
        for j in range(slots)
    ]
    assert on_slot == [{0}, {1}, {None}, {None}, {None}, {None}]
    assert max(len(g.layer_names) for g in groups) == slots
    assert [type(g.kv_cache_spec) for g in groups] == [
        type(g.kv_cache_spec) for g in upstream
    ]
    assert sorted(n for g in groups for n in g.layer_names) == sorted(
        n for g in upstream for n in g.layer_names
    )


def test_each_loop_position_keeps_one_group(monkeypatch):
    _, groups = _groups(TRANSCRIBE, monkeypatch)

    for group in groups:
        first, second = (_index(n) for n in group.layer_names[:2])
        assert second - first == 9


def test_a_pattern_with_no_fitting_repeat_keeps_upstream_s_groups(monkeypatch):
    upstream, groups = _groups("MEAMMEEA", monkeypatch)

    assert [g.layer_names for g in groups] == [g.layer_names for g in upstream]


def test_a_kv_connector_keeps_upstream_s_groups(monkeypatch):
    upstream, groups = _groups(TRANSCRIBE, monkeypatch, kv_transfer_config=object())

    assert [g.layer_names for g in groups] == [g.layer_names for g in upstream]


def test_an_encoder_only_instance_with_no_kv_cache_keeps_no_groups(monkeypatch):
    monkeypatch.setattr(nemotron_h, "get_kv_cache_groups", lambda config, spec: [])
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layers_block_type=[KINDS[k] for k in TRANSCRIBE]
            )
        )
    )

    assert (
        nemotron_h.Nemotron3_5TranscribeForConditionalGeneration.get_kv_cache_groups(
            config, {}
        )
        == []
    )
