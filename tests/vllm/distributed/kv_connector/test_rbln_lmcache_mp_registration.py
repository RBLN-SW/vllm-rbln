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

from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
)

from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec

STATE = MambaSpec(
    block_size=16,
    shapes=((2, 4),),
    dtypes=(torch.float32,),
    mamba_cache_mode="align",
)


def _connector(config, monkeypatch, defer=False):
    """An RBLN connector whose LMCache adapter records instead of sending."""
    connector_module = pytest.importorskip(
        "vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_lmcache_mp_connector",
        exc_type=ImportError,
    )
    parent = pytest.importorskip("lmcache.integration.vllm.lmcache_mp_connector")
    from lmcache.integration.vllm.vllm_multi_process_adapter import (
        LMCacheMPWorkerAdapter,
    )

    # vllm_rbln adds on_kv_cache_ready to vLLM's connector base, so only a
    # definition on LMCache's own class means it can defer registration.
    if defer and "on_kv_cache_ready" not in vars(parent.LMCacheMPConnector):
        pytest.skip("This LMCache version registers KV caches immediately")
    connector = object.__new__(connector_module.RBLNLMCacheMPConnector)
    connector._engine_kv_cache_config = config
    connector._vllm_config = None
    connector._save_unfull_chunk = False
    connector._dcp_size = connector._kv_tp_size = 1
    connector._defer_kv_registration = defer
    connector._kv_cache_ready = False
    connector.dispatcher = None
    adapter = object.__new__(LMCacheMPWorkerAdapter)
    adapter.lmcache_tokens_per_chunk = 16
    adapter._send_register_kv_caches_request = Mock()
    adapter.start_heartbeat = Mock()
    connector.worker_adapter = adapter
    monkeypatch.setattr(parent, "vllm_layout_hints", lambda _: {"kv_layout": "HND"})
    return connector, adapter


@pytest.mark.parametrize("attention_owner", [False, True], ids=["recurrent", "mla"])
@pytest.mark.parametrize("defer", [False, True], ids=["immediate", "deferred"])
def test_block_aux_registration_preserves_owner_and_storage(
    attention_owner, defer, monkeypatch
):
    other = (
        MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32
        )
        if attention_owner
        else STATE
    )
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["a"], STATE),
            KVCacheGroupSpec(["b"], other),
        ],
    )
    connector, adapter = _connector(config, monkeypatch, defer)
    states = torch.zeros((3, 2, 4), dtype=torch.float32)
    backing = torch.zeros((3, 12), dtype=torch.int16)
    caches = {
        "b": torch.zeros(3, 16, 8) if attention_owner else states.clone(),
        "a": states,
        "aux": backing[:, :7].unsqueeze(-1),
        "scratch": states,
        "verify": states,
    }
    aux = {
        "aux": RBLNBlockAuxSpec("b", (7,), torch.int16),
        "scratch": RBLNBlockAuxSpec("a", (2, 4), torch.float32, prefix_cacheable=False),
    }

    connector.register_block_aux_kv_caches(aux)
    previous = torch.zeros_like(backing)
    connector.register_kv_caches({**caches, "aux": previous[:, :7].unsqueeze(-1)})
    if defer:
        adapter._send_register_kv_caches_request.assert_not_called()
    else:
        adapter._send_register_kv_caches_request.assert_called_once()
    adapter._send_register_kv_caches_request.reset_mock()
    connector.register_kv_caches(caches)
    if defer:
        adapter._send_register_kv_caches_request.assert_not_called()
        connector.on_kv_cache_ready()
        adapter.start_heartbeat.assert_called_once_with()

    views = adapter.kv_caches
    infos = adapter.engine_group_infos
    assert list(views) == ["a", "b", "aux"]
    adapter._send_register_kv_caches_request.assert_called_once_with(views)
    assert config.kv_cache_groups[1].layer_names == ["b"]
    assert [(i.engine_group_id, list(i.layer_indices)) for i in infos] == [
        (0, [0]),
        (1, [1]),
        (1, [2]),
    ]
    assert infos[-1].recurrent_state == (not attention_owner)
    assert infos[-1].tokens_per_block == 16
    views["aux"][1].fill_(-1)
    assert backing[1].tolist() == [-1] * 7 + [0] * 5
    assert backing[0].count_nonzero() == backing[2].count_nonzero() == 0
    assert previous.count_nonzero() == 0


@pytest.mark.parametrize("owners", [("a", "b"), ("b", "a")], ids=["a-first", "b-first"])
def test_aux_tensors_stay_with_their_engine_group(owners, monkeypatch):
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([name], STATE) for name in ("a", "b")],
    )
    connector, adapter = _connector(config, monkeypatch)
    caches = {name: torch.zeros(3, 2, 4) for name in ("a", "b")}
    caches.update({name: torch.zeros(3, 7) for name in ("extra_a", "extra_b")})
    connector.register_block_aux_kv_caches(
        {
            f"extra_{name}": RBLNBlockAuxSpec(name, (7,), torch.float32)
            for name in owners
        }
    )

    connector.register_kv_caches(caches)

    names = list(adapter.kv_caches)
    assert [
        (info.engine_group_id, [names[i] for i in info.layer_indices])
        for info in adapter.engine_group_infos
    ] == [(0, ["a"]), (0, ["extra_a"]), (1, ["b"]), (1, ["extra_b"])]


@pytest.mark.parametrize(
    ("stage_layers", "registers"),
    [((["a"], [], ["c"]), False), ((["a"], ["b"], []), True)],
    ids=["missing-middle-group", "missing-trailing-group"],
)
def test_a_stage_registers_only_a_prefix_of_engine_groups(
    stage_layers, registers, monkeypatch
):
    config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(names, STATE) for names in stage_layers],
    )
    connector, adapter = _connector(config, monkeypatch)
    caches = {name: torch.zeros(3, 2, 4) for names in stage_layers for name in names}

    if registers:
        connector.register_kv_caches(caches)
        adapter._send_register_kv_caches_request.assert_called_once()
    else:
        with pytest.raises(ValueError, match="holds no layer of KV cache group 1"):
            connector.register_kv_caches(caches)
        adapter._send_register_kv_caches_request.assert_not_called()
