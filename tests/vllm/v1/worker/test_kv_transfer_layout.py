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

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)

import vllm_rbln.v1.worker.rbln_model_runner as mr
import vllm_rbln.v1.worker.rbln_worker as wm
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec, RBLNSlidingWindowSpec
from vllm_rbln.v1.worker.kv_transfer_layout import BlockStateTransferLayout
from vllm_rbln.v1.worker.rbln_model_runner import RBLNModelRunner
from vllm_rbln.v1.worker.rbln_worker import RBLNWorker


def _inputs(owner_kind="mamba", connector="LMCacheMPConnector", pp=1):
    attention = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    owner = (
        MambaSpec(
            block_size=16,
            shapes=((2, 3, 4),),
            dtypes=(torch.float16,),
            mamba_cache_mode="align",
        )
        if owner_kind == "mamba"
        else MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16
        )
    )
    native = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attention"], attention),
            KVCacheGroupSpec(["state"], owner),
        ],
    )
    aux = RBLNBlockAuxSpec("state", (3, 4), torch.float16)
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=connector, kv_connector_extra_config={}
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "state.ring": SimpleNamespace(get_aux_cache_spec=lambda _: aux)
            }
        ),
    )
    caches = {
        "attention": torch.zeros(4, 2, 1, 1, 16, 4, dtype=torch.float16),
        "state": torch.zeros(
            (4, 2, 3, 4) if owner_kind == "mamba" else (4, 16, 4),
            dtype=torch.float16,
        ),
        "state.ring": torch.zeros(4, 3, 4, dtype=torch.float16),
    }
    return config, native, aux, caches


@pytest.mark.parametrize("owner_kind", ["mamba", "mla"])
def test_worker_declares_aux_owner_before_stock_connector_init(monkeypatch, owner_kind):
    config, native, _, _ = _inputs(owner_kind)
    received: list = []
    allocated: list = []
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(
            initialize_kv_cache=allocated.append,
            register_kv_caches_with_connector=lambda: None,
        ),
        dynamic_kv=SimpleNamespace(
            shrink_for_compile=lambda cfg: cfg, defers_kv_registration=False
        ),
    )
    monkeypatch.setattr(
        wm, "ensure_kv_transfer_initialized", lambda _, cfg: received.append(cfg)
    )
    RBLNWorker.initialize_from_config(worker, native)
    assert received[0].kv_cache_groups[1].layer_names == ["state", "state.ring"]
    assert received[0].kv_cache_groups[0].layer_names == ["attention"]
    assert allocated == [native]
    assert native.kv_cache_groups[1].layer_names == ["state"]


@pytest.mark.parametrize("owner_kind", ["mamba", "mla"])
def test_registered_state_rows_share_live_kernel_storage(owner_kind):
    config, native, aux, caches = _inputs(owner_kind)
    layout = BlockStateTransferLayout(config, native, {"state.ring": aux})
    caches["unowned"] = torch.ones(4, 1, 3)
    views = layout.register_caches(caches)
    assert list(views) == ["attention", "state", "state.ring"]
    for name in ("state.ring", "state") if owner_kind == "mamba" else ("state.ring",):
        source = caches[name]
        assert views[name].shape == (4, 1, source[0].numel() * source.element_size())
        assert views[name].data_ptr() == source.data_ptr()
        assert views[name].dtype == torch.int8
        source[2].fill_(7)
        views[name][2].fill_(0)
        assert torch.count_nonzero(source[2]).item() == 0
        source[1].fill_(1)
        assert torch.equal(
            views[name][1].flatten(), source[1].view(torch.int8).flatten()
        )
    replacement = {name: cache.clone() for name, cache in caches.items()}
    later = layout.register_caches(replacement)
    assert later["state.ring"].data_ptr() == replacement["state.ring"].data_ptr()
    assert later["state.ring"].data_ptr() != views["state.ring"].data_ptr()
    assert native.kv_cache_groups[1].layer_names == ["state"]


def test_registration_excludes_nonprefix_and_verify_only_regions():
    config, native, aux, caches = _inputs()
    layout = BlockStateTransferLayout(
        config,
        native,
        {
            "state.ring": aux,
            "draft": RBLNBlockAuxSpec("state", (2,), torch.float16, verify_only=True),
            "scratch": RBLNBlockAuxSpec(
                "state", (2,), torch.float16, prefix_cacheable=False
            ),
        },
    )
    assert list(layout.register_caches(caches)) == ["attention", "state", "state.ring"]


@pytest.mark.parametrize(
    "connector", ["RblnNixlConnector", "LMCacheMPConnector", "MultiConnector"]
)
def test_attention_only_deployments_keep_native_config(monkeypatch, connector):
    config, native, _, _ = _inputs("mla", connector)
    config.compilation_config.static_forward_context = {}
    config.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [{"kv_connector": "LMCacheMPConnector"}]
    }
    received: list = []
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(
            initialize_kv_cache=lambda _: None,
            register_kv_caches_with_connector=lambda: None,
        ),
        dynamic_kv=SimpleNamespace(
            shrink_for_compile=lambda cfg: cfg, defers_kv_registration=False
        ),
    )
    monkeypatch.setattr(
        wm, "ensure_kv_transfer_initialized", lambda _, cfg: received.append(cfg)
    )
    RBLNWorker.initialize_from_config(worker, native)
    assert received[0] is native
    assert worker.model_runner.block_state_transfer_layout is None


def test_native_connector_keeps_aux_hook_and_tensor_geometry(monkeypatch):
    config, native, _, _ = _inputs(connector="RblnNixlConnector")
    received: list = []
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(
            initialize_kv_cache=lambda _: None,
            register_kv_caches_with_connector=lambda: None,
        ),
        dynamic_kv=SimpleNamespace(
            shrink_for_compile=lambda cfg: cfg, defers_kv_registration=False
        ),
    )
    monkeypatch.setattr(
        wm, "ensure_kv_transfer_initialized", lambda _, cfg: received.append(cfg)
    )
    RBLNWorker.initialize_from_config(worker, native)
    assert received[0] is native
    assert worker.model_runner.block_state_transfer_layout is None
    assert set(worker.model_runner.block_aux_specs) == {"state.ring"}


def test_standard_registration_uses_current_views_without_an_aux_hook(monkeypatch):
    config, native, aux, caches = _inputs()
    layout = BlockStateTransferLayout(config, native, {"state.ring": aux})
    received: list = []
    connector = SimpleNamespace(
        register_kv_caches=received.append, set_host_xfer_buffer_ops=lambda _: None
    )
    runner = SimpleNamespace(
        cross_layers_kv_cache=None,
        kv_cache_names=list(caches),
        kv_caches=list(caches.values()),
        block_state_transfer_layout=layout,
        _copy_host_device_kv_blocks=lambda *args: None,
    )
    monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: connector)
    RBLNModelRunner.register_kv_caches_with_connector(runner)
    assert list(received[0]) == ["attention", "state", "state.ring"]
    assert received[0]["state.ring"].data_ptr() == caches["state.ring"].data_ptr()


def test_pp_group_gap_and_completely_empty_stage_are_rejected():
    config, native, aux, caches = _inputs(pp=4)
    native.kv_cache_groups[0].layer_names = []
    with pytest.raises(ValueError, match="group 0 before group 1"):
        BlockStateTransferLayout(config, native, {"state.ring": aux})
    native.kv_cache_groups[1].layer_names = []
    with pytest.raises(ValueError, match="no transferable caches"):
        BlockStateTransferLayout(config, native, {})


def test_unchanged_attention_group_keeps_its_spec_and_scratch_is_excluded():
    config, native, aux, caches = _inputs()
    scratch = replace(
        native.kv_cache_groups[1], layer_names=["scratch"], enable_kv_transfer=False
    )
    native.kv_cache_groups.append(scratch)
    layout = BlockStateTransferLayout(config, native, {"state.ring": aux})
    assert layout.kv_cache_config.kv_cache_groups[0] is native.kv_cache_groups[0]
    assert isinstance(
        layout.kv_cache_config.kv_cache_groups[0].kv_cache_spec, FullAttentionSpec
    )
    assert layout.kv_cache_config.kv_cache_groups[2].layer_names == []
    assert list(layout.register_caches(caches)) == ["attention", "state", "state.ring"]


def test_pp_stage_without_local_aux_keeps_group_ordinals():
    config, native, _, caches = _inputs(pp=4)
    native.kv_cache_groups[1].layer_names = []
    layout = BlockStateTransferLayout(config, native, {})
    assert layout.kv_cache_config.kv_cache_groups[0] is native.kv_cache_groups[0]
    assert layout.kv_cache_config.kv_cache_groups[1] is native.kv_cache_groups[1]
    assert list(layout.register_caches(caches)) == ["attention"]


def test_sharded_mla_aux_cannot_claim_replicated_owner_semantics():
    config, native, aux, _ = _inputs("mla")
    with pytest.raises(ValueError, match="replicated transfer semantics"):
        BlockStateTransferLayout(
            config, native, {"state.ring": replace(aux, head_axis=0)}
        )


@pytest.mark.parametrize("mode", ["lmcache_driven", "invalid"])
def test_unsupported_transfer_mode_fails_before_registration(mode):
    config, native, aux, _ = _inputs()
    config.kv_transfer_config.kv_connector_extra_config[
        "lmcache.mp.mp_transfer_mode"
    ] = mode
    with pytest.raises(ValueError, match="engine_driven"):
        BlockStateTransferLayout(config, native, {"state.ring": aux})


def test_an_auxiliary_with_no_local_owner_is_rejected():
    config, native, _, _ = _inputs()
    with pytest.raises(ValueError, match="unknown KV cache owner"):
        BlockStateTransferLayout(
            config, native, {"orphan": RBLNBlockAuxSpec("missing", (3,), torch.float16)}
        )


def test_flat_attention_scale_preserves_standard_registration_view():
    config, native, aux, caches = _inputs("mla")
    caches["attention"] = torch.zeros(4, 16)
    layout = BlockStateTransferLayout(config, native, {"state.ring": aux})
    registered = layout.register_caches(caches)
    assert registered["attention"].shape == (4, 16, 1)
    assert registered["attention"].data_ptr() == caches["attention"].data_ptr()


@pytest.mark.parametrize("invalid", ["dtype", "shape", "stride", "blocks"])
def test_invalid_aux_geometry_is_rejected(invalid):
    config, native, aux, caches = _inputs()
    caches["state.ring"] = {
        "dtype": torch.zeros(4, 3, 4, dtype=torch.float32),
        "shape": torch.zeros(4, 2, 6, dtype=torch.float16),
        "stride": torch.zeros(4, 4, 3, dtype=torch.float16).transpose(1, 2),
        "blocks": torch.zeros(3, 3, 4, dtype=torch.float16),
    }[invalid]
    layout = BlockStateTransferLayout(config, native, {"state.ring": aux})
    with pytest.raises(ValueError, match="expected 4 contiguous blocks"):
        layout.register_caches(caches)


def test_multi_connector_cannot_pass_one_layout_to_mp_and_nixl(monkeypatch):
    config, native, _, _ = _inputs(connector="MultiConnector")
    config.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [
            {"kv_connector": "LMCacheMPConnector"},
            {"kv_connector": "RblnNixlConnector"},
        ]
    }
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="cannot share a MultiConnector"):
        RBLNWorker.initialize_from_config(worker, native)


def test_final_block_count_precedes_immediate_connector_registration(monkeypatch):
    config, native, aux, caches = _inputs()
    layout = BlockStateTransferLayout(config, native, {"state.ring": aux})
    final = {
        name: torch.zeros((8, *cache.shape[1:]), dtype=cache.dtype)
        for name, cache in caches.items()
    }
    received: list = []
    worker = SimpleNamespace(
        vllm_config=config,
        connector_kv_cache_config=layout.kv_cache_config,
        model_runner=SimpleNamespace(
            block_state_transfer_layout=layout,
            register_kv_caches_with_connector=lambda: received.append(
                layout.register_caches(final)
            ),
        ),
        dynamic_kv=SimpleNamespace(
            apply_num_blocks=lambda n: n, defers_kv_registration=True
        ),
    )
    monkeypatch.setattr(wm, "set_current_vllm_config", lambda *a, **k: nullcontext())
    monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: object())
    monkeypatch.setattr(wm, "finalize_kv_cache_registrations", lambda _: None)
    RBLNWorker.apply_dynamic_kv_num_blocks(worker, 8)
    assert layout.kv_cache_config.num_blocks == 8
    assert received[0]["state.ring"].shape == (8, 1, aux.page_size_bytes)
    assert received[0]["state.ring"].data_ptr() == final["state.ring"].data_ptr()


def _paged_window_inputs(spec_cls=SlidingWindowSpec, connector="LMCacheMPConnector"):
    config, _, _, _ = _inputs(connector=connector)
    config.compilation_config.static_forward_context = {}
    window = spec_cls(
        block_size=16,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        sliding_window=4,
    )
    native = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["attention"],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16
                ),
            ),
            KVCacheGroupSpec(["window"], window),
        ],
    )
    caches = {
        "attention": torch.zeros(4, 2, 1, 1, 16, 4, dtype=torch.float16),
        "window": torch.arange(16 * 2 * 4 * 4, dtype=torch.float16).view(
            16, 2, 1, 1, 4, 4
        ),
    }
    return config, native, caches


def test_sub_block_window_reports_whole_blocks_to_the_stock_connector(monkeypatch):
    config, native, _ = _paged_window_inputs()
    received: list = []
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(
            initialize_kv_cache=lambda _: None,
            register_kv_caches_with_connector=lambda: None,
        ),
        dynamic_kv=SimpleNamespace(
            shrink_for_compile=lambda cfg: cfg, defers_kv_registration=False
        ),
    )
    monkeypatch.setattr(
        wm, "ensure_kv_transfer_initialized", lambda _, cfg: received.append(cfg)
    )
    RBLNWorker.initialize_from_config(worker, native)
    assert worker.model_runner.block_state_transfer_layout is not None
    assert received[0].kv_cache_groups[0] is native.kv_cache_groups[0]
    assert received[0].kv_cache_groups[1].kv_cache_spec.sliding_window == 16
    assert native.kv_cache_groups[1].kv_cache_spec.sliding_window == 4


def test_window_kernel_pages_register_as_their_scheduler_blocks():
    config, native, caches = _paged_window_inputs()
    layout = BlockStateTransferLayout(config, native, {})
    registered = layout.register_caches(caches)
    window = caches["window"]
    assert registered["window"].shape == (4, 2, 1, 1, 16, 4)
    assert registered["window"].data_ptr() == window.data_ptr()
    assert torch.equal(registered["window"][1].flatten(), window[4:8].flatten())
    assert registered["attention"] is caches["attention"]
    caches["window"] = window[:6]
    with pytest.raises(ValueError, match="kernel pages tiling 4 blocks"):
        layout.register_caches(caches)


def test_in_place_window_is_rejected_for_the_mp_connector():
    config, native, _ = _paged_window_inputs(RBLNSlidingWindowSpec)
    with pytest.raises(ValueError, match="shifted in place"):
        BlockStateTransferLayout(config, native, {})


def test_multi_connector_rejects_a_window_its_mp_child_cannot_take():
    config, native, _ = _paged_window_inputs(connector="MultiConnector")
    config.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [{"kv_connector": "LMCacheMPConnector"}]
    }
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="cannot share a MultiConnector"):
        RBLNWorker.initialize_from_config(worker, native)


def test_pp_group_gap_passes_when_nothing_is_projected():
    config, native, _, _ = _inputs(pp=4)
    config.compilation_config.static_forward_context = {}
    window = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float16,
        sliding_window=16,
    )
    native = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                [],
                FullAttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16
                ),
            ),
            KVCacheGroupSpec(["window"], window),
        ],
    )
    layout = BlockStateTransferLayout(config, native, {})
    assert not layout.projects


def test_nested_multi_connector_rejects_a_window_its_mp_child_cannot_take():
    config, native, _ = _paged_window_inputs(connector="MultiConnector")
    config.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [
            {
                "kv_connector": "MultiConnector",
                "kv_connector_extra_config": {
                    "connectors": [{"kv_connector": "LMCacheMPConnector"}]
                },
            }
        ]
    }
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="cannot share a MultiConnector"):
        RBLNWorker.initialize_from_config(worker, native)
