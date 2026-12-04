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
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    SlidingWindowSpec,
)

import vllm_rbln.v1.worker.worker as wm
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_multi_connector import (
    RBLNMultiConnector,
)
from vllm_rbln.v1.kv_cache import RBLNSlidingWindowSpec
from vllm_rbln.v1.worker.kv_transfer_layout import PagedWindowTransferLayout
from vllm_rbln.v1.worker.worker import RBLNWorker


def _inputs(connector="LMCacheMPConnector", pp=1):
    attention = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=4, dtype=torch.float16
    )
    state = MambaSpec(
        block_size=16,
        shapes=((2, 3, 4),),
        dtypes=(torch.float16,),
        mamba_cache_mode="align",
    )
    native = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attention"], attention),
            KVCacheGroupSpec(["state"], state),
        ],
    )
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=connector, kv_connector_extra_config={}
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
    )
    caches = {
        "attention": torch.zeros(4, 2, 1, 1, 16, 4, dtype=torch.float16),
        "state": torch.zeros(4, 2, 3, 4, dtype=torch.float16),
    }
    return config, native, caches


def _worker(config):
    return SimpleNamespace(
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


@pytest.mark.parametrize(
    "connector",
    [
        "RblnNixlConnector",
        "RBLNLMCacheConnectorV1",
        "LMCacheMPConnector",
        "OffloadingConnector",
        "MultiConnector",
    ],
)
def test_recurrent_states_keep_the_native_config(monkeypatch, connector):
    config, native, _ = _inputs(connector)
    config.kv_transfer_config.kv_connector_extra_config = {
        "connectors": [
            {"kv_connector": "LMCacheMPConnector"},
            {"kv_connector": "RblnNixlConnector"},
        ]
    }
    received: list = []
    worker = _worker(config)
    monkeypatch.setattr(
        wm, "ensure_kv_transfer_initialized", lambda _, cfg: received.append(cfg)
    )
    RBLNWorker.initialize_from_config(worker, native)
    assert received[0] is native
    assert worker.model_runner.paged_window_layout is None


def test_completely_empty_stage_is_rejected():
    config, native, _ = _inputs(pp=4)
    for group in native.kv_cache_groups:
        group.layer_names = []
    with pytest.raises(ValueError, match="no transferable caches"):
        PagedWindowTransferLayout(config, native)


def _paged_window_inputs(spec_cls=SlidingWindowSpec, connector="LMCacheMPConnector"):
    config, _, _ = _inputs(connector=connector)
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


def _initialize(monkeypatch, connector, children=()):
    config, native, _ = _paged_window_inputs(connector=connector)
    config.kv_transfer_config.kv_connector_extra_config = {"connectors": children}
    received: list = []
    worker = _worker(config)
    monkeypatch.setattr(
        wm, "ensure_kv_transfer_initialized", lambda _, cfg: received.append(cfg)
    )
    RBLNWorker.initialize_from_config(worker, native)
    return worker, native, received[0]


@pytest.mark.parametrize(
    "connector, children",
    [
        ("LMCacheMPConnector", []),
        ("OffloadingConnector", []),
        (
            "MultiConnector",
            [
                {"kv_connector": "LMCacheMPConnector"},
                {"kv_connector": "OffloadingConnector"},
            ],
        ),
    ],
)
def test_kernel_block_window_reports_whole_blocks_to_a_block_addressed_connector(
    monkeypatch, connector, children
):
    worker, native, received = _initialize(monkeypatch, connector, children)
    assert worker.model_runner.paged_window_layout is not None
    assert received.kv_cache_groups[0] is native.kv_cache_groups[0]
    assert received.kv_cache_groups[1].kv_cache_spec.sliding_window == 16
    assert native.kv_cache_groups[1].kv_cache_spec.sliding_window == 4


@pytest.mark.parametrize(
    "connector", ["RblnNixlPushConnector", "RBLNLMCacheConnectorV1"]
)
def test_kernel_block_connectors_keep_the_window_kernel_blocks(monkeypatch, connector):
    worker, native, received = _initialize(monkeypatch, connector)
    assert received is native
    assert worker.model_runner.paged_window_layout is None


def test_window_kernel_blocks_register_as_their_scheduler_blocks():
    config, native, caches = _paged_window_inputs()
    layout = PagedWindowTransferLayout(config, native)
    registered = layout.register_caches(caches)
    window = caches["window"]
    assert registered["window"].shape == (4, 2, 1, 1, 16, 4)
    assert registered["window"].data_ptr() == window.data_ptr()
    assert torch.equal(registered["window"][1].flatten(), window[4:8].flatten())
    assert registered["attention"] is caches["attention"]
    caches["window"] = window[:6]
    with pytest.raises(ValueError, match="kernel blocks tiling 4 blocks"):
        layout.register_caches(caches)


def test_in_place_window_is_rejected_for_a_block_addressed_connector():
    config, native, _ = _paged_window_inputs(RBLNSlidingWindowSpec)
    with pytest.raises(ValueError, match="shifted in place"):
        PagedWindowTransferLayout(config, native)


@pytest.mark.parametrize(
    "children",
    [
        [
            {"kv_connector": "LMCacheMPConnector"},
            {"kv_connector": "RblnNixlConnector"},
        ],
        [
            {
                "kv_connector": "MultiConnector",
                "kv_connector_extra_config": {
                    "connectors": [{"kv_connector": "LMCacheMPConnector"}]
                },
            },
            {"kv_connector": "RBLNLMCacheConnectorV1"},
        ],
    ],
)
def test_multi_connector_rejects_a_window_its_children_take_differently(children):
    config, native, _ = _paged_window_inputs(connector="MultiConnector")
    config.kv_transfer_config.kv_connector_extra_config = {"connectors": children}
    worker = SimpleNamespace(
        fail_fast=False,
        cache_config=SimpleNamespace(),
        vllm_config=config,
        model_runner=SimpleNamespace(),
    )
    with pytest.raises(ValueError, match="cannot be shared with"):
        RBLNWorker.initialize_from_config(worker, native)


def test_pp_group_gap_passes_when_nothing_is_projected():
    config, native, _ = _inputs(pp=4)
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
    layout = PagedWindowTransferLayout(config, native)
    assert not layout.projects


def test_pp_group_gap_is_rejected_when_the_window_is_projected():
    config, native, _ = _paged_window_inputs()
    config.parallel_config.pipeline_parallel_size = 4
    native.kv_cache_groups[0].layer_names = []
    with pytest.raises(ValueError, match="group 0 before group 1"):
        PagedWindowTransferLayout(config, native)


def test_projected_layout_excludes_scratch_groups():
    config, native, caches = _paged_window_inputs()
    scratch = KVCacheGroupSpec(
        ["scratch"], native.kv_cache_groups[0].kv_cache_spec, enable_kv_transfer=False
    )
    native.kv_cache_groups.append(scratch)
    caches["scratch"] = torch.zeros(4, 2, 1, 1, 16, 4, dtype=torch.float16)
    layout = PagedWindowTransferLayout(config, native)
    assert layout.kv_cache_config.kv_cache_groups[0] is native.kv_cache_groups[0]
    assert layout.kv_cache_config.kv_cache_groups[2].layer_names == []
    assert list(layout.register_caches(caches)) == ["attention", "window"]


def test_final_block_count_precedes_immediate_connector_registration(monkeypatch):
    config, native, caches = _paged_window_inputs()
    layout = PagedWindowTransferLayout(config, native)
    final = {
        "attention": torch.zeros(8, 2, 1, 1, 16, 4, dtype=torch.float16),
        "window": torch.zeros(32, 2, 1, 1, 4, 4, dtype=torch.float16),
    }
    received: list = []
    worker = SimpleNamespace(
        vllm_config=config,
        paged_window_config=layout.kv_cache_config,
        model_runner=SimpleNamespace(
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
    assert received[0]["window"].shape == (8, 2, 1, 1, 16, 4)
    assert received[0]["window"].data_ptr() == final["window"].data_ptr()


class _Child:
    """A connector that records the configuration and caches it is given."""

    def __init__(self, config, role, kv_cache_config):
        self.name = config.kv_transfer_config.kv_connector
        self.kv_cache_config = kv_cache_config
        self.registered = None

    def register_kv_caches(self, kv_caches):
        self.registered = kv_caches


def _rbln_multi(monkeypatch, role, children=None):
    config, native, caches = _paged_window_inputs()
    children = children or [
        {"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both"},
        {"kv_connector": "RblnNixlConnector", "kv_role": "kv_both"},
    ]
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="RBLNMultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": children},
    )
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=True)
    config.kv_events_config = None
    monkeypatch.setattr(KVConnectorFactory, "get_connector_class", lambda _: _Child)
    return RBLNMultiConnector(config, role, native), native, caches


def test_rbln_multi_connector_hands_each_child_the_view_it_addresses(monkeypatch):
    connector, native, caches = _rbln_multi(monkeypatch, KVConnectorRole.WORKER)
    mp, nixl = connector._connectors
    assert (mp.name, nixl.name) == ("LMCacheMPConnector", "RblnNixlConnector")
    assert mp.kv_cache_config is connector.paged_window_config
    assert mp.kv_cache_config.kv_cache_groups[1].kv_cache_spec.sliding_window == 16
    assert nixl.kv_cache_config is native
    connector.register_kv_caches(caches)
    assert mp.registered["window"].shape == (4, 2, 1, 1, 16, 4)
    assert nixl.registered is caches


def test_rbln_multi_connector_scheduler_children_take_the_native_config(
    monkeypatch,
):
    connector, native, _ = _rbln_multi(monkeypatch, KVConnectorRole.SCHEDULER)
    assert connector.paged_window_config is None
    assert all(child.kv_cache_config is native for child in connector._connectors)


def test_rbln_multi_connector_rejects_a_child_that_mixes_both_kinds(monkeypatch):
    nested = {
        "kv_connector": "MultiConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "connectors": [
                {"kv_connector": "LMCacheMPConnector"},
                {"kv_connector": "RblnNixlConnector"},
            ]
        },
    }
    with pytest.raises(ValueError, match="list them as children of their own"):
        _rbln_multi(monkeypatch, KVConnectorRole.WORKER, [nested])


def test_worker_leaves_the_views_to_rbln_multi_connector(monkeypatch):
    connector, native, _ = _rbln_multi(monkeypatch, KVConnectorRole.WORKER)
    received: list = []
    worker = _worker(connector._vllm_config)
    monkeypatch.setattr(
        wm, "ensure_kv_transfer_initialized", lambda _, cfg: received.append(cfg)
    )
    monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: connector)
    RBLNWorker.initialize_from_config(worker, native)
    assert received[0] is native
    assert worker.model_runner.paged_window_layout is None
    assert connector.paged_window_config is not None
    assert worker.paged_window_config is connector.paged_window_config
