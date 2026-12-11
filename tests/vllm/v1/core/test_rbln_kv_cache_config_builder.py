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
from vllm.config import CacheConfig, KVTransferConfig
from vllm.platforms import current_platform
from vllm.v1.engine import core as engine_core
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)

from vllm_rbln.v1.core.kv_cache_config_builder import RBLNKVCacheConfigBuilder


@pytest.fixture
def cache_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="test"),
            max_model_len=64,
            original_max_model_len=64,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, decode_context_parallel_size=1
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        device_config=SimpleNamespace(device_type="rbln"),
        num_prefill_lookahead_tokens=0,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            enable_extensible_kv_cache=False,
            resolved_gpu_memory_utilization=0.9,
        ),
    )


@pytest.mark.parametrize(
    ("connector", "buffer_device", "children", "separate"),
    [
        ("RblnNixlPullConnector", "rbln", [], True),
        ("RblnNixlConnector", "rbln", [], True),
        pytest.param(
            "MultiConnector",
            "cpu",
            [
                {
                    "kv_connector": "MultiConnector",
                    "kv_role": "kv_both",
                    "kv_buffer_device": "cpu",
                    "kv_connector_extra_config": {
                        "connectors": [
                            {"kv_connector": "RblnNixlConnector", "kv_role": "kv_both"},
                        ],
                    },
                },
            ],
            True,
            id="nested-pull-defaults-to-rbln",
        ),
        pytest.param(
            "MultiConnector",
            "rbln",
            [
                {
                    "kv_connector": "RblnNixlPullConnector",
                    "kv_role": "kv_both",
                    "kv_buffer_device": "cpu",
                },
            ],
            False,
            id="explicit-child-cpu-storage",
        ),
    ],
)
def test_rbln_nixl_pull_places_token_sharded_window_and_full_layers_separately(
    cache_config, monkeypatch, connector, buffer_device, children, separate
):
    monkeypatch.setattr(current_platform, "is_cr13", lambda: True)
    cache_config.cache_config = CacheConfig(block_size=4096)
    cache_config.cache_config.kv_cache_layout = "LBHNC"
    cache_config.kv_transfer_config = KVTransferConfig(
        kv_connector=connector,
        kv_buffer_device=buffer_device,
        kv_role="kv_both",
        kv_connector_extra_config={"connectors": children} if children else {},
    )
    dimensions = dict(
        block_size=4096, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    full = FullAttentionSpec(**dimensions)
    sliding = SlidingWindowSpec(**dimensions, sliding_window=128)
    groups = [
        KVCacheGroupSpec(["full.0", "full.1"], full),
        KVCacheGroupSpec(["window.0"], sliding),
    ]
    builder = RBLNKVCacheConfigBuilder()

    config = builder.get_kv_cache_config_from_groups(cache_config, groups, 16)
    extent = 16 * full.page_size_bytes
    assert config.kv_cache_groups == groups
    assert config.num_blocks == 16
    if not separate:
        assert [tensor.offset for tensor in config.kv_cache_tensors] == [0, 0]
        assert builder._get_pool_bytes_per_block(cache_config, groups) is None
        return
    assert [
        (tensor.layers, tensor.offset, tensor.layer_stride)
        for tensor in config.kv_cache_tensors
    ] == [
        (["full.0"], 0, extent),
        (["full.1"], extent, extent),
        (["window.0"], 2 * extent, extent),
    ]
    assert {tensor.size for tensor in config.kv_cache_tensors} == {3 * extent}
    assert builder._get_pool_bytes_per_block(cache_config, groups) == (
        2 * full.page_size_bytes + sliding.page_size_bytes
    )

    cache_config.max_in_flight_tokens = 64
    mixed, full_only = engine_core.get_kv_cache_configs(
        cache_config,
        [{"full.0": full, "window.0": sliding}, {"full.1": full}],
        [2 * full.page_size_bytes * 6, full.page_size_bytes * 8],
        groups,
    )
    assert mixed.num_blocks == full_only.num_blocks == 6
    assert [tensor.offset for tensor in mixed.kv_cache_tensors] == [
        0,
        6 * full.page_size_bytes,
    ]
    assert sum(tensor.layer_stride for tensor in mixed.kv_cache_tensors) == (
        6 * (full.page_size_bytes + sliding.page_size_bytes)
    )
    assert [tensor.layers for tensor in full_only.kv_cache_tensors] == [["full.1"]]
    assert full_only.kv_cache_tensors[0].layer_stride == 6 * full.page_size_bytes
