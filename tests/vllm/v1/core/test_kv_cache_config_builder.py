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
from vllm.config import CacheConfig
from vllm.v1.core import kv_cache_planning as kv_cache_utils
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
)

from vllm_rbln.v1.core.kv_cache_config_builder import RBLNKVCacheConfigBuilder
from vllm_rbln.v1.worker.utils import kv_cache_extents, rescale_kv_cache_config


@pytest.fixture
def hybrid_cache():
    full = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=8, dtype=torch.bfloat16
    )
    indexer = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=4, dtype=torch.bfloat16
    )
    draft = SlidingWindowSpec(
        block_size=8,
        num_kv_heads=4,
        head_size=8,
        dtype=torch.bfloat16,
        sliding_window=8,
    )
    groups = [
        KVCacheGroupSpec([name], spec)
        for name, spec in (
            ("dense", full),
            ("sparse", full),
            ("indexer", indexer),
            ("draft", draft),
        )
    ]
    config = SimpleNamespace(
        cache_config=CacheConfig(),
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(
            max_model_len=32, hf_text_config=SimpleNamespace(model_type="minimax_m3")
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=1,
    )
    config.cache_config.kv_cache_layout = "LBHNC"
    return config, groups


@pytest.mark.parametrize("override", [None, 17])
def test_hybrid_attention_pools_account_for_incompatible_storage(
    hybrid_cache, override
):
    config, groups = hybrid_cache
    config.cache_config.num_gpu_blocks_override = override
    full = groups[0].kv_cache_spec
    page = full.page_size_bytes
    cache = RBLNKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        config, groups, override or 13
    )
    assert cache.num_blocks == (override or 13)
    assert cache.kv_cache_groups is groups
    extents = kv_cache_extents(cache)
    assert extents["dense"] == extents["sparse"]
    assert len(set(extents.values())) == 3
    assert sum(size for _, size in set(extents.values())) == 3 * page * cache.num_blocks
    assert (
        kv_cache_utils._pool_bytes_per_block_from_builder(
            RBLNKVCacheConfigBuilder(), config, groups
        )
        == 3 * page
    )
    assert (
        RBLNKVCacheConfigBuilder()._get_pool_bytes_per_block(config, groups) == 3 * page
    )
    # Two full-attention groups need two blocks each; the indexer needs one,
    # and the window straddles two blocks. All draw from the same block pool.
    assert (
        kv_cache_utils._max_memory_usage_bytes_from_groups(
            RBLNKVCacheConfigBuilder(), config, groups
        )
        == 7 * 3 * page
    )
    rescale_kv_cache_config(cache, 11)
    assert (
        sum(size for _, size in set(kv_cache_extents(cache).values())) == 3 * page * 11
    )


def test_hybrid_storage_pools_follow_rank_capacity_and_admission(hybrid_cache):
    config, groups = hybrid_cache
    config.scheduler_config = SimpleNamespace(disable_hybrid_kv_cache_manager=False)
    config.speculative_config = None
    config.kv_transfer_config = None
    config.num_prefill_lookahead_tokens = 1
    config.model_config.original_max_model_len = 32
    config.parallel_config.tensor_parallel_size = 1
    config.parallel_config.pipeline_parallel_size = 1
    specs = {
        name: group.kv_cache_spec for group in groups for name in group.layer_names
    }
    page = groups[0].kv_cache_spec.page_size_bytes
    caches = kv_cache_utils.get_kv_cache_configs(
        config, [specs, specs], [3 * page * 13, 3 * page * 11], groups
    )
    assert [cache.num_blocks for cache in caches] == [11, 11]
    assert all(
        sum(size for _, size in set(kv_cache_extents(cache).values())) == 3 * page * 11
        for cache in caches
    )
    with pytest.raises(ValueError, match="KV cache"):
        kv_cache_utils.get_kv_cache_configs(config, [specs], [3 * page * 7], groups)


def test_identical_full_and_window_storage_still_shares_a_pool(hybrid_cache):
    config, groups = hybrid_cache
    full = groups[0].kv_cache_spec
    window = SlidingWindowSpec(
        block_size=full.block_size,
        num_kv_heads=full.num_kv_heads,
        head_size=full.head_size,
        dtype=full.dtype,
        sliding_window=16,
        is_draft=True,
    )
    groups = [groups[0], KVCacheGroupSpec(["window"], window)]
    cache = RBLNKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        config, groups, 13
    )
    assert cache.num_blocks == 13
    assert len(set(kv_cache_extents(cache).values())) == 1
    assert isinstance(cache.kv_cache_groups[1].kv_cache_spec, SlidingWindowSpec)


@pytest.mark.parametrize("owned", [("dense",), ("dense", "indexer")])
def test_projected_empty_groups_do_not_allocate_storage(hybrid_cache, owned):
    config, groups = hybrid_cache
    specs = {
        name: group.kv_cache_spec for group in groups for name in group.layer_names
    }
    projected = kv_cache_utils._project_kv_cache_groups_to_worker(
        groups, {name: specs[name] for name in owned}
    )
    budget = len(owned) * specs["dense"].page_size_bytes * 13
    cache = RBLNKVCacheConfigBuilder().get_kv_cache_config_from_groups(
        config, projected, 13
    )
    assert cache.num_blocks == 13
    assert cache.kv_cache_groups is projected
    assert len(cache.kv_cache_groups) == len(groups)
    extents = kv_cache_extents(cache)
    assert set(extents) == set(owned)
    assert sum(size for _, size in set(extents.values())) == budget
