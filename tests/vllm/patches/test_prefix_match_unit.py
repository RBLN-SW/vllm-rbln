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

"""The unit one KV cache group hits at below its block, read through the names
``EngineCore`` calls, and every rule on that unit."""

import inspect
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vllm.config import CacheConfig
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
    register_all_kvcache_specs,
)
from vllm.v1.engine import core
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

from tests.vllm.v1.core.utils import (
    full_attention_spec,
    make_kv_cache_config,
    make_request,
    sliding_window_spec,
)
from vllm_rbln.v1.core.rbln_kv_cache_coordinator import (
    RBLNBlockPool,
    RBLNHybridKVCacheCoordinator,
    prefix_match_unit_in_use,
)
from vllm_rbln.v1.core.rbln_single_type_kv_cache_manager import (
    RBLNFullAttentionManager,
    RBLNSlidingWindowManager,
)


def _config(
    unit=None,
    *,
    chunks=(128,),
    enable_prefix_caching=True,
    kv_transfer_config=None,
    speculative_config=None,
):
    return SimpleNamespace(
        cache_config=CacheConfig(
            block_size=1024,
            enable_prefix_caching=enable_prefix_caching,
            prefix_match_unit=unit,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=kv_transfer_config,
        speculative_config=speculative_config,
        attention_config=SimpleNamespace(),
        additional_config=SimpleNamespace(prefill_chunk_size=list(chunks)),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(), hf_config=SimpleNamespace()
        ),
    )


@pytest.fixture
def lone_group():
    register_all_kvcache_specs(None)
    return make_kv_cache_config([full_attention_spec(1024)])


@pytest.fixture
def not_cr13(monkeypatch):
    # The runner's own card would otherwise decide the cases off the chunk.
    monkeypatch.setattr("rebel.get_npu_name", lambda *a, **kw: "RBLN-CR03")


def test_a_lone_group_hashes_and_hits_at_the_unit(lone_group):
    config = _config(128)
    assert core.resolve_kv_cache_block_sizes(lone_group, config) == (1024, 128)
    assert core.resolve_cache_hit_alignment_tokens(lone_group, config, 1024, 128) == 128


def test_a_unit_that_does_not_divide_the_block_stays_refused(lone_group):
    with pytest.raises(ValueError, match="prefix_match_unit"):
        core.resolve_kv_cache_block_sizes(lone_group, _config(100))


def test_the_block_is_the_unit_without_prefix_caching(lone_group):
    config = _config(128, enable_prefix_caching=False)
    assert core.resolve_kv_cache_block_sizes(lone_group, config) == (1024, 1024)


def test_an_unset_unit_is_the_prefill_chunk(lone_group, not_cr13):
    config = _config(chunks=[512])
    assert core.resolve_kv_cache_block_sizes(lone_group, config) == (1024, 512)
    assert core.resolve_cache_hit_alignment_tokens(lone_group, config, 1024, 512) == 512


def test_an_unset_unit_is_the_longest_chunk_the_block_holds(lone_group, cr13):
    assert prefix_match_unit_in_use(lone_group, _config(chunks=[256, 768])) == 256


@pytest.mark.parametrize("chunks", [[256, 768], [1024], [2048]])
def test_an_unset_unit_bows_out_where_it_does_not_fit(lone_group, not_cr13, chunks):
    # Off CR13 a chunk may not span two blocks, and a chunk the size of the
    # block or above leaves nothing below it.
    assert prefix_match_unit_in_use(lone_group, _config(chunks=chunks)) is None


def test_a_unit_off_the_chunk_needs_cr13(lone_group, not_cr13):
    with pytest.raises(ValueError, match="REBEL CR13"):
        prefix_match_unit_in_use(lone_group, _config(128, chunks=[512]))
    assert prefix_match_unit_in_use(lone_group, _config(512, chunks=[256])) == 512


def test_a_unit_below_the_chunk_runs_on_cr13(lone_group, cr13):
    assert prefix_match_unit_in_use(lone_group, _config(128, chunks=[512])) == 128


def test_a_short_conv_ring_takes_whole_blocks(lone_group):
    # Inkling keeps the ring a block, from the last step that ended in it.
    unset, given = _config(chunks=[512]), _config(512, chunks=[512])
    for config in (unset, given):
        config.model_config.hf_text_config.sconv_kernel_size = 4
    assert prefix_match_unit_in_use(lone_group, unset) is None
    with pytest.raises(ValueError, match="short-convolution ring"):
        prefix_match_unit_in_use(lone_group, given)


def test_a_worker_group_of_several_page_sizes_takes_the_unit_of_its_layers():
    # A DSA layer's latent and indexer caches share a group on the worker.
    register_all_kvcache_specs(None)
    layers = {
        "latent": full_attention_spec(1024),
        "indexer": replace(full_attention_spec(1024), head_size=2),
    }
    groups = make_kv_cache_config([UniformTypeKVCacheSpecs.from_specs(layers)])
    assert prefix_match_unit_in_use(groups, _config(chunks=[128])) == 128


@pytest.fixture
def windowed_groups():
    register_all_kvcache_specs(None)
    return make_kv_cache_config(
        [full_attention_spec(1024), sliding_window_spec(1024, 512)]
    )


def test_a_sliding_window_group_hashes_and_hits_at_the_unit(windowed_groups):
    config = _config(chunks=[128])
    assert core.resolve_kv_cache_block_sizes(windowed_groups, config) == (1024, 128)
    assert (
        core.resolve_cache_hit_alignment_tokens(windowed_groups, config, 1024, 128)
        == 128
    )


@pytest.fixture
def groups_of_two_block_sizes():
    register_all_kvcache_specs(None)
    return make_kv_cache_config(
        [full_attention_spec(1024), sliding_window_spec(512, 512)]
    )


def test_groups_of_several_block_sizes_take_a_unit_that_divides_each(
    groups_of_two_block_sizes, cr13
):
    groups = groups_of_two_block_sizes
    config = _config(chunks=[128, 1024])
    assert core.resolve_kv_cache_block_sizes(groups, config) == (1024, 128)
    # A unit the size of the smaller block still splits the larger one.
    assert prefix_match_unit_in_use(groups, _config(chunks=[512])) == 512


def test_attention_groups_left_at_the_block_stay_there_whatever_their_hash(
    groups_of_two_block_sizes,
):
    # A chunk the size of the block leaves the unit unset, and upstream then
    # hashes the two groups at 512, below the full-attention block.
    groups = groups_of_two_block_sizes
    config = _config(chunks=[1024])
    assert core.resolve_kv_cache_block_sizes(groups, config) == (1024, 512)
    assert core.resolve_cache_hit_alignment_tokens(groups, config, 1024, 512) == 1024
    groups.cache_hit_alignment_tokens = 1024
    manager = KVCacheManager(
        groups, max_model_len=4096, scheduler_block_size=1024, hash_block_size=512
    )
    assert not manager.coordinator.enable_partial_hash_hits
    # Upstream's own classes: nothing of the hit below the block reaches them.
    assert type(manager.block_pool) is BlockPool
    assert {type(m) for m in manager.coordinator.single_type_managers} == {
        FullAttentionManager,
        SlidingWindowManager,
    }

    groups.cache_hit_alignment_tokens = 128
    below = KVCacheManager(
        groups, max_model_len=4096, scheduler_block_size=1024, hash_block_size=128
    )
    assert type(below.coordinator) is RBLNHybridKVCacheCoordinator
    assert type(below.block_pool) is RBLNBlockPool
    assert {type(m) for m in below.coordinator.single_type_managers} == {
        RBLNFullAttentionManager,
        RBLNSlidingWindowManager,
    }


def test_the_coordinator_builds_its_pool_and_managers_as_upstream_does(
    groups_of_two_block_sizes,
):
    # RBLNHybridKVCacheCoordinator repeats upstream's constructor calls. An
    # argument upstream adds or starts to pass shows here as a state that differs.
    ours, theirs = (
        [
            (parameter.name, parameter.default)
            for parameter in inspect.signature(cls.__init__).parameters.values()
        ]
        for cls in (RBLNHybridKVCacheCoordinator, HybridKVCacheCoordinator)
    )
    assert ours == theirs
    groups = groups_of_two_block_sizes
    groups.needs_kv_cache_zeroing = True
    collector = object()
    arguments = dict(
        kv_cache_config=groups,
        max_model_len=4096,
        max_in_flight_tokens=2048,
        use_eagle=True,
        enable_caching=True,
        enable_kv_cache_events=True,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=1024,
        hash_block_size=128,
        metrics_collector=collector,
        num_hash_lookahead_tokens=1,
        num_prefill_lookahead=1,
    )
    upstream = HybridKVCacheCoordinator(**arguments)
    rbln = RBLNHybridKVCacheCoordinator(**arguments)

    def state(built):
        return {
            name: value
            for name, value in vars(built).items()
            if value is collector
            or isinstance(value, int | float | str | tuple | type(None))
        }

    assert vars(rbln.block_pool).keys() == vars(upstream.block_pool).keys()
    assert state(rbln.block_pool) == state(upstream.block_pool)
    for ours, theirs in zip(
        rbln.single_type_managers, upstream.single_type_managers, strict=True
    ):
        assert isinstance(ours, type(theirs))
        assert vars(ours).keys() == vars(theirs).keys()
        # The alignment is the one state the coordinator changes on purpose.
        assert state(ours) | {"cache_hit_alignment_tokens": 1024} == state(theirs)


def test_the_eagle_drop_takes_one_unit_off_a_sliding_window_hit():
    register_all_kvcache_specs(None)
    manager = KVCacheManager(
        make_kv_cache_config(
            [full_attention_spec(64), sliding_window_spec(64, 32)], num_blocks=32
        ),
        max_model_len=512,
        scheduler_block_size=64,
        hash_block_size=16,
        use_eagle=True,
    )
    prompt = list(range(100, 300))
    first = make_request("first", prompt, 16)
    assert manager.allocate_slots(first, 200) is not None
    first.num_computed_tokens = 200
    manager.cache_blocks(first, 200)
    window = manager.get_block_ids("first")[1]
    manager.free(first)

    sibling = make_request("sibling", prompt[:150] + [1] * 30, 16)
    blocks, num_computed_tokens, *_ = manager.get_computed_blocks(sibling)
    # The match ends at 144; a unit is dropped, and 128 reads back to 97.
    assert num_computed_tokens == 128
    assert [block.block_id for block in blocks.blocks[1]] == [0, window[1]]
