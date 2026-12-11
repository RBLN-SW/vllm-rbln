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

"""The coordinator and block pool for a prefix hit below the block.

`RBLNHybridKVCacheCoordinator` hashes attention groups below their block, with
the managers of `rbln_single_type_kv_cache_manager.py`, and `RBLNBlockPool`
reports the keys one unit at a time. `prefix_match_unit_in_use` holds every
rule on that unit; `patches/prefix_match_unit.py` applies it and says why.
"""

from __future__ import annotations

from collections.abc import Sequence

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    iter_layer_specs,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
from vllm.v1.request import Request

from vllm_rbln.v1.core.rbln_single_type_kv_cache_manager import (
    RBLNFullAttentionManager,
    RBLNSlidingWindowManager,
)
from vllm_rbln.v1.core.utils import has_short_conv_ring


class RBLNBlockPool(BlockPool):
    """A block pool whose KV events name unit hashes, each one once."""

    def _emit_block_removed_events(
        self, block_hashes: list[BlockHashWithGroupId]
    ) -> None:
        # A copy-on-write block repeats its source's keys, and a key is gone
        # only with the last block that held it.
        super()._emit_block_removed_events(
            [
                block_hash
                for block_hash in block_hashes
                if self.cached_block_hash_to_block.get_one_block(block_hash) is None
            ]
        )

    def emit_cached_block_events(
        self,
        request: Request,
        num_cached_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        # Upstream repeats a hit's blocks one hash a block, which is not the
        # unit hashes the RBLN managers report.
        return


class RBLNHybridKVCacheCoordinator(HybridKVCacheCoordinator):
    """The hybrid coordinator for attention groups hashed below their block."""

    _MANAGERS = {
        FullAttentionManager: RBLNFullAttentionManager,
        SlidingWindowManager: RBLNSlidingWindowManager,
    }

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        num_prefill_lookahead: int = 0,
        allow_partial_hash_hits: bool = True,
    ) -> None:
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            num_prefill_lookahead=num_prefill_lookahead,
            allow_partial_hash_hits=allow_partial_hash_hits,
        )
        # Upstream builds the pool and the managers inline, with no class to
        # pass, so they are built again here as upstream builds them.
        self.block_pool = RBLNBlockPool(
            num_gpu_blocks=kv_cache_config.num_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        built: tuple[SingleTypeKVCacheManager, ...] = self.single_type_managers  # type: ignore[has-type]
        self.single_type_managers = tuple(
            self._MANAGERS[type(manager)](
                kv_cache_spec=manager.kv_cache_spec,
                block_pool=self.block_pool,
                enable_caching=enable_caching,
                kv_cache_group_id=manager.kv_cache_group_id,
                scheduler_block_size=scheduler_block_size,
                dcp_world_size=dcp_world_size,
                pcp_world_size=pcp_world_size,
                needs_kv_cache_zeroing=kv_cache_config.needs_kv_cache_zeroing,
                max_admission_blocks_per_request=(
                    manager.max_admission_blocks_per_request
                ),
            )
            for manager in built
        )
        # Upstream asks for a Mamba "align" group here.
        self.enable_partial_hash_hits = allow_partial_hash_hits
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = self._cache_hit_alignment_tokens
        self.verify_and_split_kv_cache_groups()


def prefix_match_unit_in_use(
    kv_cache_config: KVCacheConfig, vllm_config: VllmConfig
) -> int | None:
    """The unit attention KV cache groups hit at below their block, or None
    where upstream's own rule stands.

    Every rule on that unit is here. `--prefix-match-unit` is honored or refused
    with a ValueError. Left unset it is the longest prefill chunk the block
    holds, and None wherever that does not fit, since a run that never asked
    for a hit below the block should not fail over one.
    """
    cache_config = vllm_config.cache_config
    groups = kv_cache_config.kv_cache_groups
    wanted = cache_config.prefix_match_unit
    block_size = cache_config.block_size
    if (
        not groups
        or not cache_config.enable_prefix_caching
        or vllm_config.parallel_config.decode_context_parallel_size > 1
        or (wanted is not None and wanted >= block_size)
    ):
        return None
    # A unit has to divide the block of every group, which upstream checks for
    # the one it is given.
    block_sizes = [group.kv_cache_spec.block_size for group in groups]
    if wanted is not None and any(size % wanted for size in block_sizes):
        return None
    # A worker's group of layers of several page sizes resolves as its layers do.
    managers = [
        KVCacheSpecRegistry.get_manager_class(
            next(iter(iter_layer_specs(group.kv_cache_spec))), group.role
        )
        for group in groups
    ]
    if len(groups) == 1:
        assert managers[0] is not None
        if not managers[0].supports_fine_grained_hash_lookup:
            return None
    elif not attention_groups(groups, managers):
        return None
    if has_short_conv_ring(vllm_config.model_config):
        if wanted is None:
            return None
        raise ValueError(
            f"prefix_match_unit={wanted} resumes a prefix inside a KV block, but "
            "Inkling keeps one short-convolution ring a block, from the last "
            "step that ended in it."
        )
    chunks = vllm_config.additional_config.prefill_chunk_size
    unit = wanted
    if unit is None:
        held = [
            c
            for c in chunks
            if c < block_size and not any(size % c for size in block_sizes)
        ]
        if not held:
            return None
        unit = max(held)
    longest = max(chunks)
    # Checked last: a unit on the chunk never asks for the device, so a
    # compile-only worker with no NPU still starts.
    if unit % longest and not current_platform.is_cr13():
        if wanted is None:
            return None
        raise ValueError(
            f"prefix_match_unit={unit} off a multiple of prefill_chunk_size="
            f"{longest} makes a prefill chunk span two blocks, which needs the "
            "multi-block store that only REBEL CR13 carries; this is "
            f"{current_platform.get_device_name()}."
        )
    return unit


def attention_groups(
    groups: Sequence[KVCacheGroupSpec],
    managers: Sequence[type[SingleTypeKVCacheManager] | None],
) -> bool:
    """Whether every group is full attention or a sliding window: the groups
    RBLNHybridKVCacheCoordinator serves."""
    return all(
        manager in (FullAttentionManager, SlidingWindowManager) for manager in managers
    ) and all(group.kv_cache_spec.prefix_cacheable for group in groups)
