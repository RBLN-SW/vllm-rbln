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

"""Single-type managers for a prefix hit below the block of attention groups.

Upstream keys one boundary below the block, the prompt's last, drops it once
the block fills, and ends a sliding window's hit at a block. These managers key
every unit boundary and end a sliding window's hit at one.
`RBLNHybridKVCacheCoordinator` builds them.
"""

from __future__ import annotations

from collections.abc import Sequence

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, SlidingWindowSpec
from vllm.v1.request import Request


class _KeysEveryUnit(SingleTypeKVCacheManager):
    """Keys every unit boundary of a request's blocks, generated tokens too."""

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        pool = self.block_pool
        unit = pool.hash_block_size
        # A hit below the block is copied before the forward runs, so a key may name
        # only rows a finished step wrote. A count that runs ahead of those, as the
        # one given at scheduling, keys nothing: RBLNScheduler asks again afterwards.
        if num_tokens > request.num_computed_tokens - request.num_in_flight_tokens:
            return
        num_units = min(num_tokens // unit, len(request.block_hashes))
        if num_units <= 0 or not self.kv_cache_spec.prefix_cacheable:
            return
        blocks = self.req_to_blocks[request.request_id]
        cached = pool.cached_block_hash_to_block
        fresh: list[int] = []
        # Downwards to the first boundary this request's block is keyed at already:
        # every boundary below that one went in on an earlier call.
        for index in range(num_units - 1, -1, -1):
            block = blocks[index * unit // self.block_size]
            key = make_block_hash_with_group_id(
                request.block_hashes[index], self.kv_cache_group_id
            )
            if block.is_null or cached.contain(key, block.block_id):
                break
            if cached.get_one_block(key) is None:
                fresh.append(index)
            pool._insert_block_hash(key, block, num_tokens=(index + 1) * unit)
        num_full_blocks = num_units * unit // self.block_size
        if num_full_blocks > self.num_cached_block.get(request.request_id, 0):
            self.num_cached_block[request.request_id] = num_full_blocks
        if not fresh or not pool.enable_kv_cache_events:
            return
        # One event for the units no block held before, each one hashed and keyed as
        # a router that hashes at the unit expects.
        first, end = fresh[-1], fresh[0] + 1
        extra_keys_list = []
        mm_index = 0
        for index in range(first, end):
            extra_keys, mm_index = pool.generate_event_extra_keys(
                request, index * unit, (index + 1) * unit, mm_index
            )
            extra_keys_list.append(extra_keys)
        pool.kv_event_queue.append(
            pool._build_block_stored_event(
                request,
                block_hashes=[
                    maybe_convert_block_hash(block_hash)
                    for block_hash in request.block_hashes[first:end]
                ],
                parent_block_hash=maybe_convert_block_hash(
                    request.block_hashes[first - 1]
                )
                if first
                else None,
                start_token_idx=first * unit,
                end_token_idx=end * unit,
                block_size=unit,
                kv_cache_group_id=self.kv_cache_group_id,
                extra_keys_list=extra_keys_list,
                lookahead_token_ids=[
                    pool.get_lookahead_token_ids(request, (index + 1) * unit)
                    for index in range(first, end)
                ]
                if pool.num_hash_lookahead_tokens
                else None,
            )
        )


class RBLNFullAttentionManager(_KeysEveryUnit, FullAttentionManager):
    pass


class RBLNSlidingWindowManager(_KeysEveryUnit, SlidingWindowManager):
    # The coordinator lets a group that looks up below the block match one unit
    # past a hit for the EAGLE drop, and one block otherwise.
    supports_fine_grained_hash_lookup = True

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        assert isinstance(kv_cache_spec, SlidingWindowSpec)
        unit = alignment_tokens
        block_size = kv_cache_spec.block_size
        units_per_block = block_size // unit
        # The EAGLE drop takes one unit off a match, as full attention's does, and
        # the window is the shorter hit's.
        dropped = unit if drop_eagle_block else 0
        reach = kv_cache_spec.sliding_window - 1 + dropped
        # The longest match whose window is cached whole: the block the match ends
        # in, keyed at the match, and each block below it the window reaches, keyed
        # at its end. The blocks below the window are null, as upstream's.
        for num_units in range(min(max_length // unit, len(block_hashes)), 0, -1):
            matched = num_units * unit
            first = max(matched - reach, 0) // block_size
            window: list[list[KVCacheBlock]] = []
            for index in range(first, cdiv(matched, block_size)):
                end = min((index + 1) * units_per_block, num_units)
                cached = block_pool.get_cached_block(
                    block_hashes[end - 1], kv_cache_group_ids
                )
                if cached is None:
                    break
                window.append(cached)
            else:
                hit_length = matched - dropped
                num_blocks = cdiv(hit_length, block_size)
                return (
                    tuple(
                        (
                            [block_pool.null_block] * first
                            + [blocks[i] for blocks in window]
                        )[:num_blocks]
                        for i in range(len(kv_cache_group_ids))
                    ),
                    hit_length,
                )
        return tuple([] for _ in kv_cache_group_ids), 0
