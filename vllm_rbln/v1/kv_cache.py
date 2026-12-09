# Copyright 2025 Rebellions Inc. All rights reserved.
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

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import prod
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheTensor,
    MambaSpec,
    SlidingWindowSpec,
    get_mamba_prefill_checkpoint_position,
)
from vllm.v1.request import Request

logger = init_logger(__name__)


def register_kv_cache(
    context: dict[str, Any],
    name: str,
    cache: torch.nn.Module,
) -> None:
    """Register a cache in the static forward context."""
    if name in context:
        raise ValueError(f"Duplicate layer name: {name}")

    context[name] = cache


@dataclass(frozen=True, kw_only=True)
class RBLNDeepseekV4WindowSpec(SlidingWindowSpec):
    num_state_slots: int
    blocks_per_request: int
    prefix_match_unit: int | None = None
    head_size_v: int = 0
    dcp_sharded: bool = False
    max_tp_shards: int | None = 1

    @property
    def max_requests(self) -> int:
        return (self.num_state_slots - 1) // self.blocks_per_request

    def max_memory_usage_bytes(self, vllm_config) -> int:
        return self.blocks_per_request * self.page_size_bytes


@dataclass(frozen=True, kw_only=True)
class RBLNDraftWindowSpec(SlidingWindowSpec):
    """A causal sliding-window draft cache on a bounded pool of its own.

    Aliasing a target of another geometry, its view cuts the target's pages
    over the chiplets differently, and a paged region of its own would hold a
    page for every paged block while its window keeps a few a request. The KV
    cache config builder sets the slot count, after vLLM retains extra tokens.
    """

    num_state_slots: int = 0

    def max_memory_usage_bytes(self, vllm_config) -> int:
        # Nothing from the paged pool, which admission sizes.
        return 0


class RBLNFixedKVCacheTensor(KVCacheTensor):
    """A cache allocation whose capacity does not grow with the attention pool."""


class RBLNBoundedWindowManager(SlidingWindowManager):
    """A sliding window on a pool of its spec's `num_state_slots` blocks."""

    def __init__(self, kv_cache_spec, *, block_pool, **kwargs):
        self.attention_pool = block_pool
        pool = BlockPool(
            num_gpu_blocks=kv_cache_spec.num_state_slots,
            enable_caching=kwargs["enable_caching"],
            hash_block_size=block_pool.hash_block_size,
        )
        super().__init__(kv_cache_spec, block_pool=pool, **kwargs)

    def get_num_blocks_to_allocate(self, *args, **kwargs) -> int:
        needed = super().get_num_blocks_to_allocate(*args, **kwargs)
        if needed > self.block_pool.get_num_free_blocks():
            # Signal this pool's exhaustion through the shared-pool admission check.
            return self.attention_pool.get_num_free_blocks() + 1
        return 0


class RBLNDeepseekV4WindowManager(RBLNBoundedWindowManager):
    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block,
        alignment_tokens,
        dcp_world_size=1,
        pcp_world_size=1,
    ):
        # Window pages are reused whole; only compressed pages need partial CoW.
        alignment_tokens = max(
            alignment_tokens,
            kv_cache_spec.prefix_match_unit or kv_cache_spec.block_size,
        )
        return super().find_longest_cache_hit(
            block_hashes,
            max_length,
            kv_cache_group_ids,
            block_pool,
            kv_cache_spec,
            drop_eagle_block,
            alignment_tokens,
            dcp_world_size,
            pcp_world_size,
        )


class RBLNDeepseekV4CacheCoordinator(HybridKVCacheCoordinator):
    """Use lookahead hashes instead of dropping a whole replay block."""

    def __init__(self, kv_cache_config, *args, num_prefill_lookahead=0, **kwargs):
        # The request hasher hashes this lookahead even with EAGLE block drop
        # off, so the block pool must expect it.
        kwargs["num_hash_lookahead_tokens"] = num_prefill_lookahead
        self.num_hash_lookahead_tokens = num_prefill_lookahead
        # Upstream validates retention against the compressed-page LCM. DSV4
        # can resume at whole-window boundaries inside those pages instead.
        super().__init__(
            replace(kv_cache_config, prefix_cache_retention_interval=0),
            *args,
            num_prefill_lookahead=num_prefill_lookahead,
            **kwargs,
        )
        self.kv_cache_config = kv_cache_config
        self.enable_partial_hash_hits = (
            kwargs.get("allow_partial_hash_hits", True)
            and self.hash_block_size < self.scheduler_block_size
        )
        self.prefix_match_unit = max(
            manager.kv_cache_spec.prefix_match_unit or manager.block_size
            for manager in self.single_type_managers
            if isinstance(manager, RBLNDeepseekV4WindowManager)
        )
        if not self.enable_partial_hash_hits:
            self.prefix_match_unit = self.scheduler_block_size
        retention = kv_cache_config.prefix_cache_retention_interval
        if retention is None or retention < 0 or retention % self.prefix_match_unit:
            raise ValueError(
                f"DeepSeek-V4 prefix_cache_retention_interval ({retention}) must "
                f"be non-negative and a multiple of {self.prefix_match_unit}."
            )
        self.retention_interval = retention
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = self.prefix_match_unit
        self._partial_hit_tokens: dict[str, int] = {}
        self.partial_block_copies: dict[int, tuple[int, int]] = {}

    def get_replay_boundaries(self, request: Request) -> tuple[int, int]:
        return (
            max(0, request.num_prompt_tokens - max(1, self.num_hash_lookahead_tokens))
            // self.prefix_match_unit
            * self.prefix_match_unit,
            request.num_prompt_tokens
            // self.prefix_match_unit
            * self.prefix_match_unit,
        )

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        num_tokens = min(
            num_computed_tokens, len(request.block_hashes) * self.hash_block_size
        )
        previous_full_blocks = {
            manager.kv_cache_group_id: manager.num_cached_block.get(
                request.request_id, 0
            )
            for manager in self.single_type_managers
            if self.retention_interval
            and not isinstance(manager, RBLNDeepseekV4WindowManager)
        }
        # vLLM's replay_boundaries() is a module function that assumes EAGLE
        # block drop; DSV4 replays at lookahead-hashed window boundaries.
        replay_boundaries = self.get_replay_boundaries(request)
        for group_id, manager in enumerate(self.single_type_managers):
            if manager.enable_caching:
                manager.cache_blocks(
                    request,
                    self.get_num_cacheable_tokens(num_tokens, group_id),
                    retention_interval=self.retention_interval,
                    replay_boundaries=replay_boundaries,
                )
        if not self.enable_partial_hash_hits:
            return
        boundaries = sorted(
            {
                boundary // self.prefix_match_unit * self.prefix_match_unit
                for boundary in (
                    *self.get_replay_boundaries(request),
                    request.shared_prefix_boundary,
                )
                if 0 < boundary <= request.num_prompt_tokens
            },
            reverse=True,
        )
        # Append-only compressed pages can serve each retained window boundary.
        # Re-register the aliases after partial-to-full page promotion.
        for manager in self.single_type_managers:
            if isinstance(manager, RBLNDeepseekV4WindowManager):
                continue
            blocks = manager.req_to_blocks[request.request_id]
            retained_boundaries = boundaries
            if self.retention_interval:
                start = (
                    previous_full_blocks[manager.kv_cache_group_id] * manager.block_size
                )
                periodic = range(
                    (start // self.retention_interval + 1) * self.retention_interval,
                    num_tokens + 1,
                    self.retention_interval,
                )
                retained_boundaries = sorted(
                    set(boundaries).union(periodic), reverse=True
                )
            for boundary in retained_boundaries:
                if 0 < boundary <= num_tokens and boundary % manager.block_size:
                    self.block_pool.cache_partial_block(
                        request,
                        blocks[boundary // manager.block_size],
                        boundary,
                        manager.kv_cache_group_id,
                        manager.block_size,
                    )

    def allocate_new_computed_blocks(
        self,
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
        skip_zeroing_group_ids=(),
    ) -> None:
        super().allocate_new_computed_blocks(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
            skip_zeroing_group_ids,
        )
        if any(
            blocks and num_local_computed_tokens % manager.block_size
            for manager, blocks in zip(self.single_type_managers, new_computed_blocks)
            if not isinstance(manager, RBLNDeepseekV4WindowManager)
        ):
            self._partial_hit_tokens[request_id] = num_local_computed_tokens

    def allocate_new_blocks(
        self,
        request_id,
        num_tokens,
        num_tokens_main_model,
        num_encoder_tokens=0,
    ):
        result = super().allocate_new_blocks(
            request_id, num_tokens, num_tokens_main_model, num_encoder_tokens
        )
        if (hit := self._partial_hit_tokens.pop(request_id, None)) is not None:
            for group_id, manager in enumerate(self.single_type_managers):
                if isinstance(manager, RBLNDeepseekV4WindowManager):
                    continue
                if tail := hit % manager.block_size:
                    destination = manager.req_to_blocks[request_id][
                        hit // manager.block_size
                    ]
                    self.partial_block_copies[destination.block_id] = (group_id, tail)
        return result


def window_splits_block(spec: SlidingWindowSpec) -> bool:
    """Whether the window kernel holds each block as several window-sized
    kernel blocks: the window is smaller than the block and divides it."""
    return (
        spec.sliding_window < spec.block_size
        and spec.block_size % spec.sliding_window == 0
    )


@dataclass(frozen=True)
class RBLNBlockAuxSpec:
    """A per-block cache region beside a scheduled KV layer's cache.

    `prefix_cacheable=False` means this region's previous contents do not affect
    the result when a prefix resumes at a block boundary, so it need not be saved
    or restored. The buffer must still be allocated and readable: kernels may read
    it physically (the tail ring with two or more MTP drafts, masked draft rows).
    It is per aux region, not vLLM's group-level `KVCacheSpec.prefix_cacheable`.

    `verify_only=True` means only a spec-decode verify step reads this region, and
    only what an earlier verify on the same engine wrote. A strict KV producer never
    verifies, so it does not allocate the region, and a request's first verify on a
    peer reads none of it, so no KV connector registers it on any role. It does not
    follow from `prefix_cacheable=False`: the tail ring resumes mid-block on a peer.
    """

    owner: str
    block_shape: tuple[int, ...]
    dtype: torch.dtype
    prefix_cacheable: bool = True
    verify_only: bool = False
    # The axis of block_shape a TP rank's share of its owner's heads cuts, each
    # index before it one run of them; None where every rank holds the same bytes.
    head_axis: int | None = None

    @property
    def page_size_bytes(self) -> int:
        return prod(self.block_shape) * get_dtype_size(self.dtype)


@dataclass(frozen=True)
class RBLNSlidingWindowSpec(SlidingWindowSpec):
    def __post_init__(self):
        super().__post_init__()
        # NOTE: The block size here means to be the physical block size. The
        # logical kernel_block_size that the kernel actually uses is equal to
        # sliding_window. The physical block is split into logical blocks.
        assert self.block_size % self.sliding_window == 0

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        return self.page_size_bytes


class RBLNSlidingWindowManager(SingleTypeKVCacheManager):
    """
    The RBLN SWA kernel uses a single block and slides the contents in-place.
    To support this, this manager:
    * Allocates a single block per request.
    * Disables prefix caching. This is technically not needed if we do
      vllm_config.cache_config.enable_prefix_caching = False,
      but we keep it here for clarity.
    """

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        return 0 if self.req_to_blocks[request_id] else 1

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> list[KVCacheBlock]:
        if self.req_to_blocks[request_id]:
            return []
        new_blocks = self.block_pool.get_new_blocks(1)
        self.req_to_blocks[request_id].extend(new_blocks)
        return new_blocks

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        assert not list(new_computed_blocks), (
            "RBLNSlidingWindowManager does not support prefix-cache hits "
            "(find_longest_cache_hit returns empty)"
        )
        assert len(self.req_to_blocks[request_id]) == 0
        self.num_cached_block[request_id] = 0

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
    ) -> None:
        """One block per request, matching `allocate_new_blocks`, which records
        no block for zeroing either.

        Overrides the base `cdiv(num_total_computed_tokens, block_size)`
        formula — that fits upstream SWA's block-table layout but not RBLN's
        single-block in-place ring buffer. The D-side P/D receive path routes
        through here, so without this override D over-allocates and mismatches
        the P-side single block.
        """
        if num_external_computed_tokens <= 0:
            return
        req_blocks = self.req_to_blocks[request_id]
        assert len(req_blocks) == 0
        req_blocks.extend(self.block_pool.get_new_blocks(1))

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec,
        drop_eagle_block,
        alignment_tokens,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        return tuple([] for _ in kv_cache_group_ids), 0

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        pass


#: kv_transfer_params key a producer sets to the token count its extra recurrent
#: state block ends at, so a consumer knows to allocate and cache a block for it.
REMOTE_STATE_BOUNDARY = "remote_state_boundary"

#: kv_transfer_params key a producer sets to its prompt length before upstream
#: truncates the prompt to what the consumer receives.
UNTRUNCATED_PROMPT_LENGTH = "rbln_untruncated_prompt_length"


def prompt_boundary_block(
    num_prompt_tokens: int,
    num_transferred_tokens: int,
    block_size: int,
    drop_eagle_block: bool,
) -> int | None:
    """The block holding the state a repeat of the prompt can hit, when the
    transfer covers it and it is not the transferred tokens' last state.

    A repeat looks up from the whole prompt, while the transfer stops short of
    the tokens the consumer recomputes, so the two lengths differ.
    """
    position = get_mamba_prefill_checkpoint_position(
        num_prompt_tokens, block_size, drop_eagle_block
    )
    if position == 0 or position >= num_transferred_tokens:
        return None
    return position // block_size - 1


@dataclass(frozen=True)
class RBLNMambaSpec(MambaSpec):
    """A recurrent state the RBLN KV connector moves with its block-boundary state.

    A subclass because KVCacheSpecRegistry picks a manager by spec class and upstream
    already registers MambaSpec to MambaManager; it also keeps other Mamba models on
    upstream's manager.
    """


class RBLNMambaManager(MambaManager):
    """Carries the block-boundary state a repeat of a prompt can hit across a
    P/D transfer (`prompt_boundary_block`).

    In align mode a transfer moves only the running state. That serves the
    request, but the consumer holds no state at a block boundary, so a repeat of
    the prompt misses the prefix cache. The producer keeps the boundary block
    until the transfer releases it; the consumer allocates a block for it and
    caches it once received, as if it had computed it.
    """

    def __init__(self, kv_cache_spec: MambaSpec, block_pool, **kwargs) -> None:
        super().__init__(kv_cache_spec, block_pool, **kwargs)
        self._kept_boundary: dict[str, int] = {}
        self._received_boundary: dict[str, int] = {}

    def track_transfer(
        self,
        request: Request,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """Note a request's boundary block before its first allocation."""
        if self.mamba_cache_mode != "align" or not self.enable_caching:
            return
        params = request.kv_transfer_params or {}
        request_id = request.request_id
        if params.get("do_remote_decode"):
            block_idx = prompt_boundary_block(
                params[UNTRUNCATED_PROMPT_LENGTH],
                request.num_prompt_tokens,
                self.block_size,
                self.drop_eagle_checkpoint_block,
            )
            if block_idx is not None:
                self._kept_boundary[request_id] = block_idx
            return
        self._received_boundary.pop(request_id, None)
        boundary = params.get(REMOTE_STATE_BOUNDARY)
        if (
            boundary is None
            or num_external_computed_tokens == 0
            or num_local_computed_tokens >= boundary
        ):
            return
        num_received_tokens = num_local_computed_tokens + num_external_computed_tokens
        block_idx = prompt_boundary_block(
            request.num_prompt_tokens,
            num_received_tokens,
            self.block_size,
            self.drop_eagle_checkpoint_block,
        )
        if block_idx != boundary // self.block_size - 1:
            # The value comes from the peer; the running state alone still
            # serves the request, so a mismatch only costs the cache entry.
            logger.warning(
                "%s: ignoring %s=%d, not a boundary that %d received token(s) "
                "cover and a repeat of the %d-token prompt can hit",
                request_id,
                REMOTE_STATE_BOUNDARY,
                boundary,
                num_received_tokens,
                request.num_prompt_tokens,
            )
            return
        self._received_boundary[request_id] = block_idx

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int],
    ) -> None:
        # At a prefix_match_unit below the block, an EAGLE sibling resumes one
        # unit below the prompt's last unit boundary. Upstream's partial tail
        # skips that position on a block boundary and its EAGLE replay boundary
        # is a whole block lower, so name it here or neither keeps the state.
        unit = self.block_pool.hash_block_size
        if self.drop_eagle_checkpoint_block and unit < self.block_size:
            tail = request.num_prompt_tokens // unit * unit - unit
            if tail > 0 and tail % self.block_size == 0:
                replay_boundaries = (*replay_boundaries, tail)
        super().cache_blocks(
            request,
            num_tokens,
            retention_interval,
            replay_boundaries=replay_boundaries,
        )

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        # Upstream frees every state block behind the running one; hiding the
        # kept block as null for the call is what both its paths skip.
        block_idx = self._kept_boundary.get(request_id)
        blocks = self.req_to_blocks.get(request_id, [])
        kept = None
        if block_idx is not None and block_idx < len(blocks):
            kept = blocks[block_idx]
            blocks[block_idx] = self._null_block
        try:
            super().remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )
        finally:
            if kept is not None:
                blocks[block_idx] = kept

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        num_blocks = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )
        if request_id in self._received_boundary:
            num_blocks += 1
        return num_blocks

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
    ) -> None:
        super().allocate_external_computed_blocks(
            request_id,
            num_local_computed_tokens,
            num_external_computed_tokens,
            record_for_zeroing,
        )
        block_idx = self._received_boundary.pop(request_id, None)
        if block_idx is None:
            return
        blocks = self.req_to_blocks[request_id]
        assert block_idx < len(blocks) - 1 and blocks[block_idx].is_null, (
            f"{request_id}: no null slot {block_idx} before the running state"
        )
        (block,) = self.block_pool.get_new_blocks(1)
        blocks[block_idx] = block
        if self._record_new_block_ids and record_for_zeroing:
            self.new_block_ids.append(block.block_id)
        # The block counted as cached while it was a null placeholder.
        self.num_cached_block[request_id] = min(
            self.num_cached_block.get(request_id, 0), block_idx
        )

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        self._kept_boundary.pop(request_id, None)
        self._received_boundary.pop(request_id, None)
        return super().pop_blocks_for_free(request_id)
