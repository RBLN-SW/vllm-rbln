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

"""Utility helpers for the ``RBLNScheduler`` (``rbln_scheduler.py``).

- Step phase -- ``is_prefill``, ``step_is_prefill``: the two views of a step's
  prefill-or-decode classification. See the section below.
- Decode batch -- ``decode_batch_size``, ``DecodeBatchBudget``: the compiled
  per-PP-stage batch size and the per-step admission budget that holds each PP
  microbatch to ``max_num_seqs // pipeline_parallel_size``.
- Token bookkeeping under spec-decode and PP -- ``should_defer_spec_step``,
  ``num_base_tokens``, ``resolve_propagated_token_write``.
- Encoder cache capacity -- ``mm_prefill_lookahead``,
  ``encoder_cache_capacity``: shared with the model runner, which reserves
  device memory for the rows the scheduler can admit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.platforms import current_platform

from vllm_rbln.model_executor.models.interfaces import (
    supports_rbln_multimodal_embeddings,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request


# is_prefill reads the request's remaining tokens; step_is_prefill reads the
# scheduled non-draft token count shared by all PP ranks. Encoder scheduling
# can truncate an unfinished prompt to one token, so these views can disagree.
# A decode step classification therefore does not imply a completed prompt.


def is_strict_kv_producer(vllm_config: VllmConfig) -> bool:
    """Whether this engine only ever prefills, handing its KV to a peer.

    Not ``KVTransferConfig.is_kv_producer``: upstream counts ``kv_both`` as a
    producer, and that role decodes.
    """
    kv = vllm_config.kv_transfer_config
    return (
        kv is not None and kv.kv_connector is not None and kv.kv_role == "kv_producer"
    )


def mm_prefill_lookahead(vllm_config: VllmConfig) -> int:
    """Prefill lookahead tokens that reach a multimodal drafter, else 0.

    The scheduler sizes its encoder cache from this, and the model runner
    reserves device memory for the same capacity, so both read it here.
    """
    lookahead = vllm_config.num_prefill_lookahead_tokens
    if not lookahead or not vllm_config.model_config.supports_multimodal_inputs:
        return 0
    spec = vllm_config.speculative_config
    assert spec is not None
    draft_cls, _ = get_model_architecture(spec.draft_model_config)
    if not supports_rbln_multimodal_embeddings(draft_cls):
        return 0
    if lookahead != 1:
        raise NotImplementedError(
            "Multimodal drafting requires num_prefill_lookahead_tokens=1; "
            f"got {lookahead}. Multi-module multimodal MTP is not supported."
        )
    return lookahead


def encoder_cache_capacity(
    num_embedding_rows: int, *, mm_prefill_lookahead: int
) -> int:
    """Embedding rows the encoder cache holds once the drafter's lookahead
    is accounted for, from the rows it holds without one.

    One-token lookahead can add a whole encoder item to the baseline demand.
    Each allowance already fits the largest item, so doubling is a
    conservative bound.
    """
    return 2 * num_embedding_rows if mm_prefill_lookahead else num_embedding_rows


def is_prefill(request: Request, *, strict_kv_producer: bool) -> bool:
    # A strict producer compiles no decode graph, so a step with one token left is
    # a prefill too; the prefill graph takes it, padded to prefill_chunk_size.
    if strict_kv_producer:
        return request.num_computed_tokens < request.num_tokens
    return (
        request.num_computed_tokens == 0
        or request.num_computed_tokens < request.num_tokens - 1
    )


def step_is_prefill(
    scheduler_output: SchedulerOutput, *, strict_kv_producer: bool
) -> bool:
    if any(req.num_computed_tokens == 0 for req in scheduler_output.scheduled_new_reqs):
        return True
    if 0 in scheduler_output.scheduled_cached_reqs.num_computed_tokens:
        # Resumed from preemption, recomputing from the start.
        return True
    min_base_tokens = 1 if strict_kv_producer else 2
    return any(
        num_base_tokens(
            scheduler_output.num_scheduled_tokens,
            scheduler_output.scheduled_spec_decode_tokens,
            req_id,
        )
        >= min_base_tokens
        for req_id in scheduler_output.num_scheduled_tokens
    )


def decode_batch_size(max_num_seqs: int, pipeline_parallel_size: int) -> int:
    """Per-PP-stage (compiled) decode batch size — the single source of truth.

    ``max_num_seqs`` is the running-queue cap (as upstream). Under PP the engine
    keeps ``pipeline_parallel_size`` microbatches in flight, so to keep total
    in-flight sequences <= ``max_num_seqs`` the batch RBLN *compiles* per stage
    is ``max_num_seqs // pipeline_parallel_size``. Unlike GPU (dynamic shapes),
    RBLN compiles a fixed shape, so this derived value -- not ``max_num_seqs`` --
    is what the runner buckets to and the scheduler caps at. ``pp_size == 1``
    returns ``max_num_seqs``; callers ensure ``max_num_seqs >= pp`` (validated in
    ``check_and_update_config``).
    """
    return max_num_seqs // pipeline_parallel_size


def should_defer_spec_step(
    num_spec_tokens: int,
    spec_token_ids: list[int],
    num_new_tokens: int,
) -> bool:
    """Whether ``schedule()``'s running loop must defer a spec-decode step under
    sync-scheduling PP because it has no reconciled BASE (anchor) token yet.

    Called with the RAW ``num_new_tokens`` (pre-cap); base is
    ``num_new_tokens - len(spec_token_ids)``. Branch on whether the proposer
    holds drafts:

    - drafts held: ``num_new_tokens`` is draft-inflated, so gate on base itself
      (``base <= 0`` means no fresh anchor to verify against yet).
    - no drafts: ``base == num_new_tokens``, negative only in post-verify
      overshoot; the plain ``== 0`` / no-match cases fall to the caller.

    Returns ``False`` when spec is off (``num_spec_tokens <= 0``); inert for pp=1.
    """
    if num_spec_tokens <= 0:
        return False
    if spec_token_ids:
        return num_new_tokens - len(spec_token_ids) <= 0
    return num_new_tokens < 0


def num_base_tokens(
    num_scheduled_tokens: dict[str, int],
    scheduled_spec_decode_tokens: dict[str, list[int]],
    req_id: str,
) -> int:
    """Number of non-draft (anchor / decode) tokens scheduled for ``req_id`` in
    a step: the total scheduled tokens minus the speculative draft tokens.

    This is the count that advances the request's committed sequence (the base
    decode token plus any catch-up), as opposed to the unverified drafts. It is
    the shared notion of "base" used by the scheduler's non-last-rank token
    propagation and by the runner's token-write / output bookkeeping.
    """
    return num_scheduled_tokens.get(req_id, 0) - len(
        scheduled_spec_decode_tokens.get(req_id, ())
    )


def resolve_propagated_token_write(
    cursor: int,
    num_computed_tokens: int,
    base: int,
    new_token_ids: list[int],
) -> tuple[int, list[int]] | None:
    """Plan the non-last PP rank's write of scheduler-propagated tokens.

    Under sync-scheduling PP the scheduler ships ``new_token_ids`` covering the
    committed-token tail (extended backward by ``num_spec_tokens`` to span a
    prior verify's multi-accept lag). This rank brings its cursor
    (``num_tokens_no_spec``) up to ``committed_tip = num_computed_tokens + base``
    by writing the slice landing at ``[cursor, committed_tip)`` by ABSOLUTE
    position, idempotently overwriting mis-speculated slots. Returns
    ``(committed_tip, tokens)`` to write at ``token_ids_cpu[cursor:committed_tip]``,
    or ``None`` if the cursor already reached it.

    Sync-scheduling only: async under PP would need the
    prev_sampled_token_ids broadcast path instead of this payload, which is why
    the platform refuses that combination.
    """
    committed_tip = num_computed_tokens + base
    if committed_tip <= cursor:
        return None
    span = committed_tip - cursor
    # `cursor`'s token sits at offset `lo` in new_token_ids, which covers
    # all_token_ids[committed_tip - len : committed_tip].
    lo = cursor - (committed_tip - len(new_token_ids))
    # Invariant (sync-scheduling PP): the scheduler extends new_token_ids backward
    # by num_spec_tokens, so the payload always covers [cursor, committed_tip) --
    # a non-last rank never lags num_computed by more than one verify's worth. The
    # assert below fails fast if that breaks, instead of an opaque broadcast error
    # deep in _update_states. (lo + span == len(new_token_ids), so no separate
    # upper bound to check.)
    assert lo >= 0, (
        f"propagated payload ({len(new_token_ids)}) shorter than the write span "
        f"({span}): a non-last PP rank's cursor lags num_computed by more than "
        "num_spec_tokens -- the token-propagation invariant is broken."
    )
    return committed_tip, new_token_ids[lo : lo + span]


class DecodeBatchBudget:
    """Per-step decode-admission budget, shared across ``schedule()``'s running
    and waiting loops. One instance per ``schedule()`` call.

    Two caps:
    - hard: the compiled decode-bucket ceiling (``max_num_seqs // pp``); the
      batch may never exceed it or the runner has no bucket -> crash.
    - soft: ``ceil(demand / pp)``, the PP-balanced spreading target that keeps
      each microbatch small enough to fill the pipeline. It equals ``demand``
      (a no-op) when ``pp == 1``, so non-PP decode is unaffected.
    """

    def __init__(self, hard_cap: int, soft_cap: int) -> None:
        assert hard_cap >= 1 and soft_cap >= 1
        self._hard_cap = hard_cap
        self._soft_cap = soft_cap
        self._count = 0

    @classmethod
    def for_step(
        cls, max_num_seqs: int, pipeline_parallel_size: int, demand: int
    ) -> DecodeBatchBudget:
        """Budget for one step. ``demand`` is running decodes + ready remote-KV
        (invariant under admission -- promoting a ready remote-KV keeps the
        total -- so a step-start snapshot is exact)."""
        hard = decode_batch_size(max_num_seqs, pipeline_parallel_size)
        soft = max(1, -(-demand // pipeline_parallel_size))  # ceil(demand / pp)
        return cls(hard_cap=hard, soft_cap=soft)

    def can_admit(self, *, apply_soft_cap: bool = True) -> bool:
        """True iff one more decode may be admitted this step. The hard cap
        always applies; the soft cap is skipped (``apply_soft_cap=False``) for
        joins outside the demand snapshot (full local prefix match /
        resumed-after-eviction), which then face only the hard cap.
        """
        if self._count >= self._hard_cap:
            return False
        return not (apply_soft_cap and self._count >= self._soft_cap)

    def admit(self, n: int = 1) -> None:
        self._count += n

    def discard(self, n: int = 1) -> None:
        """Un-admit ``n`` decode requests dropped from this step's batch.

        Unlike ``reset()`` (whole batch dropped), removes only requests that left
        while others stay admitted -- the PRIORITY-policy preemption in the
        running loop -- so the next ``can_admit()`` isn't stopped early on a
        stale over-count.
        """
        # A discard without a matching admit would drive the count negative,
        # silently disabling both caps (can_admit only tests >=) -> overschedule.
        assert self._count >= n, (
            f"discard({n}) with count={self._count}: discard without a matching admit"
        )
        self._count -= n

    def reset(self) -> None:
        """Clear the admitted count (decode batch dropped, e.g. by eviction)."""
        self._count = 0

    @property
    def count(self) -> int:
        return self._count


def has_dsa_indexer(model_config) -> bool:
    return hasattr(model_config.hf_text_config, "index_topk") or hasattr(
        model_config.hf_config, "index_topk"
    )


def sub_block_size_in_use(
    *,
    enable_prefix_caching: bool,
    sub_block_cache: bool,
    block_size: int,
    prefill_chunk_sizes: list[int],
    kv_cache_config: KVCacheConfig,
    model_config: ModelConfig,
    cache_dtype: str,
    sub_block_size: int | None = None,
) -> int | None:
    """The sub-block size prefix caching runs at (None takes the longest prefill
    chunk the KV cache holds), or None when the scheduler stays on vLLM's manager.

    Every rule on the sub-block configuration is here. A size the caller asked
    for is honored or refused with a ValueError, never dropped on the way. The
    derived default returns None wherever it does not fit instead, since a run
    that never asked for sub-blocks should not fail over them.
    """
    # Imported here: the manager pulls in vllm.distributed.kv_events (numba).
    from vllm_rbln.v1.core.rbln_kv_cache_manager import RBLNKVCacheManager

    # RBLNConfig's `gt=0` already refused anything but a size or None.
    wanted = sub_block_size
    if not (sub_block_cache and enable_prefix_caching):
        if wanted:
            off = (
                "enable_sub_block_cache"
                if not sub_block_cache
                else "enable_prefix_caching"
            )
            raise ValueError(
                f"sub_block_size={wanted} asks for sub-block prefix caching and "
                f"{off}=False turns it off."
            )
        return None

    prefill_chunk_size = max(prefill_chunk_sizes)
    sub_block_size = wanted or prefill_chunk_size
    if not wanted:
        held = [
            c
            for c in prefill_chunk_sizes
            if RBLNKVCacheManager.can_use_sub_block_caching(kv_cache_config, c)
        ]
        sub_block_size = max(held or [prefill_chunk_size])
    eligible = RBLNKVCacheManager.can_use_sub_block_caching(
        kv_cache_config, sub_block_size
    )
    # A chunk may run past a block; the unit a hit is counted in may not.
    fits = min(block_size, prefill_chunk_size) >= sub_block_size
    if not wanted:
        if not (eligible and fits):
            return None
    elif not fits:
        raise ValueError(
            "sub-block prefix caching needs sub_block_size at most block_size "
            f"and prefill_chunk_size, got {sub_block_size} with block_size="
            f"{block_size}, prefill_chunk_size={prefill_chunk_size}."
        )
    elif not eligible:
        raise ValueError(
            f"sub_block_size={sub_block_size} is not one this KV cache can hold: "
            "every group needs a spec that stores per-token KV in place (not the "
            "shift-kernel sliding window), and a block_size "
            f"larger than {sub_block_size} and a multiple of it; without device "
            "tensors, no sliding-window group may hold a window smaller than "
            "its block that divides it."
        )
    # Left until last: the equal case never asks, so a compile-only worker with
    # no NPU to name still starts on the default setting.
    if sub_block_size != prefill_chunk_size and not current_platform.is_cr13():
        if not wanted:
            return None
        raise ValueError(
            f"sub_block_size={sub_block_size} below prefill_chunk_size="
            f"{prefill_chunk_size} makes a prefill chunk span two blocks, "
            "which needs the multi-block store that only REBEL CR13 carries; "
            f"this is {current_platform.get_device_name()}."
        )
    # DSA constructors select the indexer by index_topk. Its FP8 scale store
    # cannot span blocks; apply this limit only after sub-blocks are in use.
    if (
        cache_dtype.startswith("fp8")
        and has_dsa_indexer(model_config)
        and sub_block_size < prefill_chunk_size
    ):
        raise ValueError(
            "The FP8 DSA indexer scale cache requires sub_block_size to "
            "equal the largest prefill bucket "
            f"({prefill_chunk_size}); got {sub_block_size} "
            f"with prefill_chunk_size={prefill_chunk_sizes}. "
            f"Set --rbln-sub-block-size to {prefill_chunk_size} "
            "and use a --block-size that is a larger multiple of it."
        )
    return sub_block_size
