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

import itertools
import time
from collections import deque
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any

from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorMetadata
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import (
    KVConnectorBlockState,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutputs
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.metrics.stats import KV_FETCH_IN_PROGRESS, KV_FETCH_WAITING_TO_START
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.utils import record_function_or_nullcontext

from vllm_rbln.config import RBLNConfig
from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
    RblnECCPUConnector,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import iter_kv_connectors
from vllm_rbln.logger import init_logger
from vllm_rbln.models.interfaces import (
    supports_rbln_multimodal_embeddings,
)
from vllm_rbln.v1.core.rbln_kv_cache_manager import (
    KVCacheCopyOp,
    RBLNKVCacheManager,
    SubBlockMatch,
)
from vllm_rbln.v1.core.utils import (
    DecodeBatchBudget,
    has_short_conv_ring,
    is_prefill,
    is_strict_kv_producer,
    should_defer_spec_step,
    step_is_prefill,
    sub_block_size_in_use,
)
from vllm_rbln.v1.kv_cache import (
    RBLNDeepseekV4CacheCoordinator,
    RBLNMambaManager,
)
from vllm_rbln.v1.outputs import RBLNModelRunnerOutput

logger = init_logger(__name__)


class RBLNEncoderCacheManager(EncoderCacheManager):
    """Defers runner hits evicted by an earlier input in the scheduling pass."""

    def __init__(self, cache_size: int) -> None:
        super().__init__(cache_size)
        self._initial_cache_hits: set[str] = set()

    @contextmanager
    def eviction_snapshot(self, request: Request) -> Iterator[None]:
        # Hits remain evictable; an evicted hit must wait for transfer admission
        # on the next step instead of being re-encoded during this pass.
        self._initial_cache_hits = {
            feature.identifier
            for i, feature in enumerate(request.mm_features)
            if self.get_cached_num_encoder_embeds(request, i) is not None
        }
        try:
            yield
        finally:
            self._initial_cache_hits.clear()

    def can_allocate(
        self,
        request: Request,
        input_id: int,
        encoder_compute_budget: int,
        num_embeds_to_schedule: int,
    ) -> bool:
        mm_hash = request.mm_features[input_id].identifier
        if mm_hash in self._initial_cache_hits and mm_hash not in self.cached:
            return False
        return super().can_allocate(
            request, input_id, encoder_compute_budget, num_embeds_to_schedule
        )


@dataclass
class RBLNSchedulerOutput(SchedulerOutput):
    """KV copies applied before the forward pass."""

    kv_cache_copy_ops: list[KVCacheCopyOp] = field(default_factory=list)


class RBLNScheduler(Scheduler):
    encoder_cache_manager: EncoderCacheManager
    # Set by Scheduler.__init__, and assigned again by the schedule() copy.
    prefill_capacity_bound: bool
    last_prefill_step: int

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        # schedule() keeps upstream's lines for these paths, but no RBLN model or
        # connector takes them.
        if self.prefix_replay_tokens:
            raise NotImplementedError(
                "RBLN does not support KV cache groups with prefix replay "
                f"(prefix_replay_tokens={self.prefix_replay_tokens})."
            )
        if self.defer_async_loads:
            raise NotImplementedError(
                "RBLN does not support deferred async KV loads (HiSparse)."
            )

        self.num_lookahead_tokens: int = max(
            self.num_lookahead_tokens, self.num_spec_tokens
        )

        self.mm_prefill_lookahead = 0
        if (
            self.num_prefill_lookahead
            and self.vllm_config.model_config.supports_multimodal_inputs
        ):
            spec = self.vllm_config.speculative_config
            assert spec is not None
            draft_cls, _ = get_model_architecture(spec.draft_model_config)
            if supports_rbln_multimodal_embeddings(draft_cls):
                self.mm_prefill_lookahead = self.num_prefill_lookahead

        if self.mm_prefill_lookahead:
            if self.mm_prefill_lookahead != 1:
                raise NotImplementedError(
                    "Multimodal drafting requires num_prefill_lookahead_tokens=1; "
                    f"got {self.mm_prefill_lookahead}. Multi-module multimodal "
                    "MTP is not supported."
                )
            # One-token lookahead can add a whole encoder item to the baseline
            # demand. Each allowance already fits the largest item, so doubling
            # provides a conservative bound.
            encoder_compute_budget = self.max_num_encoder_input_tokens
            self.max_num_encoder_input_tokens *= 2
            manager = self.encoder_cache_manager
            self.encoder_cache_manager = manager.create_manager(
                cache_size=2 * manager.cache_size, vllm_config=self.vllm_config
            )
            logger.info(
                "Multimodal draft prefill lookahead=%d: "
                "max_num_encoder_input_tokens=%d -> %d, "
                "encoder_cache_size=%d -> %d (embedding rows).",
                self.mm_prefill_lookahead,
                encoder_compute_budget,
                self.max_num_encoder_input_tokens,
                manager.cache_size,
                self.encoder_cache_manager.cache_size,
            )

        rbln_config: RBLNConfig = self.vllm_config.additional_config

        prefill_chunk_sizes = rbln_config.prefill_chunk_size
        assert prefill_chunk_sizes is not None  # resolved at start-up

        # Replace the upstream KVCacheManager with RBLNKVCacheManager
        # when sub-block prefix caching is enabled.
        sub_block_size = sub_block_size_in_use(
            enable_prefix_caching=self.cache_config.enable_prefix_caching,
            sub_block_cache=rbln_config.enable_sub_block_cache,
            block_size=self.block_size,
            prefill_chunk_sizes=prefill_chunk_sizes,
            kv_cache_config=self.kv_cache_config,
            model_config=self.vllm_config.model_config,
            sub_block_size=rbln_config.sub_block_size,
        )
        if sub_block_size is not None:
            hash_fn = get_hash_fn_by_name(self.cache_config.prefix_caching_hash_algo)
            init_none_hash(hash_fn)

            self.kv_cache_manager = RBLNKVCacheManager(
                kv_cache_config=self.kv_cache_config,
                max_model_len=self.max_model_len,
                max_in_flight_tokens=self.vllm_config.max_in_flight_tokens,
                scheduler_block_size=self.block_size,
                hash_block_size=self.hash_block_size,
                sub_block_size=sub_block_size,
                hash_fn=hash_fn,
                use_eagle=self.use_eagle_block_drop,
                num_prefill_lookahead=self.num_prefill_lookahead,
                log_stats=self.log_stats,
                enable_kv_cache_events=self.enable_kv_cache_events,
                dcp_world_size=self.dcp_world_size,
                pcp_world_size=self.pcp_world_size,
                metrics_collector=self.kv_metrics_collector,
                watermark=self.scheduler_config.watermark,
            )

            logger.info(
                "Sub-block prefix caching enabled: block_size=%d, sub_block_size=%d",
                self.block_size,
                sub_block_size,
            )
            if self.enable_kv_cache_events:
                logger.info(
                    "NOTE that KV cache events emit at sub_block_size granularity. "
                    "Cache-aware routers must set token processing block size to "
                    "sub_block_size=%d.",
                    sub_block_size,
                )
        elif self.hash_block_size < self.block_size:
            logger.info(
                "Fine-grained prefix caching enabled: block_size=%d, "
                "prefix_match_unit=%d",
                self.block_size,
                self.hash_block_size,
            )
        elif (
            self.cache_config.enable_prefix_caching
            and rbln_config.enable_sub_block_cache
        ):
            logger.warning(
                "Sub-block prefix caching off: block_size=%d, prefill_chunk_size=%s",
                self.block_size,
                prefill_chunk_sizes,
            )

        # NOTE(RBLN): Block deltas already committed in the KV cache manager
        # but not yet delivered to the model runner because the request was
        # evicted from the scheduler output. Running/cached requests need
        # these deltas re-emitted. If a request leaves the running path,
        # lifecycle hooks clear its pending delta before it can resume with
        # a full block table.
        self._pending_runner_block_deltas: dict[str, KVCacheBlocks] = {}

        # NOTE(RBLN): PP degree for the per-step decode-admission budget
        # (DecodeBatchBudget.for_step): hard cap = max_num_seqs // pp, soft cap =
        # ceil(demand / pp) to spread decodes across microbatches. pp == 1 makes
        # the soft cap a no-op. See v1/core/utils.py.
        self._pp_size = self.vllm_config.parallel_config.pipeline_parallel_size
        self._strict_kv_producer = is_strict_kv_producer(self.vllm_config)

        self._prefill_chunk_size = rbln_config.max_prefill_chunk_size
        self._is_mm_prefix_lm = self.vllm_config.model_config.is_mm_prefix_lm
        # NOTE(RBLN): an Inkling prefix-cache hit resumes the short-convolution
        # ring that the step ending its last block stored. A step the encoder
        # budget or cache cut short leaves the next one starting mid-block, so
        # no step may run past the next block boundary.
        self._steps_end_on_blocks = self.cache_config.enable_prefix_caching and (
            has_short_conv_ring(self.vllm_config.model_config)
        )

        # NOTE(RBLN): a prompt's block-boundary state is kept by a producer and
        # allocated by a consumer only where the connector scheduler exchanges
        # it (`sends_state_boundary`). The connector may sit in a MultiConnector.
        sends_state_boundary = self.connector is not None and any(
            getattr(
                getattr(leaf, "connector_scheduler", None),
                "sends_state_boundary",
                False,
            )
            for leaf in iter_kv_connectors(self.connector)
        )
        self._state_transfer_managers = (
            [
                manager
                for manager in self.kv_cache_manager.coordinator.single_type_managers
                if isinstance(manager, RBLNMambaManager)
            ]
            if sends_state_boundary
            else []
        )

        # NOTE(RBLN): the sparse-attention ops (DSA MLA / indexer, MiniMax-M3
        # MSA / indexer, GLM5 MLA / indexer) and the dense in-memory ones
        # (flash_causal_attention_naive, flash_attention_naive,
        # paged_flash_causal_mla_naive) get NULL_BLOCK_ID as null_block_id and
        # write their context-parallel cache store's unowned rows there, so the
        # block the pool reserves has to be that one. Checked once the KV cache
        # manager is final (it may be swapped above).
        null_block_id = self.kv_cache_manager.block_pool.null_block.block_id
        if null_block_id != NULL_BLOCK_ID:
            raise RuntimeError(
                f"vLLM's null block is {null_block_id}, not NULL_BLOCK_ID "
                f"({NULL_BLOCK_ID}); the RBLN attention cache store writes "
                "to NULL_BLOCK_ID and would corrupt a live block."
            )

    def _mm_prefix_split(
        self, request: Request, num_computed_tokens: int, num_new_tokens: int
    ) -> int:
        """Tokens to schedule so that no image or video-frame range straddles two
        steps: the chunk ends before a range it would cut, and a chunk resuming
        inside a range runs past its end, since a one-token step reads as a decode.
        """
        end = num_computed_tokens + num_new_tokens
        resumed_last = None
        for feature in request.mm_features:
            if feature.modality not in ("image", "video"):
                continue
            for first, last in feature.mm_position.extract_embeds_range():
                if first < num_computed_tokens <= last:
                    resumed_last = last
                elif num_computed_tokens <= first < end <= last:
                    assert first > num_computed_tokens, (
                        f"an mm prefix range of {last + 1 - first} tokens does not "
                        f"fit the {num_new_tokens}-token step"
                    )
                    end = first
        assert resumed_last is None or end > resumed_last + 1, (
            "a step resuming inside an mm prefix range must run past it"
        )
        return end - num_computed_tokens

    def _splits_on_mm_prefix(self, request: Request) -> bool:
        # Past the prompt, every range is behind the cursor; a preempted request
        # recomputes from 0 and is cut again.
        return (
            self._is_mm_prefix_lm
            and request.has_encoder_inputs
            and request.num_computed_tokens < request.num_prompt_tokens
        )

    def _decode_demand(self) -> int:
        """Total decode demand for this step's soft (ceil(demand/pp)) cap.

        = running decodes + remote-KV requests ready to be admitted (transfer
        complete, awaiting promotion). Including the ready remote-KV gives the
        soft cap headroom to ramp the decode batch on the P/D-disaggregated
        decode side; running-only would stall the ramp. Demand is invariant
        under admission (promoting a ready remote-KV moves it from ready ->
        running), so this snapshot is exact even as the running/ready split
        shifts during the waiting loop.
        """
        num_running_decodes = sum(
            1
            for r in self.running
            if not is_prefill(r, strict_kv_producer=self._strict_kv_producer)
        )
        num_ready_remote_kv = len(self.finished_recving_kv_req_ids)
        return num_running_decodes + num_ready_remote_kv

    def _add_pending_runner_block_delta(
        self,
        request_id: str,
        block_delta: KVCacheBlocks | None,
    ) -> None:
        if not (
            block_delta is not None
            and any(len(group) > 0 for group in block_delta.get_block_ids())
        ):
            return

        assert block_delta is not None
        prev = self._pending_runner_block_deltas.get(request_id)
        self._pending_runner_block_deltas[request_id] = (
            prev + block_delta if prev is not None else block_delta
        )

    def _drain_pending_runner_block_deltas(
        self,
        scheduled_running_reqs: list[Request],
        req_to_new_blocks: dict[str, KVCacheBlocks],
    ) -> None:
        """Attach pending block deltas to cached requests before output."""
        for req in scheduled_running_reqs:
            if (
                pending_delta := self._pending_runner_block_deltas.pop(
                    req.request_id, None
                )
            ) is not None:
                req_to_new_blocks[req.request_id] = (
                    pending_delta + req_to_new_blocks[req.request_id]
                )

    def schedule(self, throttle_prefills: bool = False) -> RBLNSchedulerOutput:
        self.current_step += 1
        # NOTE(woosuk) on the scheduling algorithm:
        # There's no "decoding phase" nor "prefill phase" in the scheduler.
        # Each request just has the num_computed_tokens and
        # num_tokens_with_spec. num_tokens_with_spec =
        # len(prompt_token_ids) + len(output_token_ids) + len(spec_token_ids).
        # At each step, the scheduler tries to assign tokens to the requests
        # so that each request's num_computed_tokens can catch up its
        # num_tokens_with_spec. This is general enough to cover
        # chunked prefills, prefix caching, speculative decoding,
        # and the "jump decoding" optimization in the future.

        scheduled_new_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        # NOTE(RBLN): a step is all decodes or one lone prefill, and the runner
        # reads its phase off num_scheduled_tokens (step_is_prefill). Guards
        # (A)-(D) below keep it so; see is_prefill and step_is_prefill in utils.py.
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        # No draft slots: the drafter runs its own compiled graphs, outside the target
        # batch.
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Whether a request scheduled this step can use the drafts proposed after
        # it. Stays set if that request is preempted later in the step.
        drafts_needed = not self.can_skip_drafts
        # Whether the running batch contains any prefill requests.
        prefill_scheduled = False
        # Whether a waiting request was admitted with prompt left to compute.
        # Separate from `prefill_scheduled`, which covers only the running loop.
        prefill_admitted = False
        # Whether any scheduled request has a synchronous connector KV load.
        has_sync_kv_loads = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # One decode-batch budget for both loops, within the compiled ceiling
        # max_num_seqs // pp and spread over the PP microbatches.
        decode_budget = DecodeBatchBudget.for_step(
            max_num_seqs=self.max_num_running_reqs,
            pipeline_parallel_size=self._pp_size,
            demand=self._decode_demand(),
        )

        # DP prefill balancing: on a throttled (non-cadence-aligned) step, defer
        # all prefill compute unless saturated.
        defer_prefills = (
            throttle_prefills and not self.prefill_capacity_bound
        ) and any(not r.is_prefill_chunk for r in self.running)

        # `long_prefill_token_threshold` exists to stop a long prefill from
        # starving other requests of the token budget. When it is the only
        # request there is nobody to starve, so let it use the whole budget.
        num_running, num_waiting = self.get_request_counts()
        num_eligible_reqs = num_running + num_waiting
        long_prefill_token_threshold = (
            self.scheduler_config.long_prefill_token_threshold
            if self.scheduler_config.enable_chunked_prefill and num_eligible_reqs > 1
            else 0
        )
        if long_prefill_token_threshold > 0 and self.adaptive_long_prefill_threshold:
            # Floor the cap at a fair share of the input budget so it never
            # cuts a request below max_num_batched_tokens / num requests.
            long_prefill_token_threshold = max(
                long_prefill_token_threshold,
                self.scheduler_config.max_num_batched_tokens // num_eligible_reqs,
            )

        # Local prefill cadence: hold prefill until the interval since the last
        # prefill-carrying step has elapsed, so decode runs in longer
        # uninterrupted stretches. Mirrors the DP gate above, including its
        # capacity escape: once a release step cannot drain the waiting queue,
        # throttling stops (#44558, test_throttle_capacity_bound_guard_admits).
        # Without that escape a backed-up engine holds both admissions and
        # in-flight chunks for interval-1 of every interval steps, capping
        # prefill at roughly one budget per interval and growing the waiting
        # queue without bound.
        if (
            not defer_prefills
            and self.local_prefill_interval > 1
            and not self.prefill_capacity_bound
            # This call becomes executed step num_executed_steps + 1 if it
            # schedules anything, and last_prefill_step is stamped on the same
            # convention below.
            and (self.num_executed_steps + 1) - self.last_prefill_step
            < self.local_prefill_interval
            and any(not r.is_prefill_chunk for r in self.running)
        ):
            defer_prefills = True

        # First, schedule the RUNNING requests.
        # Guard (A): a running prefill sits last in self.running and is scheduled alone.
        req_index = (
            len(self.running) - 1
            if self.running
            and is_prefill(
                self.running[-1], strict_kv_producer=self._strict_kv_producer
            )
            else 0
        )
        while req_index < len(self.running) and token_budget > 0:
            request = self.running[req_index]

            if (
                request.num_output_placeholders > 0
                # This is (num_computed_tokens + 1) - (num_output_placeholders - 1).
                # Since output placeholders are also included in the computed tokens
                # count, we subtract (num_output_placeholders - 1) to remove any draft
                # tokens, so that we can be sure no further steps are needed even if
                # they are all rejected.
                and request.num_computed_tokens + 2 - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: Avoid scheduling an extra step when we are sure that
                # the previous step has reached request.max_tokens. We don't schedule
                # partial draft tokens since this prevents uniform decode optimizations.
                req_index += 1
                continue

            if self.current_step < request.next_decode_eligible_step:
                # PP+async: enforce `pp_size` steps between same-req decodes
                # to match worker-side sampled-tokens broadcast slot ring cadence.
                req_index += 1
                continue

            if defer_prefills and request.is_prefill_chunk:
                # DP prefill balancing: defer this in-progress prefill chunk to a
                # cadence-aligned step; decodes still run to fill this step.
                req_index += 1
                continue

            # The running loop also passes the runner-cache hashes.
            if self._ec_transfer_pending(
                request, request.num_computed_tokens - request.num_output_placeholders
            ):
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            # Under sync PP, a spec step with no reconciled base token yet waits;
            # num_new_tokens is still draft-inflated or negative.
            if should_defer_spec_step(
                self.num_spec_tokens, request.spec_token_ids, num_new_tokens
            ):
                req_index += 1
                continue
            if 0 < long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = long_prefill_token_threshold
            # A prefill chunk never exceeds the largest compiled prefill bucket.
            num_new_tokens = min(num_new_tokens, self._prefill_chunk_size, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens,
                self.max_model_len
                - request.num_computed_tokens
                - self.num_sampled_tokens_per_step,
            )

            # An image or video range must not straddle two steps; cut first so only the
            # overlapped items schedule.
            if self._splits_on_mm_prefix(request):
                num_new_tokens = self._mm_prefix_split(
                    request, request.num_computed_tokens, num_new_tokens
                )
            if self._steps_end_on_blocks:
                num_new_tokens = min(
                    num_new_tokens,
                    self.block_size - request.num_computed_tokens % self.block_size,
                )

            # Schedule encoder inputs.
            encoder_inputs_to_schedule = None
            external_load_encoder_input: list[int] = []
            duplicate_encoder_inputs: list[int] = []
            new_encoder_compute_budget = encoder_compute_budget
            if request.has_encoder_inputs:
                (
                    encoder_inputs_to_schedule,
                    num_new_tokens,
                    new_encoder_compute_budget,
                    external_load_encoder_input,
                    duplicate_encoder_inputs,
                ) = self._try_schedule_encoder_inputs(
                    request,
                    request.num_computed_tokens,
                    num_new_tokens,
                    encoder_compute_budget,
                    # Only a drafter that reads image embeddings looks ahead here.
                    shift_computed_tokens=self.mm_prefill_lookahead,
                )

            # The Mamba split runs after the encoder caps, so a chunk the encoder
            # shortens still ends block-aligned.
            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
                )

            # Multi-module MTP: avoid ending a prefill chunk within
            # num_prefill_lookahead of the prefill end.
            num_new_tokens = self._reserve_prefill_lookahead(
                request, request.num_computed_tokens, num_new_tokens
            )

            if num_new_tokens == 0:
                # The request cannot be scheduled because one of the following
                # reasons:
                # 1. No new tokens to schedule. This may happen when
                #    (1) PP>1 and we have already scheduled all prompt tokens
                #    but they are not finished yet.
                #    (2) Async scheduling and the request has reached to either
                #    its max_total_tokens or max_model_len.
                # 2. The encoder budget is exhausted.
                # 3. The encoder cache is exhausted.
                # 4. Insufficient budget for a block-aligned chunk in hybrid
                #    models with mamba cache mode \"align\".
                # 5. Insufficient budget to keep a multi-module MTP prefill
                #    chunk out of the prefill-lookahead window.
                # NOTE(woosuk): Here, by doing `continue` instead of `break`,
                # we do not strictly follow the FCFS scheduling policy and
                # allow the lower-priority requests to be scheduled.
                req_index += 1
                continue

            # Schedule newly needed KV blocks for the request.
            with record_function_or_nullcontext("schedule: allocate_slots"):
                while True:
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        num_new_tokens,
                        num_lookahead_tokens=self.num_lookahead_tokens,
                        # Cache once the step is final; guard (D) can still evict this
                        # request from it.
                        delay_cache_blocks=True,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    if (
                        self.connector is not None
                        and self.connector.has_pending_block_frees()
                    ):
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                    else:
                        preempted_req = self.running[-1]

                    # A deferred free will not help with immediate allocation.
                    if not self._request_blocks_can_be_freed(preempted_req):
                        break

                    if self.policy == SchedulingPolicy.PRIORITY:
                        victim_index = self.running.index(preempted_req)
                        del self.running[victim_index]
                        if victim_index < req_index:
                            req_index -= 1

                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            # Un-admit the victim from the decode budget.
                            decode_budget.discard()
                            restored = num_scheduled_tokens.pop(preempted_req_id)
                            token_budget += restored
                            req_to_new_blocks.pop(preempted_req_id)
                            scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                            preempted_encoder_inputs = scheduled_encoder_inputs.pop(
                                preempted_req_id, None
                            )
                            if preempted_encoder_inputs:
                                # Restore encoder compute budget if the preempted
                                # request had encoder inputs scheduled in this step.
                                num_embeds_to_restore = sum(
                                    preempted_req.get_num_encoder_embeds(i)
                                    for i in preempted_encoder_inputs
                                )
                                encoder_compute_budget += num_embeds_to_restore
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(
                        preempted_req,
                        scheduled_timestamp,
                        drop_stale_output=self.requires_kv_delivery,
                    )
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                if (
                    self.policy == SchedulingPolicy.PRIORITY
                    and request.status == RequestStatus.PREEMPTED
                ):
                    # The request was the lowest-priority running request and
                    # preempted itself. The requests after it have higher
                    # priority and may still fit (it just freed its blocks);
                    # it was removed from `self.running`, so `req_index`
                    # already points at the next one.
                    continue
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            # Every scheduled running request counts against the decode budget.
            decode_budget.admit()
            prefill_scheduled |= request.is_prefill_chunk
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1
            drafts_needed = drafts_needed or not self._drafts_unused(
                request, request.num_computed_tokens, num_new_tokens
            )

            # Speculative decode related.
            if request.spec_token_ids:
                num_scheduled_spec_tokens = (
                    num_new_tokens
                    + request.num_computed_tokens
                    - request.num_tokens
                    - request.num_output_placeholders
                )
                if num_scheduled_spec_tokens > 0:
                    spec_token_ids = request.spec_token_ids
                    if len(spec_token_ids) > num_scheduled_spec_tokens:
                        spec_token_ids = spec_token_ids[:num_scheduled_spec_tokens]
                    scheduled_spec_decode_tokens[request.request_id] = spec_token_ids

                # New spec tokens will be set in `update_draft_token_ids` before the
                # next step when applicable.
                request.spec_token_ids = []

            # Encoder-related.
            if encoder_inputs_to_schedule:
                scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                encoder_compute_budget = new_encoder_compute_budget
            if encoder_inputs_to_schedule or external_load_encoder_input:
                self._allocate_encoder_inputs(
                    request,
                    (encoder_inputs_to_schedule or []) + external_load_encoder_input,
                    duplicate_encoder_inputs,
                )

            # Hold the decode batch within the shared budget.
            if not decode_budget.can_admit():
                break

        # Record the LoRAs of all running requests, including those not
        # scheduled in this step, which can join a later batch.
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in self.running
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Next, schedule the WAITING requests.
        # Guard (B): a running prefill runs alone, and one left unscheduled holds
        # the queue too: a request admitted now would sit after it in `running`.
        if (
            not preempted_reqs
            and self._pause_state != PauseState.PAUSED_ALL
            and not (
                self.running
                and is_prefill(
                    self.running[-1], strict_kv_producer=self._strict_kv_producer
                )
            )
        ):
            # An admitted prefill evicts the decodes (guard (D)) and gets the whole
            # budget back, so size its chunk on the full one.
            prefill_token_budget = self.max_num_scheduled_tokens
            # A match pins its source until applied or released.
            sub_block_match: SubBlockMatch | None = None
            no_sub_block_req_id: str | None = None
            if self.cache_aware_window and not defer_prefills:
                self._reorder_waiting_by_cached_prefix()

            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()
            step_skipped_async_kv: deque[Request] = deque()
            # Async loads started this step: newer than any block-holder.
            step_started_kv_loads: list[Request] = []

            def skip_request(from_queue: RequestQueue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                holds_blocks = self._holds_kv_blocks(request_to_skip)
                if holds_blocks and from_queue is not self.kv_holding_waiting:
                    step_started_kv_loads.append(request_to_skip)
                elif holds_blocks:
                    step_skipped_kv_holding.appendleft(request_to_skip)
                elif from_queue is self.async_kv_waiting:
                    step_skipped_async_kv.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            # Cleared once self.async_kv_waiting's head can't start a load.
            take_async_kv = True
            while True:
                # Paused streaming sessions (WAITING_FOR_STREAMING_REQ) are not
                # in `running` but still hold a model-runner request slot.
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                loads_only = (
                    num_running >= self.max_num_active_reqs or token_budget <= 0
                )
                if not loads_only:
                    # Requests holding KV blocks are always drained first, and are
                    # the only ones admitted under PAUSED_NEW (e.g. async KV loads).
                    request_queue = self.kv_holding_waiting
                    if not request_queue and self._pause_state == PauseState.UNPAUSED:
                        request_queue = self._next_waiting_queue(take_async_kv)
                elif take_async_kv and self._pause_state == PauseState.UNPAUSED:
                    # No running slot or token budget left: start async KV loads
                    # only, which take neither until their KV has arrived.
                    request_queue = self.async_kv_waiting
                else:
                    break
                if not request_queue:
                    break

                request = request_queue.peek_request()
                request_id = request.request_id

                # Every admission counts against the decode budget; the soft cap applies
                # to remote-KV decodes only.
                apply_soft_cap = request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                if not decode_budget.can_admit(apply_soft_cap=apply_soft_cap):
                    break

                ready_to_schedule = self._handle_blocked_waiting_request(request)
                if not ready_to_schedule:
                    skip_request(request_queue)
                    continue

                if request.num_stale_output_tokens and not request.drop_stale_output:
                    # Deliverable stale output still in flight: resuming now
                    # could resample a position that output later delivers.
                    # It drains within the pipeline depth.
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras constraint.
                if (
                    self.lora_config
                    and request.lora_request
                    and (
                        len(scheduled_loras) == self.lora_config.max_loras
                        and request.lora_request.lora_int_id not in scheduled_loras
                    )
                ):
                    # Scheduling would exceed max_loras, skip.
                    skip_request(request_queue)
                    continue

                num_external_computed_tokens = 0
                load_kv_async = False
                connector_prefix_cache_queries, connector_prefix_cache_hits = 0, 0
                did_prefix_cache_lookup = False
                sub_block_match = None
                num_sub_block_tokens = 0

                # Get already-cached tokens.
                if request.num_computed_tokens == 0:
                    if request.resumable and self.num_hash_lookahead_tokens:
                        # Resident KV can retain a discarded streaming token's
                        # hash. Recomputing KV must use the current token sequence.
                        request.block_hashes.clear()
                        request.update_block_hashes()
                    did_prefix_cache_lookup = True
                    max_cache_hit_length = (
                        self.aux_output_connector.max_cache_hit(request)
                        if self.aux_output_connector is not None
                        else None
                    )
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        request.shared_prefix_boundary,
                        hit_diverged,
                    ) = self._get_local_prefix_cache_hit(request, max_cache_hit_length)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        # Present a block-aligned local hit to the connector so
                        # a strictly longer remote hit can supersede a local
                        # sub-block tail without racing its copy-on-write.
                        partial_tail = num_new_local_computed_tokens % self.block_size
                        block_aligned_local = (
                            num_new_local_computed_tokens - partial_tail
                        )
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, block_aligned_local
                            )
                        )
                        if request.skip_reading_external_kv:
                            ext_tokens, load_kv_async = 0, False

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            skip_request(request_queue)
                            continue

                        if self.prefix_replay_tokens and not (
                            ext_tokens and self._load_restores_replay_window(request)
                        ):
                            # DSV41 SWA bounded replay recomputes the hit's last
                            # window, from the block holding its first
                            # token; the sliding-window groups retire
                            # whole blocks below the window of the hit's
                            # next token. Hits end on a block boundary, or
                            # a hit ending one token short of one would
                            # retire the block the replay starts in. A load
                            # that carries the window replays nothing.
                            ext_tokens -= ext_tokens % self.block_size
                            load_kv_async = load_kv_async and ext_tokens > 0

                        if partial_tail and ext_tokens > partial_tail:
                            # Remote strictly exceeds the full local hit: drop the
                            # sub-block tail so no CoW is needed, and let the load
                            # cover it. Trim the partial block out of the local
                            # computed blocks so it is not adopted from the cache.
                            new_computed_blocks = (
                                self.kv_cache_manager.truncate_computed_blocks(
                                    new_computed_blocks, block_aligned_local
                                )
                            )
                            num_new_local_computed_tokens = block_aligned_local
                            num_external_computed_tokens = ext_tokens
                        elif partial_tail:
                            # Remote does not exceed the full local hit: keep the
                            # local sub-block tail and load nothing external.
                            num_external_computed_tokens = 0
                            # Nothing to load remotely -> not an async-load step;
                            # clearing avoids the `load_kv_async` assert below.
                            load_kv_async = False
                        else:
                            num_external_computed_tokens = ext_tokens

                        if self.aux_output_connector is not None:
                            num_external_computed_tokens = (
                                self.aux_output_connector.cap_external_hit(
                                    request,
                                    num_new_local_computed_tokens,
                                    num_external_computed_tokens,
                                )
                            )
                            load_kv_async &= num_external_computed_tokens > 0

                        if hit_diverged and num_external_computed_tokens == 0:
                            # No external tokens back the deeper local hit, so its
                            # resume boundary would have no valid Mamba state.
                            # Reconcile to the boundary every group agrees on.
                            (
                                new_computed_blocks,
                                num_new_local_computed_tokens,
                                request.shared_prefix_boundary,
                            ) = self.kv_cache_manager.get_computed_blocks(
                                request, max_cache_hit_length
                            )

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # A sub-block hit past the full-block one wins a tie against the
                    # connector. Not on a preemption resume: the connector query fixed
                    # its point and allows no second query to move it.
                    resuming_with_connector = (
                        self.connector is not None
                        and request.status == RequestStatus.PREEMPTED
                    )
                    if (
                        not resuming_with_connector
                        and request_id != no_sub_block_req_id
                    ):
                        sub_block_match, num_sub_block_tokens = (
                            self._try_sub_block_match(
                                request,
                                num_new_local_computed_tokens,
                                num_external_computed_tokens,
                            )
                        )
                    if num_sub_block_tokens > 0 and num_external_computed_tokens > 0:
                        num_external_computed_tokens = 0
                        load_kv_async = False
                        connector_prefix_cache_hits = 0

                    # Total computed tokens (local + external).
                    num_computed_tokens = (
                        num_new_local_computed_tokens
                        + num_sub_block_tokens
                        + num_external_computed_tokens
                    )
                    assert num_computed_tokens <= request.num_tokens
                    # DSV41 SWA bounded replay: a KV load that carries the
                    # window is taken as is; any other hit no longer than the
                    # replayed window would be recomputed in full and save
                    # nothing.
                    window_loaded = bool(
                        num_external_computed_tokens
                    ) and self._load_restores_replay_window(request)
                    if (
                        not window_loaded
                        and 0 < num_computed_tokens <= self.prefix_replay_tokens
                    ):
                        new_computed_blocks = (
                            self.kv_cache_manager.empty_kv_cache_blocks
                        )
                        num_new_local_computed_tokens = 0
                        num_external_computed_tokens = 0
                        connector_prefix_cache_hits = 0
                        num_computed_tokens = 0
                        load_kv_async = False

                    # Include encoder inputs needed to replay the prefix tail.
                    ec_computed_tokens = num_computed_tokens
                    if not window_loaded:
                        ec_computed_tokens = max(
                            0, num_computed_tokens - self.prefix_replay_tokens
                        )
                    if self._ec_transfer_pending(request, ec_computed_tokens):
                        # The next request overwrites the match.
                        self._release_sub_block_match(sub_block_match)
                        sub_block_match = None
                        skip_request(request_queue)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats and request.num_preemptions <= 0:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            # A sub-block hit is copied, not recomputed.
                            num_local_cached_tokens=(
                                num_new_local_computed_tokens + num_sub_block_tokens
                            ),
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                    self._set_kv_fetch_stage(
                        request, KV_FETCH_WAITING_TO_START if load_kv_async else None
                    )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed. A streaming-input
                    # session resumes here too, carrying whatever media its
                    # latest chunk added, so this branch needs the same gate.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                    if self._ec_transfer_pending(request, num_computed_tokens):
                        skip_request(request_queue)
                        continue

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                new_encoder_compute_budget = encoder_compute_budget

                # SWA bounded replay: recompute the tail of the hit without
                # rewriting its cached KV. An async load replays once the KV
                # has arrived (_update_waiting_for_remote_kv).
                num_replay_tokens = 0

                if (load_kv_async and not self._admits_inflight_kv_load()) or (
                    loads_only and not load_kv_async
                ):
                    # Past --max-num-inflight-kv-loads, or needs a running slot
                    # while none is free. It waits at the head of its queue;
                    # other queues may still admit.
                    if request_queue is not self.async_kv_waiting:
                        break
                    take_async_kv = False
                    continue

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                elif defer_prefills and num_computed_tokens < request.num_tokens - 1:
                    # DP prefill balancing: defer this step's local prefill
                    # compute to a cadence-aligned step.
                    break
                else:
                    # Sized on the full budget; see prefill_token_budget.
                    request_token_budget = prefill_token_budget
                    if did_prefix_cache_lookup:
                        # Fresh admission: local and/or sync external hit.
                        num_replay_tokens = self._mark_prefix_replay(
                            request, num_computed_tokens, window_loaded
                        )
                        num_computed_tokens -= num_replay_tokens
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens

                    # A new decode joins with one token, not padded to 1 + num_spec
                    # rows.

                    if 0 < long_prefill_token_threshold < num_new_tokens:
                        num_new_tokens = long_prefill_token_threshold
                    num_new_tokens = min(num_new_tokens, self._prefill_chunk_size)

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > request_token_budget
                        and not self.is_mm_encoder_only
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    num_new_tokens = min(num_new_tokens, request_token_budget)
                    assert num_new_tokens > 0

                    # Guard (C). A local prefill runs alone, and guard (D) evicts only
                    # running decodes, so it waits for the next step once a decode-ready
                    # request was admitted here.
                    if (
                        is_prefill(request, strict_kv_producer=self._strict_kv_producer)
                        and scheduled_new_reqs
                    ):
                        break

                    if self._splits_on_mm_prefix(request):
                        num_new_tokens = self._mm_prefix_split(
                            request, num_computed_tokens, num_new_tokens
                        )
                    if self._steps_end_on_blocks:
                        num_new_tokens = min(
                            num_new_tokens,
                            self.block_size - num_computed_tokens % self.block_size,
                        )

                    # Schedule encoder inputs.
                    if request.has_encoder_inputs:
                        (
                            encoder_inputs_to_schedule,
                            num_new_tokens,
                            new_encoder_compute_budget,
                            external_load_encoder_input,
                            duplicate_encoder_inputs,
                        ) = self._try_schedule_encoder_inputs(
                            request,
                            num_computed_tokens,
                            num_new_tokens,
                            encoder_compute_budget,
                            shift_computed_tokens=self.mm_prefill_lookahead,
                        )

                    # The Mamba split runs after the encoder caps; see the running loop.
                    if self.need_mamba_block_aligned_split and num_new_tokens:
                        num_new_tokens = self._mamba_block_aligned_split(
                            request,
                            num_new_tokens,
                            num_new_local_computed_tokens,
                            num_external_computed_tokens,
                        )
                        if num_new_tokens == 0:
                            break

                    # Multi-module MTP: avoid ending a prefill chunk within
                    # num_prefill_lookahead of the prefill end.
                    num_new_tokens = self._reserve_prefill_lookahead(
                        request, num_computed_tokens, num_new_tokens
                    )

                    if (
                        request.has_encoder_inputs
                        and not self.scheduler_config.enable_chunked_prefill
                        and not self.is_mm_encoder_only
                        and num_new_tokens > 0
                        and num_new_tokens < request.num_tokens - num_computed_tokens
                    ):
                        # Encoder cache pressure must not split a prompt that
                        # requires full prefill. Release references acquired by hits.
                        self.encoder_cache_manager.free(request)
                        num_new_tokens = 0

                    if num_new_tokens == 0:
                        # The request cannot be scheduled. Requeue it so it does
                        # not stall the requests behind it.
                        self._release_sub_block_match(sub_block_match)
                        sub_block_match = None
                        skip_request(request_queue)
                        continue

                # During async KV load, no forward pass is run yet.
                # Allocate speculative lookahead slots later to avoid
                # mismatching local and remote block counts.
                limit_lookahead_tokens = load_kv_async and self.num_lookahead_tokens > 0
                effective_lookahead_tokens = (
                    0 if limit_lookahead_tokens else self.num_lookahead_tokens
                )

                # Determine if we need to allocate cross-attention blocks.
                num_encoder_tokens = 0
                if (
                    self.is_encoder_decoder
                    and request.has_encoder_inputs
                    and encoder_inputs_to_schedule
                ):
                    num_encoder_tokens = sum(
                        request.get_num_encoder_embeds(i)
                        for i in encoder_inputs_to_schedule
                    )

                # No reserved_blocks for an async load; _fits_first_decode_step gates
                # admission.

                # Replayed tokens are already counted in the adopted hit; a
                # chunk that ends inside the replayed range needs no new slots.
                num_tokens_past_hit = max(num_new_tokens - num_replay_tokens, 0)
                # A prefill runs alone to its end, so admit it only if it holds through
                # its first decode step. The Mamba boundary block a consumer receives is
                # noted first, since both counts include it.
                for manager in self._state_transfer_managers:
                    manager.track_transfer(
                        request,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )
                new_blocks = None
                if self._fits_first_decode_step(
                    request,
                    new_computed_blocks,
                    num_new_local_computed_tokens=num_new_local_computed_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    num_encoder_tokens=num_encoder_tokens,
                    # The step needs the lookahead an async load leaves out.
                    num_lookahead_tokens=self.num_lookahead_tokens,
                ):
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        # Sub-block tokens are new tokens, never computed ones:
                        # upstream reads a computed count that is not block
                        # aligned as a shared tail block and CoWs it.
                        num_tokens_past_hit + num_sub_block_tokens,
                        num_new_computed_tokens=num_new_local_computed_tokens,
                        new_computed_blocks=new_computed_blocks,
                        num_lookahead_tokens=effective_lookahead_tokens,
                        num_external_computed_tokens=num_external_computed_tokens,
                        delay_cache_blocks=True,
                        skip_zeroing_group_ids=(
                            self.connector.get_loaded_kv_cache_group_ids(request)
                            if load_kv_async and self.connector is not None
                            else ()
                        ),
                        num_encoder_tokens=num_encoder_tokens,
                        full_sequence_must_fit=True,
                        has_scheduled_reqs=bool(self.running),
                    )

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)
                    # A match pins its source block; when only the match holds it, retry
                    # without the match, which also reopens the connector arbitration.
                    if sub_block_match is not None:
                        frees_a_block = any(
                            gm.src_block.ref_cnt == 1
                            for gm in sub_block_match.group_matches
                        )
                        self._release_sub_block_match(sub_block_match)
                        sub_block_match = None
                        if frees_a_block:
                            no_sub_block_req_id = request_id
                            continue
                    break

                # Apply the match now that its destination exists.
                if sub_block_match is not None:
                    self.kv_cache_manager.apply_sub_block_match(sub_block_match)
                    sub_block_match = None

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    defer_load = (
                        load_kv_async
                        and self.defer_async_loads
                        and self.sched_step_seq > self.processed_step_seq
                    )
                    if defer_load:
                        request.last_sched_seq = self.sched_step_seq
                        self.deferred_loads[request_id] = (
                            self.sched_step_seq,
                            num_external_computed_tokens,
                            connector_prefix_cache_queries,
                            connector_prefix_cache_hits,
                        )
                    else:
                        self.connector.update_state_after_alloc(
                            request,
                            self.kv_cache_manager.get_blocks(request_id),
                            num_external_computed_tokens,
                        )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                        and not defer_load
                    ):
                        preempted = request.num_preemptions > 0
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=preempted,
                            # The connector knows the tier only after the load
                            # plan above exists.
                            hits_by_source=(
                                self.connector.get_external_cache_hit_sources(
                                    request, connector_prefix_cache_hits
                                )
                                if connector_prefix_cache_hits and not preempted
                                else None
                            ),
                        )

                # Record at admission so unscheduled lookups are not counted.
                if did_prefix_cache_lookup:
                    self.kv_cache_manager.record_prefix_cache_stats(
                        request, num_new_local_computed_tokens + num_sub_block_tokens
                    )

                if load_kv_async:
                    # This path deliberately does not reach `prefill_admitted`
                    # below, so it does not restart the prefill cadence:
                    # `num_new_tokens` was set to 0 above, so the step carries
                    # no prefill compute for this request. The interval is
                    # timed from steps that actually prefilled; refreshing it
                    # here would start the cadence from a step that did none.
                    # If loading async, allocate memory and put request
                    # into the WAITING_FOR_REMOTE_KV state.
                    request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                    # Set num_computed_tokens even though KVs are not yet loaded.
                    # request.num_computed_tokens will not be used anywhere until
                    # the request finished the KV transfer.
                    #
                    # If a transfer error is reported by the connector,
                    # request.num_computed_tokens will be re-set accordingly in
                    # _update_requests_with_invalid_blocks.
                    #
                    # When the transfer is finished, either successfully or not,
                    # request.num_computed_tokens will correctly reflect the number
                    # of computed tokens.
                    # _update_waiting_for_remote_kv will then cache
                    # only the successfully loaded tokens.
                    request.num_computed_tokens = num_computed_tokens
                    if self.aux_output_connector is not None:
                        self.aux_output_connector.request_loading(
                            request, num_computed_tokens
                        )
                    self._reserve_parked(request)
                    self._set_kv_fetch_stage(request, KV_FETCH_IN_PROGRESS)
                    skip_request(request_queue)
                    continue

                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)
                self.running.append(request)
                if num_external_computed_tokens > 0:
                    # load_kv_async is False here
                    has_sync_kv_loads = True
                if self.log_stats:
                    request.record_event(
                        EngineCoreEventType.SCHEDULED, scheduled_timestamp
                    )
                # A resumed request is re-sent in full, like a new one: its
                # blocks were freed and its worker state dropped at preemption.
                if request.status not in (
                    RequestStatus.WAITING,
                    RequestStatus.PREEMPTED,
                ):
                    raise RuntimeError(f"Invalid request status: {request.status}")
                scheduled_new_reqs.append(request)

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
                self._set_kv_fetch_stage(request, None)
                drafts_needed = drafts_needed or not self._drafts_unused(
                    request, num_computed_tokens, num_new_tokens
                )
                # Must use the SAME predicate as the deferral gate in the
                # waiting loop (`num_computed_tokens < num_tokens - 1`).
                # Stamping on `< num_prompt_tokens` instead let a request with
                # exactly one token left pass the gate on a held step and still
                # restart the interval -- which is every full prefix-cache hit,
                # and every remote-KV resume, since those set
                # num_computed_tokens = num_tokens - 1.
                prefill_admitted |= num_computed_tokens < request.num_tokens - 1
                # Track requests still prefilling after this chunk. A promoted load
                # also stays tracked until _update_after_schedule drops it.
                if (
                    num_computed_tokens + num_new_tokens < request.num_tokens
                    or request in self._parked_reservations
                ):
                    self._inflight_prefills.add(request)
                self._unreserve_parked(request)
                # Encoder-related.
                if encoder_inputs_to_schedule:
                    scheduled_encoder_inputs[request_id] = encoder_inputs_to_schedule
                    encoder_compute_budget = new_encoder_compute_budget
                if encoder_inputs_to_schedule or external_load_encoder_input:
                    self._allocate_encoder_inputs(
                        request,
                        (encoder_inputs_to_schedule or [])
                        + external_load_encoder_input,
                        duplicate_encoder_inputs,
                    )

                # A decode-ready request (a full local or remote hit) joins the decode
                # batch with one token and the loop goes on. A producer widens
                # is_prefill and never arrives here.
                if not is_prefill(request, strict_kv_producer=self._strict_kv_producer):
                    assert num_new_tokens == 1, (
                        f"decode-ready request {request_id} has "
                        f"num_new_tokens={num_new_tokens} (expected 1)."
                    )
                    decode_budget.admit()
                    continue

                # Guard (D). The admitted prefill runs alone: the scheduled decodes
                # leave the step, keeping their new blocks for the step they rejoin, and
                # the prefill is the step's only one.
                for req in scheduled_running_reqs:
                    evicted_delta = req_to_new_blocks.pop(req.request_id)
                    num_scheduled_tokens.pop(req.request_id)
                    req.spec_token_ids = scheduled_spec_decode_tokens.pop(
                        req.request_id, []
                    )
                    scheduled_encoder_inputs.pop(req.request_id, None)
                    self._add_pending_runner_block_delta(req.request_id, evicted_delta)
                scheduled_running_reqs.clear()
                decode_budget.reset()
                token_budget = prefill_token_budget - num_new_tokens
                break

            # A break left a match unapplied.
            self._release_sub_block_match(sub_block_match)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            for request in step_started_kv_loads:
                self.kv_holding_waiting.add_request(request)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)
            if step_skipped_async_kv:
                self.async_kv_waiting.prepend_requests(step_skipped_async_kv)

            # DP prefill balancing: on a step that admitted prefills (release),
            # record whether it was capacity-bound.
            if not defer_prefills:
                _, num_waiting = self.get_request_counts()
                self.prefill_capacity_bound = num_waiting > len(self.deferred_waiting)

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens
        # Count this step before stamping the cadence below, so that
        # last_prefill_step includes the step that carried the prefill.
        if total_num_scheduled_tokens > 0:
            self.num_executed_steps += 1

        # Restart the cadence interval from any step that carried prefill,
        # whether a new admission or a running chunk.
        if self.local_prefill_interval > 1 and (prefill_scheduled or prefill_admitted):
            self.last_prefill_step = self.num_executed_steps

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_running_reqs) <= len(
            self.running
        )

        # The step is final, so cache the blocks of every request in it, never past
        # unverified drafts, and queue the sub-block indexing that runs once the step's
        # KV is written.
        for req in itertools.chain(scheduled_running_reqs, scheduled_new_reqs):
            self.kv_cache_manager.cache_blocks(
                req,
                min(
                    req.num_computed_tokens + num_scheduled_tokens[req.request_id],
                    req.num_tokens,
                ),
            )
            if isinstance(self.kv_cache_manager, RBLNKVCacheManager):
                self.kv_cache_manager.schedule_sub_block_indexing(req)
        # New blocks of decodes guard (D) evicted earlier.
        self._drain_pending_runner_block_deltas(
            scheduled_running_reqs, req_to_new_blocks
        )

        # Construct the scheduler output.
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids(),
                req.prefill_token_ids,
                uses_mrope=self.model_uses_mrope,
            )
            for req in scheduled_new_reqs
        ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Mamba "align" boundary states must be handed off with exact block ids;
        # they cannot be reconstructed from a connector's append-only block
        # table. Drained every step so stale offers cannot accumulate.
        boundary_state_offloads = self.kv_cache_manager.take_boundary_state_offloads()

        kv_connector_block_state = None
        if self.connector is not None:
            # Any request scheduled this step can become a connector job now,
            # not only the ones that were allocated blocks: a store save lands
            # on the step that fills a block, which allocated none.
            block_state_req_ids = set(num_scheduled_tokens)
            block_state_req_ids.update(
                req_id for req_id in boundary_state_offloads if req_id in self.requests
            )
            kv_connector_block_state = KVConnectorBlockState(
                req_ids=block_state_req_ids,
                resolve_block_ids=self.kv_cache_manager.get_block_ids,
                boundary_state_offloads=boundary_state_offloads,
            )

        kv_cache_block_copies, cow_retained_blocks = (
            self.kv_cache_manager.take_kv_cache_block_copies()
        )
        paged_copy_ops = []
        coordinator = self.kv_cache_manager.coordinator
        if isinstance(coordinator, RBLNDeepseekV4CacheCoordinator):
            for copy in kv_cache_block_copies:
                group_id, num_tokens = coordinator.partial_block_copies.pop(
                    copy.dst_block_id
                )
                paged_copy_ops.append(
                    KVCacheCopyOp(
                        group_id, copy.src_block_id, copy.dst_block_id, num_tokens
                    )
                )
            kv_cache_block_copies = []
        elif kv_cache_block_copies:
            # The copies run with this step, the first non-empty one at or after
            # it (seq sched_step_seq + 1).
            self._free_cow_retained_blocks(cow_retained_blocks, self.sched_step_seq + 1)
        pending_kv_cache_block_copies = kv_cache_block_copies or None

        # Dynamic speculative decoding: compute optimal K
        num_spec_tokens_to_schedule = self.num_spec_tokens
        if self.dynamic_sd_lookup is not None and len(num_scheduled_tokens) > 0:
            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[
                len(num_scheduled_tokens)
            ]

        scheduled_encoder_input_stats = None
        if (
            self.log_stats
            and self.observability_config.enable_logging_iteration_details
        ):
            scheduled_encoder_input_stats = self._make_scheduled_encoder_input_stats(
                scheduled_encoder_inputs
            )

        scheduler_output = RBLNSchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            scheduled_encoder_input_stats=scheduled_encoder_input_stats,
            preempted_req_ids=self.reset_preempted_req_ids,
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            encoder_input_updates=self._get_encoder_input_updates(
                num_scheduled_tokens, new_reqs_data, scheduled_encoder_inputs
            ),
            new_block_ids_to_zero=self._get_new_block_ids_to_zero(),
            has_sync_kv_loads=has_sync_kv_loads,
            kv_cache_block_copies=pending_kv_cache_block_copies,
            kv_connector_block_state=kv_connector_block_state,
            num_spec_tokens_to_schedule=num_spec_tokens_to_schedule,
            skip_drafts=not drafts_needed,
        )
        spec = self.vllm_config.speculative_config
        if (
            spec is not None
            and spec.use_gemma4_mtp()
            and step_is_prefill(
                scheduler_output, strict_kv_producer=self._strict_kv_producer
            )
        ):
            # NOTE(RBLN): Gemma4Speculator drafts nothing on a prefill step, so
            # the first decode after one verifies no drafts.
            scheduler_output.num_spec_tokens_to_schedule = 0

        # Drain pending copy ops from the KV cache manager.
        # Copy endpoint refs are kept alive until update_from_output(),
        # which runs after the model runner finishes (safe for async
        # scheduling / pipeline parallelism).
        if isinstance(self.kv_cache_manager, RBLNKVCacheManager):
            scheduler_output.kv_cache_copy_ops = (
                self.kv_cache_manager.drain_pending_copy_ops()
            )
        scheduler_output.kv_cache_copy_ops.extend(paged_copy_ops)

        # NOTE(Kuntai): this function is designed for multiple purposes:
        # 1. Plan the KV cache store
        # 2. Wrap up all the KV cache load / save ops into an opaque object
        # 3. Clear the internal states of the connector
        if self.connector is not None:
            meta = self._build_kv_connector_meta(self.connector, scheduler_output)
            scheduler_output.kv_connector_metadata = meta

        if self.aux_output_connector is not None:
            scheduler_output.aux_output_connector_metadata = (
                self.aux_output_connector.build_connector_meta(
                    scheduler_output, self.requests
                )
            )

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        # Connector-only block state must not be dispatched to workers.
        scheduler_output.kv_connector_block_state = None

        # Advance the fence only for non-empty steps (those that actually
        # write KV and have their output processed later in update_from_output).
        if self.defer_block_free and total_num_scheduled_tokens > 0:
            self.sched_step_seq += 1

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        return scheduler_output

    def _preempt_request(
        self, request: Request, timestamp: float, drop_stale_output: bool = False
    ) -> None:
        # Preempted requests resume with full block tables, so pending deltas
        # from the previous running state are stale.
        self._pending_runner_block_deltas.pop(request.request_id, None)
        super()._preempt_request(request, timestamp, drop_stale_output)

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> dict[str, Any] | None:
        # Drop any pending runner block delta; the request is finishing and will
        # never be scheduled again.
        self._pending_runner_block_deltas.pop(request.request_id, None)
        return super()._free_request(request, delay_free_blocks)

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        assert isinstance(scheduler_output, RBLNSchedulerOutput)
        result = super().update_from_output(scheduler_output, model_runner_output)
        # The step's drafts come with its tokens (patches/engine_core.py), so
        # they reach each request once its tokens are in.
        if isinstance(model_runner_output, RBLNModelRunnerOutput) and (
            model_runner_output.draft_token_ids is not None
        ):
            self.update_draft_token_ids(model_runner_output.draft_token_ids)

        if isinstance(self.kv_cache_manager, RBLNKVCacheManager):
            # Now that execute_model has written KV data and
            # super().update_from_output() has updated num_computed_tokens
            # (and freed finished requests), index sub-blocks for the
            # remaining running requests and release copy-op source refs.
            self.kv_cache_manager.do_pending_indexing()
            if scheduler_output.kv_cache_copy_ops:
                self.kv_cache_manager.release_copy_ops(
                    scheduler_output.kv_cache_copy_ops
                )

        if isinstance(
            self.kv_cache_manager.coordinator, RBLNDeepseekV4CacheCoordinator
        ):
            pool = self.kv_cache_manager.block_pool
            for op in scheduler_output.kv_cache_copy_ops:
                pool.free_blocks(
                    [pool.blocks[op.src_block_id], pool.blocks[op.dst_block_id]]
                )

        return result

    def _ec_transfer_pending(self, request: Request, num_computed_tokens: int) -> bool:
        connector = self.ec_connector
        if (
            not isinstance(connector, RblnECCPUConnector)
            or not isinstance(self.encoder_cache_manager, RBLNEncoderCacheManager)
            or not request.mm_features
        ):
            return super()._ec_transfer_pending(request, num_computed_tokens)
        # NOTE(RBLN): local_cache_hashes identifies inputs already in the runner
        # cache so the connector skips their transfers even if its cache lacks them.
        local_cache_hashes = set()
        if not self.is_encoder_decoder:
            for i, feature in enumerate(request.mm_features):
                pos = feature.mm_position
                if pos.offset + pos.length <= num_computed_tokens:
                    continue
                cached_num_embeds = (
                    self.encoder_cache_manager.get_cached_num_encoder_embeds(request, i)
                )
                if cached_num_embeds == request.get_num_encoder_embeds(i):
                    local_cache_hashes.add(feature.identifier)
        return not connector.ensure_cache_available(
            request, num_computed_tokens, local_cache_hashes=local_cache_hashes
        )

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        cache_manager = self.encoder_cache_manager
        connector = self.ec_connector
        eviction_snapshot: AbstractContextManager[None] = nullcontext()
        if (
            isinstance(cache_manager, RBLNEncoderCacheManager)
            and isinstance(connector, RblnECCPUConnector)
            and request.ec_transfer_params
        ):
            eviction_snapshot = cache_manager.eviction_snapshot(request)
        with eviction_snapshot:
            (
                encoder_inputs_to_schedule,
                adjusted_num_new_tokens,
                adjusted_encoder_compute_budget,
                external_load_encoder_input,
                duplicate_encoder_inputs,
            ) = super()._try_schedule_encoder_inputs(
                request,
                num_computed_tokens,
                num_new_tokens,
                encoder_compute_budget,
                shift_computed_tokens,
            )
        # NOTE(RBLN): upstream skips EC saves on runner-cache hits.
        # Reserve saves for outputs missing from the shared-memory cache.
        if (
            isinstance(connector, RblnECCPUConnector)
            and connector.is_producer
            and not self.is_encoder_decoder
            and adjusted_num_new_tokens > 0
        ):
            window_end = (
                num_computed_tokens + adjusted_num_new_tokens + shift_computed_tokens
            )
            for i, feature in enumerate(request.mm_features):
                pos = feature.mm_position
                if (
                    pos.offset >= window_end
                    or pos.offset + pos.length <= num_computed_tokens
                ):
                    continue
                cached_num_embeds = (
                    self.encoder_cache_manager.get_cached_num_encoder_embeds(request, i)
                )
                if cached_num_embeds == request.get_num_encoder_embeds(i):
                    connector.update_state_after_cache_hit(request, i)
        if not (
            encoder_inputs_to_schedule
            and connector is not None
            and connector.is_consumer
            and not connector.is_producer
        ):
            return (
                encoder_inputs_to_schedule,
                adjusted_num_new_tokens,
                adjusted_encoder_compute_budget,
                external_load_encoder_input,
                duplicate_encoder_inputs,
            )
        # NOTE(RBLN): an EC consumer compiles no vision encoder, so an image the
        # connector cannot supply fails the request; upstream encodes it locally.
        # update_from_output() fails every request in encoder_cache_mismatch_reqs.
        logger.error(
            "EC consumer: request %s has an image the EC connector cannot supply, "
            "and this instance compiles no vision encoder; failing the request.",
            request.request_id,
        )
        self.encoder_cache_mismatch_reqs.add(request.request_id)
        return [], 0, encoder_compute_budget, [], []

    def _fits_first_decode_step(
        self,
        request: Request,
        new_computed_blocks: KVCacheBlocks,
        *,
        num_new_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_encoder_tokens: int,
        num_lookahead_tokens: int,
    ) -> bool:
        """Whether the free blocks hold ``request`` through its first spec
        decode step: the sampled and draft tokens after the prompt, plus the
        lookahead. Without spec decode, through the prompt.

        An admitted prefill runs alone to completion (no mixed batching), so it
        must not be admitted short of that step: it would preempt itself there
        and its re-admission would evict the decodes again. The full-sequence
        gate in ``allocate_slots`` counts the prompt alone; this is the same
        count carried through that step, plus the block an align-mode Mamba
        group holds on top of that count while a chunk crosses its block
        boundary: the chunk reads the previous block's state into a new block,
        and the previous one is released only on the next chunk.
        """
        if not (self.num_spec_tokens or self.need_mamba_block_aligned_split):
            return True
        manager = self.kv_cache_manager
        hit_blocks = list(new_computed_blocks.blocks)
        for group_id in manager.retained_hit_group_ids:
            hit_blocks[group_id] = hit_blocks[group_id][
                : cdiv(
                    num_new_local_computed_tokens + num_external_computed_tokens,
                    manager.coordinator.single_type_managers[group_id].block_size,
                )
            ]
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_local_computed_tokens
        )
        num_tokens_main_model = (
            min(request.num_tokens + 1 + self.num_spec_tokens, self.max_model_len)
            if self.num_spec_tokens
            else request.num_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )
        num_blocks = manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(
                num_tokens_main_model + num_lookahead_tokens, self.max_model_len
            ),
            new_computed_blocks=tuple(hit_blocks),
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=total_computed_tokens,
            num_local_computed_tokens=num_local_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
            apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )
        if self.need_mamba_block_aligned_split:
            num_blocks += sum(
                isinstance(group.kv_cache_spec, MambaSpec)
                and total_computed_tokens // group.kv_cache_spec.block_size
                != (num_tokens_main_model - 1) // group.kv_cache_spec.block_size
                # A free hit block is the previous block, already counted above
                # as an evictable hit.
                and not (hit and hit[-1].ref_cnt == 0 and not hit[-1].is_null)
                for group, hit in zip(
                    self.kv_cache_config.kv_cache_groups, hit_blocks, strict=True
                )
            )
        watermark_blocks = manager.watermark_blocks if self.running else 0
        return num_blocks + watermark_blocks <= manager.block_pool.get_num_free_blocks()

    def _try_sub_block_match(
        self,
        request: Request,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> tuple[SubBlockMatch | None, int]:
        """Discover a sub-block match and arbitrate against a KV connector.

        Returns ``(match, extra_tokens)``.
        When *match* is not ``None`` the caller must later pass it to
        ``kv_cache_manager.apply_sub_block_match`` or
        ``kv_cache_manager.release_sub_block_match``.
        """
        if not isinstance(self.kv_cache_manager, RBLNKVCacheManager):
            return None, 0

        match = self.kv_cache_manager.get_computed_blocks_sub_block(
            request, num_local_computed_tokens
        )
        if match is not None and match.num_tokens >= num_external_computed_tokens:
            # sub-block wins on ties (local copy is cheaper than remote load)
            return match, match.num_tokens

        # Connector provides better coverage, or no sub-block match at all.
        if match is not None:
            self.kv_cache_manager.release_sub_block_match(match)
        return None, 0

    def _release_sub_block_match(self, match: SubBlockMatch | None) -> None:
        """Unpins the source blocks ``match`` pinned at lookup."""
        if match is not None:
            assert isinstance(self.kv_cache_manager, RBLNKVCacheManager)
            self.kv_cache_manager.release_sub_block_match(match)


class RBLNAsyncScheduler(RBLNScheduler, AsyncScheduler):
    """RBLNScheduler with async-scheduling (optimistic) semantics.

    Plain RBLNScheduler can't fill the engine's batch_queue: schedule(N+1)
    sizes a running decode request as num_tokens_with_spec +
    num_output_placeholders - num_computed_tokens, which is <= 0 until
    update_from_output(N) appends N's real token, so step N+1 and its DP gloo
    all_reduce only run after step N's output. AsyncScheduler fixes this by
    bumping num_output_placeholders at schedule time.

    RBLNScheduler defines neither _update_after_schedule nor
    _update_request_with_output, so both resolve to AsyncScheduler via the MRO
    RBLNAsyncScheduler -> RBLNScheduler -> AsyncScheduler -> Scheduler.
    """

    def schedule(self, throttle_prefills: bool = False) -> RBLNSchedulerOutput:
        # NOTE(RBLN): the engine builds a structured request's bitmask from the
        # drafts the runner holds only in a step it defers, which takes such a
        # request with an output in flight; otherwise every row after the first -1
        # placeholder allows every token. A request with nothing in flight, as after
        # sitting out a prefill step, therefore decodes one token without drafts.
        for request in self.running:
            if request.use_structured_output and not request.num_output_placeholders:
                request.spec_token_ids = []
        return super().schedule(throttle_prefills)
