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
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.model_executor.model_loader.utils import get_model_architecture
from vllm.model_executor.models.interfaces import supports_multimodal_embeddings
from vllm.outputs import RequestError
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import (
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.sched.request_queue import RequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.utils import record_function_or_nullcontext

from vllm_rbln.config import RBLNConfig
from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
    RblnECCPUConnector,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import iter_kv_connectors
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.core.rbln_kv_cache_manager import (
    KVCacheCopyOp,
    RBLNKVCacheManager,
    SubBlockMatch,
)
from vllm_rbln.v1.core.utils import (
    DecodeBatchBudget,
    has_short_conv_ring,
    is_pooling,
    is_prefill,
    is_strict_kv_producer,
    should_defer_spec_step,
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

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pending_ec_rejections: dict[str, RequestError] = {}

        # schedule() does not implement these upstream paths.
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

        if self._uses_mm_encoder_lookahead():
            if self.num_prefill_lookahead != 1:
                raise NotImplementedError(
                    "Multimodal drafting requires num_prefill_lookahead_tokens=1; "
                    f"got {self.num_prefill_lookahead}. Multi-module multimodal "
                    "MTP is not supported."
                )
            # One-token lookahead can add a whole encoder item beyond the
            # target window; retain an additional compute/cache allowance.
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
                self.num_prefill_lookahead,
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
        self._is_pooling = is_pooling(self.vllm_config)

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
            if not is_prefill(
                r, strict_kv_producer=self._strict_kv_producer, pooling=self._is_pooling
            )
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
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        # NOTE(RBLN): The runner reads this step's phase off this dict
        # (step_is_prefill), which holds because a step is never mixed -- all
        # decodes, or a lone prefill. Four guards keep it that way:
        #   (A) the running loop schedules a trailing prefill alone;
        #   (B) that prefill then skips the waiting loop;
        #   (C) a waiting prefill defers once anything else is admitted;
        #   (D) an admitted waiting prefill evicts the decode batch.
        # Relaxing any of (A)-(D), or clamping a prefill chunk to a single token,
        # breaks that read; see the step-phase section in v1/core/utils.py for
        # what it would cost.
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        # Encoder-related.
        scheduled_encoder_inputs: dict[str, list[int]] = {}
        encoder_compute_budget = self.max_num_encoder_input_tokens
        # Spec decode-related.
        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # Whether any scheduled request has a synchronous connector KV load.
        has_sync_kv_loads = False

        # For logging.
        scheduled_timestamp = time.monotonic()

        self.kv_cache_manager.new_step_starts()

        # NOTE(RBLN): Per-step decode-batch admission budget shared by the
        # running loop and the waiting-loop remote-KV promotion. can_admit()
        # enforces the hard cap (max_num_seqs // pp == compiled bucket ceiling)
        # plus a ceil(demand/pp) soft cap that spreads decodes across
        # microbatches. At pp == 1 the soft cap == demand (a no-op), so this is
        # exactly the old `len(scheduled_running_reqs) >= max_num_seqs` gate.
        decode_budget = DecodeBatchBudget.for_step(
            max_num_seqs=self.max_num_running_reqs,
            pipeline_parallel_size=self._pp_size,
            demand=self._decode_demand(),
        )

        # First, schedule the RUNNING requests.
        # NOTE(RBLN): Prioritize prefill requests. Given our constraint that the prefill
        # batch size fixed to 1 if any prefill request is running there must be exactly
        # one at the end of the list.
        # Guard (A) of the no-mixed-batching invariant; see the step-phase
        # section in v1/core/utils.py.
        req_index = (
            len(self.running) - 1
            if self.running
            and is_prefill(
                self.running[-1],
                strict_kv_producer=self._strict_kv_producer,
                pooling=self._is_pooling,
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

            ec_computed_tokens = (
                request.num_computed_tokens - request.num_output_placeholders
            )
            if self._should_skip_for_ec_cache(
                request, ec_computed_tokens
            ) or self._ec_transfer_pending(request, ec_computed_tokens):
                req_index += 1
                continue

            num_new_tokens = (
                request.num_tokens_with_spec
                + request.num_output_placeholders
                - request.num_computed_tokens
            )
            # NOTE(RBLN): Under sync-scheduling PP + spec decode, defer a step
            # with no reconciled base (anchor) token yet -- num_computed_tokens
            # is optimistically advanced by the drafts, so the RAW num_new_tokens
            # can still be draft-inflated (drafts held) or negative (post-verify
            # overshoot). See should_defer_spec_step. Non-spec decode is untouched
            # (its no-new-tokens case is the plain `<= 0` continue below).
            if should_defer_spec_step(
                self.num_spec_tokens, request.spec_token_ids, num_new_tokens
            ):
                req_index += 1
                continue
            if 0 < self.scheduler_config.long_prefill_token_threshold < num_new_tokens:
                num_new_tokens = self.scheduler_config.long_prefill_token_threshold
            num_new_tokens = min(num_new_tokens, self._prefill_chunk_size, token_budget)

            # Make sure the input position does not exceed the max model len.
            # This is necessary when using spec decoding.
            num_new_tokens = min(
                num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
            )

            # Cut before scheduling encoder inputs, so that only the items this
            # chunk overlaps are scheduled.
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
                    shift_computed_tokens=self.num_prefill_lookahead,
                )

            if self.need_mamba_block_aligned_split:
                num_new_tokens = self._mamba_block_aligned_split(
                    request, num_new_tokens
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
                        # NOTE(RBLN): Cache blocks only after scheduling is finalized.
                        delay_cache_blocks=True,
                    )

                    if new_blocks is not None:
                        # The request can be scheduled.
                        break

                    # The request cannot be scheduled.
                    # Preempt the lowest-priority request.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        preempted_req = max(
                            self.running,
                            key=lambda r: (r.priority, r.arrival_time),
                        )
                        self.running.remove(preempted_req)
                        if preempted_req in scheduled_running_reqs:
                            preempted_req_id = preempted_req.request_id
                            scheduled_running_reqs.remove(preempted_req)
                            # NOTE(RBLN): the victim was admitted just below its
                            # append; un-admit it so the stale (over)count does
                            # not make can_admit() stop admitting early.
                            decode_budget.discard()
                            token_budget += num_scheduled_tokens.pop(preempted_req_id)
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
                            req_index -= 1
                    else:
                        preempted_req = self.running.pop()

                    self._preempt_request(preempted_req, scheduled_timestamp)
                    preempted_reqs.append(preempted_req)
                    if preempted_req == request:
                        # No more request to preempt. Cannot schedule this request.
                        break

            if new_blocks is None:
                # Cannot schedule this request.
                break

            # Schedule the request.
            scheduled_running_reqs.append(request)
            # NOTE(RBLN): every scheduled running req joins this step's decode
            # batch; admit() keeps the shared budget's count == batch size so the
            # can_admit() gate (this loop's end and the waiting loop) stops at cap.
            decode_budget.admit()
            request_id = request.request_id
            req_to_new_blocks[request_id] = new_blocks
            num_scheduled_tokens[request_id] = num_new_tokens
            token_budget -= num_new_tokens
            req_index += 1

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

            # NOTE(RBLN): hold the running decode batch within the shared budget
            # -- the compiled ceiling (max_num_seqs // pp) and the ceil(demand/pp)
            # spreading cap -- to keep the PP stages balanced (avoid bubbles).
            if not decode_budget.can_admit():
                break

        # Record the LoRAs in scheduled_running_reqs
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        # Next, schedule the WAITING requests.
        # NOTE(RBLN): We do not attempt to schedule a new prefill request when a running
        # prefill request is already scheduled.
        # Guard (B) of the no-mixed-batching invariant; see the step-phase
        # section in v1/core/utils.py.
        if (
            not preempted_reqs
            and self._pause_state == PauseState.UNPAUSED
            and not (
                scheduled_running_reqs
                and is_prefill(
                    scheduled_running_reqs[0],
                    strict_kv_producer=self._strict_kv_producer,
                    pooling=self._is_pooling,
                )
            )
        ):
            # NOTE(RBLN): refresh the token budget to determine whether we can schedule
            # new prefill requests into the running batch.
            prefill_token_budget = self.max_num_scheduled_tokens

            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()

            def skip_request(from_queue: RequestQueue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                if self._holds_kv_blocks(request_to_skip):
                    step_skipped_kv_holding.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            sub_block_match = None
            no_sub_block_req_id: str | None = None

            while token_budget > 0:
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                if num_running >= self.max_num_active_reqs:
                    break

                request_queue = self.kv_holding_waiting or self.waiting
                if not request_queue:
                    break

                request = request_queue.peek_request()
                request_id = request.request_id

                # NOTE(RBLN): gate every waiting admission by the shared decode
                # budget so running + waiting stay within the compiled shape
                # (max_num_seqs // pipeline_parallel_size). It rarely gates a
                # prefill (this P/D-disagg target's waiting queue holds remote-KV
                # decodes); when it does, the prefill just waits a few steps for a
                # slot -- a trade, not a deadlock. Soft cap: remote-KV only.
                apply_soft_cap = request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                if not decode_budget.can_admit(apply_soft_cap=apply_soft_cap):
                    break

                if not self._handle_blocked_waiting_request(request):
                    skip_request(request_queue)
                    continue

                # Check that adding the request still respects the max_loras
                # constraint.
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
                    did_prefix_cache_lookup = True
                    # Get locally-cached tokens (full-block matches only).
                    (
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                        # Junction to pin (Marconi-style APC) so its
                        # sparse-retention state (Mamba block / sliding-window
                        # tail) survives retention and serves a later hit; 0
                        # if no uncached shared prefix was detected.
                        request.shared_prefix_boundary,
                    ) = self.kv_cache_manager.get_computed_blocks(request)

                    # Get externally-cached tokens if using a KVConnector.
                    if self.connector is not None:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                request, num_new_local_computed_tokens
                            )
                        )

                        if ext_tokens is None:
                            # The request cannot be scheduled because
                            # the KVConnector couldn't determine
                            # the number of matched tokens.
                            skip_request(request_queue)
                            continue

                        request.num_external_computed_tokens = ext_tokens
                        num_external_computed_tokens = ext_tokens

                        connector_prefix_cache_queries = (
                            request.num_tokens - num_new_local_computed_tokens
                        )
                        connector_prefix_cache_hits = num_external_computed_tokens

                    # NOTE(RBLN): Arbitrate between sub-block match and KV connector.
                    # Skipped on a preemption resume: the query above fixed the
                    # resume point at the block-aligned local count (LMCache
                    # asserts on it) and the connector contract allows no second
                    # query to move it.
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
                        # Cancel the KV connector match in favor of the sub-block match
                        request.num_external_computed_tokens = 0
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

                    if self._should_skip_for_ec_cache(
                        request, num_computed_tokens
                    ) or self._ec_transfer_pending(request, num_computed_tokens):
                        # The next request can overwrite this match.
                        if sub_block_match is not None:
                            assert isinstance(self.kv_cache_manager, RBLNKVCacheManager)
                            self.kv_cache_manager.release_sub_block_match(
                                sub_block_match
                            )
                            sub_block_match = None
                        skip_request(request_queue)
                        continue

                    # Track first scheduled prefill, not post-preemption repeat prefills
                    if request.prefill_stats is not None:
                        assert num_computed_tokens <= request.num_prompt_tokens
                        request.prefill_stats.set(
                            num_prompt_tokens=request.num_prompt_tokens,
                            # Sub-block hits are local prefix cache hits: the
                            # tokens are copied, not recomputed.
                            num_local_cached_tokens=(
                                num_new_local_computed_tokens + num_sub_block_tokens
                            ),
                            num_external_cached_tokens=num_external_computed_tokens,
                        )
                else:
                    # KVTransfer: WAITING reqs have num_computed_tokens > 0
                    # after async KV recvs are completed.
                    new_computed_blocks = self.kv_cache_manager.empty_kv_cache_blocks
                    num_new_local_computed_tokens = 0
                    num_computed_tokens = request.num_computed_tokens

                    if self._should_skip_for_ec_cache(
                        request, num_computed_tokens
                    ) or self._ec_transfer_pending(request, num_computed_tokens):
                        skip_request(request_queue)
                        continue

                encoder_inputs_to_schedule = None
                external_load_encoder_input = []
                duplicate_encoder_inputs = []
                new_encoder_compute_budget = encoder_compute_budget

                if load_kv_async:
                    # KVTransfer: loading remote KV, do not allocate for new work.
                    assert num_external_computed_tokens > 0
                    num_new_tokens = 0
                else:
                    # Number of tokens to be scheduled.
                    # We use `request.num_tokens` instead of
                    # `request.num_prompt_tokens` to consider the resumed
                    # requests, which have output tokens.
                    num_new_tokens = request.num_tokens - num_computed_tokens
                    threshold = self.scheduler_config.long_prefill_token_threshold
                    if 0 < threshold < num_new_tokens:
                        num_new_tokens = threshold
                    num_new_tokens = min(num_new_tokens, self._prefill_chunk_size)

                    # chunked prefill has to be enabled explicitly to allow
                    # pooling requests to be chunked
                    if (
                        not self.scheduler_config.enable_chunked_prefill
                        and num_new_tokens > token_budget
                    ):
                        # If chunked_prefill is disabled,
                        # we can stop the scheduling here.
                        break

                    # NOTE(RBLN): Use prefill_token_budget instead of
                    # token_budget. Running decode requests may have already
                    # consumed part of token_budget, but they will be kicked
                    # out when this new prefill is scheduled (see the
                    # "disable mixed batching" block below), restoring the
                    # full budget. Using token_budget here would clip the
                    # first prefill chunk short (e.g. 127 instead of 128).
                    num_new_tokens = min(num_new_tokens, prefill_token_budget)
                    assert num_new_tokens > 0

                    if is_prefill(
                        request,
                        strict_kv_producer=self._strict_kv_producer,
                        pooling=self._is_pooling,
                    ) and (
                        len(scheduled_new_reqs) > 0 or len(scheduled_resumed_reqs) > 0
                    ):
                        # NOTE(RBLN): Only a request that will run as a LOCAL prefill
                        # (lone, num_reqs == 1, via the no-mixed-batching eviction
                        # below) needs deferring. A decode-ready request (not
                        # is_prefill) instead joins the decode batch at the block
                        # below and is fine to co-schedule. Defer this prefill
                        # because a decode-ready request was already admitted this
                        # step -- in scheduled_new_reqs (status WAITING) or
                        # scheduled_resumed_reqs (status PREEMPTED) -- and the
                        # eviction only clears scheduled_running_reqs, so running a
                        # local prefill now would illegally mix it with those decode
                        # reqs. Left un-popped at the queue head, re-tried next step.
                        # Guard (C) of the no-mixed-batching invariant
                        # (see the step-phase section in v1/core/utils.py).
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
                            shift_computed_tokens=self.num_prefill_lookahead,
                        )
                        if num_new_tokens == 0:
                            if request_id in self._pending_ec_rejections:
                                if sub_block_match is not None:
                                    assert isinstance(
                                        self.kv_cache_manager, RBLNKVCacheManager
                                    )
                                    self.kv_cache_manager.release_sub_block_match(
                                        sub_block_match
                                    )
                                    sub_block_match = None
                                skip_request(request_queue)
                                continue
                            # The request cannot be scheduled.
                            break

                # NOTE(RBLN): an async remote load computes no chunk this step, so
                # the split would clip its 0 tokens to 0 and break before
                # allocation, leaving the request in WAITING forever.
                if self.need_mamba_block_aligned_split and not load_kv_async:
                    num_new_tokens = self._mamba_block_aligned_split(
                        request,
                        num_new_tokens,
                        num_new_local_computed_tokens,
                        num_external_computed_tokens,
                    )
                    if num_new_tokens == 0:
                        break

                # Handles an edge case when P/D Disaggregation
                # is used with Spec Decoding where an
                # extra block gets allocated which
                # creates a mismatch between the number
                # of local and remote blocks.
                limit_lookahead_tokens = load_kv_async and self.use_eagle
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

                # NOTE(RBLN): before the admission check and allocate_slots,
                # whose get_num_blocks_to_allocate counts the boundary block
                # noted here.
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
                    num_lookahead_tokens=effective_lookahead_tokens,
                ):
                    new_blocks = self.kv_cache_manager.allocate_slots(
                        request,
                        # Sub-block tokens count as tokens to compute, never as
                        # computed: upstream contracts the computed count to
                        # len(new_computed_blocks) * block_size, and a count that
                        # is not block-aligned tells it the tail block is shared,
                        # so it CoWs a block we never handed it. Only the sum is
                        # used.
                        num_new_tokens + num_sub_block_tokens,
                        num_new_computed_tokens=num_new_local_computed_tokens,
                        new_computed_blocks=new_computed_blocks,
                        num_lookahead_tokens=effective_lookahead_tokens,
                        num_external_computed_tokens=num_external_computed_tokens,
                        num_encoder_tokens=num_encoder_tokens,
                        # NOTE(RBLN): Cache blocks only after scheduling is
                        # finalized.
                        delay_cache_blocks=True,
                        has_scheduled_reqs=bool(self.running),
                        # NOTE(RBLN): Even when chunked prefill is enabled, we
                        # should schedule a new prefill request only if there is
                        # enough KV cache space to accommodate the full token
                        # count.
                        full_sequence_must_fit=True,
                    )

                if new_blocks is None:
                    # The request cannot be scheduled.

                    # NOTE: we need to untouch the request from the encode cache
                    # manager
                    if request.has_encoder_inputs:
                        self.encoder_cache_manager.free(request)

                    # NOTE(RBLN): a match pins its source block from the lookup
                    # on. When only the match holds it, the pin took it out of
                    # the free queue, so the request may fit without the match;
                    # retry it, since dropping the match also reopens the
                    # connector arbitration above.
                    if sub_block_match is not None:
                        frees_a_block = any(
                            gm.src_block.ref_cnt == 1
                            for gm in sub_block_match.group_matches
                        )
                        self.kv_cache_manager.release_sub_block_match(sub_block_match)
                        sub_block_match = None
                        if frees_a_block:
                            no_sub_block_req_id = request_id
                            continue
                    break

                # NOTE(RBLN): Apply sub-block match now that blocks are
                # allocated (the destination block exists).
                if sub_block_match is not None:
                    self.kv_cache_manager.apply_sub_block_match(sub_block_match)
                    sub_block_match = None

                # KVTransfer: the connector uses this info to determine
                # if a load is needed. Note that
                # This information is used to determine if a load is
                # needed for this request.
                if self.connector is not None:
                    self.connector.update_state_after_alloc(
                        request,
                        self.kv_cache_manager.get_blocks(request_id),
                        num_external_computed_tokens,
                    )
                    if (
                        self.connector_prefix_cache_stats is not None
                        and connector_prefix_cache_queries != 0
                    ):
                        self.connector_prefix_cache_stats.record(
                            num_tokens=connector_prefix_cache_queries,
                            num_hits=connector_prefix_cache_hits,
                            preempted=request.num_preemptions > 0,
                        )

                # Record at admission so unscheduled lookups are not counted.
                if did_prefix_cache_lookup:
                    self.kv_cache_manager.record_prefix_cache_stats(
                        request, num_new_local_computed_tokens + num_sub_block_tokens
                    )

                if load_kv_async:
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
                if request.status == RequestStatus.WAITING:
                    scheduled_new_reqs.append(request)
                elif request.status == RequestStatus.PREEMPTED:
                    scheduled_resumed_reqs.append(request)
                else:
                    raise RuntimeError(f"Invalid request status: {request.status}")

                if self.lora_config and request.lora_request:
                    scheduled_loras.add(request.lora_request.lora_int_id)
                req_to_new_blocks[request_id] = self.kv_cache_manager.get_blocks(
                    request_id
                )
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                request.num_computed_tokens = num_computed_tokens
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

                if not is_prefill(
                    request,
                    strict_kv_producer=self._strict_kv_producer,
                    pooling=self._is_pooling,
                ):
                    # NOTE(RBLN): A decode-ready request joins the decode batch
                    # here, regardless of how it became decode-ready -- a FULL
                    # remote-KV match promoted from WAITING_FOR_REMOTE_KVS, a full
                    # local/sync prefix-cache match, etc. (A PARTIAL match leaves a
                    # local remainder prefill -> still is_prefill -> falls through to
                    # the no-mixed-batching eviction block below and runs as a lone
                    # prefill, reaching decode via the running loop on a later step.)
                    #
                    # On a decoding role is_prefill is False only at
                    # num_computed == num_tokens - 1, so num_new_tokens == 1 given
                    # the earlier `assert num_new_tokens > 0`. A producer widens
                    # is_prefill past this branch and never arrives. Sanity check.
                    assert num_new_tokens == 1, (
                        f"decode-ready request {request_id} has "
                        f"num_new_tokens={num_new_tokens} (expected 1)."
                    )
                    # NOTE(RBLN): this decode-ready request has just joined the
                    # decode batch (any route -- full remote-KV match or full
                    # local prefix-cache match), so count it against the shared
                    # per-step cap. A PARTIAL remote-KV match stays is_prefill
                    # (not here) and is counted via the running loop next step.
                    decode_budget.admit()
                    # The scheduled new request is added as a decoding-phase req, so
                    # we can continue to schedule the next request.
                    continue

                # NOTE(RBLN): admit this prefill by evicting all scheduled running
                # reqs and running it alone (no mixed batching); they rejoin as
                # decodes next step (or once its prefill finishes).
                # Guard (D) of the no-mixed-batching invariant; see the step-phase
                # section in v1/core/utils.py.
                for req in scheduled_running_reqs:
                    evicted_delta = req_to_new_blocks.pop(req.request_id)
                    num_scheduled_tokens.pop(req.request_id)
                    req.spec_token_ids = scheduled_spec_decode_tokens.pop(
                        req.request_id, []
                    )
                    scheduled_encoder_inputs.pop(req.request_id, None)

                    self._add_pending_runner_block_delta(req.request_id, evicted_delta)

                scheduled_running_reqs.clear()
                # NOTE(RBLN): the decode batch was just evicted to make room for
                # a prefill (no mixed batching); zero the admission count so the
                # budget tracks the now-empty batch.
                decode_budget.reset()
                token_budget = prefill_token_budget

                # NOTE(RBLN): we restrict the prefill batch size to 1 for now.
                break

            # NOTE(RBLN): Release any un-applied sub-block match from a
            # break path (budget exhausted, allocation failure, etc.).
            if sub_block_match is not None:
                assert isinstance(self.kv_cache_manager, RBLNKVCacheManager)
                self.kv_cache_manager.release_sub_block_match(sub_block_match)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)

        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        assert total_num_scheduled_tokens <= self.max_num_scheduled_tokens

        assert token_budget >= 0
        assert len(self.running) <= self.max_num_running_reqs
        # Since some requests in the RUNNING queue may not be scheduled in
        # this step, the total number of scheduled requests can be smaller than
        # len(self.running).
        assert len(scheduled_new_reqs) + len(scheduled_resumed_reqs) + len(
            scheduled_running_reqs
        ) <= len(self.running)

        # NOTE(RBLN): All allocate_slots calls above used delay_cache_blocks=True
        # so that scheduling decisions (per-request spec decode boundary clamp,
        # prefill kicking out running decodes) can adjust token counts without
        # needing to undo premature caching. Now that scheduling is finalized,
        # cache blocks and schedule sub-block indexing for all scheduled requests.
        for req in itertools.chain(
            scheduled_running_reqs, scheduled_new_reqs, scheduled_resumed_reqs
        ):
            self.kv_cache_manager.cache_blocks(
                req,
                # Cap at req.num_tokens to exclude unverified spec decode
                # draft tokens, matching the upstream allocate_slots behavior.
                min(
                    req.num_computed_tokens + num_scheduled_tokens[req.request_id],
                    req.num_tokens,
                ),
            )
            if isinstance(self.kv_cache_manager, RBLNKVCacheManager):
                self.kv_cache_manager.schedule_sub_block_indexing(req)

        # NOTE(RBLN): Reconcile block deltas already committed in the KV cache
        # manager but not yet delivered to the model runner.
        self._drain_pending_runner_block_deltas(
            scheduled_running_reqs,
            req_to_new_blocks,
        )

        # Construct the scheduler output.
        # A resumed request is sent in full, as a new one: its blocks were freed
        # and its runner state dropped at preemption.
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids(),
                req.prefill_token_ids,
                uses_mrope=self.model_uses_mrope,
            )
            for req in itertools.chain(scheduled_new_reqs, scheduled_resumed_reqs)
        ]

        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        new_block_ids_to_zero = (
            (self.kv_cache_manager.take_new_block_ids() or None)
            if self.needs_kv_cache_zeroing
            else None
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

        scheduler_output = RBLNSchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs=scheduled_encoder_inputs,
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=self.encoder_cache_manager.get_freed_mm_hashes(),
            new_block_ids_to_zero=new_block_ids_to_zero,
            has_sync_kv_loads=has_sync_kv_loads,
            kv_cache_block_copies=kv_cache_block_copies or None,
        )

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
            meta: KVConnectorMetadata = self.connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.kv_connector_metadata = meta

        # Build the connector meta for ECConnector
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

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

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        result = super()._update_request_with_output(request, new_token_ids, is_stale)
        if (
            isinstance(
                self.kv_cache_manager.coordinator, RBLNDeepseekV4CacheCoordinator
            )
            and self.num_prefill_lookahead
            and not is_stale
            and request.num_computed_tokens - request.num_in_flight_tokens
            == request.num_prompt_tokens
        ):
            # The final prompt hash needs the first confirmed generated token.
            self.kv_cache_manager.cache_blocks(request, request.num_prompt_tokens)
        return result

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
        rejections = self._pending_ec_rejections
        self._pending_ec_rejections = {}
        rejected = self.finish_requests(rejections, RequestStatus.FINISHED_ERROR)
        result = super().update_from_output(scheduler_output, model_runner_output)
        for request in rejected:
            batch = result.setdefault(request.client_index, EngineCoreOutputs())
            batch.outputs.append(
                EngineCoreOutput(
                    request_id=request.request_id,
                    new_token_ids=[],
                    finish_reason=request.get_finished_reason(),
                    events=request.take_events(),
                    trace_headers=request.trace_headers,
                    error=rejections[request.request_id],
                )
            )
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

    def _should_skip_for_ec_cache(
        self, request: Request, num_computed_tokens: int
    ) -> bool:
        connector = self.ec_connector
        if not isinstance(connector, RblnECCPUConnector) or not request.mm_features:
            return False

        remaining_hashes = {
            feature.identifier
            for feature in request.mm_features
            if feature.mm_position.offset + feature.mm_position.length
            > num_computed_tokens
        }
        if not remaining_hashes:
            return False

        cached: set[str] = set()
        if not connector.is_producer:
            cached = self._ec_runner_cache_hits(request, num_computed_tokens)
            cached.update(
                feature.identifier
                for feature in request.mm_features
                if feature.identifier not in remaining_hashes
            )
        # 1. Reject requests that cannot fit even in an empty EC cache.
        error = connector.get_cache_capacity_error(request, worker_cache_hashes=cached)
        if error is not None:
            logger.error(error.message)
            self._pending_ec_rejections[request.request_id] = error
            return True

        # 2. Defer producers when space is temporarily short to avoid reserving
        #    blocks for only some of the request's outputs.
        return connector.is_producer and not connector.can_allocate_request(request)

    def _ec_transfer_pending(self, request: Request, num_computed_tokens: int) -> bool:
        connector = self.ec_connector
        if (
            not isinstance(connector, RblnECCPUConnector)
            or not isinstance(self.encoder_cache_manager, RBLNEncoderCacheManager)
            or not request.mm_features
        ):
            return super()._ec_transfer_pending(request, num_computed_tokens)
        return not connector.ensure_cache_available(
            request,
            num_computed_tokens,
            local_cache_hashes=self._ec_runner_cache_hits(request, num_computed_tokens),
        )

    def _ec_runner_cache_hits(
        self, request: Request, num_computed_tokens: int
    ) -> set[str]:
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
        return local_cache_hashes

    def _allocate_encoder_inputs(
        self, request: Request, input_ids: list[int], duplicate_input_ids: list[int]
    ) -> None:
        connector = self.ec_connector
        protection = (
            connector.protect_cache_entries(f.identifier for f in request.mm_features)
            if isinstance(connector, RblnECCPUConnector) and connector.is_producer
            else nullcontext()
        )
        with protection:
            super()._allocate_encoder_inputs(request, input_ids, duplicate_input_ids)

    def _uses_mm_encoder_lookahead(self) -> bool:
        if not self.num_prefill_lookahead:
            return False
        # Target model: MM inputs enabled by the serving configuration.
        if not self.vllm_config.model_config.supports_multimodal_inputs:
            return False
        spec = self.vllm_config.speculative_config
        assert spec is not None
        draft_cls, _ = get_model_architecture(spec.draft_model_config)
        # Draft model: support for externally supplied MM embeddings.
        return supports_multimodal_embeddings(draft_cls)

    def _try_schedule_encoder_inputs(
        self,
        request: Request,
        num_computed_tokens: int,
        num_new_tokens: int,
        encoder_compute_budget: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[int], int, int, list[int], list[int]]:
        if shift_computed_tokens and not self._uses_mm_encoder_lookahead():
            shift_computed_tokens = 0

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
            with connector.protect_cache_entries(
                f.identifier for f in request.mm_features
            ):
                for i, feature in enumerate(request.mm_features):
                    pos = feature.mm_position
                    if (
                        pos.offset >= window_end
                        or pos.offset + pos.length <= num_computed_tokens
                    ):
                        continue
                    cached_num_embeds = (
                        self.encoder_cache_manager.get_cached_num_encoder_embeds(
                            request, i
                        )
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
        error = RequestError(
            code="ec_encoder_output_unavailable",
            message=(
                "The EC connector could not supply the required encoder outputs, "
                "and this consumer has no local encoder."
            ),
            retryable=True,
        )
        logger.error("EC request %s: %s", request.request_id, error.message)
        self._pending_ec_rejections[request.request_id] = error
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


class RBLNAsyncScheduler(RBLNScheduler, AsyncScheduler):
    """RBLNScheduler with async-scheduling (optimistic) semantics.

    Plain RBLNScheduler can't fill the engine's batch_queue: schedule(N+1)
    sizes a running decode request as num_tokens_with_spec +
    num_output_placeholders - num_computed_tokens, which is <= 0 until
    update_from_output(N) appends N's real token, so step N+1 and its DP gloo
    all_reduce only run after step N's output. AsyncScheduler fixes this by
    bumping num_output_placeholders at schedule time.

    Empty by design: RBLNScheduler defines neither _update_after_schedule nor
    _update_request_with_output, so both resolve to AsyncScheduler via the MRO
    RBLNAsyncScheduler -> RBLNScheduler -> AsyncScheduler -> Scheduler.
    """
