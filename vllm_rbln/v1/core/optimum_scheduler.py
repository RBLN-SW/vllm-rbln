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

import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory
from vllm.distributed.kv_events import EventPublisherFactory
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalRegistry
from vllm.outputs import RequestError
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.core.sched.request_queue import (
    RequestQueue,
    SchedulingPolicy,
    create_request_queue,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreEventType, EngineCoreOutput, EngineCoreOutputs
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.metrics.perf import ModelMetrics
from vllm.v1.metrics.stats import KV_FETCH_STAGES, PrefixCacheStats
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.utils import record_function_or_nullcontext

from vllm_rbln.config import OptimumRBLNConfig
from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
    RblnECCPUConnector,
)
from vllm_rbln.logger import init_logger
from vllm_rbln.utils.optimum import get_ec_cache_requirements
from vllm_rbln.v1.core.optimum_kv_cache_manager import RBLNKVCacheManager

logger = init_logger(__name__)


@dataclass
class RBLNSchedulerOutput(SchedulerOutput):
    """
    block_table_dict: dict[str, torch.Tensor]
        Mapping from request ID to outer block table tensor
        for both prefill and decode.
    cached_block_table: list[int]
        List of cached outer block table entries for prefill.
    cached_length: list[int]
        List of cached lengths for each outer block for prefill.
    dummy_block: int
        The index of dummy block for padding. It is required
        if the number of requests is less than the number of batch_size
        in decode phase.
    cache_slot_id_dict: dict[str, int]
        Mapping from request ID to its cache slot id, for every
        scheduled request. The id is the request's row in the per-sequence
        on-device caches (sliding-window KV, linear-attention state), pinned
        for the request's lifetime.
    """

    block_table_dict: dict[str, torch.Tensor] = field(default_factory=dict)
    cached_block_table: list[int] = field(default_factory=list)
    cached_length: list[int] = field(default_factory=list)
    dummy_block: int | None = None
    cache_slot_id_dict: dict[str, int] = field(default_factory=dict)


class RBLNOptimumScheduler(Scheduler):
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        structured_output_manager: StructuredOutputManager,
        block_size: int,
        hash_block_size: int | None = None,
        mm_registry: MultiModalRegistry = MULTIMODAL_REGISTRY,
        include_finished_set: bool = False,
        log_stats: bool = False,
    ) -> None:
        self.vllm_config = vllm_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.lora_config = vllm_config.lora_config
        self.kv_cache_config = kv_cache_config
        self.kv_events_config = vllm_config.kv_events_config
        self.parallel_config = vllm_config.parallel_config
        self.log_stats = log_stats
        self.grammar_compile_error_reqs: dict[str, RequestError] = {}
        self.encoder_cache_mismatch_reqs: set[str] = set()
        self._pending_ec_rejections: dict[str, RequestError | None] = {}
        self.reset_preempted_req_ids: set[str] = set()
        self.observability_config = vllm_config.observability_config
        self.spec_decode_metrics_level = (
            self.observability_config.per_request_spec_decode_metrics
        )
        self.kv_metrics_collector: KVCacheMetricsCollector | None = None
        if self.observability_config.kv_cache_metrics:
            self.kv_metrics_collector = KVCacheMetricsCollector(
                self.observability_config.kv_cache_metrics_sample,
            )
        self.structured_output_manager = structured_output_manager
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder
        self.is_mm_encoder_only = vllm_config.is_mm_encoder_only
        self.model_uses_mrope = vllm_config.model_config.uses_mrope

        # include_finished_set controls whether a separate set of finished
        # request ids should be included in the EngineCoreOutputs returned
        # by update_from_outputs(). This is currently used in the multi-engine
        # case to track request lifetimes efficiently.
        self.finished_req_ids_dict: dict[int, set[str]] | None = (
            defaultdict(set) if include_finished_set else None
        )
        self.prev_step_scheduled_req_ids: set[str] = set()

        # Scheduling constraints.
        self.max_num_running_reqs = self.scheduler_config.max_num_seqs
        self.max_num_active_reqs = (
            self.scheduler_config.max_num_active_seqs
            if self.scheduler_config.max_num_active_seqs is not None
            else self.max_num_running_reqs
        )
        self.max_num_scheduled_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.enable_kv_cache_events = (
            self.kv_events_config is not None
            and self.kv_events_config.enable_kv_cache_events
        )

        # Diffusion models may not sample any tokens for a denoising step.
        self.num_sampled_tokens_per_step = (
            1 if not vllm_config.model_config.is_diffusion else 0
        )
        # Create KVConnector for the Scheduler. Note that each Worker
        # will have a corresponding KVConnector with Role=WORKER.
        # KV Connector pushes/pull of remote KVs for P/D and offloading.
        self.connector = None
        self.connector_prefix_cache_stats: PrefixCacheStats | None = None
        self.recompute_kv_load_failures = True
        # defer_block_free postpones returning a freed request's KV blocks to
        # the pool until the in-flight GPU step that may still be writing them
        # completes. The optimum path uses encoder caching but not async
        # scheduling / pipeline parallelism, so there are no overlapping
        # in-flight writes and this is never needed.
        self.defer_block_free = False
        self.kv_event_publisher = EventPublisherFactory.create(
            self.kv_events_config,
            self.parallel_config.data_parallel_rank,
        )
        self.ec_connector = None
        ec_config = self.vllm_config.ec_transfer_config
        if ec_config is not None:
            self.ec_connector = ECConnectorFactory.create_connector(
                config=self.vllm_config, role=ECConnectorRole.SCHEDULER
            )

        self._pending_free_mm_hashes: list[str] = []
        self._pending_encoder_input_ids: dict[str, set[int]] = {}
        # mm_hash -> unfinished requests using it. The worker's copy is freed
        # with the last one: an EC consumer cannot re-encode it for the rest.
        self._mm_hash_refs: Counter[str] = Counter()
        # mm_hash -> held in the worker's encoder cache: from the admission that
        # encodes or loads it until free_encoder_mm_hashes frees it.
        self._worker_mm_hashes: set[str] = set()

        num_gpu_blocks = self.cache_config.num_gpu_blocks
        assert num_gpu_blocks is not None and num_gpu_blocks > 0

        self.block_size = self.cache_config.block_size
        # req_id -> Request
        self.requests: dict[str, Request] = {}
        # req_id -> cache slot id: the request's row in the
        # per-sequence on-device caches (sliding-window KV, linear-attention
        # state). The rows are a fixed [max_num_seqs] pool; each request is
        # pinned to the lowest free row at admission and holds it until it
        # finishes or is preempted. Shipped to the worker through
        # RBLNSchedulerOutput.cache_slot_id_dict.
        self._cache_slot_ids: dict[str, int] = {}
        # Scheduling policy
        try:
            self.policy = SchedulingPolicy(self.scheduler_config.policy)
        except ValueError as e:
            raise ValueError(
                f"Unknown scheduling policy: {self.scheduler_config.policy}"
            ) from e
        # Priority queues for requests.
        self.waiting = create_request_queue(self.policy)
        self.async_kv_waiting = create_request_queue(self.policy)
        self.kv_holding_waiting = create_request_queue(self.policy)
        self.deferred_waiting: set[Request] = set()
        self.running: list[Request] = []

        # The request IDs that are finished in between the previous and the
        # current steps. This is used to notify the workers about the finished
        # requests so that they can free the cached states for those requests.
        # This is flushed at the end of each scheduling step.
        self.finished_req_ids: set[str] = set()

        # Counter for requests waiting for streaming input. Used to calculate
        # number of unfinished requests
        self.num_waiting_for_streaming_input: int = 0

        # KV Connector: requests in process of async KV loading or recving
        self.finished_recving_kv_req_ids: set[str] = set()
        self.failed_recving_kv_req_ids: set[str] = set()

        # Create the KV cache manager.
        rbln_config: OptimumRBLNConfig = self.vllm_config.additional_config
        attn_block_size = rbln_config.attn_block_size
        # gemma3/gemma4: optimum-rbln's chunked prefill touches extra KV-cache
        # slots beyond the prompt (partition-alignment + trailing chunk
        # write-extent), so `allocate_slots` must reserve them.
        archs = getattr(vllm_config.model_config.hf_config, "architectures", None) or []
        needs_chunked_prefill_pad = any("Gemma3" in a or "Gemma4" in a for a in archs)
        prefill_chunk_size = None
        image_prefill_chunk_size = None
        if needs_chunked_prefill_pad:
            prefill_chunk_size = rbln_config.single_prefill_chunk_size
            image_prefill_chunk_size = rbln_config.image_prefill_chunk_size

        # Create the KV cache manager.
        self.has_mamba_layers = kv_cache_config.has_mamba_layers
        if hash_block_size is None:
            hash_block_size = block_size
        if self.is_mm_encoder_only:
            # An encoder-only instance holds no KV cache: upstream's manager runs
            # it with no group. It never decodes, so it never preempts.
            self.kv_cache_manager = KVCacheManager(
                kv_cache_config=kv_cache_config,
                max_model_len=self.max_model_len,
                scheduler_block_size=self.block_size,
                hash_block_size=hash_block_size,
                max_in_flight_tokens=self.max_num_scheduled_tokens,
                enable_caching=self.cache_config.enable_prefix_caching,
                log_stats=self.log_stats,
                metrics_collector=self.kv_metrics_collector,
            )
        else:
            self.kv_cache_manager = RBLNKVCacheManager(
                kv_cache_config=kv_cache_config,
                max_model_len=self.max_model_len,
                scheduler_block_size=self.block_size,
                max_in_flight_tokens=self.max_num_scheduled_tokens,
                enable_caching=self.cache_config.enable_prefix_caching,
                use_eagle=False,
                log_stats=self.log_stats,
                enable_kv_cache_events=False,
                dcp_world_size=1,
                pcp_world_size=1,
                hash_block_size=hash_block_size,
                metrics_collector=self.kv_metrics_collector,
                attn_block_size=attn_block_size,
                max_num_seqs=self.max_num_running_reqs,
                is_encoder_decoder=self.is_encoder_decoder,
                prefill_chunk_size=prefill_chunk_size,
                image_prefill_chunk_size=image_prefill_chunk_size,
                needs_chunked_prefill_pad=needs_chunked_prefill_pad,
            )
        self.perf_metrics: ModelMetrics | None = None
        if self.log_stats and vllm_config.observability_config.enable_mfu_metrics:
            self.perf_metrics = ModelMetrics(vllm_config)

        if vllm_config.aux_output_config.enabled:
            raise NotImplementedError("enable_return_routed_experts is not supported.")
        self.aux_output_connector = None
        if vllm_config.model_config.return_sampling_mask:
            raise NotImplementedError("return_sampling_mask is not supported.")
        self.return_sampling_mask = False
        # Encoder-related.
        # It is not used in RBLN.
        # But for reuse original functions(e.g. free_request) in vLLM,
        # we keep it here.
        encoder_compute_budget = 0
        encoder_cache_size = 0

        # NOTE(woosuk): Here, "encoder" includes the vision encoder (and
        # projector if needed) for MM models as well as encoder-decoder
        # transformers.
        self.max_num_encoder_input_tokens = encoder_compute_budget
        # NOTE: For the models without encoder (e.g., text-only models),
        # the encoder cache will not be initialized because cache size is 0
        # for these models.
        self.encoder_cache_manager = (
            EncoderDecoderCacheManager(cache_size=encoder_cache_size)
            if self.is_encoder_decoder
            else EncoderCacheManager(cache_size=encoder_cache_size)
        )

        # Speculative decoding is not supported on the optimum path
        self.use_eagle = False
        self.num_prefill_lookahead = 0
        self.num_spec_tokens = 0
        self.num_lookahead_tokens = 0
        self.dynamic_sd_lookup: list[int] | None = None

        self.use_pp = False
        self._pause_state: PauseState = PauseState.UNPAUSED
        # In-flight requests still prefilling (prefill chunks + in-progress
        # async KV loads). Their remaining-block reservation gates async loads.
        self._inflight_prefills: set[Request] = set()
        self._parked_reservations: dict[Request, int] = {}
        self._parked_reserved_blocks = 0
        self._kv_fetch_stages = None
        self._kv_fetch_counts: dict[str, int] = dict.fromkeys(KV_FETCH_STAGES, 0)
        # Scheduler iteration counter. Drives the V2+PP+async decode-throttle
        # cadence (`next_decode_eligible_step`).
        self.current_step = 0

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
        scheduled_resumed_reqs: list[Request] = []
        scheduled_running_reqs: list[Request] = []
        preempted_reqs: list[Request] = []

        # req_to_new_block_ids: dict[str, tuple[list[int], ...]] = {}
        req_to_new_blocks: dict[str, KVCacheBlocks] = {}
        num_scheduled_tokens: dict[str, int] = {}
        token_budget = self.max_num_scheduled_tokens
        # https://github.com/vllm-project/vllm/pull/34125
        if self._pause_state == PauseState.PAUSED_ALL:
            # Do not schedule any requests when paused.
            token_budget = 0

        scheduled_spec_decode_tokens: dict[str, list[int]] = {}
        # For logging.
        scheduled_timestamp = time.monotonic()
        block_table_dict: dict[str, torch.Tensor] = {}
        cached_block_table: list[int] = []
        cached_length: list[int] = []
        dummy_block: int | None = None

        # NOTE The scheduling process is changed like below.
        # (1) vllm-rbln distinguishes
        #   between requests in the prefill and decode phases.
        #   If a request is in the prefill phase,
        #   it is given priority and processed exclusively (only one at a time).
        # (2) For (1), vllm-rbln schedules the requests WAITING -> RUNNING.
        #   In the vLLM, requests are scheduled RUNNING -> WAITING.

        req_index = 0
        # It is always empty in decode phase.
        new_computed_blocks = KVCacheBlocks(blocks=([],))
        # Record the LoRAs in scheduled_running_reqs
        # It is for checking the max_loras constraint.
        scheduled_loras: set[int] = set()
        if self.lora_config:
            scheduled_loras = set(
                req.lora_request.lora_int_id
                for req in scheduled_running_reqs
                if req.lora_request and req.lora_request.lora_int_id > 0
            )
            assert len(scheduled_loras) <= self.lora_config.max_loras

        self.kv_cache_manager.new_step_starts()

        # First, schedule the WAITING requests.
        if not preempted_reqs and self._pause_state == PauseState.UNPAUSED:
            step_skipped_waiting: deque[Request] = deque()
            step_skipped_kv_holding: deque[Request] = deque()

            def skip_request(from_queue: RequestQueue) -> None:
                request_to_skip = from_queue.pop_request()
                self.deferred_waiting.add(request_to_skip)
                if self._holds_kv_blocks(request_to_skip):
                    step_skipped_kv_holding.appendleft(request_to_skip)
                else:
                    step_skipped_waiting.appendleft(request_to_skip)

            while token_budget > 0:
                num_running = len(self.running) + self.num_waiting_for_streaming_input
                if num_running >= self.max_num_active_reqs:
                    break
                request_queue = self.kv_holding_waiting or self.waiting
                if not request_queue:
                    break
                request = request_queue.peek_request()
                request_id = request.request_id
                # NOTE(eunji): prefill request is allowed only one
                if req_index > 0:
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

                assert request.num_computed_tokens == 0

                if self._reject_on_ec_cache_capacity_exceeded(request):
                    skip_request(request_queue)
                    continue
                connector = self.ec_connector
                if (
                    connector is not None
                    and connector.is_producer
                    and request.mm_features
                ):
                    assert isinstance(connector, RblnECCPUConnector)
                    delegate = connector.connector_scheduler
                    assert delegate is not None
                    required_blocks = get_ec_cache_requirements(
                        request, connector, local_cache_hashes=self._worker_mm_hashes
                    )
                    if not delegate.can_allocate_cache(required_blocks):
                        skip_request(request_queue)
                        continue
                if self._ec_transfer_pending(request, request.num_computed_tokens):
                    skip_request(request_queue)
                    continue
                if self._lacks_encoder_outputs(request):
                    self._pending_ec_rejections[request_id] = None
                    skip_request(request_queue)
                    continue

                # Number of tokens to be scheduled.
                # We use `request.num_tokens` instead of
                # `request.num_prompt_tokens` to consider the resumed
                # requests, which have output tokens.
                num_new_tokens = request.num_tokens

                num_new_tokens = min(num_new_tokens, token_budget)
                assert num_new_tokens > 0

                new_blocks = self.kv_cache_manager.allocate_slots(
                    request,
                    num_new_tokens,
                )

                if new_blocks is None:
                    # The request cannot be scheduled.
                    break

                # Get locally-cached tokens.
                # NOTE(eunji.lee):
                # Allocation -> Caching
                # Allocate blocks before cache lookup to prevent
                # prefix-cache hit blocks from being reused for new requests,
                # which would otherwise reduce the cache hit rate.
                # This is special logic
                # because we do not touch cache-hit blocks.
                (
                    new_computed_blocks,
                    num_new_local_computed_tokens,
                    request.shared_prefix_boundary,
                ) = self.kv_cache_manager.get_computed_blocks(request)
                self.kv_cache_manager.record_prefix_cache_stats(
                    request, num_new_local_computed_tokens
                )

                # Get the cached blocks for prefix caching.
                # using new_computed_blocks, num_new_local_computed_tokens
                if self.cache_config.enable_prefix_caching:
                    (
                        cached_block_table,
                        cached_length,
                    ) = self.kv_cache_manager.get_prefix_cached_blocks(
                        request,
                        new_computed_blocks,
                        num_new_local_computed_tokens,
                    )

                    # Update the block table to the return output.
                    self.update_block_table_dict(request, block_table_dict)

                if request.prefill_stats is not None:
                    num_local_cached_tokens = sum(cached_length)
                    assert num_local_cached_tokens <= request.num_prompt_tokens
                    request.prefill_stats.set(
                        num_prompt_tokens=request.num_prompt_tokens,
                        num_local_cached_tokens=num_local_cached_tokens,
                        num_external_cached_tokens=0,
                    )

                # Request was already popped from self.waiting
                # unless it was re-added above due to new_blocks being None.
                request = request_queue.pop_request()
                self.deferred_waiting.discard(request)

                req_index += 1
                self.running.append(request)
                free_slot_ids = set(range(self.max_num_running_reqs)) - set(
                    self._cache_slot_ids.values()
                )
                self._cache_slot_ids[request_id] = min(free_slot_ids)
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
                num_scheduled_tokens[request.request_id] = num_new_tokens
                token_budget -= num_new_tokens
                request.status = RequestStatus.RUNNING
                # NOTE Setting num_computed_tokens to the number of tokens hit
                # by prefix caching may cause incorrect computation
                # of new_blocks during the decode phase.
                request.num_computed_tokens = 0

                # The prefill encodes or loads every media item of the prompt.
                if self.ec_connector is not None:
                    self._update_ec_state_after_admit(request)

            # re-queue requests skipped in this pass ahead of older skipped items.
            if step_skipped_kv_holding:
                self.kv_holding_waiting.prepend_requests(step_skipped_kv_holding)
            if step_skipped_waiting:
                self.waiting.prepend_requests(step_skipped_waiting)

        # Next, schedule the RUNNING requests.
        if req_index == 0:
            while req_index < len(self.running) and token_budget > 0:
                request = self.running[req_index]
                num_new_tokens = 1
                num_new_tokens = min(num_new_tokens, token_budget)

                # Make sure the input position
                # does not exceed the max model len.
                # This is necessary when using spec decoding.
                num_new_tokens = min(
                    num_new_tokens, self.max_model_len - 1 - request.num_computed_tokens
                )

                if num_new_tokens == 0:
                    # The request cannot be scheduled
                    # because one of the following reasons:
                    # 1. No new tokens to schedule. This may happen when
                    #    (1) PP>1 and we have already scheduled
                    #    all prompt tokens but they are not finished yet.
                    #    (2) Async scheduling and the request has reached
                    #    to either its max_total_tokens or max_model_len.
                    # 2. The encoder budget is exhausted.
                    # 3. The encoder cache is exhausted.
                    # NOTE(woosuk): Here, by doing `continue`
                    # instead of `break`,
                    # we do not strictly follow the FCFS scheduling policy and
                    # allow the lower-priority requests to be scheduled.
                    req_index += 1
                    continue
                with record_function_or_nullcontext("schedule: allocate_slots"):
                    while True:
                        new_blocks = self.kv_cache_manager.allocate_slots(
                            request, num_new_tokens
                        )
                        if new_blocks is not None:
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
                                token_budget += num_scheduled_tokens.pop(
                                    preempted_req_id
                                )
                                req_to_new_blocks.pop(preempted_req_id)
                                scheduled_spec_decode_tokens.pop(preempted_req_id, None)
                                req_index -= 1
                        else:
                            preempted_req = self.running.pop()
                        self._preempt_request(preempted_req, scheduled_timestamp)
                        preempted_reqs.append(preempted_req)
                        if preempted_req == request:
                            # No more request to preempt.
                            # Cannot schedule this request.
                            break
                if new_blocks is None:
                    # Cannot schedule this request.
                    break
                if self.cache_config.enable_prefix_caching:
                    self.update_block_table_dict(request, block_table_dict)
                # Schedule the request.
                scheduled_running_reqs.append(request)
                request_id = request.request_id
                req_to_new_blocks[request_id] = new_blocks
                num_scheduled_tokens[request_id] = num_new_tokens
                token_budget -= num_new_tokens
                req_index += 1

        # [skip] speculative decoding, encoder-related tasks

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

        # Construct the scheduler output.
        new_reqs_data = [
            NewRequestData.from_request(
                req,
                req_to_new_blocks[req.request_id].get_block_ids(),
                req.prefill_token_ids,
                uses_mrope=self.model_uses_mrope,
            )
            for req in scheduled_new_reqs + scheduled_resumed_reqs
        ]
        with record_function_or_nullcontext("schedule: make_cached_request_data"):
            cached_reqs_data = self._make_cached_request_data(
                scheduled_running_reqs,
                num_scheduled_tokens,
                scheduled_spec_decode_tokens,
                req_to_new_blocks,
            )

        # Record the request ids that were scheduled in this step.
        self.prev_step_scheduled_req_ids.clear()
        self.prev_step_scheduled_req_ids.update(num_scheduled_tokens.keys())

        # A request added since the free was queued may use the image again.
        free_encoder_mm_hashes = [
            h
            for h in dict.fromkeys(self._pending_free_mm_hashes)
            if h not in self._mm_hash_refs
        ]
        self._worker_mm_hashes.difference_update(free_encoder_mm_hashes)

        # Calculate the dummy block index.
        if self.is_encoder_decoder:
            # Whisper requires a dummy block as scratch space to pad the
            # decoder's block table during the prefill step.
            # The dummy block is pinned to the last block in the pool, which
            # is removed from the free queue and never allocated to a real
            # request.
            dummy_block = self.kv_cache_manager.get_dummy_block()
        elif self.cache_config.enable_prefix_caching:
            num_decode_reqs = len(scheduled_running_reqs)
            if num_decode_reqs > 0 and num_decode_reqs < self.max_num_running_reqs:
                dummy_block = self.kv_cache_manager.get_dummy_block()

        scheduler_output = RBLNSchedulerOutput(
            scheduled_new_reqs=new_reqs_data,
            scheduled_cached_reqs=cached_reqs_data,
            num_scheduled_tokens=num_scheduled_tokens,
            total_num_scheduled_tokens=total_num_scheduled_tokens,
            scheduled_spec_decode_tokens=scheduled_spec_decode_tokens,
            scheduled_encoder_inputs={},
            preempted_req_ids={req.request_id for req in preempted_reqs},
            # finished_req_ids is an existing state in the scheduler,
            # instead of being newly scheduled in this step.
            # It contains the request IDs that are finished in between
            # the previous and the current steps.
            finished_req_ids=self.finished_req_ids,
            free_encoder_mm_hashes=free_encoder_mm_hashes,
            new_block_ids_to_zero=None,  # It is used for Mamba models
            block_table_dict=block_table_dict,
            cached_block_table=cached_block_table,
            cached_length=cached_length,
            dummy_block=dummy_block,
            cache_slot_id_dict={
                req_id: self._cache_slot_ids[req_id] for req_id in num_scheduled_tokens
            },
        )

        # Build the connector meta for ECConnector.
        if self.ec_connector is not None:
            ec_meta: ECConnectorMetadata = self.ec_connector.build_connector_meta(
                scheduler_output
            )
            scheduler_output.ec_connector_metadata = ec_meta

        with record_function_or_nullcontext("schedule: update_after_schedule"):
            self._update_after_schedule(scheduler_output)
        # self._update_after_schedule(scheduler_output)

        self._pending_free_mm_hashes = []
        return scheduler_output

    def update_from_output(
        self, scheduler_output: SchedulerOutput, model_runner_output: ModelRunnerOutput
    ) -> dict[int, EngineCoreOutputs]:
        rejections = self._pending_ec_rejections
        self._pending_ec_rejections = {}
        rejected_requests = self.finish_requests(
            rejections, RequestStatus.FINISHED_ERROR
        )
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        for request in rejected_requests:
            batch = outputs.setdefault(request.client_index, EngineCoreOutputs())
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
        return outputs

    def _reject_on_ec_cache_capacity_exceeded(self, request: Request) -> bool:
        connector = self.ec_connector
        if connector is None or not request.mm_features:
            return False
        assert isinstance(connector, RblnECCPUConnector)
        delegate = connector.connector_scheduler
        assert delegate is not None
        required_blocks = get_ec_cache_requirements(
            request, connector, local_cache_hashes=self._worker_mm_hashes
        )
        num_required_blocks = sum(required_blocks.values())
        if num_required_blocks <= delegate._region.num_blocks:
            return False
        block_size = delegate._region.block_size_bytes
        required_bytes = num_required_blocks * block_size
        capacity = delegate._region.num_blocks * block_size
        ec_config = delegate._vllm_config.ec_transfer_config
        assert ec_config is not None
        configured_bytes = ec_config.ec_connector_extra_config["ec_cpu_bytes"]
        message = (
            f"EC cache capacity exceeded for request {request.request_id}: "
            f"requires {required_bytes} bytes, but ec_cpu_bytes={configured_bytes} "
            f"provides {capacity} usable bytes on this "
            f"{ec_config.ec_role} instance. "
            "Increase ec_cpu_bytes in ec_connector_extra_config to "
            f"at least {required_bytes} bytes and restart this instance."
        )
        logger.error(message)
        self._pending_ec_rejections[request.request_id] = RequestError(
            code="validation_error", message=message
        )
        return True

    def _ec_transfer_pending(self, request: Request, num_computed_tokens: int) -> bool:
        connector = self.ec_connector
        if connector is None or not request.mm_features:
            return False
        assert isinstance(connector, RblnECCPUConnector)
        # An output the worker holds needs no transfer.
        return not connector.ensure_cache_available(
            request, num_computed_tokens, local_cache_hashes=self._worker_mm_hashes
        )

    def _lacks_encoder_outputs(self, request: Request) -> bool:
        """Whether an EC consumer cannot obtain an encoder output ``request`` needs.

        It loads no vision encoder, so where upstream encodes a missing output
        locally, the request fails instead.
        """
        connector = self.ec_connector
        if connector is None or not connector.is_consumer or connector.is_producer:
            return False
        missing = [
            feature.identifier
            for feature in request.mm_features
            if feature.identifier not in self._worker_mm_hashes
            and not connector.has_cache_item(feature.identifier)
        ]
        if missing:
            logger.error(
                "EC consumer: request %s needs encoder outputs %s that the EC "
                "connector cannot supply, and this instance loads no vision "
                "encoder; failing the request.",
                request.request_id,
                missing,
            )
        return bool(missing)

    def _update_ec_state_after_admit(self, request: Request) -> None:
        connector = self.ec_connector
        assert isinstance(connector, RblnECCPUConnector)
        delegate = connector.connector_scheduler
        assert delegate is not None
        with delegate.protect_cache_entries(f.identifier for f in request.mm_features):
            for i, feature in enumerate(request.mm_features):
                if feature.identifier in self._worker_mm_hashes:
                    # A producer still saves it; a consumer loads nothing.
                    connector.update_state_after_cache_hit(request, i)
                else:
                    connector.update_state_after_alloc(request, i)
                self._worker_mm_hashes.add(feature.identifier)

    def add_request(self, request: Request) -> None:
        is_new = request.request_id not in self.requests
        super().add_request(request)
        if is_new and request.mm_features:
            self._mm_hash_refs.update({f.identifier for f in request.mm_features})

    def _free_request(
        self, request: Request, delay_free_blocks: bool = False
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        if request.mm_features:
            for mm_hash in {f.identifier for f in request.mm_features}:
                self._mm_hash_refs[mm_hash] -= 1
                if self._mm_hash_refs[mm_hash] == 0:
                    del self._mm_hash_refs[mm_hash]
                    self._pending_free_mm_hashes.append(mm_hash)
        # A request aborted while WAITING was never admitted and holds no id.
        self._cache_slot_ids.pop(request.request_id, None)
        return super()._free_request(request, delay_free_blocks=delay_free_blocks)

    def update_block_table_dict(
        self, request: Request, block_table_dict: dict[str, torch.Tensor]
    ) -> None:
        request_id = request.request_id
        block_table = self.kv_cache_manager.get_block_table(request_id)
        block_table_dict[request_id] = block_table

    def _preempt_request(
        self,
        request: Request,
        timestamp: float,
        drop_stale_output: bool = False,
    ) -> None:
        assert request.status == RequestStatus.RUNNING, (
            "Only running requests can be preempted"
        )
        preempted_blocks = self.kv_cache_manager.get_block_ids(request.request_id)[0]
        self._free_request_blocks(request, preemption=True)
        if not self.cache_config.enable_prefix_caching:
            preempted_blocks = [block_idx - 1 for block_idx in preempted_blocks]
        logger.warning(
            "Request %s is preempted. Freed block(s): %s Already generated tokens: %d",
            request.request_id,
            preempted_blocks,
            len(request.output_token_ids),
        )
        request.status = RequestStatus.PREEMPTED
        request.num_computed_tokens = 0
        request.num_preemptions += 1
        # The preempted request restarts from prefill, so it releases its
        # cache slot id now and gets a fresh one at re-admission.
        del self._cache_slot_ids[request.request_id]
        if self.log_stats:
            request.record_event(EngineCoreEventType.PREEMPTED, timestamp)

        # Put the request back to the waiting queue.
        self.waiting.prepend_request(request)

    def _free_request_blocks(self, request: Request, preemption: bool = False):
        """Free the request's KV blocks, deferring the return to the block
        pool when an in-flight GPU step may still write them.
        """
        if not self.defer_block_free or (
            # Last scheduled step already processed: no in-flight write remains
            # (always the case for a normal finish), so free now.
            request.last_sched_seq <= self.processed_step_seq
        ):
            if self.is_mm_encoder_only:
                # Upstream's manager takes no preemption flag; an encoder-only
                # instance never decodes, so it never preempts.
                assert not preemption
                self.kv_cache_manager.free(request)
            else:
                self.kv_cache_manager.free(request, preemption=preemption)
            return
        # Dead branch on the optimum path: defer_block_free is always False
        # (no async scheduling / PP), so the guard above always frees and
        # returns. Kept only to stay in sync with the upstream 0.24
        # implementation. Note preemption is intentionally not threaded here.
        blocks = self.kv_cache_manager.pop_blocks_for_free(request)
        if blocks:
            self.deferred_frees.append((self.sched_step_seq, blocks))
