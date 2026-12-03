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

"""Helpers for RBLN v1/core tests: scheduler harnesses (full RBLNScheduler +
VllmConfig) and manager harnesses (bare RBLNKVCacheManager from a hand-built
KVCacheConfig). On-device KV copy is a model-runner concern, left to e2e."""

from __future__ import annotations

import os
import random
import time
import zlib
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm.config import (
    CacheConfig,
    ECTransferConfig,
    KVEventsConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.config.ec_manager_config import EncoderCacheManagerConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorOutput,
)
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    SlidingWindowSpec,
)
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ModelRunnerOutput,
)
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from tests.vllm.vllm_config import local_model_path
from vllm_rbln.v1.core.rbln_kv_cache_manager import RBLNKVCacheManager, SubBlockIndex
from vllm_rbln.v1.core.rbln_scheduler import (
    RBLNAsyncScheduler,
    RBLNScheduler,
    RBLNSchedulerOutput,
)
from vllm_rbln.v1.core.utils import step_is_prefill

EOS_TOKEN_ID = 50256


def _ensure_none_hash() -> None:
    """Seed NONE_HASH once per process: with PYTHONHASHSEED unset init_none_hash()
    draws a fresh random value, so reseeding between two requests would silently
    stop their block hashes from ever matching."""
    from vllm.v1.core import kv_cache_utils

    if getattr(kv_cache_utils, "NONE_HASH", None) is None:
        init_none_hash(sha256)


@dataclass(frozen=True)
class MockKVConfig:
    """How many tokens the fake remote side reports, and whether the load is
    async (which parks the request in WAITING_FOR_REMOTE_KVS)."""

    matched_tokens: int = 0
    is_async: bool = False
    kv_role: str = "kv_both"
    in_multi_connector: bool = False


class _MockKVConnectorMetadata(KVConnectorMetadata):
    def __init__(self) -> None:
        self.req_ids: list[str] = []


class MockKVConnector(KVConnectorBase_V1):
    """Only what RBLNScheduler.schedule() calls. External tokens are reported
    solely for requests carrying do_remote_prefill, so a test can decide per
    request whether the remote holds its KV."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config, role, kv_cache_config)
        extra = self._kv_transfer_config.kv_connector_extra_config
        self.config = MockKVConfig(
            matched_tokens=extra["matched_tokens"], is_async=extra["is_async"]
        )

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        params = getattr(request, "kv_transfer_params", None)
        if params and params.get("do_remote_prefill"):
            return self.config.matched_tokens, self.config.is_async
        return 0, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        pass

    def build_connector_meta(self, scheduler_output):
        meta = _MockKVConnectorMetadata()
        cached = scheduler_output.scheduled_cached_reqs
        meta.req_ids = [r.req_id for r in scheduler_output.scheduled_new_reqs] + [
            req_id for req_id in cached.req_ids if req_id in cached.resumed_req_ids
        ]
        return meta

    def start_load_kv(self, forward_context, **kwargs):
        pass

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        pass


if "MockKVConnector" not in KVConnectorFactory._registry:
    KVConnectorFactory.register_connector(
        "MockKVConnector", __name__, MockKVConnector.__name__
    )


class ECConnectorInTransit(ECConnectorBase):
    """A scheduler-side EC consumer whose encoder outputs arrive when told to."""

    def __init__(self, *, is_producer: bool = False) -> None:
        super().__init__(
            SimpleNamespace(
                ec_transfer_config=SimpleNamespace(
                    is_ec_producer=is_producer, is_ec_consumer=True
                )
            ),
            ECConnectorRole.SCHEDULER,
        )
        self.arrived = False

    def ensure_cache_available(self, request, num_computed_tokens):
        return self.arrived

    def has_cache_item(self, identifier):
        return False

    def update_state_after_alloc(self, request, index):
        pass

    def build_connector_meta(self, scheduler_output):
        return ECConnectorMetadata()

    def start_load_caches(self, encoder_cache, **kwargs):
        raise AssertionError("worker-side only")

    def save_caches(self, encoder_cache, mm_hash, **kwargs):
        raise AssertionError("worker-side only")


def image_at(offset: int, length: int) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=MultiModalKwargsItem.dummy(),
        modality="image",
        identifier=f"image@{offset}",
        mm_position=PlaceholderRange(offset=offset, length=length),
    )


def create_rbln_scheduler(
    *,
    model: str = "facebook/opt-125m",
    max_num_seqs: int = 16,
    max_num_active_seqs: int | None = None,
    max_num_batched_tokens: int = 16,
    enable_chunked_prefill: bool = True,
    enable_prefix_caching: bool = False,
    enable_kv_cache_events: bool = False,
    long_prefill_token_threshold: int = 0,
    num_blocks: int = 10000,
    block_size: int = 16,
    max_model_len: int | None = None,
    num_speculative_tokens: int | None = None,
    speculative_method: str = "ngram",
    pipeline_parallel_size: int = 1,
    sub_block_size: int | None = None,
    policy: str = "fcfs",
    use_kv_connector: MockKVConfig | None = None,
    async_scheduling: bool = False,
    additional_config: dict | None = None,
    kv_cache_config: KVCacheConfig | None = None,
    hash_block_size: int | None = None,
    mamba_cache_mode: str = "none",
    ec_transfer_config: ECTransferConfig | None = None,
    ec_manager_config: EncoderCacheManagerConfig | None = None,
) -> RBLNScheduler:
    """Build an RBLNScheduler on CPU (ported from upstream tests/v1/core/utils):
    opt-125m config only, num_gpu_blocks set manually, no KV connector."""
    model_config = ModelConfig(
        model=local_model_path(model), trust_remote_code=True, dtype="float16", seed=42
    )
    if max_model_len is None:
        max_model_len = max_num_batched_tokens
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_active_seqs=max_num_active_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        long_prefill_token_threshold=long_prefill_token_threshold,
        enable_chunked_prefill=enable_chunked_prefill,
        async_scheduling=async_scheduling,
        is_encoder_decoder=model_config.is_encoder_decoder,
        policy=policy,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=enable_prefix_caching,
        mamba_cache_mode=mamba_cache_mode,
    )
    parallel_config = ParallelConfig(pipeline_parallel_size=pipeline_parallel_size)
    speculative_config: SpeculativeConfig | None = None
    if num_speculative_tokens is not None and speculative_method == "ngram":
        speculative_config = SpeculativeConfig(
            model="ngram", num_speculative_tokens=num_speculative_tokens
        )
    elif num_speculative_tokens is not None:
        # A drafter with a model of its own, which is what upstream admits under
        # async scheduling. The target stands in as the draft: nothing is loaded.
        speculative_config = SpeculativeConfig(
            method=speculative_method,
            model=model_config.model,
            num_speculative_tokens=num_speculative_tokens,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    kv_transfer_config = None
    if use_kv_connector is not None:
        mock = dict(
            kv_connector="MockKVConnector",
            kv_role=use_kv_connector.kv_role,
            kv_connector_extra_config={
                "matched_tokens": use_kv_connector.matched_tokens,
                "is_async": use_kv_connector.is_async,
            },
        )
        kv_transfer_config = (
            KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role=use_kv_connector.kv_role,
                kv_connector_extra_config={"connectors": [mock]},
            )
            if use_kv_connector.in_multi_connector
            else KVTransferConfig(**mock)
        )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        speculative_config=speculative_config,
        kv_transfer_config=kv_transfer_config,
        ec_transfer_config=ec_transfer_config,
        ec_manager_config=ec_manager_config or EncoderCacheManagerConfig(),
        kv_events_config=KVEventsConfig(
            enable_kv_cache_events=enable_kv_cache_events, publisher="null"
        ),
        additional_config={
            # RBLNConfig takes a size above zero or nothing at all.
            **({"sub_block_size": sub_block_size} if sub_block_size else {}),
            **(additional_config or {}),
        },
    )
    if kv_cache_config is None:
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["layer"], full_attention_spec(block_size))
            ],
        )
    cache_config.num_gpu_blocks = num_blocks
    # The platform keeps async under speculative decoding only for the Gemma4
    # MTP drafter, which opt-125m cannot build. A caller asking for both gets
    # the scheduler as it would run with that refusal lifted.
    scheduler_config.async_scheduling = async_scheduling
    scheduler_cls = RBLNAsyncScheduler if async_scheduling else RBLNScheduler
    return scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=block_size,
        hash_block_size=hash_block_size,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def create_requests(
    num_requests: int,
    *,
    num_tokens: int = 10,
    max_tokens: int = 16,
    block_size: int = 16,
    req_ids: list[str] | None = None,
    same_prompt: bool = False,
    ignore_eos: bool = False,
    stop_token_ids: list[int] | None = None,
    prompt_logprobs: int | None = None,
    min_tokens: int = 0,
    priority: int = 0,
) -> list[Request]:
    """Requests with block hashers wired for prefix caching. same_prompt shares
    tokens to force matching; priority (lower = higher) applies to all."""
    _ensure_none_hash()
    block_hasher = get_request_block_hasher(block_size, sha256)
    sampling_params = SamplingParams(
        ignore_eos=ignore_eos,
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
        prompt_logprobs=prompt_logprobs,
        min_tokens=min_tokens,
    )
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    if req_ids is None:
        req_ids = [str(i) for i in range(num_requests)]
    else:
        assert len(req_ids) == num_requests
    requests = []
    for i in range(num_requests):
        prompt_token_ids = [0] * num_tokens if same_prompt else [i] * num_tokens
        requests.append(
            Request(
                request_id=req_ids[i],
                prompt_token_ids=prompt_token_ids,
                sampling_params=sampling_params,
                pooling_params=None,
                mm_features=None,
                block_hasher=block_hasher,
                priority=priority,
            )
        )
    return requests


def make_model_runner_output(
    scheduler_output: Any,
    sampled_token_id: int | None = None,
    *,
    finished_recving: set[str] | None = None,
) -> ModelRunnerOutput:
    """Echoes the scheduled request ids, optionally with one sampled token each.
    ``finished_recving`` is the worker-side "remote KV arrived" signal that
    promotes a request out of WAITING_FOR_REMOTE_KVS on the next step."""
    req_ids = list(scheduler_output.num_scheduled_tokens.keys())
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=[
            [sampled_token_id] if sampled_token_id is not None else [] for _ in req_ids
        ],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
        kv_connector_output=(
            KVConnectorOutput(finished_recving=finished_recving)
            if finished_recving
            else None
        ),
    )


def advance_to_decode(scheduler: RBLNScheduler, request: Request) -> None:
    """Add a request and run one prefill step + update so it enters decode."""
    scheduler.add_request(request)
    sched_out = scheduler.schedule()
    scheduler.update_from_output(sched_out, make_model_runner_output(sched_out, 1))


def full_attention_spec(block_size: int) -> FullAttentionSpec:
    return FullAttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )


def sliding_window_spec(block_size: int, sliding_window: int) -> SlidingWindowSpec:
    return SlidingWindowSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=sliding_window,
    )


def make_kv_cache_config(
    specs: Sequence[KVCacheSpec], num_blocks: int = 10
) -> KVCacheConfig:
    """Build a KVCacheConfig with one group per spec."""
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([f"layer_{i}"], spec) for i, spec in enumerate(specs)
        ],
    )


def make_manager(
    block_size: int,
    sub_block_size: int,
    num_blocks: int,
    *,
    max_model_len: int = 8192,
    enable_kv_cache_events: bool = False,
    log_stats: bool = False,
) -> RBLNKVCacheManager:
    """A single-group (full attention) RBLNKVCacheManager."""
    return RBLNKVCacheManager(
        kv_cache_config=make_kv_cache_config(
            [full_attention_spec(block_size)], num_blocks
        ),
        max_model_len=max_model_len,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        sub_block_size=sub_block_size,
        hash_fn=sha256,
        enable_kv_cache_events=enable_kv_cache_events,
        log_stats=log_stats,
    )


def make_hybrid_manager(
    block_size: int,
    sub_block_size: int,
    num_blocks: int,
    sliding_window: int,
    *,
    max_model_len: int = 8192,
    enable_kv_cache_events: bool = False,
) -> RBLNKVCacheManager:
    """A two-group manager: full attention + sliding window (same block_size)."""
    return RBLNKVCacheManager(
        kv_cache_config=make_kv_cache_config(
            [
                full_attention_spec(block_size),
                sliding_window_spec(block_size, sliding_window),
            ],
            num_blocks,
        ),
        max_model_len=max_model_len,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        sub_block_size=sub_block_size,
        hash_fn=sha256,
        enable_kv_cache_events=enable_kv_cache_events,
    )


def make_request(
    request_id: str,
    prompt_token_ids: list[int],
    block_size: int,
    *,
    max_tokens: int = 17,
    cache_salt: str | None = None,
    lora_request: LoRARequest | None = None,
    prompt_logprobs: int | None = None,
    mm_features: Any = None,
    prompt_embeds: torch.Tensor | None = None,
    eos_token_id: int | None = None,
    priority: int = 0,
    structured_outputs: StructuredOutputsParams | None = None,
) -> Request:
    _ensure_none_hash()
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        prompt_logprobs=prompt_logprobs,
        structured_outputs=structured_outputs,
    )
    if eos_token_id is not None:
        sampling_params.update_from_generation_config({}, eos_token_id)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=mm_features,
        sampling_params=sampling_params,
        pooling_params=None,
        cache_salt=cache_salt,
        lora_request=lora_request,
        prompt_embeds=prompt_embeds,
        block_hasher=get_request_block_hasher(block_size, sha256),
        priority=priority,
    )


def sub_block_index(manager: RBLNKVCacheManager, group: int = 0) -> SubBlockIndex:
    """The sub-block index of one group (defaults to the first)."""
    return manager._group_infos[group].sub_block_index


def prefill_request(
    manager: RBLNKVCacheManager, request: Request
) -> tuple[Any, int, Any]:
    """Drive the full get_computed_blocks -> allocate_slots flow, then simulate
    execute_model completion. Returns ``(computed_blocks, total_computed_tokens,
    allocated_blocks)``."""
    (
        computed_blocks,
        num_computed_tokens,
        request.shared_prefix_boundary,
    ) = manager.get_computed_blocks(request)
    match = manager.get_computed_blocks_sub_block(request, num_computed_tokens)
    sub_extra = match.num_tokens if match else 0
    total_computed = num_computed_tokens + sub_extra
    # The sub-block tokens go on the tokens-to-compute side, as they do in
    # RBLNScheduler.schedule.
    blocks = manager.allocate_slots(
        request,
        request.num_tokens - num_computed_tokens,
        num_computed_tokens,
        computed_blocks,
    )
    if blocks is not None and match is not None:
        manager.apply_sub_block_match(match)
    elif match is not None:
        manager.release_sub_block_match(match)
    # Simulate execute_model completion: num_computed_tokens catches up.
    request.num_computed_tokens = request.num_tokens
    manager.do_pending_indexing()
    return computed_blocks, total_computed, blocks


def _drain(sched, *, token=0, max_steps=300, per_step=None):
    """Run schedule()/update_from_output() until nothing is scheduled. ``token``
    is non-EOS; ``per_step(out)`` runs after each schedule() for invariant
    checks. Returns the number of steps."""
    steps = 0
    while sched.requests:
        out = sched.schedule()
        if not out.num_scheduled_tokens:
            break
        if per_step is not None:
            per_step(out)
        sched.update_from_output(out, make_model_runner_output(out, token))
        steps += 1
        assert steps < max_steps, "run did not converge"
    return steps


# The RBLN scheduler behind the engine's step loop, sync or async, with or without
# a drafter: the real scheduler, a model of what the worker holds, and the
# workloads the scheduler and the runner tests both put it through.

SIM_NUM_SPEC = 4
SIM_BLOCK = 16
SIM_CHUNK = 32
SIM_MAX_SEQS = 4
# The grammar of every structured request, and the one token such a request
# generates and drafts: "a" in opt-125m's vocabulary.
SIM_GRAMMAR = "a*"
SIM_GRAMMAR_TOKEN = 102

# (request id, tokens generated so far, drafts scheduled) -> drafts accepted
Accept = Callable[[str, int, int], int]


def random_accept(seed: int) -> Accept:
    """Keyed by how far the request has generated, so a sync and an async run
    that reach the same point accept the same number of drafts."""
    return lambda req_id, index, num_drafts: random.Random(
        f"{seed}/{req_id}/{index}"
    ).randint(0, num_drafts)


def accept_all(req_id: str, index: int, num_drafts: int) -> int:
    return num_drafts


def accept_none(req_id: str, index: int, num_drafts: int) -> int:
    return 0


ACCEPTS = [
    pytest.param(random_accept(0), id="random0"),
    pytest.param(random_accept(1), id="random1"),
    pytest.param(random_accept(2), id="random2"),
    pytest.param(accept_all, id="all"),
    pytest.param(accept_none, id="none"),
]


def generated_token(req_id: str, index: int) -> int:
    """The ``index``-th token ``req_id`` generates, whichever step produces it."""
    return 1000 + zlib.crc32(f"{req_id}:{index}".encode()) % 30000


def random_prompt(seed: int, length: int) -> list[int]:
    return random.Random(seed).choices(range(1, 1000), k=length)


@dataclass(frozen=True)
class Arrival:
    step: int
    req_id: str
    prompt: list[int]
    max_tokens: int
    eos_at: int | None = None
    priority: int = 0
    # Decodes under SIM_GRAMMAR.
    structured: bool = False

    def token(self, index: int) -> int:
        """The ``index``-th token this request generates."""
        if index == self.eos_at:
            return EOS_TOKEN_ID
        if self.structured:
            return SIM_GRAMMAR_TOKEN
        return generated_token(self.req_id, index)

    def expected(self, max_model_len: int) -> tuple[list[int], str]:
        """The stream and finish reason, from check_stop()'s rules alone."""
        num_tokens, reason = (
            min(self.max_tokens, max_model_len - len(self.prompt)),
            "length",
        )
        if self.eos_at is not None and self.eos_at < num_tokens:
            num_tokens, reason = self.eos_at + 1, "stop"
        return [self.token(i) for i in range(num_tokens)], reason


@dataclass
class _Held:
    """What the runner holds for one request."""

    prompt_len: int
    blocks: list[int]
    # Leading positions whose KV this request's block table holds.
    kv_len: int
    tokens: list[int] = field(default_factory=list)
    # marks[p] identifies tokens[: p + 1]; a KV slot is valid for this request
    # at position p only if it holds that mark.
    marks: list[int] = field(default_factory=list)
    # Sampled on a decode step since it was last admitted, so its next step
    # carries drafts: RBLNGemma4Proposer drafts nothing on a prefill step.
    drafting: bool = False
    # Leading tokens the runner has recorded; a late runner records a step's
    # tokens before its next step, not when the step returns.
    recorded: int = 0

    def append(self, token: int) -> None:
        self.tokens.append(token)
        self.marks.append(hash((self.marks[-1] if self.marks else 0, token)))


@dataclass
class _Ran:
    """One request's share of an executed step."""

    scheduled: int
    drafts: int
    accepted: int
    sampled: list[int]
    kv_after: int
    # Preempted while this step was in flight.
    stale: bool = False


@dataclass
class _Frame:
    """A scheduled step and what running it returned."""

    out: RBLNSchedulerOutput
    runner_output: ModelRunnerOutput | AsyncModelRunnerOutput
    ran: dict[str, _Ran]


@dataclass(frozen=True)
class _SatOut:
    """A decode request left out of a prefill step, as schedule() left it."""

    req_id: str
    in_flight: bool
    placeholders: int
    num_spec_token_ids: int
    confirmed: int
    kv_len: int


class _LateOutput(AsyncModelRunnerOutput):
    """A step's output as a late runner returns it: read when the engine asks."""

    def __init__(self, output: ModelRunnerOutput) -> None:
        self.output = output

    def get_output(self) -> ModelRunnerOutput:
        return self.output


class RunnerModel:
    """Keeps what a worker holds and executes outputs in the order scheduled.

    A step lands at the position this runner's own state gives, never at the
    scheduler's count, which under async assumes drafts still unverified.
    A ``late`` runner, as under async scheduling with a drafter, records a
    step's tokens and drafts before its next step or when asked for drafts.
    """

    def __init__(
        self,
        accept: Accept,
        arrivals: dict[str, Arrival],
        late: bool = False,
        drafts_on_prefill: bool = False,
    ) -> None:
        self.accept = accept
        self.arrivals = arrivals
        self.late = late
        # RBLNGemma4Proposer drafts nothing on a prefill step; the other
        # drafters do.
        self.drafts_on_prefill = drafts_on_prefill
        self.held: dict[str, _Held] = {}
        # (block id, offset) -> mark of the token prefix whose KV the slot holds.
        self.slots: dict[tuple[int, int], int | None] = {}
        # The step a late runner has not recorded yet, and whether it was a
        # prefill step.
        self.unrecorded: tuple[_Frame, bool] | None = None

    def record(self) -> None:
        """Record the tokens and drafts of the step not recorded yet."""
        if self.unrecorded is None:
            return
        frame, is_prefill_step = self.unrecorded
        self.unrecorded = None
        for req_id, ran in frame.ran.items():
            held = self.held.get(req_id)
            if held is None or not ran.sampled:
                continue
            held.recorded = len(held.tokens)
            held.drafting = self.drafts_on_prefill or not is_prefill_step

    def will_draft(self, req_id: str) -> bool:
        """Whether the runner holds drafts for ``req_id`` once it records."""
        if self.unrecorded is not None:
            frame, is_prefill_step = self.unrecorded
            ran = frame.ran.get(req_id)
            if ran is not None and ran.sampled:
                return self.drafts_on_prefill or not is_prefill_step
        return self.held[req_id].drafting

    @staticmethod
    def _slot(req_id: str, held: _Held, position: int) -> tuple[int, int]:
        assert position < len(held.blocks) * SIM_BLOCK, (
            f"{req_id}: position {position} is past its {len(held.blocks)} blocks"
        )
        return held.blocks[position // SIM_BLOCK], position % SIM_BLOCK

    def execute(self, out: RBLNSchedulerOutput) -> _Frame:
        assert not out.kv_cache_block_copies
        self.record()
        is_prefill_step = step_is_prefill(out, strict_kv_producer=False)
        for req_id in out.finished_req_ids:
            self.held.pop(req_id, None)
        for req_id in out.preempted_req_ids:
            self.held[req_id].blocks = []
            self.held[req_id].kv_len = 0
        for op in out.kv_cache_copy_ops:
            for offset in range(op.num_tokens):
                self.slots[op.dst_block_id, offset] = self.slots.get(
                    (op.src_block_id, offset)
                )
        for new in out.scheduled_new_reqs:
            held = _Held(
                prompt_len=len(new.prompt_token_ids),
                blocks=list(new.block_ids[0]),
                kv_len=new.num_computed_tokens,
            )
            for token in new.prompt_token_ids:
                held.append(token)
            held.recorded = len(held.tokens)
            self.held[new.req_id] = held
        cached = out.scheduled_cached_reqs
        for i, req_id in enumerate(cached.req_ids):
            held = self.held[req_id]
            block_ids = cached.new_block_ids[i]
            if req_id in cached.resumed_req_ids:
                held.blocks = list(block_ids[0])
                held.kv_len = cached.num_computed_tokens[i]
                held.drafting = False
            elif block_ids is not None:
                held.blocks.extend(block_ids[0])

        ran: dict[str, _Ran] = {}
        for req_id, num_scheduled in out.num_scheduled_tokens.items():
            held = self.held[req_id]
            num_drafts = len(out.scheduled_spec_decode_tokens.get(req_id, ()))
            for position in range(held.kv_len):
                assert (
                    self.slots.get(self._slot(req_id, held, position))
                    == (held.marks[position])
                ), f"{req_id}: the KV at position {position} is not of its tokens"

            end = held.kv_len + num_scheduled - num_drafts
            assert end <= held.recorded, (
                f"{req_id}: scheduled past the {held.recorded} tokens it recorded"
            )
            for position in range(held.kv_len, end):
                self.slots[self._slot(req_id, held, position)] = held.marks[position]
            accepted, sampled = 0, []
            if end < len(held.tokens):
                assert not num_drafts, f"{req_id}: drafts in a prefill chunk"
            else:
                # The last known token is in: sample the next, verify the drafts.
                index = len(held.tokens) - held.prompt_len
                accepted = self.accept(req_id, index, num_drafts)
                sampled = [
                    self.arrivals[req_id].token(index + i) for i in range(accepted + 1)
                ]
                for token in sampled:
                    held.append(token)
                for i in range(num_drafts):
                    self.slots[self._slot(req_id, held, end + i)] = (
                        held.marks[end + i] if i < accepted else None
                    )
                if not self.late:
                    held.recorded = len(held.tokens)
                    held.drafting = self.drafts_on_prefill or not is_prefill_step
            held.kv_len = end + accepted
            ran[req_id] = _Ran(
                num_scheduled, num_drafts, accepted, sampled, held.kv_len
            )

        req_ids = list(ran)
        runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
            sampled_token_ids=[list(ran[req_id].sampled) for req_id in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )
        frame = _Frame(out, runner_output, ran)
        if self.late:
            frame.runner_output = _LateOutput(runner_output)
            self.unrecorded = (frame, is_prefill_step)
        return frame

    def take_draft_token_ids(self, req_ids: list[str]) -> DraftTokenIds:
        """The drafts held for these requests, all of which SIM_GRAMMAR accepts."""
        self.record()
        return DraftTokenIds(
            req_ids,
            [
                [SIM_GRAMMAR_TOKEN] * SIM_NUM_SPEC if self.held[req_id].drafting else []
                for req_id in req_ids
            ],
        )


class EngineSim:
    """EngineCore's step loop around a scheduler and a RunnerModel.

    Async scheduling keeps max_concurrent_batches == 2 steps in the batch
    queue: step N+1 is scheduled, then step N's output is delivered.
    """

    def __init__(
        self, sched: RBLNScheduler, accept: Accept, arrivals: dict[str, Arrival]
    ) -> None:
        self.sched = sched
        self.is_async = isinstance(sched, RBLNAsyncScheduler)
        spec = sched.vllm_config.speculative_config
        self.runner = RunnerModel(
            accept,
            arrivals,
            late=self.is_async,
            drafts_on_prefill=spec is not None and not spec.use_gemma4_mtp(),
        )
        self.queue: deque[_Frame] = deque()
        # KV-valid tokens per request as of the outputs delivered so far.
        self.settled: dict[str, int] = {}
        self.emitted: dict[str, list[int]] = defaultdict(list)
        self.finish_reason: dict[str, str] = {}
        # Cached tokens each request was first admitted with, and how much of
        # its prompt a running request then held confirmed KV for.
        self.hits: dict[str, int] = {}
        self.confirmed_prefix: dict[str, int] = {}
        self.sat_out: list[_SatOut] = []
        self.num_stale_frames = 0
        self.num_short_windows = 0
        self.num_trimmed_outputs = 0
        self.num_prefill_steps = 0
        # Decode steps of a structured request that the engine samples without
        # waiting for the step before.
        self.num_undeferred_structured_decodes = 0
        self.trace: list[str] = []

    def _in_flight(self, req_id: str) -> list[_Ran]:
        return [
            ran
            for frame in self.queue
            if (ran := frame.ran.get(req_id)) is not None and not ran.stale
        ]

    def run(self, arrivals: list[Arrival], max_steps: int = 4000) -> None:
        sched, runner = self.sched, self.runner
        depth = sched.vllm_config.max_concurrent_batches
        assert depth == (2 if self.is_async else 1)
        pool = sched.kv_cache_manager.block_pool
        num_free_blocks = pool.get_num_free_blocks()
        by_step: dict[int, list[Arrival]] = defaultdict(list)
        for arrival in arrivals:
            by_step[arrival.step].append(arrival)
        step = 0
        try:
            while step <= max(by_step) or sched.has_requests() or self.queue:
                for arrival in by_step.get(step, ()):
                    structured_outputs = None
                    if arrival.structured:
                        structured_outputs = StructuredOutputsParams(regex=SIM_GRAMMAR)
                        # The input processor resolves the backend.
                        structured_outputs._backend = "xgrammar"
                    request = make_request(
                        arrival.req_id,
                        list(arrival.prompt),
                        SIM_BLOCK,
                        max_tokens=arrival.max_tokens,
                        eos_token_id=EOS_TOKEN_ID,
                        priority=arrival.priority,
                        structured_outputs=structured_outputs,
                    )
                    if request.structured_output_request is not None:
                        # EngineCore.add_request() starts the compile; waiting
                        # for it keeps the step the request is admitted at fixed.
                        sched.structured_output_manager.grammar_init(request)
                        while not request.structured_output_request.is_grammar_ready:
                            time.sleep(0.001)
                    sched.add_request(request)
                step += 1
                assert step < max_steps, "the run did not converge"

                # EngineCore.step_with_batch_queue(), or step() at depth 1:
                # schedule while the queue has room, else take the oldest output.
                deliver = bool(self.queue)
                deferred = None
                if sched.has_requests():
                    frame = self._schedule()
                    self.queue.appendleft(frame)
                    self._check_counters()
                    if frame.out.pending_structured_output_tokens:
                        # Sampled once the step before is delivered, which the
                        # engine then pops whatever the queue holds.
                        assert len(self.queue) == depth, "nothing to pop before it"
                        deferred = frame
                    deliver = len(self.queue) == depth or not (
                        frame.out.total_num_scheduled_tokens or sched.has_requests()
                    )
                if not deliver:
                    continue

                frame = self.queue.pop()
                runner_output = frame.runner_output
                if isinstance(runner_output, AsyncModelRunnerOutput):
                    runner_output = runner_output.get_output()
                outputs = sched.update_from_output(frame.out, runner_output)
                delivered: dict[str, list[int]] = {}
                for engine_outputs in outputs.values():
                    for output in engine_outputs.outputs:
                        req_id = output.request_id
                        delivered[req_id] = output.new_token_ids
                        self.emitted[req_id].extend(output.new_token_ids)
                        if output.finish_reason is not None:
                            self.finish_reason[req_id] = str(output.finish_reason)
                self.trace.append(
                    f"deliver { {r: len(t) for r, t in delivered.items()} }"
                )
                for req_id, ran in frame.ran.items():
                    if not ran.stale:
                        self.settled[req_id] = ran.kv_after
                    self.num_trimmed_outputs += len(delivered.get(req_id, ())) < len(
                        ran.sampled
                    )
                if not self.is_async and sched.num_spec_tokens:
                    # EngineCore.post_step(): only sync takes the drafts back.
                    drafted = [r for r, ran in frame.ran.items() if ran.sampled]
                    sched.update_draft_token_ids(runner.take_draft_token_ids(drafted))
                if deferred is not None:
                    # The engine validates the drafts the runner holds against
                    # each grammar, then builds the bitmask.
                    if sched.num_spec_tokens:
                        sched.update_draft_token_ids_in_output(
                            runner.take_draft_token_ids(
                                list(deferred.out.num_scheduled_tokens)
                            ),
                            deferred.out,
                        )
                    self._check_grammar_bitmask(deferred.out)
                self._check_counters()

            assert not sched.running and not runner.held
            assert pool.get_num_free_blocks() == num_free_blocks
            assert not sched._pending_runner_block_deltas
        except AssertionError as error:
            tail = "\n".join(self.trace[-24:])
            raise AssertionError(f"{error}\n--- last steps ---\n{tail}") from error

    def _schedule(self) -> _Frame:
        """schedule(), run the step, and check the window and the blocks."""
        sched, runner = self.sched, self.runner
        max_model_len = sched.max_model_len
        starts = {req.request_id: req.num_computed_tokens for req in sched.running}
        confirmed = [
            runner.held[req.request_id].tokens[: self.settled[req.request_id]]
            for req in sched.running
        ]
        out = sched.schedule()
        self.trace.append(
            f"schedule {dict(out.num_scheduled_tokens)} drafts "
            f"{ {r: len(d) for r, d in out.scheduled_spec_decode_tokens.items()} } "
            f"preempted {sorted(out.preempted_req_ids)}"
            + (" deferred" if out.pending_structured_output_tokens else "")
        )
        if not out.pending_structured_output_tokens:
            self._check_grammar_bitmask(out)

        for req_id in out.preempted_req_ids:
            self.settled[req_id] = 0
            for ran in self._in_flight(req_id):
                ran.stale = True
                self.num_stale_frames += 1
        cached = out.scheduled_cached_reqs
        admitted = {
            new.req_id: new.num_computed_tokens for new in out.scheduled_new_reqs
        }
        for new in out.scheduled_new_reqs:
            self.hits[new.req_id] = new.num_computed_tokens
            self.confirmed_prefix[new.req_id] = max(
                (
                    len(os.path.commonprefix([new.prompt_token_ids, tokens]))
                    for tokens in confirmed
                ),
                default=0,
            )
        admitted.update(
            (req_id, cached.num_computed_tokens[i])
            for i, req_id in enumerate(cached.req_ids)
            if req_id in cached.resumed_req_ids
        )
        self.settled.update(admitted)

        is_prefill_step = step_is_prefill(out, strict_kv_producer=False)
        if is_prefill_step:
            self.num_prefill_steps += 1
            assert len(out.num_scheduled_tokens) == 1, "a prefill shares its step"
        for req in sched.running:
            req_id = req.request_id
            held = runner.held.get(req_id)
            if held is None or req_id in admitted:
                continue
            if req_id not in out.num_scheduled_tokens:
                if is_prefill_step and runner.will_draft(req_id):
                    self.sat_out.append(
                        _SatOut(
                            req_id,
                            in_flight=bool(self._in_flight(req_id)),
                            placeholders=req.num_output_placeholders,
                            num_spec_token_ids=len(req.spec_token_ids),
                            confirmed=req.num_computed_tokens
                            - req.num_output_placeholders,
                            kv_len=held.kv_len,
                        )
                    )
                continue
            if is_prefill_step:
                continue
            # A decode step: the window opens where the request would be had
            # every draft still in flight been accepted, and is 1 + num_spec_tokens
            # tokens unless max_model_len cuts it. A request the runner holds no
            # drafts for decodes one token, and so under async does a structured
            # request with nothing in flight.
            num_scheduled = out.num_scheduled_tokens[req_id]
            in_flight = self._in_flight(req_id)
            unseen_rejections = sum(ran.drafts - ran.accepted for ran in in_flight)
            assert starts[req_id] == held.kv_len + unseen_rejections, (
                f"{req_id}: decode window opens at {starts[req_id]}, the runner is "
                f"at {held.kv_len} with {unseen_rejections} rejections unseen"
            )
            self.num_undeferred_structured_decodes += (
                req.use_structured_output and not out.pending_structured_output_tokens
            )
            one_token = not runner.will_draft(req_id) or (
                self.is_async and req.use_structured_output and not in_flight
            )
            full = 1 if one_token else 1 + sched.num_spec_tokens
            window = min(full, max_model_len - 1 - starts[req_id])
            assert num_scheduled == window, (
                f"{req_id}: decode step of {num_scheduled} tokens, expected {window}"
            )
            num_drafts = len(out.scheduled_spec_decode_tokens.get(req_id, ()))
            assert num_drafts == num_scheduled - 1
            self.num_short_windows += window < full

        frame = runner.execute(out)
        for req_id in out.num_scheduled_tokens:
            block_ids = sched.kv_cache_manager.get_block_ids(req_id)[0]
            assert runner.held[req_id].blocks == block_ids, (
                f"{req_id}: the runner's block table differs from the scheduler's"
            )
            window_end = sched.requests[req_id].num_computed_tokens
            assert len(block_ids) * SIM_BLOCK >= min(
                window_end + sched.num_lookahead_tokens, max_model_len
            ), f"{req_id}: {len(block_ids)} blocks do not cover {window_end}"
        return frame

    def _check_grammar_bitmask(self, out: RBLNSchedulerOutput) -> None:
        """The bitmask the engine samples ``out`` with constrains every row of
        a structured request: SIM_GRAMMAR accepts every draft the runner holds.
        """
        grammar_output = self.sched.get_grammar_bitmask(out)
        if grammar_output is None:
            return
        rows = iter(grammar_output.grammar_bitmask)
        for req_id in grammar_output.structured_output_request_ids:
            num_rows = 1 + len(out.scheduled_spec_decode_tokens.get(req_id, ()))
            for row in range(num_rows):
                assert (next(rows) != -1).any(), (
                    f"{req_id}: bitmask row {row} of {num_rows} allows every token"
                )

    def _check_counters(self) -> None:
        for req in self.sched.requests.values():
            req_id = req.request_id
            state = (
                f"{req_id}: computed {req.num_computed_tokens}, placeholders "
                f"{req.num_output_placeholders}, tokens {req.num_tokens}"
            )
            assert req.num_output_placeholders >= 0, state
            in_flight = self._in_flight(req_id)
            # A scheduled token counts as computed at once; under async, each
            # output the step will return is discounted until it arrives.
            awaited = (
                sum(1 + ran.drafts for ran in in_flight if ran.sampled)
                if self.is_async
                else 0
            )
            confirmed = req.num_computed_tokens - req.num_output_placeholders
            expected = (
                self.settled.get(req_id, 0)
                + sum(ran.scheduled for ran in in_flight)
                - awaited
            )
            assert confirmed == expected, f"{state}; confirmed should be {expected}"
            held = self.runner.held.get(req_id)
            if held is None:
                continue
            assert list(req.all_token_ids) == held.tokens[: req.num_tokens], state
            # Sync scheduling has no placeholders to discount the drafts with,
            # so its count runs ahead until the step's output is in.
            if self.is_async or not in_flight:
                assert confirmed <= req.num_tokens, state
                assert confirmed <= held.kv_len, f"{state}; KV-valid {held.kv_len}"
            if not in_flight:
                assert confirmed == held.kv_len, f"{state}; KV-valid {held.kv_len}"


def create_sim_scheduler(
    *, async_scheduling: bool, drafts_on_prefill: bool = False, **config
) -> RBLNScheduler:
    sched = create_rbln_scheduler(
        async_scheduling=async_scheduling,
        speculative_method="draft_model",
        max_num_seqs=SIM_MAX_SEQS,
        max_num_batched_tokens=SIM_CHUNK,
        block_size=SIM_BLOCK,
        # num_speculative_tokens=None runs without a drafter.
        **{"num_blocks": 1000, "num_speculative_tokens": SIM_NUM_SPEC, **config},
    )
    spec = sched.vllm_config.speculative_config
    if spec is not None:
        # RunnerModel drafts as RBLNGemma4Proposer, which skips a prefill step,
        # or as the proposers that draft on one. opt-125m can build neither.
        spec.use_gemma4_mtp = lambda: not drafts_on_prefill
    return sched


# Each workload is its arrivals and the scheduler config it needs.
Workload = tuple[list[Arrival], dict]

# 70 tokens prefill in three chunks, 33 leave a one-token tail, and the fifth
# request waits for a running slot.
PREFILLS_BETWEEN_DECODE_STEPS: Workload = (
    [
        Arrival(0, "a", random_prompt(0, 20), max_tokens=40),
        Arrival(0, "b", random_prompt(1, 28), max_tokens=40),
        Arrival(6, "c", random_prompt(2, 70), max_tokens=30),
        Arrival(9, "d", random_prompt(3, 10), max_tokens=30),
        Arrival(14, "e", random_prompt(4, 33), max_tokens=30),
    ],
    {},
)

# The scheduler takes the limit from the model config, 2048 for opt-125m.
UP_TO_MAX_MODEL_LEN: Workload = (
    [
        Arrival(0, f"r{i}", random_prompt(i, 2048 - room), max_tokens=64)
        for i, room in enumerate([34, 19, 6])
    ],
    {},
)

# Requests growing to five blocks and more each do not fit fifteen. Under the
# priority policy the victim may already be in the step being built.
PREEMPTION_WITH_AN_OUTPUT_IN_FLIGHT: Workload = (
    [
        Arrival(
            step, f"r{i}", random_prompt(i, length), max_tokens=60, priority=priority
        )
        for i, (step, length, priority) in enumerate(
            [(0, 20, 2), (0, 40, 1), (3, 70, 0), (8, 25, 1), (20, 33, 0)]
        )
    ],
    {"num_blocks": 16, "policy": "priority"},
)


def random_workload(seed: int, *, structured: bool = False) -> Workload:
    rng = random.Random(seed)
    stems = [random_prompt(1000 * seed + i, 90) for i in range(2)]
    arrivals = [
        Arrival(
            step=rng.randint(0, 40),
            req_id=f"r{i}",
            # Prompts share stems, so later ones hit what earlier ones computed.
            prompt=rng.choice(stems)[: rng.randint(0, 90)]
            + random_prompt(1000 * seed + 10 + i, rng.randint(1, 12)),
            max_tokens=rng.randint(1, 50),
            eos_at=rng.choice([None, None, rng.randint(0, 30)]),
            priority=rng.randint(0, 2),
            structured=structured and i % 2 == 0,
        )
        for i in range(rng.randint(3, 8))
    ]
    config: dict = {
        "num_blocks": rng.choice([16, 20, 40, 1000]),
        "policy": rng.choice(["fcfs", "priority"]),
    }
    if rng.random() < 0.7:
        config.update(enable_prefix_caching=True, sub_block_size=4)
    return arrivals, config
