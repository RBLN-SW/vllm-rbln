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

# Builders for the v1/worker tests: the runner's config, its KV cache config, and
# the scheduler outputs that drive it. Real NewRequestData/CachedRequestData, not
# duck types, so an upstream field rename surfaces here.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
)
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
)

from vllm_rbln.models.interfaces import EncoderInput
from vllm_rbln.v1.core.rbln_scheduler import RBLNSchedulerOutput

DEFAULT_PROMPT = [1, 2, 3]


class ForceTarget(LogitsProcessor):
    """A custom logits processor on upstream's interface: forces the
    `target_token` extra arg of a request that gives one. Keeps the last
    context it was applied with."""

    def __init__(self, vllm_config, req_states):
        self.targets = np.full(req_states.max_num_reqs, -1)
        self.staged = False
        self.ctx: LogitsContext | None = None

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        target = (sampling_params.extra_args or {}).get("target_token")
        self.targets[req_idx] = -1 if target is None else target
        return target is not None

    def apply_staged_writes(self) -> None:
        self.staged = True

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        self.ctx = ctx
        targets = self.targets[ctx.expanded_idx_mapping.cpu().numpy()]
        vocab = np.arange(logits.shape[-1])
        mask = (targets[:, None] >= 0) & (vocab != targets[:, None])
        return logits.masked_fill_(torch.from_numpy(mask).to(logits.device), -1e4)


# Only the HF config is read (kv heads / head size); no weights are loaded.
RUNNER_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

# RBLN needs an explicit block_size; NUM_BLOCKS stays tiny (~20 MiB of KV).
BLOCK_SIZE = 1024
NUM_BLOCKS = 10

MAX_NUM_SEQS = 4
MAX_NUM_BATCHED_TOKENS = 128
MAX_MODEL_LEN = 4096


def make_runner_config(**overrides: Any):
    """VllmConfig for the model runner, via the shared EngineArgs builder."""
    from tests.vllm.vllm_config import make_vllm_config

    kwargs: dict[str, Any] = dict(
        model=RUNNER_MODEL,
        block_size=BLOCK_SIZE,
        max_model_len=MAX_MODEL_LEN,
        max_num_batched_tokens=MAX_NUM_BATCHED_TOKENS,
        max_num_seqs=MAX_NUM_SEQS,
    )
    kwargs.update(overrides)
    return make_vllm_config(**kwargs)


def make_kv_cache_config(
    runner: Any = None,
    *,
    groups: Sequence[Sequence[str]] = (("layer.0",),),
    num_blocks: int = NUM_BLOCKS,
    block_size: int = BLOCK_SIZE,
    spec: KVCacheSpec | None = None,
    specs: Sequence[KVCacheSpec] | None = None,
) -> KVCacheConfig:
    """One group (and one tensor) per entry in ``groups``; each entry lists the
    layer names sharing that group. The spec comes from ``runner`` unless given,
    and ``specs`` gives each group its own (a hybrid model's groups)."""
    if spec is None and specs is None:
        assert runner is not None, "pass either a runner or an explicit spec"
        spec = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=runner.model_config.get_num_kv_heads(runner.parallel_config),
            head_size=runner.model_config.get_head_size(),
            dtype=runner.kv_cache_dtype,
        )
    # Layer-compact layout, as upstream's builder produces it: groups overlay
    # from byte 0 and the backing allocation is sized by the widest one, so
    # every tensor reports the same total size.
    specs = specs or [spec] * len(groups)
    assert len({s.page_size_bytes for s in specs}) == 1, "one page size per config"
    page = specs[0].page_size_bytes
    layer_stride = page * num_blocks
    size = max(len(layer_names) for layer_names in groups) * layer_stride
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=size,
                layers=list(layer_names),
                layer_stride=layer_stride,
                block_stride=page,
            )
            for layer_names in groups
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(layer_names=list(layer_names), kv_cache_spec=group_spec)
            for layer_names, group_spec in zip(groups, specs, strict=True)
        ],
    )


def _pick(values, i, default):
    if values is None or i >= len(values) or values[i] is None:
        return default
    return values[i]


def make_scheduler_output(
    *,
    new_reqs: list[NewRequestData] | None = None,
    cached_reqs: CachedRequestData | None = None,
    num_scheduled_tokens: dict[str, int] | None = None,
    finished_req_ids: set[str] | None = None,
    preempted_req_ids: set[str] | None = None,
) -> RBLNSchedulerOutput:
    scheduled = num_scheduled_tokens or {}
    return RBLNSchedulerOutput(
        scheduled_new_reqs=new_reqs or [],
        scheduled_cached_reqs=cached_reqs or CachedRequestData.make_empty(),
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=finished_req_ids or set(),
        preempted_req_ids=preempted_req_ids,
        free_encoder_mm_hashes=[],
    )


def schedule_new(
    *req_ids: str,
    prompt_token_ids: list[list[int]] | None = None,
    prefill_token_ids: list[list[int]] | None = None,
    block_ids: list[tuple] | None = None,
    sampling_params: list[SamplingParams] | None = None,
    num_computed_tokens: list[int] | None = None,
    num_scheduled_tokens: list[int] | None = None,
    finished_req_ids: set[str] | None = None,
    preempted_req_ids: set[str] | None = None,
) -> RBLNSchedulerOutput:
    """Schedule new requests. Each list keyword is aligned with ``req_ids``; a
    None entry falls back to that field's default, so callers only spell out
    what they vary. A resumed request is a new one whose ``prefill_token_ids``
    runs past its prompt into the output it had generated."""
    new_reqs = []
    scheduled: dict[str, int] = {}
    for i, req_id in enumerate(req_ids):
        prompt = _pick(prompt_token_ids, i, DEFAULT_PROMPT)
        prefill = _pick(prefill_token_ids, i, prompt)
        new_reqs.append(
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt,
                mm_features=[],
                sampling_params=_pick(sampling_params, i, SamplingParams()),
                pooling_params=None,
                block_ids=_pick(block_ids, i, ([i + 1],)),
                num_computed_tokens=_pick(num_computed_tokens, i, 0),
                lora_request=None,
                prefill_token_ids=prefill,
            )
        )
        scheduled[req_id] = _pick(num_scheduled_tokens, i, len(prefill))
    return make_scheduler_output(
        new_reqs=new_reqs,
        num_scheduled_tokens=scheduled,
        finished_req_ids=finished_req_ids,
        preempted_req_ids=preempted_req_ids,
    )


def schedule_cached(
    *,
    req_ids: list[str],
    num_computed_tokens: list[int],
    num_scheduled_tokens: dict[str, int] | None = None,
    new_block_ids: list[Any] | None = None,
    finished_req_ids: set[str] | None = None,
) -> RBLNSchedulerOutput:
    """Schedule already-known requests: the running path, one token each by
    default."""
    n = len(req_ids)
    cached = CachedRequestData(
        req_ids=list(req_ids),
        new_token_ids=[[]] * n,
        new_block_ids=new_block_ids if new_block_ids is not None else [None] * n,
        num_computed_tokens=list(num_computed_tokens),
        num_output_tokens=[0] * n,
    )
    return make_scheduler_output(
        cached_reqs=cached,
        num_scheduled_tokens=(
            num_scheduled_tokens
            if num_scheduled_tokens is not None
            else dict.fromkeys(req_ids, 1)
        ),
        finished_req_ids=finished_req_ids,
    )


class MultimodalStub(torch.nn.Module):
    """A multimodal model that is its own language model."""

    def get_language_model(self):
        return self


class EncoderGraphModel(MultimodalStub):
    supports_rbln_encoder_graph = True
    rbln_encoder_input_keys = ("pixel_values",)

    def __init__(self, budgets):
        super().__init__()
        self.budgets = budgets

    def get_rbln_encoder_token_budgets(self, vllm_config):
        return self.budgets

    def get_rbln_encoder_input_specs(self, token_budget):
        return [EncoderInput("pixels", (token_budget, 1), axis=0, pad=0.0)]

    # Not reached when the state is built.
    get_encoder_cudagraph_item_specs = MagicMock()
    select_encoder_cudagraph_items = get_rbln_encoder_module = MagicMock()
    prepare_rbln_encoder_replay_buffers = MagicMock()
