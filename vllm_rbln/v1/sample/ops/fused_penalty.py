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
import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.worker.gpu_input_batch import InputBatch

from vllm_rbln.v1.fused_penalty import (
    _FP16_MAX,
    MUL,
    SUB,
    _Request,
)
from vllm_rbln.v1.fused_penalty import (
    K_BUCKETS as K_BUCKETS,
)
from vllm_rbln.v1.fused_penalty import (
    FusedPenaltyPlan as FusedPenaltyPlan,
)
from vllm_rbln.v1.fused_penalty import (
    FusedPenaltyState as _FusedPenaltyState,
)
from vllm_rbln.v1.fused_penalty import (
    apply_fused_penalty as apply_fused_penalty,
)
from vllm_rbln.v1.fused_penalty import (
    k_buckets as k_buckets,
)
from vllm_rbln.v1.fused_penalty import (
    row_layout as row_layout,
)
from vllm_rbln.v1.sampler_graphs import CHUNK as CHUNK
from vllm_rbln.v1.sampler_graphs import k_cap as k_cap
from vllm_rbln.v1.sampler_graphs import supports_vocab


def active_argmax_invariant(sampling_metadata: SamplingMetadata) -> list[Any]:
    """The min_p and other argmax-invariant processors a random-sampling step
    must run on the logits before sampling."""
    return [
        p
        for p in sampling_metadata.logitsprocs.argmax_invariant
        if getattr(p, "min_p_count", 1)
    ]


def without_penalties_and_logit_bias(
    sampling_metadata: SamplingMetadata,
) -> SamplingMetadata:
    """The metadata upstream `apply_logits_processors` should see when penalties
    and logit bias run in the sampling graph instead."""
    return dataclasses.replace(
        sampling_metadata,
        no_penalties=True,
        logitsprocs=LogitsProcessors(
            p
            for p in sampling_metadata.logitsprocs.all
            if not isinstance(p, LogitBiasLogitsProcessor)
        ),
    )


def keeps_logit_bias_order(sampling_metadata: SamplingMetadata) -> bool:
    """Whether running logit bias in the graph, after the eager processors, keeps
    upstream's order. Upstream applies it before custom non-argmax-invariant
    processors, which may read the biased logits."""
    return all(
        isinstance(p, (LogitBiasLogitsProcessor, MinTokensLogitsProcessor))
        for p in sampling_metadata.logitsprocs.non_argmax_invariant
    )


class FusedPenaltyState(_FusedPenaltyState):
    """Adapt legacy sampler metadata to the shared penalty planner."""

    def k_buckets(self, logits_shape: torch.Size) -> tuple[int, ...]:
        """Every `k` a plan for `logits_shape` can take."""
        return k_buckets(row_layout(*logits_shape)[1], self.base_buckets)

    def identity_plan(
        self, logits_shape: torch.Size, device: torch.device, k: int
    ) -> FusedPenaltyPlan:
        """A plan that changes nothing, at chunk-slot count `k`. Used for warm-up."""
        num_rows, vocab_size = logits_shape
        rows, row_vocab, k, cidx, lanes = self._copy_out(
            [], vocab_size, num_rows, k, {}
        )
        return FusedPenaltyPlan(rows, row_vocab, k, cidx.to(device), lanes.to(device))

    def plan(
        self,
        sampling_metadata: SamplingMetadata,
        input_batch: InputBatch,
        logits_shape: torch.Size,
        device: torch.device,
    ) -> FusedPenaltyPlan | None:
        """The plan for this step, or None when the step keeps the upstream path."""
        num_rows, vocab_size = logits_shape
        args = self._extract_update_args(sampling_metadata, input_batch, vocab_size)
        if args is None:
            return None
        step = self.update(*args, vocab_size, num_rows)
        if step is None:
            return None
        rows, row_vocab, k, cidx, lanes = step
        return FusedPenaltyPlan(rows, row_vocab, k, cidx.to(device), lanes.to(device))

    def _extract_update_args(
        self,
        sampling_metadata: SamplingMetadata,
        input_batch: InputBatch,
        vocab_size: int,
    ) -> (
        tuple[
            Sequence[str],
            Callable[[int], np.ndarray],
            Sequence[Sequence[int]],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            dict[int, dict[int, float]],
        ]
        | None
    ):
        """`update`'s per-request arguments, read from the step.

        Returns:
            (req_ids, prompt_fn, output_token_ids, rep, freq, pres, biases):
            the request ids, a function from a request's index to its prompt
            tokens, each request's output tokens, the repetition, frequency
            and presence penalty per request, and the logit bias per request
            index. None when the step keeps the upstream path.
        """
        holder = sampling_metadata.thinking_budget_state_holder
        if not supports_vocab(vocab_size) or (
            holder is not None and holder.has_tracked_requests()
        ):
            return None
        biases: dict[int, dict[int, float]] = next(
            (
                p.biases
                for p in sampling_metadata.logitsprocs.non_argmax_invariant
                if isinstance(p, LogitBiasLogitsProcessor)
            ),
            {},
        )
        if sampling_metadata.no_penalties and not biases:
            return None
        if biases and not keeps_logit_bias_order(sampling_metadata):
            return None

        n = input_batch.num_reqs
        if sampling_metadata.no_penalties:
            rep = np.ones(n, np.float32)
            freq = pres = np.zeros(n, np.float32)
            outputs: Sequence[Sequence[int]] = []
        else:
            rep = input_batch.repetition_penalties_cpu[:n]
            freq = input_batch.frequency_penalties_cpu[:n]
            pres = input_batch.presence_penalties_cpu[:n]
            outputs = sampling_metadata.output_token_ids

        def prompt(i: int) -> np.ndarray:
            return input_batch.token_ids_cpu[i, : input_batch.num_prompt_tokens[i]]

        return (
            input_batch.req_ids[:n],
            prompt,
            outputs,
            rep,
            freq,
            pres,
            biases,
        )

    def plan_with_drafts(
        self,
        sampling_metadata: SamplingMetadata,
        input_batch: InputBatch,
        num_draft_tokens: Sequence[int],
        num_spec_tokens: int,
        vocab_size: int,
        device: torch.device,
    ) -> FusedPenaltyPlan | None:
        """The plan for a rejection-sampling step, or None to keep the upstream path.

        Target rows, then bonus rows. A target row counts the drafts before it,
        a bonus row every draft.
        """
        args = self._extract_update_args(sampling_metadata, input_batch, vocab_size)
        if args is None:
            return None
        # Upstream rejects logit_bias with speculative decoding.
        assert not args[6]
        reqs = self._sync_requests(*args, vocab_size, False)
        drafts = sampling_metadata.spec_token_ids
        num_targets = len(num_draft_tokens) * num_spec_tokens
        rows: list[_Request | None] = [None] * (num_targets + len(num_draft_tokens))
        edits: dict[int, list[tuple[int, int, int, int, float]]] = {}
        first_target = 0
        # A draft takes a slot for this step only. Its slots are the newest.
        num_slots = [req.used for req in reqs]
        try:
            for i, req in enumerate(reqs):
                count = num_draft_tokens[i]
                rows[num_targets + i] = req
                if req.has_penalties:
                    if drafts is None or len(drafts[i]) != count:
                        return None
                    # Not an output yet: edit the step buffer only.
                    row_edits: list[tuple[int, int, int, int, float]] = []
                    draft_token_counts: dict[int, int] = {}
                    for pos, t in enumerate(drafts[i]):
                        if not 0 <= t < vocab_size:
                            return None
                        rows[first_target + pos] = req
                        edits[first_target + pos] = list(row_edits)
                        lane_pos = req._lane(t)
                        if req.has_repetition_penalty:
                            row_edits.append(
                                (*lane_pos, MUL, float(req.repetition_penalty))
                            )
                        if req.frequency_penalty or req.presence_penalty:
                            c = draft_token_counts[t] = draft_token_counts.get(t, 0) + 1
                            c += req.output_token_counts.get(t, 0)
                            sub = req.frequency_penalty * c + req.presence_penalty
                            if abs(sub) > _FP16_MAX:
                                return None
                            row_edits.append((*lane_pos, SUB, sub))
                    edits[num_targets + i] = row_edits
                first_target += count
            step = self._fit_and_copy_out(rows, vocab_size, len(rows), edits)
        finally:
            for req, n in zip(reqs, num_slots):
                slots = req.chunk_to_slot_by_row[0]
                for chunk in list(slots)[n:]:
                    del slots[chunk]
        if step is None:
            return None
        num_rows, row_vocab, k, cidx, lanes = step
        return FusedPenaltyPlan(
            num_rows, row_vocab, k, cidx.to(device), lanes.to(device)
        )
