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
"""Repetition / frequency / presence penalties and logit bias, fused into the
sampling graph.

The host keeps, per request, the 64-wide vocab chunks of the tokens it has seen
or biased, with three lane parameters (add, mul, sub). The sampling graph
gathers only those chunks, penalizes them, and scatters them back.

Invariants the scatter relies on:
- A lane no token touched holds (0, 1, 0), so rewriting it is a no-op.
- Slots past a row's last used chunk repeat slot 0, so duplicate scatter
  targets always carry identical values.

See docs/fused_sampling.md.
"""

import dataclasses
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinTokensLogitsProcessor,
)
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.worker.gpu_input_batch import InputBatch

CHUNK = 64
K_BUCKETS = (256, 512, 1024)
ADD, MUL, SUB = 0, 1, 2

# Lanes are fp16: a value outside its finite normal range keeps the request on
# the existing path rather than turning into inf or 0.
_FP16_MAX = float(np.finfo(np.float16).max)
_FP16_TINY = float(np.finfo(np.float16).tiny)

_IDENTITY = np.zeros((3, CHUNK), np.float16)
_IDENTITY[MUL] = 1.0


class FusedPenaltyPlan(NamedTuple):
    rows: int
    row_vocab: int
    k: int
    cidx: torch.Tensor  # [rows, k] int32 chunk ids
    lanes: torch.Tensor  # [rows, 3, k, CHUNK] fp16 (add, mul, sub)


def k_buckets(vocab_size: int, base: Sequence[int] = K_BUCKETS) -> tuple[int, ...]:
    """The chunk-slot counts a row of `vocab_size` compiles graphs for, capped at
    its chunk count."""
    cap = vocab_size // CHUNK
    return tuple(sorted({b for b in base if b < cap} | {cap}))


def supports_vocab(vocab_size: int) -> bool:
    return vocab_size > 0 and vocab_size % CHUNK == 0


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


class _Request:
    """Lane store of one request. Slots fill in first-seen order, and only a
    step's draft slots are ever taken back."""

    __slots__ = (
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "has_penalties",
        "has_repetition_penalty",
        "fits",
        "chunk_to_slot",
        "seen_token_ids",
        "output_token_counts",
        "num_processed_output_tokens",
        "chunk_indices",
        "lanes",
    )

    def __init__(
        self,
        capacity: int,
        rep: float,
        freq: float,
        pres: float,
    ):
        self.repetition_penalty = np.float16(rep)
        self.frequency_penalty = float(freq)
        self.presence_penalty = float(pres)
        self.has_penalties = (
            rep != 1.0 or self.frequency_penalty != 0.0 or self.presence_penalty != 0.0
        )
        self.has_repetition_penalty = rep != 1.0
        self.fits = not self.has_repetition_penalty or _FP16_TINY <= rep <= _FP16_MAX
        self.chunk_to_slot: dict[int, int] = {}
        self.seen_token_ids: set[int] = set()
        self.output_token_counts: dict[int, int] = {}
        self.num_processed_output_tokens = 0
        self.chunk_indices = np.zeros(capacity, np.int32)
        self.lanes = np.empty((3, capacity, CHUNK), np.float16)

    @property
    def used(self) -> int:
        return len(self.chunk_to_slot)

    def _grow(self) -> None:
        n = self.chunk_indices.shape[0]
        cidx = np.zeros(2 * n, np.int32)
        lanes = np.empty((3, 2 * n, CHUNK), np.float16)
        cidx[:n] = self.chunk_indices
        lanes[:, :n] = self.lanes
        self.chunk_indices, self.lanes = cidx, lanes

    def _lane(self, token: int) -> tuple[int, int]:
        """(slot, lane) of `token`, taking a new slot on first touch."""
        slots = self.chunk_to_slot
        chunk = token // CHUNK
        s = slots.get(chunk)
        if s is None:
            s = len(slots)
            if s >= self.chunk_indices.shape[0]:
                self._grow()
            slots[chunk] = s
            self.chunk_indices[s] = chunk
            self.lanes[:, s] = _IDENTITY
        return s, token % CHUNK

    def add_bias(self, token: int, value: float) -> None:
        if abs(value) > _FP16_MAX:
            self.fits = False
            return
        s, lane = self._lane(token)
        self.lanes[ADD, s, lane] = value

    def add_prompt(self, token: int) -> None:
        if token not in self.seen_token_ids:
            self.seen_token_ids.add(token)
            s, lane = self._lane(token)
            self.lanes[MUL, s, lane] = self.repetition_penalty

    def add_output(self, token: int) -> None:
        if self.has_repetition_penalty:
            self.add_prompt(token)
        if self.frequency_penalty or self.presence_penalty:
            c = self.output_token_counts[token] = (
                self.output_token_counts.get(token, 0) + 1
            )
            sub = self.frequency_penalty * c + self.presence_penalty
            if abs(sub) > _FP16_MAX:
                self.fits = False
                return
            s, lane = self._lane(token)
            self.lanes[SUB, s, lane] = sub


class FusedPenaltyState:
    """Per-request host state, updated with only the tokens added each step."""

    def __init__(self, base_buckets: Sequence[int] = K_BUCKETS):
        self.base_buckets = tuple(base_buckets)
        self._reqs: dict[str, _Request] = {}
        self._cidx: np.ndarray | None = None
        self._lanes: np.ndarray | None = None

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
        reqs = self._sync_requests(*args, vocab_size)
        drafts = sampling_metadata.spec_token_ids
        num_targets = len(num_draft_tokens) * num_spec_tokens
        rows: list[_Request | None] = [None] * (num_targets + len(num_draft_tokens))
        edits: dict[int, list[tuple[int, int, int, float]]] = {}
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
                    row_edits: list[tuple[int, int, int, float]] = []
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
                slots = req.chunk_to_slot
                for chunk in list(slots)[n:]:
                    del slots[chunk]
        if step is None:
            return None
        num_rows, row_vocab, k, cidx, lanes = step
        return FusedPenaltyPlan(
            num_rows, row_vocab, k, cidx.to(device), lanes.to(device)
        )

    def forget(self, req_ids: Iterable[str]) -> None:
        """Drop finished requests. A step lists only the requests it schedules,
        so absence from one step does not mean a request is gone."""
        for rid in req_ids:
            self._reqs.pop(rid, None)

    def k_buckets(self, logits_shape: torch.Size) -> tuple[int, ...]:
        """Every `k` a plan for `logits_shape` can take."""
        return k_buckets(logits_shape[1], self.base_buckets)

    def identity_plan(
        self, logits_shape: torch.Size, device: torch.device, k: int
    ) -> FusedPenaltyPlan:
        """A plan that changes nothing, at chunk-slot count `k`. Used for warm-up."""
        num_rows, vocab_size = logits_shape
        rows, row_vocab, k, cidx, lanes = self._copy_out(
            [], vocab_size, num_rows, k, {}
        )
        return FusedPenaltyPlan(rows, row_vocab, k, cidx.to(device), lanes.to(device))

    def update(
        self,
        req_ids: Sequence[str],
        prompt_fn: Callable[[int], np.ndarray],
        output_token_ids: Sequence[Sequence[int]],
        rep: np.ndarray,
        freq: np.ndarray,
        pres: np.ndarray,
        biases: dict[int, dict[int, float]],
        vocab_size: int,
        num_rows: int,
    ) -> tuple[int, int, int, torch.Tensor, torch.Tensor] | None:
        """Write this step's new tokens into the lanes. Return
        (rows, row_vocab, k, cidx, lanes).

        `num_rows` is the padded batch. Rows past `len(req_ids)` are identity.
        `k` is the smallest bucket that fits the live requests. None when one of
        them uses more chunks than any bucket holds.
        """
        reqs = self._sync_requests(
            req_ids,
            prompt_fn,
            output_token_ids,
            rep,
            freq,
            pres,
            biases,
            vocab_size,
        )
        return self._fit_and_copy_out(reqs, vocab_size, num_rows, {})

    def _sync_requests(
        self,
        req_ids: Sequence[str],
        prompt_fn: Callable[[int], np.ndarray],
        output_token_ids: Sequence[Sequence[int]],
        rep: np.ndarray,
        freq: np.ndarray,
        pres: np.ndarray,
        biases: dict[int, dict[int, float]],
        vocab_size: int,
    ) -> list[_Request]:
        """Add the outputs since the last step to each request's lanes."""
        reqs = []
        for i, rid in enumerate(req_ids):
            outs = output_token_ids[i] if i < len(output_token_ids) else ()
            n_out = len(outs)
            req = self._reqs.get(rid)
            if req is not None and n_out < req.num_processed_output_tokens:
                req = None
            # Tokens already written are all resolved ids.
            start = req.num_processed_output_tokens if req is not None else 0
            for j in range(start, n_out):
                if outs[j] < 0:  # async placeholder
                    n_out = j
                    break
            if req is None:
                req = self._reqs[rid] = _Request(
                    self.base_buckets[0],
                    float(rep[i]),
                    float(freq[i]),
                    float(pres[i]),
                )
                for t, v in biases.get(i, {}).items():
                    req.add_bias(int(t), v)
                if req.has_penalties:
                    # Frequency and presence only read output tokens.
                    if req.has_repetition_penalty:
                        for t in prompt_fn(i):
                            if 0 <= t < vocab_size:
                                req.add_prompt(int(t))
                    new_outputs = outs[:n_out]
                else:
                    new_outputs = ()
            else:
                new_outputs = (
                    outs[req.num_processed_output_tokens : n_out]
                    if req.has_penalties
                    else ()
                )
            for t in new_outputs:
                if 0 <= t < vocab_size:
                    req.add_output(int(t))
            req.num_processed_output_tokens = n_out
            reqs.append(req)
        return reqs

    def _fit_and_copy_out(self, reqs, vocab_size, num_rows, edits):
        """`_copy_out` at the smallest k that fits `reqs`, None when none does."""
        live = [req for req in reqs if req is not None]
        if not all(req.fits for req in live):
            return None
        need = max((req.used for req in live), default=0)
        k = next((b for b in k_buckets(vocab_size, self.base_buckets) if b >= need), 0)
        if not k:
            return None
        return self._copy_out(reqs, vocab_size, num_rows, k, edits)

    def _copy_out(self, reqs, vocab_size, num_rows, k, edits):
        """Fill the step buffers. `reqs[i]` is row i's request or None, and
        `edits[i]` its (slot, lane, parameter, value) overrides."""
        rows = num_rows
        if (
            self._cidx is None
            or self._lanes is None
            or self._cidx.shape[0] < rows
            or self._cidx.shape[1] != k
        ):
            self._cidx = np.zeros((rows, k), np.int32)
            self._lanes = np.empty((rows, 3, k, CHUNK), np.float16)
        cidx, lanes = self._cidx[:rows], self._lanes[:rows]
        for i in range(rows):
            req = reqs[i] if i < len(reqs) else None
            n = req.used if req is not None else 0
            if n == 0:
                cidx[i] = 0
                lanes[i] = _IDENTITY[:, None, :]
                continue
            assert req is not None
            cidx[i, :n] = req.chunk_indices[:n]
            cidx[i, n:] = req.chunk_indices[0]
            lanes[i, :, :n] = req.lanes[:, :n]
            for slot, lane, parameter, value in edits.get(i, ()):
                lanes[i, parameter, slot, lane] = value
            # After the edits, so slot 0's duplicates carry them.
            lanes[i, :, n:] = lanes[i, :, :1]
        return (
            rows,
            vocab_size,
            k,
            torch.from_numpy(cidx),
            torch.from_numpy(lanes),
        )


def apply_fused_penalty(
    logits: torch.Tensor,
    cidx: torch.Tensor,
    lanes: torch.Tensor,
    rows: int,
    row_vocab: int,
    k: int,
) -> torch.Tensor:
    l3 = logits.view(rows, row_vocab // CHUNK, CHUNK)
    i3 = cidx.view(rows, k, 1).expand(rows, k, CHUNK)
    v = torch.gather(l3, 1, i3) + lanes[:, ADD]
    mul = lanes[:, MUL]
    v = (torch.where(v > 0, v / mul, v * mul) - lanes[:, SUB]).to(l3.dtype)
    return l3.scatter(1, i3, v).view(logits.shape)
