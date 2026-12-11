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

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm_rbln.v1.worker.sample.logit_bias import LogitBiasState
    from vllm_rbln.v1.worker.sample.penalties import PenaltiesState
    from vllm_rbln.v1.worker.states import RequestState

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
    cidx: torch.Tensor  # [rows, k] int32 chunk ids
    lanes: torch.Tensor  # [rows, 3, k, CHUNK] fp16 (add, mul, sub)


def k_buckets(vocab_size: int, base: Sequence[int] = K_BUCKETS) -> tuple[int, ...]:
    """The chunk-slot counts a row of `vocab_size` compiles graphs for, capped at
    its chunk count."""
    cap = vocab_size // CHUNK
    return tuple(sorted({b for b in base if b < cap} | {cap}))


def supports_vocab(vocab_size: int) -> bool:
    return vocab_size > 0 and vocab_size % CHUNK == 0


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
        slots: np.ndarray,
        pos_np: np.ndarray,
        req_states: "RequestState",
        penalties: "PenaltiesState",
        logit_bias: "LogitBiasState",
        logits_shape: torch.Size,
        device: torch.device,
    ) -> FusedPenaltyPlan | None:
        """The plan for a step sampling the requests in `slots` from the tokens
        at `pos_np`, or None when the step keeps the eager path, read from the
        slot state: a request's id is its slot's."""
        num_rows, vocab_size = logits_shape
        if not supports_vocab(vocab_size):
            return None
        biases = {
            i: dict(zip(logit_bias.logit_bias_token_ids[slot].tolist(), values))
            for i, slot in enumerate(slots.tolist())
            if (values := logit_bias.logit_bias[slot].tolist())
        }
        if not (biases or penalties.use_penalty[slots].any()):
            return None
        prompt_len = req_states.prompt_len.np[slots]
        history = req_states.all_token_ids.np
        step = self.update(
            [str(slot) for slot in slots.tolist()],
            lambda i: history[slots[i], : prompt_len[i]],
            [
                history[slot, prompt_len[i] : pos_np[i] + 1]
                for i, slot in enumerate(slots)
            ],
            penalties.repetition_penalty[slots],
            penalties.frequency_penalty[slots],
            penalties.presence_penalty[slots],
            biases,
            vocab_size,
            num_rows,
        )
        return None if step is None else _to_device(step, device)

    def plan_with_drafts(
        self,
        req_slots: np.ndarray,
        pos_np: np.ndarray,
        drafts: Sequence[Sequence[int]],
        num_draft_tokens: Sequence[int],
        num_spec_tokens: int,
        req_states: "RequestState",
        penalties: "PenaltiesState",
        vocab_size: int,
        device: torch.device,
    ) -> FusedPenaltyPlan | None:
        """The plan for a rejection-sampling step, or None to keep the upstream path.

        Target rows, then bonus rows. A target row counts the drafts before it,
        a bonus row every draft. Read from the slot state: `pos_np` is each
        request's last token before its drafts, and `num_draft_tokens` covers
        the padded batch.
        """
        if not supports_vocab(vocab_size) or not penalties.use_penalty[req_slots].any():
            return None
        prompt_len = req_states.prompt_len.np[req_slots]
        history = req_states.all_token_ids.np
        reqs = self._sync_requests(
            [str(slot) for slot in req_slots.tolist()],
            lambda i: history[req_slots[i], : prompt_len[i]],
            [
                history[slot, prompt_len[i] : pos_np[i] + 1]
                for i, slot in enumerate(req_slots)
            ],
            penalties.repetition_penalty[req_slots],
            penalties.frequency_penalty[req_slots],
            penalties.presence_penalty[req_slots],
            {},
            vocab_size,
        )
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
        return None if step is None else _to_device(step, device)

    def forget(self, req_ids: Iterable[str]) -> None:
        """Drop finished requests. A step lists only the requests it schedules,
        so absence from one step does not mean a request is gone."""
        for rid in req_ids:
            self._reqs.pop(rid, None)

    def k_buckets(self, vocab_size: int) -> tuple[int, ...]:
        """Every `k` a plan over `vocab_size` can take."""
        return k_buckets(vocab_size, self.base_buckets)

    def identity_plan(
        self, num_rows: int, device: torch.device, k: int
    ) -> FusedPenaltyPlan:
        """A plan that changes nothing, at chunk-slot count `k`. Used for warm-up."""
        return _to_device(self._copy_out([], num_rows, k, {}), device)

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
    ) -> FusedPenaltyPlan | None:
        """Write this step's new tokens into the lanes. Return the host plan.

        `num_rows` is the padded batch. Rows past `len(req_ids)` are identity.
        `k` is the smallest bucket that fits the live requests. None when a
        request's lane values do not fit fp16.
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
        """`_copy_out` at the smallest k that fits `reqs`, None when a request's
        lanes do not fit fp16."""
        live = [req for req in reqs if req is not None]
        if not all(req.fits for req in live):
            return None
        need = max((req.used for req in live), default=0)
        k = min(b for b in k_buckets(vocab_size, self.base_buckets) if b >= need)
        return self._copy_out(reqs, num_rows, k, edits)

    def _copy_out(self, reqs, rows, k, edits):
        """Fill the step buffers. `reqs[i]` is row i's request or None, and
        `edits[i]` its (slot, lane, parameter, value) overrides."""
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
        return FusedPenaltyPlan(torch.from_numpy(cidx), torch.from_numpy(lanes))


def _to_device(plan: FusedPenaltyPlan, device: torch.device) -> FusedPenaltyPlan:
    return FusedPenaltyPlan(plan.cidx.to(device), plan.lanes.to(device))


def apply_fused_penalty(
    logits: torch.Tensor,
    cidx: torch.Tensor,
    lanes: torch.Tensor,
) -> torch.Tensor:
    rows, vocab_size = logits.shape
    k = cidx.shape[1]
    l3 = logits.view(rows, vocab_size // CHUNK, CHUNK)
    i3 = cidx.view(rows, k, 1).expand(rows, k, CHUNK)
    v = torch.gather(l3, 1, i3) + lanes[:, ADD]
    mul = lanes[:, MUL]
    v = (torch.where(v > 0, v / mul, v * mul) - lanes[:, SUB]).to(l3.dtype)
    return l3.scatter(1, i3, v).view(logits.shape)
