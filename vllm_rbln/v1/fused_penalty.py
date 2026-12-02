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
from types import FunctionType
from typing import Literal, NamedTuple

import numpy as np
import torch

from vllm_rbln.v1.sampler_graphs import (
    CHUNK,
    k_cap,
    rbln_greedy_sample,
    rbln_top_k_top_p_sample,
)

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


def row_layout(num_rows: int, vocab_size: int) -> tuple[int, int]:
    """(rows, row_vocab) of the fused graph for a batch of `num_rows`."""
    # A batch of one is split into two half-vocab rows.
    # TODO: drop the split once the pinned compiler fixes batch-1 chunk gather.
    per_req = 2 if num_rows == 1 else 1
    return num_rows * per_req, vocab_size // per_req


def k_buckets(row_vocab: int, base: Sequence[int] = K_BUCKETS) -> tuple[int, ...]:
    """The chunk-slot counts a row of `row_vocab` compiles graphs for."""
    cap = k_cap(row_vocab)
    return tuple(sorted({b for b in base if b < cap} | {cap}))


class _Request:
    """Lane store of one request. Slots fill in first-seen order, and only a
    step's draft slots are ever taken back."""

    __slots__ = (
        "is_vocab_split",
        "half_vocab_size",
        "repetition_penalty",
        "frequency_penalty",
        "presence_penalty",
        "has_penalties",
        "has_repetition_penalty",
        "fits",
        "chunk_to_slot_by_row",
        "seen_token_ids",
        "output_token_counts",
        "num_processed_output_tokens",
        "chunk_indices",
        "lanes",
    )

    def __init__(
        self,
        split: bool,
        vocab_size: int,
        capacity: int,
        rep: float,
        freq: float,
        pres: float,
    ):
        self.is_vocab_split = split
        self.half_vocab_size = vocab_size // 2
        self.repetition_penalty = np.float16(rep)
        self.frequency_penalty = float(freq)
        self.presence_penalty = float(pres)
        self.has_penalties = (
            rep != 1.0 or self.frequency_penalty != 0.0 or self.presence_penalty != 0.0
        )
        self.has_repetition_penalty = rep != 1.0
        self.fits = not self.has_repetition_penalty or _FP16_TINY <= rep <= _FP16_MAX
        rows = 2 if split else 1
        self.chunk_to_slot_by_row: list[dict[int, int]] = [{} for _ in range(rows)]
        self.seen_token_ids: set[int] = set()
        self.output_token_counts: dict[int, int] = {}
        self.num_processed_output_tokens = 0
        self.chunk_indices = np.zeros((rows, capacity), np.int32)
        self.lanes = np.empty((rows, 3, capacity, CHUNK), np.float16)

    @property
    def used(self) -> int:
        return max(len(s) for s in self.chunk_to_slot_by_row)

    def _grow(self) -> None:
        n = self.chunk_indices.shape[1]
        cidx = np.zeros((self.chunk_indices.shape[0], 2 * n), np.int32)
        lanes = np.empty((self.lanes.shape[0], 3, 2 * n, CHUNK), np.float16)
        cidx[:, :n] = self.chunk_indices
        lanes[:, :, :n] = self.lanes
        self.chunk_indices, self.lanes = cidx, lanes

    def _lane(self, token: int) -> tuple[int, int, int]:
        """(row, slot, lane) of `token`, taking a new slot on first touch."""
        row, t = (
            (1, token - self.half_vocab_size)
            if self.is_vocab_split and token >= self.half_vocab_size
            else (0, token)
        )
        slots = self.chunk_to_slot_by_row[row]
        chunk = t // CHUNK
        s = slots.get(chunk)
        if s is None:
            s = len(slots)
            if s >= self.chunk_indices.shape[1]:
                self._grow()
            slots[chunk] = s
            self.chunk_indices[row, s] = chunk
            self.lanes[row, :, s] = _IDENTITY
        return row, s, t % CHUNK

    def add_bias(self, token: int, value: float) -> None:
        if abs(value) > _FP16_MAX:
            self.fits = False
            return
        row, s, lane = self._lane(token)
        self.lanes[row, ADD, s, lane] = value

    def add_prompt(self, token: int) -> None:
        if token not in self.seen_token_ids:
            self.seen_token_ids.add(token)
            row, s, lane = self._lane(token)
            self.lanes[row, MUL, s, lane] = self.repetition_penalty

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
            row, s, lane = self._lane(token)
            self.lanes[row, SUB, s, lane] = sub


class FusedPenaltyState:
    """Per-request host state, updated with only the tokens added each step."""

    def __init__(self, base_buckets: Sequence[int] = K_BUCKETS):
        self.base_buckets = tuple(base_buckets)
        # Keyed by (request id, split layout).
        self._reqs: dict[tuple[str, bool], _Request] = {}
        self._cidx: np.ndarray | None = None
        self._lanes: np.ndarray | None = None

    def forget(self, req_ids: Iterable[str]) -> None:
        """Drop finished requests. A step lists only the requests it schedules,
        so absence from one step does not mean a request is gone."""
        for rid in req_ids:
            self._reqs.pop((rid, False), None)
            self._reqs.pop((rid, True), None)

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

    def update(
        self,
        req_ids: Sequence[str],
        prompt_fn: Callable[[int], np.ndarray],
        output_token_ids: Sequence[Sequence[int] | np.ndarray],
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
            num_rows == 1,
        )
        return self._fit_and_copy_out(reqs, vocab_size, num_rows, {})

    def _sync_requests(
        self,
        req_ids: Sequence[str],
        prompt_fn: Callable[[int], np.ndarray],
        output_token_ids: Sequence[Sequence[int] | np.ndarray],
        rep: np.ndarray,
        freq: np.ndarray,
        pres: np.ndarray,
        biases: dict[int, dict[int, float]],
        vocab_size: int,
        split: bool,
    ) -> list[_Request]:
        """Add the outputs since the last step to each request's lanes."""
        reqs = []
        for i, rid in enumerate(req_ids):
            outs = output_token_ids[i] if i < len(output_token_ids) else ()
            n_out = len(outs)
            req = self._reqs.get((rid, split))
            if req is not None and n_out < req.num_processed_output_tokens:
                req = None
            # Tokens already written are all resolved ids.
            start = req.num_processed_output_tokens if req is not None else 0
            for j in range(start, n_out):
                if outs[j] < 0:  # async placeholder
                    n_out = j
                    break
            if req is None:
                req = self._reqs[rid, split] = _Request(
                    split,
                    vocab_size,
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
        row_vocab = row_layout(num_rows, vocab_size)[1]
        k = next((b for b in k_buckets(row_vocab, self.base_buckets) if b >= need), 0)
        if not k:
            return None
        return self._copy_out(reqs, vocab_size, num_rows, k, edits)

    def _copy_out(self, reqs, vocab_size, num_rows, k, edits):
        """Fill the step buffers. `reqs[i]` is row i's request or None, and
        `edits[i]` its (row, slot, lane, parameter, value) overrides."""
        rows, row_vocab = row_layout(num_rows, vocab_size)
        per_req = rows // num_rows
        if (
            self._cidx is None
            or self._lanes is None
            or self._cidx.shape[0] < rows
            or self._cidx.shape[1] != k
        ):
            self._cidx = np.zeros((rows, k), np.int32)
            self._lanes = np.empty((rows, 3, k, CHUNK), np.float16)
        cidx, lanes = self._cidx[:rows], self._lanes[:rows]
        for out in range(rows):
            i, r = divmod(out, per_req)
            req = reqs[i] if i < len(reqs) else None
            n = len(req.chunk_to_slot_by_row[r]) if req is not None else 0
            if n == 0:
                cidx[out] = 0
                lanes[out] = _IDENTITY[:, None, :]
                continue
            assert req is not None
            cidx[out, :n] = req.chunk_indices[r, :n]
            cidx[out, n:] = req.chunk_indices[r, 0]
            lanes[out, :, :n] = req.lanes[r, :, :n]
            for token_row, slot, lane, parameter, value in edits.get(i, ()):
                if token_row == r:
                    lanes[out, parameter, slot, lane] = value
            # After the edits, so slot 0's duplicates carry them.
            lanes[out, :, n:] = lanes[out, :, :1]
        return (
            rows,
            row_vocab,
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


FusedGraphKind = Literal["penalize", "greedy", "top_k_top_p"]


def fused_graph_fn(
    kind: FusedGraphKind, rows: int, row_vocab: int, k: int
) -> Callable[..., torch.Tensor]:
    def penalize(logits, cidx, lanes):
        return apply_fused_penalty(logits, cidx, lanes, rows, row_vocab, k)

    def greedy(logits, cidx, lanes):
        return rbln_greedy_sample(penalize(logits, cidx, lanes))

    def top_k_top_p(logits, cidx, lanes, temperature, top_k, top_p):
        logits = penalize(logits, cidx, lanes)
        return rbln_top_k_top_p_sample(logits, temperature, top_k, top_p)

    graphs: dict[str, Callable[..., torch.Tensor]] = {
        "penalize": penalize,
        "greedy": greedy,
        "top_k_top_p": top_k_top_p,
    }
    fn = graphs[kind]
    # Dynamo caps compiled entries per code object, so each key gets its own.
    code = fn.__code__.replace(co_name=f"fused_{kind}_{rows}x{row_vocab}_k{k}")
    return FunctionType(code, fn.__globals__, code.co_name, None, fn.__closure__)
