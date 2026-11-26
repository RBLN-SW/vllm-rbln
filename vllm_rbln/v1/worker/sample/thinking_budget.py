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
"""Per-request thinking token budgets: upstream's
`gpu/sample/thinking_budget.ThinkingBudgetState`, matched against the host
token history in place of its Triton kernels."""

import numpy as np
import torch
from vllm.config.reasoning import ReasoningConfig
from vllm.sampling_params import SamplingParams

from vllm_rbln.v1.worker.states import RequestState

_INT32_MAX = np.iinfo(np.int32).max


class ThinkingBudgetState:
    def __init__(
        self, req_states: RequestState, reasoning_config: ReasoningConfig | None
    ) -> None:
        self.req_states = req_states
        max_num_reqs = req_states.max_num_reqs

        start_ids = (
            []
            if reasoning_config is None
            else reasoning_config.reasoning_start_token_ids or []
        )
        end_ids = (
            []
            if reasoning_config is None
            else reasoning_config.reasoning_end_token_ids or []
        )
        natural_end_ids = (
            []
            if reasoning_config is None
            else reasoning_config.natural_reasoning_end_token_ids or []
        )
        self.enabled = bool(start_ids and end_ids and natural_end_ids)

        # -1 means no budget.
        self.thinking_token_budget = np.full(max_num_reqs, -1, dtype=np.int64)
        self.use_thinking_budget = np.zeros(max_num_reqs, dtype=bool)
        # The last start and natural end marker each slot's committed tokens
        # hold, and where the next scan for them starts.
        self.cached_last_start = np.full(max_num_reqs, -1, dtype=np.int64)
        self.cached_last_end = np.full(max_num_reqs, -1, dtype=np.int64)
        self.cached_scan_pos = np.zeros(max_num_reqs, dtype=np.int64)

        self.reasoning_start_token_ids = np.array(start_ids, dtype=np.int32)
        self.natural_reasoning_end_token_ids = np.array(natural_end_ids, np.int32)
        self.reasoning_end_token_ids = np.array(end_ids, dtype=np.int32)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        if not self.enabled:
            return False
        budget = sampling_params.thinking_token_budget
        use_thinking_budget = budget is not None
        self.use_thinking_budget[req_idx] = use_thinking_budget
        self.thinking_token_budget[req_idx] = (
            -1 if budget is None else min(budget, _INT32_MAX)
        )
        self.cached_last_start[req_idx] = -1
        self.cached_last_end[req_idx] = -1
        self.cached_scan_pos[req_idx] = 0
        return use_thinking_budget

    def apply(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> None:
        """Force the next token of the reasoning end sequence on a row whose
        open reasoning, through the row's position, has used up its budget."""
        if not self.enabled or not np.any(self.use_thinking_budget[idx_mapping_np]):
            return

        rows: list[int] = []
        token_ids: list[int] = []
        end_ids = self.reasoning_end_token_ids
        for row, slot in enumerate(idx_mapping_np):
            budget = self.thinking_token_budget[slot]
            if budget < 0:
                continue
            total_len = int(pos_np[row]) + 1
            tokens = self.req_states.all_token_ids.np[slot, :total_len]
            last_start, last_end = self._update_markers(slot, tokens)
            if last_start < 0 or last_start <= last_end:
                continue
            # Reasoning a resumed prompt already holds counts against the budget.
            reasoning_start = last_start + self.reasoning_start_token_ids.size
            if total_len - reasoning_start < budget:
                continue
            # A tail that already holds a prefix of the end sequence continues
            # from the next token of it.
            end_prefix_len = 0
            for prefix_len in range(1, min(end_ids.size - 1, total_len) + 1):
                if np.array_equal(
                    tokens[total_len - prefix_len :], end_ids[:prefix_len]
                ):
                    end_prefix_len = prefix_len
            rows.append(row)
            token_ids.append(int(end_ids[end_prefix_len]))
        if rows:
            index = (
                torch.tensor(rows, device=logits.device),
                torch.tensor(token_ids, device=logits.device),
            )
            forced = torch.tensor(1.0e9, dtype=logits.dtype, device=logits.device)
            logits.index_put_(index, forced)

    def _update_markers(self, slot: int, tokens: np.ndarray) -> tuple[int, int]:
        """Scan the slot's tokens past the cached position for the markers.
        Only the accepted history is cached: tokens past it are drafts, which
        verification may reject, so they are scanned but not remembered."""
        start_ids = self.reasoning_start_token_ids
        natural_end_ids = self.natural_reasoning_end_token_ids
        max_len = max(start_ids.size, natural_end_ids.size)
        drafts_from = min(tokens.size, int(self.req_states.total_len.np[slot]))
        drafts = tokens[max(drafts_from - (max_len - 1), 0) :]
        tokens = tokens[:drafts_from]
        total_len = tokens.size
        scan_pos = int(self.cached_scan_pos[slot])
        last_start = int(self.cached_last_start[slot])
        last_end = int(self.cached_last_end[slot])
        if scan_pos > total_len:
            # The history shrank: scan it all again.
            scan_pos, last_start, last_end = 0, -1, -1

        start = _last_match(tokens[scan_pos:], start_ids)
        if start >= 0:
            last_start = scan_pos + start
        end = _last_match(tokens[scan_pos:], natural_end_ids)
        if end >= 0:
            last_end = scan_pos + end

        self.cached_last_start[slot] = last_start
        self.cached_last_end[slot] = last_end
        self.cached_scan_pos[slot] = max(total_len - (max_len - 1), 0)

        if drafts.size > total_len - int(self.cached_scan_pos[slot]):
            offset = int(self.cached_scan_pos[slot])
            if (start := _last_match(drafts, start_ids)) >= 0:
                last_start = max(last_start, offset + start)
            if (end := _last_match(drafts, natural_end_ids)) >= 0:
                last_end = max(last_end, offset + end)
        return last_start, last_end


def _last_match(tokens: np.ndarray, marker: np.ndarray) -> int:
    """The start of the last occurrence of `marker` in `tokens`, or -1."""
    if tokens.size < marker.size:
        return -1
    windows = np.lib.stride_tricks.sliding_window_view(tokens, marker.size)
    matches = np.flatnonzero((windows == marker).all(axis=1))
    return int(matches[-1]) if matches.size else -1
