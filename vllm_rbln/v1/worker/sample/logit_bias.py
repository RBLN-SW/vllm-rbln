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
"""Allowed token ids, logit bias and min tokens: upstream's
`gpu/sample/logit_bias.LogitBiasState`, with the token lists on the host and
eager gathers and scatters in place of its Triton kernel."""

import numpy as np
import torch
from vllm.sampling_params import SamplingParams

from vllm_rbln.v1.worker.states import RequestState


class LogitBiasState:
    def __init__(self, req_states: RequestState, device: torch.device) -> None:
        self.prompt_len_np = req_states.prompt_len
        self.device = device
        max_num_reqs = req_states.max_num_reqs

        empty = np.zeros(0, dtype=np.int64)
        self.allowed_token_ids = [empty] * max_num_reqs
        self.logit_bias_token_ids = [empty] * max_num_reqs
        self.logit_bias = [np.zeros(0, dtype=np.float32)] * max_num_reqs
        self.min_lens = np.zeros(max_num_reqs, dtype=np.int64)
        self.stop_token_ids = [empty] * max_num_reqs

        # Using any of the above.
        self.use_logit_bias = np.zeros(max_num_reqs, dtype=bool)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        allowed_token_ids = sampling_params.allowed_token_ids or []
        self.allowed_token_ids[req_idx] = np.array(allowed_token_ids, dtype=np.int64)

        logit_bias = sampling_params.logit_bias or {}
        self.logit_bias_token_ids[req_idx] = np.array(
            list(logit_bias.keys()), dtype=np.int64
        )
        self.logit_bias[req_idx] = np.array(list(logit_bias.values()), np.float32)

        min_tokens = sampling_params.min_tokens
        self.min_lens[req_idx] = int(self.prompt_len_np[req_idx]) + min_tokens
        stop_token_ids = sampling_params.all_stop_token_ids
        if min_tokens == 0 or not stop_token_ids:
            stop_token_ids = set()
        self.stop_token_ids[req_idx] = np.array(sorted(stop_token_ids), np.int64)

        use_logit_bias = bool(allowed_token_ids or logit_bias or stop_token_ids)
        self.use_logit_bias[req_idx] = use_logit_bias
        return use_logit_bias

    def apply(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> torch.Tensor:
        if not np.any(self.use_logit_bias[idx_mapping_np]):
            return logits

        # Allowed token ids: every other token of the row goes to -inf.
        rows, token_ids = self._entries(self.allowed_token_ids, idx_mapping_np)
        if rows.size:
            rows_dev, token_ids_dev = self._to_device(rows), self._to_device(token_ids)
            allowed_logits = logits[rows_dev, token_ids_dev]
            logits.index_fill_(0, self._to_device(np.unique(rows)), float("-inf"))
            logits.index_put_((rows_dev, token_ids_dev), allowed_logits)

        # Logit bias.
        rows, token_ids = self._entries(self.logit_bias_token_ids, idx_mapping_np)
        if rows.size:
            bias = np.concatenate([self.logit_bias[s] for s in idx_mapping_np])
            index = (self._to_device(rows), self._to_device(token_ids))
            # The bias takes the logits' dtype first, as the RBLN sampler's did.
            bias_dev = self._to_device(bias).to(logits.dtype)
            logits.index_put_(index, logits[index] + bias_dev)

        # Min tokens: the stop tokens go to -inf until the request is long
        # enough. pos is the position of the token sampled from.
        too_short = pos_np + 1 < self.min_lens[idx_mapping_np]
        rows, token_ids = self._entries(
            self.stop_token_ids, idx_mapping_np, keep=too_short
        )
        if rows.size:
            index = (self._to_device(rows), self._to_device(token_ids))
            neg_inf = torch.tensor(
                float("-inf"), dtype=logits.dtype, device=self.device
            )
            logits.index_put_(index, neg_inf)
        return logits

    def _entries(
        self,
        per_slot: list[np.ndarray],
        idx_mapping_np: np.ndarray,
        keep: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """(row, token id) of every entry of the batch's slots in `per_slot`."""
        lists = [
            per_slot[slot] if keep is None or keep[row] else per_slot[slot][:0]
            for row, slot in enumerate(idx_mapping_np)
        ]
        rows = np.repeat(
            np.arange(len(lists), dtype=np.int64), [len(ids) for ids in lists]
        )
        return rows, np.concatenate(lists)

    def _to_device(self, host: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(host).to(self.device)
