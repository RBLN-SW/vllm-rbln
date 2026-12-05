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
"""Repetition, frequency and presence penalties: upstream's
`gpu/sample/penalties.PenaltiesState`.

Upstream keeps [max_num_reqs, vocab] token counts on the device and updates
them after each step. Here the counts come from the host token history, and
only the logits of the tokens a row has seen are gathered, penalized and
scattered back.
"""

import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.penalties import use_penalty

from vllm_rbln.v1.worker.states import RequestState


class PenaltiesState:
    def __init__(self, req_states: RequestState, device: torch.device) -> None:
        self.req_states = req_states
        self.device = device
        max_num_reqs = req_states.max_num_reqs

        self.repetition_penalty = np.ones(max_num_reqs, dtype=np.float32)
        self.frequency_penalty = np.zeros(max_num_reqs, dtype=np.float32)
        self.presence_penalty = np.zeros(max_num_reqs, dtype=np.float32)
        self.use_penalty = np.zeros(max_num_reqs, dtype=bool)
        # A slot's distinct prompt tokens, found the first time it is penalized.
        self._prompt_token_ids: dict[int, np.ndarray] = {}

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self.repetition_penalty[req_idx] = sampling_params.repetition_penalty
        self.frequency_penalty[req_idx] = sampling_params.frequency_penalty
        self.presence_penalty[req_idx] = sampling_params.presence_penalty
        self._prompt_token_ids.pop(req_idx, None)

        do_penalty = use_penalty(sampling_params)
        self.use_penalty[req_idx] = do_penalty
        return do_penalty

    def apply(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> torch.Tensor:
        penalized_rows = np.flatnonzero(self.use_penalty[idx_mapping_np])
        if penalized_rows.size == 0:
            return logits

        rows, token_ids, scales, counts = [], [], [], []
        for row in penalized_rows:
            slot = int(idx_mapping_np[row])
            seen, count = self._seen_tokens(slot, int(pos_np[row]) + 1)
            rows.append(np.full(seen.size, row, dtype=np.int64))
            token_ids.append(seen)
            scales.append(np.full(seen.size, self.repetition_penalty[slot]))
            counts.append(count)
        count = np.concatenate(counts).astype(np.float32)
        slots = idx_mapping_np[np.concatenate(rows)]

        index = (
            self._to_device(np.concatenate(rows)),
            self._to_device(np.concatenate(token_ids)),
        )
        penalized = logits[index]
        # Repetition: divide a positive logit by the penalty, multiply a
        # negative one, for a token in the prompt or the output.
        scale = self._to_device(np.concatenate(scales).astype(np.float32))
        penalized *= torch.where(penalized > 0, 1.0 / scale, scale)
        # Frequency and presence, for a token in the output.
        penalized -= self._to_device(self.frequency_penalty[slots] * count)
        penalized -= self._to_device(
            self.presence_penalty[slots] * (count > 0).astype(np.float32)
        )
        logits.index_put_(index, penalized)
        return logits

    def _seen_tokens(self, slot: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """(token ids, output counts) of the tokens the slot's prompt or output
        holds before `end`, the prompt ones only when repetition penalizes them."""
        req_states = self.req_states
        prompt_len = int(req_states.prompt_len.np[slot])
        output, output_count = np.unique(
            req_states.all_token_ids.np[slot, prompt_len:end], return_counts=True
        )
        if self.repetition_penalty[slot] == 1.0:
            return output.astype(np.int64), output_count
        prompt = self._prompt_token_ids.get(slot)
        if prompt is None:
            prompt = np.unique(req_states.all_token_ids.np[slot, :prompt_len])
            self._prompt_token_ids[slot] = prompt
        seen = np.union1d(prompt, output)
        count = np.zeros(seen.size, dtype=np.int64)
        count[np.searchsorted(seen, output)] = output_count
        return seen.astype(np.int64), count

    def _to_device(self, host: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(host).to(self.device)
