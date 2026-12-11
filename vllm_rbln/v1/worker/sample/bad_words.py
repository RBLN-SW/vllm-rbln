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
"""Bad words: upstream's `gpu/sample/bad_words.BadWordsState`, matched against
the host token history in place of its Triton kernel."""

import numpy as np
import torch
from vllm.sampling_params import SamplingParams

from vllm_rbln.v1.worker.states import RequestState


class BadWordsState:
    def __init__(self, req_states: RequestState, device: torch.device) -> None:
        self.req_states = req_states
        self.device = device
        self.bad_words: list[list[list[int]]] = [[]] * req_states.max_num_reqs

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self.bad_words[req_idx] = sampling_params.bad_words_token_ids or []
        return bool(self.bad_words[req_idx])

    def apply(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> torch.Tensor:
        rows: list[int] = []
        token_ids: list[int] = []
        req_states = self.req_states
        for row, slot in enumerate(idx_mapping_np):
            if not self.bad_words[slot]:
                continue
            prompt_len = int(req_states.prompt_len.np[slot])
            output = req_states.all_token_ids.np[slot, prompt_len : pos_np[row] + 1]
            for bad_word in self.bad_words[slot]:
                # A word's last token is banned once the output ends with the
                # rest of the word.
                prefix = bad_word[:-1]
                if len(prefix) > output.size:
                    continue
                if np.array_equal(output[output.size - len(prefix) :], prefix):
                    rows.append(row)
                    token_ids.append(bad_word[-1])
        if rows:
            index = (
                torch.tensor(rows, device=self.device),
                torch.tensor(token_ids, device=self.device),
            )
            neg_inf = torch.tensor(
                float("-inf"), dtype=logits.dtype, device=self.device
            )
            logits.index_put_(index, neg_inf)
        return logits
