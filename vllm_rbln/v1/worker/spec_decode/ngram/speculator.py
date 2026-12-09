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
"""The n-gram speculator: upstream's `gpu/spec_decode/ngram/speculator.py`, on
the host token history in place of its Triton kernels.

A row drafts the tokens that followed the earlier occurrence of its history's
suffix: the longest suffix in `[prompt_lookup_min, prompt_lookup_max]` first,
then the rightmost occurrence. Every row returns `num_speculative_tokens`
drafts; a slot with nothing to draft holds the last sampled token, which the
verification rejects like any other draft.
"""

from typing import Any

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from vllm.config import VllmConfig

from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.spec_decode.speculator import BaseSpeculator
from vllm_rbln.v1.worker.states import RequestState


class NgramSpeculator(BaseSpeculator):
    def __init__(self, vllm_config: VllmConfig, req_states: RequestState) -> None:
        spec = vllm_config.speculative_config
        assert spec is not None
        assert spec.prompt_lookup_min is not None
        assert spec.prompt_lookup_max is not None
        assert 1 <= spec.prompt_lookup_min <= spec.prompt_lookup_max
        self.req_states = req_states
        self.num_speculative_steps = spec.num_speculative_tokens
        self.min_n = spec.prompt_lookup_min
        self.max_n = spec.prompt_lookup_max

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor | None,
        num_sampled: np.ndarray,
    ) -> np.ndarray:
        """[num_reqs, num_speculative_tokens] drafts, in batch order."""
        k = self.num_speculative_steps
        drafts = np.empty((input_batch.num_reqs, k), dtype=np.int32)
        for row, slot in enumerate(input_batch.idx_mapping_np):
            seq_len = int(self.req_states.total_len.np[slot])
            tokens = self.req_states.all_token_ids.np[slot, :seq_len]
            drafts[row] = tokens[seq_len - 1]
            if num_sampled[row] == 0 or seq_len < self.min_n:
                continue
            start = self._match_end(tokens)
            if start < 0:
                continue
            found = tokens[start : start + k]
            drafts[row, : found.size] = found
        return drafts

    def _match_end(self, tokens: np.ndarray) -> int:
        """Where the tokens after the best earlier match of the suffix start,
        or -1. A match lies wholly before the suffix's last token."""
        seq_len = tokens.size
        for n in range(min(self.max_n, seq_len - 1), self.min_n - 1, -1):
            windows = sliding_window_view(tokens[: seq_len - 1], n)
            hits = np.flatnonzero((windows == tokens[seq_len - n :]).all(axis=1))
            if hits.size:
                return int(hits[-1]) + n
        return -1
