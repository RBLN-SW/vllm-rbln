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
"""Sampled logprobs: upstream's `gpu/sample/logprob.py`, with eager torch ops in
place of its Triton kernels."""

import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import LogprobsTensors


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    idx_mapping_np: np.ndarray,
    logprob_token_ids_state: "LogprobTokenIdsState",
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    """Column 0 is the sampled token, then the top `num_logprobs`, or a row's
    own `logprob_token_ids` in their place; a column past a row's own is -inf.
    The rank is the number of tokens scored at least as high as the sampled
    one."""
    assert num_logprobs >= 0
    sampled_token_ids = sampled_token_ids.to(torch.int64)
    logprob_token_ids = sampled_token_ids.unsqueeze(-1)
    valid_mask: torch.Tensor | None = None
    if max_per_req_token_ids == 0:
        if num_logprobs > 0:
            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
    else:
        num_rows = len(idx_mapping_np)
        num_cols = max(num_logprobs, max_per_req_token_ids)
        own_ids = np.zeros((num_rows, num_cols), dtype=np.int64)
        valid = np.ones((num_rows, 1 + num_cols), dtype=bool)
        has_own = np.zeros(num_rows, dtype=bool)
        for row, slot in enumerate(idx_mapping_np):
            ids = logprob_token_ids_state.token_ids[slot]
            n = len(ids) if ids else num_logprobs
            valid[row, 1 + n :] = False
            if ids:
                own_ids[row, : len(ids)] = ids
                has_own[row] = True
        columns = torch.from_numpy(own_ids).to(logits.device)
        if num_logprobs > 0:
            topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices
            topk_indices = torch.nn.functional.pad(
                topk_indices, (0, num_cols - num_logprobs)
            )
            has_own_dev = torch.from_numpy(has_own).to(logits.device)
            columns = torch.where(has_own_dev.unsqueeze(-1), columns, topk_indices)
        logprob_token_ids = torch.cat((logprob_token_ids, columns), dim=1)
        valid_mask = torch.from_numpy(valid).to(logits.device)

    if logits_mode:
        scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
    else:
        logprobs = logits.to(torch.float32).log_softmax(dim=-1)
        scores = logprobs.gather(-1, logprob_token_ids)
    if valid_mask is not None:
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    sampled_logits = logits.gather(-1, sampled_token_ids.unsqueeze(-1))
    token_ranks = (logits >= sampled_logits).sum(dim=-1)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
    )


class LogprobTokenIdsState:
    """Per-request override of which token ids' logprobs to return.

    See `SamplingParams.logprob_token_ids`.
    """

    def __init__(self, max_num_reqs: int) -> None:
        self.token_ids: list[list[int]] = [[]] * max_num_reqs

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        self.token_ids[req_idx] = list(sampling_params.logprob_token_ids or [])

    def max_num_token_ids(self, idx_mapping_np: np.ndarray) -> int:
        return max((len(self.token_ids[slot]) for slot in idx_mapping_np), default=0)
