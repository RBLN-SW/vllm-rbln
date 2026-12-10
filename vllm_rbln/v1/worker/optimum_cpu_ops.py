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

"""Fallbacks for CPU ops omitted from vLLM's +empty build."""

import numpy as np
import torch

from vllm_rbln.v1.worker.states import RequestState


def prepare_pos_seq_lens(
    num_computed_tokens: np.ndarray,
    num_scheduled_tokens: np.ndarray,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    seq_lens_np = seq_lens.numpy()
    np.add(num_computed_tokens, num_scheduled_tokens, out=seq_lens_np)
    if len(num_computed_tokens) == 1:
        torch.arange(int(num_computed_tokens[0]), int(seq_lens_np[0]), out=positions)
    else:
        # Batched decode schedules one token per request.
        positions.numpy()[:] = num_computed_tokens


def get_logits_indices(query_start_loc: torch.Tensor) -> torch.Tensor:
    return query_start_loc[1:].to(torch.int64) - 1


def post_update(
    req_states: RequestState,
    idx_mapping: torch.Tensor,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor | None,
) -> None:
    """Record sampled tokens and advance the computed length for each request."""
    all_token_ids = req_states.all_token_ids.np
    total_len = req_states.total_len.np
    sampled_tokens_np = sampled_tokens.numpy()
    query_lens = np.diff(query_start_loc.numpy()) if query_start_loc is not None else 0
    computed_deltas = query_lens - num_rejected.numpy()

    for row, (req_idx, count) in enumerate(
        zip(idx_mapping.tolist(), num_sampled.tolist(), strict=True)
    ):
        if req_idx < 0:
            continue
        if count > 0:
            start = total_len[req_idx]
            all_token_ids[req_idx, start : start + count] = sampled_tokens_np[
                row, :count
            ]
            total_len[req_idx] = start + count
        req_states.num_computed_tokens_np[req_idx] += computed_deltas[row]
