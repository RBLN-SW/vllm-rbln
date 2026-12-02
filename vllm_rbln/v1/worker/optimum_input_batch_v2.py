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

import numpy as np
import torch


class GraphInputBuffers:
    def __init__(self, max_batch_size: int, num_blocks: int, device: torch.device):
        self.input_tokens = torch.empty(
            (max_batch_size, 1), dtype=torch.int64, device=device
        )
        self.input_positions = torch.empty(
            (max_batch_size, 1), dtype=torch.int32, device=device
        )
        self.block_tables = torch.empty(
            (max_batch_size, num_blocks), dtype=torch.int16, device=device
        )
        self.cache_slot_ids = torch.empty(
            (max_batch_size, 1), dtype=torch.int16, device=device
        )


def prepare_prefill_inputs(
    input_ids: torch.Tensor,
    next_prefill_token: torch.Tensor,
    request_tokens: torch.Tensor,
    num_computed: int,
    seq_len: int,
    prefill_len: int,
) -> None:
    assert seq_len <= prefill_len
    input_ids.copy_(request_tokens[num_computed:seq_len])
    if seq_len < prefill_len:
        next_prefill_token.copy_(request_tokens[seq_len])
    else:
        next_prefill_token.zero_()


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


def prepare_decode_inputs(
    input_ids: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
) -> None:
    input_ids.copy_(last_sampled_tokens[idx_mapping, 0])


def get_logits_indices(query_start_loc: torch.Tensor) -> torch.Tensor:
    return query_start_loc[1:].to(torch.int64) - 1


def post_update(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    output_bin_counts: torch.Tensor | None,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
) -> None:
    """Apply upstream post_update_cpu semantics without the native CPU op."""
    num_computed_tokens_np = num_computed_tokens.numpy()
    last_sampled_tokens_np = last_sampled_tokens.numpy()
    all_token_ids_np = all_token_ids.numpy()
    total_len_np = total_len.numpy()
    sampled_tokens_np = sampled_tokens.numpy()
    output_bin_counts_np = (
        output_bin_counts.numpy() if output_bin_counts is not None else None
    )
    query_lens = np.diff(query_start_loc.numpy()) if query_start_loc is not None else 0
    computed_deltas = query_lens - num_rejected.numpy()

    for row, (req_idx, count) in enumerate(
        zip(idx_mapping.tolist(), num_sampled.tolist(), strict=True)
    ):
        if req_idx < 0:
            continue
        if count > 0:
            start = total_len_np[req_idx]
            tokens = sampled_tokens_np[row, :count]
            last_sampled_tokens_np[req_idx] = tokens[-1]
            total_len_np[req_idx] = start + count
            all_token_ids_np[req_idx, start : start + count] = tokens
            if output_bin_counts_np is not None:
                np.add.at(output_bin_counts_np[req_idx], tokens, 1)
        num_computed_tokens_np[req_idx] += computed_deltas[row]
