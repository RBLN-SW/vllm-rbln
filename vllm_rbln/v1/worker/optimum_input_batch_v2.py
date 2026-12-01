# Copyright 2025 Rebellions Inc. All rights reserved.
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

import torch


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
    num_computed: int,
    seq_len: int,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    torch.arange(num_computed, seq_len, out=positions)
    seq_lens[0] = seq_len


def get_prefill_logits_indices(query_start_loc: torch.Tensor) -> torch.Tensor:
    return query_start_loc[1:].to(torch.int64) - 1
