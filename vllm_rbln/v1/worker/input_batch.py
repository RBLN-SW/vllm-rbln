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
"""One step's batch, built on the host.

A step is either one prefill request or decode requests only; the scheduler
keeps the two apart, because no RBLN attention kernel takes a mixed batch. So
the inputs are [num_reqs, query_len] rather than upstream's flat token axis.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass
class InputBatch:
    # batch_idx -> req_id
    req_ids: list[str]
    num_reqs: int
    num_reqs_after_padding: int

    # batch_idx -> req_state_idx
    idx_mapping_np: np.ndarray
    # A step that verifies drafts runs every request at the decode window of
    # num_speculative_tokens + 1 rows; the fields of its logit rows are None
    # on any other step.
    # [num_logits] the request slot of each logit row
    expanded_idx_mapping_np: np.ndarray | None
    # [num_logits] position within request for each logit row
    expanded_local_pos_np: np.ndarray | None

    # [num_reqs]
    num_scheduled_tokens: np.ndarray
    # The query length the step runs at: a prefill chunk size, or 1 or the
    # verification window of a decode.
    query_len_after_padding: int

    # [num_reqs]
    num_computed_tokens_np: np.ndarray
    # [num_reqs]
    prefill_len_np: np.ndarray
    # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray
    # [num_reqs] num_computed_prefill_tokens_np < prefill_len_np
    is_prefilling_np: np.ndarray
    # == np.any(is_prefilling_np)
    has_prefill: bool
    # Every row runs as a decode, a prefill with one token left included. The
    # step otherwise runs the prefill graph, on its one request.
    decode_graph_eligible: bool

    # [num_reqs, query_len]
    input_ids: np.ndarray
    positions: np.ndarray
    # [num_reqs] where each request's logical rows start in its window: past
    # the rows a window shifted back from max_model_len recomputes.
    window_offsets_np: np.ndarray | None

    # The query rows the logits are taken at: the last of a prefill. None on
    # decode, whose every row is sampled.
    logits_indices: np.ndarray | None
    # [num_reqs + 1] the logical logit rows of each request
    cu_num_logits_np: np.ndarray | None
    # [num_logits] the draft each logit row verifies; -1 on the bonus row
    draft_sampled_np: np.ndarray | None
    # The token dimension the DP ranks settled on for the step's fused MoE;
    # None on one rank.
    num_tokens_padded: int | None = None

    @property
    def logit_positions_np(self) -> np.ndarray:
        """[num_reqs] the token position each row samples from."""
        return self.num_computed_tokens_np + self.num_scheduled_tokens - 1

    @cached_property
    def num_sampled_np(self) -> np.ndarray:
        """[num_reqs] the tokens each request samples without drafts: none on
        a step that ends inside its prefill."""
        return (
            self.num_computed_tokens_np + self.num_scheduled_tokens
            >= self.prefill_len_np
        ).astype(np.int32)

    @classmethod
    def make_dummy(cls, num_reqs: int, num_tokens: int, decode: bool) -> "InputBatch":
        """Upstream's dummy batch, on the RBLN shape: `num_tokens` split evenly
        over the requests, run by the decode graph, or by the prefill graph on
        one request."""
        query_len = num_tokens // num_reqs
        assert query_len * num_reqs == num_tokens, "a 2D batch splits evenly"
        assert decode or num_reqs == 1, "a prefill step holds one request"
        return cls(
            req_ids=[f"_dummy_req_{i}" for i in range(num_reqs)],
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs,
            idx_mapping_np=np.zeros(num_reqs, dtype=np.int32),
            expanded_idx_mapping_np=None,
            expanded_local_pos_np=None,
            num_scheduled_tokens=np.full(num_reqs, query_len, dtype=np.int32),
            query_len_after_padding=query_len,
            num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            prefill_len_np=np.full(num_reqs, query_len, dtype=np.int32),
            num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            is_prefilling_np=np.full(num_reqs, not decode),
            has_prefill=not decode,
            decode_graph_eligible=decode,
            input_ids=np.zeros((num_reqs, query_len), dtype=np.int32),
            positions=np.broadcast_to(
                np.arange(query_len, dtype=np.int64), (num_reqs, query_len)
            ).copy(),
            window_offsets_np=None,
            logits_indices=None,
            cu_num_logits_np=None,
            draft_sampled_np=None,
        )
