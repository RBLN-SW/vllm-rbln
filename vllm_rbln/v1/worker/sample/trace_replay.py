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
"""Inference trace replay: upstream's `gpu/sample/trace_replay.TraceReplayState`,
with the traces on the host in place of its Triton kernel."""

import numpy as np
import torch
from vllm.sampling_params import SamplingParams

from vllm_rbln.v1.worker.states import RequestState


class TraceReplayState:
    """When a request carries `SamplingParams.trace_decode_token_ids`, the
    sampled token at each decode step is overwritten with the trace token,
    while logprobs still come from the unmodified distribution."""

    def __init__(self, req_states: RequestState) -> None:
        self.req_states = req_states
        empty = np.zeros(0, dtype=np.int64)
        self.trace_token_ids = [empty] * req_states.max_num_reqs

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        trace = sampling_params.trace_decode_token_ids or []
        self.trace_token_ids[req_idx] = np.array(trace, dtype=np.int64)

    def apply_trace(
        self, sampled: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> None:
        """Overwrite `sampled` in place with trace tokens for the current step."""
        forced = self.forced_tokens(idx_mapping_np, pos_np)
        rows = np.flatnonzero(forced >= 0)
        if rows.size:
            sampled.index_put_(
                (torch.from_numpy(rows).to(sampled.device),),
                torch.from_numpy(forced[rows]).to(sampled.dtype).to(sampled.device),
            )

    def forced_tokens(
        self, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> np.ndarray:
        """[rows] the trace token each row must sample, or -1 where none."""
        forced = np.full(len(idx_mapping_np), -1, dtype=np.int64)
        for row, slot in enumerate(idx_mapping_np):
            trace = self.trace_token_ids[slot]
            # The row samples output token number pos + 1 - prompt_len.
            step = int(pos_np[row]) + 1 - int(self.req_states.prompt_len.np[slot])
            if 0 <= step < trace.size:
                forced[row] = trace[step]
        return forced
