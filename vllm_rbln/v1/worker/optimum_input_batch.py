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

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch


@dataclass
class InputBatch:
    """Request-ordered inputs for the Optimum model path."""

    req_ids: list[str]
    num_reqs_after_padding: int

    # [num_reqs] in request order
    idx_mapping_np: np.ndarray
    num_scheduled_tokens: np.ndarray
    num_computed_tokens_np: np.ndarray
    prefill_len_np: np.ndarray
    seq_lens: torch.Tensor
    has_prefill: bool

    # Flat query tokens and their boundaries.
    input_ids: torch.Tensor
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    logits_indices: torch.Tensor

    @property
    def num_reqs(self) -> int:
        return len(self.req_ids)

    @property
    def num_tokens(self) -> int:
        return self.input_ids.shape[0]

    @cached_property
    def idx_mapping(self) -> torch.Tensor:
        return torch.from_numpy(self.idx_mapping_np)

    @property
    def query_start_loc_np(self) -> np.ndarray:
        return self.query_start_loc.numpy()

    @property
    def logit_positions_np(self) -> np.ndarray:
        return self.positions.numpy()[self.logits_indices.numpy()]

    @property
    def num_sampled_np(self) -> np.ndarray:
        return (self.seq_lens.numpy() >= self.prefill_len_np).astype(np.int32)

    @property
    def seq_lens_cpu_upper_bound(self) -> torch.Tensor:
        # CPU pooling uses exact sequence lengths in the absence of drafts.
        return self.seq_lens

    @cached_property
    def cu_num_logits(self) -> torch.Tensor:
        # The CPU grammar worker sees one logit row per request.
        return torch.arange(
            self.num_reqs + 1, dtype=torch.int32, device=self.query_start_loc.device
        )
