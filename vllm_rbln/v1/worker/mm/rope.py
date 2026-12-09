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

from typing import cast

import numpy as np
import torch
import torch.nn as nn
from vllm.model_executor.models.interfaces import SupportsMRoPE


class RopeState:
    """Upstream's `gpu/mm/rope.py` RopeState on the host: a request's positions
    are the model's inside its prefill, and the text position plus the
    request's delta past it. The choice is made per token."""

    def __init__(self, num_dims: int, max_num_reqs: int) -> None:
        self.num_dims = num_dims
        self.prefill_positions = [np.empty((num_dims, 0), np.int64)] * max_num_reqs
        self.prefill_delta = np.zeros(max_num_reqs, dtype=np.int64)

    def init_prefill_positions(
        self,
        req_idx: int,
        model: nn.Module,
        prefill_token_ids: list[int],
        mm_features: list,
    ) -> None:
        positions, delta = cast(SupportsMRoPE, model).get_mrope_input_positions(
            prefill_token_ids, mm_features
        )
        self.prefill_positions[req_idx] = positions.numpy()
        self.prefill_delta[req_idx] = delta

    def get_positions(
        self, idx_mapping_np: np.ndarray, positions_np: np.ndarray
    ) -> torch.Tensor:
        """[num_dims, num_reqs, query_len] from the batch's text positions."""
        out = np.empty((self.num_dims, *positions_np.shape), dtype=np.int64)
        for row, (slot, text) in enumerate(zip(idx_mapping_np, positions_np)):
            prefill = self.prefill_positions[slot]
            in_prefill = text < prefill.shape[1]
            out[:, row] = text + self.prefill_delta[slot]
            out[:, row, in_prefill] = prefill[:, text[in_prefill]]
        return torch.from_numpy(out)
