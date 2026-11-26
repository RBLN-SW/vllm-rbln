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
"""The speculator interface: upstream's `gpu/spec_decode/speculator.py`
`BaseSpeculator`, on the host token history. Upstream's takes device tensors
and the GPU input batch; these draft from `RequestState` on the host, where the
RBLN runner keeps it, and return the drafts there."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

import numpy as np
import torch

from vllm_rbln.v1.worker.input_batch import InputBatch


class BaseSpeculator(ABC):
    @abstractmethod
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        # [num_tokens, hidden] the target's, or its aux states for EAGLE3
        last_hidden_states: torch.Tensor | None,
        # [num_reqs]
        num_sampled: np.ndarray,
    ) -> np.ndarray:
        """[num_reqs, num_speculative_tokens] drafts, in batch order, from the
        history the step's sampled tokens already joined."""

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        """Requests finished (not preempted), before their slots are freed so
        their token history is still readable. No-op by default."""
        return
