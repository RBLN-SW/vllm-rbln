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
"""min_p inside the sampling graph.

A token survives min_p when its probability is at least `min_p` times the row's
highest one. In logits that is `logit >= max_logit + log(min_p)`, which needs no
softmax. A row without min_p carries `log(0) = -inf` and keeps every token.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from vllm.v1.sample.logits_processor.builtin import MinPLogitsProcessor

from vllm_rbln.v1.sampler_graphs import apply_min_p as apply_min_p


def graph_log_min_p(
    active: Sequence[Any], num_rows: int, device: torch.device
) -> torch.Tensor | None:
    """log(min_p) per row for the sampling graph, or None when the step keeps the
    eager argmax-invariant processors. `active` is `active_argmax_invariant()`."""
    if len(active) != 1 or not isinstance(active[0], MinPLogitsProcessor):
        return None
    proc = active[0]
    n = min(proc.min_p.shape[0], num_rows)
    min_p = proc.min_p_cpu[:n]
    out = np.full(num_rows, -np.inf, np.float32)
    on = min_p > 0
    out[:n][on] = np.log(min_p[on])
    return torch.from_numpy(out).to(device)
