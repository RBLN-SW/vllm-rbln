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
"""Grammar bitmasks applied to the logits before sampling: upstream's
`gpu/structured_outputs.StructuredOutputsWorker`, with the bitmask unpacked on
the host and applied as one masked fill in place of its Triton kernel."""

import numpy as np
import torch

from vllm_rbln.v1.worker.input_batch import InputBatch


class StructuredOutputsWorker:
    def __init__(self, device: torch.device, mask_stride: int) -> None:
        self.device = device
        # The scheduler's bitmask rows a request: one a draft and the bonus.
        self.mask_stride = mask_stride

    def apply_grammar_bitmask(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        grammar_req_ids: list[str],
        grammar_bitmask: np.ndarray,
    ) -> None:
        if not grammar_req_ids:
            return
        cu_num_logits = input_batch.cu_num_logits_np
        if cu_num_logits is None:
            cu_num_logits = np.arange(input_batch.num_reqs + 1)
        req_id_to_row = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        masks: list[int] = []
        rows: list[int] = []
        for g, req_id in enumerate(grammar_req_ids):
            row = req_id_to_row[req_id]
            for j in range(int(cu_num_logits[row + 1] - cu_num_logits[row])):
                masks.append(g * self.mask_stride + j)
                rows.append(int(cu_num_logits[row]) + j)
        # Bit j of word w allows token 32 * w + j; the words span the vocab
        # rounded up to 32.
        bits = grammar_bitmask[masks].astype("<i4", copy=False).view(np.uint8)
        allowed = np.unpackbits(bits, axis=-1, bitorder="little")
        masked = torch.from_numpy(allowed[:, : logits.shape[-1]] == 0)
        index = torch.tensor(rows, device=self.device)
        logits[index] = logits[index].masked_fill(masked.to(self.device), float("-inf"))
