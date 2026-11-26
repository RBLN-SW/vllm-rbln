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

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_rbln.v1.worker.structured_outputs import StructuredOutputsWorker

VOCAB = 40  # two bitmask words, the second partly past the vocab


def _bitmask(*allowed: list[int]) -> np.ndarray:
    """One mask row for each list of allowed tokens."""
    words = np.zeros((len(allowed), 2), dtype=np.int64)
    for row, tokens in enumerate(allowed):
        for token in tokens:
            words[row, token // 32] |= 1 << (token % 32)
    return words.astype(np.uint32).view(np.int32)


@pytest.mark.use_device
def test_a_grammar_row_keeps_only_the_tokens_its_bitmask_allows():
    # Three batch rows; the grammar requests are the last and the first, in
    # that order, and the middle one is unconstrained.
    logits = torch.zeros(3, VOCAB, dtype=torch.bfloat16).to("rbln")
    batch = SimpleNamespace(req_ids=["a", "b", "c"], num_reqs=3, cu_num_logits_np=None)
    StructuredOutputsWorker("rbln", mask_stride=1).apply_grammar_bitmask(
        logits, batch, ["c", "a"], _bitmask([1, 33], [0, 39])
    )
    kept = [torch.isfinite(row).nonzero().view(-1).tolist() for row in logits.cpu()]
    assert kept == [[0, 39], list(range(VOCAB)), [1, 33]]


@pytest.mark.use_device
def test_a_verifying_row_takes_the_mask_of_its_position_in_the_request():
    # Two drafts a request at most: three mask rows each. Request "a" verifies
    # one draft (rows 0-1), "b" two (rows 2-4); only "b" is constrained, and the
    # scheduler leaves its masks in the order of its positions.
    logits = torch.zeros(5, VOCAB, dtype=torch.bfloat16).to("rbln")
    batch = SimpleNamespace(req_ids=["a", "b"], cu_num_logits_np=np.array([0, 2, 5]))
    StructuredOutputsWorker("rbln", mask_stride=3).apply_grammar_bitmask(
        logits, batch, ["b"], _bitmask([1], [2], [3])
    )
    kept = [torch.isfinite(row).nonzero().view(-1).tolist() for row in logits.cpu()]
    assert kept == [list(range(VOCAB))] * 2 + [[1], [2], [3]]
