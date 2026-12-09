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

from vllm_rbln.v1.worker.spec_decode.ngram.speculator import NgramSpeculator
from vllm_rbln.v1.worker.states import RequestState


def _propose(
    history: list[int], *, min_n: int, max_n: int, k: int, num_sampled: int = 1
) -> list[int]:
    req_states = RequestState(1, 32, 8, torch.device("cpu"))
    req_states.all_token_ids.np[0, : len(history)] = history
    req_states.total_len.np[0] = len(history)
    spec = SimpleNamespace(
        prompt_lookup_min=min_n, prompt_lookup_max=max_n, num_speculative_tokens=k
    )
    speculator = NgramSpeculator(SimpleNamespace(speculative_config=spec), req_states)
    batch = SimpleNamespace(num_reqs=1, idx_mapping_np=np.zeros(1, dtype=np.int32))
    return speculator.propose(batch, {}, None, np.array([num_sampled])).tolist()[0]


def test_the_rightmost_earlier_match_of_the_suffix_drafts():
    # [1, 2, 3] occurs at 0 and 4 before the suffix itself; 4 is taken.
    history = [1, 2, 3, 9, 1, 2, 3, 7, 8, 1, 2, 3]
    assert _propose(history, min_n=2, max_n=3, k=3) == [7, 8, 1]


def test_a_longer_match_wins_over_a_later_shorter_one():
    # [2, 3] matches later, at 5, but [1, 2, 3] matches at 0.
    history = [1, 2, 3, 8, 9, 2, 3, 7, 1, 2, 3]
    assert _propose(history, min_n=2, max_n=3, k=3) == [8, 9, 2]


@pytest.mark.parametrize(
    ("history", "num_sampled", "drafts"),
    [
        # Two tokens follow the match; the last sampled token fills the rest.
        ([4, 5, 6, 4, 5], 1, [6, 4, 5, 5]),
        # No match.
        ([1, 2, 3, 4], 1, [4, 4, 4, 4]),
        # A row that sampled nothing drafts nothing.
        ([4, 5, 6, 4, 5], 0, [5, 5, 5, 5]),
    ],
)
def test_a_slot_without_a_draft_holds_the_last_token(history, num_sampled, drafts):
    proposed = _propose(history, min_n=2, max_n=2, k=4, num_sampled=num_sampled)
    assert proposed == drafts
