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
import torch

from vllm_rbln.v1.worker.spec_decode.suffix.speculator import (
    SuffixSpeculator,
    _bucket,
    _hashes,
)
from vllm_rbln.v1.worker.states import RequestState

K = 3


def _speculator(corpus_tokens: int = 4096, max_depth: int = 24) -> SuffixSpeculator:
    """A corpus of 4096 tokens has 1024 buckets: the few keys a test indexes
    do not collide, where a 16-bucket corpus keeps one of two colliding keys."""
    spec = SimpleNamespace(
        num_speculative_tokens=K,
        suffix_decoding_max_tree_depth=max_depth,
        suffix_decoding_corpus_tokens=corpus_tokens,
        suffix_decoding_max_cached_requests=1 if corpus_tokens else 0,
    )
    config = SimpleNamespace(
        speculative_config=spec, model_config=SimpleNamespace(max_model_len=64)
    )
    return SuffixSpeculator(config, RequestState(8, 64, 8, torch.device("cpu")))


def _add(speculator: SuffixSpeculator, req_id: str, prompt, output=()) -> int:
    history = [*prompt, *output]
    req_states = speculator.req_states
    req_states.add_request(req_id, len(prompt), history, len(history))
    return req_states.req_id_to_index[req_id]


def _finish(speculator: SuffixSpeculator, req_id: str) -> None:
    speculator.on_requests_finished({req_id})
    speculator.req_states.remove_request(req_id)


def _propose(speculator: SuffixSpeculator, history, num_sampled: int = 1):
    slot = _add(speculator, "live", history)
    batch = SimpleNamespace(num_reqs=1, idx_mapping_np=np.array([slot]))
    drafts = speculator.propose(batch, {}, None, np.array([num_sampled])).tolist()[0]
    speculator.req_states.remove_request("live")
    return drafts


def test_the_hashes_match_upstreams_signed_int64_arithmetic():
    mul = 0x9E3779B97F4A7C15 - (1 << 64)

    def upstream(tokens):  # newest first, wrapped as int64
        hv = 0
        for tok in tokens:
            hv = (hv ^ tok) * mul
            hv = (hv + (1 << 63)) % (1 << 64) - (1 << 63)
        return ((hv >> 29) ^ hv) & (1024 - 1)

    tokens = np.array([7, 128000, 3, 91234, 5], dtype=np.int32)
    key2, key4 = _hashes(tokens)
    # Position 4 hashes tokens 3, 2 (and 1, 0).
    assert int(_bucket(key2[4:5], 1024)[0]) == upstream([91234, 3])
    assert int(_bucket(key4[4:5], 1024)[0]) == upstream([91234, 3, 128000, 7])


def test_the_longest_rightmost_match_in_the_history_drafts():
    # The suffix [1, 2, 3] ends earlier at 6, then 9 follows.
    speculator = _speculator(corpus_tokens=0)
    assert _propose(speculator, [5, 6, 7, 1, 2, 3, 9, 1, 2, 3]) == [9, 1, 2]


def test_a_row_without_a_sample_or_a_match_holds_the_last_token():
    speculator = _speculator(corpus_tokens=0)
    assert _propose(speculator, [5, 6, 7, 1, 2, 3, 9, 1, 2, 3], 0) == [3, 3, 3]
    assert _propose(speculator, [1, 2, 3, 4]) == [4, 4, 4]


def test_a_finished_response_drafts_for_a_request_that_repeats_it():
    speculator = _speculator()
    _add(speculator, "done", [0, 0, 0, 0], [10, 11, 12, 13, 14, 15])
    _finish(speculator, "done")
    # [10, 11, 12] occurs only in the corpus, followed by 13, 14, 15.
    assert _propose(speculator, [20, 21, 10, 11, 12]) == [13, 14, 15]


def test_the_history_wins_a_tie_with_the_corpus():
    speculator = _speculator()
    _add(speculator, "done", [0, 0, 0, 0], [8, 1, 2, 30, 31, 32])
    _finish(speculator, "done")
    # [8, 1, 2] matches 3 tokens in both; the history continues with 40.
    assert _propose(speculator, [8, 1, 2, 40, 41, 9, 8, 1, 2])[0] == 40


def test_the_corpus_votes_for_the_most_frequent_continuation():
    speculator = _speculator()
    for i, last in enumerate([50, 50, 60]):
        _add(speculator, f"done{i}", [0, 0, 0, 0], [1, 2, 3, last, 70])
        _finish(speculator, f"done{i}")
    # Two responses continue [1, 2, 3] with 50, the newest with 60.
    assert _propose(speculator, [9, 1, 2, 3])[:2] == [50, 70]


def test_a_tied_vote_takes_the_newest_continuation():
    speculator = _speculator()
    for i, last in enumerate([50, 60]):
        _add(speculator, f"done{i}", [0, 0, 0, 0], [1, 2, 3, last, 70])
        _finish(speculator, f"done{i}")
    assert _propose(speculator, [9, 1, 2, 3])[0] == 60


def test_an_overwritten_document_no_longer_drafts():
    # A 16-token ring holds one 12-token document at a time.
    speculator = _speculator(corpus_tokens=16)
    _add(speculator, "old", [0, 0, 0, 0], [1, 2, 3, 4, 5, 6, 7, 8, 9])
    _finish(speculator, "old")
    assert _propose(speculator, [99, 1, 2, 3]) == [4, 5, 6]
    _add(speculator, "new", [0, 0, 0, 0], [20, 21, 22, 23, 24, 25, 26, 27, 28])
    _finish(speculator, "new")
    assert _propose(speculator, [99, 1, 2, 3]) == [3, 3, 3]
