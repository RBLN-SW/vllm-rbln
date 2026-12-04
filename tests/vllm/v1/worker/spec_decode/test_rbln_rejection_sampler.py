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
# The graph verification against the eager one it wraps, on the same inputs.
# Each case compiles a sampling graph, not a model, so it stays in the default
# lane.

import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_rbln.v1.worker.sample.rbln_sampler import RBLNSampler
from vllm_rbln.v1.worker.sample.sampler import Sampler
from vllm_rbln.v1.worker.spec_decode.rbln_rejection_sampler import (
    RBLNRejectionSampler,
)
from vllm_rbln.v1.worker.spec_decode.rejection_sampler import RejectionSampler
from vllm_rbln.v1.worker.states import RequestState

pytestmark = pytest.mark.use_device

# A row of the fused graphs spans at least 64 chunks of 64 tokens.
VOCAB = 8192
K = 3  # drafts a request at most
MAX_REQS = 4  # the graph's batch
PROMPT = [11, 12, 13]

GREEDY = SamplingParams(temperature=0.0)


def _verify(params, drafts, logits, *, graph: bool, fused: bool = False):
    """As the eager verification's tests: a 3-token prompt, one sampled token
    1, then `drafts`, which the runner wrote into the history. `logits` holds
    a row per draft and a bonus row, request by request. Returns (tokens per
    request, the graph verifier or None)."""
    num_reqs = len(params)
    req_states = RequestState(MAX_REQS, max_model_len=16)
    if graph:
        sampler = RBLNSampler(MAX_REQS, VOCAB, "rbln", req_states, fused_sampling=fused)
    else:
        sampler = Sampler(MAX_REQS, VOCAB, "cpu", req_states)
    for slot, (p, d) in enumerate(zip(params, drafts, strict=True)):
        history = [*PROMPT, 1, *d]
        req_states.all_token_ids[slot, : len(history)] = history
        req_states.prompt_len[slot] = len(PROMPT)
        req_states.total_len[slot] = len(PROMPT) + 1
        sampler.add_request(slot, p)
    lengths = np.array([len(d) + 1 for d in drafts])
    cu_num_logits = np.concatenate(([0], np.cumsum(lengths)))
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        num_computed_tokens_np=np.full(num_reqs, len(PROMPT)),
        cu_num_logits_np=cu_num_logits,
        expanded_idx_mapping_np=np.repeat(np.arange(num_reqs), lengths),
        expanded_local_pos_np=np.concatenate([np.arange(n) for n in lengths]),
        draft_sampled_np=np.concatenate([[*d, -1] for d in drafts]),
    )
    host = torch.tensor(logits, dtype=torch.float)
    if graph:
        verifier = RBLNRejectionSampler(sampler, K, MAX_REQS)
        verifier._graph = MagicMock(wraps=verifier._graph)
        out = verifier(host.to(torch.bfloat16).to("rbln"), batch)
    else:
        verifier = None
        out = RejectionSampler(sampler, K)(host, batch)
    sampled = out.sampled_token_ids.cpu().tolist()
    num_sampled = out.num_sampled.tolist()
    num_rejected = [len(d) + 1 - n for d, n in zip(drafts, num_sampled)]
    assert out.num_rejected.tolist() == num_rejected
    return [row[:n] for row, n in zip(sampled, num_sampled)], verifier


def _logits(drafts, rng, accept=0.7):
    """Per row a clear best token, the row's draft most of the time, and a
    runner-up 2 below it."""
    rows = []
    for d in drafts:
        for token in [*d, None]:
            row = [0.0] * VOCAB
            best = token if token is not None and rng.random() < accept else None
            best = best if best is not None else rng.randrange(20, 200)
            row[best] = 8.0
            row[(best + 1) % VOCAB] = 6.0
            rows.append(row)
    return rows


@pytest.mark.parametrize("seed", range(4))
def test_graph_verification_matches_the_eager_one(seed):
    # Fewer requests than the graph's batch, and fewer drafts than K.
    rng = random.Random(seed)
    num_reqs = rng.randint(1, MAX_REQS)
    drafts = [
        [rng.randrange(20, 200) for _ in range(rng.randint(0, K))]
        for _ in range(num_reqs)
    ]
    logits = _logits(drafts, rng)
    want, _ = _verify([GREEDY] * num_reqs, drafts, logits, graph=False)
    got, verifier = _verify([GREEDY] * num_reqs, drafts, logits, graph=True)
    assert got == want
    assert verifier._graph.call_count == 1


def test_a_random_row_of_top_k_one_samples_as_greedy():
    # A mixed batch: the random rows ride the graph's top-k top-p draw.
    rng = random.Random(0)
    drafts = [[30, 40, 50], [60, 70], [], [80]]
    logits = _logits(drafts, rng)
    params = [GREEDY, SamplingParams(temperature=1.0, top_k=1)] * 2
    want, _ = _verify([GREEDY] * 4, drafts, logits, graph=False)
    for _ in range(4):
        got, verifier = _verify(params, drafts, logits, graph=True)
        assert got == want
        assert verifier._graph.call_count == 1


@pytest.mark.parametrize("temperature", [0.0, 1.0], ids=["greedy", "random"])
def test_fused_penalties_follow_the_drafts(temperature):
    # Every row's best token is a draft of its request, 2 over the runner-up
    # 100 above it. Request 0 accepts its first 30, then counts it: the second
    # row picks 130. Request 1 accepts 40, which its bonus row then counts.
    penalties = [
        {"frequency_penalty": 2.0, "presence_penalty": 1.0},
        {"repetition_penalty": 3.0},
    ]
    drafts = [[30, 30], [40]]
    rows = []
    for d in drafts:
        for best in [*d, d[-1]]:
            row = [0.0] * VOCAB
            row[best], row[best + 100] = 8.0, 6.0
            rows.append(row)
    greedy = [SamplingParams(temperature=0.0, **p) for p in penalties]
    want, _ = _verify(greedy, drafts, rows, graph=False)
    assert want == [[30, 130], [40, 140]]
    top_k = {"top_k": 1} if temperature else {}
    params = [SamplingParams(temperature=temperature, **p, **top_k) for p in penalties]
    got, verifier = _verify(params, drafts, rows, graph=True, fused=True)
    assert got == want
    (call,) = verifier._graph.call_args_list
    assert len(call.args) == 14  # the plan's chunk ids and lanes


def test_min_p_keeps_the_eager_verification():
    params = SamplingParams(temperature=1.0, min_p=0.1)
    drafts = [[30]]
    rows = _logits(drafts, random.Random(0), accept=1.0)
    _, verifier = _verify([params], drafts, rows, graph=True)
    verifier._graph.assert_not_called()
