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

from tests.vllm.v1.worker.utils import ForceTarget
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


def _input_batch(drafts):
    num_reqs = len(drafts)
    lengths = np.array([len(d) + 1 for d in drafts])
    return SimpleNamespace(
        num_reqs=num_reqs,
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        num_computed_tokens_np=np.full(num_reqs, len(PROMPT)),
        cu_num_logits_np=np.concatenate(([0], np.cumsum(lengths))),
        expanded_idx_mapping_np=np.repeat(np.arange(num_reqs), lengths),
        expanded_local_pos_np=np.concatenate([np.arange(n) for n in lengths]),
        draft_sampled_np=np.concatenate([[*d, -1] for d in drafts]),
    )


def _verify(
    params,
    drafts,
    logits,
    *,
    graph: bool,
    fused: bool = False,
    synthetic=None,
    **sampler_kwargs,
):
    """As the eager verification's tests: a 3-token prompt, one sampled token
    1, then `drafts`, which the runner wrote into the history. `logits` holds
    a row per draft and a bonus row, request by request. Returns (tokens per
    request, the graph verifier or None, the output)."""
    req_states = RequestState(
        MAX_REQS, 16, VOCAB, torch.device("rbln") if graph else torch.device("cpu")
    )
    if graph:
        sampler = RBLNSampler(
            MAX_REQS,
            VOCAB,
            "rbln",
            req_states,
            fused_sampling=fused,
            **sampler_kwargs,
        )
    else:
        sampler = Sampler(MAX_REQS, VOCAB, "cpu", req_states, **sampler_kwargs)
    for slot, (p, d) in enumerate(zip(params, drafts, strict=True)):
        history = [*PROMPT, 1, *d]
        req_states.all_token_ids.np[slot, : len(history)] = history
        req_states.prompt_len.np[slot] = len(PROMPT)
        req_states.total_len.np[slot] = len(PROMPT) + 1
        sampler.add_request(slot, p)
    batch = _input_batch(drafts)
    host = torch.tensor(logits, dtype=torch.float)
    if graph:
        verifier = RBLNRejectionSampler(sampler, K, MAX_REQS, synthetic)
        verifier._graph = MagicMock(wraps=verifier._graph)
        out = verifier(host.to(torch.bfloat16).to("rbln"), batch)
    else:
        verifier = None
        out = RejectionSampler(sampler, K, synthetic)(host, batch)
    sampled = out.sampled_token_ids.cpu().tolist()
    num_sampled = out.num_sampled.tolist()
    num_rejected = [len(d) + 1 - n for d, n in zip(drafts, num_sampled)]
    assert out.num_rejected.tolist() == num_rejected
    return [row[:n] for row, n in zip(sampled, num_sampled)], verifier, out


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
    want, _, _ = _verify([GREEDY] * num_reqs, drafts, logits, graph=False)
    got, verifier, _ = _verify([GREEDY] * num_reqs, drafts, logits, graph=True)
    assert got == want
    assert verifier._graph.call_count == 1


def test_a_random_row_of_top_k_one_samples_as_greedy():
    # A mixed batch: the random rows ride the graph's top-k top-p draw.
    rng = random.Random(0)
    drafts = [[30, 40, 50], [60, 70], [], [80]]
    logits = _logits(drafts, rng)
    params = [GREEDY, SamplingParams(temperature=1.0, top_k=1)] * 2
    want, _, _ = _verify([GREEDY] * 4, drafts, logits, graph=False)
    for _ in range(4):
        got, verifier, _ = _verify(params, drafts, logits, graph=True)
        assert got == want
        assert verifier._graph.call_count == 1


def test_filter_inputs_survive_draft_count_changes_and_follow_slot_reuse():
    params = [
        SamplingParams(temperature=0.5, top_k=1, top_p=0.8),
        SamplingParams(temperature=1.0, top_k=1, top_p=0.9),
    ]
    drafts = [[30, 40], [50]]
    logits = _logits(drafts, random.Random(0))
    _, verifier, _ = _verify(params, drafts, logits, graph=True)
    inputs = verifier.sampler.graph_inputs
    inputs.upload = MagicMock(wraps=inputs.upload)

    host = torch.tensor(logits, dtype=torch.bfloat16, device="rbln")
    verifier(host.clone(), _input_batch([[30], [50, 60]]))
    uploaded = [call.args[0] for call in inputs.upload.call_args_list]
    assert "rejection_top_k" not in uploaded
    assert "rejection_top_p" not in uploaded
    args = verifier._graph.call_args.args
    assert args[5].cpu().tolist()[:3] == [0.5, 1.0, 1.0]

    verifier.sampler.add_request(0, SamplingParams(temperature=0.25, top_k=2))
    verifier(host.clone(), _input_batch(drafts))
    args = verifier._graph.call_args.args
    assert args[3].cpu().tolist()[:2] == [2, 1]
    assert args[5].cpu().tolist()[:3] == [0.25, 0.25, 1.0]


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
    want, _, _ = _verify(greedy, drafts, rows, graph=False)
    assert want == [[30, 130], [40, 140]]
    top_k = {"top_k": 1} if temperature else {}
    params = [SamplingParams(temperature=temperature, **p, **top_k) for p in penalties]
    got, verifier, _ = _verify(params, drafts, rows, graph=True, fused=True)
    assert got == want
    (call,) = verifier._graph.call_args_list
    assert len(call.args) == 14  # the plan's chunk ids and lanes


def test_a_random_bonus_row_is_drawn_on_the_graph():
    # Every draft is accepted, and each bonus row splits its mass between 300
    # and 301: an argmax would only ever pick one of them.
    drafts = [[30, 40]] * MAX_REQS
    rows = []
    for _ in drafts:
        for best in (30, 40):
            row = [0.0] * VOCAB
            row[best] = 20.0
            rows.append(row)
        bonus = [0.0] * VOCAB
        bonus[300] = bonus[301] = 20.0
        rows.append(bonus)
    params = [SamplingParams(temperature=1.0)] * MAX_REQS
    drawn: set[int] = set()
    for _ in range(4):
        got, _, _ = _verify(params, drafts, rows, graph=True)
        assert all(tokens[:2] == [30, 40] for tokens in got)
        drawn.update(tokens[2] for tokens in got)
    assert drawn == {300, 301}


def _sampled_bonus(verifier):
    """Whether the one graph call took the bonus tokens, not the bonus rows."""
    (call,) = verifier._graph.call_args_list
    return call.args[7] is not None and call.args[9] is None


def test_min_p_verifies_the_drafts_on_the_graph():
    # The bonus row is sampled with min_p on the sampler, and the graph
    # verifies the drafts. top_k 1 keeps the random rows deterministic.
    rng = random.Random(0)
    drafts = [[30, 40, 50], [60], []]
    logits = _logits(drafts, rng)
    want, _, _ = _verify([GREEDY] * 3, drafts, logits, graph=False)
    params = SamplingParams(temperature=1.0, top_k=1, min_p=0.1)
    got, verifier, _ = _verify([params, GREEDY, params], drafts, logits, graph=True)
    assert got == want
    assert _sampled_bonus(verifier)


def test_logprobs_verify_the_drafts_on_the_graph():
    rng = random.Random(1)
    drafts = [[30, 40], [60, 70, 80]]
    logits = _logits(drafts, rng)
    params = SamplingParams(temperature=0.0, logprobs=2)
    want, _, eager = _verify([params] * 2, drafts, logits, graph=False)
    got, verifier, out = _verify([params] * 2, drafts, logits, graph=True)
    assert got == want
    assert _sampled_bonus(verifier)
    want_lp, got_lp = eager.logprobs_tensors, out.logprobs_tensors
    assert got_lp.cu_num_generated_tokens == want_lp.cu_num_generated_tokens
    assert torch.equal(got_lp.logprob_token_ids.cpu(), want_lp.logprob_token_ids.cpu())
    torch.testing.assert_close(
        got_lp.logprobs.cpu(), want_lp.logprobs.cpu(), atol=1e-2, rtol=0
    )


def _bonus(logits, drafts, req):
    """The greedy token of request `req`'s bonus row."""
    row = sum(len(d) + 1 for d in drafts[: req + 1]) - 1
    return max(range(VOCAB), key=logits[row].__getitem__)


@pytest.mark.parametrize("rates", [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
def test_synthetic_rates_set_the_accepted_count_on_the_graph(rates):
    # Conditional rates: a run of acceptances whatever the target says, cut at
    # the first miss. A request that stops early ends on the draft it stopped
    # at.
    drafts = [[30, 40, 50], [60], []]
    logits = _logits(drafts, random.Random(2), accept=0.0)
    got, verifier, _ = _verify(
        [GREEDY] * 3,
        drafts,
        logits,
        graph=True,
        synthetic=np.array(rates, dtype=np.float32),
    )
    if rates[0]:
        assert got == [
            [30, 40, 50],
            [60, _bonus(logits, drafts, 1)],
            [_bonus(logits, drafts, 2)],
        ]
    else:
        assert got == [[30], [60], [_bonus(logits, drafts, 2)]]
    (call,) = verifier._graph.call_args_list
    assert call.args[11] is not None


def test_a_custom_processor_verifies_on_the_unfused_graph():
    # Forcing the second draft on request 0 rejects its first, which its row
    # would otherwise accept. The penalties alone would take the fused plan,
    # which applies them after the processor.
    penalized = SamplingParams(temperature=0.0, repetition_penalty=3.0)
    forced = penalized.clone()
    forced.extra_args = {"target_token": 31}
    drafts = [[30, 31], [40]]
    logits = _logits(drafts, random.Random(0), accept=1.0)
    results = [
        _verify(
            [forced, penalized],
            drafts,
            logits,
            graph=graph,
            fused=True,
            custom_logits_processors=[
                ForceTarget(None, SimpleNamespace(max_num_reqs=MAX_REQS))
            ],
        )
        for graph in (False, True)
    ]
    (want, _, _), (got, verifier, _) = results
    assert want[0] == [31] and got == want
    (call,) = verifier._graph.call_args_list
    assert len(call.args) < 14  # no plan


def test_warm_up_feeds_each_graph_its_own_inputs(monkeypatch):
    # Under held PV, a graph warmed on a buffer another graph already ran on
    # is compiled for a layout serving never feeds, and recompiles at the first
    # real step.
    req_states = RequestState(MAX_REQS, 16, VOCAB, torch.device("rbln"))
    sampler = RBLNSampler(MAX_REQS, VOCAB, "rbln", req_states, fused_sampling=True)
    monkeypatch.setattr(sampler, "warm_up", lambda logits: None)
    verifier = RBLNRejectionSampler(sampler, K, MAX_REQS)
    verifier._graph = MagicMock()

    verifier.warm_up(VOCAB, torch.bfloat16)

    calls = verifier._graph.call_args_list
    assert sum(len(c.args) == 14 for c in calls) == 2 * len(
        sampler._fused.k_buckets(VOCAB)
    )
    inputs = [t for c in calls for t in c.args if t is not None]
    assert len({t.data_ptr() for t in inputs}) == len(inputs)
