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


def _verify(
    params,
    drafts,
    logits,
    *,
    graph: bool,
    fused: bool = False,
    synthetic=None,
    defers_read: bool = False,
    windows: bool = False,
    **sampler_kwargs,
):
    """As the eager verification's tests: a 3-token prompt, one sampled token
    1, then `drafts`, which the runner wrote into the history. `logits` holds
    a row per draft and a bonus row, request by request. Returns (tokens per
    request, the graph verifier or None, the output).

    With `windows` the rows reach `verify_windows` as the model writes them,
    request r's from row r * (K + 1), and the tokens are None for a step it
    leaves to the gathered rows."""
    num_reqs = len(params)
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
        window_offsets_np=np.zeros(num_reqs, dtype=np.int64),
    )
    host = torch.tensor(logits, dtype=torch.float)
    if windows:
        verifier = RBLNRejectionSampler(sampler, K, MAX_REQS, synthetic, defers_read)
        verifier._windowed = MagicMock(wraps=verifier._windowed)
        window = torch.zeros(MAX_REQS * (K + 1), VOCAB)
        window[[r * (K + 1) + j for r, n in enumerate(lengths) for j in range(n)]] = (
            host
        )
        out = verifier.verify_windows(window.to(torch.bfloat16).to("rbln"), batch)
        if out is None:
            return None, verifier, None
    elif graph:
        verifier = RBLNRejectionSampler(sampler, K, MAX_REQS, synthetic, defers_read)
        verifier._graph = MagicMock(wraps=verifier._graph)
        out = verifier(host.to(torch.bfloat16).to("rbln"), batch)
    else:
        verifier = None
        out = RejectionSampler(sampler, K, synthetic)(host, batch)
    sampled = out.sampled_token_ids.cpu().tolist()
    if out.num_sampled is None:
        # An unread output: each row's tokens end at its first placeholder.
        return [[t for t in row if t != -1] for row in sampled], verifier, out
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


def test_a_deferred_read_hands_the_graph_output_over_unread():
    rng = random.Random(0)
    drafts = [[30, 40, 50], [60, 70], [], [80]]
    logits = _logits(drafts, rng)
    want, _, _ = _verify([GREEDY] * 4, drafts, logits, graph=True)
    got, _, out = _verify([GREEDY] * 4, drafts, logits, graph=True, defers_read=True)
    assert out.num_sampled is None and out.num_rejected is None
    assert out.sampled_token_ids.device.type == "rbln"
    assert got == want


@pytest.mark.parametrize("seed", range(4))
def test_window_verification_matches_the_eager_one(seed):
    # Fewer requests than the graph's windows, and fewer drafts than K.
    rng = random.Random(seed)
    num_reqs = rng.randint(1, MAX_REQS)
    drafts = [
        [rng.randrange(20, 200) for _ in range(rng.randint(0, K))]
        for _ in range(num_reqs)
    ]
    logits = _logits(drafts, rng)
    want, _, _ = _verify([GREEDY] * num_reqs, drafts, logits, graph=False)
    got, verifier, out = _verify(
        [GREEDY] * num_reqs, drafts, logits, graph=True, defers_read=True, windows=True
    )
    assert got == want
    assert out.num_sampled is None and out.sampled_token_ids.device.type == "rbln"
    # An all-greedy step takes the argmax: no sampling parameters.
    assert len(verifier._windowed.call_args.args) == 2


def test_a_random_window_row_of_top_k_one_samples_as_greedy():
    rng = random.Random(0)
    drafts = [[30, 40, 50], [60, 70], [], [80]]
    logits = _logits(drafts, rng)
    params = [GREEDY, SamplingParams(temperature=0.7, top_k=1)] * 2
    want, _, _ = _verify([GREEDY] * 4, drafts, logits, graph=False)
    for _ in range(4):
        got, verifier, _ = _verify(
            params, drafts, logits, graph=True, defers_read=True, windows=True
        )
        assert got == want
        _, _, temperature, top_k, top_p = verifier._windowed.call_args.args
        assert temperature.shape == top_k.shape == (MAX_REQS * (K + 1),)
        assert top_p is None


@pytest.mark.parametrize(
    ("params", "kwargs"),
    [
        (SamplingParams(temperature=0.0, logprobs=2), {}),
        (SamplingParams(temperature=0.0, repetition_penalty=1.2), {}),
        (SamplingParams(temperature=1.0, top_k=1, min_p=0.1), {}),
        (SamplingParams(temperature=1.0, top_k=1, seed=0), {}),
        (GREEDY, {"defers_read": False}),
        (GREEDY, {"synthetic": np.array([1.0, 1.0, 0.0], dtype=np.float32)}),
        (GREEDY, {"logprobs_mode": "processed_logprobs"}),
        (GREEDY, {"return_sampling_mask": True}),
        (GREEDY, {"enable_trace_replay": True}),
    ],
    ids=[
        "logprobs",
        "processor",
        "min_p",
        "seed",
        "read-in-step",
        "synthetic",
        "processed-logprobs",
        "sampling-mask",
        "trace-replay",
    ],
)
def test_a_step_the_windows_do_not_express_keeps_the_gathered_rows(params, kwargs):
    rng = random.Random(0)
    drafts = [[30, 40, 50], [60]]
    logits = _logits(drafts, rng)
    kwargs = {"defers_read": True} | kwargs
    got, verifier, _ = _verify(
        [GREEDY, params], drafts, logits, graph=True, windows=True, **kwargs
    )
    assert got is None
    verifier._windowed.assert_not_called()


@pytest.mark.parametrize("cause", ["bucket", "shifted", "nans"])
def test_windows_the_graph_was_not_compiled_for_keep_the_gathered_rows(cause):
    sampler = RBLNSampler(MAX_REQS, VOCAB, "rbln", MagicMock())
    sampler.compute_nans = cause == "nans"
    verifier = RBLNRejectionSampler(sampler, K, MAX_REQS, defers_read=True)
    batch = SimpleNamespace(
        idx_mapping_np=np.arange(2, dtype=np.int32),
        # A window past max_model_len starts behind its request's rows.
        window_offsets_np=np.array([2 if cause == "shifted" else 0, 0]),
    )
    # A smaller decode bucket's logits.
    num_windows = 2 if cause == "bucket" else MAX_REQS
    logits = torch.zeros(num_windows * (K + 1), VOCAB, dtype=torch.bfloat16)
    assert verifier.verify_windows(logits, batch) is None


def test_warm_up_compiles_the_window_graph_of_every_filter_pattern():
    sampler = RBLNSampler(MAX_REQS, VOCAB, "rbln", MagicMock())
    verifier = RBLNRejectionSampler(sampler, K, MAX_REQS, defers_read=True)
    verifier._windowed = MagicMock(wraps=verifier._windowed)

    verifier.warm_up(VOCAB, torch.bfloat16)

    patterns = {
        tuple(arg is not None for arg in call.args[2:])
        for call in verifier._windowed.call_args_list
    }
    assert patterns == {
        (),
        (True, False, False),
        (True, False, True),
        (True, True, False),
        (True, True, True),
    }


# Logprobs gather at the sampled tokens, so the read is not deferred for them.
@pytest.mark.parametrize("defers_read", [False, True])
def test_logprobs_verify_the_drafts_on_the_graph(defers_read):
    rng = random.Random(1)
    drafts = [[30, 40], [60, 70, 80]]
    logits = _logits(drafts, rng)
    params = SamplingParams(temperature=0.0, logprobs=2)
    want, _, eager = _verify([params] * 2, drafts, logits, graph=False)
    got, verifier, out = _verify(
        [params] * 2, drafts, logits, graph=True, defers_read=defers_read
    )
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
