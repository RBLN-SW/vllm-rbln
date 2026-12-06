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
"""Fused sampling on the host: dev's penalty lane store, the plan the RBLN
sampler reads from the slot state, and the min_p op."""

import math
import random

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_rbln.v1.worker.sample.fused_penalty import (
    K_BUCKETS,
    FusedPenaltyState,
    apply_fused_penalty,
    k_buckets,
    row_layout,
)
from vllm_rbln.v1.worker.sample.logit_bias import LogitBiasState
from vllm_rbln.v1.worker.sample.penalties import PenaltiesState
from vllm_rbln.v1.worker.sample.rbln_sampler import apply_min_p
from vllm_rbln.v1.worker.states import RequestState


def dense_reference(logits, prompts, outputs, rep, freq, pres, biases):
    """Upstream order: logit bias, then repetition, frequency, presence."""
    out = logits.clone()
    for i in range(len(prompts)):
        for t, v in biases.get(i, {}).items():
            out[i, t] += v
        for t in set(prompts[i]) | set(outputs[i]):
            out[i, t] = out[i, t] / rep[i] if out[i, t] > 0 else out[i, t] * rep[i]
        for t in set(outputs[i]):
            out[i, t] -= freq[i] * outputs[i].count(t) + pres[i]
    return out


@pytest.mark.parametrize(
    ("num_rows", "vocab", "base"),
    [
        (1, 16384, K_BUCKETS),
        (4, 16384, K_BUCKETS),
        (16, 16384, K_BUCKETS),
        # ~150 chunks per request outgrow 64 slots: k moves up a bucket.
        (4, 16384, (64, 128)),
    ],
)
def test_state_matches_dense_across_steps(num_rows, vocab, base):
    """Requests join, leave, reorder and grow one token per step."""
    rng = random.Random(0)
    torch.manual_seed(0)
    state = FusedPenaltyState(base)
    buckets = k_buckets(row_layout(num_rows, vocab)[1], base)
    ks = []
    reqs: dict[str, dict] = {}
    for step in range(12):
        if step % 4 == 0:
            while len(reqs) < num_rows:
                reqs[f"r{rng.randrange(10**9)}"] = dict(
                    prompt=[rng.randrange(vocab) for _ in range(170)],
                    outputs=[],
                    rep=rng.choice([1.0, 1.05, 1.2]),
                    freq=rng.choice([0.0, 0.5]),
                    pres=rng.choice([0.0, 0.3]),
                    bias={rng.randrange(vocab): rng.choice([-100.0, 100.0, 2.5])},
                )
        if step % 5 == 3 and len(reqs) > 1:
            reqs.pop(next(iter(reqs)))
        ids = list(reqs)
        rng.shuffle(ids)
        for rid in ids:
            r = reqs[rid]
            r["outputs"].append(rng.choice(r["prompt"] + [rng.randrange(vocab)]))
        live = [reqs[r] for r in ids]

        plan = state.update(
            ids,
            lambda i, live=live: np.asarray(live[i]["prompt"]),
            [r["outputs"] for r in live],
            np.array([r["rep"] for r in live]),
            np.array([r["freq"] for r in live]),
            np.array([r["pres"] for r in live]),
            {i: r["bias"] for i, r in enumerate(live)},
            vocab,
            num_rows,
        )
        assert plan is not None
        rows, row_vocab, k, cidx, lanes = plan
        assert k in buckets
        ks.append(k)
        logits = torch.randn(num_rows, vocab) * 3
        got = apply_fused_penalty(
            logits.clone(), cidx, lanes.float(), rows, row_vocab, k
        )
        want = dense_reference(
            logits[: len(ids)],
            [r["prompt"] for r in live],
            [r["outputs"] for r in live],
            [float(np.float16(r["rep"])) for r in live],
            [r["freq"] for r in live],
            [r["pres"] for r in live],
            {i: r["bias"] for i, r in enumerate(live)},
        )
        torch.testing.assert_close(got[: len(ids)], want, atol=1e-3, rtol=1e-3)
        assert torch.equal(got[len(ids) :], logits[len(ids) :])
    assert max(ks) > buckets[0] or len(buckets) == 1


def _update(state, prompts, vocab, num_rows):
    """One step over `prompts`, a {request id: prompt} dict."""
    return state.update(
        list(prompts),
        lambda i: np.asarray(list(prompts.values())[i]),
        [[] for _ in prompts],
        np.full(len(prompts), 1.05),
        np.zeros(len(prompts)),
        np.zeros(len(prompts)),
        {},
        vocab,
        num_rows,
    )


def test_k_buckets_stay_within_the_row():
    # 1187 and 2374 chunks: K past the row's chunk count fails to compile.
    assert k_buckets(151936 // 2) == (256, 512, 1024, 1152)
    assert k_buckets(151936) == (256, 512, 1024, 2368)


def test_k_drops_back_after_a_long_request_leaves():
    state = FusedPenaltyState((64, 128))
    vocab = 16384  # 256 chunks per row
    long_prompt = [c * 64 for c in range(200)]
    assert _update(state, {"long": long_prompt, "a": [1]}, vocab, 2)[2] == 256
    assert _update(state, {"a": [1], "b": [3]}, vocab, 2)[2] == 64


def test_a_prefill_step_keeps_the_decoding_requests():
    # Prefill and decode never share a step, so a prefill step lists only the
    # new request. The decoding ones must not be rebuilt after it.
    state = FusedPenaltyState()
    vocab = 16384
    decode = {"a": [1, 2, 3], "b": [4, 5, 6]}
    _update(state, decode, vocab, 2)
    kept = {rid: state._reqs[rid, False] for rid in decode}
    _update(state, {"c": [7, 8]}, vocab, 1)
    _update(state, decode, vocab, 2)
    assert all(state._reqs[rid, False] is req for rid, req in kept.items())
    state.forget(["a", "c"])
    assert set(state._reqs) == {("b", False)}


def test_frequency_only_request_takes_no_prompt_slots():
    state = FusedPenaltyState()
    vocab = 16384
    prompt = [c * 64 for c in range(200)]
    step = state.update(
        ["r"],
        lambda i: np.asarray(prompt),
        [[3, 3, 5000]],
        np.ones(1),
        np.full(1, 0.5),
        np.zeros(1),
        {},
        vocab,
        2,
    )
    assert step is not None
    assert state._reqs["r", False].used == 2  # chunks of 3 and 5000 only


def _one_request(state, *, rep=1.0, freq=0.0, outputs=(), bias=None):
    return state.update(
        ["r"],
        lambda i: np.asarray([1, 2]),
        [list(outputs)],
        np.full(1, rep),
        np.full(1, freq),
        np.zeros(1),
        {0: bias} if bias else {},
        16384,
        2,
    )


def test_values_past_fp16_keep_the_upstream_path():
    # Lanes are fp16. Past its range a value would turn into inf or 0.
    assert _one_request(FusedPenaltyState(), rep=1.05, outputs=[3] * 4) is not None
    assert _one_request(FusedPenaltyState(), freq=-2.0, outputs=[3] * 32760) is None
    assert _one_request(FusedPenaltyState(), rep=1e-6) is None
    assert _one_request(FusedPenaltyState(), rep=1.05, bias={5: 1e6}) is None


def test_request_past_the_cap_keeps_the_upstream_path():
    vocab = 151936  # 2374 chunks, cap 2368
    fits = {"r": [c * 64 for c in range(2368)]}
    over = {"r": [c * 64 for c in range(2370)]}
    assert _update(FusedPenaltyState(), fits, vocab, 2)[2] == 2368
    assert _update(FusedPenaltyState(), over, vocab, 2) is None


def _slot_state(params, prompts, outputs):
    req_states = RequestState(len(params), 128, 8, torch.device("cpu"))
    penalties = PenaltiesState(req_states, torch.device("cpu"))
    logit_bias = LogitBiasState(req_states, torch.device("cpu"))
    for i, (p, prompt, out) in enumerate(zip(params, prompts, outputs)):
        req_states.add_request(f"req{i}", len(prompt), prompt + out, 0)
        slot = req_states.req_id_to_index[f"req{i}"]
        penalties.add_request(slot, p)
        logit_bias.add_request(slot, p)
    slots = np.array(
        [req_states.req_id_to_index[f"req{i}"] for i in range(len(params))]
    )
    pos = np.array([len(pr) + len(o) - 1 for pr, o in zip(prompts, outputs)])
    return slots, pos, req_states, penalties, logit_bias


def test_plan_reads_the_slot_state():
    vocab = 16384
    params = [
        SamplingParams(repetition_penalty=1.2, frequency_penalty=0.5),
        SamplingParams(presence_penalty=0.3, logit_bias={7: 2.5, 9000: -100.0}),
    ]
    prompts = [[1, 2, 3, 4000], [5, 6]]
    outputs = [[3, 3, 70], [6, 9000]]
    state = _slot_state(params, prompts, outputs)
    plan = FusedPenaltyState().plan(*state, torch.Size((2, vocab)), torch.device("cpu"))
    assert plan is not None
    logits = torch.randn(2, vocab) * 3
    got = apply_fused_penalty(
        logits.clone(), plan.cidx, plan.lanes.float(), plan.rows, plan.row_vocab, plan.k
    )
    want = dense_reference(
        logits,
        prompts,
        outputs,
        [float(np.float16(1.2)), 1.0],
        [0.5, 0.0],
        [0.0, 0.3],
        {1: {7: 2.5, 9000: -100.0}},
    )
    torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-3)


def test_plan_without_penalties_or_bias_keeps_the_eager_path():
    vocab = 16384
    params = [SamplingParams(min_tokens=2, stop_token_ids=[5]), SamplingParams()]
    state = _slot_state(params, [[1, 2], [3]], [[4], [5]])
    plan = FusedPenaltyState().plan(*state, torch.Size((2, vocab)), torch.device("cpu"))
    assert plan is None


def test_apply_min_p_matches_the_probability_rule():
    torch.manual_seed(0)
    logits = torch.randn(8, 4096) * 4
    min_p = torch.tensor([0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 0.9, 1.0])
    probs = logits.softmax(-1)
    want = probs < min_p.unsqueeze(1) * probs.amax(-1, keepdim=True)
    log_min_p = torch.where(min_p > 0, min_p.log(), torch.tensor(-math.inf))
    got = apply_min_p(logits, log_min_p)
    assert torch.equal(got < -1000, want)
    assert torch.equal(got[~want], logits[~want])
    assert torch.equal(got.softmax(-1)[want], torch.zeros(int(want.sum())))


def test_draft_plan_counts_the_drafts_before_each_row():
    """A target row counts the drafts before it, the bonus row all of them,
    and a rejected draft leaves no trace."""
    vocab, num_spec, batch = 16384, 3, 5
    rng = random.Random(0)
    torch.manual_seed(0)
    params = [
        SamplingParams(repetition_penalty=1.2),
        SamplingParams(
            repetition_penalty=1.1, frequency_penalty=0.5, presence_penalty=0.3
        ),
        SamplingParams(),
        SamplingParams(presence_penalty=0.4),
    ]
    prompt = [rng.randrange(vocab) for _ in range(60)]
    outputs: list[list[int]] = [[prompt[0], 77] for _ in params]
    state = FusedPenaltyState()
    for _ in range(6):
        slots, _, req_states, penalties, _ = _slot_state(
            params, [prompt] * len(params), outputs
        )
        pos = np.array([len(prompt) + len(o) - 1 for o in outputs])
        counts = [rng.randrange(num_spec + 1) for _ in params]
        drafts = [[rng.choice(prompt + [7, 77, 123]) for _ in range(n)] for n in counts]
        plan = state.plan_with_drafts(
            slots,
            pos,
            drafts,
            counts + [0] * (batch - len(params)),
            num_spec,
            req_states,
            penalties,
            vocab,
            torch.device("cpu"),
        )
        assert plan is not None
        num_targets = batch * num_spec
        logits = torch.randn(plan.rows, vocab) * 3
        got = apply_fused_penalty(
            logits.clone(), plan.cidx, plan.lanes.float(), plan.rows, vocab, plan.k
        )
        rows, history, owners = [], [], []
        for i, n in enumerate(counts):
            rows += [sum(counts[:i]) + j for j in range(n)] + [num_targets + i]
            history += [outputs[i] + drafts[i][:j] for j in range(n + 1)]
            owners += [params[i]] * (n + 1)
        want = dense_reference(
            logits[rows],
            [prompt] * len(rows),
            history,
            [float(np.float16(p.repetition_penalty)) for p in owners],
            [p.frequency_penalty for p in owners],
            [p.presence_penalty for p in owners],
            {},
        )
        torch.testing.assert_close(got[rows], want, atol=2e-2, rtol=0)
        untouched = sorted(set(range(plan.rows)) - set(rows))
        assert torch.equal(got[untouched], logits[untouched])
        for i, d in enumerate(drafts):
            accepted = rng.randrange(len(d) + 1)
            outputs[i] += [*d[:accepted], rng.randrange(vocab)]

    # A state that saw drafts holds the same slots as one that never did.
    fresh = FusedPenaltyState()
    slots, _, req_states, penalties, _ = _slot_state(
        params, [prompt] * len(params), outputs
    )
    pos = np.array([len(prompt) + len(o) - 1 for o in outputs])
    for s in (state, fresh):
        s.plan_with_drafts(
            slots,
            pos,
            [[]] * len(params),
            [0] * batch,
            num_spec,
            req_states,
            penalties,
            vocab,
            torch.device("cpu"),
        )
    assert [r.chunk_to_slot_by_row for r in state._reqs.values()] == [
        r.chunk_to_slot_by_row for r in fresh._reqs.values()
    ]


def test_an_async_placeholder_is_counted_once_its_token_lands():
    def step(state, outputs):
        return state.update(
            ["r"],
            lambda i: np.asarray([1, 2]),
            [outputs],
            np.ones(1),
            np.full(1, 0.5),
            np.zeros(1),
            {},
            16384,
            2,
        )

    state = FusedPenaltyState()
    # Async scheduling writes -1 where the last sampled token is not back yet.
    step(state, [3, -1])
    _, _, _, cidx, lanes = step(state, [3, 70])
    _, _, _, want_cidx, want_lanes = step(FusedPenaltyState(), [3, 70])
    assert torch.equal(cidx, want_cidx) and torch.equal(lanes, want_lanes)
