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
import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor.builtin import (
    LogitBiasLogitsProcessor,
    MinPLogitsProcessor,
)
from vllm.v1.sample.rejection_sampler import RejectionSampler
from vllm.v1.sample.sampler import Sampler

import vllm_rbln.compilation.backends as backends
from vllm_rbln.v1.sample.ops.fused_penalty import (
    K_BUCKETS,
    FusedPenaltyState,
    apply_fused_penalty,
    k_buckets,
    keeps_logit_bias_order,
    supports_vocab,
)
from vllm_rbln.v1.sample.rbln_sampler import RBLNSampler

from .test_rbln_sampler import npu_top_k_top_p
from .utils import (
    VOCAB_SIZE,
    assert_samples_match,
    build_input_batch,
    evenly_spaced_token_ids,
    expected_probs,
    logits_from_weights,
)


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
    buckets = k_buckets(vocab, base)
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


def test_k_buckets_cap_at_the_chunk_count():
    # 2374 chunks: the cap need not be a multiple of 64.
    assert k_buckets(151936) == (256, 512, 1024, 2374)
    assert k_buckets(16384, (64, 128)) == (64, 128, 256)


@pytest.mark.parametrize(
    ("vocab", "supported"),
    [(151936, True), (32064, True), (4096, True), (50272, False), (0, False)],
)
def test_supports_vocab_needs_a_multiple_of_the_chunk(vocab, supported):
    assert supports_vocab(vocab) is supported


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
    kept = {rid: state._reqs[rid] for rid in decode}
    _update(state, {"c": [7, 8]}, vocab, 1)
    _update(state, decode, vocab, 2)
    assert all(state._reqs[rid] is req for rid, req in kept.items())
    state.forget(["a", "c"])
    assert set(state._reqs) == {"b"}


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
    assert state._reqs["r"].used == 2  # chunks of 3 and 5000 only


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


def test_logit_bias_with_a_custom_processor_keeps_the_upstream_path():
    bias = object.__new__(LogitBiasLogitsProcessor)
    bias.biases = {0: {5: 1.0}}
    md = SimpleNamespace(
        thinking_budget_state_holder=None,
        no_penalties=True,
        logitsprocs=SimpleNamespace(non_argmax_invariant=[bias, SimpleNamespace()]),
    )
    assert not keeps_logit_bias_order(md)
    assert FusedPenaltyState().plan(md, None, (2, 16384), "cpu") is None


def test_warm_up_skips_fused_graphs_for_an_unsupported_vocab(monkeypatch):
    monkeypatch.setattr(RBLNSampler, "__call__", lambda self, **kw: None)
    sampler = object.__new__(RBLNSampler)
    sampler._penalty_state = FusedPenaltyState()
    sampler._compiled_min_p_sample = MagicMock()
    sampler._filled_top_k_top_p = MagicMock(return_value=(None, None))
    sampler.sample = MagicMock()
    sampler._fused_graph = MagicMock()
    md = SimpleNamespace(all_greedy=False, temperature=torch.ones(2))
    sampler.warm_up(torch.zeros(2, 50257), md)
    sampler._compiled_min_p_sample.assert_not_called()
    sampler.sample.assert_not_called()
    sampler._fused_graph.assert_not_called()


@pytest.mark.parametrize("num_rows", [1, 2])
def test_request_touching_every_chunk_fits_the_cap(num_rows):
    vocab = 151936  # 2374 chunks
    every = {"r": [c * 64 for c in range(2374)]}
    assert _update(FusedPenaltyState(), every, vocab, num_rows)[2] == 2374


def _run_sampler(params, logits, fused: bool, expect_kinds: set[str]):
    device = current_platform.device_type
    batch = build_input_batch(
        [(str(i), p) for i, p in enumerate(params)],
        device=device,
        prompt_token_ids=[11, 4000, 9000],
        output_token_ids=[4000, 77],
    )
    sampler = RBLNSampler(fused_sampling=fused)
    out = sampler(logits.clone().to(device), batch.sampling_metadata, input_batch=batch)
    # The fused run must take the fused graphs, not fall back to upstream.
    assert {key[0] for key in sampler._fused_graphs} == expect_kinds
    return out.sampled_token_ids.view(-1).cpu()


def _logits(rows: int) -> torch.Tensor:
    logits = torch.full((rows, VOCAB_SIZE), -2.0)
    logits[:, 4000] = 5.0  # seen: penalties push it below 4.5
    logits[:, 555] = 4.5
    return logits.to(torch.bfloat16)


@pytest.mark.use_device
def test_sampler_matches_dense_path():
    """Greedy picks under penalties and logit bias match the upstream path."""
    params = [
        SamplingParams(temperature=0.0, repetition_penalty=1.3),
        SamplingParams(temperature=0.0, frequency_penalty=2.0, presence_penalty=1.0),
        SamplingParams(temperature=0.0, logit_bias={123: 100.0}),
        SamplingParams(
            temperature=0.0, logit_bias={4000: -100.0}, repetition_penalty=1.1
        ),
    ]
    logits = _logits(len(params))
    dense = _run_sampler(params, logits, fused=False, expect_kinds=set())
    fused = _run_sampler(params, logits, fused=True, expect_kinds={"greedy"})
    assert fused.tolist() == dense.tolist() == [555, 555, 123, 555]


@pytest.mark.use_device
def test_min_p_reads_penalized_logits():
    """With min_p on, penalties apply before it, through the penalize graph."""
    params = [
        SamplingParams(temperature=1.0, min_p=0.5, repetition_penalty=1.3),
        SamplingParams(temperature=1.0, min_p=0.5, logit_bias={123: 100.0}),
    ]
    logits = _logits(len(params))
    logits[:, 555] = 10.0  # min_p keeps only the clear winner
    logits[1, 123] = -100.0  # bias lifts it to 0, still below 555
    dense = _run_sampler(params, logits, fused=False, expect_kinds=set())
    fused = _run_sampler(params, logits, fused=True, expect_kinds={"penalize"})
    assert fused.tolist() == dense.tolist() == [555, 555]


@pytest.mark.use_device
@pytest.mark.parametrize("min_p", [0.0, 0.05])
def test_mixed_batch_reuses_the_warmed_fused_graph(min_p, monkeypatch):
    """A mixed batch builds temperature, top_k and top_p as step tensors. The
    fused graph warmed on batch buffers must take them without recompiling."""
    device = current_platform.device_type
    rand = SamplingParams(
        temperature=0.8, top_k=30, top_p=0.99, repetition_penalty=1.05, min_p=min_p
    )
    greedy = SamplingParams(temperature=0.0, repetition_penalty=1.05)
    kw = dict(device=device, prompt_token_ids=[11, 4000], output_token_ids=[77])
    warm = build_input_batch([(str(i), rand) for i in range(4)], **kw)
    mixed = build_input_batch(
        [(str(i), p) for i, p in enumerate([rand, greedy, rand, greedy])], **kw
    )
    # torch-rbln compiles eager device ops with Dynamo as well, so a process-wide
    # graph count also sees ops the step runs outside the sampler's graphs. Count
    # only what the vllm-rbln backend compiles.
    compiled = []
    compile_graph = backends.rbln_torch_compile_backend

    def record(graph, example_inputs, **kwargs):
        compiled.append(graph)
        return compile_graph(graph, example_inputs, **kwargs)

    monkeypatch.setattr(backends, "rbln_torch_compile_backend", record)
    sampler = RBLNSampler()
    logits = _logits(4).to(device)
    with torch.inference_mode():
        sampler(logits.clone(), warm.sampling_metadata, input_batch=warm)
        before = len(compiled)
        sampler(logits.clone(), mixed.sampling_metadata, input_batch=mixed)
    assert {key[0] for key in sampler._fused_graphs} == {
        "penalize" if min_p else "top_k_top_p"
    }
    assert 0 < before == len(compiled)


# The weighted row: WEIGHTED[i] weighs i + 1. The heaviest tokens are the ones the
# prompt and output repeat, so penalties and bias reshape the distribution.
WEIGHTED = evenly_spaced_token_ids(num_ids=32).tolist()
PROMPT = WEIGHTED[26:32]
OUTPUT = [WEIGHTED[31], WEIGHTED[30], WEIGHTED[31]]
BIAS = {WEIGHTED[20]: 1.5, WEIGHTED[29]: -100.0}
ROWS, LAUNCHES = 256, 40


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(
            temperature=0.8,
            top_p=0.99,
            top_k=30,
            repetition_penalty=1.05,
            logit_bias=BIAS,
        ),
        SamplingParams(
            temperature=1.0,
            repetition_penalty=1.3,
            frequency_penalty=0.5,
            presence_penalty=0.3,
        ),
        SamplingParams(temperature=1.0, top_k=8, logit_bias=BIAS),
        SamplingParams(temperature=1.0, min_p=0.05, repetition_penalty=1.3),
        SamplingParams(temperature=1.2, min_p=0.05, top_k=16, top_p=0.9),
    ],
    ids=[
        "temp_topp_topk_rep_bias",
        "rep_freq_pres",
        "topk_bias",
        "min_p_rep",
        "min_p_topk_topp",
    ],
)
@pytest.mark.use_device
def test_sampled_distribution_matches_upstream(params, monkeypatch):
    """Samples follow upstream's distribution under penalties, logit bias and
    min_p, with min_p in the graph rather than the eager processor."""
    device = current_platform.device_type
    row = logits_from_weights(weights=range(1, 33))
    expected = expected_probs(
        logits=row.unsqueeze(0),
        params=[params],
        top_k_top_p=npu_top_k_top_p,
        prompt_token_ids=PROMPT,
        output_token_ids=OUTPUT,
    )[0]
    batch = build_input_batch(
        [(str(i), params) for i in range(ROWS)],
        device=device,
        prompt_token_ids=PROMPT,
        output_token_ids=OUTPUT,
    )
    sampler = RBLNSampler(fused_sampling=True)
    logits = row.expand(ROWS, -1).contiguous().to(device)
    if params.min_p:
        # Only now: the reference above runs upstream's eager min_p.
        def eager_min_p(self, logits):
            raise AssertionError("min_p ran outside the sampling graph")

        monkeypatch.setattr(MinPLogitsProcessor, "apply", eager_min_p)
    samples = torch.stack(
        [
            sampler(logits.clone(), batch.sampling_metadata, input_batch=batch)
            .sampled_token_ids.view(-1)
            .cpu()
            for _ in range(LAUNCHES)
        ]
    )
    penalized = params.repetition_penalty != 1.0 or bool(params.logit_bias)
    assert bool(sampler._fused_graphs) == penalized
    assert_samples_match(samples=samples, probs=expected)


def test_draft_plan_matches_upstream_target_and_bonus_rows():
    """A target row counts the drafts before it, the bonus row all of them,
    and a rejected draft leaves no trace."""
    vocab, num_spec = 16384, 3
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
    num_targets = len(params) * num_spec
    prompt = [rng.randrange(vocab) for _ in range(60)]
    batch = build_input_batch(
        [(str(i), p) for i, p in enumerate(params)],
        vocab_size=vocab,
        prompt_token_ids=prompt,
        output_token_ids=[prompt[0], 77],
    )
    state = FusedPenaltyState()
    upstream = RejectionSampler(Sampler())
    for _ in range(6):
        counts = [rng.randrange(num_spec + 1) for _ in params]
        for drafts, count in zip(batch.spec_token_ids, counts):
            drafts[:] = [rng.choice(prompt + [7, 77, 123]) for _ in range(count)]
        md = batch._make_sampling_metadata()
        num_tokens = sum(counts)

        plan = state.plan_with_drafts(md, batch, counts, num_spec, vocab, "cpu")
        assert plan is not None
        logits = torch.randn(plan.rows, vocab) * 3
        got = apply_fused_penalty(
            logits.clone(), plan.cidx, plan.lanes.float(), plan.rows, vocab, plan.k
        )

        want_target = upstream.apply_logits_processors(
            logits[:num_tokens].clone(), md, SimpleNamespace(num_draft_tokens=counts)
        )
        want_bonus = upstream.sampler.apply_logits_processors(
            logits[num_targets:].clone(), md, predict_bonus_token=True
        )
        torch.testing.assert_close(got[:num_tokens], want_target, atol=2e-2, rtol=0)
        torch.testing.assert_close(got[num_targets:], want_bonus, atol=2e-2, rtol=0)
        # Rows no request owns stay untouched.
        assert torch.equal(got[num_tokens:num_targets], logits[num_tokens:num_targets])

        for outputs, drafts in zip(batch.req_output_token_ids, batch.spec_token_ids):
            accepted = rng.randrange(len(drafts) + 1)
            outputs.extend([*drafts[:accepted], rng.randrange(vocab)])

    # A state that never saw a draft holds the same slots.
    for drafts in batch.spec_token_ids:
        drafts.clear()
    md = batch._make_sampling_metadata()
    fresh = FusedPenaltyState()
    for s in (state, fresh):
        s.plan_with_drafts(md, batch, [0] * len(params), num_spec, vocab, "cpu")
    assert [r.chunk_to_slot for r in state._reqs.values()] == [
        r.chunk_to_slot for r in fresh._reqs.values()
    ]
