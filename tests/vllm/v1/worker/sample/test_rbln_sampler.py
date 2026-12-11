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

# Each case compiles a sampling op, not a model, so it stays in the default lane.

from itertools import product
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from tests.vllm.v1.worker.sample import utils
from tests.vllm.v1.worker.sample.utils import (
    assert_samples_match,
    decode_sampling_kwargs,
    evenly_spaced_token_ids,
    expected_probs,
    logits_from_weights,
    make_reasoning_config,
    make_sampler,
    make_sampling_kwargs,
)
from tests.vllm.v1.worker.utils import ForceTarget
from vllm_rbln.v1.worker.sample.rbln_sampler import RBLNSampler
from vllm_rbln.v1.worker.states import RequestState

VOCAB = 64
NUM_REQS = 4

pytestmark = pytest.mark.use_device


@pytest.fixture
def logits():
    # One clear maximum a row, on a different token each.
    host = torch.full((NUM_REQS, VOCAB), -4.0)
    host[torch.arange(NUM_REQS), torch.tensor([3, 17, 40, 63])] = 8.0
    return host.to(torch.bfloat16).to("rbln")


def _sampler(*params: SamplingParams, **kwargs) -> RBLNSampler:
    req_states = RequestState(NUM_REQS, 16, VOCAB, torch.device("rbln"))
    sampler = RBLNSampler(NUM_REQS, VOCAB, "rbln", req_states, **kwargs)
    for i, p in enumerate(params):
        sampler.add_request(i, p)
    return sampler


def _sample(sampler: RBLNSampler, logits: torch.Tensor, num_reqs: int) -> list[int]:
    sampling_kwargs = make_sampling_kwargs(
        [3] * num_reqs, [1] * num_reqs, [3] * num_reqs
    )
    return (
        sampler(logits.clone(), **sampling_kwargs)
        .sampled_token_ids.view(-1)
        .cpu()
        .tolist()
    )


def test_greedy_takes_the_argmax(logits):
    sampler = _sampler(*[SamplingParams(temperature=0.0)] * NUM_REQS)
    assert _sample(sampler, logits, NUM_REQS) == [3, 17, 40, 63]


def test_a_top_k_of_one_takes_the_argmax(logits):
    sampler = _sampler(*[SamplingParams(temperature=1.0, top_k=1)] * NUM_REQS)
    assert _sample(sampler, logits, NUM_REQS) == [3, 17, 40, 63]


def test_the_greedy_row_of_a_padded_mixed_batch_takes_the_argmax():
    # Two requests in a batch compiled for four: the greedy row rides the
    # random-sampling op as a top-k of one, over logits nearly flat, so a draw
    # from more than its top token would wander.
    host = torch.zeros(NUM_REQS, VOCAB)
    host[0, 5] = 0.5
    sampler = _sampler(SamplingParams(temperature=0.0), SamplingParams(temperature=1.0))
    flat = host.to(torch.bfloat16).to("rbln")
    assert {_sample(sampler, flat, num_reqs=2)[0] for _ in range(16)} == {5}


def test_random_rows_draw_within_their_top_k(logits):
    # The second-best token of every row sits just below the best one, and the
    # rest not far below, so a draw past the top two would be common.
    host = logits.float().cpu().clamp(min=7.0)
    host[torch.arange(NUM_REQS), torch.tensor([4, 18, 41, 62])] = 7.9
    sampler = _sampler(*[SamplingParams(temperature=1.0, top_k=2)] * NUM_REQS)
    allowed = [{3, 4}, {17, 18}, {40, 41}, {63, 62}]
    for _ in range(8):
        drawn = _sample(sampler, host.to(torch.bfloat16).to("rbln"), NUM_REQS)
        assert all(t in a for t, a in zip(drawn, allowed, strict=True))


def test_graph_inputs_are_copied_again_only_when_they_change(logits):
    # The second-best token of every row sits just below the best one, so a
    # stale top-k of two would draw it about as often as the best.
    host = logits.float().cpu().clamp(min=7.0)
    host[torch.arange(NUM_REQS), torch.tensor([4, 18, 41, 62])] = 7.9
    near_tied = host.to(torch.bfloat16).to("rbln")
    sampler = _sampler(*[SamplingParams(temperature=1.0, top_k=2)] * NUM_REQS)
    inputs = sampler.graph_inputs
    inputs._to_device = MagicMock(wraps=inputs._to_device)
    inputs.upload = MagicMock(wraps=inputs.upload)
    for _ in range(4):
        _sample(sampler, near_tied, NUM_REQS)
    assert inputs._to_device.call_count == 2  # the scale and k, once
    assert inputs.upload.call_count == 2
    for i in range(NUM_REQS):
        sampler.add_request(i, SamplingParams(temperature=1.0, top_k=1))
    for _ in range(8):
        assert _sample(sampler, near_tied, NUM_REQS) == [3, 17, 40, 63]
    assert inputs._to_device.call_count == 3
    assert inputs.upload.call_count == 4


def test_graph_inputs_follow_the_rows_of_the_logits():
    # Two default random requests: in a batch of four the padding rows are a
    # top-k of one, in a batch of two no row is filtered and no k is passed.
    sampler = _sampler(*[SamplingParams(temperature=1.0)] * 2)
    sampler._top_k_top_p = MagicMock(return_value=torch.zeros(NUM_REQS))
    slots, pos = np.arange(2, dtype=np.int32), np.full(2, 3)
    padded = torch.zeros(NUM_REQS, VOCAB, dtype=torch.bfloat16).to("rbln")
    sampler.sample(padded, slots, pos)
    _, scale, k, _ = sampler._top_k_top_p.call_args.args
    assert len(scale) == NUM_REQS and k.cpu().tolist() == [VOCAB, VOCAB, 1, 1]
    sampler.sample(padded[:2], slots, pos)
    _, scale, k, _ = sampler._top_k_top_p.call_args.args
    assert len(scale) == 2 and k is None


def _graphs_only(sampler: RBLNSampler) -> RBLNSampler:
    """Fail the eager sampling path, so a pass proves the graphs sampled."""

    def eager(*args, **kwargs):
        raise AssertionError("sampled on the eager path")

    sampler.gumbel_sample = eager
    return sampler


def test_a_processed_batch_still_samples_on_the_graph(logits):
    # A logit bias lifts token 9 over every row's maximum before the greedy
    # graph; min_p keeps only each row's top token before the random one.
    biased = SamplingParams(temperature=0.0, logit_bias={9: 20.0})
    sampler = _graphs_only(_sampler(*[biased] * NUM_REQS))
    assert _sample(sampler, logits, NUM_REQS) == [9] * NUM_REQS
    min_p = SamplingParams(temperature=1.0, min_p=0.5)
    sampler = _graphs_only(_sampler(*[min_p] * NUM_REQS))
    for _ in range(8):
        assert _sample(sampler, logits, NUM_REQS) == [3, 17, 40, 63]


# A row of the fused graphs spans at least 64 chunks of 64 tokens.
FUSED_VOCAB = 8192
PENALTIES = dict(repetition_penalty=2.0, frequency_penalty=0.5)


def _fused_logits() -> torch.Tensor:
    """Row r's best token 10 * r + 1 is its history: the penalties drop it
    below 10 * r + 2, which a bias on token 9 lifts above in turn."""
    host = torch.full((NUM_REQS, FUSED_VOCAB), -4.0)
    for r in range(NUM_REQS):
        host[r, 10 * r + 1], host[r, 10 * r + 2], host[r, 9] = 8.0, 6.0, 5.0
    return host.to(torch.bfloat16).to("rbln")


def _fused_sampler(
    *params: SamplingParams, fused: bool = True, **kwargs
) -> RBLNSampler:
    req_states = RequestState(NUM_REQS, 16, FUSED_VOCAB, torch.device("rbln"))
    sampler = RBLNSampler(
        NUM_REQS, FUSED_VOCAB, "rbln", req_states, fused_sampling=fused, **kwargs
    )
    for i, p in enumerate(params):
        sampler.add_request(i, p)
        req_states.all_token_ids.np[i, :4] = 10 * i + 1
    req_states.prompt_len.np[:] = 3
    return sampler


@pytest.mark.parametrize("fused", [False, True])
def test_sampling_with_min_tokens_preserves_the_last_grammar_candidate(fused):
    structured = SamplingParams(
        temperature=0.0,
        min_tokens=2,
        stop_token_ids=[1, 2],
        structured_outputs=StructuredOutputsParams(choice=["x"]),
        logit_bias={1: 2.0, 2: 8.0},
        **PENALTIES,
    )
    sampler = _graphs_only(
        _fused_sampler(structured, SamplingParams(temperature=0.0), fused=fused)
    )
    logits = torch.full((NUM_REQS, FUSED_VOCAB), -torch.inf, dtype=torch.bfloat16)
    logits[0, 1] = 4.0
    logits[1, 11] = 5.0
    logits[2:].zero_()

    assert _sample(sampler, logits.to("rbln"), num_reqs=2) == [1, 11]


def test_fused_greedy_samples_as_the_eager_processing():
    # Row r's history token 10 * r + 1 penalized once is 3.5, over its
    # runner-up 3.0; twice, 1.25 under it. A bias of -1 takes token 9 from 5.0
    # to 4.0, over 3.5; twice, to 3.0 under it. So each applies exactly once.
    host = torch.full((NUM_REQS, FUSED_VOCAB), -4.0)
    for r in range(NUM_REQS):
        host[r, 10 * r + 1], host[r, 10 * r + 2] = 8.0, 3.0
    host[1::2, 9] = 5.0
    logits = host.to(torch.bfloat16).to("rbln")
    penalized = SamplingParams(temperature=0.0, **PENALTIES)
    biased = SamplingParams(temperature=0.0, logit_bias={9: -1.0}, **PENALTIES)
    params = [penalized, biased, penalized, biased]
    fused = _graphs_only(_fused_sampler(*params))
    want = [1, 9, 21, 9]
    assert _sample(fused, logits, NUM_REQS) == want
    assert [key[0] for key in fused._fused_graphs] == ["greedy"]
    eager = _fused_sampler(*params, fused=False)
    assert _sample(eager, logits, NUM_REQS) == want


def test_a_custom_processor_keeps_its_batch_off_the_fused_graphs():
    penalized = SamplingParams(temperature=0.0, **PENALTIES)
    forced = SamplingParams(
        temperature=0.0, extra_args={"target_token": 7}, **PENALTIES
    )
    custom = ForceTarget(None, SimpleNamespace(max_num_reqs=NUM_REQS))
    sampler = _graphs_only(
        _fused_sampler(
            penalized, forced, penalized, forced, custom_logits_processors=[custom]
        )
    )
    assert _sample(sampler, _fused_logits(), NUM_REQS) == [2, 7, 22, 7]
    assert not sampler._fused_graphs


def test_fused_min_p_reads_the_penalized_logits():
    params = SamplingParams(temperature=1.0, min_p=0.5, **PENALTIES)
    fused = _graphs_only(_fused_sampler(*[params] * NUM_REQS))
    fused._min_p = MagicMock(wraps=fused._min_p)
    for _ in range(8):
        assert _sample(fused, _fused_logits(), NUM_REQS) == [2, 12, 22, 32]
    assert fused._min_p.call_count == 8
    assert [key[0] for key in fused._fused_graphs] == ["penalize"]


@pytest.mark.parametrize("fused", [False, True], ids=["eager", "graph"])
def test_min_p_inputs_are_built_again_only_for_a_new_request(fused):
    # min_p 0.5 keeps each row's top token only.
    min_p = SamplingParams(temperature=1.0, min_p=0.5)
    sampler = _fused_sampler(*[min_p] * NUM_REQS, fused=fused)
    inputs = sampler.graph_inputs
    inputs.upload = MagicMock(wraps=inputs.upload)
    assert _sample(sampler, _fused_logits(), NUM_REQS) == [1, 11, 21, 31]
    built = inputs.upload.call_count
    names = {call.args[0] for call in inputs.upload.call_args_list}
    assert ("log_min_p" in names, "min_p" in names) == (fused, not fused)
    for _ in range(3):
        assert _sample(sampler, _fused_logits(), NUM_REQS) == [1, 11, 21, 31]
    assert inputs.upload.call_count == built

    # Without min_p, a top-k of two draws row 0's two best tokens.
    sampler.add_request(0, SamplingParams(temperature=2.0, top_k=2))
    drawn = {_sample(sampler, _fused_logits(), NUM_REQS)[0] for _ in range(64)}
    assert drawn == {1, 2}


def test_graph_inputs_follow_the_fused_state_of_a_step():
    # The fused graph takes its filters as tensors at every step; the plain one
    # takes none for a batch no row of which is filtered.
    sampler = _fused_sampler(*[SamplingParams(temperature=1.0)] * NUM_REQS)
    assert sampler._fused is not None
    plan = sampler._fused.identity_plan(NUM_REQS, sampler.device, 64)
    sampler._fused_plan = MagicMock(side_effect=[None, plan])
    sampler._top_k_top_p = MagicMock(return_value=torch.zeros(NUM_REQS))
    fused_graph = MagicMock(return_value=torch.zeros(NUM_REQS))
    sampler._fused_graph = MagicMock(return_value=fused_graph)
    slots, pos = np.arange(NUM_REQS, dtype=np.int32), np.full(NUM_REQS, 3)
    sampler.sample(_fused_logits(), slots, pos)
    assert sampler._top_k_top_p.call_args.args[2:] == (None, None)
    sampler.sample(_fused_logits(), slots, pos)
    k, p = fused_graph.call_args.args[4:]
    assert k.cpu().tolist() == [FUSED_VOCAB] * NUM_REQS
    assert p.cpu().tolist() == [1.0] * NUM_REQS


def test_fused_random_rows_sample_on_the_penalizing_graph():
    # top_k 1 keeps the random rows deterministic: the picks of the greedy test.
    penalized = SamplingParams(temperature=1.0, top_k=1, **PENALTIES)
    biased = SamplingParams(temperature=1.0, top_k=1, logit_bias={9: 2.0}, **PENALTIES)
    fused = _graphs_only(_fused_sampler(penalized, biased, penalized, biased))
    assert _sample(fused, _fused_logits(), NUM_REQS) == [2, 9, 22, 9]
    assert [key[0] for key in fused._fused_graphs] == ["top_k_top_p"]


def test_a_mixed_batch_reuses_the_fused_graph_a_random_batch_compiled(monkeypatch):
    # A mixed batch builds its filters as greedy rows of top_k 1; they must
    # reach the graph as the all-random batch's did, or the graph recompiles.
    import vllm_rbln.compilation.backends as backends

    compiled = []
    backend = backends.rbln_torch_compile_backend

    def record(graph, example_inputs, **kwargs):
        compiled.append(graph)
        return backend(graph, example_inputs, **kwargs)

    monkeypatch.setattr(backends, "rbln_torch_compile_backend", record)
    rand = SamplingParams(temperature=1.0, top_k=1, top_p=0.9, **PENALTIES)
    fused = _graphs_only(_fused_sampler(*[rand] * NUM_REQS))
    assert _sample(fused, _fused_logits(), NUM_REQS) == [2, 12, 22, 32]
    num_compiled = len(compiled)

    greedy = SamplingParams(temperature=0.0, **PENALTIES)
    for slot in (1, 3):
        fused.add_request(slot, greedy)
    assert _sample(fused, _fused_logits(), NUM_REQS) == [2, 12, 22, 32]

    assert 0 < num_compiled == len(compiled)
    assert [key[0] for key in fused._fused_graphs] == ["top_k_top_p"]


def test_a_new_request_in_a_slot_drops_the_fused_lanes_of_the_last():
    params = [SamplingParams(temperature=0.0, **PENALTIES)] * NUM_REQS
    sampler = _graphs_only(_fused_sampler(*params))
    assert _sample(sampler, _fused_logits(), NUM_REQS) == [2, 12, 22, 32]
    # Slot 0's next request has seen only token 5, so its best token stands.
    sampler.req_states.all_token_ids.np[0, :4] = 5
    sampler.add_request(0, params[0])
    assert _sample(sampler, _fused_logits(), NUM_REQS)[0] == 1


def test_a_row_without_min_p_keeps_its_draw_beside_a_min_p_row():
    # min_p 0.95 keeps each row's top token only; the top-2 rows beside it
    # must still draw both of their near-tied tokens.
    host = torch.full((NUM_REQS, FUSED_VOCAB), -4.0)
    host[:, 1], host[:, 2] = 8.0, 7.9
    min_p = SamplingParams(temperature=1.0, min_p=0.95)
    top_2 = SamplingParams(temperature=1.0, top_k=2)
    sampler = _graphs_only(_fused_sampler(min_p, top_2, min_p, top_2))
    sampler._min_p = MagicMock(wraps=sampler._min_p)
    drawn = [
        _sample(sampler, host.to(torch.bfloat16).to("rbln"), NUM_REQS)
        for _ in range(16)
    ]
    assert {d[0] for d in drawn} == {d[2] for d in drawn} == {1}
    assert {d[1] for d in drawn} == {d[3] for d in drawn} == {1, 2}
    assert sampler._min_p.call_count == 16


def test_an_unaligned_vocab_keeps_min_p_and_warm_up_off_the_fused_graphs():
    vocab = 96  # not a multiple of the fused graphs' 64-token chunk
    host = torch.full((NUM_REQS, vocab), -4.0)
    host[torch.arange(NUM_REQS), torch.tensor([3, 17, 40, 95])] = 8.0
    logits = host.to(torch.bfloat16).to("rbln")
    params = SamplingParams(temperature=1.0, min_p=0.5, **PENALTIES)
    req_states = RequestState(NUM_REQS, 16, vocab, torch.device("rbln"))
    sampler = RBLNSampler(NUM_REQS, vocab, "rbln", req_states, fused_sampling=True)
    for i in range(NUM_REQS):
        sampler.add_request(i, params)
    sampler = _graphs_only(sampler)
    sampler._min_p = MagicMock(wraps=sampler._min_p)
    sampler.warm_up(logits.clone())
    assert _sample(sampler, logits, NUM_REQS) == [3, 17, 40, 95]
    sampler._min_p.assert_not_called()
    assert not sampler._fused_graphs


def test_warm_up_compiles_the_fused_graphs_of_every_chunk_bucket():
    # A row of 32768 tokens has two chunk buckets, so a later step whose
    # requests fill the larger one must find it compiled.
    vocab = 32768
    req_states = RequestState(NUM_REQS, 16, vocab, torch.device("rbln"))
    sampler = RBLNSampler(NUM_REQS, vocab, "rbln", req_states, fused_sampling=True)
    logits = torch.zeros(NUM_REQS, vocab, dtype=torch.bfloat16).to("rbln")
    buckets = sampler._fused.k_buckets(vocab)
    assert len(buckets) > 1

    sampler.warm_up(logits)

    assert set(sampler._fused_graphs) == {
        (kind, NUM_REQS, vocab, k)
        for kind in ("greedy", "penalize", "top_k_top_p")
        for k in buckets
    }


def test_warm_up_feeds_each_graph_its_own_inputs(monkeypatch):
    # Under held PV, a graph warmed on a buffer another graph already ran on
    # is compiled for a layout serving never feeds, and recompiles at the first
    # real step.
    vocab = 8192
    req_states = RequestState(NUM_REQS, 16, vocab, torch.device("rbln"))
    sampler = RBLNSampler(NUM_REQS, vocab, "rbln", req_states, fused_sampling=True)
    graph = MagicMock()
    for name in ("_greedy", "_top_k_top_p", "_min_p"):
        monkeypatch.setattr(sampler, name, graph)
    monkeypatch.setattr(sampler, "_fused_graph", lambda kind, logits, plan: graph)

    sampler.warm_up(torch.zeros(NUM_REQS, vocab, dtype=torch.bfloat16).to("rbln"))

    assert graph.call_count == 6 + 3 * len(sampler._fused.k_buckets(vocab))
    inputs = [t for c in graph.call_args_list for t in c.args if t is not None]
    assert len({t.data_ptr() for t in inputs}) == len(inputs)


def test_trace_replay_overwrites_the_token_the_graph_sampled(logits):
    params = SamplingParams(temperature=0.0, trace_decode_token_ids=[5, 9])
    sampler = _graphs_only(_sampler(*[params] * NUM_REQS, enable_trace_replay=True))
    # A 3-token prompt: position 3 holds output 0, so the row samples output 1.
    sampler.req_states.prompt_len.np[:] = 3
    assert _sample(sampler, logits, NUM_REQS) == [9] * NUM_REQS


def test_raw_logprobs_read_the_logits_before_the_graph_divides_them(logits):
    params = SamplingParams(temperature=0.5, logprobs=1)
    sampler = _graphs_only(_sampler(*[params] * NUM_REQS))
    sampling_kwargs = make_sampling_kwargs(
        [3] * NUM_REQS, [1] * NUM_REQS, [3] * NUM_REQS
    )
    expected = logits.float().cpu().log_softmax(dim=-1).amax(dim=-1)
    out = sampler(logits.clone(), **sampling_kwargs)
    logprobs = out.logprobs_tensors.logprobs[:, 1].cpu()
    torch.testing.assert_close(logprobs, expected)


def test_raw_logits_of_fp32_logits_are_a_copy(logits):
    # fp32 logits would otherwise come back as themselves, for the processing
    # to change in place.
    sampler = _sampler(logprobs_mode="raw_logits")
    fp32 = logits.float()

    scores, _ = sampler.raw_logprob_scores(fp32)

    assert scores.data_ptr() != fp32.data_ptr()


def test_a_verification_reads_the_logits_processed_as_the_graphs_read_them():
    # A repetition penalty of 1.2 on 25.75: 21.458 in fp32, 21.5 in bf16 --
    # which ties a token at 21.5 the way the RBLN sampler's own steps see it.
    params = SamplingParams(temperature=0.0, repetition_penalty=1.2)
    sampler = _sampler(params)
    sampler.req_states.all_token_ids.np[0, :4] = [5, 5, 5, 5]
    sampler.req_states.prompt_len.np[0] = 4
    host = torch.zeros(1, VOCAB)
    host[0, 5], host[0, 6] = 25.75, 21.5
    logits = host.to(torch.bfloat16).to("rbln")
    processed = sampler.apply_sampling_params(
        logits, np.zeros(1, dtype=np.int32), np.array([3])
    )
    assert processed.dtype == torch.bfloat16
    assert processed.cpu()[0, 5].item() == processed.cpu()[0, 6].item() == 21.5


# Logits arrive in the model's dtype, and RBLN serves all three.
DTYPES = [torch.bfloat16, torch.float16, torch.float32]


def near_tied_logits(
    top_token: int,
    second_token: int,
    vocab_size: int = utils.VOCAB_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """A row where `top_token` beats `second_token` by the smallest margin the
    NPU resolves in `dtype`, which a greedy row must still pick."""
    logits = torch.full((vocab_size,), -100.0, dtype=dtype)
    logits[second_token] = 10.0
    # One ulp is 8 * eps in [8, 16). The NPU reads one float16 ulp, or a float32
    # gap below 0.0078, as a tie and takes the lower id, so neither margin goes
    # below two float16 ulps.
    float16_ulp = 8 * torch.finfo(torch.float16).eps
    logits[top_token] = 10.0 + max(8 * torch.finfo(dtype).eps, 2 * float16_ulp)
    return logits


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.use_device
def test_all_greedy_batch_takes_the_argmax_op(dtype):
    """`rbln::argmax` must resolve the near tie, and an all-greedy batch skips
    the top-k/top-p op entirely."""
    row = near_tied_logits(
        top_token=WEIGHTED[20], second_token=WEIGHTED[5], dtype=dtype
    )
    params = [SamplingParams(temperature=0.0)] * ROWS
    sampler = make_sampler(params, device="rbln", sampler_cls=RBLNSampler)

    def no_op(*args, **kwargs):
        raise AssertionError("an all-greedy batch reached the top-k/top-p op")

    sampler._top_k_top_p = no_op
    sampling_kwargs = decode_sampling_kwargs(sampler)
    logits = row.expand(ROWS, -1).contiguous().to("rbln")
    for _ in range(2):
        samples = (
            sampler(logits.clone(), **sampling_kwargs).sampled_token_ids.view(-1).cpu()
        )
        assert (samples == WEIGHTED[20]).all(), samples.unique().tolist()


########################### sampled distributions ###########################
# The weighted row: WEIGHTED[i] weighs i + 1, the tail holds 1%.
ROWS = 256
WEIGHTED = evenly_spaced_token_ids(num_ids=32).tolist()
TAIL_TOKEN = 1
LAUNCHES = 20


def sample(
    logits: torch.Tensor,
    params: list[SamplingParams],
    launches: int = LAUNCHES,
    **request_kwargs: Any,
) -> torch.Tensor:
    """Token ids shaped (launches, rows) from an RBLN sampler whose slots hold
    `params`; `logits` may carry padding rows past them."""
    sampler = make_sampler(
        params, device="rbln", sampler_cls=RBLNSampler, **request_kwargs
    )
    sampling_kwargs = decode_sampling_kwargs(sampler)
    logits = logits.contiguous().to("rbln")
    # A fresh copy per launch, since the sampler scales `logits` in place.
    return torch.stack(
        [
            sampler(logits.clone(), **sampling_kwargs).sampled_token_ids.view(-1).cpu()
            for _ in range(launches)
        ]
    )


def npu_top_k_top_p(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor | None
) -> torch.Tensor:
    """How `rbln::top_k_top_p` cuts on the NPU: the intersection of top-k and
    top-p, without upstream's renormalization over the top-k."""
    probs, order = logits.softmax(dim=-1).sort(dim=-1, descending=True)
    keep = torch.ones_like(probs, dtype=torch.bool)
    if k is not None:
        keep &= torch.arange(probs.shape[-1]) < k.unsqueeze(dim=1)
    if p is not None:
        above = probs.cumsum(dim=-1) - probs
        keep &= above < p.unsqueeze(dim=1)
        keep[:, 0] = True
    mask = torch.empty_like(keep).scatter_(-1, order, keep)
    return logits.masked_fill(~mask, float("-inf"))


def case(params: SamplingParams, id: str, **request_kwargs: Any):
    return pytest.param(params, request_kwargs, id=id)


# Cases that no logits processor touches, so they fit any logits row.
NO_PROCESSOR_CASES = [
    # Temperature alone.
    case(SamplingParams(temperature=0.5), "temperature_0.5"),
    case(SamplingParams(temperature=1.0), "temperature_1.0"),
    case(SamplingParams(temperature=1.5), "temperature_1.5"),
    # Upstream's TestFlashInferDistributionMatch cases, 0.98 for 0.99: a 0.99
    # nucleus ends at the 1% tail, where bf16 rounding decides the cut.
    case(SamplingParams(top_k=8), "top_k_8"),
    case(SamplingParams(top_k=16), "top_k_16"),
    case(SamplingParams(top_p=0.5), "top_p_0.5"),
    case(SamplingParams(top_p=0.7), "top_p_0.7"),
    case(SamplingParams(top_p=0.98), "top_p_0.98"),
    # Both set: the NPU and upstream keep all of the top 8.
    case(SamplingParams(top_k=8, top_p=0.9), "top_k_8_top_p_0.9"),
    # Upstream keeps 2 and the NPU all 4.
    case(SamplingParams(top_k=4, top_p=0.5), "top_k_4_top_p_0.5"),
    # Temperature scales the logits before top-p cuts the nucleus.
    case(SamplingParams(temperature=0.7, top_p=0.8), "temperature_top_p"),
]

DISTRIBUTION_CASES = [
    *NO_PROCESSOR_CASES,
    # min_p compares against the temperature-scaled distribution.
    case(SamplingParams(temperature=1.5, min_p=0.3), "min_p"),
    case(
        SamplingParams(temperature=0.7, min_p=0.05, top_k=16, top_p=0.9),
        "min_p_top_k_top_p",
    ),
    # Penalties reshape the logits before top-p sees them.
    case(
        SamplingParams(
            presence_penalty=0.5,
            frequency_penalty=0.3,
            repetition_penalty=1.2,
            top_p=0.9,
        ),
        "penalties_top_p",
        prompt_token_ids=[WEIGHTED[29]],
        output_token_ids=[WEIGHTED[31], WEIGHTED[30], WEIGHTED[30]],
    ),
    # The bias lifts the least likely weighted token into the top-k.
    case(SamplingParams(logit_bias={WEIGHTED[0]: 4.0}, top_k=8), "logit_bias_top_k"),
    case(
        SamplingParams(logit_bias={WEIGHTED[31]: -100.0, WEIGHTED[30]: -100.0}),
        "logit_bias_ban",
    ),
    case(
        SamplingParams(
            temperature=0.8,
            min_p=0.05,
            top_k=16,
            top_p=0.98,
            repetition_penalty=1.05,
            frequency_penalty=0.3,
            logit_bias={WEIGHTED[31]: -100.0, WEIGHTED[0]: 4.0},
        ),
        "min_p_penalties_logit_bias",
        prompt_token_ids=[WEIGHTED[29]],
        output_token_ids=[WEIGHTED[28], WEIGHTED[30], WEIGHTED[30]],
    ),
    case(
        SamplingParams(
            allowed_token_ids=[*WEIGHTED[16:], TAIL_TOKEN], top_p=0.9, min_p=0.05
        ),
        "allowed_token_ids_top_p_min_p",
    ),
    # The tokenizer normally fills `_bad_words_token_ids` in from `bad_words`.
    case(
        SamplingParams(
            _bad_words_token_ids=[[WEIGHTED[31]], [WEIGHTED[28]]],
            top_p=0.9,
            min_p=0.05,
        ),
        "bad_words_top_p_min_p",
    ),
    # Stop tokens stay masked until min_tokens are out.
    case(
        SamplingParams(
            temperature=0.8, min_tokens=4, stop_token_ids=[WEIGHTED[31], WEIGHTED[29]]
        ),
        "min_tokens",
    ),
]


@pytest.mark.parametrize(
    ("params", "request_kwargs", "dtype"),
    [
        pytest.param(*case.values, dtype, id=f"{dtype}-{case.id}")
        for dtype, case in product(DTYPES, DISTRIBUTION_CASES)
    ],
)
@pytest.mark.use_device
def test_sampled_distribution(params, request_kwargs, dtype):
    row = logits_from_weights(weights=range(1, 33), dtype=dtype)
    expected = expected_probs(
        logits=row.unsqueeze(0),
        params=[params],
        top_k_top_p=npu_top_k_top_p,
        **request_kwargs,
    )[0]

    samples = sample(
        logits=row.expand(ROWS, -1),
        params=[params] * ROWS,
        **request_kwargs,
    )

    assert_samples_match(samples=samples, probs=expected)


# Each shape owns the token ids of one residue mod 3, its weighted tokens at:
#   flat         SLOTS + 0 = [0, 5286, 10569, ..., 163836]
#   peaked       SLOTS + 1 = [1, 5287, 10570, ..., 163837]
#   long-tailed  SLOTS + 2 = [2, 5288, 10571, ..., 163838]
SLOTS = 3 * evenly_spaced_token_ids(num_ids=32, vocab_size=utils.VOCAB_SIZE // 3)


@pytest.mark.parametrize(("params", "request_kwargs"), NO_PROCESSOR_CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.use_device
def test_each_row_follows_its_own_logits(params, request_kwargs, dtype):
    """Shapes on disjoint token ids, so a row mix-up samples zero-probability tokens."""
    rows = torch.full((3, utils.VOCAB_SIZE), torch.finfo(dtype).min)
    rows[0, SLOTS] = torch.linspace(0.0, 0.5, 32)  # flat
    rows[1, SLOTS + 1] = torch.cat(
        [torch.tensor([6.0]), torch.linspace(0.0, 1.875, 31)]
    )  # peaked
    rows[2, 2::3] = logits_from_weights(  # long-tailed
        weights=range(1, 33), vocab_size=utils.VOCAB_SIZE // 3, dtype=torch.float32
    )
    rows = rows.to(dtype)
    shape = torch.arange(ROWS) * len(rows) // ROWS  # 86, 85 and 85 rows
    expected = expected_probs(
        logits=rows,
        params=[params] * len(rows),
        top_k_top_p=npu_top_k_top_p,
        **request_kwargs,
    )

    samples = sample(logits=rows[shape], params=[params] * ROWS, **request_kwargs)

    for s, probs in enumerate(expected):
        assert_samples_match(samples=samples[:, shape == s], probs=probs)


@pytest.mark.use_device
def test_structured_output_mask_with_top_p_min_p():
    """A token masked to -inf must never come back, whatever the filters keep."""
    row = logits_from_weights(weights=range(1, 33))
    row[[WEIGHTED[31], WEIGHTED[30], *range(WEIGHTED[0] + 1, WEIGHTED[1])]] = float(
        "-inf"
    )
    params = SamplingParams(top_p=0.9, min_p=0.05)
    expected = expected_probs(logits=row.unsqueeze(0), params=[params])[0]

    samples = sample(logits=row.expand(ROWS, -1), params=[params] * ROWS)

    assert_samples_match(samples=samples, probs=expected)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.use_device
def test_mixed_batch_keeps_each_row_to_its_own_params(dtype):
    """One op call serves the mixed batch, greedy rows as top_k=1. Each row must
    keep its own distribution."""
    weighted_row = logits_from_weights(weights=range(1, 33), dtype=dtype)
    groups = [
        (
            near_tied_logits(
                top_token=WEIGHTED[20], second_token=WEIGHTED[5], dtype=dtype
            ),
            SamplingParams(temperature=0.0),
        ),
        (weighted_row, SamplingParams(temperature=1.0)),
        (weighted_row, SamplingParams(temperature=0.7, top_k=8)),
        (weighted_row, SamplingParams(temperature=1.2, top_p=0.7)),
        (
            weighted_row,
            SamplingParams(
                presence_penalty=0.5,
                frequency_penalty=0.3,
                repetition_penalty=1.2,
                top_p=0.9,
            ),
        ),
        (
            weighted_row,
            SamplingParams(
                temperature=0.8, min_p=0.05, logit_bias={WEIGHTED[31]: -100.0}
            ),
        ),
    ]
    # Only the penalized group reads the history.
    history: dict[str, Any] = {
        "prompt_token_ids": [WEIGHTED[29]],
        "output_token_ids": [WEIGHTED[31], WEIGHTED[30], WEIGHTED[30]],
    }
    per_group = ROWS // len(groups)
    logits = torch.stack([row for row, _ in groups for _ in range(per_group)])
    params = [p for _, p in groups for _ in range(per_group)]
    expected = expected_probs(
        logits=torch.stack([row for row, _ in groups]),
        params=[p for _, p in groups],
        **history,
    )

    samples = sample(
        logits=logits,
        params=params,
        **history,
    )

    for g, probs in enumerate(expected):
        assert_samples_match(
            samples=samples[:, g * per_group : (g + 1) * per_group], probs=probs
        )


@pytest.mark.use_device
def test_padded_bucket_keeps_live_rows_to_their_params():
    """Padding rows past the requests must not change any live row's
    distribution."""
    weighted_row = logits_from_weights(weights=range(1, 33))
    groups = [
        (
            near_tied_logits(top_token=WEIGHTED[20], second_token=WEIGHTED[5]),
            SamplingParams(temperature=0.0),
        ),
        (weighted_row, SamplingParams(temperature=1.5, min_p=0.3)),
        (weighted_row, SamplingParams(logit_bias={WEIGHTED[0]: 4.0}, top_k=8)),
    ]
    per_group = 64
    num_reqs = per_group * len(groups)
    assert num_reqs < ROWS
    params = [p for _, p in groups for _ in range(per_group)]
    logits = torch.stack(
        [row for row, _ in groups for _ in range(per_group)]
        + [weighted_row] * (ROWS - num_reqs)
    )
    expected = expected_probs(
        logits=torch.stack([row for row, _ in groups]),
        params=[p for _, p in groups],
    )

    samples = sample(logits=logits, params=params)

    assert samples.shape[1] == num_reqs
    for g, probs in enumerate(expected):
        assert_samples_match(
            samples=samples[:, g * per_group : (g + 1) * per_group], probs=probs
        )


########################### pairwise exact sampling ###########################
# Four candidates, the rest far below. The parameters pick the winner. Under
# any penalties, A stays at least 1 away from B and C.
A = WEIGHTED[31]  # 9.0, in the history for the penalties; the allow-list drops it
B = WEIGHTED[0]  # 8.0, min_tokens' stop token; the grammar drops it
C = WEIGHTED[16]  # 1.0, the bias lifts it to the top; bad words drop it
D = WEIGHTED[8]  # -4.0, nothing drops it
# History for the penalties, two outputs short of min_tokens=4.
EXACT_HISTORY: dict[str, Any] = {"prompt_token_ids": [A], "output_token_ids": [A, A]}


def exact_logits(structured: bool, dtype: torch.dtype) -> torch.Tensor:
    row = torch.full((utils.VOCAB_SIZE,), -30.0, dtype=dtype)
    row[[A, B, C, D]] = torch.tensor([9.0, 8.0, 1.0, -4.0], dtype=dtype)
    if structured:
        row[B] = float("-inf")
    return row


def exact_case(
    id: str,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    presence: bool = False,
    frequency: bool = False,
    repetition: bool = False,
    logit_bias: bool = False,
    allowed: bool = False,
    bad_words: bool = False,
    min_tokens: bool = False,
    structured: bool = False,
    mixed: bool = False,
):
    params = SamplingParams(
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=2.0 if presence else 0.0,
        frequency_penalty=2.0 if frequency else 0.0,
        repetition_penalty=1.5 if repetition else 1.0,
        logit_bias={C: 12.0} if logit_bias else None,
        allowed_token_ids=[B, C, D] if allowed else None,
        min_tokens=4 if min_tokens else 0,
        stop_token_ids=[B] if min_tokens else None,
        _bad_words_token_ids=[[C]] if bad_words else None,
    )
    return pytest.param(params, structured, mixed, id=id)


# Every pair of parameters meets in some row, on and off. A random row leaves
# only the winner by top_k=1, top_p=0.5 or min_p=0.5.
EXACT_CASES = [
    exact_case(
        "random_A_drops_B_C",
        temperature=1.3,
        top_k=1,
        presence=True,
        frequency=True,
        repetition=True,
        bad_words=True,
        min_tokens=True,
        structured=True,
        mixed=True,
    ),
    exact_case(
        "greedy_B_drops_A_C", min_p=0.5, logit_bias=True, allowed=True, bad_words=True
    ),
    exact_case(
        "greedy_C_drops_A_B",
        top_k=1,
        top_p=0.5,
        frequency=True,
        repetition=True,
        allowed=True,
        min_tokens=True,
    ),
    exact_case(
        "random_A_drops_B",
        temperature=0.7,
        top_k=1,
        top_p=0.5,
        min_p=0.5,
        presence=True,
        structured=True,
        mixed=True,
    ),
    exact_case(
        "random_C_lifted_drops_A_B",
        temperature=1.3,
        top_p=0.5,
        presence=True,
        repetition=True,
        logit_bias=True,
        allowed=True,
        min_tokens=True,
        mixed=True,
    ),
    exact_case(
        "greedy_A_drops_B_C",
        top_p=0.5,
        frequency=True,
        logit_bias=True,
        bad_words=True,
        structured=True,
        mixed=True,
    ),
    exact_case(
        "random_C_drops_A_B",
        temperature=0.7,
        min_p=0.5,
        frequency=True,
        repetition=True,
        allowed=True,
        structured=True,
    ),
    exact_case(
        "greedy_C_lifted_drops_B",
        top_k=1,
        min_p=0.5,
        presence=True,
        logit_bias=True,
        min_tokens=True,
    ),
]


@pytest.mark.parametrize(("params", "structured", "mixed"), EXACT_CASES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.use_device
def test_sample_only_the_winner(params, structured, mixed, dtype):
    """Where the parameters leave one candidate, every draw must be it. A mixed
    row shares the batch with a row of the opposite kind."""
    row = exact_logits(structured=structured, dtype=dtype)
    if params.temperature == 0.0:
        sibling = SamplingParams(temperature=1.0, top_k=1)
    else:
        sibling = SamplingParams(temperature=0.0)
    groups = [params, sibling] if mixed else [params]
    per_group = ROWS // len(groups)
    expected = expected_probs(
        logits=row.expand(len(groups), -1), params=groups, **EXACT_HISTORY
    )

    samples = sample(
        logits=row.expand(ROWS, -1),
        params=[p for p in groups for _ in range(per_group)],
        launches=2,
        **EXACT_HISTORY,
    )

    for g, probs in enumerate(expected):
        winners = probs.nonzero().flatten().tolist()
        assert len(winners) == 1, f"group {g} keeps {winners}, not one token"
        group = samples[:, g * per_group : (g + 1) * per_group]
        assert (group == winners[0]).all(), group.unique().tolist()


def test_a_spent_thinking_budget_forces_the_reasoning_end_before_the_graph(logits):
    # Two reasoning tokens after the start marker 6 spend a budget of 2.
    config = make_reasoning_config(start=[6], end=[7, 5], natural_end=[3])
    params = SamplingParams(temperature=0.0, thinking_token_budget=2)
    sampler = _graphs_only(_sampler(*[params] * NUM_REQS, reasoning_config=config))
    req_states = sampler.req_states
    req_states.all_token_ids.np[:, :6] = [0, 0, 0, 6, 4, 4]
    req_states.prompt_len.np[:] = 3
    req_states.total_len.np[:] = 6
    sampling_kwargs = make_sampling_kwargs(
        [5] * NUM_REQS, [1] * NUM_REQS, [3] * NUM_REQS
    )
    sampled = (
        sampler(logits.clone(), **sampling_kwargs).sampled_token_ids.view(-1).cpu()
    )
    assert sampled.tolist() == [7] * NUM_REQS
