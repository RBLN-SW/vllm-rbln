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

# The verification runs eager torch ops on whichever device its logits are on,
# so these use host tensors.

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams

from tests.vllm.v1.worker.sample.utils import assert_samples_match
from tests.vllm.v1.worker.utils import ForceTarget
from vllm_rbln.v1.worker.sample.sampler import Sampler
from vllm_rbln.v1.worker.spec_decode.rejection_sampler import RejectionSampler
from vllm_rbln.v1.worker.states import RequestState

VOCAB = 8
K = 2  # drafts a request at most
PROMPT = [0, 0, 0]


def _verify(
    params: list[SamplingParams],
    drafts: list[list[int]],
    logits,
    synthetic=None,
    **sampler_kwargs,
):
    """Each request has a 3-token prompt and one sampled token, 1, at position
    3, and verifies `drafts`, which the runner wrote into its history after
    it. `logits` holds a row per draft and a bonus row, request by request."""
    num_reqs = len(params)
    req_states = RequestState(num_reqs, 16, VOCAB, torch.device("cpu"))
    sampler = Sampler(num_reqs, VOCAB, "cpu", req_states, **sampler_kwargs)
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
    )
    verifier = RejectionSampler(sampler, K, synthetic)
    out = verifier(torch.tensor(logits, dtype=torch.float), batch)
    sampled = out.sampled_token_ids.tolist()
    return [row[:n] for row, n in zip(sampled, out.num_sampled.tolist())], out


def _peaked(*tokens: int) -> list[list[float]]:
    rows = [[0.0] * VOCAB for _ in tokens]
    for row, token in zip(rows, tokens):
        row[token] = 5.0
    return rows


GREEDY = SamplingParams(temperature=0.0)


def test_greedy_accepts_drafts_up_to_the_first_other_argmax():
    # Request 0 accepts 3, then emits the argmax 6 for its draft 5; request 1
    # verifies nothing and samples its bonus row.
    tokens, out = _verify([GREEDY, GREEDY], [[3, 5], []], _peaked(3, 6, 2, 4))
    assert tokens == [[3, 6], [4]]
    assert out.num_rejected.tolist() == [1, 0]


def test_an_all_accepted_run_takes_the_bonus_token():
    tokens, out = _verify([GREEDY], [[3, 5]], _peaked(3, 5, 1))
    assert tokens == [[3, 5, 1]]
    assert out.num_rejected.tolist() == [0]


def test_synthetic_rates_decide_acceptance_whatever_the_target_says():
    # Every first draft is accepted and every second rejected, though no draft
    # is its row's argmax; the row after the accepted run samples the target.
    rates = np.array([1.0, 0.0], dtype=np.float32)
    tokens, out = _verify(
        [GREEDY] * 3, [[3, 5], [6], []], _peaked(2, 1, 7, 4, 0, 5), synthetic=rates
    )
    assert tokens == [[3, 1], [6, 0], [5]]
    assert out.num_rejected.tolist() == [1, 0, 0]


def test_a_random_row_rejects_an_impossible_draft_for_another_token():
    logits = [[0.0] * VOCAB, [0.0] * VOCAB]
    logits[0][4] = float("-inf")
    params = SamplingParams(temperature=1.0)
    for _ in range(32):
        tokens, _ = _verify([params], [[4]], logits)
        assert len(tokens[0]) == 1 and tokens[0][0] != 4


def test_a_random_row_accepts_a_certain_draft():
    logits = [[-100.0] * VOCAB, [0.0] * VOCAB]
    logits[0][4] = 100.0
    params = SamplingParams(temperature=1.0)
    for _ in range(32):
        tokens, _ = _verify([params], [[4]], logits)
        assert tokens[0][0] == 4 and len(tokens[0]) == 2


def test_a_random_row_accepts_by_the_draft_s_probability_and_else_draws_the_rest():
    # The target puts 3/4 on the draft 2 and 1/4 on 5: about 300 of 400 accept,
    # and a rejection never emits the draft it rejected.
    logits = [[float("-inf")] * VOCAB, [0.0] * VOCAB]
    logits[0][2], logits[0][5] = float(np.log(3.0)), 0.0
    params = SamplingParams(temperature=1.0)
    torch.manual_seed(0)
    np.random.seed(0)
    results = [_verify([params], [[2]], logits)[0][0] for _ in range(400)]
    accepted = sum(len(tokens) == 2 for tokens in results)
    assert 260 <= accepted <= 340
    assert all(tokens == [5] for tokens in results if len(tokens) == 1)


def test_a_row_penalizes_the_drafts_before_it():
    # Row 1 follows draft 2, so 2 is in its output once: 5 - 2 falls under 4.
    # Row 0 is before the draft and keeps 2.
    params = SamplingParams(temperature=0.0, frequency_penalty=2.0)
    logits = [[0.0] * VOCAB, [0.0] * VOCAB]
    logits[0][2] = 5.0
    logits[1][2], logits[1][4] = 5.0, 4.0
    tokens, _ = _verify([params], [[2]], logits)
    assert tokens == [[2, 4]]


def _ranked(*rows: tuple[int, int]) -> list[list[float]]:
    """A logit row per (best, runner-up) pair."""
    logits = [[0.0] * VOCAB for _ in rows]
    for row, (best, second) in zip(logits, rows):
        row[best], row[second] = 5.0, 4.0
    return logits


@pytest.mark.parametrize(("min_tokens", "tokens"), [(3, [6, 6]), (2, [6, 5, 4])])
def test_min_tokens_hold_back_a_stop_token_by_the_row_s_own_position(
    min_tokens, tokens
):
    # One output token, 1, before the window: row j emits output token j + 2.
    params = SamplingParams(temperature=0.0, min_tokens=min_tokens, stop_token_ids=[5])
    sampled, _ = _verify([params], [[6, 5]], _ranked((6, 2), (5, 6), (4, 2)))
    assert sampled == [tokens]


def test_bad_words_follow_the_drafts_before_the_row():
    params = SamplingParams(temperature=0.0)
    # What update_from_tokenizer derives from `bad_words`: 1 is banned after 7.
    params._bad_words_token_ids = [[7, 1]]
    sampled, _ = _verify([params], [[7, 1]], _ranked((7, 2), (1, 2), (3, 2)))
    assert sampled == [[7, 2]]


def test_allowed_token_ids_bound_every_row():
    params = SamplingParams(temperature=0.0, allowed_token_ids=[2, 6])
    sampled, _ = _verify([params], [[6, 3]], _ranked((6, 2), (3, 2), (3, 6)))
    assert sampled == [[6, 2]]


def test_a_seeded_verification_repeats():
    params = SamplingParams(temperature=1.0, seed=7)
    flat = [[0.0] * VOCAB for _ in range(4)]
    first, _ = _verify([params], [[1, 2, 3]], flat)
    assert all(_verify([params], [[1, 2, 3]], flat)[0] == first for _ in range(4))


def test_top_k_and_top_p_take_no_triton_kernel(triton_importable):
    params = [
        SamplingParams(temperature=1.0, top_k=1),
        SamplingParams(temperature=1.0, top_p=0.1),
    ]
    sampled, _ = _verify(params, [[2], [3]], _peaked(2, 4) + _peaked(3, 5))
    assert sampled == [[2, 4], [3, 5]]


def test_logprobs_cover_every_row_of_a_request():
    params = SamplingParams(temperature=0.0, logprobs=1)
    _, out = _verify([params, params], [[3, 5], []], _peaked(3, 6, 2, 4))
    assert out.logprobs_tensors.cu_num_generated_tokens == [0, 3, 4]
    # Column 0 is the token each row emitted; past a request's tokens, 0.
    assert out.logprobs_tensors.logprob_token_ids[:, 0].tolist() == [3, 6, 0, 4]


def test_a_custom_processor_sees_each_verified_row_at_its_position():
    # Forcing 7 on request 0 rejects its first draft, which its row would
    # otherwise accept.
    forced = SamplingParams(temperature=0.0, extra_args={"target_token": 7})
    custom = ForceTarget(None, SimpleNamespace(max_num_reqs=2))
    tokens, _ = _verify(
        [forced, GREEDY],
        [[3, 5], []],
        _peaked(3, 5, 2, 4),
        custom_logits_processors=[custom],
    )
    assert tokens == [[7], [4]]
    ctx = custom.ctx
    assert ctx is not None
    assert ctx.expanded_idx_mapping.tolist() == [0, 0, 0, 1]
    assert ctx.expanded_local_pos.tolist() == [0, 1, 2, 0]
    assert ctx.pos.tolist() == [3, 4, 5, 3]
    assert ctx.input_ids.tolist() == [1, 3, 5, 1]
    assert ctx.seq_lens_upper_bound_np.tolist() == [6, 4]


def test_a_random_row_emits_tokens_by_the_target_distribution():
    # Accepted or recovered, the first token a draft row emits follows the
    # target, here with the draft on its likeliest token.
    target = torch.tensor([0.0, 1.0, 2.0, 0.5, -1.0, 1.5, 0.0, -0.5])
    params = SamplingParams(temperature=1.0)
    num_reqs = 256
    logits = [target.tolist(), [0.0] * VOCAB] * num_reqs
    samples = [
        tokens[0]
        for _ in range(16)
        for tokens in _verify([params] * num_reqs, [[2]] * num_reqs, logits)[0]
    ]
    assert_samples_match(torch.tensor(samples), target.softmax(dim=-1))


@pytest.mark.parametrize("draft", [0, 1])
def test_compiled_greedy_verification_keeps_small_logit_differences(monkeypatch, draft):
    from vllm_rbln.v1.worker.spec_decode.rbln_rejection_sampler import (
        rbln_rejection_sample,
    )

    logits = torch.tensor([[0.0, 0.001]], dtype=torch.bfloat16)
    assert logits.softmax(-1)[0, 0] == logits.softmax(-1)[0, 1]
    monkeypatch.setattr(torch.ops.rbln, "argmax", lambda x: x.argmax(-1))

    def reject(drafts, probs, counts, top_k, top_p):
        chosen = probs.argmax(-1).view(1, 1).int()
        accepted = (drafts.view(1, 1) == chosen).int().sum(-1)
        return chosen, accepted

    monkeypatch.setattr(torch.ops.rbln, "rejection_sample", reject)
    result = rbln_rejection_sample(
        torch.tensor([draft]),
        logits,
        torch.tensor([1]),
        torch.tensor([1]),
        None,
        torch.ones(1),
        torch.tensor([[draft]]),
        torch.tensor([[0]]),
        torch.tensor([1]),
        all_greedy=True,
    )
    assert result.tolist() == ([[1, 0]] if draft == 1 else [[1, -1]])


def test_greedy_warmup_covers_a_presampled_bonus():
    from vllm_rbln.v1.worker.spec_decode.rbln_rejection_sampler import (
        RBLNRejectionSampler,
    )

    verifier = object.__new__(RBLNRejectionSampler)
    verifier.sampler = SimpleNamespace(
        device=torch.device("cpu"), _fused=None, warm_up=lambda logits: None
    )
    verifier.max_num_reqs = 2
    verifier.num_speculative_steps = 3
    verifier.synthetic_conditional_rates = None
    calls = []

    def graph(*args, all_greedy=False):
        calls.append((args[7] is not None, all_greedy))

    verifier._graph = graph
    verifier.warm_up(8, torch.bfloat16)
    assert set(calls) == {(False, False), (False, True), (True, False), (True, True)}
