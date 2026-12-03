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
from unittest.mock import Mock

import pytest
import torch
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_rbln.v1.sample import rbln_rejection_sampler as module
from vllm_rbln.v1.sample.ops.top_k_top_p import (
    GREEDY_TOP_K,
    GREEDY_TOP_P,
    build_op_top_k_top_p,
)
from vllm_rbln.v1.sample.rbln_logits_processor import build_rbln_logitsprocs
from vllm_rbln.v1.sample.rbln_rejection_sampler import (
    GREEDY_TEMPERATURE,
    PLACEHOLDER_TOKEN_ID,
    RBLNRejectionSampler,
    RBLNRejectionSamplerImpl,
)
from vllm_rbln.v1.sample.rbln_sampler import RBLNSampler
from vllm_rbln.v1.worker.rbln_model_runner import _pad_sampling_metadata

from .utils import VOCAB_SIZE as LARGE_VOCAB_SIZE
from .utils import build_input_batch

DEVICE = torch.device("cpu")
VOCAB_SIZE = 8
NUM_SPEC_TOKENS = 2


def make_sampling_metadata(
    temperature: torch.Tensor | None,
    all_greedy: bool,
    all_random: bool,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
) -> SamplingMetadata:
    """Build a SamplingMetadata carrying only the fields this impl reads.

    Unlike the helper in test_torch_rejection_sampler, this one allows a mixed
    batch (`all_greedy` and `all_random` both False).
    """
    return SamplingMetadata(
        temperature=temperature,
        all_greedy=all_greedy,
        all_random=all_random,
        top_p=top_p,
        top_k=top_k,
        generators={},
        max_num_logprobs=None,
        no_penalties=True,
        prompt_token_ids=None,
        frequency_penalties=torch.tensor([]),
        presence_penalties=torch.tensor([]),
        repetition_penalties=torch.tensor([]),
        output_token_ids=[],
        allowed_token_ids_mask=None,
        bad_words_token_ids={},
        logitsprocs=LogitsProcessors(),
    )


@pytest.fixture
def impl(monkeypatch) -> RBLNRejectionSamplerImpl:
    monkeypatch.setattr(module, "compile_sampler", lambda target, _: target)
    return RBLNRejectionSamplerImpl(
        compile_context=Mock(),
        num_spec_tokens=NUM_SPEC_TOKENS,
    )


########################### build_op_top_k_top_p ###########################
def test_all_greedy_is_rejected():
    metadata = make_sampling_metadata(
        temperature=None,
        all_greedy=True,
        all_random=False,
    )

    with pytest.raises(AssertionError):
        build_op_top_k_top_p(metadata, 3, VOCAB_SIZE, DEVICE)


def test_all_random_pure_multinomial():
    metadata = make_sampling_metadata(
        temperature=torch.tensor([1.0, 2.0]),
        all_greedy=False,
        all_random=True,
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 2, VOCAB_SIZE, DEVICE)

    # Pure multinomial: no filter, so the compiler runs the multinomial kernel.
    assert top_k is None
    assert top_p is None


def test_all_random_top_k_only():
    metadata = make_sampling_metadata(
        temperature=torch.tensor([1.0, 2.0]),
        all_greedy=False,
        all_random=True,
        top_k=torch.tensor([3, VOCAB_SIZE], dtype=torch.int32),
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 2, VOCAB_SIZE, DEVICE)

    assert top_k is metadata.top_k
    assert top_p is None


def test_all_random_top_p_only():
    metadata = make_sampling_metadata(
        temperature=torch.tensor([1.0, 2.0]),
        all_greedy=False,
        all_random=True,
        top_p=torch.tensor([0.9, 1.0], dtype=torch.float32),
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 2, VOCAB_SIZE, DEVICE)

    assert top_k is None
    assert top_p is metadata.top_p


def test_all_random_top_k_and_top_p():
    metadata = make_sampling_metadata(
        temperature=torch.tensor([1.0, 2.0]),
        all_greedy=False,
        all_random=True,
        top_k=torch.tensor([3, VOCAB_SIZE], dtype=torch.int32),
        top_p=torch.tensor([0.9, 1.0], dtype=torch.float32),
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 2, VOCAB_SIZE, DEVICE)

    assert top_k is metadata.top_k
    assert top_p is metadata.top_p


def test_mixed_pure_multinomial():
    metadata = make_sampling_metadata(
        temperature=torch.tensor([2.0, 0.0]),
        all_greedy=False,
        all_random=False,
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 2, VOCAB_SIZE, DEVICE)

    assert torch.equal(
        top_k, torch.tensor([VOCAB_SIZE, GREEDY_TOP_K], dtype=torch.int32)
    )
    assert top_p is None


def test_mixed_top_k_only():
    metadata = make_sampling_metadata(
        temperature=torch.tensor([0.0, 1.0]),
        all_greedy=False,
        all_random=False,
        top_k=torch.tensor([VOCAB_SIZE, 3], dtype=torch.int32),
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 2, VOCAB_SIZE, DEVICE)

    assert torch.equal(top_k, torch.tensor([GREEDY_TOP_K, 3], dtype=torch.int32))
    assert top_p is None


def test_mixed_top_p_only():
    """A greedy row is encoded as `top_k == 1`, so `top_k` cannot be elided
    from a mixed batch even when no request uses top-k."""
    metadata = make_sampling_metadata(
        temperature=torch.tensor([0.0, 1.0]),
        all_greedy=False,
        all_random=False,
        top_p=torch.tensor([1.0, 0.9], dtype=torch.float32),
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 2, VOCAB_SIZE, DEVICE)

    assert torch.equal(
        top_k, torch.tensor([GREEDY_TOP_K, VOCAB_SIZE], dtype=torch.int32)
    )
    assert torch.equal(top_p, torch.tensor([GREEDY_TOP_P, 0.9], dtype=torch.float32))


def test_mixed_top_k_and_top_p():
    # Row 0 is greedy, and vLLM rewrites its params to the same values a random
    # request without top-k/top-p carries -- which is why the op cannot tell the
    # two apart from `sampling_metadata` alone.
    metadata = make_sampling_metadata(
        temperature=torch.tensor([0.0, 1.0, 2.0]),
        all_greedy=False,
        all_random=False,
        top_k=torch.tensor([VOCAB_SIZE, 4, VOCAB_SIZE], dtype=torch.int32),
        top_p=torch.tensor([1.0, 1.0, 0.9], dtype=torch.float32),
    )

    top_k, top_p = build_op_top_k_top_p(metadata, 3, VOCAB_SIZE, DEVICE)

    assert torch.equal(
        top_k, torch.tensor([GREEDY_TOP_K, 4, VOCAB_SIZE], dtype=torch.int32)
    )
    assert torch.equal(
        top_p, torch.tensor([GREEDY_TOP_P, 1.0, 0.9], dtype=torch.float32)
    )


def test_greedy_request_of_a_mixed_batch_carries_neutral_top_k_top_p():
    """The upstream contract the greedy detection rests on.

    vLLM hands a greedy request the values that disable both filters --
    `top_p=1.0` and `top_k=vocab_size` -- whatever the caller asked for, which is
    exactly what a random request without filters carries. Temperature is the
    only thing left that marks the row.
    """
    # The greedy request asks for both filters; the random ones are what make
    # vLLM materialize the per-request tensors for the whole batch.
    input_batch = build_input_batch(
        requests=[
            ("greedy", SamplingParams(temperature=0.0, top_k=4, top_p=0.5)),
            ("random_top_k", SamplingParams(temperature=1.0, top_k=4)),
            ("random_top_p", SamplingParams(temperature=1.0, top_p=0.9)),
        ],
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )

    metadata = input_batch.sampling_metadata
    greedy = input_batch.req_id_to_index["greedy"]

    assert not metadata.all_greedy
    assert not metadata.all_random
    assert metadata.top_k is not None
    assert metadata.top_p is not None
    assert metadata.top_k[greedy].item() == VOCAB_SIZE
    assert metadata.top_p[greedy].item() == 1.0
    assert metadata.temperature[greedy].item() == 0.0

    # Which is why the row has to be re-encoded before it reaches the op.
    top_k, top_p = build_op_top_k_top_p(
        metadata, input_batch.num_reqs, VOCAB_SIZE, DEVICE
    )
    assert top_k[greedy].item() == GREEDY_TOP_K
    assert top_p[greedy].item() == GREEDY_TOP_P


# Every kind of row the op can receive, and the (k, p) pair it must arrive with.
# `V` disables top-k and `1.0` disables top-p, so only the greedy row is rewritten.
ROW_KINDS = [
    ("greedy", SamplingParams(temperature=0.0), GREEDY_TOP_K, GREEDY_TOP_P),
    ("pure_random", SamplingParams(temperature=1.0), VOCAB_SIZE, 1.0),
    ("top_k_only", SamplingParams(temperature=1.0, top_k=3), 3, 1.0),
    ("top_p_only", SamplingParams(temperature=1.0, top_p=0.9), VOCAB_SIZE, 0.9),
    ("top_k_top_p", SamplingParams(temperature=1.0, top_k=2, top_p=0.8), 2, 0.8),
]


def test_every_row_kind_gets_its_own_top_k_top_p():
    """All five kinds in one batch, since the op reads k/p per row."""
    input_batch = build_input_batch(
        requests=[(name, params) for name, params, _, _ in ROW_KINDS],
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )

    top_k, top_p = build_op_top_k_top_p(
        input_batch.sampling_metadata, input_batch.num_reqs, VOCAB_SIZE, DEVICE
    )

    for name, _, expected_k, expected_p in ROW_KINDS:
        row = input_batch.req_id_to_index[name]
        assert top_k[row].item() == expected_k, name
        assert top_p[row].item() == pytest.approx(expected_p), name


########################### apply_sampling_constraints ###########################
def test_apply_sampling_constraints_leaves_all_greedy_logits_untouched(impl):
    logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    metadata = make_sampling_metadata(
        temperature=None,
        all_greedy=True,
        all_random=False,
    )

    out = impl.apply_sampling_constraints(
        logits.clone(),
        cu_num_draft_tokens=torch.tensor([1, 2]),
        sampling_metadata=metadata,
    )

    # The op resolves these rows to their argmax, so no host-side rewrite is
    # needed -- not even temperature scaling.
    assert torch.equal(out, logits)


def test_apply_sampling_constraints_leaves_mixed_batch_logits_untouched(impl):
    """Mixed batches are not scaled here either -- the NPU impl is a no-op."""
    logits = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    metadata = make_sampling_metadata(
        temperature=torch.tensor([0.0, 2.0]),
        all_greedy=False,
        all_random=False,
    )

    out = impl.apply_sampling_constraints(
        logits.clone(),
        cu_num_draft_tokens=torch.tensor([1, 2]),
        sampling_metadata=metadata,
    )

    assert torch.equal(out, logits)


########################### rejection_sample ###########################
def make_target_probs(argmax_token_ids: list[int]) -> torch.Tensor:
    """One row per draft position, peaked at the given token but far from
    one-hot: the argmax holds 0.4 of the mass and the rest is spread evenly."""
    num_tokens = len(argmax_token_ids)
    probs = torch.full(
        (num_tokens, VOCAB_SIZE),
        0.6 / (VOCAB_SIZE - 1),
        dtype=torch.float32,
    )
    for row, token_id in enumerate(argmax_token_ids):
        probs[row, token_id] = 0.4
    return probs


def run_rejection_sample(
    impl: RBLNRejectionSamplerImpl,
    draft_token_ids: list[int],
    target_argmax_token_ids: list[int],
    bonus_token_ids: list[int],
    metadata: SamplingMetadata,
    num_draft_tokens: list[int] | None = None,
    bonus_from_logits: bool = False,
    synthetic_conditional_rates: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the impl on a batch of drafts packed in `draft_token_ids` order.

    `num_draft_tokens` defaults to every request holding NUM_SPEC_TOKENS drafts.
    `bonus_from_logits` hands the graph bonus logits peaked at `bonus_token_ids`
    instead of the ids, the way a greedy step does.
    """
    if num_draft_tokens is None:
        num_draft_tokens = [NUM_SPEC_TOKENS] * (len(draft_token_ids) // NUM_SPEC_TOKENS)
    return impl.rejection_sample(
        draft_token_ids=torch.tensor(draft_token_ids, dtype=torch.int32),
        num_draft_tokens=num_draft_tokens,
        max_spec_len=NUM_SPEC_TOKENS,
        cu_num_draft_tokens=torch.cumsum(
            torch.tensor(num_draft_tokens, dtype=torch.int32), dim=0
        ),
        draft_probs=None,
        target_logits=make_target_probs(target_argmax_token_ids),
        bonus_token_ids=None
        if bonus_from_logits
        else torch.tensor(bonus_token_ids, dtype=torch.int64).unsqueeze(-1),
        sampling_metadata=metadata,
        synthetic_mode=synthetic_conditional_rates is not None,
        synthetic_conditional_rates=synthetic_conditional_rates,
        bonus_logits=make_target_probs(bonus_token_ids) if bonus_from_logits else None,
    )


@pytest.mark.parametrize("trial", range(10))
def test_greedy_rows_accept_exactly_the_target_argmax(impl, trial):
    """A greedy row accepts iff its draft is the target argmax, and recovers the
    argmax at the first mismatch.

    `target_probs` puts only 0.4 on the argmax, so a row treated as random would
    diverge from this expectation within a few trials.
    """
    metadata = make_sampling_metadata(
        # Row 0 greedy, row 1 greedy, row 2 random.
        temperature=torch.tensor([0.0, 0.0, 1.0]),
        all_greedy=False,
        all_random=False,
        # The greedy rows carry the params vLLM assigns them, so only the
        # temperature marks them as greedy.
        top_k=torch.tensor([VOCAB_SIZE, VOCAB_SIZE, 1], dtype=torch.int32),
        top_p=torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32),
    )

    output = run_rejection_sample(
        impl,
        # Row 0 matches both argmaxes; row 1 mismatches at position 1; row 2
        # (random, top_k=1) matches both argmaxes.
        draft_token_ids=[3, 5, 2, 4, 6, 1],
        target_argmax_token_ids=[3, 5, 2, 7, 6, 1],
        bonus_token_ids=[10, 11, 12],
        metadata=metadata,
    )

    expected = torch.tensor(
        [
            [3, 5, 10],  # all accepted -> bonus token
            [2, 7, PLACEHOLDER_TOKEN_ID],  # accept one, then recover the argmax
            [6, 1, 12],  # top_k=1 row behaves like the greedy rows
        ],
        dtype=torch.int32,
    )
    assert torch.equal(output, expected)


def test_greedy_bonus_token_is_the_argmax_of_its_logits(impl):
    """A greedy step hands the graph the bonus rows' logits; their argmax lands
    where the bonus token id would."""
    metadata = make_sampling_metadata(
        temperature=None,
        all_greedy=True,
        all_random=False,
    )

    output = run_rejection_sample(
        impl,
        # Row 0 matches both argmaxes; row 1 mismatches at position 1.
        draft_token_ids=[3, 5, 2, 4],
        target_argmax_token_ids=[3, 5, 2, 7],
        bonus_token_ids=[6, 1],
        metadata=metadata,
        bonus_from_logits=True,
    )

    expected = torch.tensor(
        [
            [3, 5, 6],  # all accepted -> the bonus row's argmax
            [2, 7, PLACEHOLDER_TOKEN_ID],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(output, expected)


def test_requests_with_fewer_drafts_than_the_padded_length(impl):
    """A request may bring fewer drafts than `num_spec_tokens`, which the impl
    pads to. Its bonus token then lands right after its own last draft."""
    metadata = make_sampling_metadata(
        temperature=None,
        all_greedy=True,
        all_random=False,
    )

    output = run_rejection_sample(
        impl,
        draft_token_ids=[3, 2, 4],
        target_argmax_token_ids=[3, 2, 7],
        bonus_token_ids=[10, 11],
        metadata=metadata,
        num_draft_tokens=[1, 2],
    )

    expected = torch.tensor(
        [
            # One draft, accepted -> bonus token at column 1, not at column 2.
            [3, 10, PLACEHOLDER_TOKEN_ID],
            [2, 7, PLACEHOLDER_TOKEN_ID],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(output, expected)


def test_random_step_draws_the_bonus_token_in_the_graph(impl):
    """A random step hands the graph the bonus rows' logits too, and the graph
    draws the bonus token under the row's own temperature, top_k and top_p.

    Row 0 is a greedy request of the mixed batch (top_k == 1), so it must land
    on its argmax every time. Row 1 spreads its mass over two tokens and must
    reach both across the draws: an argmax would only ever pick the first.
    """
    metadata = make_sampling_metadata(
        temperature=torch.tensor([GREEDY_TEMPERATURE, 1.0]),
        all_greedy=False,
        all_random=False,
        top_k=torch.tensor([GREEDY_TOP_K, VOCAB_SIZE], dtype=torch.int32),
        top_p=torch.tensor([GREEDY_TOP_P, 1.0]),
    )
    bonus_logits = torch.full((2, VOCAB_SIZE), -100.0)
    bonus_logits[0, 6] = 0.0
    bonus_logits[0, 1] = -1.0
    bonus_logits[1, 2] = 0.0
    bonus_logits[1, 5] = 0.0
    # Peaked hard enough that every draft is accepted, so the bonus slot is
    # always filled.
    target_logits = make_target_probs([3, 5, 2, 4]) * 100

    torch.manual_seed(0)
    drawn = set()
    for _ in range(32):
        output = impl.rejection_sample(
            draft_token_ids=torch.tensor([3, 5, 2, 4], dtype=torch.int32),
            num_draft_tokens=[2, 2],
            max_spec_len=NUM_SPEC_TOKENS,
            cu_num_draft_tokens=torch.tensor([2, 4], dtype=torch.int32),
            draft_probs=None,
            target_logits=target_logits,
            bonus_token_ids=None,
            sampling_metadata=metadata,
            bonus_logits=bonus_logits,
        )
        assert torch.equal(
            output[:, :2], torch.tensor([[3, 5], [2, 4]], dtype=torch.int32)
        )
        assert int(output[0, 2]) == 6
        drawn.add(int(output[1, 2]))
    assert drawn == {2, 5}


@pytest.mark.use_device
@pytest.mark.parametrize(
    "method",
    [
        {"rejection_sample_method": "standard"},
        {
            "rejection_sample_method": "synthetic",
            "synthetic_acceptance_rates": [1.0] * NUM_SPEC_TOKENS,
        },
    ],
    ids=["standard", "synthetic"],
)
# 0.01 is sharp enough that a random draw always lands on the argmax.
@pytest.mark.parametrize("temperature", [0.0, 0.01], ids=["greedy", "random"])
def test_fused_penalties_follow_the_drafts(method, temperature):
    """The graph penalizes each row for the drafts it follows."""
    device = current_platform.device_type
    params = [
        SamplingParams(temperature=temperature, repetition_penalty=1.3),
        SamplingParams(temperature=temperature, frequency_penalty=2.0),
    ]
    batch = build_input_batch(
        [(str(i), p) for i, p in enumerate(params)],
        device=device,
        prompt_token_ids=[11, 4000, 9000],
        output_token_ids=[4000, 77],
    )
    drafts = [[555, 600], [800]]
    for spec_token_ids, ids in zip(batch.spec_token_ids, drafts):
        spec_token_ids.extend(ids)
    # Per row: the argmax, then the token left once it is penalized.
    rows = [(4000, 555), (555, 600), (4000, 800), (600, 700), (800, 900)]
    logits = torch.full((len(rows), LARGE_VOCAB_SIZE), -2.0)
    for row, (first, second) in enumerate(rows):
        logits[row, first] = 5.0
        logits[row, second] = 4.5
    metadata = SpecDecodeMetadata.make_dummy(drafts, torch.device(device))
    metadata.target_logits_indices = torch.arange(3, device=device)
    metadata.bonus_logits_indices = torch.arange(3, 5, device=device)

    sampler = RBLNRejectionSampler(
        RBLNSampler(fused_sampling=True),
        spec_config=SimpleNamespace(num_speculative_tokens=NUM_SPEC_TOKENS, **method),
        use_rbln_sampler=True,
    )
    graph = Mock(wraps=sampler.impl._compiled_rejection_sample)
    sampler.impl._compiled_rejection_sample = graph
    output = sampler(
        metadata,
        None,
        logits.to(device, torch.bfloat16),
        batch.sampling_metadata,
        input_batch=batch,
    )

    # Twelve op inputs, then the plan's cidx and lanes.
    assert len(graph.call_args.args) == 14
    assert output.sampled_token_ids.cpu().tolist() == [
        [555, 600, 700],
        [800, 900, PLACEHOLDER_TOKEN_ID],
    ]


# ---------------------------------------------------------------------------
# Synthetic acceptance (rejection_sample_method="synthetic")
# ---------------------------------------------------------------------------

# The drafts miss the target argmax at both positions, so standard rejection
# would stop at position 0. Only a synthetic rate can accept them.
SYNTHETIC_DRAFTS = [3, 5]
SYNTHETIC_ARGMAX = [6, 7]


def run_synthetic(impl, rates: list[float]) -> torch.Tensor:
    """One greedy request drafting `SYNTHETIC_DRAFTS`, with 1 as its bonus token."""
    return run_rejection_sample(
        impl,
        draft_token_ids=SYNTHETIC_DRAFTS,
        target_argmax_token_ids=SYNTHETIC_ARGMAX,
        bonus_token_ids=[1],
        metadata=make_sampling_metadata(
            temperature=None, all_greedy=True, all_random=False
        ),
        synthetic_conditional_rates=torch.tensor(rates),
    )


# The synthetic count decides how far the row runs; the draft at the stop ends it.
@pytest.mark.parametrize(
    "rates,expected,rule",
    [
        (
            [1.0, 1.0],
            [[3, 5, 1]],
            "every position accepts, so the row runs on to its bonus token",
        ),
        (
            [1.0, 0.0],
            [[3, 5, PLACEHOLDER_TOKEN_ID]],
            "stopping past the op's own stop ends on position 1's draft, 5, "
            "not on the 6 the op drew at position 0",
        ),
        (
            [0.0, 1.0],
            [[3, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID]],
            "a rejection ends the run, so position 1 cannot accept on its own",
        ),
    ],
    ids=["accepts_every_position", "stops_after_the_op", "rejection_ends_the_run"],
)
def test_synthetic_rates_decide_the_row(impl, rates, expected, rule):
    assert run_synthetic(impl, rates).tolist() == expected, rule


def test_synthetic_row_ends_on_a_token_its_own_position_allows(impl):
    """A token drawn under one row's mask can be forbidden at another row."""
    allowed = [{3, 6}, {5, 7}, {1, 2}]
    logits = torch.full((3, VOCAB_SIZE), float("-inf"))
    for row, token_ids in enumerate(allowed):
        logits[row, list(token_ids)] = 0.0

    for _ in range(32):
        output = impl.rejection_sample(
            draft_token_ids=torch.tensor([3, 5], dtype=torch.int32),
            num_draft_tokens=[2],
            max_spec_len=NUM_SPEC_TOKENS,
            cu_num_draft_tokens=torch.tensor([2], dtype=torch.int32),
            draft_probs=None,
            target_logits=logits[:2].clone(),
            bonus_token_ids=None,
            sampling_metadata=make_sampling_metadata(
                temperature=torch.tensor([1.0]), all_greedy=False, all_random=True
            ),
            synthetic_mode=True,
            synthetic_conditional_rates=torch.tensor([1.0, 0.0]),
            bonus_logits=logits[2:].clone(),
        )
        assert output.tolist() == [[3, 5, PLACEHOLDER_TOKEN_ID]]


def test_synthetic_acceptance_is_capped_by_the_drafted_count(impl):
    """Every position accepts, so a request that drafted fewer tokens than the
    padded width must still stop at its own last draft and put its bonus there.
    The second row drafted the full width and is the control."""
    output = run_rejection_sample(
        impl,
        draft_token_ids=[3, 2, 4],
        target_argmax_token_ids=[6, 7, 7],
        bonus_token_ids=[10, 11],
        metadata=make_sampling_metadata(
            temperature=None, all_greedy=True, all_random=False
        ),
        num_draft_tokens=[1, 2],
        synthetic_conditional_rates=torch.ones(NUM_SPEC_TOKENS),
    )
    assert output.tolist() == [
        [3, 10, PLACEHOLDER_TOKEN_ID],
        [2, 4, 11],
    ]


@pytest.mark.parametrize(
    "draft_token_ids,expected",
    [
        ([3, VOCAB_SIZE], [[3, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID]]),
        # `rbln::rejection_sample` stops at position 0 as well, so its 6 belongs there.
        ([VOCAB_SIZE, 5], [[6, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID]]),
    ],
    ids=["second_draft", "first_draft"],
)
def test_synthetic_acceptance_stops_before_an_out_of_range_draft_id(
    impl, draft_token_ids, expected
):
    """The row ends on a token of the position it stops at."""
    output = run_rejection_sample(
        impl,
        draft_token_ids=draft_token_ids,
        target_argmax_token_ids=SYNTHETIC_ARGMAX,
        bonus_token_ids=[1],
        metadata=make_sampling_metadata(
            temperature=None, all_greedy=True, all_random=False
        ),
        synthetic_conditional_rates=torch.ones(NUM_SPEC_TOKENS),
    )
    assert output.tolist() == expected


########################### fixed graph input buffers ###########################
def test_gather_target_logits_lands_in_the_graphs_fixed_input(impl):
    """The gathered rows are the graph's own [B*K, V] input, so a padded step
    does not copy them a second time, and the input keeps its address."""
    logits = torch.randn(7, 16)
    indices = torch.tensor([0, 1, 3, 4, 6])
    out = impl.gather_target_logits(logits, indices, batch_size=3)
    assert torch.equal(out, logits[indices])
    buf = impl._graph_input_buffers[(3, 16, logits.dtype, logits.device)][
        "target_logits"
    ]
    assert buf.shape == (3 * NUM_SPEC_TOKENS, 16)
    assert out.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()

    again = impl.gather_target_logits(logits, torch.tensor([2, 5]), batch_size=3)
    assert again.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
    assert torch.equal(buf[:2], logits[[2, 5]])


def test_a_padded_step_writes_its_inputs_once(impl, monkeypatch):
    """With fewer than B*K drafts the op's inputs are filled with one copy each:
    no per-request draft write, and no second copy of logits that were
    gathered into the input already."""
    metadata = make_sampling_metadata(
        temperature=None, all_greedy=True, all_random=False
    )
    num_draft_tokens = [2, 0, 1]
    logits = make_target_probs([3, 5, 2])
    target_logits = impl.gather_target_logits(
        logits, torch.arange(3), batch_size=len(num_draft_tokens)
    )
    bufs = impl._buffers(3, logits.shape[-1], logits.dtype, logits.device)
    writes: list[torch.Tensor] = []
    orig_setitem = torch.Tensor.__setitem__

    def spy(self, index, value):
        if self is bufs["draft_per_batch"] or self is bufs["target_logits"]:
            writes.append(self)
        return orig_setitem(self, index, value)

    monkeypatch.setattr(torch.Tensor, "__setitem__", spy)
    output = impl.rejection_sample(
        draft_token_ids=torch.tensor([3, 5, 2], dtype=torch.int32),
        num_draft_tokens=num_draft_tokens,
        max_spec_len=NUM_SPEC_TOKENS,
        cu_num_draft_tokens=torch.tensor([2, 2, 3], dtype=torch.int32),
        draft_probs=None,
        target_logits=target_logits,
        bonus_token_ids=torch.tensor([[6], [7], [8]], dtype=torch.int64),
        sampling_metadata=metadata,
    )
    assert writes == []
    assert torch.equal(
        bufs["draft_per_batch"],
        torch.tensor(
            [[3, 5], [PLACEHOLDER_TOKEN_ID] * 2, [2, PLACEHOLDER_TOKEN_ID]],
            dtype=torch.int32,
        ),
    )
    assert output.tolist() == [
        [3, 5, 6],
        [7] + [PLACEHOLDER_TOKEN_ID] * 2,
        [2, 8, PLACEHOLDER_TOKEN_ID],
    ]


########################### host-side graph inputs ###########################
def test_host_temperature_fills_the_packed_layout_with_one_copy(impl, monkeypatch):
    """With the host copy of the per-request temperature, a step with fewer
    than B*K drafts expands it on the host: no eager device expand, padding
    rows carry 1.0, and greedy rows (temperature 0) carry 1.0 too."""
    metadata = make_sampling_metadata(
        temperature=torch.tensor([0.5, GREEDY_TEMPERATURE, 2.0]),
        all_greedy=False,
        all_random=False,
    )
    temperature_cpu = torch.tensor([0.5, GREEDY_TEMPERATURE, 2.0, 7.0])  # a stale row
    monkeypatch.setattr(
        module, "torch_expand_kernel", Mock(side_effect=AssertionError("device expand"))
    )
    num_draft_tokens = [2, 0, 1]
    logits = make_target_probs([3, 5, 2])
    bonus_logits = make_target_probs([6, 7, 1])
    output = impl.rejection_sample(
        draft_token_ids=torch.tensor([3, 5, 2], dtype=torch.int32),
        num_draft_tokens=num_draft_tokens,
        max_spec_len=NUM_SPEC_TOKENS,
        cu_num_draft_tokens=torch.tensor([2, 2, 3], dtype=torch.int32),
        draft_probs=None,
        target_logits=logits,
        bonus_token_ids=None,
        sampling_metadata=metadata,
        bonus_logits=bonus_logits,
        temperature_cpu=temperature_cpu,
    )
    bufs = impl._graph_input_buffers[(3, VOCAB_SIZE, logits.dtype, logits.device)]
    assert bufs["temperature"].tolist() == [0.5, 0.5, 2.0, 1.0, 1.0, 1.0]
    assert bufs["bonus_temperature"].tolist() == [0.5, 1.0, 2.0]
    assert output.shape == (3, NUM_SPEC_TOKENS + 1)


def test_host_temperature_matches_the_device_expand(impl):
    """Same graph inputs either way."""
    temperature = torch.tensor([0.5, 1.5, 2.0])
    kwargs = dict(
        draft_token_ids=torch.tensor([3, 5, 2], dtype=torch.int32),
        num_draft_tokens=[2, 0, 1],
        max_spec_len=NUM_SPEC_TOKENS,
        cu_num_draft_tokens=torch.tensor([2, 2, 3], dtype=torch.int32),
        draft_probs=None,
        target_logits=make_target_probs([3, 5, 2]),
        bonus_token_ids=None,
        sampling_metadata=make_sampling_metadata(
            temperature=temperature, all_greedy=False, all_random=True
        ),
        bonus_logits=make_target_probs([6, 7, 1]),
    )
    impl.rejection_sample(**kwargs)
    bufs = impl._graph_input_buffers[(3, VOCAB_SIZE, torch.float32, DEVICE)]
    device_way = (bufs["temperature"].clone(), bufs["bonus_temperature"].clone())
    bufs["temperature"].zero_()
    bufs["bonus_temperature"].zero_()
    impl.rejection_sample(**kwargs, temperature_cpu=temperature)
    assert torch.equal(bufs["temperature"], device_way[0])
    assert torch.equal(bufs["bonus_temperature"], device_way[1])


def test_a_padded_step_packs_the_drafts_with_one_write(impl, monkeypatch):
    """With fewer than B*K drafts, the per-request draft layout is built on the
    host and copied once: no per-request write into the graph's input."""
    metadata = make_sampling_metadata(
        temperature=None, all_greedy=True, all_random=False
    )
    logits = make_target_probs([3, 5, 2])
    writes: list[torch.Tensor] = []
    orig_setitem = torch.Tensor.__setitem__

    def spy(self, index, value):
        if self.shape == (3, NUM_SPEC_TOKENS) and self.dtype == torch.int32:
            writes.append(self)
        return orig_setitem(self, index, value)

    monkeypatch.setattr(torch.Tensor, "__setitem__", spy)
    output = impl.rejection_sample(
        draft_token_ids=torch.tensor([3, 5, 2], dtype=torch.int32),
        num_draft_tokens=[2, 0, 1],
        max_spec_len=NUM_SPEC_TOKENS,
        cu_num_draft_tokens=torch.tensor([2, 2, 3], dtype=torch.int32),
        draft_probs=None,
        target_logits=logits,
        bonus_token_ids=torch.tensor([[6], [7], [8]], dtype=torch.int64),
        sampling_metadata=metadata,
    )
    assert writes == []
    bufs = impl._graph_input_buffers[(3, VOCAB_SIZE, logits.dtype, logits.device)]
    assert bufs["draft_per_batch"].tolist() == [
        [3, 5],
        [PLACEHOLDER_TOKEN_ID] * 2,
        [2, PLACEHOLDER_TOKEN_ID],
    ]
    assert bufs["counts"].tolist() == [2, 0, 1]


# ---------------------------------------------------------------------------
# Decode windows: request r's rows start at r * (K+1), its bonus row after its
# drafts, so the logits reach the graph as the model returned them.
# ---------------------------------------------------------------------------

WINDOW = NUM_SPEC_TOKENS + 1


def greedy_window_step(vocab_size: int) -> dict:
    """Greedy requests whose drafts hit the edge cases of the accept count.

    `drawn` is the token each window row puts all its mass on. Draft id 0 is
    accepted and rejected, an id outside the vocab never matches, and a draw
    past a request's last draft, here the token id 0, must not extend its run.
    The last request drafted nothing.
    """
    return dict(
        params=[SamplingParams(temperature=0.0)] * 6,
        drafts=[[0, 5], [3, 0], [-1, 2], [vocab_size, 2], [0], []],
        drawn=[[0, 5, 6], [3, 4, 0], [7, 2, 1], [1, 2, 3], [0, 0, 0], [0, 0, 0]],
        expected=[
            [0, 5, 6],
            [3, 4, PLACEHOLDER_TOKEN_ID],
            [7, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID],
            [1, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID],
            [0, 0, PLACEHOLDER_TOKEN_ID],
            [0, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID],
        ],
    )


def random_window_step(vocab_size: int) -> dict:
    """A greedy request among random ones with top_k and top_p, then a padding
    request past the live ones. The third request matches its second draft
    only after missing its first, which must not count."""
    return dict(
        params=[
            SamplingParams(temperature=0.0),
            SamplingParams(temperature=0.7, top_k=3),
            SamplingParams(temperature=1.0, top_p=0.9),
        ],
        drafts=[[2, 3], [4, 0], [vocab_size, 6], []],
        drawn=[[2, 3, 7], [4, 5, 0], [0, 6, 1], [3, 0, 0]],
        expected=[
            [2, 3, 7],
            [4, 5, PLACEHOLDER_TOKEN_ID],
            [0, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID],
            [3, PLACEHOLDER_TOKEN_ID, PLACEHOLDER_TOKEN_ID],
        ],
    )


def window_step(monkeypatch, on_device: bool, step) -> tuple:
    """The sampler with its graph wrapped in a Mock, and `step`'s arguments."""
    if on_device:
        device, vocab_size = (
            torch.device(current_platform.device_type),
            LARGE_VOCAB_SIZE,
        )
    else:
        monkeypatch.setattr(module, "compile_sampler", lambda target, _: target)
        device, vocab_size = DEVICE, VOCAB_SIZE
    case = step(vocab_size)
    drafts = case["drafts"]
    batch = build_input_batch(
        [(str(i), p) for i, p in enumerate(case["params"])],
        vocab_size=vocab_size,
        device=device,
        # A spec-decode engine builds min_tokens alone.
        build=lambda config, *args: build_rbln_logitsprocs(
            SimpleNamespace(
                scheduler_config=config.scheduler_config, speculative_config=True
            ),
            *args,
        ),
    )
    metadata = SpecDecodeMetadata.make_dummy(drafts, DEVICE)
    metadata.target_logits_indices = torch.tensor(
        [r * WINDOW + j for r, ids in enumerate(drafts) for j in range(len(ids))]
    )
    metadata.bonus_logits_indices = torch.tensor(
        [r * WINDOW + len(ids) for r, ids in enumerate(drafts)]
    )
    logits = torch.full((len(drafts) * WINDOW, vocab_size), -1e4)
    for row, token_id in enumerate(t for ids in case["drawn"] for t in ids):
        logits[row, token_id] = 0.0
    logits = logits.to(device, torch.bfloat16)
    sampler = RBLNRejectionSampler(
        Sampler(),
        spec_config=SimpleNamespace(
            num_speculative_tokens=NUM_SPEC_TOKENS, rejection_sample_method="standard"
        ),
        use_rbln_sampler=True,
    )
    graph = Mock(wraps=sampler.impl._compiled_rejection_sample_windowed)
    sampler.impl._compiled_rejection_sample_windowed = graph
    args = (
        metadata,
        None,
        logits,
        _pad_sampling_metadata(batch.sampling_metadata, len(drafts)),
    )
    return sampler, graph, args, batch, case["expected"]


@pytest.mark.parametrize(
    "on_device",
    [False, pytest.param(True, marks=pytest.mark.use_device)],
    ids=["cpu", "device"],
)
@pytest.mark.parametrize(
    "step", [greedy_window_step, random_window_step], ids=["greedy", "random"]
)
def test_window_step_accepts_drafts_up_to_the_first_miss(monkeypatch, on_device, step):
    """A step in decode windows hands the graph the logits as they came."""
    sampler, graph, args, batch, expected = window_step(monkeypatch, on_device, step)

    output = sampler(*args, input_batch=batch)

    assert graph.call_args.args[1] is args[2]
    assert output.sampled_token_ids.cpu().tolist() == expected


def test_window_step_reuses_sampling_params_while_they_repeat(monkeypatch):
    """The graph gets the same parameter tensors while their values repeat, so
    the runtime has nothing to copy over, and new ones once a value changes."""
    sampler, graph, args, batch, _ = window_step(monkeypatch, False, random_window_step)

    sampler(*args, input_batch=batch)
    sampler(*args, input_batch=batch)
    batch.temperature_cpu_tensor[1] = 0.5
    sampler(*args, input_batch=batch)

    first, second, third = (call.args[2:] for call in graph.call_args_list)
    assert all(a is b for a, b in zip(first, second))
    assert third[0] is not second[0]
    assert third[0][WINDOW : 2 * WINDOW].tolist() == [0.5] * WINDOW
