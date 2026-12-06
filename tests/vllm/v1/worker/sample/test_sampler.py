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

# The sampler runs eager torch ops on whichever device its logits are on, so
# these use host tensors; the NPU path runs the same code.

from collections.abc import Callable, Sequence
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config.reasoning import ReasoningConfig
from vllm.config.watermarking import WatermarkConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.watermarking.factory import create_watermarker

from tests.vllm.v1.worker.utils import ForceTarget
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.sample.logit_bias import LogitBiasState
from vllm_rbln.v1.worker.sample.sampler import Sampler, unsupported_sampling_params
from vllm_rbln.v1.worker.sample.watermark import WatermarkSampler
from vllm_rbln.v1.worker.states import RequestState

VOCAB = 8


def _batch(
    num_computed: list[int], num_scheduled: list[int], prefill_len: list[int]
) -> InputBatch:
    n = len(num_computed)
    return InputBatch(
        req_ids=[str(i) for i in range(n)],
        num_reqs=n,
        num_reqs_after_padding=n,
        idx_mapping_np=np.arange(n, dtype=np.int32),
        expanded_idx_mapping_np=None,
        expanded_local_pos_np=None,
        num_scheduled_tokens=np.array(num_scheduled, dtype=np.int32),
        query_len_after_padding=1,
        num_computed_tokens_np=np.array(num_computed, dtype=np.int32),
        prefill_len_np=np.array(prefill_len, dtype=np.int32),
        num_computed_prefill_tokens_np=np.minimum(num_computed, prefill_len),
        is_prefilling_np=np.array(num_computed) < np.array(prefill_len),
        has_prefill=bool((np.array(num_computed) < np.array(prefill_len)).any()),
        decode_graph_eligible=True,
        input_ids=np.zeros((n, 1), dtype=np.int32),
        positions=np.zeros((n, 1), dtype=np.int64),
        window_offsets_np=None,
        logits_indices=None,
        cu_num_logits_np=None,
        draft_sampled_np=None,
    )


def _sampler(
    *params: SamplingParams,
    prompt: Sequence[int] = (0, 0, 0),
    output: Sequence[int] = (),
    reasoning_config: ReasoningConfig | None = None,
    sampler_cls: Callable[..., Sampler] = Sampler,
    **kwargs,
) -> Sampler:
    """A sampler whose slot i holds params[i], each with `prompt` and
    `output` as its token history."""
    req_states = RequestState(len(params), 16, VOCAB, torch.device("cpu"))
    history = [*prompt, *output]
    for i in range(len(params)):
        req_states.all_token_ids.np[i, : len(history)] = history
        req_states.prompt_len.np[i] = len(prompt)
        req_states.total_len.np[i] = len(history)
    sampler = sampler_cls(
        len(params),
        VOCAB,
        "cpu",
        req_states,
        reasoning_config=reasoning_config,
        **kwargs,
    )
    for i, p in enumerate(params):
        sampler.add_request(i, p)
    return sampler


def _greedy(
    sampler: Sampler, logits: list[float], num_computed: int | None = None
) -> int:
    """Sample slot 0 as a decode does: by default at its last known token."""
    if num_computed is None:
        num_computed = int(sampler.req_states.total_len.np[0]) - 1
    out = sampler(torch.tensor([logits]), _batch([num_computed], [1], [3]))
    return out.sampled_token_ids.item()


def test_greedy_takes_the_argmax_of_the_logits_as_given():
    logits = torch.tensor([[0, 3, 1, 0, 0, 0, 0, 0], [5, 0, 0, 0, 0, 0, 0, 9]])
    out = _sampler(SamplingParams(temperature=0.0), SamplingParams(temperature=0.0))(
        logits.to(torch.bfloat16), _batch([3, 3], [1, 1], [3, 3])
    )
    assert out.sampled_token_ids.tolist() == [[1], [7]]


def test_a_step_ending_inside_the_prefill_samples_nothing():
    greedy = SamplingParams(temperature=0.0)
    # Row 0 ends at 4 of a 10-token prefill; row 1 finishes its prefill;
    # row 2 decodes.
    out = _sampler(greedy, greedy, greedy)(
        torch.zeros(3, VOCAB), _batch([0, 6, 10], [4, 4, 1], [10, 10, 10])
    )
    assert out.num_sampled.tolist() == [0, 1, 1]


def test_a_seed_fixes_the_sample():
    def draw(seed: int) -> list[int]:
        params = SamplingParams(temperature=1.0, seed=seed)
        sampler = _sampler(params)
        return [
            sampler(
                torch.zeros(1, VOCAB), _batch([3], [1], [3])
            ).sampled_token_ids.item()
            for _ in range(16)
        ]

    assert draw(123) == draw(123)
    assert draw(123) != draw(456)


def test_top_k_keeps_only_the_highest_logit():
    logits = torch.tensor([[0.0, 1.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    sampler = _sampler(SamplingParams(temperature=1.0, top_k=1))
    sampled = {
        sampler(logits, _batch([3], [1], [3])).sampled_token_ids.item()
        for _ in range(16)
    }
    assert sampled == {2}


@pytest.mark.parametrize(
    "sampler_cls",
    [Sampler, partial(WatermarkSampler, create_watermarker(WatermarkConfig(key=7)))],
)
@pytest.mark.parametrize(("top_k", "top_p"), [(1, 1.0), (0, 0.1), (1, 0.1)])
def test_top_k_and_top_p_take_no_triton_kernel(
    triton_importable, sampler_cls, top_k, top_p
):
    logits = torch.tensor([[0.0, 1.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    params = SamplingParams(temperature=1.0, top_k=top_k, top_p=top_p)
    sampler = _sampler(params, sampler_cls=sampler_cls)
    assert sampler(logits, _batch([3], [1], [3])).sampled_token_ids.item() == 2


@pytest.mark.parametrize(
    "params, unsupported",
    [
        (SamplingParams(), []),
        (SamplingParams(temperature=0.7, top_p=0.9, top_k=5, seed=1), []),
        (SamplingParams(logprobs=1, repetition_penalty=1.2, min_p=0.1), []),
        (SamplingParams(prompt_logprobs=1), ["prompt_logprobs"]),
    ],
)
def test_unsupported_sampling_params_names_what_the_sampler_lacks(params, unsupported):
    assert unsupported_sampling_params(params) == unsupported


GREEDY = {"temperature": 0.0}
#           0    1    2    3    4    5    6    7
LOGITS = [0.0, 2.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_logit_bias_and_allowed_token_ids_steer_the_argmax():
    assert _greedy(_sampler(SamplingParams(**GREEDY, logit_bias={5: 3.0})), LOGITS) == 5
    allowed = SamplingParams(**GREEDY, allowed_token_ids=[2, 6])
    assert _greedy(_sampler(allowed), LOGITS) == 2


def test_min_tokens_holds_back_the_stop_tokens_until_long_enough():
    params = SamplingParams(**GREEDY, min_tokens=2, stop_token_ids=[1])
    # A 3-token prompt: the first two output tokens are sampled at positions
    # 2 and 3, the third at 4.
    assert _greedy(_sampler(params), LOGITS, num_computed=3) == 2
    assert _greedy(_sampler(params), LOGITS, num_computed=4) == 1


def test_the_stop_token_copies_follow_the_step_and_the_request():
    params = SamplingParams(**GREEDY, min_tokens=2, stop_token_ids=[1])
    sampler = _sampler(params)
    (logit_bias,) = (
        p for p in sampler.logits_processors if isinstance(p, LogitBiasState)
    )
    logit_bias._to_device = MagicMock(wraps=logit_bias._to_device)
    assert _greedy(sampler, LOGITS, num_computed=3) == 2
    copies = logit_bias._to_device.call_count
    assert _greedy(sampler, LOGITS, num_computed=3) == 2
    assert logit_bias._to_device.call_count == copies
    assert _greedy(sampler, LOGITS, num_computed=4) == 1
    assert _greedy(sampler, LOGITS, num_computed=3) == 2
    # A new request in the slot, at the same step: its stop token is 2.
    replaced = SamplingParams(**GREEDY, min_tokens=2, stop_token_ids=[2])
    sampler.add_request(0, replaced)
    assert _greedy(sampler, LOGITS, num_computed=3) == 1


def test_repetition_penalty_covers_the_prompt():
    params = SamplingParams(**GREEDY, repetition_penalty=2.0)
    assert _greedy(_sampler(params, prompt=[1, 0, 0]), LOGITS) == 2
    assert _greedy(_sampler(params, prompt=[3, 0, 0]), LOGITS) == 1


def test_frequency_and_presence_penalties_count_the_output_only():
    freq = SamplingParams(**GREEDY, frequency_penalty=0.3)
    # 2.0 - 2 * 0.3 = 1.4 falls under 1.5; once, 1.7 does not.
    assert _greedy(_sampler(freq, output=[1, 1]), LOGITS) == 2
    assert _greedy(_sampler(freq, output=[1]), LOGITS) == 1
    assert _greedy(_sampler(freq, prompt=[1, 1, 1]), LOGITS) == 1
    presence = SamplingParams(**GREEDY, presence_penalty=0.6)
    assert _greedy(_sampler(presence, output=[1]), LOGITS) == 2


def test_bad_words_ban_the_last_token_after_the_rest_of_the_word():
    params = SamplingParams(**GREEDY)
    # What update_from_tokenizer derives from `bad_words`.
    params._bad_words_token_ids = [[7, 1]]
    assert _greedy(_sampler(params, output=[7]), LOGITS) == 2
    assert _greedy(_sampler(params, output=[6]), LOGITS) == 1


def test_min_p_keeps_only_the_tokens_near_the_top():
    sampler = _sampler(SamplingParams(temperature=1.0, min_p=0.9))
    # exp(1.5 - 2.0) is under 0.9, so only token 1 survives.
    assert {_greedy(sampler, LOGITS) for _ in range(16)} == {1}


def test_logprobs_hold_the_sampled_and_the_top_tokens():
    out = _sampler(SamplingParams(**GREEDY, logprobs=2))(
        torch.tensor([LOGITS]), _batch([3], [1], [3])
    )
    lp = out.logprobs_tensors
    assert lp.logprob_token_ids.tolist() == [[1, 1, 2]]
    expected = torch.tensor(LOGITS).log_softmax(-1)[[1, 1, 2]]
    torch.testing.assert_close(lp.logprobs[0], expected)
    assert lp.selected_token_ranks.tolist() == [1]


def test_the_logprobs_dims_are_read_once_a_batch_until_a_request_is_added():
    sampler = _sampler(SamplingParams(**GREEDY))
    reads = []
    read = sampler.sampling_states.max_num_logprobs

    def max_num_logprobs(slots):
        reads.append(slots.tolist())
        return read(slots)

    sampler.sampling_states.max_num_logprobs = max_num_logprobs

    def step():
        return sampler(torch.tensor([LOGITS]), _batch([3], [1], [3]))

    assert step().logprobs_tensors is None
    assert step().logprobs_tensors is None
    assert len(reads) == 1
    # A new request in the same slot brings its own logprobs.
    sampler.add_request(0, SamplingParams(**GREEDY, logprobs=2))
    assert step().logprobs_tensors is not None
    assert len(reads) == 2


def test_logprob_token_ids_replace_the_top_tokens():
    params = SamplingParams(**GREEDY, logprobs=2, logprob_token_ids=[6])
    out = _sampler(params)(torch.tensor([LOGITS]), _batch([3], [1], [3]))
    lp = out.logprobs_tensors
    assert lp.logprob_token_ids[0, :2].tolist() == [1, 6]
    assert lp.logprobs[0, 2] == float("-inf")


def _reasoning_config(start: list[int], end: list[int], natural_end: list[int]):
    # What initialize_token_ids derives from the parser's strings.
    config = ReasoningConfig()
    config._reasoning_start_token_ids = start
    config._reasoning_end_token_ids = end
    config._natural_reasoning_end_token_ids = natural_end
    return config


@pytest.mark.parametrize(
    ("output", "forced"),
    [
        # Two reasoning tokens after the start marker 6 use up a budget of 2,
        # so the end sequence [7, 5] is forced from its first token.
        ([6, 4, 4], 7),
        # Its first token is out: the next one follows.
        ([6, 4, 4, 7], 5),
        # Within the budget, or reasoning already ended by 3: nothing forced.
        ([6, 4], 1),
        ([6, 4, 4, 3], 1),
    ],
)
def test_a_spent_thinking_budget_forces_the_reasoning_end(output, forced):
    params = SamplingParams(**GREEDY, thinking_token_budget=2)
    config = _reasoning_config(start=[6], end=[7, 5], natural_end=[3])
    sampler = _sampler(params, output=output, reasoning_config=config)
    assert _greedy(sampler, LOGITS) == forced


@pytest.mark.parametrize(("output", "sampled"), [([], 4), ([4], 5), ([4, 5], 1)])
def test_trace_replay_overwrites_the_sampled_token_while_the_trace_lasts(
    output, sampled
):
    params = SamplingParams(**GREEDY, trace_decode_token_ids=[4, 5])
    sampler = _sampler(params, output=output, enable_trace_replay=True)
    assert _greedy(sampler, LOGITS) == sampled


def test_the_sampling_mask_holds_the_tokens_top_k_keeps():
    sampler = _sampler(
        SamplingParams(temperature=1.0, top_k=2), return_sampling_mask=True
    )
    out = sampler(torch.tensor([LOGITS]), _batch([3], [1], [3]))
    masks = out.sampling_mask_tensors.tolists(out.num_sampled.numpy())
    assert masks.token_ids.tolist() == [1, 2]


def test_a_watermarked_token_follows_the_context_not_the_seed():
    watermarker = create_watermarker(WatermarkConfig(key=7, context_width=2))
    sampled = set()
    for seed in range(8):
        sampler = _sampler(
            SamplingParams(temperature=1.0, seed=seed, watermarking=True),
            output=[4, 5],
            sampler_cls=partial(WatermarkSampler, watermarker),
        )
        sampled.add(_greedy(sampler, [0.0] * VOCAB))
    assert len(sampled) == 1


def test_a_custom_processor_changes_only_the_requests_it_took():
    greedy = SamplingParams(temperature=0.0)
    forced = SamplingParams(temperature=0.0, extra_args={"target_token": 6})
    custom = ForceTarget(None, SimpleNamespace(max_num_reqs=2))
    sampler = _sampler(forced, greedy, output=(5,), custom_logits_processors=[custom])
    logits = torch.zeros(2, VOCAB)
    logits[:, 1] = 3.0
    out = sampler(logits, _batch([3, 3], [1, 1], [3, 3]))
    assert out.sampled_token_ids.tolist() == [[6], [1]]
    ctx = custom.ctx
    assert ctx is not None
    assert ctx.idx_mapping.tolist() == [0, 1]
    assert ctx.expanded_local_pos.tolist() == [0, 0]
    assert ctx.pos.tolist() == [3, 3]
    assert ctx.input_ids.tolist() == [5, 5]
    assert ctx.seq_lens_upper_bound_np.tolist() == [4, 4]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("raw_logits", torch.tensor(LOGITS)),
        ("processed_logits", torch.tensor(LOGITS) / 0.5),
        ("processed_logprobs", (torch.tensor(LOGITS) / 0.5).log_softmax(-1)),
    ],
)
def test_logprobs_mode_picks_the_scores(mode, expected):
    params = SamplingParams(temperature=0.5, logprobs=1)
    out = _sampler(params, logprobs_mode=mode)(
        torch.tensor([LOGITS]), _batch([3], [1], [3])
    )
    lp = out.logprobs_tensors
    # Column 1 is the top token, 1, whatever was sampled.
    assert lp.logprob_token_ids[0, 1] == 1
    torch.testing.assert_close(lp.logprobs[0, 1], expected[1])


def test_a_row_that_samples_nothing_keeps_no_token_in_the_sampling_mask():
    params = SamplingParams(temperature=1.0, top_k=2)
    sampler = _sampler(params, params, return_sampling_mask=True)
    # Row 0 ends inside its 10-token prefill; row 1 decodes.
    out = sampler(torch.tensor([LOGITS, LOGITS]), _batch([0, 3], [4, 1], [10, 3]))
    assert out.sampling_mask_tensors.counts.tolist() == [0, 2]


def test_a_rejected_draft_s_reasoning_end_is_not_remembered():
    params = SamplingParams(**GREEDY, thinking_token_budget=2)
    config = _reasoning_config(start=[6], end=[7, 5], natural_end=[3])
    sampler = _sampler(params, output=[6, 4], reasoning_config=config)
    history = sampler.req_states.all_token_ids.np
    # A draft 3 past the committed history ends the reasoning for this step.
    history[0, 5] = 3
    assert _greedy(sampler, LOGITS, num_computed=5) == 1
    # It was rejected for 4: two reasoning tokens spend the budget.
    history[0, 5] = 4
    sampler.req_states.total_len.np[0] = 6
    assert _greedy(sampler, LOGITS, num_computed=5) == 7


@pytest.mark.parametrize(
    "output",
    [
        pytest.param([5], id="context_reaches_into_the_prompt"),
        pytest.param([4, 5, 4, 5], id="context_repeats"),
    ],
)
def test_an_unwatermarkable_context_samples_by_the_seed(output):
    watermarker = create_watermarker(WatermarkConfig(key=7, context_width=2))
    sampled = set()
    for seed in range(8):
        sampler = _sampler(
            SamplingParams(temperature=1.0, seed=seed, watermarking=True),
            output=output,
            sampler_cls=partial(WatermarkSampler, watermarker),
        )
        sampled.add(_greedy(sampler, [0.0] * VOCAB))
    assert len(sampled) > 1


def test_nans_are_counted_per_row_before_sampling(monkeypatch):
    monkeypatch.setenv("VLLM_COMPUTE_NANS_IN_LOGITS", "1")
    sampler = _sampler(SamplingParams(**GREEDY), SamplingParams(**GREEDY))
    logits = torch.tensor([LOGITS, LOGITS])
    logits[1, [3, 5]] = float("nan")
    out = sampler(logits, _batch([3, 3], [1, 1], [3, 3]))
    assert out.num_nans.tolist() == [0, 2]
