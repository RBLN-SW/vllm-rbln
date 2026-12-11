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

import numpy as np
import pytest
import torch
from vllm.config import CacheConfig
from vllm.config.watermarking import WatermarkConfig
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData, GrammarOutput, NewRequestData
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext, LogitsProcessor

from vllm_rbln.compilation import backends
from vllm_rbln.config import OptimumRBLNConfig
from vllm_rbln.v1.core.optimum_scheduler import RBLNSchedulerOutput
from vllm_rbln.v1.worker.optimum_model_runner import RBLNOptimumModelRunner

VOCAB_SIZE = 8192
PROMPT = [1, 2, 3]


@pytest.fixture
def make_sampler_runner(monkeypatch):
    monkeypatch.setenv("VLLM_RBLN_COMPILE_STRICT_MODE", "1")

    def make_runner(
        sampler_mode,
        favored,
        dtype=torch.bfloat16,
        decoder_batch_sizes=(2, 4),
        watermark_config=None,
        logits_processors=None,
    ):
        config = SimpleNamespace(
            is_mm_encoder_only=False,
            model_config=SimpleNamespace(
                runner_type="generate",
                is_encoder_decoder=False,
                max_model_len=16,
                get_vocab_size=lambda: VOCAB_SIZE,
                dtype=dtype,
                rswa_window=None,
                logprobs_mode="raw_logprobs",
                use_fp64_gumbel=False,
                logits_processors=logits_processors,
            ),
            cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
            scheduler_config=SimpleNamespace(
                max_num_seqs=max(decoder_batch_sizes), max_num_batched_tokens=16
            ),
            additional_config=OptimumRBLNConfig(
                use_custom_sampler=sampler_mode != "eager",
                use_fused_sampling=sampler_mode == "rbln-fused",
            ),
            lora_config=None,
            reasoning_config=None,
            watermark_config=watermark_config,
        )
        runner = RBLNOptimumModelRunner(config, torch.device("cpu"))

        def forward(model_input):
            logits = torch.zeros(
                model_input.padded_batch_size, 1, VOCAB_SIZE, dtype=dtype
            )
            for token, value in favored.items():
                logits[..., token] = value
            return logits

        runner.load_model(
            model=Mock(
                side_effect=forward,
                model=None,
                decoder_batch_sizes=decoder_batch_sizes,
                decode_layout=lambda slots, _: (
                    max(decoder_batch_sizes),
                    slice(0, len(slots)),
                ),
            )
        )
        return runner

    return make_runner


def prefill(runner, req_id, params, grammar_output=None, outputs=()):
    """Prefill `req_id`; `outputs` resumes it with those tokens already out."""
    prefill_token_ids = PROMPT + list(outputs)
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=PROMPT,
            mm_features=[],
            sampling_params=params,
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=prefill_token_ids,
        )
    ]
    output.num_scheduled_tokens = {req_id: len(prefill_token_ids)}
    output.total_num_scheduled_tokens = len(prefill_token_ids)
    output.cache_slot_id_dict = {req_id: runner.req_states.num_reqs}
    output.has_structured_output_requests = grammar_output is not None
    runner.execute_model(output)
    return runner.sample_tokens(grammar_output)


def decode_output(runner, req_ids, num_outputs, finished_req_ids=()):
    if isinstance(num_outputs, int):
        num_outputs = [num_outputs] * len(req_ids)
    output = RBLNSchedulerOutput.make_empty()
    output.finished_req_ids = set(finished_req_ids)
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=req_ids,
        new_token_ids=[],
        new_block_ids=[None] * len(req_ids),
        num_computed_tokens=[len(PROMPT) + count - 1 for count in num_outputs],
        num_output_tokens=num_outputs,
    )
    output.num_scheduled_tokens = dict.fromkeys(req_ids, 1)
    output.total_num_scheduled_tokens = len(req_ids)
    output.cache_slot_id_dict = {
        req_id: runner.req_states.req_id_to_index[req_id] for req_id in req_ids
    }
    output.dummy_block = 7
    runner.execute_model(output)
    return runner.sample_tokens(None)


def decode(runner, req_ids, num_outputs, finished_req_ids=()):
    result = decode_output(runner, req_ids, num_outputs, finished_req_ids)
    return dict(zip(result.req_ids, result.sampled_token_ids, strict=True))


class StagedTarget(LogitsProcessor):
    """Forces the `target_token` extra arg of a request that gives one. It
    takes a new request's target only in apply_staged_writes, as upstream's
    processors stage their writes."""

    def __init__(self, vllm_config, req_states):
        self.targets = np.full(req_states.max_num_reqs, -1)
        self.staged: dict[int, int] = {}

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        target = (sampling_params.extra_args or {}).get("target_token", -1)
        self.staged[req_idx] = target
        return target >= 0

    def apply_staged_writes(self) -> None:
        for req_idx, target in self.staged.items():
            self.targets[req_idx] = target
        self.staged.clear()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        targets = self.targets[ctx.expanded_idx_mapping.cpu().numpy()]
        others = np.arange(logits.shape[-1]) != targets[:, None]
        mask = torch.from_numpy((targets[:, None] >= 0) & others)
        return logits.masked_fill_(mask.to(logits.device), -1e4)


def test_eager_sampling_repeats_the_seeded_sequence(make_sampler_runner):
    def draw(seed):
        runner = make_sampler_runner("eager", {})
        params = SamplingParams(temperature=1.0, seed=seed)
        tokens = prefill(runner, "request", params).sampled_token_ids[0]
        for num_outputs in range(1, 4):
            tokens.extend(decode(runner, ["request"], num_outputs)["request"])
        return tokens

    tokens = draw(123)
    assert len(tokens) == 4
    assert draw(123) == tokens
    assert draw(456) != tokens


@pytest.mark.parametrize("sampler_mode", ["eager", "rbln", "rbln-fused"])
def test_a_custom_logits_processor_forces_only_the_request_it_took(
    make_sampler_runner, sampler_mode
):
    runner = make_sampler_runner(sampler_mode, {7: 3}, logits_processors=[StagedTarget])
    forced = SamplingParams(temperature=0, extra_args={"target_token": 11})
    assert prefill(runner, "forced", forced).sampled_token_ids == [[11]]
    greedy = SamplingParams(temperature=0)
    assert prefill(runner, "greedy", greedy).sampled_token_ids == [[7]]
    assert decode(runner, ["forced", "greedy"], 1) == {"forced": [11], "greedy": [7]}


@pytest.mark.parametrize("watermarking", [True, False])
def test_a_watermarked_token_follows_the_context_not_the_seed(
    make_sampler_runner, watermarking
):
    watermark_config = WatermarkConfig(key=7, context_width=2)
    sampled = set()
    for seed in range(8):
        runner = make_sampler_runner("eager", {}, watermark_config=watermark_config)
        params = SamplingParams(temperature=1.0, seed=seed, watermarking=watermarking)
        # The two output tokens are the context the watermark keys on.
        result = prefill(runner, "request", params, outputs=[4, 5])
        sampled.add(result.sampled_token_ids[0][0])
    assert (len(sampled) == 1) is watermarking


@pytest.mark.parametrize("sampler_mode", ["eager", "rbln", "rbln-fused"])
@pytest.mark.parametrize(
    ("kwargs", "favored", "expected"),
    [
        pytest.param(
            {"min_tokens": 3, "stop_token_ids": [7]},
            {7: 3, 11: 1},
            [11, 11, 11, 7],
            id="min-tokens",
        ),
        pytest.param({"logit_bias": {11: 4}}, {7: 3, 11: 1}, [11] * 4, id="logit-bias"),
        pytest.param(
            {"repetition_penalty": 2.0},
            {3: 2, 11: 1.5},
            [11, 3, 3, 3],
            id="prompt-repetition",
        ),
        pytest.param(
            {"allowed_token_ids": [11, 23]},
            {7: 3, 11: 1},
            [11] * 4,
            id="allowed-token-ids",
        ),
        pytest.param(
            {"_bad_words_token_ids": [[7]]},
            {7: 3, 11: 1},
            [11] * 4,
            id="single-token-bad-word",
        ),
        pytest.param(
            {"_bad_words_token_ids": [[7, 7]]},
            {7: 3, 11: 1},
            [7, 11, 7, 11],
            id="multi-token-bad-word",
        ),
    ],
)
def test_greedy_sampling_constraints_across_steps(
    make_sampler_runner, sampler_mode, kwargs, favored, expected
):
    runner = make_sampler_runner(sampler_mode, favored)
    params = SamplingParams(temperature=0, **kwargs)
    assert prefill(runner, "request", params).sampled_token_ids == [[expected[0]]]
    for num_outputs, token in enumerate(expected[1:], start=1):
        assert decode(runner, ["request"], num_outputs) == {"request": [token]}


@pytest.mark.parametrize("sampler_mode", ["eager", "rbln", "rbln-fused"])
@pytest.mark.parametrize(
    ("sampling_filter", "leading_logit"),
    [
        pytest.param({"top_k": 1}, 3.0, id="top-k"),
        pytest.param({"top_p": 0.5}, 9.25, id="top-p"),
        pytest.param({"min_p": 0.5}, 3.0, id="min-p"),
    ],
)
def test_random_sampling_filters_leave_one_candidate(
    make_sampler_runner, sampler_mode, sampling_filter, leading_logit
):
    runner = make_sampler_runner(sampler_mode, {7: leading_logit})
    params = SamplingParams(temperature=1.0, **sampling_filter)
    assert prefill(runner, "request", params).sampled_token_ids == [[7]]
    for num_outputs in range(1, 8):
        assert decode(runner, ["request"], num_outputs) == {"request": [7]}


@pytest.mark.parametrize("sampler_mode", ["eager", "rbln", "rbln-fused"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_raw_logprobs_match_log_softmax(make_sampler_runner, sampler_mode, dtype):
    runner = make_sampler_runner(sampler_mode, {7: 3, 11: 1, 23: 0.5}, dtype=dtype)
    params = SamplingParams(temperature=0, logprobs=3, logit_bias={11: 4})
    result = prefill(runner, "request", params)
    logprobs = result.logprobs
    assert result.sampled_token_ids == [[11]]
    assert logprobs.logprob_token_ids.tolist() == [[11, 7, 11, 23]]
    assert logprobs.sampled_token_ranks.tolist() == [2]
    logits = torch.zeros(VOCAB_SIZE)
    logits[[7, 11, 23]] = torch.tensor([3.0, 1.0, 0.5])
    torch.testing.assert_close(
        torch.from_numpy(logprobs.logprobs[0]),
        logits.log_softmax(dim=-1)[[11, 7, 11, 23]],
    )


@pytest.mark.parametrize("sampler_mode", ["rbln", "rbln-fused"])
def test_padded_decode_logprobs_follow_reordered_requests(
    make_sampler_runner, sampler_mode
):
    runner = make_sampler_runner(sampler_mode, {})
    candidates = {
        "a": ([7, 11, 12], 9.0, 0),
        "b": ([13, 17, 18], 11.0, 1),
        "c": ([19, 23, 24], 13.0, 2),
    }
    reference_logits = {}
    for req_id, (ranked_ids, score, sampled_index) in candidates.items():
        logits = torch.zeros(VOCAB_SIZE)
        logits[ranked_ids] = torch.tensor([score, score - 2, score - 4])
        reference_logits[req_id] = logits
        prefill(
            runner,
            req_id,
            SamplingParams(
                temperature=0, logprobs=2, logit_bias={ranked_ids[sampled_index]: 6}
            ),
        )

    # The graph writes requests out of order and leaves a hole in row 1.
    runner.model.decode_layout = lambda slots, _: (4, torch.tensor([2, 0, 3]))

    def decode_logits(model_input):
        logits = torch.zeros(4, 1, VOCAB_SIZE, dtype=torch.bfloat16)
        logits[1, 0, 29] = 100
        for req_id, row in zip(
            model_input.running_requests_ids, model_input.batch_rows, strict=True
        ):
            logits[row, 0].copy_(reference_logits[req_id])
        return logits

    runner.model.side_effect = decode_logits
    req_ids = ["c", "a", "b"]
    result = decode_output(runner, req_ids, 1)
    assert result is not None
    assert result.req_ids == req_ids
    logprobs = result.logprobs
    assert logprobs is not None

    expected_ids = []
    expected_ranks = []
    expected_scores = []
    for req_id in req_ids:
        ranked_ids, _, sampled_index = candidates[req_id]
        token_ids = [ranked_ids[sampled_index], *ranked_ids[:2]]
        expected_ids.append(token_ids)
        expected_ranks.append(sampled_index + 1)
        expected_scores.append(reference_logits[req_id].log_softmax(dim=-1)[token_ids])

    assert result.sampled_token_ids == [[ids[0]] for ids in expected_ids]
    assert logprobs.logprob_token_ids.tolist() == expected_ids
    assert logprobs.sampled_token_ranks.tolist() == expected_ranks
    torch.testing.assert_close(
        torch.from_numpy(logprobs.logprobs), torch.stack(expected_scores)
    )


@pytest.mark.parametrize("sampler_mode", ["eager", "rbln", "rbln-fused"])
@pytest.mark.parametrize("min_tokens", [0, 2])
def test_structured_output_masks_sampler_candidates(
    make_sampler_runner, sampler_mode, min_tokens
):
    runner = make_sampler_runner(sampler_mode, {7: 3, 11: 1})
    params = SamplingParams(
        temperature=0.8,
        top_k=1,
        min_tokens=min_tokens,
        stop_token_ids=[7, 11] if min_tokens else None,
        logit_bias={7: 4, 11: 2} if min_tokens else None,
        structured_outputs=StructuredOutputsParams(choice=["test"]),
    )
    mask = np.zeros((1, VOCAB_SIZE // 32), dtype=np.int32)
    mask[0, 0] = 1 << 11
    result = prefill(runner, "request", params, GrammarOutput(["request"], mask))
    assert result.sampled_token_ids == [[11]]


@pytest.mark.parametrize("logprobs", [None, 1])
def test_allowed_token_ids_only_mask_their_row_in_a_padded_batch(
    make_sampler_runner, logprobs
):
    runner = make_sampler_runner("rbln-fused", {7: 3, 11: 1})
    for req_id, allowed_ids in (("plain", None), ("masked", [11]), ("other", None)):
        params = SamplingParams(
            temperature=0, allowed_token_ids=allowed_ids, logprobs=logprobs
        )
        result = prefill(runner, req_id, params)
        if logprobs is not None and allowed_ids:
            assert result.logprobs.logprob_token_ids.tolist() == [[11, 7]]

    assert decode(runner, ["other", "masked", "plain"], 1) == {
        "plain": [7],
        "masked": [11],
        "other": [7],
    }


def test_single_request_prefill_reuses_graph_for_different_logits_strides(
    make_sampler_runner, monkeypatch
):
    runner = make_sampler_runner("rbln", {7: 3})
    params = SamplingParams(temperature=0)
    assert prefill(runner, "one-position", params).sampled_token_ids == [[7]]

    forward = runner.model.side_effect

    def logits_for_two_positions(model_input):
        logits = forward(model_input)
        return torch.cat((torch.zeros_like(logits), logits), dim=1)

    def unexpected_compile(*args, **kwargs):
        pytest.fail("A different prefill logits stride must reuse the sampler graph")

    runner.model.side_effect = logits_for_two_positions
    monkeypatch.setattr(backends, "rbln_torch_compile_backend", unexpected_compile)
    assert prefill(runner, "two-positions", params).sampled_token_ids == [[7]]


@pytest.mark.parametrize("sampler_mode", ["rbln", "rbln-fused"])
def test_min_p_and_padding_follow_decode_bucket_transitions(
    make_sampler_runner, monkeypatch, sampler_mode
):
    runner = make_sampler_runner(
        sampler_mode, {7: 3, 11: 1}, decoder_batch_sizes=(4, 8)
    )
    runner.model.decode_layout = lambda slots, _: (
        4 if len(slots) <= 4 else 8,
        slice(0, len(slots)),
    )
    forward = runner.model.side_effect

    def logits_with_dirty_padding(model_input):
        logits = forward(model_input)
        if not model_input.is_prompt:
            logits[len(model_input.running_requests_ids) :].fill_(torch.nan)
            # Strided outputs force all three decode steps to reuse the same buffer.
            return torch.stack((logits, logits), dim=-1)[..., 0]
        return logits

    runner.model.side_effect = logits_with_dirty_padding
    buffer = runner._padded_logits_buffer
    assert buffer is not None
    buffer.fill_(torch.nan)
    sample = runner.sampler.sample
    buckets = []

    def check_padding(logits, idx_mapping_np, pos_np):
        num_reqs = len(idx_mapping_np)
        if num_reqs > 1:
            buckets.append(logits.shape[0])
            assert logits.data_ptr() == buffer.data_ptr()
            assert logits[num_reqs:].count_nonzero().item() == 0
        return sample(logits, idx_mapping_np, pos_np)

    monkeypatch.setattr(runner.sampler, "sample", check_padding)
    params = SamplingParams(temperature=0.7, min_p=0.5)
    for req_id in ("a", "b", "c"):
        assert prefill(runner, req_id, params).sampled_token_ids == [[7]]

    assert decode(runner, ["a", "b", "c"], 1) == {"a": [7], "b": [7], "c": [7]}

    for req_id in ("d", "e"):
        assert prefill(runner, req_id, params).sampled_token_ids == [[7]]
    five_requests = ["a", "b", "c", "d", "e"]
    assert decode(runner, five_requests, [2, 2, 2, 1, 1]) == dict.fromkeys(
        five_requests, [7]
    )

    remaining = ["a", "c", "d"]
    assert decode(runner, remaining, [3, 3, 2], finished_req_ids=("b", "e")) == (
        dict.fromkeys(remaining, [7])
    )
    assert set(runner.req_states.req_id_to_index) == set(remaining)
    assert buckets == [4, 8, 4]


@pytest.mark.parametrize("sampler_mode", ["rbln", "rbln-fused"])
def test_first_prefill_and_decode_reuse_warmed_sampler_graphs(
    make_sampler_runner, monkeypatch, sampler_mode
):
    torch._dynamo.reset()
    runner = make_sampler_runner(
        sampler_mode, {7: 12, 11: 11}, decoder_batch_sizes=(2,)
    )
    compiler = Mock(wraps=backends.rbln_torch_compile_backend)
    monkeypatch.setattr(backends, "rbln_torch_compile_backend", compiler)
    runner.dummy_sampler_run()
    assert compiler.called
    compiler.reset_mock()
    compiler.side_effect = AssertionError("Sampling compiled a graph after warm-up")

    configurations: list[tuple[SamplingParams, int | None]]
    if sampler_mode == "rbln-fused":
        configurations = [
            (SamplingParams(temperature=1.0, presence_penalty=2.0, min_p=0.5), 11)
        ]
    else:
        configurations = [
            (SamplingParams(temperature=0.0), 7),
            (SamplingParams(temperature=1.0), None),
            (SamplingParams(temperature=1.0, top_k=1), 7),
            (SamplingParams(temperature=1.0, top_p=0.5), 7),
            (SamplingParams(temperature=1.0, top_k=1, top_p=0.5), 7),
        ]

    for params, expected_decode_token in configurations:
        for req_id in ("a", "b"):
            tokens = prefill(runner, req_id, params).sampled_token_ids[0]
            assert len(tokens) == 1 and 0 <= tokens[0] < VOCAB_SIZE
            if expected_decode_token is not None:
                assert tokens == [7]

        result = decode(runner, ["a", "b"], 1)
        assert set(result) == {"a", "b"}
        for tokens in result.values():
            assert len(tokens) == 1 and 0 <= tokens[0] < VOCAB_SIZE
            if expected_decode_token is not None:
                assert tokens == [expected_decode_token]

        finished = RBLNSchedulerOutput.make_empty()
        finished.finished_req_ids = {"a", "b"}
        runner.finish_requests(finished)

    compiler.assert_not_called()


@pytest.mark.parametrize(
    ("sampler_mode", "warm_up"),
    [("eager", False), ("rbln", False), ("rbln-fused", False), ("rbln-fused", True)],
)
def test_penalties_and_mixed_sampling_on_reused_bucket(
    make_sampler_runner, monkeypatch, sampler_mode, warm_up
):
    runner = make_sampler_runner(sampler_mode, {7: 3, 11: 1, 23: 0.5})
    if warm_up:
        runner.dummy_sampler_run()
        assert runner.req_states.num_reqs == 0
    requests = {
        "penalized": SamplingParams(
            temperature=0, presence_penalty=2, frequency_penalty=2
        ),
        "random": SamplingParams(temperature=0.8, top_k=1),
        "plain": SamplingParams(temperature=0),
    }
    for req_id, params in requests.items():
        assert prefill(runner, req_id, params).sampled_token_ids == [[7]]

    req_ids = list(reversed(requests))
    buckets_checked = []
    if sampler_mode != "eager":
        runner._padded_logits_buffer.fill_(torch.nan)
        sample = runner.sampler.sample

        def check_padding(logits, *args, **kwargs):
            assert logits[3:].count_nonzero().item() == 0
            buckets_checked.append(logits.shape[0])
            return sample(logits, *args, **kwargs)

        monkeypatch.setattr(runner.sampler, "sample", check_padding)
    assert decode(runner, req_ids, 1) == {
        "penalized": [11],
        "random": [7],
        "plain": [7],
    }

    def unexpected_compile(*args, **kwargs):
        pytest.fail("Decode must reuse the sampler graph")

    forward = runner.model.side_effect

    def strided_logits(model_input):
        logits = forward(model_input)
        logits[3:].fill_(torch.nan)
        return logits.repeat_interleave(2, dim=-1)[..., ::2]

    runner.model.side_effect = strided_logits
    monkeypatch.setattr(backends, "rbln_torch_compile_backend", unexpected_compile)
    assert decode(runner, req_ids, 2) == {
        "penalized": [23],
        "random": [7],
        "plain": [7],
    }
    if sampler_mode != "eager":
        assert buckets_checked == [4, 4]
