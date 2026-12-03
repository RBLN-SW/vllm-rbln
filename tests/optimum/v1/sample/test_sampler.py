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
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData, GrammarOutput, NewRequestData

from vllm_rbln.compilation import backends
from vllm_rbln.config import OptimumRBLNConfig
from vllm_rbln.v1.core.optimum_scheduler import RBLNSchedulerOutput
from vllm_rbln.v1.worker.optimum_model_runner_v2 import RBLNOptimumModelRunnerV2

VOCAB_SIZE = 8192
PROMPT = [1, 2, 3]


@pytest.fixture
def make_sampler_runner(monkeypatch):
    monkeypatch.setenv("VLLM_RBLN_COMPILE_STRICT_MODE", "1")

    def make_runner(backend, favored, dtype=torch.bfloat16):
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                runner_type="generate",
                is_encoder_decoder=False,
                max_model_len=16,
                get_vocab_size=lambda: VOCAB_SIZE,
                dtype=dtype,
                rswa_window=None,
                logprobs_mode="raw_logprobs",
                use_fp64_gumbel=False,
            ),
            cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
            scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
            additional_config=OptimumRBLNConfig(
                use_custom_sampler=backend != "cpu",
                use_fused_sampling=backend == "fused",
            ),
            lora_config=None,
            reasoning_config=None,
        )
        runner = RBLNOptimumModelRunnerV2(config, torch.device("cpu"))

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
                decoder_batch_sizes=(2, 4),
                decode_layout=lambda slots, _: (4, slice(0, len(slots))),
            )
        )
        return runner

    return make_runner


def prefill(runner, req_id, params, grammar_output=None):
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
            prefill_token_ids=PROMPT,
        )
    ]
    output.num_scheduled_tokens = {req_id: len(PROMPT)}
    output.total_num_scheduled_tokens = len(PROMPT)
    output.cache_slot_id_dict = {req_id: runner.req_states.num_reqs}
    output.has_structured_output_requests = grammar_output is not None
    runner.execute_model(output)
    return runner.sample_tokens(grammar_output)


def decode(runner, req_ids, num_outputs):
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=req_ids,
        new_token_ids=[],
        new_block_ids=[None] * len(req_ids),
        num_computed_tokens=[len(PROMPT) + num_outputs - 1] * len(req_ids),
        num_output_tokens=[num_outputs] * len(req_ids),
    )
    output.num_scheduled_tokens = dict.fromkeys(req_ids, 1)
    output.total_num_scheduled_tokens = len(req_ids)
    output.cache_slot_id_dict = {
        req_id: runner.req_states.req_id_to_index[req_id] for req_id in req_ids
    }
    output.dummy_block = 7
    runner.execute_model(output)
    result = runner.sample_tokens(None)
    return dict(zip(result.req_ids, result.sampled_token_ids, strict=True))


@pytest.mark.parametrize("backend", ["cpu", "npu", "fused"])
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
    make_sampler_runner, backend, kwargs, favored, expected
):
    runner = make_sampler_runner(backend, favored)
    params = SamplingParams(temperature=0, **kwargs)
    assert prefill(runner, "request", params).sampled_token_ids == [[expected[0]]]
    for num_outputs, token in enumerate(expected[1:], start=1):
        assert decode(runner, ["request"], num_outputs) == {"request": [token]}


@pytest.mark.parametrize("backend", ["cpu", "npu", "fused"])
@pytest.mark.parametrize(
    ("sampling_filter", "leading_logit"),
    [
        pytest.param({"top_k": 1}, 3.0, id="top-k"),
        pytest.param({"top_p": 0.5}, 9.25, id="top-p"),
        pytest.param({"min_p": 0.5}, 3.0, id="min-p"),
    ],
)
def test_random_sampling_filters_leave_one_candidate(
    make_sampler_runner, backend, sampling_filter, leading_logit
):
    runner = make_sampler_runner(backend, {7: leading_logit})
    params = SamplingParams(temperature=1.0, **sampling_filter)
    assert prefill(runner, "request", params).sampled_token_ids == [[7]]
    for num_outputs in range(1, 8):
        assert decode(runner, ["request"], num_outputs) == {"request": [7]}


@pytest.mark.parametrize("backend", ["cpu", "npu", "fused"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_raw_logprobs_match_log_softmax(make_sampler_runner, backend, dtype):
    runner = make_sampler_runner(backend, {7: 3, 11: 1, 23: 0.5}, dtype=dtype)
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


@pytest.mark.parametrize("backend", ["cpu", "npu", "fused"])
def test_structured_output_masks_sampler_candidates(make_sampler_runner, backend):
    runner = make_sampler_runner(backend, {7: 3, 11: 1})
    params = SamplingParams(
        temperature=0.8,
        top_k=1,
        structured_outputs=StructuredOutputsParams(choice=["test"]),
    )
    mask = np.zeros((1, VOCAB_SIZE // 32), dtype=np.int32)
    mask[0, 0] = 1 << 11
    result = prefill(runner, "request", params, GrammarOutput(["request"], mask))
    assert result.sampled_token_ids == [[11]]


def test_allowed_token_ids_only_mask_their_row_in_a_padded_batch(make_sampler_runner):
    runner = make_sampler_runner("fused", {7: 3, 11: 1})
    for req_id, allowed_ids in (("plain", None), ("masked", [11]), ("other", None)):
        params = SamplingParams(temperature=0, allowed_token_ids=allowed_ids)
        prefill(runner, req_id, params)

    assert decode(runner, ["other", "masked", "plain"], 1) == {
        "plain": [7],
        "masked": [11],
        "other": [7],
    }


@pytest.mark.parametrize(
    ("backend", "warm_up"),
    [("cpu", False), ("npu", False), ("fused", False), ("fused", True)],
)
def test_penalties_and_mixed_sampling_on_reused_bucket(
    make_sampler_runner, monkeypatch, backend, warm_up
):
    runner = make_sampler_runner(backend, {7: 3, 11: 1, 23: 0.5})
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
    if backend != "cpu":
        runner.sampler._logits_buffers[4].fill_(torch.nan)
    assert decode(runner, req_ids, 1) == {
        "penalized": [11],
        "random": [7],
        "plain": [7],
    }

    def unexpected_compile(*args, **kwargs):
        pytest.fail("Decode must reuse the sampler graph")

    forward = runner.model.side_effect

    def strided_logits(model_input):
        return forward(model_input).repeat_interleave(2, dim=-1)[..., ::2]

    runner.model.side_effect = strided_logits
    monkeypatch.setattr(backends, "rbln_torch_compile_backend", unexpected_compile)
    assert decode(runner, req_ids, 2) == {
        "penalized": [23],
        "random": [7],
        "plain": [7],
    }
    if backend != "cpu":
        assert runner.sampler._logits_buffers[4][3].count_nonzero().item() == 0
