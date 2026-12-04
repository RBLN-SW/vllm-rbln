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

# A prefix hit below the block on a real compiled engine: the KV copy execution
# the CPU tests cannot reach. Caching ON must match OFF greedily, and cached
# tokens above the full blocks of the shared prefix prove the hit below the
# block ran.

from __future__ import annotations

import random

import pytest
from vllm import SamplingParams
from vllm.inputs import TokensPrompt

from tests.vllm.model_specs import CompileModelSpec, apply_spec_envs, spec_params
from tests.vllm.utils import TokensTextLogprobs, check_outputs_almost_equal

MODEL = "Qwen/Qwen3-0.6B"
MODELS = [
    CompileModelSpec(MODEL, engine_kwargs=dict(num_gpu_blocks_override=8)),
    # Sliding-window layers beside full attention, which its sixth layer is.
    CompileModelSpec(
        "google/gemma-3-1b-it", engine_kwargs=dict(block_size=512), num_hidden_layers=6
    ),
]
NUM_LOGPROBS = 5

# Deterministic 1700-token shared prefix, which ends inside a block of either
# size above, each prompt then diverging by 10 distinct tokens.
_PREFIX = random.Random(0).sample(range(2000, 100000), 1700)
PROMPTS = [
    TokensPrompt(
        prompt_token_ids=_PREFIX + random.Random(i + 1).sample(range(2000, 100000), 10)
    )
    for i in range(4)
]
SAMPLING_PARAMS = SamplingParams(temperature=0.0, max_tokens=32)

# On top of the shared runner defaults.
_ENGINE_OVERRIDES = dict(max_model_len=4096, seed=0)


def _generated_token_ids(outputs) -> list[list[int]]:
    return [list(o.outputs[0].token_ids) for o in outputs]


@pytest.mark.model_compile
@pytest.mark.parametrize("spec", spec_params(MODELS))
def test_a_prefix_hit_below_the_block_matches_baseline(
    vllm_runner, spec: CompileModelSpec, monkeypatch
) -> None:
    apply_spec_envs(spec, monkeypatch)
    engine_kwargs = {**_ENGINE_OVERRIDES, **spec.engine_kwargs}
    with vllm_runner(
        spec.model, enable_prefix_caching=False, **engine_kwargs
    ) as baseline:
        baseline_tokens = _generated_token_ids(
            baseline.llm.generate(PROMPTS, SAMPLING_PARAMS)
        )

    with vllm_runner(spec.model, enable_prefix_caching=True, **engine_kwargs) as cached:
        # Warm the prefix cache with the first prompt only.
        cached.llm.generate(PROMPTS[0], SAMPLING_PARAMS)
        outputs = cached.llm.generate(PROMPTS, SAMPLING_PARAMS)
        cached_tokens = _generated_token_ids(outputs)
        # Per request, not the vllm:prefix_cache_hits counter: LLMEngine.step()
        # drops a step's SchedulerStats when that step produced no request output,
        # which under async scheduling is the step carrying a prefill's hits.
        # Serving is unaffected - AsyncLLM records unconditionally.
        num_cached = sum(o.num_cached_tokens for o in outputs)

    # Hits below the block push the total past what full blocks alone reach.
    block_size = engine_kwargs.get("block_size", 1024)
    assert num_cached > len(PROMPTS) * (len(_PREFIX) // block_size * block_size)
    # The copied KV must reproduce the uncached greedy output exactly.
    assert cached_tokens == baseline_tokens


def _run_to_completion(engine, tag, sampling, *, reset_at=None):
    """Drive the engine to completion, optionally resetting the prefix cache at
    a given step. Returns one (token_ids, text, logprobs) per prompt, in prompt
    order -- requests finish in whatever order the scheduler retires them."""
    for i, prompt in enumerate(PROMPTS):
        engine.add_request(f"{tag}_{i}", prompt, sampling)
    results: dict[str, TokensTextLogprobs] = {}
    step = 0
    while engine.has_unfinished_requests():
        if reset_at is not None and step == reset_at:
            # reset_running_requests=True preempts in-flight requests and clears
            # the prefix cache, forcing recompute.
            engine.reset_prefix_cache(reset_running_requests=True)
        for out in engine.step():
            if out.finished:
                completion = out.outputs[0]
                results[out.request_id] = (
                    list(completion.token_ids),
                    completion.text,
                    [
                        {tid: lp.logprob for tid, lp in step_logprobs.items()}
                        for step_logprobs in (completion.logprobs or [])
                    ],
                )
        step += 1
    return [results[f"{tag}_{i}"] for i in range(len(PROMPTS))]


@pytest.mark.model_compile
def test_reset_prefix_cache_mid_run_matches_baseline(vllm_runner) -> None:
    # Resetting mid-generation must not change the output: the preempted requests
    # recompute their KV and land on the same greedy tokens. Driven via the V1
    # engine so the reset can be injected between steps.
    #
    # The recompute re-runs the prefill arithmetic in a different shape than the
    # cached continuation it replaces, so the two agree only up to rounding.
    # Only near-tie flips are tolerated.
    sampling = SamplingParams(temperature=0.0, max_tokens=16, logprobs=NUM_LOGPROBS)
    with vllm_runner(
        MODEL,
        enable_prefix_caching=True,
        num_gpu_blocks_override=8,
        **_ENGINE_OVERRIDES,
    ) as runner:
        engine = runner.llm.llm_engine
        baseline = _run_to_completion(engine, "gt", sampling)
        after_reset = _run_to_completion(engine, "rs", sampling, reset_at=10)

    check_outputs_almost_equal(
        outputs_0_lst=baseline,
        outputs_1_lst=after_reset,
        name_0="baseline",
        name_1="after_reset",
    )
