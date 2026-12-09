# Copyright 2025 Rebellions Inc. All rights reserved.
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

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
from vllm.config.reasoning import ReasoningConfig
from vllm.sampling_params import _SAMPLING_EPS, SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.sample.sampler import Sampler
from vllm_rbln.v1.worker.states import RequestState

# A.X-K2's vocabulary, a production size.
VOCAB_SIZE = 163840


def make_sampling_kwargs(
    num_computed: list[int], num_scheduled: list[int], prefill_len: list[int]
) -> dict[str, np.ndarray]:
    n = len(num_computed)
    batch = InputBatch(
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
    return {
        "idx_mapping_np": batch.idx_mapping_np,
        "pos_np": batch.logit_positions_np,
        "num_sampled_np": batch.num_sampled_np,
    }


def make_reasoning_config(start: list[int], end: list[int], natural_end: list[int]):
    # What initialize_token_ids derives from the parser's strings.
    config = ReasoningConfig()
    config._reasoning_start_token_ids = start
    config._reasoning_end_token_ids = end
    config._natural_reasoning_end_token_ids = natural_end
    return config


def make_sampler(
    params: Sequence[SamplingParams],
    vocab_size: int = VOCAB_SIZE,
    device: torch.device | str = "cpu",
    *,
    sampler_cls: Callable[..., Sampler] = Sampler,
    prompt_token_ids: Sequence[int] = (1, 2, 3),
    output_token_ids: Sequence[int] = (),
) -> Sampler:
    """A sampler whose slot i holds params[i]. Every request shares one prompt
    and one output so far."""
    history = [*prompt_token_ids, *output_token_ids]
    req_states = RequestState(len(params), 64, vocab_size, torch.device(device))
    for i in range(len(params)):
        req_states.all_token_ids.np[i, : len(history)] = history
        req_states.prompt_len.np[i] = len(prompt_token_ids)
        req_states.total_len.np[i] = len(history)
    sampler = sampler_cls(len(params), vocab_size, device, req_states)
    for i, p in enumerate(params):
        sampler.add_request(i, p)
    return sampler


def decode_sampling_kwargs(sampler: Sampler) -> dict[str, np.ndarray]:
    """Every slot samples its next token, after its history."""
    req_states = sampler.req_states
    n = len(req_states.total_len.np)
    return make_sampling_kwargs(
        (req_states.total_len.np - 1).tolist(),
        [1] * n,
        req_states.prompt_len.np.tolist(),
    )


def evenly_spaced_token_ids(num_ids: int, vocab_size: int = VOCAB_SIZE) -> torch.Tensor:
    """Ids spread over the whole vocab, first and last included."""
    return torch.linspace(0, vocab_size - 1, num_ids).round().to(torch.int64)


def logits_from_weights(
    weights: Sequence[int],
    vocab_size: int = VOCAB_SIZE,
    tail_mass: float = 0.01,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Weights `evenly_spaced_token_ids()` by `weights` and spreads `tail_mass` over
    the rest, rounded to `dtype`. Expected probs come from the row, not `weights`.

    For example, `logits_from_weights(weights=[1, 3], vocab_size=5, tail_mass=0.3)`
    splits 0.7 between tokens 0 and 4 at 1:3. Its softmax is [0.175, 0.1, 0.1,
    0.1, 0.525] before the bf16 rounding and [0.1747, ..., 0.5256] after it.
    """
    logits = torch.empty(vocab_size, dtype=torch.float32)
    total_weight = sum(weights)
    num_tail = vocab_size - len(weights)
    logits.fill_(math.log(tail_mass / (1.0 - tail_mass) * total_weight / num_tail))
    logits[evenly_spaced_token_ids(num_ids=len(weights), vocab_size=vocab_size)] = (
        torch.tensor(weights, dtype=torch.float32).log()
    )
    return logits.to(dtype)


def expected_probs(
    logits: torch.Tensor,
    params: Sequence[SamplingParams],
    *,
    top_k_top_p: Callable[
        [torch.Tensor, torch.Tensor | None, torch.Tensor | None], torch.Tensor
    ] = apply_top_k_top_p_pytorch,
    **request_kwargs,
) -> torch.Tensor:
    """The per-row distribution the eager sampler draws from, built from its
    own steps in float32. A greedy row is one-hot. `top_k_top_p` replaces the
    filter for a kernel that cuts differently."""
    logits = logits.to("cpu", torch.float32, copy=True)
    sampler = make_sampler(params, logits.shape[-1], **request_kwargs)
    idx_mapping = np.arange(len(params), dtype=np.int32)
    pos = sampler.req_states.total_len.np - 1
    logits = sampler.apply_sampling_params(logits, idx_mapping, pos)
    greedy = torch.nn.functional.one_hot(
        logits.argmax(dim=-1), logits.shape[-1]
    ).float()
    top_k, top_p, _ = sampler.sampling_states.get_top_k_top_p(
        idx_mapping, logits.shape[-1]
    )
    probs = top_k_top_p(logits, top_k, top_p).softmax(dim=-1)
    temperature = torch.from_numpy(sampler.sampling_states.temperature[idx_mapping])
    is_greedy = (temperature < _SAMPLING_EPS).unsqueeze(dim=1)
    return torch.where(is_greedy, greedy, probs)


def assert_samples_match(
    samples: torch.Tensor, probs: torch.Tensor, min_expected: float = 5.0
) -> None:
    """Chi-squared fit of `samples` against the 1-D `probs`. A rare-token pool
    too small to count folds into the smallest bin instead of being dropped.
    The ~10 sigma bound keeps unseeded runs from flaking."""
    samples = samples.flatten().cpu().to(torch.int64)
    probs = probs.cpu().float()
    counts = torch.bincount(samples, minlength=probs.numel()).float()

    impossible = (probs == 0) & (counts > 0)
    assert not impossible.any(), (
        f"sampled zero-probability tokens {impossible.nonzero().flatten().tolist()}"
    )

    expected = probs * samples.numel()
    common = expected >= min_expected
    rare_observed, rare_expected = counts[~common].sum(), expected[~common].sum()
    observed, expected = counts[common], expected[common]
    if rare_expected >= min_expected:
        observed = torch.cat([observed, rare_observed.view(1)])
        expected = torch.cat([expected, rare_expected.view(1)])
    elif common.any():
        smallest = expected.argmin()
        observed[smallest] += rare_observed
        expected[smallest] += rare_expected

    df = observed.numel() - 1
    if df < 1:
        # One bin left, so only the zero-probability check applies.
        return
    chi2 = ((observed - expected) ** 2 / expected).sum().item()
    bound = df + 10 * math.sqrt(2 * df)
    assert chi2 < bound, f"chi2={chi2:.1f} >= bound={bound:.1f} (df={df})"
