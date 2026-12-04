# SPDX-License-Identifier: Apache-2.0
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
"""The compiled rejection sampler draws by the target probabilities.

`rbln::rejection_sample` samples every target row (top-k / top-p on the
temperature-scaled logits) and accepts a draft iff the draw equals it; the draw
at the first mismatch is the recovered token, and a fully accepted request
draws its bonus row. So on rows with a known distribution the statistics are
exact: a draft t is accepted with p'(t), the recovered token follows p'
restricted to the other tokens, and the bonus follows the bonus row. Rows are
serve-shaped (64 requests, 4 drafts, the Gemma4 vocabulary) and the serve's
sampling parameters (top_k 64, top_p 0.95); a temperature below 1 checks the
1/T scaling on the same rows.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.platforms import current_platform
from vllm.v1.sample.logits_processor import LogitsProcessors
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

import vllm_rbln.v1.worker.rbln_model_runner as runner_module
from vllm_rbln.v1.sample.rbln_rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
    RBLNRejectionSampler,
)
from vllm_rbln.v1.sample.rbln_sampler import RBLNSampler

VOCAB_SIZE = 262144
K = 4
B = 64
REPEATS = 40
TOL = 0.04  # 2,560+ draws per statistic: binomial std < 0.01


@pytest.fixture(scope="module")
def sampler():
    return RBLNRejectionSampler(
        RBLNSampler(),
        spec_config=SimpleNamespace(
            num_speculative_tokens=K, rejection_sample_method="standard"
        ),
        use_rbln_sampler=True,
    )


def _sampling_metadata(temperature: float, device):
    return SamplingMetadata(
        temperature=torch.full((B,), temperature, dtype=torch.float32, device=device),
        all_greedy=False,
        all_random=True,
        top_p=torch.full((B,), 0.95, dtype=torch.float32, device=device),
        top_k=torch.full((B,), 64, dtype=torch.int32, device=device),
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


def _metadata(drafts: np.ndarray):
    """Every request drafts K tokens: the fast path, rows i*(K+1) .. i*(K+1)+K."""
    n = [K] * B
    return SpecDecodeMetadata(
        draft_token_ids=torch.tensor(drafts.reshape(-1), dtype=torch.int32),
        num_draft_tokens=n,
        cu_num_draft_tokens=torch.from_numpy(np.cumsum(n, dtype=np.int32)),
        cu_num_sampled_tokens=torch.from_numpy(np.cumsum([K + 1] * B, dtype=np.int32)),
        target_logits_indices=torch.tensor(
            [i * (K + 1) + j for i in range(B) for j in range(K)], dtype=torch.int32
        ),
        bonus_logits_indices=torch.tensor(
            [i * (K + 1) + K for i in range(B)], dtype=torch.int32
        ),
        logits_indices=torch.arange(B * (K + 1), dtype=torch.int32),
    )


def _rows(rng, target_p, bonus_p):
    """Logits for one step: each target row holds `target_p` on 3 random tokens,
    each bonus row `bonus_p` on 3 others; everything else is far below.
    Returns the logits and the per-row token ids [B, K+1, 3]."""
    rows = B * (K + 1)
    logits = np.full((rows, VOCAB_SIZE), -30.0, dtype=np.float32)
    toks = np.zeros((B, K + 1, 3), dtype=np.int64)
    for i in range(B):
        for j in range(K + 1):
            p = bonus_p if j == K else target_p
            t = rng.choice(VOCAB_SIZE, 3, replace=False)
            logits[i * (K + 1) + j, t] = np.log(p)
            toks[i, j] = t
    return torch.from_numpy(logits), toks


def _draw(sampler, logits, metadata, sampling_metadata):
    padded = runner_module._pad_spec_decode_metadata(metadata, B)
    padded_sampling = runner_module._pad_sampling_metadata(sampling_metadata, B)
    out = sampler(padded, None, logits, padded_sampling)
    return out.sampled_token_ids[:B].cpu().numpy()


def _scaled(p, temperature):
    q = np.asarray(p, dtype=np.float64) ** (1.0 / temperature)
    return q / q.sum()


@pytest.mark.use_device
@pytest.mark.parametrize("temperature", [1.0, 0.5], ids=["T1", "T0.5"])
def test_accept_and_recover_follow_the_target_rows(sampler, temperature):
    """Drafts are always the row's second token, so each draft is accepted with
    p'(t1) and the recovered token is t0 or t2 in proportion p'(t0) : p'(t2)."""
    device = torch.device(current_platform.device_type)
    target_p = [
        0.5,
        0.3,
        0.2,
    ]  # top_p 0.95 keeps all three (cumulative 0.8 before the last)
    p = _scaled(target_p, temperature)
    rng = np.random.default_rng(0)
    sm = _sampling_metadata(temperature, device)
    accepted = []  # per request, the accepted draft count
    recovered = {0: 0, 2: 0}
    draws = []
    for _ in range(REPEATS):
        logits, toks = _rows(rng, target_p, [0.6, 0.25, 0.15])
        drafts = toks[:, :K, 1]  # the second token of every target row
        out = _draw(sampler, logits.to(device, torch.bfloat16), _metadata(drafts), sm)
        draws.append(out.copy())
        for i in range(B):
            row = out[i]
            n = 0
            while n < K and row[n] == drafts[i, n]:
                n += 1
            accepted.append(n)
            if n < K:
                tok = row[n]
                which = [w for w in (0, 2) if toks[i, n, w] == tok]
                assert which, f"request {i}: recovered token {tok} is not in its row"
                recovered[which[0]] += 1
                assert all(x == PLACEHOLDER_TOKEN_ID for x in row[n + 1 :]), row
    assert any((d != draws[0]).any() for d in draws[1:]), (
        "every step drew the same tokens"
    )
    # Accepted drafts: P(n >= m) = p'(t1)^m.
    a = np.asarray(accepted)
    for m in range(1, K + 1):
        assert abs((a >= m).mean() - p[1] ** m) < TOL, (m, (a >= m).mean(), p[1] ** m)
    # Recovered token: p' restricted to {t0, t2}.
    total = recovered[0] + recovered[2]
    assert abs(recovered[0] / total - p[0] / (p[0] + p[2])) < TOL, recovered


@pytest.mark.use_device
def test_bonus_follows_its_row_after_a_full_acceptance(sampler):
    """A target row of one near-certain token (top_p 0.95 keeps only it) accepts
    every draft, so each request draws its bonus row: [0.6, 0.25, 0.15]."""
    device = torch.device(current_platform.device_type)
    bonus_p = [0.6, 0.25, 0.15]
    rng = np.random.default_rng(1)
    sm = _sampling_metadata(1.0, device)
    counts = np.zeros(3)
    draws = []
    for _ in range(REPEATS):
        logits, toks = _rows(rng, [0.98, 0.015, 0.005], bonus_p)
        drafts = toks[:, :K, 0]
        out = _draw(sampler, logits.to(device, torch.bfloat16), _metadata(drafts), sm)
        draws.append(out.copy())
        for i in range(B):
            assert (out[i, :K] == drafts[i]).all(), (i, out[i], drafts[i])
            which = np.nonzero(toks[i, K] == out[i, K])[0]
            assert len(which) == 1, f"request {i}: bonus {out[i, K]} is not in its row"
            counts[which[0]] += 1
    assert any((d != draws[0]).any() for d in draws[1:]), (
        "every step drew the same tokens"
    )
    freq = counts / counts.sum()
    assert np.abs(freq - np.asarray(bonus_p)).max() < TOL, freq
