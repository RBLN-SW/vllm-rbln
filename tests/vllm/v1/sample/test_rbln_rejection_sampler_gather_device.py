"""The compiled rejection sampler on serve-shaped inputs, against an exact expectation.

A decode step hands the sampler the step's logits: one row per draft plus a
bonus row per request, bucketed to 64 requests, with requests drafting fewer
than num_spec_tokens leaving gaps (the padded "slow path"). The runner either
gathers the step's rows first (`logits_indices`) or, since the hostopt commits,
composes the sampler's indices with the step's and passes the whole logits.
Both paths must produce the greedy decision exactly: accept each draft that is
its target row's argmax, recover the argmax at the first mismatch, and emit the
bonus row's argmax after a full acceptance. A random row with top_k=1 draws
the same argmax, which exercises the top-k/top-p graph variant on the same
data movement.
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

VOCAB_SIZE = 262144  # Gemma4
NUM_SPEC_TOKENS = 4
BUCKET = 64
BATCH_SIZES = [1, 7, 33, 60, 63, 64]


def _sampling_metadata(batch_size: int, greedy: bool, device: torch.device):
    """What InputBatch._make_sampling_metadata hands the sampler: device
    tensors, or None for a field no request uses."""
    if greedy:
        temperature = top_k = top_p = None
    else:
        temperature = torch.ones(batch_size, dtype=torch.float32, device=device)
        top_k = torch.ones(batch_size, dtype=torch.int32, device=device)
        top_p = torch.ones(batch_size, dtype=torch.float32, device=device)
    return SamplingMetadata(
        temperature=temperature,
        all_greedy=greedy,
        all_random=not greedy,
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


def _step(seed: int, batch_size: int):
    """A decode step's logits, drafts and metadata, laid out as the runner does.

    Request i owns rows i*(K+1) .. i*(K+1)+K of the model's logits; it drafted
    n_i tokens, so the step samples rows i*(K+1) .. i*(K+1)+n_i (targets, then
    the bonus). Every row has one token lifted far above the rest, so its argmax
    is unambiguous in bfloat16. Each draft is that argmax with probability 0.7.
    """
    rng = np.random.default_rng(seed)
    rows = batch_size * (NUM_SPEC_TOKENS + 1)
    logits = torch.from_numpy(rng.standard_normal((rows, VOCAB_SIZE), dtype=np.float32))
    argmax = rng.integers(0, VOCAB_SIZE, rows)
    logits[np.arange(rows), argmax] += 12.0
    num_draft = rng.choice(
        [NUM_SPEC_TOKENS, NUM_SPEC_TOKENS, NUM_SPEC_TOKENS, 3, 2, 1, 0], batch_size
    )
    if batch_size == BUCKET and seed % 2 == 0:
        num_draft[:] = NUM_SPEC_TOKENS  # the fast path: no padding at all
    drafts: list[list[int]] = []
    logits_indices: list[int] = []
    target_idx: list[int] = []
    bonus_idx: list[int] = []
    expected: list[list[int]] = []
    for i, n in enumerate(num_draft):
        base = i * (NUM_SPEC_TOKENS + 1)
        row_drafts = [
            int(argmax[base + j])
            if rng.random() < 0.7
            else int(rng.integers(0, VOCAB_SIZE))
            for j in range(n)
        ]
        drafts.append(row_drafts)
        start = len(logits_indices)
        logits_indices.extend(range(base, base + n + 1))
        target_idx.extend(range(start, start + n))
        bonus_idx.append(start + n)
        out = []
        for j, d in enumerate(row_drafts):
            if d == argmax[base + j]:
                out.append(d)
            else:
                out.append(int(argmax[base + j]))
                break
        else:
            out.append(int(argmax[base + n]))
        expected.append(out + [PLACEHOLDER_TOKEN_ID] * (NUM_SPEC_TOKENS + 1 - len(out)))
    num_draft = [int(n) for n in num_draft]
    cu_draft = np.cumsum(num_draft, dtype=np.int32)
    cu_sampled = np.cumsum([n + 1 for n in num_draft], dtype=np.int32)
    metadata = SpecDecodeMetadata(
        draft_token_ids=torch.tensor(sum(drafts, []), dtype=torch.int32),
        num_draft_tokens=num_draft,
        cu_num_draft_tokens=torch.from_numpy(cu_draft),
        cu_num_sampled_tokens=torch.from_numpy(cu_sampled),
        target_logits_indices=torch.tensor(target_idx, dtype=torch.int32),
        bonus_logits_indices=torch.tensor(bonus_idx, dtype=torch.int32),
        logits_indices=torch.tensor(logits_indices, dtype=torch.int32),
    )
    return logits, metadata, expected


@pytest.fixture(scope="module")
def sampler():
    return RBLNRejectionSampler(
        RBLNSampler(),
        spec_config=SimpleNamespace(
            num_speculative_tokens=NUM_SPEC_TOKENS, rejection_sample_method="standard"
        ),
        use_rbln_sampler=True,
    )


def _run(sampler, metadata, logits, sampling_metadata, batch_size):
    padded = runner_module._pad_spec_decode_metadata(metadata, BUCKET)
    padded_sampling = runner_module._pad_sampling_metadata(sampling_metadata, BUCKET)
    out = sampler(padded, None, logits, padded_sampling)
    return out.sampled_token_ids[:batch_size].cpu().tolist()


@pytest.mark.use_device
@pytest.mark.parametrize("greedy", [True, False], ids=["greedy", "random-top1"])
@pytest.mark.parametrize("batch_size", BATCH_SIZES)
@pytest.mark.parametrize("seed", range(3))
def test_both_gather_paths_sample_the_expected_tokens(
    sampler, seed, batch_size, greedy
):
    device = torch.device(current_platform.device_type)
    logits, metadata, expected = _step(seed * 100 + batch_size, batch_size)
    logits = logits.to(device, torch.bfloat16)
    sampling_metadata = _sampling_metadata(batch_size, greedy, device)

    # The runner's original path: the step's rows gathered first.
    gathered = torch.index_select(logits, 0, metadata.logits_indices.to(device))
    assert _run(sampler, metadata, gathered, sampling_metadata, batch_size) == expected

    # The hostopt path: the sampler's indices composed with the step's.
    if not hasattr(runner_module, "_compose_sampler_indices"):
        pytest.skip("this tree gathers the logits before the sampler")
    composed = runner_module._compose_sampler_indices(metadata, metadata.logits_indices)
    assert _run(sampler, composed, logits, sampling_metadata, batch_size) == expected
