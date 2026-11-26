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

# The DFlash drafter's host side, the compiled graphs stubbed out: the block
# mask, where the context K/V lands in the cache, which rows are the context,
# and the drafters it refuses.

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import vllm_rbln.v1.worker.spec_decode.dflash.speculator as dflash_module
from vllm_rbln.v1.worker.spec_decode.dflash.speculator import DFlashSpeculator
from vllm_rbln.v1.worker.states import RequestState

LAYER = "model.layers.32.self_attn.attn"


def _speculator(k: int = 2, max_model_len: int = 16) -> DFlashSpeculator:
    speculator = object.__new__(DFlashSpeculator)
    speculator.num_speculative_steps = k
    speculator.num_query_per_req = 1 + k
    speculator.max_model_len = max_model_len
    speculator.max_num_tokens = 32
    speculator.req_states = RequestState(4, max_model_len)
    return speculator


class TestBlockMask:
    def test_each_query_sees_the_context_and_the_whole_block(self):
        mask = _speculator(k=2)._block_mask(np.array([3, 5]), 2)

        assert mask.shape == (2, 1, 1, 3, 16)
        # Request 0's block holds positions 3-5, request 1's 5-7.
        assert mask[0, 0, 0].sum(-1).tolist() == [6, 6, 6]
        assert mask[1, 0, 0, 0].nonzero().view(-1).tolist() == list(range(8))

    def test_a_padded_row_sees_nothing(self):
        mask = _speculator(k=1)._block_mask(np.array([2]), 4)

        assert mask.shape[0] == 4
        assert not mask[1:].any()


def _write(speculator, reqs, positions, block_table, block_size=4):
    """Write a context whose token t carries t + 1 in every head, into one
    draft layer of 2 KV heads; returns the layer's cache."""
    cache = torch.zeros(8, 2, 2, 1, block_size, 3)  # [blocks, k/v, heads, 1, S, D]
    num_context = len(positions)
    keys = (
        torch.arange(1.0, num_context + 1)
        .view(1, 1, -1, 1)
        .expand(1, 2, num_context, 3)
        .clone()
    )
    group = SimpleNamespace(
        kernel_block_size=None,
        kernel_block_stride=None,
        kv_cache_spec=SimpleNamespace(block_size=block_size),
        layer_names=[LAYER],
    )
    speculator.attn_groups = [[group]]
    speculator.block_tables = SimpleNamespace(block_tables=[np.array(block_table)])
    speculator.kv_caches = lambda: SimpleNamespace(
        caches=[cache], positions={LAYER: 0}, block_axes={LAYER: 0}
    )
    speculator.proj_buckets = (3, 32)
    speculator.proj_states = torch.zeros(32, 4)
    speculator.proj_positions = torch.zeros(1, 32, dtype=torch.int64)
    speculator.project_context_kv = lambda states, pos: (keys, -keys)
    speculator.model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name=LAYER))
                )
            ]
        )
    )
    speculator._write_context_kv(
        np.arange(len(block_table)),
        np.array(reqs),
        np.array(positions),
        torch.zeros(num_context, 4),
    )
    return cache


class TestContextWrite:
    def test_a_context_crossing_a_block_lands_at_its_positions(self):
        # Request 0's positions 2-5 cross from block 5 into block 6.
        cache = _write(_speculator(), [0, 0, 0, 0], [2, 3, 4, 5], [[5, 6, 0, 0]])

        assert cache[5, 0, :, 0, 2:4, 0].tolist() == [[1.0, 2.0]] * 2
        assert cache[6, 0, :, 0, 0:2, 0].tolist() == [[3.0, 4.0]] * 2
        assert cache[6, 1, 1, 0, 0:2, 0].tolist() == [-3.0, -4.0]
        assert cache[[0, 1, 2, 3, 4, 7]].abs().sum() == 0

    def test_each_request_writes_through_its_own_table(self):
        cache = _write(_speculator(), [0, 1], [1, 1], [[2, 0, 0, 0], [3, 0, 0, 0]])

        assert cache[2, 0, 0, 0, 1, 0] == 1.0
        assert cache[3, 0, 0, 0, 1, 0] == 2.0


def _propose(speculator, positions, num_sampled, window_offsets=None, last=None):
    """Propose with the context write and the query pass recorded; the pass
    drafts 100 + its block start for every mask."""
    calls: dict[str, tuple] = {}

    def write(slots, reqs, ctx_positions, states):
        calls["write"] = (
            reqs.tolist(),
            ctx_positions.tolist(),
            states.view(-1).tolist(),
        )

    def query(slots, block_starts, sampled, dummy):
        calls["query"] = (block_starts.tolist(), sampled.tolist())
        k = speculator.num_speculative_steps
        return np.repeat(100 + block_starts, k).astype(np.int32)

    speculator._write_context_kv = write
    speculator._run_query_pass = query
    positions = np.array(positions)
    num_reqs, query_len = positions.shape
    states = speculator.req_states
    states.total_len[:num_reqs] = last if last is not None else positions[:, -1] + 1
    states.all_token_ids[np.arange(num_reqs), states.total_len[:num_reqs] - 1] = [
        7 + i for i in range(num_reqs)
    ]
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        positions=positions,
        num_scheduled_tokens=np.full(num_reqs, query_len),
        query_len_after_padding=query_len,
        window_offsets_np=None if window_offsets is None else np.array(window_offsets),
    )
    # Row r of request i holds 10 * i + r.
    hidden = torch.tensor(
        [10.0 * i + r for i in range(num_reqs) for r in range(query_len)]
    ).view(-1, 1)
    drafts = speculator.propose(batch, {}, hidden, np.array(num_sampled))
    return drafts.tolist(), calls


class TestPropose:
    def test_a_verify_step_writes_the_accepted_run_and_drafts_past_it(self):
        speculator = _speculator(k=2)
        # Windows start at rows 0 and 1; 2 and 1 tokens were committed.
        drafts, calls = _propose(
            speculator, [[4, 5, 6], [7, 8, 9]], [2, 1], window_offsets=[0, 1]
        )

        assert calls["write"] == ([0, 0, 1], [4, 5, 8], [0.0, 1.0, 11.0])
        assert calls["query"] == ([6, 9], [7, 8])
        assert drafts == [[106, 106], [109, 109]]

    def test_a_prefill_chunk_writes_every_token_but_drafts_nothing(self):
        speculator = _speculator(k=2)
        drafts, calls = _propose(speculator, [[0, 1, 2]], [0], last=8)

        assert calls["write"][1] == [0, 1, 2]
        assert drafts == [[7, 7]]

    def test_a_block_past_max_model_len_runs_no_query_pass(self):
        speculator = _speculator(k=2, max_model_len=16)
        drafts, calls = _propose(speculator, [[13]], [1])

        assert "write" in calls and "query" not in calls
        assert drafts == [[7, 7]]


def _draft_config(**kwargs):
    config = dict(num_hidden_layers=2, layer_types=["full_attention"] * 2)
    config.update(kwargs)
    return SimpleNamespace(**config)


@pytest.mark.parametrize(
    "hf_config, refused",
    [
        (_draft_config(dflash_config={"causal": True}), "non-causal"),
        (
            _draft_config(
                layer_types=["sliding_attention", "full_attention"],
                sliding_window=8,
                dflash_config={},
            ),
            "sliding-window",
        ),
    ],
)
def test_a_drafter_the_block_mask_cannot_serve_is_refused(hf_config, refused):
    speculator = _speculator()
    speculator.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=hf_config)
        )
    )

    with pytest.raises(NotImplementedError, match=refused):
        speculator.load_model(nn.Module(), lambda fn: fn)


def test_a_drafter_with_fused_moe_is_refused(monkeypatch):
    class FakeMoERunner(nn.Module):
        pass

    monkeypatch.setattr(dflash_module, "MoERunner", FakeMoERunner)
    monkeypatch.setattr(
        dflash_module,
        "load_dflash_model",
        lambda target, config: nn.Sequential(FakeMoERunner()),
    )
    speculator = _speculator()
    speculator.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config=_draft_config(dflash_config={})
            )
        )
    )

    with pytest.raises(NotImplementedError, match="fused MoE"):
        speculator.load_model(nn.Module(), lambda fn: fn)
