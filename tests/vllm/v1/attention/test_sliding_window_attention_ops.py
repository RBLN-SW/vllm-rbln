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

"""Sliding-window layers call one of two torch custom ops: swa_v0 (the
one-block window cache) or swa_v1 (the paged, append-only cache)."""

import pytest
import torch

from vllm_rbln.v1.attention.ops import sliding_window_attention as swa


@pytest.fixture
def calls(monkeypatch):
    recorded = []

    def recorder(name):
        def call(*args, **kwargs):
            recorded.append((name, args, kwargs))
            return torch.zeros(1)

        return call

    for name in (
        "swa_v0",
        "swa_v1",
        "sliding_window_attention_v1",
        "sliding_window_attention_naive_prefill",
        "sliding_window_attention_naive_decode",
    ):
        monkeypatch.setattr(
            torch.ops.rbln_custom_ops, name, recorder(name), raising=False
        )
    return recorded


def _head(batch):
    q = torch.zeros(batch, 1, 1, 1, 8)
    cache = torch.zeros(batch, 2, 1, 1, 4, 8)
    seq = torch.zeros(batch, 1, dtype=torch.int32)
    return q, q, q, cache, seq, seq, torch.tensor(1.0)


def test_prefill_calls_swa_v0_with_one_block_per_row(calls):
    sinks = torch.zeros(1, 1)
    swa.sliding_window_attention_naive_prefill(
        *_head(1),
        torch.tensor([7]),  # the prefill table is [1]
        sinks,
        use_custom_kernel=False,
        is_prompt_sorted=True,
    )
    [(name, args, kwargs)] = calls
    assert name == "swa_v0"
    assert args[7].tolist() == [[7]]
    assert kwargs == {"sinks": sinks, "is_prompt_sorted": True}


def test_decode_calls_swa_v0_with_the_mask(calls):
    tables = torch.tensor([[7], [3]])
    mask = torch.ones(2, 1, 1, 4)
    swa.sliding_window_attention_naive_decode(
        *_head(2),
        tables,
        mask,
        None,
        use_custom_kernel=False,
        is_prompt_sorted=True,
    )
    [(name, args, kwargs)] = calls
    assert name == "swa_v0"
    assert args[7] is tables
    assert kwargs == {"attn_mask": mask, "sinks": None, "is_prompt_sorted": True}


def test_append_path_calls_swa_v1(calls):
    q, k, v, cache, seq, _, scale = _head(2)
    tables = torch.tensor([[1, 2], [3, 4]])
    swa.swa_v1(q, k, v, cache, seq, scale, tables, 4)
    [(name, args, _kwargs)] = calls
    assert name == "swa_v1"
    assert args[6] is tables
    assert args[7] == 4
    assert args[8] is True  # no mask: the converter derives the causal window
