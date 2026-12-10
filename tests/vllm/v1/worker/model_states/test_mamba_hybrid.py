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
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_rbln.v1.worker.model_states.default import DefaultModelState
from vllm_rbln.v1.worker.model_states.mamba_hybrid import RBLNMambaHybridModelState


def _hybrid_state(monkeypatch, *, spec=True):
    """A recurrent-state model's state, its builder calls recorded."""
    import vllm_rbln.v1.worker.model_states.mamba_hybrid as mamba_hybrid

    config = MagicMock()
    config.scheduler_config.max_num_seqs = 4
    config.speculative_config = MagicMock() if spec else None
    state = RBLNMambaHybridModelState(config, nn.Module(), None, "cpu")
    calls: list = []
    monkeypatch.setattr(
        mamba_hybrid, "build_attn_metadata", lambda *args: calls.append(args[4])
    )
    monkeypatch.setattr(
        DefaultModelState,
        "prepare_attn",
        lambda self, *args: calls.append("default"),
    )
    spec = MambaSpec(block_size=16, shapes=((1,),), dtypes=(torch.float32,))
    state.initialize_kv_cache(
        SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)])
    )
    return state, calls


def _hybrid_step(slots, computed, scheduled, *, window=3, decode=True):
    computed = np.array(computed)
    return SimpleNamespace(
        num_reqs=len(slots),
        idx_mapping_np=np.array(slots),
        num_computed_tokens_np=computed,
        num_scheduled_tokens=np.array(scheduled),
        positions=computed[:, None] + np.arange(window),
        input_ids=np.zeros((len(slots), window), dtype=np.int64),
        decode_graph_eligible=decode,
    )


def _new_req(num_computed):
    return SimpleNamespace(num_computed_tokens=num_computed, prefill_token_ids=None)


def test_a_verify_step_replays_the_drafts_the_last_one_accepted(monkeypatch):
    state, calls = _hybrid_state(monkeypatch)
    state.add_request(2, _new_req(0))
    state.add_request(0, _new_req(4))
    # A prefill chunk of 6 tokens, sampling the first token.
    prefill = _hybrid_step([2], [0], [6], window=8, decode=False)
    state.preprocess_state(prefill)
    state.prepare_attn(prefill, (), [], None)
    state.postprocess_state(np.array([2]), np.array([1]))
    # Slot 2 verifies 1 + 2 drafts, slot 0 carries no drafts (slack 2).
    verify = _hybrid_step([2, 0], [6, 4], [3, 1])
    state.preprocess_state(verify)
    state.prepare_attn(verify, (), [], None)
    state.postprocess_state(np.array([2, 0]), np.array([3, 1]))
    # Slot 2 accepted both drafts last step; slot 0 its one token.
    after = _hybrid_step([2, 0], [9, 5], [3, 3])
    state.preprocess_state(after)
    state.prepare_attn(after, (), [], None)

    assert calls[0] == "default"
    first, second = calls[1], calls[2]
    assert first["num_accepted"].tolist() == [0, 0]
    assert first["state_load_pos"].tolist() == [5, 3]
    assert first["back_pad"].tolist() == [0, 2]
    assert second["num_accepted"].tolist() == [2, 0]
    # The last positions of the previous step, past rejected drafts included.
    assert second["state_load_pos"].tolist() == [8, 4]
    assert second["back_pad"].tolist() == [0, 0]


def test_a_new_request_in_a_reused_slot_replays_nothing(monkeypatch):
    state, calls = _hybrid_state(monkeypatch)
    state.add_request(1, _new_req(0))
    step = _hybrid_step([1], [6], [3])
    state.preprocess_state(step)
    state.postprocess_state(np.array([1]), np.array([3]))
    # Preempted, then resumed from a prefix hit of 4 tokens.
    state.add_request(1, _new_req(4))
    step = _hybrid_step([1], [4], [3])
    state.preprocess_state(step)
    state.prepare_attn(step, (), [], None)

    assert calls[-1]["num_accepted"].tolist() == [0]
    assert calls[-1]["state_load_pos"].tolist() == [3]


@pytest.mark.parametrize("max_len, window", [(16, 2), (16, 4), (13, 4)])
def test_a_verify_past_the_context_end_keeps_state_positions(
    monkeypatch, max_len, window
):
    state, calls = _hybrid_state(monkeypatch)
    assert not state.can_shift_decode_window
    state.add_request(0, _new_req(max_len - 1))
    step = _hybrid_step([0], [max_len - 1], [1], window=window)
    state.preprocess_state(step)
    state.prepare_attn(step, (), [], None)

    kwargs = calls[0]
    assert kwargs["back_pad"].tolist() == [window - 1]
    assert kwargs["state_load_pos"].tolist() == [max_len - 2]
    assert state.state_pos[0] == max_len - 1


def test_a_warm_up_verify_replays_nothing(monkeypatch):
    state, calls = _hybrid_state(monkeypatch)
    state.prepare_attn(_hybrid_step([0, 0], [0, 0], [3, 3]), (), [], None)

    assert all(t.tolist() == [0, 0] for t in calls[0].values())


def test_without_drafts_a_hybrid_model_builds_as_any_other(monkeypatch):
    state, calls = _hybrid_state(monkeypatch, spec=False)
    state.add_request(0, _new_req(0))
    step = _hybrid_step([0], [6], [1], window=1)
    state.preprocess_state(step)
    state.prepare_attn(step, (), [], None)

    assert calls == ["default"]
