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
from unittest import mock

import numpy as np
import pytest
import torch

from vllm_rbln.v1.worker.spec_decode.gemma4.speculator import Gemma4Speculator
from vllm_rbln.v1.worker.states import RequestState


def test_gemma4_drafts_from_each_request_s_last_verified_position():
    # The assistant queries the position a request verified last, with the
    # token after it and the target's hidden state there; a request that
    # sampled nothing drafts nothing.
    spec = object.__new__(Gemma4Speculator)
    spec.strict_kv_producer = False
    spec.req_states = RequestState(2, 20, 8, torch.device("cpu"))
    spec.req_states.total_len.np[:] = [12, 7]
    spec.req_states.all_token_ids.np[:] = np.arange(40).reshape(2, 20)
    seen: dict[str, list] = {}

    def run_draft(slots, positions, token_ids, hidden_states):
        seen.update(
            slots=slots.tolist(),
            positions=positions.tolist(),
            token_ids=token_ids.tolist(),
            hidden=hidden_states[:, 0].tolist(),
        )
        return np.array([[5, 6], [7, 8]], dtype=np.int32)

    spec._run_draft = run_draft
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping_np=np.array([0, 1]),
        window_offsets_np=np.array([0, 0]),
        num_scheduled_tokens=np.array([3, 3]),
        positions=np.array([[8, 9, 10], [4, 5, 6]]),
        query_len_after_padding=3,
        num_reqs_after_padding=2,
        decode_graph_eligible=True,
    )
    hidden = torch.arange(6, dtype=torch.float32).view(6, 1)

    drafts = spec.propose(batch, {}, hidden, num_sampled=np.array([2, 0]))

    # Request 0 verified rows 0..1, so drafts from position 9 with token 10.
    assert seen["positions"][0] == 9
    assert seen["token_ids"][0] == 10
    assert seen["hidden"][0] == 1.0
    assert drafts[0].tolist() == [5, 6]
    # Request 1 sampled nothing: its last token, which the scheduler drops.
    assert drafts[1].tolist() == [26, 26]


@pytest.mark.parametrize("lockstep", [False, True])
def test_gemma4_runs_no_draft_on_a_step_that_sampled_nothing(lockstep):
    # The assistant writes no KV, so a mid-prefill chunk has nothing to run
    # for, unless a peer's MoE all-gather waits for this rank's pass.
    spec = object.__new__(Gemma4Speculator)
    spec.strict_kv_producer = False
    spec.dp_lockstep = lockstep
    spec.num_speculative_steps = 2
    spec.req_states = RequestState(1, 20, 8, torch.device("cpu"))
    spec.req_states.total_len.np[:] = [7]
    spec.req_states.all_token_ids.np[:] = np.arange(20)
    spec._run_draft = mock.MagicMock(return_value=np.array([[5, 6]], dtype=np.int32))
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0]),
        window_offsets_np=None,
        num_scheduled_tokens=np.array([3]),
        positions=np.array([[4, 5, 6]]),
        query_len_after_padding=3,
        num_reqs_after_padding=1,
        decode_graph_eligible=False,
    )

    drafts = spec.propose(batch, {}, torch.zeros(3, 1), num_sampled=np.array([0]))

    assert spec._run_draft.called == lockstep
    assert drafts.tolist() == ([[6, 6]] if lockstep else [[]])


def test_gemma4_drafts_nothing_on_a_prefill_step():
    # The step that ends a prompt samples a token, yet the assistant's pass is
    # not run for it: the first decode verifies no drafts.
    spec = object.__new__(Gemma4Speculator)
    spec.strict_kv_producer = False
    spec.dp_lockstep = False
    spec.req_states = RequestState(1, 20, 8, torch.device("cpu"))
    spec.req_states.total_len.np[:] = [4]
    spec._run_draft = mock.MagicMock(return_value=np.array([[5, 6]], dtype=np.int32))
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0]),
        window_offsets_np=None,
        num_scheduled_tokens=np.array([3]),
        positions=np.array([[0, 1, 2]]),
        query_len_after_padding=3,
        num_reqs_after_padding=1,
        decode_graph_eligible=False,
    )

    drafts = spec.propose(batch, {}, torch.zeros(3, 1), num_sampled=np.array([1]))

    assert drafts.shape == (1, 0)
    spec._run_draft.assert_not_called()


def test_a_gemma4_producer_runs_no_draft():
    # The assistant writes no KV, so a producer has nothing to hand over.
    spec = object.__new__(Gemma4Speculator)
    spec.strict_kv_producer = True
    spec.num_speculative_steps = 2
    spec._run_draft = mock.MagicMock()
    batch = SimpleNamespace(num_reqs=1, idx_mapping_np=np.zeros(1, np.int32))

    drafts = spec.propose(batch, {}, torch.zeros(1, 1), num_sampled=np.array([1]))
    spec.dummy_run(batch, {}, torch.zeros(1, 1))

    assert drafts.tolist() == [[0, 0]]
    spec._run_draft.assert_not_called()


def test_gemma4_s_graph_feeds_each_draft_and_hidden_state_to_the_next_step():
    seen = []

    class Assistant:
        # Samples its input id + 1; the hidden state it feeds back counts steps.
        def __call__(self, *, input_ids, positions, hidden_states):
            seen.append(hidden_states.view(-1).tolist())
            return input_ids.float().view(-1, 1), hidden_states + 1

        def compute_logits(self, hidden_states):
            ids = hidden_states.view(-1).long() + 1
            return torch.nn.functional.one_hot(ids, 64).float()

    spec = object.__new__(Gemma4Speculator)
    spec.num_speculative_steps = 3
    spec.model = Assistant()
    spec.compile_graphs(lambda fn: fn)

    draft_ids = spec.draft_steps(
        torch.tensor([[30], [31]]),
        torch.zeros(2, 1, dtype=torch.int64),
        torch.zeros(2, 1, 1),
    )

    assert draft_ids.tolist() == [[31, 32, 33], [32, 33, 34]]
    assert seen == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
