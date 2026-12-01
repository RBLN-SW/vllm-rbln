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

import pytest
import torch
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_rbln.v1.worker.optimum_model_runner_v2 import RBLNOptimumModelRunnerV2


@pytest.mark.parametrize(
    ("sort_batch_by_length", "num_computed_long", "expected_req_ids"),
    [
        (False, 32, ["short", "long"]),
        (True, 32, ["long", "short"]),
        (True, 0, ["short", "long"]),
    ],
)
def test_gather_batch_req_state_orders_decode_by_length_when_required(
    sort_batch_by_length, num_computed_long, expected_req_ids
):
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64, get_vocab_size=lambda: 64),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = RBLNOptimumModelRunnerV2(config, torch.device("cpu"))
    runner.sort_batch_by_length = sort_batch_by_length
    runner.req_states.add_request("long", 32, list(range(32)), num_computed_long, 8)
    runner.req_states.add_request("short", 8, list(range(8)), 8, 8)
    req_id_to_index = runner.req_states.req_id_to_index.copy()

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"short": 1, "long": 1}
    scheduler_output.total_num_scheduled_tokens = 2

    batch_state, uniform_decode_token_count = runner.gather_batch_req_state(
        scheduler_output, dummy_run=False
    )

    assert batch_state is not None
    assert batch_state.req_ids == expected_req_ids
    assert batch_state.idx_mapping_np.tolist() == [
        req_id_to_index[req_id] for req_id in expected_req_ids
    ]
    assert batch_state.num_scheduled_tokens.tolist() == [1, 1]
    assert batch_state.prefill_len_np.tolist() == [
        {"short": 8, "long": 32}[req_id] for req_id in expected_req_ids
    ]
    assert batch_state.is_prefilling_np.tolist() == [
        req_id == "long" and num_computed_long == 0 for req_id in expected_req_ids
    ]
    assert uniform_decode_token_count == (1 if num_computed_long else None)
    assert runner.req_states.req_id_to_index == req_id_to_index


@pytest.mark.parametrize(
    ("token_ids", "next_prefill_token"),
    [([9, 8, 7, 6, 5], 5), ([9, 8, 7, 6], 0)],
)
def test_prepare_inputs_for_single_chunked_prefill(token_ids, next_prefill_token):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64, get_vocab_size=lambda: 64, rswa_window=None
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = RBLNOptimumModelRunnerV2(config, torch.device("cpu"))
    runner.req_states.add_request("prompt", len(token_ids), token_ids, 2, 8)
    req_index = runner.req_states.req_id_to_index["prompt"]
    runner.req_states.next_prefill_tokens[0, req_index] = 63

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"prompt": 2}
    scheduler_output.total_num_scheduled_tokens = 2
    batch_req_state, _ = runner.gather_batch_req_state(
        scheduler_output, dummy_run=False
    )
    assert batch_req_state is not None

    input_batch = runner.prepare_inputs(scheduler_output, batch_req_state)

    assert input_batch.req_ids == ["prompt"]
    assert input_batch.idx_mapping.tolist() == [req_index]
    assert input_batch.input_ids.tolist() == [7, 6]
    assert input_batch.positions.tolist() == [2, 3]
    assert input_batch.query_start_loc.tolist() == [0, 2]
    assert input_batch.seq_lens.tolist() == [4]
    assert input_batch.logits_indices.tolist() == [1]
    assert (
        runner.req_states.next_prefill_tokens[0, req_index].item() == next_prefill_token
    )


@pytest.mark.parametrize("scheduled_req_ids", [["short"], ["short", "long"]])
def test_prepare_inputs_for_decode_uses_last_sampled_tokens(scheduled_req_ids):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64, get_vocab_size=lambda: 64, rswa_window=None
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = RBLNOptimumModelRunnerV2(config, torch.device("cpu"))
    runner.sort_batch_by_length = True
    state = runner.req_states
    state.add_request("short", 8, list(range(8)), 8, 8)
    state.add_request("long", 32, list(range(33)), 33, 8)
    state.last_sampled_tokens[state.req_id_to_index["short"], 0] = 59
    state.last_sampled_tokens[state.req_id_to_index["long"], 0] = 61
    runner.input_buffers.input_ids.fill_(63)

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = dict.fromkeys(scheduled_req_ids, 1)
    scheduler_output.total_num_scheduled_tokens = len(scheduled_req_ids)
    batch_req_state, _ = runner.gather_batch_req_state(
        scheduler_output, dummy_run=False
    )
    assert batch_req_state is not None

    input_batch = runner.prepare_inputs(scheduler_output, batch_req_state)

    expected_req_ids = scheduled_req_ids[::-1]
    num_reqs = len(expected_req_ids)
    assert not input_batch.has_prefill
    assert input_batch.req_ids == expected_req_ids
    assert input_batch.input_ids.tolist() == [
        {"short": 59, "long": 61}[req_id] for req_id in expected_req_ids
    ]
    assert input_batch.positions.tolist() == [
        {"short": 8, "long": 33}[req_id] for req_id in expected_req_ids
    ]
    assert input_batch.seq_lens.tolist() == [
        {"short": 9, "long": 34}[req_id] for req_id in expected_req_ids
    ]
    assert input_batch.query_start_loc.tolist() == list(range(num_reqs + 1))
    assert input_batch.logits_indices.tolist() == list(range(num_reqs))
