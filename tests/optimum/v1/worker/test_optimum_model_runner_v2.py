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
