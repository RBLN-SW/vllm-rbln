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

import torch

from vllm_rbln.v1.worker.states import RequestState


def test_the_slot_freed_last_is_reused_first():
    # Every TP rank frees in one order, so this keeps their slots in step.
    states = RequestState(4, 16, 8, torch.device("cpu"))
    states.add_request("a", 1, [1], 0)
    states.add_request("b", 1, [1], 0)
    freed = states.remove_request("a")
    states.add_request("c", 1, [1], 0)
    assert states.req_id_to_index["c"] == freed


def test_a_resumed_request_keeps_its_output_apart_from_its_prompt():
    # A resumed request arrives new, its prefill running past the prompt into
    # the output it had generated; penalties count the two apart.
    states = RequestState(2, 16, 8, torch.device("cpu"))
    states.add_request(
        "a", prompt_len=3, all_token_ids=[1, 2, 3, 7, 8], num_computed_tokens=0
    )
    idx = states.req_id_to_index["a"]
    assert states.prompt_len.np[idx] == 3
    assert states.prefill_len.np[idx] == 5
    assert states.total_len.np[idx] == 5
    assert states.all_token_ids.np[idx, :5].tolist() == [1, 2, 3, 7, 8]


def test_removing_an_unknown_request_frees_nothing():
    states = RequestState(2, 16, 8, torch.device("cpu"))
    assert states.remove_request("never-added") is None
    assert len(states.free_indices) == 2
