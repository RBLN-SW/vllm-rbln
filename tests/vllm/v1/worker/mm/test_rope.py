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

import numpy as np
import torch


def test_m_rope_positions_are_the_model_s_in_the_prefill_and_shifted_past_it():
    from vllm_rbln.v1.worker.mm.rope import RopeState

    state = RopeState(num_dims=3, max_num_reqs=4)
    prompt = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2], [0, 1, 2, 1]])
    model = SimpleNamespace(get_mrope_input_positions=lambda ids, mm: (prompt, -2))
    state.init_prefill_positions(2, model, [9, 9, 9, 9], [])

    # The last prompt row, then two decoded past it.
    positions = state.get_positions(np.array([2]), np.array([[3, 4, 5]]))

    assert positions.tolist() == [[[1, 2, 3]], [[2, 2, 3]], [[1, 2, 3]]]
