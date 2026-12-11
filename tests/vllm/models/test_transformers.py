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
"""The RBLN subclass of upstream's Transformers modeling backend keeps the
runner's batch axis through the forward."""

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_rbln.models.transformers.model import TransformersForCausalLM


def test_the_forward_keeps_the_runners_batch_axis():
    model = TransformersForCausalLM.__new__(TransformersForCausalLM)
    torch.nn.Module.__init__(model)
    hidden_states = torch.randn(2, 3, 4)
    model.model = Mock(return_value=(hidden_states,))
    model.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    model._output_aux_hidden_states_kwargs = {}
    input_ids = torch.zeros(2, 3, dtype=torch.long)
    positions = torch.arange(3).expand(2, 3)

    assert model.forward(input_ids, positions) is hidden_states
    kwargs = model.model.call_args.kwargs
    assert kwargs["input_ids"] is input_ids
    assert kwargs["position_ids"] is positions
    assert kwargs["use_cache"] is False
