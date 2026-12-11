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

"""What the RBLN SmolLM3 adds to Llama: attention that skips the rotary
embedding on a NoPE layer."""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_rbln.models.smollm3.model import SmolLM3Attention


def _attention(use_rope: bool) -> SmolLM3Attention:
    attn = object.__new__(SmolLM3Attention)
    nn.Module.__init__(attn)
    attn.use_rope = use_rope
    attn.q_size, attn.kv_size = 4, 2
    attn.qkv_proj = Mock(return_value=(torch.arange(8.0).expand(3, 8), None))
    attn.rotary_emb = Mock(side_effect=lambda positions, q, k: (q + 1, k + 1))
    attn.attn = Mock(side_effect=lambda q, k, v: torch.cat([q, k, v], dim=-1))
    attn.o_proj = Mock(side_effect=lambda x: (x, None))
    return attn


@pytest.mark.parametrize("use_rope", [True, False])
def test_the_rotary_embedding_is_applied_only_on_rope_layers(use_rope):
    attn = _attention(use_rope)
    positions = torch.arange(3)
    hidden_states = torch.zeros(3, 8)

    output = attn(positions, hidden_states)

    qkv = torch.arange(8.0).expand(3, 8)
    q, k, v = qkv.split([4, 2, 2], dim=-1)
    if use_rope:
        attn.rotary_emb.assert_called_once()
        q, k = q + 1, k + 1
    else:
        attn.rotary_emb.assert_not_called()
    assert torch.equal(output, torch.cat([q, k, v], dim=-1))
