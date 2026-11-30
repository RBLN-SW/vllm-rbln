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

"""Muse-Glimmer attention on RBLN's [batch, seq, width] hidden states.

Stand-in projections around upstream's weightless QK-norm -- no checkpoint, no
device.
"""

from types import SimpleNamespace

import torch
from vllm.model_executor.models.muse_glimmer import MuseGlimmerRMSNorm

from vllm_rbln.patches.muse_glimmer import muse_glimmer_attention_forward

HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 16, 4, 2, 8


def _attention() -> SimpleNamespace:
    torch.manual_seed(0)
    q_size, kv_size = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    w_qkv = torch.randn(q_size + 2 * kv_size, HIDDEN)
    w_gate = torch.randn(q_size, HIDDEN)
    w_o = torch.randn(HIDDEN, q_size)
    return SimpleNamespace(
        q_size=q_size,
        kv_size=kv_size,
        head_dim=HEAD_DIM,
        use_qk_norm=True,
        qk_norm=MuseGlimmerRMSNorm(eps=1e-5, with_scale=False),
        scale_query_by=3.87,
        rotary_emb=None,
        qkv_proj=lambda x: (x @ w_qkv.T, None),
        # Mixes the query with the value so both reach the output.
        attn=lambda q, k, v: q + v.repeat_interleave(HEADS // KV_HEADS, dim=-1),
        use_output_gate=True,
        output_gate_proj=lambda x: (x @ w_gate.T, None),
        o_proj=lambda x: (x @ w_o.T, None),
    )


def test_a_decode_batch_matches_its_requests_run_alone():
    layer = _attention()
    hidden_states = torch.randn(2, 1, HIDDEN)
    positions = torch.tensor([[5], [9]])

    batched = muse_glimmer_attention_forward(layer, positions, hidden_states)

    alone = torch.cat(
        [
            muse_glimmer_attention_forward(
                layer, positions[i : i + 1], hidden_states[i : i + 1]
            )
            for i in range(2)
        ]
    )
    assert batched.shape == hidden_states.shape
    torch.testing.assert_close(batched, alone)
