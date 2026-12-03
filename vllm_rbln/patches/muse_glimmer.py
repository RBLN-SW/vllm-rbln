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
from vllm.model_executor.models.muse_glimmer import MuseGlimmerAttention

from vllm_rbln.patches import register_patch
from vllm_rbln.patches.registry import add_registration


@add_registration(
    reason=(
        "Upstream merges Muse-Glimmer's image embeddings outside forward() and "
        "runs its vision tower on variable-length attention over all images at "
        "once. The RBLN subclass merges them in the compiled graph and compiles "
        "the tower at fixed patch buckets, one image at a time."
    )
)
def register_muse_glimmer() -> None:
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(
        "MuseGlimmerForConditionalGeneration",
        "vllm_rbln.model_executor.models.muse_glimmer:"
        "RBLNMuseGlimmerForConditionalGeneration",
    )


@register_patch(
    target="vllm.model_executor.models.muse_glimmer.MuseGlimmerAttention.forward",
    reason=(
        "Upstream flattens q and k to [tokens, width] for the QK-norm. RBLN "
        "hidden states are [batch, seq, width]: the flat attention output "
        "broadcasts against the output gate into [batch, batch, width] once a "
        "decode holds two requests "
    ),
)
def muse_glimmer_attention_forward(
    self: MuseGlimmerAttention,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    if self.use_qk_norm:
        heads = (-1, self.head_dim)
        q = self.qk_norm(q.unflatten(-1, heads)).flatten(-2) * self.scale_query_by
        k = self.qk_norm(k.unflatten(-1, heads)).flatten(-2)
        q, k = q.to(v.dtype), k.to(v.dtype)
    if self.rotary_emb is not None:
        q, k = self.rotary_emb(positions, q, k)
    attn_output = self.attn(q, k, v)
    if self.use_output_gate:
        gate, _ = self.output_gate_proj(hidden_states)
        attn_output = torch.sigmoid(gate) * attn_output
    output, _ = self.o_proj(attn_output)
    return output
