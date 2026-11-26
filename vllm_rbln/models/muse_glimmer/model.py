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

"""Muse-Glimmer for the RBLN model runner: upstream's, with RBLN attention and
its vision tower compiled at fixed patch buckets.

Upstream's text attention flattens q and k to [tokens, width] for the QK-norm,
which RBLN's [batch, seq, width] hidden states do not survive, so each layer's
attention is made the class below. Upstream's tower runs variable-length
attention over every temporal group of every item at once; the RBLN encoder
runs one temporal group at a time in the smallest patch bucket that holds it,
its sparse blocks and padding masked.
"""

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models import muse_glimmer
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.models.vision import GridThwEncoderItems
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
from vllm_rbln.utils import EncoderInput

_MASKED = -30000.0


class MuseGlimmerAttention(muse_glimmer.MuseGlimmerAttention):
    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        # Upstream's QK-norm over head_dim, on the heads of every row in place.
        heads = (-1, self.head_dim)
        q = self.qk_norm(q.unflatten(-1, heads)).flatten(-2) * self.scale_query_by
        k = self.qk_norm(k.unflatten(-1, heads)).flatten(-2)
        q, k = q.to(v.dtype), k.to(v.dtype)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v)
        gate, _ = self.output_gate_proj(hidden_states)
        output, _ = self.o_proj(torch.sigmoid(gate) * attn_output)
        return output


class _RBLNVisionBlock(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    @torch.compiler.nested_compile_region
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        n = x.shape[0]
        block = self.block
        attn = block.attn
        qkv, _ = attn.qkv_proj(block.ln_1(x))
        q, k, v = qkv.view(n, 3, attn.num_heads, attn.head_dim).unbind(1)

        # Upstream's ApplyRotaryEmb: NEOX halves, computed in float32.
        def rotate(t: torch.Tensor) -> torch.Tensor:
            t1, t2 = t.float().chunk(2, dim=-1)
            out = torch.cat((t1 * cos - t2 * sin, t2 * cos + t1 * sin), dim=-1)
            return out.to(x.dtype).transpose(0, 1)

        q, k, v = rotate(q), rotate(k), v.transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * attn.head_dim**-0.5 + bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out, _ = attn.o_proj(out.transpose(0, 1).reshape(n, -1))
        x = x + out
        return x + block.mlp(block.ln_2(x))


class _RBLNVisionEncoder(nn.Module):
    """The tower, adapter, projection and norm over one padded temporal group,
    its patches in the sparse-block order: the tokens' embeddings."""

    def __init__(self, model: muse_glimmer.MuseGlimmerForCausalLM):
        super().__init__()
        tower = model.vision_encoder
        self.tower = tower
        self.adapter = model.vision_adapter
        self.projection = model.vision_projection
        self.norm = model.perception_emb_norm
        self.blocks = nn.ModuleList(_RBLNVisionBlock(b) for b in tower.transformer)
        self.windowed = [t != "full_attention" for t in tower.layer_types]

    def forward(
        self,
        patches: torch.Tensor,
        pos_embeds: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
        block_ids: torch.Tensor,
        merge_index: torch.Tensor,
    ) -> torch.Tensor:
        tower = self.tower
        x = tower.ln_pre(tower.conv1_linear(patches) + pos_embeds)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        same_block = block_ids.unsqueeze(1) == block_ids.unsqueeze(0)
        window_bias = torch.where(same_block, key_bias[0], _MASKED).unsqueeze(0)
        for block, windowed in zip(self.blocks, self.windowed):
            x = block(x, cos, sin, window_bias if windowed else key_bias)
        x = tower.ln_post(x)
        group = tower.merge_size**2
        # Upstream's pixel shuffle, a token's features channel-major over its
        # patches, gathered from the sparse-block order.
        x = F.embedding(merge_index.view(-1, group), x).transpose(1, 2)
        return self.norm(self.projection(self.adapter(x.reshape(x.shape[0], -1))))


class MuseGlimmerForCausalLM(
    muse_glimmer.MuseGlimmerForCausalLM, GridThwEncoderItems, SupportsRBLNEncoderGraph
):
    vision_tower_attr = "vision_encoder"
    merge_size_attr = "merge_size"

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        for layer in model.layers[model.start_layer : model.end_layer]:
            layer.self_attn.__class__ = MuseGlimmerAttention
            layer.self_attn.attn.__class__ = RBLNAttention
        # Upstream's grid helpers read only these, on a host copy of the
        # position table taken once the weights are loaded.
        self._host_tower: SimpleNamespace | None = None

    # The encoder graph manager's: item specs and selection by the grid.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """Unset, powers of two from the default prefill chunk counted in
        patches up to the longest prefill chunk in output tokens, then the
        largest image or video temporal group the processor makes."""
        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        mm_config = model_config.get_multimodal_config()
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        if not (modalities and muse_glimmer._muse_glimmer_has_vision(hf_config)):
            return []
        processor = MULTIMODAL_REGISTRY.get_processing_info(
            model_config
        ).get_hf_processor()
        limits = {
            "image": int(processor.image_processor.max_image_tokens),
            "video": int(processor.video_processor.max_video_frame_tokens),
        }
        max_tokens = max(limits[m] for m in modalities)
        rbln_config = vllm_config.additional_config
        budgets = sorted(rbln_config.encoder_token_budgets)
        if not budgets:
            merge = hf_config.vision_config.merge_size
            default_chunk = RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
            top = max(default_chunk, rbln_config.max_prefill_chunk_size)
            budgets = [default_chunk // merge**2]
            while budgets[-1] * 2 < top:
                budgets.append(budgets[-1] * 2)
            budgets.append(top)
            budgets = [b for b in budgets if b < max_tokens] + [max_tokens]
        if budgets[-1] < max_tokens:
            raise ValueError(
                f"encoder_token_budgets {budgets} must reach {max_tokens} output "
                "tokens, the processor's upper bound for an image or a video "
                "temporal group. Add a budget that large."
            )
        return budgets

    def get_rbln_encoder_module(self) -> nn.Module:
        return _RBLNVisionEncoder(self)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        tower = self.vision_encoder
        assert tower is not None
        bucket_size = token_budget * tower.merge_size**2
        rotary_dim = tower.head_dim // 2
        return [
            EncoderInput(
                "patches",
                (bucket_size, tower.conv1_linear.in_features),
                axis=0,
                pad=0.0,
                use_registered_host_buffer=True,
            ),
            EncoderInput(
                "pos_embeds", (bucket_size, tower.hidden_size), axis=0, pad=0.0
            ),
            EncoderInput(
                "cos", (bucket_size, rotary_dim), axis=0, pad=1.0, dtype=torch.float32
            ),
            EncoderInput(
                "sin", (bucket_size, rotary_dim), axis=0, pad=0.0, dtype=torch.float32
            ),
            EncoderInput(
                "key_bias",
                (1, 1, bucket_size),
                axis=2,
                pad=_MASKED,
                allow_prefix_copy=False,
            ),
            EncoderInput(
                "block_ids", (bucket_size,), axis=0, pad=-1.0, dtype=torch.long
            ),
            EncoderInput(
                "merge_index", (bucket_size,), axis=0, pad=0.0, dtype=torch.long
            ),
        ]

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """One run a temporal group, as upstream encodes each independently,
        its patches permuted into sparse blocks."""
        tower = self.vision_encoder
        assert tower is not None
        if self._host_tower is None:
            self._host_tower = SimpleNamespace(
                head_dim=tower.head_dim,
                pos_emb_height=tower.pos_emb_height,
                pos_emb_width=tower.pos_emb_width,
                positional_embedding_vlm=tower.positional_embedding_vlm.detach().cpu(),
            )
        host = self._host_tower
        key = "pixel_values" if "pixel_values" in mm_kwargs else "pixel_values_videos"
        grid_key = "image_grid_thw" if key == "pixel_values" else "video_grid_thw"
        ((t, h, w),) = mm_kwargs[grid_key].tolist()
        dtype = tower.conv1_linear.weight.dtype
        pixels = mm_kwargs[key].to(device="cpu", dtype=dtype)
        cpu = torch.device("cpu")
        num_patches = h * w
        encoder = muse_glimmer.MuseGlimmerVisionEncoder
        pos_embeds = encoder._get_pos_emb(host, h, w, cpu).to(dtype)
        cos, sin = encoder._make_2d_rope(host, h, w, cpu)
        order, block_lens = encoder._get_sparse_permutation(host, h, w, cpu)
        block_ids = torch.repeat_interleave(
            torch.arange(len(block_lens)), torch.tensor(block_lens)
        )
        row_of = torch.empty_like(order)
        row_of[order] = torch.arange(num_patches)
        merge = tower.merge_size
        raster = torch.arange(num_patches).view(h // merge, merge, w // merge, merge)
        merge_index = row_of[raster.permute(0, 2, 1, 3).reshape(-1)]
        key_bias = torch.zeros(1, 1, num_patches)
        return [
            [
                pixels[group * num_patches : (group + 1) * num_patches][order],
                pos_embeds[order],
                cos[order],
                sin[order],
                key_bias,
                block_ids,
                merge_index,
            ]
            for group in range(t)
        ]
