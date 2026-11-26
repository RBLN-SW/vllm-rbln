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
"""Gemma4 for the RBLN model runner: upstream's, with RBLN forwards.

Upstream builds the decoder layer, its MLP and attention, and the final norm
with no hook to swap them, so once upstream's model is built, each is made the
RBLN class below. The multimodal model builds its language model through the
registry, so it gets these swaps from `Gemma4ForCausalLM`.
"""

from collections.abc import Iterable
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models import gemma4, gemma4_mtp
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.gemma4.modeling import (
    RBLNGemma4ForConditionalGeneration,
    _RBLNGemma4VisionEncoder,
    split_gate_up_weights,
)
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.utils import EncoderInput, is_prefill_step


def _read(norm, residual: torch.Tensor, cut: bool) -> torch.Tensor:
    """The next block's input: RMSNorm(residual), on the cut op when `cut`."""
    if cut:
        return torch.ops.rbln_custom_ops.residual_read(
            residual, norm.weight, norm.variance_epsilon
        )
    return norm(residual)


def _write(norm, residual: torch.Tensor, y: torch.Tensor, cut: bool) -> torch.Tensor:
    """residual + RMSNorm(y), on the cut op when `cut`; each norm passes its own eps."""
    if cut:
        return torch.ops.rbln_custom_ops.gemma4_dense_residual_write(
            residual, y, norm.weight, norm.variance_epsilon
        )
    return norm(y) + residual


class Gemma4DecoderLayer(gemma4.Gemma4DecoderLayer):
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        per_layer_input: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        """Gemma4 routes on the residual, and the RBLN MoE runner takes a router
        callable. A dense layer keeps its residual split across chiplets: its
        adds and norms run as rbln_custom_ops::{residual_read,
        gemma4_dense_residual_write}, which the compiler cuts by tokens or by
        batch rows. The layer scalar stays a multiply, a constant the decode
        graph shares."""
        cut = not self.enable_moe_block and per_layer_input is None
        residual = hidden_states
        hidden_states = _read(self.input_layernorm, residual, cut)
        hidden_states = self.self_attn(
            positions=positions, hidden_states=hidden_states, **kwargs
        )
        hidden_states = _write(
            self.post_attention_layernorm, residual, hidden_states, cut
        )
        residual = hidden_states

        hidden_states = _read(self.pre_feedforward_layernorm, hidden_states, cut)
        hidden_states = self.mlp(hidden_states)

        if self.enable_moe_block:
            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)
            hidden_states_2 = self.pre_feedforward_layernorm_2(residual)
            router_logits = self.router(residual)
            # The logits ignore the runner's input, so they would miss its DP
            # multicast; the multimodal model refuses DP.
            hidden_states_2 = self.experts(
                hidden_states=hidden_states_2, router=lambda _: router_logits
            )
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)
            hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = _write(
            self.post_feedforward_layernorm, residual, hidden_states, cut
        )

        if per_layer_input is not None and self.per_layer_input_gate is not None:
            gate = self.per_layer_input_gate(hidden_states)
            gate = torch.nn.functional.gelu(gate, approximate="tanh")
            per_layer_contribution = self.per_layer_projection(gate * per_layer_input)
            hidden_states = hidden_states + self.post_per_layer_input_norm(
                per_layer_contribution
            )

        return hidden_states * self.layer_scalar, None


class Gemma4MLP(gemma4.Gemma4MLP):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Separate gate and up matmuls compile better than halving one merged
        matmul; `split_gate_up_weights` splits the weight at load."""
        gate = F.linear(x, self.gate_weight)
        up = F.linear(x, self.up_weight)
        x, _ = self.down_proj(F.gelu(gate, approximate=self.act_fn.approximate) * up)
        return x


class ResidualReadNorm(RMSNorm):
    """Gemma4's final norm, as rbln_custom_ops::residual_read in decode, where
    the compiler cuts the residual by batch rows. The read gathers the rows;
    left cut, they would reach lm_head, whose weight is embed_tokens' and takes
    the layout prefill gives it."""

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if not is_prefill_step():
            # The RBLN layers carry the residual in hidden_states.
            assert residual is None
            return torch.ops.rbln_custom_ops.residual_read(
                x, self.weight, self.variance_epsilon
            )
        return super().forward(x, residual)


class Gemma4ForCausalLM(gemma4.Gemma4ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        config = vllm_config.model_config.hf_text_config
        if getattr(config, "hidden_size_per_layer_input", 0):
            raise NotImplementedError(
                "RBLN Gemma4 does not support per-layer inputs (E2B, E4B) yet."
            )
        if getattr(config, "num_kv_shared_layers", 0):
            raise NotImplementedError(
                "RBLN Gemma4 does not support KV-shared layers yet."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Inside the multimodal model, which loads its language model's weights
        # in more than one call, that model folds and splits them in one.
        self.prepares_weights = not prefix
        model = self.model
        layers = list(islice(model.layers, model.start_layer, model.end_layer))
        for layer in layers:
            layer.__class__ = Gemma4DecoderLayer
            layer.self_attn.attn.__class__ = RBLNAttention
            if isinstance(layer.mlp, gemma4.Gemma4MLP):
                layer.mlp.__class__ = Gemma4MLP
        # A dense layer leaves the decode residual cut by batch rows, which
        # must be gathered before lm_head shares embed_tokens' weight.
        if any(not layer.enable_moe_block for layer in layers):
            model.norm = ResidualReadNorm(
                model.norm.hidden_size, eps=model.norm.variance_epsilon
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if not self.prepares_weights:
            return super().load_weights(weights)

        # Upstream applies per_expert_scale in a routing function the RBLN MoE
        # runner does not call, so each expert's down projection takes it,
        # folded on the checkpoint tensors before they are sharded.
        def fold(weights):
            scales: dict[str, torch.Tensor] = {}
            downs: dict[str, torch.Tensor] = {}
            for name, w in weights:
                if name.endswith("router.per_expert_scale"):
                    key = name.removesuffix("router.per_expert_scale")
                    scales[key] = w
                    if key in downs:
                        down = downs.pop(key)
                        scaled = down * w.to(down.dtype).view(-1, 1, 1)
                        yield key + "experts.down_proj", scaled
                elif name.endswith("experts.down_proj"):
                    key = name.removesuffix("experts.down_proj")
                    if key not in scales:
                        downs[key] = w
                        continue
                    w = w * scales[key].to(w.dtype).view(-1, 1, 1)
                yield name, w
            assert not downs, f"no per_expert_scale for {sorted(downs)}"

        return super().load_weights(fold(weights)) | split_gate_up_weights(self)


class _Gemma4VisionEncoder(_RBLNGemma4VisionEncoder):
    """The RBLN tower's embeddings of its one image, [tokens, hidden]."""

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return super().forward(*inputs)[0]


class Gemma4ForConditionalGeneration(
    RBLNGemma4ForConditionalGeneration, SupportsRBLNEncoderGraph
):
    """Its language model is `Gemma4ForCausalLM` above, built through the
    registry; the RBLN class folds the expert scales and splits the MLP
    weights."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The RBLN class derives its buckets apart, until the two merge.
        pool = self.config.vision_config.pooling_kernel_size
        assert self.mm_encoder_patch_buckets == [
            budget * pool**2
            for budget in self.get_rbln_encoder_token_budgets(vllm_config)
        ]

    # The encoder graph manager's: item selection is upstream's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        mm_config = vllm_config.model_config.get_multimodal_config()
        if not any(mm_config.get_limit_per_prompt(m) > 0 for m in ("image", "video")):
            return []
        return cls.encoder_token_budgets(vllm_config)

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        """Upstream counts each image at the batch's widest; the RBLN encoder
        runs one image or frame at its own patches, those of non-negative
        position."""
        pool = self.config.vision_config.pooling_kernel_size**2
        if "pixel_values" in mm_kwargs:
            counts = [[pos] for pos in mm_kwargs["pixel_position_ids"]]
        else:
            frames = list(mm_kwargs["pixel_position_ids_videos"])
            counts = []
            for count in mm_kwargs["video_frame_counts"]:
                counts.append(frames[: int(count)])
                frames = frames[int(count) :]
        specs = []
        for item in counts:
            num_patches = sum(int((pos >= 0).all(-1).sum()) for pos in item)
            specs.append(
                EncoderItemSpec(
                    input_size=num_patches, output_tokens=num_patches // pool
                )
            )
        return specs

    def get_rbln_encoder_module(self) -> nn.Module:
        return _Gemma4VisionEncoder(self.vision_tower, self.embed_vision)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        pool = self.config.vision_config.pooling_kernel_size
        return self._mm_input_specs(token_budget * pool**2)

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """One run an image or video frame, at its patches of non-negative
        position. Upstream's processor leaves the rescale to the model
        (mm_device_do_normalize), so the patches may arrive as raw uint8, but
        the compiled tower takes them in [0, 1] as upstream's embedder does:
        the norm's affine runs here, on the host, and its output takes the
        model dtype as upstream's norm emits it."""
        if "pixel_values" in mm_kwargs:
            pixels, positions = (
                mm_kwargs["pixel_values"],
                mm_kwargs["pixel_position_ids"],
            )
        else:
            pixels = mm_kwargs["pixel_values_videos"]
            positions = mm_kwargs["pixel_position_ids_videos"]
        norm = self.vision_input_norm
        num_channels = getattr(self.vision_tower.config, "num_channels", 3)
        runs = []
        for frame, position in zip(pixels, positions, strict=True):
            valid = (position >= 0).all(dim=-1)
            num_patches = int(valid.sum())
            rows = slice(num_patches) if valid[:num_patches].all() else valid
            patches = frame[rows]
            scaled = patches.reshape(-1, num_channels).to(torch.float32)
            if isinstance(norm, FusedMMInputNorm):
                scaled = scaled * norm.weight.cpu() + norm.bias.cpu()
            runs.append(
                [
                    scaled.to(self.model_dtype).view(patches.shape)[None],
                    position[rows][None],
                    torch.zeros(1, num_patches, dtype=torch.bool),
                    torch.zeros(1, 1, num_patches),
                ]
            )
        return runs


class Gemma4MTP(gemma4_mtp.Gemma4MTP):
    """The MTP assistant: its attention reads the target's KV through the RBLN
    layer, and its MLPs run gate and up apart as the target's do."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for layer in self.model.layers:
            layer.self_attn.attn.__class__ = RBLNAttention
            layer.mlp.__class__ = Gemma4MLP

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return super().load_weights(weights) | split_gate_up_weights(self)
