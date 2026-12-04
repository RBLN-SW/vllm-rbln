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
"""Gemma4 for the RBLN model runner: upstream's, with RBLN forwards and a
compiled vision encoder.

Upstream builds the decoder layer, its MLP and attention, and the final norm
with no hook to swap them, so once upstream's model is built, each is made the
RBLN class below. The multimodal model builds its language model through the
registry, so it gets these swaps from `Gemma4ForCausalLM`; its vision tower
and text projection run as one compiled graph a soft token budget.
"""

from collections.abc import Iterable, Iterator
from itertools import islice
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models import gemma4, gemma4_mm, gemma4_mtp
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.utils import EncoderInput, is_prefill_step
from vllm_rbln.v1.attention.kv_cache_bindings import resolve_kv_cache

# fp32 like upstream: the patch embedder scales by 2 * (x - 0.5) before
# casting to the weight dtype, which keeps precision near mid-gray.
_PATCH_DTYPE = torch.float32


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


def split_gate_up_weights(model: nn.Module) -> set[str]:
    """Give every Gemma4MLP its gate and up weights apart, as `Gemma4MLP`
    reads them, and return their names for the loader's check. Each TP rank
    holds [gate shard; up shard], so the halves line up per rank."""
    names = set()
    for prefix, mlp in model.named_modules():
        if not isinstance(mlp, gemma4.Gemma4MLP):
            continue
        if not isinstance(mlp.gate_up_proj.quant_method, UnquantizedLinearMethod):
            raise ValueError(
                "Gemma4 on RBLN splits the MLP gate_up weight and serves "
                "unquantized weights only."
            )
        gate, up = mlp.gate_up_proj.weight.detach().chunk(2, dim=0)
        mlp.gate_weight = nn.Parameter(gate.clone(), requires_grad=False)
        mlp.up_weight = nn.Parameter(up.clone(), requires_grad=False)
        del mlp.gate_up_proj.weight
        names |= {
            f"{prefix}.{name}".lstrip(".") for name in ("gate_weight", "up_weight")
        }
    return names


def fold_expert_scales(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """The checkpoint tensors with each expert's per_expert_scale folded into
    its down projection, before they are sharded: upstream applies the scale
    in a routing function the RBLN MoE runner does not call."""
    scales: dict[str, torch.Tensor] = {}
    downs: dict[str, torch.Tensor] = {}
    for name, w in weights:
        if name.endswith("router.per_expert_scale"):
            key = name.removesuffix("router.per_expert_scale")
            scales[key] = w
            if key in downs:
                down = downs.pop(key)
                yield key + "experts.down_proj", down * w.to(down.dtype).view(-1, 1, 1)
        elif name.endswith("experts.down_proj"):
            key = name.removesuffix("experts.down_proj")
            if key not in scales:
                downs[key] = w
                continue
            w = w * scales[key].to(w.dtype).view(-1, 1, 1)
        yield name, w
    assert not downs, f"no per_expert_scale for {sorted(downs)}"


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
        loaded = super().load_weights(fold_expert_scales(weights))
        return loaded | split_gate_up_weights(self)


def _build_mm_prefix_sliding_mask(
    row_end_offsets: torch.Tensor,
    chunk_start_position: torch.Tensor,
    sliding_window: int,
    block_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build a mask over the kernel's block-aligned key strip.

    Positions are absolute token indices; offsets are relative to the chunk
    start. Row end offsets include the last key each query may attend to.
    """
    query_length = row_end_offsets.numel()
    num_key_blocks = (
        sliding_window + query_length - 1 + block_size - 1
    ) // block_size + 1
    chunk_start_position = chunk_start_position.to(torch.int32).reshape(1, 1)
    first_key_block_start_position = (
        torch.clamp(chunk_start_position - sliding_window + 1, min=0)
        // block_size
        * block_size
    )
    query_offsets = torch.arange(
        query_length, device=row_end_offsets.device, dtype=torch.int32
    ).view(-1, 1)
    key_offsets = (
        first_key_block_start_position
        - chunk_start_position
        + torch.arange(
            num_key_blocks * block_size,
            device=row_end_offsets.device,
            dtype=torch.int32,
        )
    )
    within_prefix = key_offsets <= row_end_offsets.to(torch.int32).view(-1, 1)
    within_window = key_offsets > query_offsets - sliding_window
    return (within_prefix & within_window).to(dtype).view(1, 1, query_length, -1)


class _Gemma4VisionEncoder(nn.Module):
    """Gemma4's vision tower and text projection on one image, padded to its
    budget with the padding keys masked: [tokens, hidden]."""

    def __init__(self, vision_tower: nn.Module, embed_vision: nn.Module):
        super().__init__()
        self.tower = vision_tower
        self.embed_vision = embed_vision
        # HF's cos and sin for every position along one axis, side by side: a
        # patch's are the rows at its x and at its y.
        patch_embedder = vision_tower.patch_embedder
        axis = torch.arange(patch_embedder.position_embedding_table.shape[1])
        cos, sin = vision_tower.encoder.rotary_emb(
            torch.empty(0, dtype=patch_embedder.input_proj.weight.dtype),
            torch.stack([axis, axis], dim=-1)[None],
        )
        half = cos.shape[-1] // 2
        self.register_buffer(
            "rope_table",
            torch.cat([cos[0, :, :half], sin[0, :, :half]], dim=-1).to(
                patch_embedder.input_proj.weight.device
            ),
            persistent=False,
        )
        # HF's rope slices a head into its x and y halves and joins them back,
        # which round-trips DRAM on a large image. rotate_half on each half is
        # a block of one signed channel permutation, so the rope is a matmul.
        half = vision_tower.config.head_dim // 4
        rot = torch.zeros(2 * half, 2 * half)
        for j in range(half):
            rot[j + half, j] = -1.0
            rot[j, j + half] = 1.0
        self.register_buffer(
            "rope_rot",
            torch.block_diag(rot, rot).to(patch_embedder.input_proj.weight),
            persistent=False,
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        padding_positions: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        # HF's patch embedder, with its x and y lookups made one: two lookups
        # into views of the same table fail the RBLN compiler.
        tower = self.tower
        patch_embedder = tower.patch_embedder
        dtype = patch_embedder.input_proj.weight.dtype
        hidden_states = patch_embedder.input_proj((2 * (pixel_values - 0.5)).to(dtype))
        table = patch_embedder.position_embedding_table
        index = pixel_position_ids.clamp(min=0) + table.new_tensor(
            [0, table.shape[1]], dtype=pixel_position_ids.dtype
        )
        position_embeddings = F.embedding(index, table.flatten(0, 1)).sum(dim=-2)
        hidden_states = hidden_states + torch.where(
            padding_positions.unsqueeze(-1), 0.0, position_embeddings
        )
        rope = F.embedding(pixel_position_ids.clamp(min=0), self.rope_table)
        half = rope.shape[-1] // 2
        cos = rope[..., :half].flatten(-2).unsqueeze(2)
        sin = rope[..., half:].flatten(-2).unsqueeze(2)
        for layer in tower.encoder.layers:
            residual = hidden_states
            hidden_states = layer.input_layernorm(hidden_states)
            attn = layer.self_attn
            shape = (*hidden_states.shape[:-1], -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(hidden_states).view(shape))
            k = attn.k_norm(attn.k_proj(hidden_states).view(shape))
            v = attn.v_norm(attn.v_proj(hidden_states).view(shape))
            q = q * cos + torch.matmul(q, self.rope_rot) * sin
            k = k * cos + torch.matmul(k, self.rope_rot) * sin
            # [heads, patches, head_dim] of the one image: 3D matmuls lower to
            # batched matmuls; the 4D form, which SDPA also falls back to for an
            # off-64 head_dim, does not and runs slower.
            q, k, v = q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1)
            k = k.repeat_interleave(attn.num_key_value_groups, dim=0)
            v = v.repeat_interleave(attn.num_key_value_groups, dim=0)
            scores = torch.matmul(q, k.transpose(1, 2)) * attn.scaling + key_bias
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
            out = out.transpose(0, 1).reshape(residual.shape)
            hidden_states = residual + layer.post_attention_layernorm(attn.o_proj(out))
            residual = hidden_states
            hidden_states = layer.pre_feedforward_layernorm(hidden_states)
            hidden_states = layer.post_feedforward_layernorm(layer.mlp(hidden_states))
            hidden_states = residual + hidden_states

        output_length = pixel_values.shape[1] // tower.config.pooling_kernel_size**2
        pooled, _ = tower.pooler(
            hidden_states=hidden_states,
            pixel_position_ids=pixel_position_ids,
            padding_positions=padding_positions,
            output_length=output_length,
        )
        # The pooler scales in float32; standardize there too, as HF does.
        if tower.config.standardize:
            pooled = (pooled - tower.std_bias.float()) * tower.std_scale.float()
        return self.embed_vision(inputs_embeds=pooled.to(dtype))[0]


def mm_soft_token_default(info: gemma4_mm.Gemma4ProcessingInfo) -> int:
    """The soft tokens an image takes when its request names none: the engine's
    max_soft_tokens, else the HF image processor's own."""
    model_config = info.ctx.model_config
    default, _ = gemma4_mm._get_max_soft_tokens(info.ctx.get_merged_mm_kwargs({}))
    if default is None:
        default = info.get_hf_processor().image_processor.max_soft_tokens
        # Upstream counts an image without max_soft_tokens at
        # default_output_length, while HF sizes it by its processor.
        output_length = model_config.hf_config.vision_config.default_output_length
        if default != output_length:
            raise ValueError(
                f"vision_config.default_output_length={output_length} differs "
                f"from the image processor's max_soft_tokens={default}; set the "
                "budget with --mm-processor-kwargs '{\"max_soft_tokens\": N}' "
                "instead."
            )
    if default not in gemma4_mm._SUPPORTED_SOFT_TOKENS:
        raise ValueError(
            f"max_soft_tokens={default} is not one of "
            f"{gemma4_mm._SUPPORTED_SOFT_TOKENS}."
        )
    return default


class RBLNGemma4MultiModalProcessor(gemma4_mm.Gemma4MultiModalProcessor):
    """Upstream's processor, with every budget's HF processor built up front."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Upstream caches one HF processor per max_soft_tokens. A request may
        # ask for any budget up to the compiled ceiling, which this processor
        # cannot see; vllm_impl.validate_request refuses the ones above it.
        for budget in gemma4_mm._SUPPORTED_SOFT_TOKENS:
            self.info.get_hf_processor(max_soft_tokens=budget)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNGemma4MultiModalProcessor,
    info=gemma4_mm.Gemma4ProcessingInfo,
    dummy_inputs=gemma4_mm.Gemma4DummyInputsBuilder,
)
class Gemma4ForConditionalGeneration(
    gemma4_mm.Gemma4ForConditionalGeneration, SupportsRBLNEncoderGraph
):
    """Its language model is `Gemma4ForCausalLM` above, built through the
    registry; this model folds the expert scales and splits the MLP weights."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if vllm_config.parallel_config.data_parallel_size > 1:
            raise ValueError("Gemma4 does not support data parallel on RBLN.")
        spec = vllm_config.speculative_config
        if spec is not None and not spec.use_gemma4_mtp():
            raise ValueError(
                "Gemma4 supports speculative decoding only with its MTP assistant."
            )
        # Off the first stage the target shares no embedding, so the assistant
        # keeps its narrower one and its first projection mismatches.
        if spec is not None and vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise ValueError(
                "Gemma4 MTP on RBLN supports pipeline_parallel_size=1 only."
            )
        # Upstream fills per-layer inputs in its own embed_input_ids, which the
        # in-graph merge of mm embeddings bypasses.
        text_config = vllm_config.model_config.hf_config.text_config
        if getattr(text_config, "hidden_size_per_layer_input", None):
            raise ValueError(
                "Gemma4 variants with per-layer inputs (E2B, E4B) are not "
                "supported on RBLN yet."
            )
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.mm_prefix_attn_layers: list[nn.Module] = []
        for module in self.modules():
            if (
                isinstance(module, gemma4.Gemma4Attention)
                and module.is_sliding
                and module.attn.use_mm_prefix
            ):
                self.mm_prefix_attn_layers.append(module.attn)
        budgets = self.get_rbln_encoder_token_budgets(vllm_config)
        mm_config = vllm_config.model_config.get_multimodal_config()
        if mm_config.get_limit_per_prompt("image") > 0:
            default = mm_soft_token_default(
                MULTIMODAL_REGISTRY.create_processor(vllm_config.model_config).info
            )
            if default > budgets[-1]:
                raise ValueError(
                    f"max_soft_tokens={default}, the soft tokens an image takes "
                    f"by default, is above {budgets[-1]}, the largest encoder "
                    f"budget compiled ({budgets}). Lower it in "
                    "--mm-processor-kwargs, or compile a larger budget with a "
                    "longer --rbln-prefill-chunk-size or with "
                    "--rbln-encoder-token-budgets."
                )

    @property
    def logits_processor(self) -> nn.Module:
        return self.language_model.logits_processor

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(fold_expert_scales(weights))
        return loaded | split_gate_up_weights(self)

    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """The soft token budgets the vision encoder compiles one graph each for;
        an image or frame is padded to the smallest that holds it. Unset, every
        budget the longest prefill chunk holds. Compile flags alone decide them,
        so a scheduler cap shorter than the largest is refused by the runner,
        not met by quietly compiling less. None without images or video, for
        which upstream builds no vision tower."""
        mm_config = vllm_config.model_config.get_multimodal_config()
        if not any(mm_config.get_limit_per_prompt(m) > 0 for m in ("image", "video")):
            return []
        supported = gemma4_mm._SUPPORTED_SOFT_TOKENS
        rbln_config = vllm_config.additional_config
        longest_chunk = rbln_config.max_prefill_chunk_size
        budgets = sorted(rbln_config.encoder_token_budgets) or [
            budget for budget in supported if budget <= longest_chunk
        ]
        if not budgets:
            raise ValueError(
                f"The longest prefill chunk ({longest_chunk}) holds no Gemma4 soft "
                f"token budget; the smallest is {supported[0]}. "
                "Lengthen --rbln-prefill-chunk-size."
            )
        if unsupported := sorted(set(budgets) - set(supported)):
            raise ValueError(
                f"encoder_token_budgets {unsupported} are not Gemma4 soft token "
                f"budgets; pick from {list(supported)}, the counts "
                "its image processor emits."
            )
        return budgets

    # The encoder graph manager's: item selection is upstream's.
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
        """Fixed input dtypes, so warm-up and serving share compiled graphs."""
        config = self.vision_tower.config
        num_patches = token_budget * config.pooling_kernel_size**2
        return [
            EncoderInput(
                "pixel_values",
                (1, num_patches, 3 * config.patch_size**2),
                axis=1,
                pad=0.0,
                dtype=_PATCH_DTYPE,
                use_registered_host_buffer=True,
            ),
            EncoderInput(
                "pixel_position_ids",
                (1, num_patches, 2),
                axis=1,
                pad=-1.0,
                dtype=torch.long,
                allow_prefix_copy=False,
            ),
            EncoderInput(
                "padding_positions",
                (1, num_patches),
                axis=1,
                pad=1.0,
                dtype=torch.bool,
                allow_prefix_copy=False,
            ),
            EncoderInput(
                "key_bias",
                (1, 1, num_patches),
                axis=2,
                pad=torch.finfo(self.model_dtype).min,
                allow_prefix_copy=False,
            ),
        ]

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

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        """Upstream's, with a prefill's sliding layers attending each
        multimodal range both ways: one mask, built once, lent to their
        metadata for the forward."""
        saved_masks = []
        if self.mm_prefix_attn_layers:
            attn_metadata = get_forward_context().attn_metadata
            layer = self.mm_prefix_attn_layers[0]
            metadata = attn_metadata[layer.layer_name]
            if metadata.mm_prefix_row_ends is not None:
                assert metadata.is_prefill and metadata.swa_appends
                mask = _build_mm_prefix_sliding_mask(
                    metadata.mm_prefix_row_ends,
                    metadata.seq_lens,
                    layer.sliding_window,
                    resolve_kv_cache(metadata, layer.layer_name).size(-2),
                    self.model_dtype,
                )
                saved_masks = [
                    (
                        attn_metadata[layer.layer_name],
                        attn_metadata[layer.layer_name].swa_attn_masks,
                    )
                    for layer in self.mm_prefix_attn_layers
                ]
                for metadata, _ in saved_masks:
                    metadata.swa_attn_masks = mask
        try:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        finally:
            for metadata, original_mask in saved_masks:
                metadata.swa_attn_masks = original_mask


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
