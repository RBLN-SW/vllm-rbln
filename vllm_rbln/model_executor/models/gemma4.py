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

"""Gemma4 on the RBLN vLLM path: upstream's model, with its vision tower
compiled and its image embeddings merged inside the compiled graph."""

import math
import os
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.models.gemma4 import Gemma4Attention, Gemma4MLP
from vllm.model_executor.models.gemma4_mm import (
    _SUPPORTED_SOFT_TOKENS,
    Gemma4DummyInputsBuilder,
    Gemma4ForConditionalGeneration,
    Gemma4ImageInputs,
    Gemma4MultiModalProcessor,
    Gemma4ProcessingInfo,
    Gemma4VideoInputs,
    _get_max_soft_tokens,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

import vllm_rbln.utils as rbln_utils
from vllm_rbln.model_executor.models.interfaces import (
    SupportsRBLNMmPrefix,
    SupportsRBLNMultiModal,
)
from vllm_rbln.v1.attention.kv_cache_bindings import resolve_kv_cache

# fp32 like upstream: the patch embedder scales by 2 * (x - 0.5) before
# casting to the weight dtype, which keeps precision near mid-gray.
_PATCH_DTYPE = torch.float32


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


def _build_mm_prefix_ring_mask(
    row_end_offsets: torch.Tensor,
    chunk_start_position: torch.Tensor,
    sliding_window: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The same rule over the single-block ring's keys (use_swa_ring).

    The ring call's mask is [1, 1, T, W + T - 1]: column j is the key at
    absolute position max(0, p - W + 1) + j, p the chunk start.
    """
    query_length = row_end_offsets.numel()
    chunk_start_position = chunk_start_position.to(torch.int32).reshape(1, 1)
    first_key_position = torch.clamp(chunk_start_position - sliding_window + 1, min=0)
    query_offsets = torch.arange(
        query_length, device=row_end_offsets.device, dtype=torch.int32
    ).view(-1, 1)
    key_offsets = (
        first_key_position
        - chunk_start_position
        + torch.arange(
            sliding_window + query_length - 1,
            device=row_end_offsets.device,
            dtype=torch.int32,
        )
    )
    within_prefix = key_offsets <= row_end_offsets.to(torch.int32).view(-1, 1)
    within_window = key_offsets > query_offsets - sliding_window
    return (within_prefix & within_window).to(dtype).view(1, 1, query_length, -1)


def _head_rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Gemma4RMSNorm in x's dtype. HF's float() and type_as stay as two casts
    when the off-64 head_dim padding sits between them and the norm; the
    compiler runs the norm in the model dtype either way."""
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps)
    return x * norm.weight if norm.with_scale else x


# The encoder's sandwich norms on the text model's token-cut residual ops: each
# chiplet keeps its own patch rows between blocks, so the o_proj / down sums
# reduce-scatter and every norm runs on a quarter of the rows (else the all-reduce
# leaves the whole image on every chiplet, and the norms run four times).
_VISION_TOKEN_CUT = os.environ.get("RBLN_TMP_G4V_TOKEN_CUT", "1") == "1"


def _vision_read(norm: nn.Module, residual: torch.Tensor) -> torch.Tensor:
    """The block input RMSNorm(residual) * weight."""
    if _VISION_TOKEN_CUT:
        return torch.ops.rbln_custom_ops.residual_read(residual, norm.weight, norm.eps)
    return norm(residual)


def _vision_write(
    norm: nn.Module, residual: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """residual + RMSNorm(y) * weight."""
    if _VISION_TOKEN_CUT:
        return torch.ops.rbln_custom_ops.gemma4_dense_residual_write(
            residual, y, norm.weight, norm.eps
        )
    return residual + norm(y)


class _RBLNGemma4VisionEncoder(nn.Module):
    """Run Gemma4's vision tower and text projection in one static graph."""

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
        # a block of one signed channel permutation, so the rope is a matmul,
        # batched over the heads in forward.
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
        # [patches, head_dim], shared by the heads of the one image
        cos = rope[0, :, :, :half].flatten(-2)
        sin = rope[0, :, :, half:].flatten(-2)
        for layer in tower.encoder.layers:
            residual = hidden_states
            hidden_states = _vision_read(layer.input_layernorm, residual)
            attn = layer.self_attn
            shape = (*hidden_states.shape[:-1], -1, attn.head_dim)
            q = _head_rms_norm(attn.q_norm, attn.q_proj(hidden_states).view(shape))
            k = _head_rms_norm(attn.k_norm, attn.k_proj(hidden_states).view(shape))
            v = _head_rms_norm(attn.v_norm, attn.v_proj(hidden_states).view(shape))
            # [heads, patches, head_dim] of the one image: 3D matmuls lower to
            # batched matmuls; the 4D form, which SDPA also falls back to for an
            # off-64 head_dim, does not and runs slower.
            q, k, v = q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1)
            # The rope in the same layout, one rotation per head: a [patches,
            # head_dim] matmul would move the heads into the rows and back.
            rot = self.rope_rot.expand(q.shape[0], -1, -1)
            q = q * cos + torch.matmul(q, rot) * sin
            rot = self.rope_rot.expand(k.shape[0], -1, -1)
            k = k * cos + torch.matmul(k, rot) * sin
            k = k.repeat_interleave(attn.num_key_value_groups, dim=0)
            v = v.repeat_interleave(attn.num_key_value_groups, dim=0)
            scores = torch.matmul(q, k.transpose(1, 2)) * attn.scaling + key_bias
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
            # Merge the heads from the 4D layout: the 3D merge leaves a transpose
            # the following layernorm then runs behind.
            out = out.unsqueeze(0).transpose(1, 2).reshape(residual.shape)
            hidden_states = _vision_write(
                layer.post_attention_layernorm, residual, attn.o_proj(out)
            )
            residual = hidden_states
            hidden_states = _vision_read(layer.pre_feedforward_layernorm, hidden_states)
            hidden_states = _vision_write(
                layer.post_feedforward_layernorm, residual, layer.mlp(hidden_states)
            )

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
        return self.embed_vision(inputs_embeds=pooled.to(dtype))


def split_gate_up_weights(model: nn.Module) -> set[str]:
    """Give every Gemma4MLP its gate and up weights apart, as the patched
    Gemma4MLP.forward reads them, and return their names for the loader's
    check. Each TP rank holds [gate shard; up shard], so the halves line up
    per rank."""
    names = set()
    for prefix, mlp in model.named_modules():
        if not isinstance(mlp, Gemma4MLP):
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


def mm_soft_token_default(info: Gemma4ProcessingInfo) -> int:
    """The soft tokens an image takes when its request names none: the engine's
    max_soft_tokens, else the HF image processor's own."""
    model_config = info.ctx.model_config
    default, _ = _get_max_soft_tokens(info.ctx.get_merged_mm_kwargs({}))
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
    if default not in _SUPPORTED_SOFT_TOKENS:
        raise ValueError(
            f"max_soft_tokens={default} is not one of {_SUPPORTED_SOFT_TOKENS}."
        )
    return default


class RBLNGemma4MultiModalProcessor(Gemma4MultiModalProcessor):
    """Upstream's processor, with every budget's HF processor built up front."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Upstream caches one HF processor per max_soft_tokens. A request may
        # ask for any budget up to the compiled ceiling, which this processor
        # cannot see; vllm_impl.validate_request refuses the ones above it.
        for budget in _SUPPORTED_SOFT_TOKENS:
            self.info.get_hf_processor(max_soft_tokens=budget)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNGemma4MultiModalProcessor,
    info=Gemma4ProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)
class RBLNGemma4ForConditionalGeneration(
    Gemma4ForConditionalGeneration, SupportsRBLNMultiModal, SupportsRBLNMmPrefix
):
    @classmethod
    def encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """The soft token budgets the vision encoder compiles one graph each for;
        an image or frame is padded to the smallest that holds it. Unset, every
        budget the longest prefill chunk holds. Compile flags alone decide them,
        so a scheduler cap shorter than the largest is refused by the runner,
        not met by quietly compiling less."""
        rbln_config = vllm_config.additional_config
        longest_chunk = rbln_config.max_prefill_chunk_size
        budgets = sorted(rbln_config.encoder_token_budgets) or [
            budget for budget in _SUPPORTED_SOFT_TOKENS if budget <= longest_chunk
        ]
        if not budgets:
            raise ValueError(
                f"The longest prefill chunk ({longest_chunk}) holds no Gemma4 soft "
                f"token budget; the smallest is {_SUPPORTED_SOFT_TOKENS[0]}. "
                "Lengthen --rbln-prefill-chunk-size."
            )
        if unsupported := sorted(set(budgets) - set(_SUPPORTED_SOFT_TOKENS)):
            raise ValueError(
                f"encoder_token_budgets {unsupported} are not Gemma4 soft token "
                f"budgets; pick from {list(_SUPPORTED_SOFT_TOKENS)}, the counts "
                "its image processor emits."
            )
        return budgets

    @classmethod
    def max_mm_prefix_range_len(cls, vllm_config: VllmConfig) -> int:
        # A request may ask for any compiled budget, and a video frame takes the
        # smallest, so an image at the largest is the longest range.
        return cls.encoder_token_budgets(vllm_config)[-1]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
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
        # in-graph merge of mm embeddings (forward) bypasses.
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
                isinstance(module, Gemma4Attention)
                and module.is_sliding
                and module.attn.use_mm_prefix
            ):
                self.mm_prefix_attn_layers.append(module.attn)
        self._mm_encoder: rbln_utils.BufferedVisionEncoder | None = None
        self.mm_encoder_patch_buckets: list[int] = []
        mm_config = vllm_config.model_config.get_multimodal_config()
        # Upstream builds no vision tower when images and video are off.
        if not any(mm_config.get_limit_per_prompt(m) > 0 for m in ("image", "video")):
            return
        budgets = self.encoder_token_budgets(vllm_config)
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
        pool = self.config.vision_config.pooling_kernel_size
        self.mm_encoder_patch_buckets = [budget * pool**2 for budget in budgets]

    @property
    def logits_processor(self) -> nn.Module:
        return self.language_model.logits_processor

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Scale each expert's down projection instead of its routing weight:
        # the decode graph lowers the [E, 1] routing-weight scale incorrectly.
        # Folded on the checkpoint tensors, before they reach the device.
        def fold(weights):
            scales: dict[str, torch.Tensor] = {}
            downs: dict[str, torch.Tensor] = {}
            for name, w in weights:
                if name.endswith("router.per_expert_scale"):
                    key = name.removesuffix("router.per_expert_scale")
                    scales[key] = w
                    if key in downs:
                        down = downs.pop(key)
                        yield (
                            key + "experts.down_proj",
                            down * w.to(down.dtype).view(-1, 1, 1),
                        )
                elif name.endswith("experts.down_proj"):
                    key = name.removesuffix("experts.down_proj")
                    if key in scales:
                        w = w * scales[key].to(w.dtype).view(-1, 1, 1)
                    else:
                        downs[key] = w
                        continue
                yield name, w
            assert not downs, f"no per_expert_scale for {sorted(downs)}"

        return super().load_weights(fold(weights)) | split_gate_up_weights(self)

    def compile_mm_encoder(self, compile_fn) -> None:
        # Without an image or video limit, or off the first PP rank, upstream
        # leaves the vision tower out.
        if not (
            get_pp_group().is_first_rank
            and any(
                self.multimodal_config.get_limit_per_prompt(m) > 0
                for m in ("image", "video")
            )
        ):
            return
        encoder = _RBLNGemma4VisionEncoder(self.vision_tower, self.embed_vision)
        self._mm_encoder = rbln_utils.BufferedVisionEncoder(
            compile_fn(encoder.eval()),
            specs_by_bucket={
                size: self._mm_input_specs(size)
                for size in self.mm_encoder_patch_buckets
            },
            device=next(self.vision_tower.parameters()).device,
            dtype=self.model_dtype,
        )

    def warmup_mm_encoder(self) -> None:
        if self._mm_encoder is None:
            return
        vision_config = self.config.vision_config
        pool = vision_config.pooling_kernel_size
        patch_pixels = 3 * vision_config.patch_size**2
        with torch.inference_mode():
            for bucket_size in self.mm_encoder_patch_buckets:
                # A full grid whose sides are multiples of the pooling kernel.
                cells = bucket_size // pool**2
                rows = max(d for d in range(1, math.isqrt(cells) + 1) if cells % d == 0)
                ys, xs = torch.meshgrid(
                    torch.arange(rows * pool),
                    torch.arange(cells // rows * pool),
                    indexing="ij",
                )
                positions = torch.stack([xs, ys], dim=-1).reshape(-1, 2)
                pixels = torch.zeros(bucket_size, patch_pixels, dtype=_PATCH_DTYPE)
                self._encode_vision(pixels, positions)

    def _encode_vision(
        self, pixel_values: torch.Tensor, pixel_position_ids: torch.Tensor
    ) -> torch.Tensor:
        """Encode one frame with (-1, -1) marking padded patch positions.

        See EncoderInputBuffers for the lifetime of the encoder inputs.
        """
        buffered_encoder = self._mm_encoder
        assert buffered_encoder is not None
        tower = self.vision_tower
        valid = (pixel_position_ids >= 0).all(dim=-1)
        num_patches = int(valid.sum())
        assert num_patches <= self.mm_encoder_patch_buckets[-1], (
            f"an image of {num_patches} patches exceeds the vision encoder's "
            f"{self.mm_encoder_patch_buckets[-1]}-patch bucket"
        )
        bucket_size = next(b for b in self.mm_encoder_patch_buckets if b >= num_patches)
        valid_rows = slice(num_patches) if valid[:num_patches].all() else valid
        # The positions, padding mask and key bias span the bucket, so the
        # padding is masked whatever an earlier frame left in its patches.
        positions = torch.full((1, bucket_size, 2), -1, dtype=torch.long)
        positions[0, :num_patches] = pixel_position_ids[valid_rows]
        padding = ~(positions >= 0).all(dim=-1)
        key_bias = torch.where(padding, torch.finfo(self.model_dtype).min, 0.0)[
            :, None, :
        ]
        patches = pixel_values[valid_rows]
        inputs = buffered_encoder.input_buffers.stage(
            bucket_size,
            [patches.unsqueeze(0), positions, padding, key_bias],
            num_patches,
        )
        # The patches of a grid whose sides are multiples of the pooling kernel
        # pool into the leading cells, in order.
        num_soft_tokens = num_patches // tower.config.pooling_kernel_size**2
        return rbln_utils.run_mm_encoder(
            lambda *inputs: buffered_encoder.encoder(*inputs)[0],
            inputs,
            num_soft_tokens,
        )

    def _mm_input_specs(self, bucket_size: int) -> list[rbln_utils.EncoderInput]:
        """Use fixed input dtypes so warmup and serving share compiled graphs."""
        patch_pixels = 3 * self.vision_tower.config.patch_size**2
        return [
            rbln_utils.EncoderInput(
                "pixel_values",
                (1, bucket_size, patch_pixels),
                axis=1,
                pad=0.0,
                dtype=_PATCH_DTYPE,
                use_registered_host_buffer=True,
            ),
            rbln_utils.EncoderInput(
                "pixel_position_ids",
                (1, bucket_size, 2),
                axis=1,
                pad=-1.0,
                dtype=torch.long,
                allow_prefix_copy=False,
            ),
            rbln_utils.EncoderInput(
                "padding_positions",
                (1, bucket_size),
                axis=1,
                pad=1.0,
                dtype=torch.bool,
                allow_prefix_copy=False,
            ),
            rbln_utils.EncoderInput(
                "key_bias",
                (1, 1, bucket_size),
                axis=2,
                pad=torch.finfo(self.model_dtype).min,
                allow_prefix_copy=False,
            ),
        ]

    def _process_image_input(
        self, image_input: Gemma4ImageInputs
    ) -> list[torch.Tensor]:
        pixel_values = image_input["pixel_values"]
        pixel_position_ids = image_input["pixel_position_ids"]
        with torch.inference_mode():
            return [
                self._encode_vision(pixel_values[i], pixel_position_ids[i])
                for i in range(len(pixel_values))
            ]

    def _process_video_input(
        self, video_input: Gemma4VideoInputs
    ) -> list[torch.Tensor]:
        pixel_values = video_input["pixel_values_videos"]
        pixel_position_ids = video_input["pixel_position_ids_videos"]
        with torch.inference_mode():
            frames = [
                self._encode_vision(pixel_values[i], pixel_position_ids[i])
                for i in range(pixel_values.shape[0])
            ]
        frame_counts = video_input["video_frame_counts"]
        if isinstance(frame_counts, torch.Tensor):
            frame_counts = frame_counts.tolist()
        videos = []
        for count in frame_counts:
            videos.append(torch.cat(frames[:count]))
            frames = frames[count:]
        return videos

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mm_embeds: torch.Tensor | None = None,
        mm_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        saved_masks = []
        if self.mm_prefix_attn_layers:
            attn_metadata = get_forward_context().attn_metadata
            layer = self.mm_prefix_attn_layers[0]
            metadata = attn_metadata[layer.layer_name]
            if metadata.mm_prefix_row_ends is not None:
                assert metadata.is_prefill and metadata.swa_appends
                if metadata.swa_single_block:
                    mask = _build_mm_prefix_ring_mask(
                        metadata.mm_prefix_row_ends,
                        metadata.seq_lens,
                        layer.sliding_window,
                        self.model_dtype,
                    )
                else:
                    mask = _build_mm_prefix_sliding_mask(
                        metadata.mm_prefix_row_ends,
                        metadata.seq_lens,
                        layer.sliding_window,
                        resolve_kv_cache(metadata, layer.layer_name).size(-2),
                        self.model_dtype,
                    )
                # Workaround: borrow metadata without mutating Attention modules.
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
            if (
                mm_embeds is not None
                and inputs_embeds is None
                and get_pp_group().is_first_rank
            ):
                assert mm_mask is not None
                text_embeds = self.language_model.embed_input_ids(input_ids)
                inputs_embeds = torch.where(mm_mask > 0.5, mm_embeds, text_embeds)
                input_ids = None
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        finally:
            for metadata, original_mask in saved_masks:
                metadata.swa_attn_masks = original_mask
