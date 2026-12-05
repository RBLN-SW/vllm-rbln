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

from collections.abc import Callable, Sequence
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.models.muse_glimmer import (
    MuseGlimmerDummyInputsBuilder,
    MuseGlimmerForCausalLM,
    MuseGlimmerImagePixelInputs,
    MuseGlimmerMultiModalProcessor,
    MuseGlimmerProcessingInfo,
    MuseGlimmerVisionEncoder,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors

import vllm_rbln.utils as rbln_utils
from vllm_rbln.logger import init_logger
from vllm_rbln.model_executor.models.interfaces import SupportsRBLNMultiModal
from vllm_rbln.model_executor.models.multimodal import (
    compile_vision_encoder,
    direct_image_cache_rows,
    merge_mm_embeddings,
)
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS

logger = init_logger(__name__)

_MASKED = -30000.0


class _RBLNMuseGlimmerVisionBlock(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block
        attn = block.attn
        self.num_heads = attn.num_heads
        self.head_dim = attn.head_dim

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
        qkv, _ = block.attn.qkv_proj(block.ln_1(x))
        q, k, v = qkv.view(n, 3, self.num_heads, self.head_dim).unbind(1)

        # Upstream's ApplyRotaryEmb: NEOX halves, computed in float32.
        def rotate(t: torch.Tensor) -> torch.Tensor:
            t1, t2 = t.float().chunk(2, dim=-1)
            out = torch.cat((t1 * cos - t2 * sin, t2 * cos + t1 * sin), dim=-1)
            return out.to(x.dtype).transpose(0, 1)

        q, k, v = rotate(q), rotate(k), v.transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.head_dim**-0.5 + bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out, _ = block.attn.o_proj(out.transpose(0, 1).reshape(n, -1))
        x = x + out
        return x + block.mlp(block.ln_2(x))


class _RBLNMuseGlimmerVisionEncoder(nn.Module):
    """Run the vision tower, adapter and projection on one padded image."""

    def __init__(self, model: MuseGlimmerForCausalLM):
        super().__init__()
        tower = model.vision_encoder
        self.tower = tower
        self.adapter = model.vision_adapter
        self.projection = model.vision_projection
        self.norm = model.perception_emb_norm
        self.blocks = nn.ModuleList(
            _RBLNMuseGlimmerVisionBlock(block) for block in tower.transformer
        )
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
        group = tower.merge_kernel_size**2
        # Upstream's pixel shuffle: a token's features are channel-major over
        # its patches.
        x = F.embedding(merge_index.view(-1, group), x).transpose(1, 2)
        x = x.reshape(x.shape[0], -1)
        return self.norm(self.projection(self.adapter(x)))


@MULTIMODAL_REGISTRY.register_processor(
    MuseGlimmerMultiModalProcessor,
    info=MuseGlimmerProcessingInfo,
    dummy_inputs=MuseGlimmerDummyInputsBuilder,
)
class RBLNMuseGlimmerForConditionalGeneration(
    MuseGlimmerForCausalLM, SupportsRBLNMultiModal
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._mm_encoder: rbln_utils.BufferedVisionEncoder | None = None
        self._host_tower: SimpleNamespace | None = None
        self.mm_encoder_patch_buckets: list[int] = []
        mm_config = vllm_config.model_config.get_multimodal_config()
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        self.has_vision = bool(modalities) and self.vision_encoder is not None
        if not self.has_vision:
            return
        # The most output tokens one encoder run makes: an image, or a temporal
        # patch group of a video.
        processor = MULTIMODAL_REGISTRY.get_processing_info(
            vllm_config.model_config
        ).get_hf_processor()
        limits = {
            "image": int(processor.image_processor.max_image_tokens),
            "video": int(processor.video_processor.max_video_frame_tokens),
        }
        max_tokens = max(limits[m] for m in modalities)
        merge = self.vision_encoder.merge_kernel_size
        rbln_config = vllm_config.additional_config
        budgets = sorted(rbln_config.encoder_token_budgets)
        if not budgets:
            # Unset: powers of two from the default prefill chunk counted in
            # patches up to the longest prefill chunk in output tokens (the
            # default one at least), then the largest image.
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
                "frame group. Add a budget that large."
            )
        self.mm_encoder_patch_buckets = [b * merge**2 for b in budgets]
        self.mm_encoder_output_rows = direct_image_cache_rows(vllm_config, budgets[-1])
        self.mm_encoder_has_video = mm_config.get_limit_per_prompt("video") > 0
        logger.info("Vision encoder buckets: patches=%s", self.mm_encoder_patch_buckets)

    def compile_mm_encoder(self, compile_fn: Callable[[nn.Module], nn.Module]) -> None:
        if not (self.has_vision and get_pp_group().is_first_rank):
            return
        tower = self.vision_encoder
        # Upstream's grid helpers read only these attributes; the host runs
        # them on a CPU copy of the position table.
        self._host_tower = SimpleNamespace(
            patch_size=tower.patch_size,
            patch_temporal=tower.patch_temporal,
            pos_emb_height=tower.pos_emb_height,
            pos_emb_width=tower.pos_emb_width,
            head_dim=tower.head_dim,
            positional_embedding_vlm=tower.positional_embedding_vlm.detach().cpu(),
        )
        encoder = _RBLNMuseGlimmerVisionEncoder(self).eval()
        self._mm_encoder = compile_vision_encoder(
            encoder,
            compile_fn,
            image_output_rows=self.mm_encoder_output_rows,
            has_video=self.mm_encoder_has_video,
            specs_by_bucket={
                size: self._mm_input_specs(size)
                for size in self.mm_encoder_patch_buckets
            },
            device=tower.conv1_linear.weight.device,
            dtype=tower.conv1_linear.weight.dtype,
        )

    def warmup_mm_encoder(self) -> None:
        if self._mm_encoder is None:
            return
        buffered_encoder = self._mm_encoder
        with torch.inference_mode():
            for bucket_size in sorted(self.mm_encoder_patch_buckets, reverse=True):
                # Every entry valid: the warm-up never masks a key.
                inputs = buffered_encoder.input_buffers.warmup_inputs(
                    bucket_size, fill_overrides={"key_bias": 0.0}
                )
                buffered_encoder.warmup(inputs)

    def _mm_input_specs(self, bucket_size: int) -> list[rbln_utils.EncoderInput]:
        tower = self.vision_encoder
        patch_dim = tower.conv1_linear.in_features
        rotary_dim = tower.head_dim // 2
        return [
            rbln_utils.EncoderInput(
                "patches",
                (bucket_size, patch_dim),
                axis=0,
                pad=0.0,
                use_registered_host_buffer=True,
            ),
            rbln_utils.EncoderInput(
                "pos_embeds", (bucket_size, tower.hidden_size), axis=0, pad=0.0
            ),
            rbln_utils.EncoderInput(
                "cos", (bucket_size, rotary_dim), axis=0, pad=1.0, dtype=torch.float32
            ),
            rbln_utils.EncoderInput(
                "sin", (bucket_size, rotary_dim), axis=0, pad=0.0, dtype=torch.float32
            ),
            rbln_utils.EncoderInput(
                "key_bias",
                (1, 1, bucket_size),
                axis=2,
                pad=_MASKED,
                allow_prefix_copy=False,
            ),
            rbln_utils.EncoderInput(
                "block_ids", (bucket_size,), axis=0, pad=-1.0, dtype=torch.long
            ),
            rbln_utils.EncoderInput(
                "merge_index", (bucket_size,), axis=0, pad=0.0, dtype=torch.long
            ),
        ]

    def _encoder_inputs(self, pixels: torch.Tensor) -> tuple[list[torch.Tensor], int]:
        buffered_encoder = self._mm_encoder
        host = self._host_tower
        assert buffered_encoder is not None and host is not None
        tower = self.vision_encoder
        cpu = torch.device("cpu")
        pixels = pixels.to(device=cpu, dtype=tower.conv1_linear.weight.dtype)
        grid_h, grid_w = (s // tower.patch_size for s in pixels.shape[-2:])
        num_patches = grid_h * grid_w
        fits = [b for b in self.mm_encoder_patch_buckets if b >= num_patches]
        assert fits, (
            f"an image of {num_patches} patches exceeds the vision encoder's "
            f"{self.mm_encoder_patch_buckets[-1]}-patch bucket"
        )
        patches = MuseGlimmerVisionEncoder._patchify(host, pixels.unsqueeze(0))[0]
        pos_embeds = MuseGlimmerVisionEncoder._get_pos_emb(host, grid_h, grid_w, cpu)
        cos, sin = MuseGlimmerVisionEncoder._make_2d_rope(host, grid_h, grid_w, cpu)
        order, block_lens = MuseGlimmerVisionEncoder._get_sparse_permutation(
            host, grid_h, grid_w, cpu
        )
        block_ids = torch.repeat_interleave(
            torch.arange(len(block_lens)), torch.tensor(block_lens)
        )
        row_of = torch.empty_like(order)
        row_of[order] = torch.arange(num_patches)
        merge = tower.merge_kernel_size
        raster = torch.arange(num_patches).view(
            grid_h // merge, merge, grid_w // merge, merge
        )
        merge_index = row_of[raster.permute(0, 2, 1, 3).reshape(-1)]
        bucket_size = fits[0]
        key_bias = torch.zeros(1, 1, bucket_size)
        key_bias[..., num_patches:] = _MASKED
        inputs = buffered_encoder.input_buffers.stage(
            bucket_size,
            [
                patches[order],
                pos_embeds[order].to(patches.dtype),
                cos[order],
                sin[order],
                key_bias,
                block_ids,
                merge_index,
            ],
            num_patches,
        )
        return inputs, num_patches // merge**2

    def _encode_pixel_groups(
        self,
        pixel_groups: Sequence[torch.Tensor],
        feature_sizes: Sequence[int],
        *,
        is_image: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        buffered_encoder = self._mm_encoder
        assert buffered_encoder is not None
        encoder = (
            buffered_encoder.image_encoder if is_image else buffered_encoder.encoder
        )
        embeds = []
        with torch.inference_mode():
            for pixels in pixel_groups:
                inputs, num_tokens = self._encoder_inputs(pixels)
                embeds.append(rbln_utils.run_mm_encoder(encoder, inputs, num_tokens))
        if is_image:
            assert [emb.shape[0] for emb in embeds] == list(feature_sizes)
            return tuple(embeds)
        features = embeds[0] if len(embeds) == 1 else torch.cat(embeds)
        assert features.shape[0] == sum(feature_sizes)
        return features.split(list(feature_sizes))

    def _process_image_input(
        self, image_input: MuseGlimmerImagePixelInputs
    ) -> tuple[torch.Tensor, ...]:
        if not self.mm_encoder_output_rows:
            return super()._process_image_input(image_input)
        images = list(image_input["pixel_values"])
        sizes = [int(size) for size in image_input["feature_sizes"].tolist()]
        if len(images) != len(sizes):
            raise ValueError("MuseGlimmer image batch metadata does not match pixels")
        return self._encode_pixel_groups(images, sizes, is_image=True)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mm_embeds: torch.Tensor | None = None,
        mm_mask: torch.Tensor | None = None,
        mm_cache_rows: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        if (
            mm_embeds is not None
            and inputs_embeds is None
            and get_pp_group().is_first_rank
        ):
            text_embeds = self.model.embed_input_ids(input_ids)
            inputs_embeds = merge_mm_embeddings(
                text_embeds, mm_embeds, mm_mask, mm_cache_rows
            )
            input_ids = None
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)
