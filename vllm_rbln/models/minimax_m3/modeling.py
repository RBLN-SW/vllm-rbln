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

import importlib.util
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import BatchFeature
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.inputs import ModalityData
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    init_vllm_registered_model,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import ImageItem, MultiModalFieldConfig
from vllm.multimodal.parse import (
    DictEmbeddingItems,
    ModalityDataItems,
    MultiModalDataParser,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.processors.minimax_m3 import (
    MiniMaxM3VLImageProcessor,
    MiniMaxM3VLVideoProcessor,
    resolve_max_long_side_pixel,
)
from vllm.utils.torch_utils import set_default_torch_dtype

import vllm_rbln.utils as rbln_utils
from vllm_rbln.models.interfaces import SupportsRBLNMultiModal


def _load_upstream_common(name: str) -> ModuleType:
    """Import ``vllm.models.minimax_m3.common.<name>`` without running the
    package ``__init__``, which imports the NVIDIA model (CUDA custom ops) at
    import time. The ``common`` modules only use absolute imports."""
    full_name = f"vllm.models.minimax_m3.common.{name}"
    if (module := sys.modules.get(full_name)) is not None:
        return module
    import vllm.models

    path = Path(vllm.models.__file__).parent / "minimax_m3" / "common" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(full_name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


_mm_preprocess = _load_upstream_common("mm_preprocess")
_vision_tower = _load_upstream_common("vision_tower")

if TYPE_CHECKING:
    from vllm.models.minimax_m3.common.mm_preprocess import (
        MiniMaxM3VLMultiModalProcessor,
        MiniMaxM3VLProcessingInfo,
    )
else:
    MiniMaxM3VLProcessingInfo = _mm_preprocess.MiniMaxM3VLProcessingInfo
    MiniMaxM3VLMultiModalProcessor = _mm_preprocess.MiniMaxM3VLMultiModalProcessor


class _RBLNMiniMaxM3VLProcessingInfo(MiniMaxM3VLProcessingInfo):
    def get_data_parser(self) -> MultiModalDataParser:
        return _RBLNMiniMaxM3VLDataParser(
            self.get_image_processor().merge_size,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_max_image_tokens(self) -> int:
        return self._max_frame_tokens(self.get_image_processor(), "image")

    def get_max_video_frame_tokens(self) -> int:
        return self._max_frame_tokens(self.get_video_processor(), "video")

    def _max_frame_tokens(
        self,
        processor: MiniMaxM3VLImageProcessor | MiniMaxM3VLVideoProcessor,
        modality: str,
    ) -> int:
        """The most tokens a frame resizes to under the start-up kwargs, which
        the compiled encoder is sized to: upstream's bound is the largest a
        request's `detail` can reach. `compute_aligned_size` caps both sides at
        the resolved long side, so the largest frame is that square."""
        merged = self.ctx.get_merged_mm_kwargs({})
        scoped = merged.get("images_kwargs" if modality == "image" else "videos_kwargs")
        if isinstance(scoped, Mapping):
            merged = {**merged, **scoped}
        long_side = resolve_max_long_side_pixel(
            merged.get("detail", processor.detail),
            merged.get("max_long_side_pixel", processor.max_long_side_pixel),
            modality=modality,
        )
        return (long_side // (processor.patch_size * processor.merge_size)) ** 2


class _RBLNMiniMaxM3VLMultiModalProcessor(MiniMaxM3VLMultiModalProcessor):
    def _call_hf_processor(
        self, hf_data: Mapping[str, object], hf_kwargs: Mapping[str, object]
    ) -> BatchFeature:
        outputs = super()._call_hf_processor(hf_data, hf_kwargs)

        merge = self.info.get_image_processor().merge_size
        for modality, max_frame_tokens in (
            ("image", self.info.get_max_image_tokens),
            ("video", self.info.get_max_video_frame_tokens),
        ):
            if f"{modality}_grid_thw" not in outputs:
                continue
            limit = max_frame_tokens() * merge**2
            for grid in outputs[f"{modality}_grid_thw"].tolist():
                if grid[1] * grid[2] > limit:
                    raise ValueError(
                        f"The {modality} grid {grid} has {grid[1] * grid[2]} patches "
                        f"a frame, more than the {limit} the RBLN vision encoder is "
                        "compiled for. Lower the request's resize limits, or raise "
                        "the startup limits in --mm-processor-kwargs."
                    )
        return outputs


class _RBLNMiniMaxM3VisionBlock(nn.Module):
    def __init__(self, layer, num_heads, head_dim) -> None:
        super().__init__()
        self.layer = layer
        self.num_heads = num_heads
        self.head_dim = head_dim

    @torch.compiler.nested_compile_region
    def forward(self, hidden, cos, sin, key_bias, rot):
        n = hidden.shape[0]
        layer, attn = self.layer, self.layer.self_attn
        qkv, _ = attn.qkv_proj(layer.layer_norm1(hidden))
        qkv = qkv.view(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q * cos + torch.matmul(q, rot) * sin
        k = k * cos + torch.matmul(k, rot) * sin
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * self.head_dim**-0.5 + key_bias[0]
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out, _ = attn.out_proj(out.transpose(0, 1).reshape(n, -1))
        hidden = hidden + out
        mlp, _ = layer.fc1(layer.layer_norm2(hidden))
        mlp, _ = layer.fc2(layer.act(mlp))
        return hidden + mlp


class _RBLNVisionEncoder(nn.Module):
    def __init__(self, tower: nn.Module, out_dtype: torch.dtype):
        super().__init__()
        vm = tower.vision_model
        attn = vm.encoder.layers[0].self_attn
        self.tower = tower
        self.out_dtype = out_dtype
        self.num_heads = attn.num_heads_per_partition
        self.head_dim = attn.head_dim
        self.blocks = nn.ModuleList(
            _RBLNMiniMaxM3VisionBlock(layer, self.num_heads, self.head_dim)
            for layer in vm.encoder.layers
        )
        w = vm.embeddings.patch_embedding.weight
        self.patch_weight = w.reshape(w.shape[0], -1)
        half = (vm.t_dim + vm.h_dim + vm.w_dim) // 2
        rot = torch.zeros(self.head_dim, self.head_dim)
        for j in range(half):
            rot[j + half, j] = -1.0
            rot[j, j + half] = 1.0
        self.rot = rot.to(device=w.device, dtype=w.dtype)

    def forward(
        self,
        pixel_values: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        vm = self.tower.vision_model
        hidden = vm.pre_layrnorm(F.linear(pixel_values, self.patch_weight))
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
        for block in self.blocks:
            hidden = block(hidden, cos, sin, key_bias, self.rot)
        hidden = self.tower.multi_modal_projector(hidden)
        return self.tower.patch_merge_mlp(hidden).to(self.out_dtype)


class _RBLNMiniMaxM3VLDataParser(MultiModalDataParser):
    # NOTE(RBLN): upstream declares none for MiniMax-M3, so an EC producer
    # publishes no grid and an image cannot reach a consumer as a metadata-only
    # reference. Declared as Qwen2-VL does for image transfers.
    embedding_fields = {
        "image": {"image_embeds": "values", "image_grid_thw": "metadata"},
    }

    def __init__(self, merge_size: int, *args, **kwargs) -> None:
        self._merge_size = merge_size
        super().__init__(*args, **kwargs)

    def _parse_image_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[ImageItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if not isinstance(data, dict):
            return super()._parse_image_data(data)

        def fields_config(
            hf_inputs: Mapping[str, torch.Tensor],
        ) -> Mapping[str, MultiModalFieldConfig]:
            grid_thw = hf_inputs["image_grid_thw"]
            return {
                "image_embeds": MultiModalFieldConfig.flat_from_sizes(
                    "image", grid_thw.prod(-1) // self._merge_size**2
                ),
                "image_grid_thw": MultiModalFieldConfig.batched(
                    "image", keep_on_cpu=True
                ),
            }

        required, optional = self.embedding_field_sets("image")
        return DictEmbeddingItems(
            data,
            modality="image",
            required_fields=required,
            optional_fields=optional,
            fields_factory=fields_config,
        )


def _rotary_tables(tower: nn.Module) -> tuple[rbln_utils.RotaryTable, ...]:
    """One cos/sin table per 3D-RoPE axis of the vision tower."""
    vm = tower.vision_model
    return tuple(
        rbln_utils.RotaryTable(inv_freq)
        for inv_freq in (vm.inv_freq_t, vm.inv_freq_h, vm.inv_freq_w)
    )


@MULTIMODAL_REGISTRY.register_processor(
    _RBLNMiniMaxM3VLMultiModalProcessor,
    info=_RBLNMiniMaxM3VLProcessingInfo,
    dummy_inputs=_mm_preprocess.MiniMaxM3VLDummyInputsBuilder,
)
class RBLNMiniMaxM3SparseForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsRBLNMultiModal, SupportsPP, SupportsEagle3
):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "multi_modal_projector.": "vision_tower.multi_modal_projector.",
            "patch_merge_mlp.": "vision_tower.patch_merge_mlp.",
        },
        orig_to_new_substr={
            ".mlp.fc1.": ".fc1.",
            ".mlp.fc2.": ".fc2.",
        },
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        # The chat parser asks with "image_embeds" for an image sent as embeddings,
        # as the EPD proxy sends one to an EC consumer. Qwen2-VL matches it the
        # same way.
        if modality.startswith("image"):
            return _mm_preprocess.MiniMaxM3VLProcessingInfo.IMAGE_TOKEN
        if modality == "video":
            return _mm_preprocess.MiniMaxM3VLProcessingInfo.VIDEO_TOKEN
        raise ValueError(f"Unsupported modality: {modality!r}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.vision_tower = None
        self.mm_encoder_patch_buckets: list[int] = []
        self.mm_embeds_dtype = vllm_config.model_config.dtype
        mm_config = vllm_config.model_config.multimodal_config
        if (
            mm_config.get_limit_per_prompt("video") > 0
            and getattr(config.vision_config, "vision_segment_max_frames", None) is None
        ):
            raise ValueError(
                "RBLN MiniMax-M3 video encoding does not support "
                "vision_segment_max_frames=None. Disable video with "
                "--limit-mm-per-prompt '{\"video\": 0}' to serve images or text."
            )
        if get_pp_group().is_first_rank and any(
            mm_config.get_limit_per_prompt(m) > 0 for m in ("image", "video")
        ):
            with set_default_torch_dtype(torch.float32):
                self.vision_tower = _vision_tower.MiniMaxVLVisionModel(
                    config=config.vision_config,
                    text_hidden_size=config.text_config.hidden_size,
                    projector_hidden_size=getattr(
                        config, "projector_hidden_size", None
                    ),
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "vision_tower"),
                )

            info = MULTIMODAL_REGISTRY.create_processor(vllm_config.model_config).info
            merge = info.get_image_processor().merge_size
            bounds = []
            if mm_config.get_limit_per_prompt("image") > 0:
                bounds.append(info.get_max_image_tokens())
            if mm_config.get_limit_per_prompt("video") > 0:
                frames = self.vision_tower.vision_model.vision_segment_max_frames
                bounds.append(frames * info.get_max_video_frame_tokens())

            budgets = sorted(
                vllm_config.additional_config.encoder_token_budgets
            ) or sorted(set(bounds))
            max_tokens = max(bounds)
            if budgets[-1] < max_tokens:
                raise ValueError(
                    f"encoder_token_budgets {budgets} must reach "
                    f"{max_tokens} output tokens, the processor's upper bound for "
                    "an image or video segment. Add a budget that large, or lower "
                    "the resize limits in --mm-processor-kwargs."
                )
            self.mm_encoder_patch_buckets = [b * merge**2 for b in budgets]

        self._mm_encoder: rbln_utils.BufferedVisionEncoder | None = None
        self._rotary_tables: tuple[rbln_utils.RotaryTable, ...] | None = None

        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["MiniMaxM3SparseForCausalLM"],
            )
        self.make_empty_intermediate_tensors = (  # type: ignore[method-assign]
            self.language_model.make_empty_intermediate_tensors
        )

    @property
    def model(self) -> nn.Module:
        return self.language_model.model

    @property
    def lm_head(self) -> nn.Module:
        return self.language_model.lm_head

    @property
    def logits_processor(self) -> nn.Module:
        return self.language_model.logits_processor

    def warmup_mm_encoder(self) -> None:
        tower = self.vision_tower
        if tower is None:
            return
        buffered_encoder = self._mm_encoder
        assert buffered_encoder is not None
        with torch.inference_mode():
            for bucket_size in self.mm_encoder_patch_buckets:
                # Every entry valid: the warm-up never masks a key.
                inputs = buffered_encoder.input_buffers.warmup_inputs(
                    bucket_size, fill_overrides={"key_bias": 0.0}
                )
                buffered_encoder.encoder(*inputs)

    def _mm_input_specs(self, bucket_size: int) -> list[rbln_utils.EncoderInput]:
        tower = self.vision_tower
        assert tower is not None
        vm = tower.vision_model
        patch_dim = math.prod(vm.embeddings.patch_embedding.weight.shape[1:])
        head_dim = vm.encoder.layers[0].self_attn.head_dim
        return [
            rbln_utils.EncoderInput(
                "pixel_values",
                (bucket_size, patch_dim),
                axis=0,
                pad=0.0,
                use_registered_host_buffer=True,
            ),
            rbln_utils.EncoderInput("cos", (bucket_size, head_dim), axis=0, pad=1.0),
            rbln_utils.EncoderInput("sin", (bucket_size, head_dim), axis=0, pad=0.0),
            rbln_utils.EncoderInput(
                "key_bias",
                (1, 1, 1, bucket_size),
                axis=3,
                pad=-30000.0,
                allow_prefix_copy=False,
            ),
        ]

    def compile_mm_encoder(self, compile_fn) -> None:
        # Non-first PP ranks and zero image/video limits own no vision tower.
        if self.vision_tower is None:
            return
        encoder = _RBLNVisionEncoder(self.vision_tower, self.mm_embeds_dtype).eval()
        self._mm_encoder = rbln_utils.BufferedVisionEncoder(
            compile_fn(encoder),
            specs_by_bucket={
                size: self._mm_input_specs(size)
                for size in self.mm_encoder_patch_buckets
            },
            device=next(self.vision_tower.parameters()).device,
            dtype=self.vision_tower.dtype,
        )
        self._rotary_tables = _rotary_tables(self.vision_tower)

    def _encoder_inputs(
        self,
        buffered_encoder: rbln_utils.BufferedVisionEncoder,
        pixel_values: torch.Tensor,
        grid_thw: list[int],
        modality: str,
    ) -> list[torch.Tensor]:
        """Stage patches and host-built attention inputs for one image or segment.

        The 3D RoPE layout is `[t, h, w, t, h, w]` in the rotary prefix
        of each head. Time positions start at zero within each segment.

        See EncoderInputBuffers for the lifetime of the returned tensors.
        """
        tower = self.vision_tower
        assert tower is not None
        vm = tower.vision_model
        num_patches = math.prod(grid_thw)
        fits = [b for b in self.mm_encoder_patch_buckets if b >= num_patches]
        assert fits, f"a {modality} of {num_patches} patches (grid {grid_thw})"
        bucket_size = fits[0]

        t, h, w = grid_thw
        merge = tower.spatial_merge_size

        def spatial_ids(ids: torch.Tensor) -> torch.Tensor:
            return (
                ids.reshape(h // merge, merge, w // merge, merge)
                .permute(0, 2, 1, 3)
                .unsqueeze(0)
                .expand(t, -1, -1, -1, -1)
                .flatten()
            )

        t_ids = torch.arange(t).unsqueeze(1).expand(-1, h * w).flatten()
        h_ids = spatial_ids(torch.arange(h).unsqueeze(1).expand(-1, w))
        w_ids = spatial_ids(torch.arange(w).unsqueeze(0).expand(h, -1))
        tables = self._rotary_tables
        assert tables is not None, (
            "Vision RoPE tables are uninitialized. Call compile_mm_encoder() first."
        )
        time_table, height_table, width_table = tables
        time_cos, time_sin = time_table.rows(t)
        height_cos, height_sin = height_table.rows(h)
        width_cos, width_sin = width_table.rows(w)
        cos_half = torch.cat(
            [time_cos[t_ids], height_cos[h_ids], width_cos[w_ids]], dim=-1
        )
        sin_half = torch.cat(
            [time_sin[t_ids], height_sin[h_ids], width_sin[w_ids]], dim=-1
        )
        rotary_half_dim = cos_half.shape[-1]
        rotary_dim = 2 * rotary_half_dim
        head_dim = vm.encoder.layers[0].self_attn.head_dim
        # An identity rotation preserves the remaining head channels.
        cos = torch.ones(num_patches, head_dim)
        sin = torch.zeros(num_patches, head_dim)
        cos[:, :rotary_half_dim] = cos[:, rotary_half_dim:rotary_dim] = cos_half
        sin[:, :rotary_half_dim] = sin[:, rotary_half_dim:rotary_dim] = sin_half
        key_bias = torch.zeros(1, 1, 1, bucket_size)
        key_bias[..., num_patches:] = -30000.0
        return buffered_encoder.input_buffers.stage(
            bucket_size,
            [pixel_values, cos, sin, key_bias],
            num_patches,
        )

    def _encode_item(
        self, pixel_values: torch.Tensor, grid_thw: list[int], modality: str
    ) -> torch.Tensor:
        tower = self.vision_tower
        assert tower is not None
        buffered_encoder = self._mm_encoder
        assert buffered_encoder is not None
        t, h, w = grid_thw
        frames = tower.vision_model.vision_segment_max_frames
        if frames is None:
            frames = t
        merge = tower.spatial_merge_size
        segments = []
        for start in range(0, t, frames):
            seg_t = min(frames, t - start)
            seg_pixels = pixel_values[start * h * w : (start + seg_t) * h * w]
            segments.append(
                rbln_utils.run_mm_encoder(
                    buffered_encoder.encoder,
                    self._encoder_inputs(
                        buffered_encoder, seg_pixels, [seg_t, h, w], modality
                    ),
                    seg_t * h * w // (merge * merge),
                    dtype=self.mm_embeds_dtype,
                )
            )
        return segments[0] if len(segments) == 1 else torch.cat(segments)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        outputs: list[torch.Tensor] = []
        with torch.inference_mode():
            for key in kwargs:
                if key == "pixel_values":
                    modality = "image"
                elif key == "pixel_values_videos":
                    modality = "video"
                else:
                    continue
                pixel_values = kwargs[key]
                if pixel_values is None:
                    continue
                grid_thw = kwargs[f"{modality}_grid_thw"]
                assert isinstance(pixel_values, torch.Tensor)
                assert isinstance(grid_thw, torch.Tensor)
                grids = grid_thw.tolist()
                sizes = [math.prod(g) for g in grids]
                outputs.extend(
                    self._encode_item(pv, g, modality)
                    for pv, g in zip(pixel_values.split(sizes), grids)
                )
        return tuple(outputs)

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
        if (
            mm_embeds is not None
            and inputs_embeds is None
            and get_pp_group().is_first_rank
        ):
            assert mm_mask is not None
            text_embeds = self.language_model.embed_input_ids(input_ids)
            inputs_embeds = torch.where(mm_mask > 0.5, mm_embeds, text_embeds)
            input_ids = None
        return self.language_model(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def maybe_text_only():
            for name, weight in self.hf_to_vllm_mapper.apply(weights):
                if self.vision_tower is None and name.startswith("vision_tower."):
                    continue
                yield name, weight

        loader = AutoWeightsLoader(self)
        return loader.load_weights(maybe_text_only())
