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

from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from rebel.core.custom_converter import pytorch as rbln_converter
from torch import nn
from vllm.config import VllmConfig

from vllm_rbln.utils import BufferedVisionEncoder, EncoderInput


@torch.library.custom_op("rbln_custom_ops::merge_mm_cache", mutates_args=())
def _merge_mm_cache(
    cache: torch.Tensor, text: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    indices = rows.clamp_min(0).to(torch.long).unsqueeze(-1)
    image = torch.gather(cache, 0, indices.expand_as(text))
    return torch.where(rows.unsqueeze(-1) >= 0, image, text)


@_merge_mm_cache.register_fake
def _merge_mm_cache_fake(cache, text, rows):
    return torch.empty_like(text)


class _PaddedVisionEncoder(nn.Module):
    """Give cached images one row extent across all encoder input buckets."""

    def __init__(self, encoder: nn.Module, output_rows: int):
        super().__init__()
        self.encoder = encoder
        self.output_rows = output_rows

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        embeds = self.encoder(*inputs)
        padding = self.output_rows - embeds.size(-2)
        return F.pad(embeds, (0, 0, 0, padding)) if padding else embeds


def direct_image_cache_rows(vllm_config: VllmConfig, output_rows: int) -> int:
    """Return the fixed cache extent for local image prefill."""
    if vllm_config.device_config.device.type != "rbln" or not hasattr(
        rbln_converter, "extend_merge_mm_cache"
    ):
        return 0
    parallel = vllm_config.parallel_config
    if (
        vllm_config.ec_transfer_config is not None
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
    ):
        return 0
    mm_config = vllm_config.model_config.get_multimodal_config()
    return output_rows if mm_config.get_limit_per_prompt("image") > 0 else 0


def compile_vision_encoder(
    encoder: nn.Module,
    compile_fn: Callable[[nn.Module], nn.Module],
    *,
    specs_by_bucket: Mapping[int, Sequence[EncoderInput]],
    device: torch.device | str,
    dtype: torch.dtype,
    image_output_rows: int,
    has_video: bool,
) -> BufferedVisionEncoder:
    image_encoder = None
    if image_output_rows:
        image_encoder = compile_fn(
            _PaddedVisionEncoder(encoder, image_output_rows).eval()
        )
    frame_encoder = (
        image_encoder
        if image_encoder is not None and not has_video
        else compile_fn(encoder.eval())
    )
    return BufferedVisionEncoder(
        frame_encoder,
        image_encoder=image_encoder,
        specs_by_bucket=specs_by_bucket,
        device=device,
        dtype=dtype,
    )


def merge_mm_embeddings(
    text: torch.Tensor,
    mm_embeds: torch.Tensor,
    mm_mask: torch.Tensor | None,
    mm_cache_rows: torch.Tensor | None,
) -> torch.Tensor:
    if mm_cache_rows is None:
        assert mm_mask is not None
        return torch.where(mm_mask > 0.5, mm_embeds, text)
    return _merge_mm_cache(
        mm_embeds, text.flatten(0, 1), mm_cache_rows.flatten()
    ).view_as(text)
