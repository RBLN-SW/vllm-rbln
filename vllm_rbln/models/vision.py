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

"""Vision helpers the RBLN multimodal models share."""

import math
from typing import Any, ClassVar

import torch
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec


class GridThwEncoderItems:
    """Upstream's `SupportsEncoderCudaGraph` item methods for a vision tower fed
    flattened patches with a `[t, h, w]` grid an item, as upstream's Qwen-VL
    implements them, for models that do not inherit upstream's VL class. The
    tower is the model's attribute `vision_tower_attr`, its spatial merge the
    tower's attribute `merge_size_attr`."""

    vision_tower_attr: ClassVar[str]
    merge_size_attr: ClassVar[str] = "spatial_merge_size"

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        modality = "image" if "pixel_values" in mm_kwargs else "video"
        merge = getattr(getattr(self, self.vision_tower_attr), self.merge_size_attr)
        return [
            EncoderItemSpec(input_size=t * h * w, output_tokens=t * h * w // merge**2)
            for t, h, w in mm_kwargs[f"{modality}_grid_thw"].tolist()
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        key = "pixel_values" if "pixel_values" in mm_kwargs else "pixel_values_videos"
        grid_key = "image_grid_thw" if key == "pixel_values" else "video_grid_thw"
        grid_thw = mm_kwargs[grid_key]
        items = mm_kwargs[key].split([math.prod(g) for g in grid_thw.tolist()])
        return {
            key: torch.cat([items[i] for i in indices]),
            grid_key: grid_thw[indices],
        }


class RotaryTable:
    """Cache RoPE cosine and sine rows by position in CPU float32.

    The table grows on demand when a caller requests more positions.
    """

    def __init__(self, inv_freq: torch.Tensor, num_positions: int = 256):
        self.inv_freq = inv_freq.detach().to(device="cpu", dtype=torch.float32)
        self._build(num_positions)

    def _build(self, num_positions: int) -> None:
        positions = torch.arange(
            num_positions, device=self.inv_freq.device, dtype=torch.float32
        )
        freqs = torch.outer(positions, self.inv_freq)
        self.cos, self.sin = freqs.cos(), freqs.sin()

    def rows(self, num_positions: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The `[num_positions, dim]` cos and sin rows of positions 0 to
        `num_positions - 1`, to index with a frame's position ids."""
        if num_positions > self.cos.shape[0]:
            self._build(max(num_positions, 2 * self.cos.shape[0]))
        return self.cos[:num_positions], self.sin[:num_positions]
