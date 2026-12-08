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
"""The RBLN EXAONE-4.5 vision path (Qwen2.5-VL's, with grouped-query attention
in the blocks) tracks upstream's vision tower on the same weights."""

import pytest
import torch
from transformers.models.exaone4_5.configuration_exaone4_5 import (
    Exaone4_5_VisionConfig,
)
from vllm.model_executor.models.exaone4_5 import EXAONE4_5_VisionTransformer

from vllm_rbln.models.exaone4_5.model import Exaone4_5_ForConditionalGeneration

PATCH, MERGE, TEMPORAL = 14, 2, 2


@pytest.fixture
def visual(vision_tower):
    config = Exaone4_5_VisionConfig(
        depth=4,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        num_key_value_heads=2,
        patch_size=PATCH,
        spatial_merge_size=MERGE,
        temporal_patch_size=TEMPORAL,
        window_size=112,
        fullatt_block_indexes=[1, 3],
        out_hidden_size=32,
        hidden_act="silu",
    )
    return vision_tower(lambda: EXAONE4_5_VisionTransformer(config, norm_eps=1e-6))


def test_image_embeddings_match_upstream_with_grouped_query_attention(
    visual, encoder_graph_manager
):
    # Two images, one with windows cut short at its edges, each padded to its
    # bucket; the blocks attend with two key heads under four query heads.
    grids = [[1, 12, 20], [1, 6, 4]]
    sizes = [t * h * w for t, h, w in grids]
    pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
    manager = encoder_graph_manager(
        Exaone4_5_ForConditionalGeneration, visual, [16, 64]
    )

    with torch.inference_mode():
        expected = visual(pixels, grid_thw=grids).split([n // MERGE**2 for n in sizes])
        embeds = manager.execute(
            {"pixel_values": pixels, "image_grid_thw": torch.tensor(grids)}
        )

    assert len(embeds) == len(expected)
    for got, want in zip(embeds, expected):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
