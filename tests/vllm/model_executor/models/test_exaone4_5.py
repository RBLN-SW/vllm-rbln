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
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.models.exaone4_5 import EXAONE4_5_VisionTransformer

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.model_executor.models.exaone4_5 import (
    RBLNExaone4_5_ForConditionalGeneration,
)

PATCH, MERGE, TEMPORAL = 14, 2, 2


@pytest.fixture
def visual(tmp_path):
    with set_current_vllm_config(make_vllm_config()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path}/dist",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
        try:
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
            torch.manual_seed(0)
            tower = EXAONE4_5_VisionTransformer(config, norm_eps=1e-6).float()
            for param in tower.parameters():
                param.data.normal_(0, 0.05)
            yield tower
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


def test_image_embeddings_match_upstream_with_grouped_query_attention(visual):
    # Two images, one with windows cut short at its edges, each padded to its
    # bucket; the blocks attend with two key heads under four query heads.
    grids = [[1, 12, 20], [1, 6, 4]]
    sizes = [t * h * w for t, h, w in grids]
    pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
    model = RBLNExaone4_5_ForConditionalGeneration.__new__(
        RBLNExaone4_5_ForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.visual = visual
    model.has_vision = True
    model.mm_encoder_patch_buckets = [64, 256]
    model.compile_mm_encoder(lambda encoder: encoder)

    with torch.inference_mode():
        expected = visual(pixels, grid_thw=grids).split([n // MERGE**2 for n in sizes])
        embeds = model._process_image_input(
            {
                "type": "pixel_values",
                "pixel_values": pixels,
                "image_grid_thw": torch.tensor(grids),
            }
        )

    assert len(embeds) == len(expected)
    for got, want in zip(embeds, expected):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
