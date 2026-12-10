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
"""The RBLN Qwen3-VL deepstack levels track upstream's: the vision encoder
emits them past the main embedding, and the model's state hands the language
model the same levels upstream's buffer holds."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer

from vllm_rbln.models.qwen3_vl.model import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModelState,
    RBLNQwen3VLMultiModalProcessor,
)

PATCH, MERGE, TEMPORAL = 16, 2, 2
OUT_HIDDEN, LEVELS = 32, 2


@pytest.fixture
def visual(vision_tower):
    config = Qwen3VLVisionConfig(
        depth=3,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        patch_size=PATCH,
        spatial_merge_size=MERGE,
        temporal_patch_size=TEMPORAL,
        num_position_embeddings=64,
        out_hidden_size=OUT_HIDDEN,
        hidden_act="gelu_pytorch_tanh",
        deepstack_visual_indexes=[0, 1],
    )
    return vision_tower(lambda: Qwen3_VisionTransformer(config, norm_eps=1e-6))


def test_image_embeddings_carry_the_deepstack_levels_as_upstream(
    visual, encoder_graph_manager
):
    # Two images, each padded to its bucket, so the levels go through the same
    # key mask as the main embedding.
    grids = [[1, 8, 12], [1, 6, 4]]
    sizes = [t * h * w for t, h, w in grids]
    pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
    manager = encoder_graph_manager(Qwen3VLForConditionalGeneration, visual, [16, 32])

    with torch.inference_mode():
        expected = visual(pixels, grid_thw=grids).split(
            [n // (MERGE * MERGE) for n in sizes]
        )
        embeds = manager.execute(
            {"pixel_values": pixels, "image_grid_thw": torch.tensor(grids)}
        )

    assert [e.shape[-1] for e in embeds] == [OUT_HIDDEN * (1 + LEVELS)] * 2
    for got, want in zip(embeds, expected):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_the_merge_hands_the_language_model_upstreams_levels():
    # Three image tokens of six; the rows at text positions hold leftovers, as
    # a reused staging buffer does.
    model = Qwen3VLForConditionalGeneration.__new__(Qwen3VLForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.visual_dim = OUT_HIDDEN
    model.deepstack_num_level = LEVELS
    model.multiscale_dim = OUT_HIDDEN * LEVELS
    model.use_deepstack = True
    # Upstream's staging buffers, which its reference path below fills.
    model.deepstack_input_embeds = [torch.zeros(6, OUT_HIDDEN) for _ in range(LEVELS)]
    model.language_model = SimpleNamespace(
        embed_input_ids=torch.nn.Embedding(16, OUT_HIDDEN)
    )
    state = Qwen3VLModelState.__new__(Qwen3VLModelState)
    state.model = model
    state.language_model_path = ["language_model"]
    input_ids = torch.tensor([[5, 1, 1, 1, 6, 7]])
    is_image = input_ids[0] == 1
    rows = torch.randn(3, OUT_HIDDEN * (1 + LEVELS))
    mm_embeds = torch.randn(1, 6, rows.shape[-1])
    mm_embeds[0, is_image] = rows

    with torch.inference_mode():
        merged = state.merge_mm_embeds(
            model,
            {
                "input_ids": input_ids,
                "positions": torch.zeros(3, 1, 6, dtype=torch.long),
                "mm_embeds": mm_embeds,
                "mm_mask": is_image.float().view(1, 6, 1),
            },
        )
        expected = model.embed_input_ids(
            input_ids[0], multimodal_embeddings=[rows], is_multimodal=is_image
        )
        levels = model._get_deepstack_input_embeds(6)

    assert state.mm_embeds_size() == OUT_HIDDEN * (1 + LEVELS)
    assert merged["input_ids"] is None
    torch.testing.assert_close(merged["inputs_embeds"][0], expected)
    deepstack = merged["deepstack_input_embeds"]
    assert deepstack.shape == (LEVELS + 1, 1, 6, OUT_HIDDEN)
    for idx in range(LEVELS):
        torch.testing.assert_close(
            deepstack[idx, 0], levels[f"deepstack_input_embeds_{idx}"]
        )
    # The layers past the last level add the zero row.
    assert not deepstack[LEVELS].any()


def test_the_model_registers_the_rbln_processor():
    factory = Qwen3VLForConditionalGeneration._processor_factory
    assert factory.processor is RBLNQwen3VLMultiModalProcessor
