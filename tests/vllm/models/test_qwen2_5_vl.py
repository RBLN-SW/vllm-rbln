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
"""The RBLN Qwen2.5-VL vision path (one padded frame at a time, window
attention as a mask) tracks upstream's vision tower on the same weights."""

import pytest
import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLVisionConfig,
)
from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionTransformer

from vllm_rbln.models.qwen2_5_vl import model as qwen2_5_vl
from vllm_rbln.models.qwen2_5_vl.model import Qwen2_5_VLForConditionalGeneration

# A window is 112 / 14 / 2 = 4 x 4 merge units.
PATCH, MERGE, TEMPORAL, OUT_HIDDEN = 14, 2, 2, 32


@pytest.fixture
def visual(vision_tower):
    config = Qwen2_5_VLVisionConfig(
        depth=4,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        patch_size=PATCH,
        spatial_merge_size=MERGE,
        temporal_patch_size=TEMPORAL,
        window_size=112,
        fullatt_block_indexes=[1, 3],
        out_hidden_size=OUT_HIDDEN,
        hidden_act="silu",
    )
    return vision_tower(lambda: Qwen2_5_VisionTransformer(config, norm_eps=1e-6))


def test_the_encoder_graph_manager_matches_upstream_for_images_and_video_frames(
    visual, encoder_graph_manager
):
    manager = encoder_graph_manager(
        Qwen2_5_VLForConditionalGeneration, visual, [16, 64]
    )
    for key, grids in (
        # A merge grid of 6 x 10 units has windows cut short at its edges.
        ("image", [[1, 12, 20], [1, 6, 4]]),
        # Upstream's full-attention blocks attend within a temporal patch;
        # here each is an encoder run of its own.
        ("video", [[3, 8, 12]]),
    ):
        sizes = [t * h * w for t, h, w in grids]
        pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
        pixel_key = "pixel_values" if key == "image" else "pixel_values_videos"
        with torch.inference_mode():
            expected = visual(pixels, grid_thw=grids).split(
                [n // MERGE**2 for n in sizes]
            )
            embeds = manager.execute(
                {pixel_key: pixels, f"{key}_grid_thw": torch.tensor(grids)}
            )

        assert len(embeds) == len(expected)
        for got, want in zip(embeds, expected):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    runs = [call.args[0].shape[0] for call in manager.encoder.call_args_list]
    assert runs == [256, 64, 256, 256, 256]


def test_window_and_full_blocks_trace_as_one_region(visual):
    from vllm_rbln.compilation.compiler import compile

    encoder = qwen2_5_vl._RBLNQwen2_5_VisionEncoder(visual).eval()
    graphs = []

    def capture(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    compiled = compile(encoder, backend=capture, fullgraph=True, use_cache=False)
    rotary_dim = visual.blocks[0].attn.hidden_size_per_attention_head // 2
    patches = 32
    angles = torch.randn(patches, rotary_dim)
    key_bias = torch.zeros(1, 1, patches)
    key_bias[..., -8:] = -30000.0
    inputs = (
        torch.randn(patches, 3 * TEMPORAL * PATCH * PATCH),
        angles.cos(),
        angles.sin(),
        key_bias,
        torch.arange(patches, dtype=torch.int32) // 16,
    )
    with torch.inference_mode():
        torch.testing.assert_close(compiled(*inputs), encoder(*inputs), rtol=0, atol=0)

    # The compiler rolls the blocks only if window and full ones share a body.
    (graph,) = graphs
    calls = [
        node
        for node in graph.graph.nodes
        if node.target is torch.ops.higher_order.invoke_subgraph
    ]
    assert len(calls) == len(visual.blocks)
    assert len({node.args[0].target for node in calls}) == 1
