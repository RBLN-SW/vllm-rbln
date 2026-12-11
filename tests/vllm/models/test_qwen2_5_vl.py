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
"""The RBLN Qwen2.5-VL vision path (one padded frame at a time in window
order, window attention over tiles) tracks upstream's vision tower on the same
weights."""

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


def test_window_blocks_share_a_body_and_hold_no_patch_by_patch_tensor(visual):
    from vllm_rbln.compilation.compiler import compile

    encoder = qwen2_5_vl._RBLNQwen2_5_VisionEncoder(visual).eval()
    graphs = []

    def capture(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    compiled = compile(encoder, backend=capture, fullgraph=True, use_cache=False)
    rotary_dim = visual.blocks[0].attn.hidden_size_per_attention_head // 2
    patches = 320
    rows, ids, token_order = qwen2_5_vl.window_layout(visual, 12, 20)
    valid = rows.numel()
    angles = torch.randn(patches, rotary_dim)
    key_bias = torch.zeros(1, 1, patches)
    key_bias[..., valid:] = -30000.0
    inputs = (
        torch.randn(patches, 3 * TEMPORAL * PATCH * PATCH),
        angles.cos(),
        angles.sin(),
        key_bias,
        torch.nn.functional.pad(ids, (0, patches - valid), value=-1),
        torch.nn.functional.pad(token_order, (0, patches - token_order.numel())),
    )
    with torch.inference_mode():
        torch.testing.assert_close(compiled(*inputs), encoder(*inputs), rtol=0, atol=0)

    (graph,) = graphs
    calls = [
        node
        for node in graph.graph.nodes
        if node.target is torch.ops.higher_order.invoke_subgraph
    ]
    assert len(calls) == len(visual.blocks)
    # Window blocks share one body and full ones another, so the compiler
    # rolls each run of window blocks with the full block after it.
    bodies = [node.args[0].target for node in calls]
    full = set(visual.fullatt_block_indexes)
    assert len({b for i, b in enumerate(bodies) if i in full}) == 1
    assert len({b for i, b in enumerate(bodies) if i not in full}) == 1
    assert len(set(bodies)) == 2
    # The window mask grows with the patches, not with their square.
    shapes = [
        tuple(node.meta["example_value"].shape)
        for node in graph.graph.nodes
        if isinstance(node.meta.get("example_value"), torch.Tensor)
    ]
    assert not [shape for shape in shapes if shape.count(patches) > 1]
