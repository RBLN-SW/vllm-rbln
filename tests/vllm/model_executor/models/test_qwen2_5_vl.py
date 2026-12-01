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
"""The RBLN Qwen2.5-VL vision path (one padded frame at a time, in window order,
window attention as a mask) tracks upstream's vision tower on the same weights."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLVisionConfig,
)
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.models.qwen2_5_vl import Qwen2_5_VisionTransformer

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.model_executor.models import qwen2_5_vl
from vllm_rbln.model_executor.models.qwen2_5_vl import (
    RBLNQwen2_5_VLForConditionalGeneration,
    RBLNQwen2_5_VLMultiModalProcessor,
)

# A window is 112 / 14 / 2 = 4 x 4 merge units.
PATCH, MERGE, TEMPORAL, OUT_HIDDEN = 14, 2, 2, 32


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
            torch.manual_seed(0)
            tower = Qwen2_5_VisionTransformer(config, norm_eps=1e-6).float()
            for param in tower.parameters():
                param.data.normal_(0, 0.05)
            yield tower
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


def _model(visual, buckets):
    model = RBLNQwen2_5_VLForConditionalGeneration.__new__(
        RBLNQwen2_5_VLForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.visual = visual
    model.has_vision = True
    model.mm_encoder_patch_buckets = buckets
    model.compile_mm_encoder(lambda encoder: encoder)
    return model


def test_image_embeddings_match_upstream(visual):
    # Merge grids of 6 x 10 and 3 x 2 units: the first has windows cut short at
    # its edges, and each image is padded to its bucket (256 and 64 patches).
    grids = [[1, 12, 20], [1, 6, 4]]
    sizes = [t * h * w for t, h, w in grids]
    pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
    model = _model(visual, [64, 256])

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


def test_video_frames_run_one_at_a_time_and_match_upstream(visual):
    # Upstream's full-attention blocks attend within a temporal patch; here
    # each one is an encoder run of its own.
    grids = [[3, 8, 12]]
    sizes = [t * h * w for t, h, w in grids]
    pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
    model = _model(visual, [128])

    with torch.inference_mode():
        (expected,) = visual(pixels, grid_thw=grids).split(
            [n // MERGE**2 for n in sizes]
        )
        (embeds,) = model._process_video_input(
            {
                "type": "pixel_values_videos",
                "pixel_values_videos": pixels,
                "video_grid_thw": torch.tensor(grids),
            }
        )

    torch.testing.assert_close(embeds, expected, rtol=1e-4, atol=1e-5)


def test_a_video_frame_is_held_to_the_image_bound(monkeypatch):
    # Upstream's video bound covers a clip of many frames; the encoder buckets
    # hold one frame, sized by the image bound of 64 tokens, 256 patches.
    processor = RBLNQwen2_5_VLMultiModalProcessor.__new__(
        RBLNQwen2_5_VLMultiModalProcessor
    )
    processor.info = SimpleNamespace(
        ctx=SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192)),
        get_max_image_tokens=lambda: 64,
        get_hf_config=lambda: SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=MERGE)
        ),
    )
    outputs: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        qwen2_5_vl.Qwen2_5_VLMultiModalProcessor,
        "_apply_hf_processor_main",
        lambda self, mm_items, hf_kwargs: outputs,
    )

    outputs = {
        "pixel_values_videos": torch.zeros(1),
        "video_grid_thw": torch.tensor([[8, 16, 16]]),
    }
    assert processor._apply_hf_processor_main(None, {}) is outputs

    outputs = {
        "pixel_values_videos": torch.zeros(1),
        "video_grid_thw": torch.tensor([[2, 18, 16]]),
    }
    with pytest.raises(ValueError, match="288 patches per frame, more than the 256"):
        processor._apply_hf_processor_main(None, {})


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
