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

from types import SimpleNamespace
from unittest.mock import Mock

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
from vllm_rbln.models.qwen2_5_vl import model as qwen2_5_vl
from vllm_rbln.models.qwen2_5_vl.model import (
    Qwen2_5_VLForConditionalGeneration,
    RBLNQwen2_5_VLMultiModalProcessor,
)
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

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


def _encoder_graph_manager(visual, compile_fn=Mock):
    """The RBLN model over `visual` under its encoder graph manager, with
    token budgets of 16 and 64 (64 and 256 patches)."""
    model = Qwen2_5_VLForConditionalGeneration.__new__(
        Qwen2_5_VLForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.visual = visual
    manager = RBLNEncoderGraphManager(model, [16, 64], visual.device)
    manager.compile(lambda encoder: compile_fn(wraps=encoder))
    return manager


def test_the_encoder_graph_manager_matches_upstream_for_images_and_video_frames(
    visual,
):
    manager = _encoder_graph_manager(visual)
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


def test_a_video_frame_is_held_to_the_image_bound(monkeypatch):
    # Upstream's video bound covers a clip of many frames; the encoder budgets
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
        qwen2_5_vl.qwen2_5_vl.Qwen2_5_VLMultiModalProcessor,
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
