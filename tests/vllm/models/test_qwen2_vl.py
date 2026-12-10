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
"""The RBLN Qwen2-VL vision path (one padded frame at a time, full attention
with the padding masked) tracks upstream's vision tower on the same weights."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLVisionConfig
from vllm.model_executor.models.qwen2_vl import Qwen2VisionTransformer

from vllm_rbln.models.qwen2_vl import model as qwen2_vl
from vllm_rbln.models.qwen2_vl.model import (
    Qwen2VisionBlock,
    Qwen2VLForConditionalGeneration,
    RBLNQwen2VLMultiModalProcessor,
)

PATCH, MERGE, TEMPORAL, OUT_HIDDEN = 14, 2, 2, 32


@pytest.fixture
def visual(vision_tower):
    config = Qwen2VLVisionConfig(
        depth=4,
        embed_dim=64,
        hidden_size=OUT_HIDDEN,
        num_heads=4,
        mlp_ratio=2,
        patch_size=PATCH,
        spatial_merge_size=MERGE,
        temporal_patch_size=TEMPORAL,
    )
    return vision_tower(lambda: Qwen2VisionTransformer(config, norm_eps=1e-6))


def test_the_encoder_graph_manager_matches_upstream_for_images(
    visual, encoder_graph_manager
):
    manager = encoder_graph_manager(Qwen2VLForConditionalGeneration, visual, [16, 64])
    grids = [[1, 12, 20], [1, 6, 4]]
    sizes = [t * h * w for t, h, w in grids]
    pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
    with torch.inference_mode():
        expected = visual(pixels, grid_thw=grids).split([n // MERGE**2 for n in sizes])
        embeds = manager.execute(
            {"pixel_values": pixels, "image_grid_thw": torch.tensor(grids)}
        )

    for got, want in zip(embeds, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    runs = [call.args[0].shape[0] for call in manager.encoder.call_args_list]
    assert runs == [256, 64]


def test_a_video_frame_is_held_to_the_image_bound(monkeypatch):
    # Upstream's video bound covers a clip of many frames; the encoder budgets
    # hold one frame, sized by the image bound of 64 tokens, 256 patches.
    processor = RBLNQwen2VLMultiModalProcessor.__new__(RBLNQwen2VLMultiModalProcessor)
    processor.info = SimpleNamespace(
        ctx=SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192)),
        get_max_image_tokens=lambda: 64,
        get_hf_config=lambda: SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=MERGE)
        ),
    )
    outputs: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        qwen2_vl.qwen2_vl.Qwen2VLMultiModalProcessor,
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


def test_under_tp_a_rank_takes_its_heads_of_the_gathered_qkv_rows(monkeypatch):
    # Two ranks, each holding half of the fused [q | k | v] rows of four heads.
    # Gathered, rank 1 takes heads 2 and 3 of each, as upstream's split_qkv.
    heads, head_dim = 4, 8
    full = torch.randn(5, 3 * heads * head_dim)
    monkeypatch.setattr(qwen2_vl, "tensor_model_parallel_all_gather", lambda x: full)
    attn = SimpleNamespace(tp_size=2, tp_rank=1)
    block = Qwen2VisionBlock(
        SimpleNamespace(attn=attn), heads // 2, heads // 2, head_dim
    )

    q, k, v = block.split_qkv(full[:, : full.shape[1] // 2])

    expected = full.view(5, 3, heads, head_dim)[:, :, 2:]
    for got, want in zip((q, k, v), expected.unbind(1), strict=True):
        torch.testing.assert_close(got, want)
