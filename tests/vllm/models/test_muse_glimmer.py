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

"""The RBLN Muse-Glimmer: the encoder graph path (one padded temporal group at
a time, sparse blocks and padding masked) tracks upstream's vision tower on the
same weights, its token budgets resolve from the config, and its attention
keeps a decode batch's requests apart."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers.models.muse_glimmer.configuration_muse_glimmer import (
    MuseGlimmerConfig,
    MuseGlimmerVisionConfig,
)
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models import muse_glimmer as upstream

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.config import RBLNConfig
from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.muse_glimmer import model as muse_glimmer
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

# Sparse blocks of 4 x 4 patches, merged 2 x 2 into a token.
PATCH, BLOCK, MERGE, TEMPORAL, HIDDEN = 2, 4, 2, 2, 32


@pytest.fixture
def model(tmp_path):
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
            config = MuseGlimmerConfig(
                vision_config=MuseGlimmerVisionConfig(
                    patch_size=PATCH,
                    pos_emb_height=BLOCK,
                    pos_emb_width=BLOCK,
                    num_attention_heads=4,
                    num_hidden_layers=3,
                    hidden_size=64,
                    intermediate_size=128,
                    merge_size=MERGE,
                    patch_temporal=TEMPORAL,
                    layer_types=[
                        "window_attention",
                        "window_attention",
                        "full_attention",
                    ],
                ),
                out_hidden_size=64 * MERGE**2,
                projector_hidden_size=48,
            )
            torch.manual_seed(0)
            model = muse_glimmer.MuseGlimmerForCausalLM.__new__(
                muse_glimmer.MuseGlimmerForCausalLM
            )
            torch.nn.Module.__init__(model)
            model.vision_encoder = upstream.MuseGlimmerVisionEncoder(config).float()
            model.vision_adapter = upstream.MuseGlimmerVisionAdapter(config)
            model.vision_projection = torch.nn.Linear(48, HIDDEN, bias=False)
            model.perception_emb_norm = RMSNorm(HIDDEN, eps=1e-5, has_weight=False)
            model._host_tower = None
            for param in model.parameters():
                param.data.normal_(0, 0.05)
            yield model
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


def _pixels(t: int, h: int, w: int) -> torch.Tensor:
    return torch.randn(t * h * w, TEMPORAL * 3 * PATCH**2)


def test_images_and_a_video_match_upstream(model):
    # A 10 x 12 patch image first (budget 32), then a 6 x 10 one (budget 16)
    # and a video of two 8 x 8 groups, so each bucket's padding holds an
    # earlier run's stale rows. Neither image's sides are whole blocks.
    manager = RBLNEncoderGraphManager(model, [16, 32], torch.device("cpu"))
    manager.compile(lambda module: Mock(wraps=module))
    grids = {
        "image": torch.tensor([[1, 10, 12], [1, 6, 10]]),
        "video": torch.tensor([[2, 8, 8]]),
    }

    with torch.inference_mode():
        for modality, grid_thw in grids.items():
            pixels = torch.cat([_pixels(*g) for g in grid_thw.tolist()])
            key = "pixel_values" if modality == "image" else "pixel_values_videos"
            got = manager.execute({key: pixels, f"{modality}_grid_thw": grid_thw})
            want = upstream.MuseGlimmerForCausalLM._encode_pixel_values(
                model, pixels, grid_thw
            )
            assert len(got) == len(want)
            for g, w in zip(got, want):
                torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-5)

    rows = [call.args[0].shape[0] for call in manager.encoder.call_args_list]
    assert rows == [128, 64, 64, 64]


def _token_budgets(monkeypatch, budgets, *, max_tokens=256):
    """The model's budgets, the processor's largest image at `max_tokens`
    output tokens."""
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(max_image_tokens=max_tokens),
        video_processor=SimpleNamespace(max_video_frame_tokens=max_tokens),
    )
    monkeypatch.setattr(
        muse_glimmer.MULTIMODAL_REGISTRY,
        "get_processing_info",
        lambda config: SimpleNamespace(get_hf_processor=lambda: processor),
    )
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda modality: 1)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(vision_config=SimpleNamespace(merge_size=MERGE)),
            get_multimodal_config=lambda: mm_config,
        ),
        additional_config=RBLNConfig(
            encoder_token_budgets=budgets, prefill_chunk_size=512
        ),
    )
    return muse_glimmer.MuseGlimmerForCausalLM.get_rbln_encoder_token_budgets(
        vllm_config
    )


@pytest.mark.parametrize(
    ("budgets", "max_tokens", "resolved"),
    [
        ([256, 64], 256, [64, 256]),
        # Unset: 128, 256 and 512 output tokens, then the largest image.
        ([], 4096, [128, 256, 512, 4096]),
        ([], 144, [128, 144]),
    ],
)
def test_token_budgets_resolve_from_the_config(
    monkeypatch, budgets, max_tokens, resolved
):
    assert _token_budgets(monkeypatch, budgets, max_tokens=max_tokens) == resolved


def test_token_budgets_below_the_largest_image_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="must reach 256 output tokens"):
        _token_budgets(monkeypatch, [64])


def test_a_decode_batch_matches_its_requests_run_alone():
    heads, kv_heads, head_dim, hidden = 4, 2, 8, 16
    q_size, kv_size = heads * head_dim, kv_heads * head_dim
    torch.manual_seed(0)
    w_qkv = torch.randn(q_size + 2 * kv_size, hidden)
    w_gate = torch.randn(q_size, hidden)
    w_o = torch.randn(hidden, q_size)
    layer = muse_glimmer.MuseGlimmerAttention.__new__(muse_glimmer.MuseGlimmerAttention)
    torch.nn.Module.__init__(layer)
    layer.q_size, layer.kv_size, layer.head_dim = q_size, kv_size, head_dim
    with set_current_vllm_config(make_vllm_config()):
        layer.qk_norm = RMSNorm(head_dim, eps=1e-5, has_weight=False)
    layer.scale_query_by = 3.87
    layer.rotary_emb = None
    layer.qkv_proj = lambda x: (x @ w_qkv.T, None)
    # Mixes the query with the value so both reach the output.
    layer.attn = lambda q, k, v: q + v.repeat_interleave(heads // kv_heads, dim=-1)
    layer.output_gate_proj = lambda x: (x @ w_gate.T, None)
    layer.o_proj = lambda x: (x @ w_o.T, None)
    hidden_states = torch.randn(2, 1, hidden)
    positions = torch.tensor([[5], [9]])

    batched = layer(positions, hidden_states)

    alone = torch.cat(
        [layer(positions[i : i + 1], hidden_states[i : i + 1]) for i in range(2)]
    )
    assert batched.shape == hidden_states.shape
    torch.testing.assert_close(batched, alone)
    # Upstream's forward on the same rows, flattened to [tokens, hidden].
    flat = upstream.MuseGlimmerAttention.forward(
        layer, positions.flatten(), hidden_states.flatten(0, 1)
    )
    torch.testing.assert_close(batched.flatten(0, 1), flat)


def test_construction_swaps_in_the_rbln_attention(monkeypatch):
    def upstream_init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        layers = []
        for _ in range(2):
            layer = torch.nn.Module()
            layer.self_attn = upstream.MuseGlimmerAttention.__new__(
                upstream.MuseGlimmerAttention
            )
            torch.nn.Module.__init__(layer.self_attn)
            layer.self_attn.attn = torch.nn.Module()
            layers.append(layer)
        self.model = SimpleNamespace(layers=layers, start_layer=0, end_layer=2)

    monkeypatch.setattr(upstream.MuseGlimmerForCausalLM, "__init__", upstream_init)
    model = muse_glimmer.MuseGlimmerForCausalLM(vllm_config=None)

    for layer in model.model.layers:
        assert type(layer.self_attn) is muse_glimmer.MuseGlimmerAttention
        assert type(layer.self_attn.attn) is RBLNAttention
