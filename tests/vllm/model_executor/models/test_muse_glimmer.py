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

"""The RBLN Muse-Glimmer image and video paths (one padded image or temporal
patch group at a time, sparse blocks and padding masked) track upstream's vision
tower on the same weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.models.muse_glimmer import (
    MuseGlimmerForCausalLM,
    MuseGlimmerModel,
    MuseGlimmerRMSNorm,
    MuseGlimmerVisionAdapter,
    MuseGlimmerVisionEncoder,
)
from vllm.transformers_utils.configs.muse_glimmer import (
    MuseGlimmerConfig,
    MuseGlimmerTextConfig,
    MuseGlimmerVisionConfig,
)

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.config import RBLNConfig
from vllm_rbln.model_executor.models import muse_glimmer
from vllm_rbln.model_executor.models.muse_glimmer import (
    RBLNMuseGlimmerForConditionalGeneration,
)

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
            config = MuseGlimmerVisionConfig(
                patch_size=PATCH,
                pos_emb_height=BLOCK,
                pos_emb_width=BLOCK,
                num_attention_heads=4,
                num_hidden_layers=3,
                hidden_size=64,
                intermediate_size=128,
                merge_kernel_size=MERGE,
                output_dim=64 * MERGE**2,
                patch_temporal=TEMPORAL,
                adapter_dim=48,
                layer_types=["window_attention", "window_attention", "full_attention"],
            )
            torch.manual_seed(0)
            model = RBLNMuseGlimmerForConditionalGeneration.__new__(
                RBLNMuseGlimmerForConditionalGeneration
            )
            torch.nn.Module.__init__(model)
            model.vision_encoder = MuseGlimmerVisionEncoder(config).float()
            model.vision_adapter = MuseGlimmerVisionAdapter(config)
            model.vision_projection = torch.nn.Linear(48, HIDDEN, bias=False)
            model.perception_emb_norm = MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)
            for param in model.parameters():
                param.data.normal_(0, 0.05)
            model.has_vision = True
            model.mm_encoder_patch_buckets = [64, 128]
            yield model
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


def test_images_and_a_video_group_match_upstream(model):
    # A 10 x 12 patch image first (bucket 128), then a 6 x 10 one (bucket 64)
    # and a video group of 8 x 8, so the padding of each bucket holds an earlier
    # input's stale rows. Neither image's sides are whole blocks.
    images = [
        torch.randn(3, 10 * PATCH, 12 * PATCH),
        torch.randn(3, 6 * PATCH, 10 * PATCH),
    ]
    video = [torch.randn(3 * TEMPORAL, 8 * PATCH, 8 * PATCH)]
    model.compile_mm_encoder(lambda encoder: Mock(wraps=encoder))
    encoder = model._mm_encoder.encoder

    with torch.inference_mode():
        for groups in (images, video):
            sizes = [g.shape[-2] * g.shape[-1] // (PATCH * MERGE) ** 2 for g in groups]
            got = model._encode_pixel_groups(groups, sizes)
            want = MuseGlimmerForCausalLM._encode_pixel_groups(model, groups, sizes)
            assert len(got) == len(want)
            for g, w in zip(got, want):
                torch.testing.assert_close(g, w, rtol=1e-4, atol=1e-5)

    assert [call.args[0].shape[0] for call in encoder.call_args_list] == [128, 64, 64]


def test_warmup_runs_the_encoder_once_over_each_bucket(model):
    model.compile_mm_encoder(lambda encoder: Mock(wraps=encoder))
    encoder = model._mm_encoder.encoder

    model.warmup_mm_encoder()

    assert [call.args[0].shape[0] for call in encoder.call_args_list] == [128, 64]
    # Warm-up compiles the shapes a request's image arrives in.
    request, _ = model._encoder_inputs(torch.zeros(3, 8 * PATCH, 8 * PATCH))
    assert [(x.shape, x.dtype) for x in encoder.call_args_list[-1].args] == [
        (x.shape, x.dtype) for x in request
    ]


def _build_with_token_budgets(
    monkeypatch, budgets, *, max_tokens=256, enable_vision=True, config=None
):
    """The model with upstream's construction stubbed out, the processor's
    largest image at `max_tokens` output tokens."""

    def init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        self.config = MuseGlimmerConfig() if config is None else config
        self.vision_encoder = SimpleNamespace(merge_kernel_size=MERGE)

    monkeypatch.setattr(muse_glimmer.MuseGlimmerForCausalLM, "__init__", init)
    processor = SimpleNamespace(
        image_processor=SimpleNamespace(max_image_tokens=max_tokens),
        video_processor=SimpleNamespace(max_video_frame_tokens=max_tokens),
    )
    monkeypatch.setattr(
        muse_glimmer.MULTIMODAL_REGISTRY,
        "get_processing_info",
        lambda config: SimpleNamespace(get_hf_processor=lambda: processor),
    )
    mm_config = SimpleNamespace(
        get_limit_per_prompt=lambda modality: int(enable_vision)
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_multimodal_config=lambda: mm_config),
        additional_config=RBLNConfig(
            encoder_token_budgets=budgets, prefill_chunk_size=512
        ),
    )
    return RBLNMuseGlimmerForConditionalGeneration(vllm_config=vllm_config)


@pytest.mark.parametrize("enable_vision", [False, True])
@pytest.mark.parametrize(
    "config, image_token",
    [
        (MuseGlimmerConfig(image_token_id=17), 17),
        (MuseGlimmerTextConfig(patch_token_id=23), 23),
        (MuseGlimmerTextConfig(), 200092),
    ],
)
def test_speculative_image_token_alias(monkeypatch, enable_vision, config, image_token):
    model = _build_with_token_budgets(
        monkeypatch, [], enable_vision=enable_vision, config=config
    )
    assert model.config.image_token_index == image_token


@pytest.mark.parametrize("enable_vision", [False, True])
def test_speculative_language_model_includes_lm_head(monkeypatch, enable_vision):
    model = _build_with_token_budgets(monkeypatch, [], enable_vision=enable_vision)
    model.model = MuseGlimmerModel.__new__(MuseGlimmerModel)
    torch.nn.Module.__init__(model.model)
    model.model.embed_tokens = torch.nn.Embedding(4, 2)
    model.lm_head = torch.nn.Linear(2, 4)

    language_model = model.get_language_model()
    assert language_model.model.embed_tokens is model.model.embed_tokens
    assert language_model.lm_head is model.lm_head


@pytest.mark.parametrize(
    ("budgets", "max_tokens", "buckets"),
    [
        ([256, 64], 256, [256, 1024]),
        # Unset: 128, 256 and 512 output tokens, then the largest image.
        ([], 4096, [512, 1024, 2048, 16384]),
        ([], 144, [512, 576]),
    ],
)
def test_token_budgets_resolve_to_patch_buckets(
    monkeypatch, budgets, max_tokens, buckets
):
    model = _build_with_token_budgets(monkeypatch, budgets, max_tokens=max_tokens)

    assert model.mm_encoder_patch_buckets == buckets


def test_token_budgets_below_the_largest_image_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="must reach 256 output tokens"):
        _build_with_token_budgets(monkeypatch, [64])
