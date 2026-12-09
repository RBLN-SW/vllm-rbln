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

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.utils import PPMissingLayer


def _bare(cls):
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


@pytest.fixture
def vision_tower(tmp_path):
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        destroy_distributed_environment,
        destroy_model_parallel,
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )

    from tests.vllm.vllm_config import make_vllm_config
    from vllm_rbln.models.glm5_next.model import Glm5NextVisionTransformer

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
            config = SimpleNamespace(
                depth=3,
                hidden_size=128,
                intermediate_size=256,
                num_heads=2,
                patch_size=2,
                temporal_patch_size=2,
                in_channels=3,
                spatial_merge_size=2,
                out_hidden_size=64,
                projection_intermediate_size=128,
                swiglu_limit=7.0,
                rms_norm_eps=1e-6,
                max_position_embeddings=1024,
            )
            torch.manual_seed(0)
            tower = Glm5NextVisionTransformer(config, config).float().eval()
            for param in tower.parameters():
                param.data.normal_(0, 0.05)
            yield tower
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


def test_vision_blocks_trace_as_regions_with_shared_weights(vision_tower):
    from vllm_rbln.compilation.compiler import compile
    from vllm_rbln.models.glm5_next.model import _RBLNGlm5NextVisionEncoder

    tower = vision_tower
    original_keys = list(tower.state_dict())
    encoder = _RBLNGlm5NextVisionEncoder(tower, torch.bfloat16).eval()
    graphs = []

    def capture(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    compiled = compile(encoder, backend=capture, fullgraph=True, use_cache=False)
    with torch.inference_mode():
        for tokens in (8, 12):
            angles = torch.randn(tokens, 64)
            bias = torch.zeros(1, 1, tokens)
            bias[..., -4:] = -30000.0
            inputs = (torch.randn(tokens, 24), angles.cos(), angles.sin(), bias)
            torch.testing.assert_close(
                compiled(*inputs), encoder(*inputs), rtol=0, atol=0
            )
    assert len(graphs) == 2
    for graph in graphs:
        calls = [
            node
            for node in graph.graph.nodes
            if node.target is torch.ops.higher_order.invoke_subgraph
        ]
        assert len(calls) == len(tower.blocks)
    assert list(tower.state_dict()) == original_keys
    assert {id(p) for p in encoder.parameters()} == {id(p) for p in tower.parameters()}


def test_the_encoder_graph_manager_reuses_buffers_without_changing_a_frame(
    vision_tower,
):
    import vllm_rbln.models.glm5_next.model as glm
    from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

    model = _bare(glm.Glm5NextForConditionalGeneration)
    model.visual = vision_tower
    model.mm_embeds_dtype = torch.float32
    model._rotary_table = glm._rotary_table(vision_tower)
    manager = RBLNEncoderGraphManager(model, [4], torch.device("cpu"))
    manager.compile(lambda encoder: encoder)
    large = {
        "pixel_values": torch.randn(16, 24),
        "image_grid_thw": torch.tensor([[1, 4, 4]]),
    }
    small = {
        "pixel_values": torch.randn(8, 24),
        "image_grid_thw": torch.tensor([[1, 2, 4]]),
    }

    manager.execute(large)
    (actual,) = manager.execute(small)

    ((pixels, cos, sin, key_bias),) = model.prepare_rbln_encoder_replay_buffers(small)
    with torch.inference_mode():
        expected = manager.module(pixels, cos, sin, key_bias)
    assert actual.shape == (2, 64)
    torch.testing.assert_close(actual, expected)


def test_load_time_transforms_run_once_after_every_weight(monkeypatch):
    import vllm_rbln.models.glm5_next.model as glm

    calls: list[tuple[int, str]] = []
    layers = []
    for i, attn_cls in enumerate((glm.RBLNGlm5NextKDA, glm.RBLNGlm5NextDSA)):
        attn = _bare(attn_cls)
        attn.prepare_weights = lambda i=i: calls.append((i, "prepare_weights"))
        attn.indexer = SimpleNamespace(
            fold_hadamard=lambda i=i: calls.append((i, "fold_hadamard"))
        )
        layer = _bare(glm.RBLNGlm5NextDecoderLayer)
        layer.self_attn = attn
        layer.expand_hc_scales = lambda i=i: calls.append((i, "expand_hc_scales"))
        layers.append(layer)
    model = _bare(glm.RBLNGlm5NextModel)
    model.config = SimpleNamespace()
    model.layers = torch.nn.ModuleList(layers)
    model.start_layer, model.end_layer = 0, 2
    runs: list[list[str]] = []

    def load(module, config, weights, keep):
        runs.append([name for name, _ in weights if keep(name)])
        return set(runs[-1])

    monkeypatch.setattr(glm, "_load_glm5_next_weights", load)
    causal = _bare(glm.Glm5NextForCausalLM)
    causal.model = model
    causal.lm_head = torch.nn.Linear(1, 1, bias=False)

    causal.load_weights(
        [
            ("model.language_model.layers.0.a", torch.zeros(1)),
            ("lm_head.weight", torch.zeros(1, 1)),
            ("model.language_model.layers.1.b", torch.zeros(1)),
        ]
    )

    assert runs == [["layers.0.a"], ["layers.1.b"]]
    assert calls == [
        (0, "expand_hc_scales"),
        (0, "prepare_weights"),
        (1, "expand_hc_scales"),
        (1, "fold_hadamard"),
    ]


def _build_with_token_budgets(
    monkeypatch,
    budgets,
    limits,
    is_first_rank=True,
    built=None,
    *,
    max_tokens=None,
    prefill_chunk_size=512,
):
    max_tokens = max_tokens or {"image": 4, "video": 16}
    import vllm_rbln.models.glm5_next.model as glm
    from vllm_rbln.config import RBLNConfig

    cls = glm.Glm5NextForConditionalGeneration
    built = [] if built is None else built

    def init_language_model(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace()

    monkeypatch.setattr(glm.Glm5NextForCausalLM, "__init__", init_language_model)
    monkeypatch.setattr(cls, "_mark_language_model", lambda *args: nullcontext())
    monkeypatch.setattr(cls, "_mark_tower_model", lambda *args: nullcontext())
    monkeypatch.setattr(
        glm, "get_pp_group", lambda: SimpleNamespace(is_first_rank=is_first_rank)
    )
    visual = SimpleNamespace(
        dtype=torch.float32,
        device=torch.device("cpu"),
        spatial_merge_size=2,
        patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.zeros(3, 5))),
        blocks=[SimpleNamespace(attn=SimpleNamespace(head_dim=4))],
        rotary_pos_emb=SimpleNamespace(rotary_dim=4, base=100.0),
    )
    monkeypatch.setattr(
        glm,
        "Glm5NextVisionTransformer",
        lambda *args, **kw: built.append(kw) or visual,
    )
    monkeypatch.setattr(
        glm.MULTIMODAL_REGISTRY,
        "create_processor",
        lambda model_config: SimpleNamespace(
            info=SimpleNamespace(get_max_frame_tokens=max_tokens.__getitem__)
        ),
    )
    mm_config = SimpleNamespace(get_limit_per_prompt=limits.get)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            multimodal_config=mm_config,
            get_multimodal_config=lambda: mm_config,
            hf_config=SimpleNamespace(
                text_config=SimpleNamespace(),
                vision_config=SimpleNamespace(rms_norm_eps=1e-5, spatial_merge_size=2),
                image_token_id=1,
            ),
        ),
        additional_config=RBLNConfig(
            encoder_token_budgets=budgets, prefill_chunk_size=prefill_chunk_size
        ),
    )
    model = cls(vllm_config=config)
    model.vllm_config_for_test = config
    return model


@pytest.mark.parametrize("is_first_rank", [False, True])
@pytest.mark.parametrize(
    "limits,budgets,expected",
    [
        ({"image": 1, "video": 0}, [], [4]),
        ({"image": 0, "video": 1}, [], [16]),
        ({"image": 1, "video": 1}, [], [4, 16]),
        ({"image": 0, "video": 0}, [], []),
        ({"image": 1, "video": 1}, [16, 4, 8, 32], [4, 8, 16, 32]),
    ],
)
def test_encoder_budgets_follow_the_served_modalities(
    monkeypatch, is_first_rank, limits, budgets, expected
):
    model = _build_with_token_budgets(monkeypatch, budgets, limits, is_first_rank)

    assert model.get_rbln_encoder_token_budgets(model.vllm_config_for_test) == expected
    if is_first_rank and expected:
        assert model._rotary_table is not None
        assert not isinstance(model.visual, PPMissingLayer)
    else:
        assert isinstance(model.visual, PPMissingLayer)


@pytest.mark.parametrize(
    ("prefill_chunk_size", "image_tokens", "max_tokens", "expected"),
    [
        # 128, 256 and 512 output tokens, then the processor's largest frame.
        (128, 16384, 16384, [128, 256, 512, 16384]),
        # A longer prefill chunk extends the budgets to its own length.
        (1024, 16384, 16384, [128, 256, 512, 1024, 16384]),
        ([512, 1536], 16384, 16384, [128, 256, 512, 1024, 1536, 16384]),
        # Only the budgets below the largest frame are kept.
        (512, 256, 256, [128, 256]),
        (512, 64, 64, [64]),
        # The image bound is a budget of its own below the video bound.
        (512, 8000, 30000, [128, 256, 512, 8000, 30000]),
        (512, 4, 16384, [4, 128, 256, 512, 16384]),
    ],
)
def test_unset_token_budgets_reach_the_prefill_chunk_and_the_largest_frame(
    monkeypatch, prefill_chunk_size, image_tokens, max_tokens, expected
):
    model = _build_with_token_budgets(
        monkeypatch,
        [],
        {"image": 1, "video": 1},
        max_tokens={"image": image_tokens, "video": max_tokens},
        prefill_chunk_size=prefill_chunk_size,
    )

    assert model.get_rbln_encoder_token_budgets(model.vllm_config_for_test) == expected


@pytest.mark.parametrize("modality,limit", [("image", 4), ("video", 16)])
def test_encoder_budgets_must_cover_the_processor_bound(monkeypatch, modality, limit):
    limits = {"image": int(modality == "image"), "video": int(modality == "video")}
    with pytest.raises(ValueError, match=f"must reach {limit} output tokens"):
        _build_with_token_budgets(monkeypatch, [limit - 1], limits)


def test_the_vision_tower_takes_its_trained_eps(monkeypatch):
    built: list[dict] = []
    model = _build_with_token_budgets(
        monkeypatch, [], {"image": 1, "video": 0}, built=built
    )

    # The checkpoint says 1e-5; the tower, post-layernorm included, was
    # trained with 1e-6.
    assert [kw["norm_eps"] for kw in built] == [1e-6]
    hf_config = model.vllm_config_for_test.model_config.hf_config
    assert hf_config.vision_config.rms_norm_eps == 1e-6


def test_vision_encoder_builds_its_inputs_from_upstream_rope():
    import vllm_rbln.models.glm5_next.model as glm

    visual = SimpleNamespace(
        dtype=torch.float32,
        device=torch.device("cpu"),
        spatial_merge_size=2,
        patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.zeros(3, 5))),
        rotary_pos_emb=SimpleNamespace(rotary_dim=4, base=100.0),
        blocks=[SimpleNamespace(attn=SimpleNamespace(head_dim=8))],
    )
    pixels = torch.arange(40, dtype=torch.float32).view(8, 5)

    model = _bare(glm.Glm5NextForConditionalGeneration)
    model.visual = visual
    model._rotary_table = glm._rotary_table(visual)
    ((frame, cos, sin, key_bias),) = model.prepare_rbln_encoder_replay_buffers(
        {"pixel_values": pixels, "image_grid_thw": torch.tensor([[1, 2, 4]])}
    )

    torch.testing.assert_close(frame, pixels)
    inv_freq = 1.0 / 100.0 ** (torch.tensor([0.0, 2.0]) / 4)
    # (h, w) of each row: the 2 x 4 grid a 2 x 2 block at a time.
    rows = torch.tensor(
        [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]],
        dtype=torch.float32,
    )
    angles = torch.cat(
        [torch.outer(rows[:, 0], inv_freq), torch.outer(rows[:, 1], inv_freq)] * 2,
        dim=-1,
    )
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())
    assert not key_bias.any()
    # Past a frame's rows a bucket pads to identity RoPE and masked keys.
    specs = {spec.name: spec for spec in model.get_rbln_encoder_input_specs(4)}
    assert specs["pixel_values"].shape == (16, 5)
    assert (specs["cos"].pad, specs["sin"].pad) == (1.0, 0.0)
    assert specs["key_bias"].pad < -1e4 and not specs["key_bias"].allow_prefix_copy


def _glm5_layers(monkeypatch):
    """A KDA layer and a DSA indexer built on a small config; returns it."""
    import vllm.distributed.parallel_state as parallel_state
    from vllm.config import set_current_vllm_config

    import vllm_rbln.models.glm5_next.model as glm
    from tests.vllm.vllm_config import make_vllm_config

    config = make_vllm_config(block_size=128)
    text = config.model_config.hf_text_config
    text.linear_num_heads = 4
    text.linear_head_dim = 128
    text.linear_lower_bound = -5.0
    text.linear_conv_kernel_dim = 4
    text.kv_lora_rank = 512
    text.index_kpool = glm.RBLNGlm5NextIndexerBackend.compress_ratio
    text.index_n_heads = 2
    text.index_head_dim = 32
    text.index_topk = 4 * text.index_kpool
    text.q_lora_rank = 64
    config.model_config.dtype = torch.bfloat16
    config.cache_config.cache_dtype = "fp8"
    config.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    with set_current_vllm_config(config):
        glm.RBLNGlm5NextKDA(text, "model.layers.0.self_attn")
        glm.RBLNGlm5NextIndexer(text, "model.layers.1.self_attn.indexer")
    return config


def test_kda_states_carry_their_boundary_over_a_transfer(monkeypatch):
    from vllm_rbln.v1.kv_cache import RBLNMambaSpec

    config = _glm5_layers(monkeypatch)
    config.cache_config.mamba_block_size = config.cache_config.block_size
    context = config.compilation_config.static_forward_context
    specs = [
        context[f"model.layers.0.self_attn.attn.{j}"].get_kv_cache_spec(config)
        for j in (0, 1, 5, 6)
    ]
    assert all(type(spec) is RBLNMambaSpec for spec in specs)


def test_aux_cache_flags_and_an_unallocated_draft(monkeypatch):
    from vllm_rbln.forward_context import set_forward_context

    config = _glm5_layers(monkeypatch)
    context = config.compilation_config.static_forward_context
    flags = {
        name: (spec.prefix_cacheable, spec.verify_only)
        for name, module in context.items()
        if hasattr(module, "get_aux_cache_spec")
        for spec in (module.get_aux_cache_spec(config),)
    }
    assert flags == {
        # KDA conv ring and verify-only drafts.
        "model.layers.0.self_attn.attn.2": (True, False),
        "model.layers.0.self_attn.attn.3": (False, True),
        "model.layers.0.self_attn.attn.4": (False, True),
        # DSA indexer: the key scales, then the tail ring.
        "model.layers.1.self_attn.attn.2": (True, False),
        "model.layers.1.self_attn.attn.3": (False, False),
    }
    draft = context["model.layers.0.self_attn.attn.3"]
    metadata = SimpleNamespace(kv_cache_positions={draft.owner: 0})
    with (
        set_forward_context({draft.owner: metadata}, config),
        pytest.raises(KeyError, match=draft.prefix),
    ):
        draft.inputs()


@pytest.mark.parametrize("video_first", [False, True])
def test_video_frames_reuse_image_buckets_without_cross_frame_attention(
    monkeypatch, video_first
):
    import vllm_rbln.models.glm5_next.model as glm
    from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

    model = _bare(glm.Glm5NextForConditionalGeneration)
    model.visual = SimpleNamespace(
        dtype=torch.float32,
        device=torch.device("cpu"),
        spatial_merge_size=1,
        patch_embed=SimpleNamespace(proj=SimpleNamespace(weight=torch.zeros(4, 4))),
        rotary_pos_emb=SimpleNamespace(rotary_dim=2, base=100.0),
        blocks=[SimpleNamespace(attn=SimpleNamespace(head_dim=4))],
    )
    model._rotary_table = glm._rotary_table(model.visual)
    model.mm_embeds_dtype = torch.float32
    monkeypatch.setattr(
        glm, "_RBLNGlm5NextVisionEncoder", lambda *args: torch.nn.Linear(1, 1)
    )
    calls = []

    def encoder(pixels, cos, sin, bias):
        calls.append(pixels.shape[0])
        weights = (pixels @ pixels.T + bias).softmax(-1)
        return (weights @ pixels).squeeze(0)

    manager = RBLNEncoderGraphManager(model, [4, 8], torch.device("cpu"))
    manager.compile(lambda module: encoder)
    image = torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10
    video = torch.arange(40, dtype=torch.float32).reshape(10, 4) / 10
    image_inputs = dict(pixel_values=image, image_grid_thw=torch.tensor([[1, 1, 2]]))
    video_inputs = dict(
        pixel_values_videos=video, video_grid_thw=torch.tensor([[2, 1, 5]])
    )
    runs = [video_inputs, image_inputs] if video_first else [image_inputs, video_inputs]

    outputs = [out for inputs in runs for out in manager.execute(inputs)]

    def reference(pixels):
        return (pixels @ pixels.T).softmax(-1) @ pixels

    expected = [reference(image), torch.cat([reference(p) for p in video.split(5)])]
    if video_first:
        expected.reverse()
    assert calls == ([8, 8, 4] if video_first else [4, 8, 8])
    for actual, wanted in zip(outputs, expected, strict=True):
        torch.testing.assert_close(actual, wanted)


@pytest.mark.parametrize(
    "kwargs,limits",
    [
        ({}, (8000, 30000)),
        ({"max_image_tokens": 64}, (64, 64)),
        (
            {
                "images_kwargs": {"max_image_tokens": 64},
                "videos_kwargs": {"max_image_tokens": 128},
            },
            (64, 128),
        ),
    ],
)
def test_processor_keeps_checkpoint_limits_and_resolves_modality_overrides(
    kwargs, limits
):
    from PIL import Image
    from transformers.models.glm5_next.image_processing_glm5_next import (
        Glm5NextImageProcessor,
    )
    from transformers.models.glm5_next.video_processing_glm5_next import (
        Glm5NextVideoProcessor,
    )
    from vllm.config import MultiModalConfig
    from vllm.multimodal.processing import InputProcessingContext

    from vllm_rbln.models.glm5_next.model import (
        RBLNGlm5NextProcessingInfo as Glm5NextProcessingInfo,
    )

    processor = SimpleNamespace(
        image_processor=Glm5NextImageProcessor(max_image_tokens=8000),
        video_processor=Glm5NextVideoProcessor(max_image_tokens=30000),
    )
    mm_config = MultiModalConfig(mm_processor_kwargs=kwargs)
    ctx = InputProcessingContext(
        SimpleNamespace(get_multimodal_config=lambda: mm_config), tokenizer=None
    )
    info = Glm5NextProcessingInfo(ctx)
    info.get_hf_processor = lambda **kwargs: processor

    assert info.get_hf_processor() is processor
    assert processor.image_processor.max_image_tokens == 8000
    assert processor.video_processor.max_image_tokens == 30000
    assert info.get_max_image_tokens() == limits[0]
    for modality, limit in zip(("image", "video"), limits, strict=True):
        assert info.get_max_frame_tokens(modality) == limit
        proc = getattr(processor, f"{modality}_processor")
        pixels = getattr(info, f"_get_{modality}_max_pixels")()
        assert pixels == limit * proc.temporal_patch_size * (proc.patch_size * 2) ** 2
        if modality == "image":
            data = Image.new("RGB", (517, 317))
            call_kwargs = {}
        else:
            data = torch.zeros(4, 3, 317, 517, dtype=torch.uint8)
            call_kwargs = {"do_sample_frames": False}
        outputs = proc(data, **call_kwargs, max_image_tokens=limit, return_tensors="pt")
        _, h, w = outputs[f"{modality}_grid_thw"][0].tolist()
        assert h * w // 4 <= limit


@pytest.mark.parametrize("modality", ["image", "video"])
@pytest.mark.parametrize("width", [4, 8])
def test_request_frame_size_cannot_exceed_startup_bound(monkeypatch, modality, width):
    from transformers import BatchFeature

    import vllm_rbln.models.glm5_next.model as glm

    pixels = "pixel_values" if modality == "image" else "pixel_values_videos"
    frames = 1 if modality == "image" else 10
    outputs = BatchFeature(
        {
            pixels: torch.zeros(frames * 4 * width, 3),
            f"{modality}_grid_thw": torch.tensor([[frames, 4, width]]),
        }
    )
    monkeypatch.setattr(
        glm.Glm5NextMultiModalProcessor,
        "_apply_hf_processor_main",
        lambda *args: outputs,
    )
    processor = glm._RBLNGlm5NextMultiModalProcessor.__new__(
        glm._RBLNGlm5NextMultiModalProcessor
    )
    processor.info = SimpleNamespace(
        get_image_processor=lambda: SimpleNamespace(merge_size=2),
        get_max_frame_tokens=lambda modality: 4,
    )
    if width > 4:
        with pytest.raises(
            ValueError,
            match="8 encoder output tokens per temporal group, more than the 4",
        ):
            processor._apply_hf_processor_main(None, {})
    else:
        assert processor._apply_hf_processor_main(None, {}) is outputs


@pytest.mark.parametrize(
    "sample,frames,indices,kwargs,timestamps",
    [
        (True, 30, list(range(30)), {}, [0, 1, 2]),
        (True, 30, list(range(30)), {"fps": 1.0}, [0, 2]),
        (False, 5, list(range(5)), {}, [0, 0, 0]),
        (False, 5, [0, 0, 1, 1, 2], {}, [0, 0, 0]),
        pytest.param(False, 5, [0, 1], {}, None, id="timestamp-count-mismatch"),
    ],
)
def test_video_placeholders_follow_processed_frames(
    sample, frames, indices, kwargs, timestamps
):
    import numpy as np
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PretrainedConfig, PreTrainedTokenizerFast
    from transformers.models.glm5_next.image_processing_glm5_next import (
        Glm5NextImageProcessor,
    )
    from transformers.models.glm5_next.processing_glm5_next import Glm5NextProcessor
    from transformers.models.glm5_next.video_processing_glm5_next import (
        Glm5NextVideoProcessor,
    )
    from vllm.config import MultiModalConfig
    from vllm.multimodal.cache import MultiModalProcessorOnlyCache
    from vllm.multimodal.processing import InputProcessingContext
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    import vllm_rbln.models.glm5_next.model as glm
    from vllm_rbln.models.glm5_next.model import (
        RBLNGlm5NextProcessingInfo as Glm5NextProcessingInfo,
    )

    tokens = [
        "[UNK]",
        "<|image|>",
        "<|video|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|begin_of_video|>",
        "<|end_of_video|>",
    ]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({s: i for i, s in enumerate(tokens)}, unk_token=tokens[0])
        ),
        unk_token=tokens[0],
        additional_special_tokens=tokens[1:],
    )
    mm_config = MultiModalConfig(mm_processor_kwargs={"max_image_tokens": 128})
    hf_config = PretrainedConfig(
        image_token_id=1,
        video_token_id=2,
        image_start_token_id=3,
        image_end_token_id=4,
        video_start_token_id=5,
        video_end_token_id=6,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    ctx = InputProcessingContext(
        SimpleNamespace(
            model="glm5-video-test",
            hf_config=hf_config,
            dtype=torch.float32,
            multimodal_config=mm_config,
            get_multimodal_config=lambda: mm_config,
        ),
        tokenizer,
    )
    info = Glm5NextProcessingInfo(ctx)
    hf_processor = Glm5NextProcessor(
        Glm5NextImageProcessor(), tokenizer, Glm5NextVideoProcessor()
    )
    info.get_hf_processor = lambda **kwargs: hf_processor
    processor = glm._RBLNGlm5NextMultiModalProcessor(
        info, glm.Glm4vDummyInputsBuilder(info)
    )
    video = np.zeros((frames, 112, 112, 3), dtype=np.uint8)
    metadata = dict(
        total_num_frames=frames,
        fps=10.0,
        duration=frames / 10,
        video_backend="opencv",
        frames_indices=indices,
        do_sample_frames=sample,
    )
    inputs = ProcessorInputs(
        prompt=[5, 2, 6],
        mm_data_items=processor.data_parser.parse_mm_data(
            {"video": [(video, metadata)]}
        ),
        hf_processor_mm_kwargs=kwargs,
        cache=MultiModalProcessorOnlyCache(ctx.model_config),
    )

    if timestamps is None:
        with pytest.raises(ValueError, match="1 timestamps for grid_t=3"):
            processor.apply(inputs, TimingContext(enabled=False))
        return

    for _ in range(2):
        output = processor.apply(inputs, TimingContext(enabled=False))
        item = output["mm_kwargs"]["video"][0]
        grid = item["video_grid_thw"].data
        assert output["prompt_token_ids"].count(1) == int(grid.prod()) // 4
        assert output["prompt_token_ids"].count(3) == int(grid[0])
        assert item["timestamps"].data.tolist() == timestamps
    assert inputs.cache.make_stats().hits == 1


class _Norm:
    """vLLM's RMSNorm as the mHC sublayer norm: a `weight` for the op and the
    plain math for the call."""

    def __init__(self, hidden):
        self.weight = 1.0 + 0.1 * torch.randn(hidden, dtype=torch.bfloat16)

    def __call__(self, x):
        rows = x.float()
        normed = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-5)
        return (normed.to(self.weight.dtype) * self.weight).to(x.dtype)


def _mhc_layer(hidden=64):
    """A decoder layer's mHC around token-local stand-in sublayers; the hc_* ops
    fix n at 4."""
    import vllm_rbln.models.glm5_next.model as glm

    torch.manual_seed(0)
    layer = _bare(glm.RBLNGlm5NextDecoderLayer)
    layer.n, layer.rms_eps, layer.hc_eps = 4, 1e-5, 1e-6
    layer.sinkhorn_iters, layer.post_mult = 20, 2.0
    mix = (2 + layer.n) * layer.n
    for kind in ("attn", "ffn"):
        setattr(layer, f"hc_{kind}_fn", 0.05 * torch.randn(mix, layer.n * hidden))
        setattr(layer, f"hc_{kind}_base", 0.1 * torch.randn(mix))
        setattr(layer, f"hc_{kind}_scale_lanes", 0.5 + torch.rand(mix))
    layer.input_layernorm = _Norm(hidden)
    layer.post_attention_layernorm = _Norm(hidden)
    layer.self_attn = torch.sin
    layer.mlp = torch.tanh
    return layer


def _mhc_kernels(monkeypatch):
    """The three token-cut kernels as the plain mHC ops they lower from,
    recording each call."""
    ops = torch.ops.rbln_custom_ops
    calls = []
    n = 4

    def mix(streams, mix_weight, scale, base, eps):
        calls.append("mix")
        batch, _, tokens, hidden = streams.shape
        flat = streams.transpose(1, 2).reshape(batch, tokens, n * hidden).float()
        flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + eps)
        logits = torch.nn.functional.linear(flat, mix_weight) * scale + base
        return logits.to(streams.dtype)

    def read(streams, logits, eps):
        calls.append("read")
        return ops.hc_stream_reduce(streams, logits[..., :n].contiguous(), eps)

    def write(x, streams, logits, post_mult, iters, eps):
        calls.append("write")
        comb = ops.sinkhorn_normalize(
            logits[..., 2 * n :].contiguous(), iters=iters, eps=eps
        )
        out = ops.hc_residual_add(
            x, streams, logits[..., n : 2 * n].contiguous(), comb, post_mult=post_mult
        )
        return out.to(torch.bfloat16).to(streams.dtype)

    for name, kernel in (("mhc_mix", mix), ("mhc_read", read), ("mhc_write", write)):
        monkeypatch.setattr(ops, name, kernel, raising=False)
    return calls


@pytest.mark.parametrize("prefill", [True, False])
def test_every_step_runs_the_mhc_on_the_cut_kernels(monkeypatch, prefill):
    import vllm_rbln.models.glm5_next.model as glm

    calls = _mhc_kernels(monkeypatch)
    layer = _mhc_layer()
    shape = (1, 4, 8, 64) if prefill else (8, 4, 1, 64)
    monkeypatch.setattr(glm, "is_prefill_step", lambda: prefill)

    layer(torch.randn(shape).to(torch.bfloat16))

    assert calls == ["mix", "read", "write"] * 2


def test_the_model_returns_the_streams_in_the_input_dtype_after_a_cut_prefill(
    monkeypatch,
):
    import vllm_rbln.models.glm5_next.model as glm

    _mhc_kernels(monkeypatch)
    monkeypatch.setattr(glm, "is_prefill_step", lambda: True)
    monkeypatch.setattr(
        glm,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = _bare(glm.RBLNGlm5NextModel)
    model.n = 4
    model.layers = torch.nn.ModuleList([_mhc_layer()])
    model.start_layer, model.end_layer = 0, 1
    model.norm = lambda x: x

    out = model(None, torch.arange(8), None, torch.randn(1, 8, 64).to(torch.bfloat16))

    assert out.dtype == torch.bfloat16


@pytest.mark.parametrize("prefill", [True, False])
@pytest.mark.parametrize("first_rank", [True, False])
def test_every_layer_gets_fp32_streams(monkeypatch, prefill, first_rank):
    from vllm.sequence import IntermediateTensors

    import vllm_rbln.models.glm5_next.model as glm

    _mhc_kernels(monkeypatch)
    monkeypatch.setattr(glm, "is_prefill_step", lambda: prefill)
    monkeypatch.setattr(
        glm,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=first_rank, is_last_rank=False),
    )
    model = _bare(glm.RBLNGlm5NextModel)
    model.n = 4
    model.layers = torch.nn.ModuleList([_mhc_layer(), _mhc_layer()])
    model.start_layer, model.end_layer = 0, 2
    seen = []
    for layer in model.layers:
        layer.register_forward_pre_hook(lambda m, a: seen.append(a[0].dtype))
    tokens = 8 if prefill else 1
    embeds = torch.randn(1, tokens, 64).to(torch.bfloat16)
    intermediate = IntermediateTensors(
        {"streams": torch.randn(1, tokens, 4 * 64).to(torch.bfloat16)}
    )

    out = model(None, torch.arange(tokens), intermediate, embeds)

    assert seen == [torch.float32, torch.float32]
    assert out["streams"].dtype == torch.bfloat16
    assert out["streams"].shape == (1, tokens, 4 * 64)


@pytest.mark.parametrize("prefill", [False, True])
def test_only_decode_reads_the_final_norm_on_the_op(monkeypatch, prefill):
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    import vllm_rbln.models.glm5_next.model as glm
    from tests.vllm.vllm_config import make_vllm_config

    torch.manual_seed(0)
    reads = []

    def residual_read(x, weight, eps):
        reads.append(tuple(x.shape))
        rows = x.float()
        normed = rows * torch.rsqrt(rows.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * weight.float()).to(x.dtype)

    monkeypatch.setattr(glm, "is_prefill_step", lambda: prefill)
    monkeypatch.setattr(
        glm,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(
        torch.ops.rbln_custom_ops, "residual_read", residual_read, raising=False
    )
    model = _bare(glm.RBLNGlm5NextModel)
    model.n, model.layers, model.start_layer, model.end_layer = 4, [], 0, 0
    with set_current_vllm_config(make_vllm_config()):
        model.norm = RMSNorm(64, eps=1e-6)
    model.norm.weight.data = 1.0 + 0.1 * torch.randn(64)
    embeds = torch.randn(8, 1, 64)

    out = model.forward(None, torch.zeros(8, 1), inputs_embeds=embeds)

    assert reads == ([] if prefill else [(8, 1, 64)])
    torch.testing.assert_close(out, model.norm(embeds))


@pytest.mark.parametrize(
    "pp, pool_start, same_phase_layers", [(4, 11, (12, 16)), (8, 10, (10, 14))]
)
@pytest.mark.parametrize("shards", [1, 2, 4])
@pytest.mark.parametrize("mtp", [False, True])
def test_short_pp_stages_align_kda_groups_and_cache_pools(
    monkeypatch, pp, pool_start, same_phase_layers, shards, mtp
):
    from vllm.distributed.utils import get_pp_indices
    from vllm.v1.core.kv_cache_planning import _project_kv_cache_groups_to_worker
    from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

    from vllm_rbln import envs
    from vllm_rbln.models.glm5_next.model import Glm5NextForConditionalGeneration
    from vllm_rbln.v1.core.kv_cache_config_builder import RBLNKVCacheConfigBuilder
    from vllm_rbln.v1.worker.utils import kv_cache_extents

    monkeypatch.setattr(envs, "VLLM_RBLN_NUM_HIDDEN_LAYERS", 0)
    layer_types = ["dsa" if i % 4 == 3 else "kda" for i in range(45)]
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="glm5_next_text", layer_types=layer_types
            ),
            get_total_num_hidden_layers=lambda: 45,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=128, prefix_cache_retention_interval=None
        ),
    )
    specs = {}
    for layer in range(45 + int(mtp)):
        prefix = f"model.layers.{layer}.self_attn.attn."
        if layer % 4 == 3 or layer == 45:
            for slot, head_size, tokens_per_state in ((0, 512, 1), (1, 128, 4)):
                specs[prefix + str(slot)] = MLAAttentionSpec(
                    block_size=1024,
                    num_kv_heads=1,
                    head_size=head_size,
                    dtype=torch.uint8,
                    tokens_per_state=tokens_per_state,
                )
        else:
            for shard in range(shards):
                specs[prefix + str(shard)] = MambaSpec(
                    block_size=16384,
                    shapes=((1024, 512),),
                    dtypes=(torch.uint8,),
                )

    groups = Glm5NextForConditionalGeneration.get_kv_cache_groups(config, specs)
    group_ids = {
        name: i for i, group in enumerate(groups) for name in group.layer_names
    }
    assert sorted(name for group in groups for name in group.layer_names) == sorted(
        specs
    )
    for shard in range(shards):
        first = f"model.layers.{same_phase_layers[0]}.self_attn.attn.{shard}"
        second = f"model.layers.{same_phase_layers[1]}.self_attn.attn.{shard}"
        assert group_ids[first] == group_ids[second]

    for rank in range(pp):
        start, end = get_pp_indices(45, rank, pp)
        if rank == pp - 1:
            end += int(mtp)
        worker = {n: s for n, s in specs.items() if start <= int(n.split(".")[2]) < end}
        projected = _project_kv_cache_groups_to_worker(groups, worker)
        capacity = sum(
            isinstance(spec, MLAAttentionSpec) and spec.tokens_per_state == 1
            for spec in worker.values()
        )
        assert all(
            len(group.layer_names) <= capacity
            for group in projected
            if isinstance(group.kv_cache_spec, MambaSpec)
        )
        cache = RBLNKVCacheConfigBuilder().get_kv_cache_config_from_groups(
            config, projected, 128
        )
        extents = kv_cache_extents(cache)
        assert set(extents) == set(worker)
        if start <= pool_start < end:
            extent = extents[f"model.layers.{pool_start}.self_attn.attn.0"]
            for layer in range(pool_start, pool_start + 4):
                for shard in range(1 if layer % 4 == 3 else shards):
                    assert (
                        extents[f"model.layers.{layer}.self_attn.attn.{shard}"]
                        == extent
                    )


@pytest.mark.parametrize(
    "layers, pp, shards",
    [(4, 1, 1), (45, 1, 1), (45, 1, 2), (45, 1, 4), (45, 4, 2), (45, 8, 1)],
)
@pytest.mark.parametrize("with_transfer", [False, True])
@pytest.mark.parametrize("mtp", [False, True])
def test_kda_planes_use_independent_block_tables_in_the_mla_pool(
    monkeypatch, layers, pp, shards, with_transfer, mtp
):
    from vllm.distributed.utils import get_pp_indices
    from vllm.v1.core.kv_cache_planning import _project_kv_cache_groups_to_worker
    from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

    from vllm_rbln import envs
    from vllm_rbln.models.glm5_next.model import Glm5NextForConditionalGeneration
    from vllm_rbln.v1.core.kv_cache_config_builder import RBLNKVCacheConfigBuilder
    from vllm_rbln.v1.worker.utils import kv_cache_extents

    monkeypatch.setattr(envs, "VLLM_RBLN_NUM_HIDDEN_LAYERS", 0)
    layer_types = ["dsa" if i % 4 == 3 else "kda" for i in range(layers)]
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="glm5_next_text", layer_types=layer_types
            ),
            get_total_num_hidden_layers=lambda: layers,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=object() if with_transfer else None,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=128, prefix_cache_retention_interval=None
        ),
    )
    specs = {}
    pairs = {}
    for layer in range(layers + int(mtp)):
        prefix = f"model.layers.{layer}.self_attn.attn."
        if layer % 4 == 3 or layer == layers:
            for slot, head_size, tokens_per_state in ((0, 512, 1), (1, 128, 4)):
                specs[prefix + str(slot)] = MLAAttentionSpec(
                    block_size=1024,
                    num_kv_heads=1,
                    head_size=head_size,
                    dtype=torch.uint8,
                    tokens_per_state=tokens_per_state,
                )
            continue
        state = MambaSpec(
            block_size=16384, shapes=((1024, 512),), dtypes=(torch.uint8,)
        )
        for shard in range(shards):
            specs[prefix + str(shard)] = state
        for shard in range(shards):
            high, low = prefix + str(shard), prefix + str(2 * shards + 1 + shard)
            specs[low] = state
            pairs[high] = low

    # PP workers may contribute specs in a different registration order.
    low_names = set(pairs.values())
    reordered = dict(sorted(specs.items(), key=lambda item: item[0] in low_names))
    groups = Glm5NextForConditionalGeneration.get_kv_cache_groups(config, specs)
    reordered_groups = Glm5NextForConditionalGeneration.get_kv_cache_groups(
        config, reordered
    )
    assert [g.layer_names for g in groups] == [g.layer_names for g in reordered_groups]
    group_of = {n: i for i, group in enumerate(groups) for n in group.layer_names}
    for high, low in pairs.items():
        assert group_of[high] != group_of[low]
    if (layers, pp, shards) == (45, 1, 1):
        for phase in range(3):
            for slot in (0, 3):
                names = [
                    f"model.layers.{layer}.self_attn.attn.{slot}"
                    for layer in range(8 + phase, 44, 4)
                ]
                assert len({group_of[name] for name in names}) == 1
        if not mtp:
            assert (
                group_of["model.layers.0.self_attn.attn.3"]
                == group_of["model.layers.44.self_attn.attn.0"]
            )
    for rank in range(pp):
        start, end = get_pp_indices(layers, rank, pp)
        if rank == pp - 1:
            end += int(mtp)
        local = {n: s for n, s in specs.items() if start <= int(n.split(".")[2]) < end}
        projected = _project_kv_cache_groups_to_worker(groups, local)
        extents = kv_cache_extents(
            RBLNKVCacheConfigBuilder().get_kv_cache_config_from_groups(
                config, projected, 128
            )
        )
        mla = {
            extents[n]
            for n, s in local.items()
            if type(s) is MLAAttentionSpec and s.tokens_per_state == 1
        }
        for high, low in pairs.items():
            if high in local:
                assert {extents[high], extents[low]} <= mla
        if (layers, pp, mtp) == (45, 1, False):
            # Residual overflow leaves the front, so the trailing four-layer
            # periods keep pools no other layer uses.
            for first in range(44 - 4 * {1: 9, 2: 7, 4: 3}[shards], 44, 4):
                period = {n for n in specs if first <= int(n.split(".")[2]) < first + 4}
                assert {extents[n] for n in period}.isdisjoint(
                    extents[n] for n in specs.keys() - period
                ), first


def test_nvfp4_dispatch_preserves_checkpoint_exclusions(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.model_executor.model_loader.utils import configure_quant_config

    from vllm_rbln.model_executor.layers.quantization.nvfp4 import (
        RBLNModelOptNvFp4FusedMoE,
        RBLNModelOptNvFp4LinearMethod,
    )
    from vllm_rbln.models.glm5_next.model import Glm5NextForConditionalGeneration
    from vllm_rbln.patches import apply_registrations, quantization

    apply_registrations()

    config = get_quantization_config("modelopt_fp4").from_config(
        {
            "quant_algo": "NVFP4",
            "ignore": [
                "model.language_model.layers.3.mlp.gate",
                "model.language_model.layers.3.mlp.shared_experts*",
                "model.language_model.layers.3.self_attn*",
            ],
        }
    )
    configure_quant_config(config, Glm5NextForConditionalGeneration)
    monkeypatch.setattr(
        quantization, "current_platform", SimpleNamespace(is_cr13=lambda: True)
    )
    layer = ReplicatedLinear.__new__(ReplicatedLinear)
    assert isinstance(
        config.get_quant_method(layer, "model.layers.0.mlp.down_proj"),
        RBLNModelOptNvFp4LinearMethod,
    )
    experts = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(experts)
    experts.moe_config = SimpleNamespace()
    assert isinstance(
        config.get_quant_method(experts, "model.layers.3.mlp.experts"),
        RBLNModelOptNvFp4FusedMoE,
    )
    for name in ("mlp.gate", "mlp.shared_experts.gate_up_proj", "self_attn.q_b_proj"):
        assert isinstance(
            config.get_quant_method(layer, f"model.layers.3.{name}"),
            UnquantizedLinearMethod,
        )


@pytest.mark.parametrize("limit", [None, 2.0])
def test_the_moe_block_scales_the_routed_experts_and_adds_the_clamped_shared(limit):
    import vllm_rbln.models.glm5_next.model as glm

    routed = []
    hidden = torch.linspace(-4, 4, 24).view(2, 3, 4)

    def experts(hidden_states, router):
        routed.append(router(hidden_states))
        return hidden_states.clone()

    shared = _bare(glm.RBLNGlm5NextMLP)
    shared.gate_up_proj = lambda x: (torch.cat([x, x], dim=-1), None)
    shared.down_proj = lambda x: (x, None)
    shared.swiglu_limit = limit
    moe = _bare(glm.RBLNGlm5NextMoE)
    moe.tp_size = 1
    moe.routed_scaling_factor = 2.5
    moe.gate = lambda x: (x.dtype, None)
    moe.experts = experts
    moe.shared_experts = shared

    out = moe(hidden)

    gate = up = hidden
    if limit is not None:
        gate, up = hidden.clamp(max=limit), hidden.clamp(min=-limit, max=limit)
    assert routed == [torch.float32]
    torch.testing.assert_close(out, hidden * 2.5 + torch.nn.functional.silu(gate) * up)


def test_a_glm5_next_mtp_draft_counts_its_mtp_layers(monkeypatch):
    # Upstream renames a GLM-5.3 target's config for its MTP draft and keeps the
    # target's num_hidden_layers there; the base convertor would report that.
    from transformers import Glm5NextConfig
    from vllm.config import SpeculativeConfig
    from vllm.transformers_utils.config import get_hf_text_config
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
        ModelArchConfigConvertorBase,
    )

    from vllm_rbln.patches.models import register_glm5_next_mtp_convertor

    monkeypatch.delitem(MODEL_ARCH_CONFIG_CONVERTORS, "glm5_next_mtp", raising=False)
    config = Glm5NextConfig(
        architectures=["Glm5NextForCausalLM"],
        text_config={"num_hidden_layers": 45, "num_nextn_predict_layers": 2},
    )
    draft = SpeculativeConfig.hf_config_override(config)

    register_glm5_next_mtp_convertor()

    # The lookup ModelConfig.get_model_arch_config makes.
    convertor_cls = MODEL_ARCH_CONFIG_CONVERTORS.get(
        draft.model_type, ModelArchConfigConvertorBase
    )
    convertor = convertor_cls(draft, get_hf_text_config(draft))
    assert convertor.get_num_hidden_layers() == 2
