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

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import BatchFeature
from vllm.config import MultiModalConfig
from vllm.multimodal.processing import ProcessorInputs
from vllm.multimodal.processing.context import (
    InputProcessingContext,
    TimingContext,
)
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_rbln.config import RBLNConfig
from vllm_rbln.model_executor.layers.quantization import inkling2 as quant
from vllm_rbln.model_executor.layers.quantization.inkling2 import (
    RBLNInkling2QuantConfig,
)
from vllm_rbln.model_executor.models import inkling2
from vllm_rbln.model_executor.models.inkling2 import (
    RBLNInkling2Attention,
    RBLNInkling2ForConditionalGeneration,
    RBLNInkling2MoE,
    RBLNInkling2MultiModalProcessor,
    RBLNInkling2ProcessingInfo,
    RBLNInkling2VisionEncoder,
)
from vllm_rbln.patches.inkling2.processing import (
    IMAGE_MARKER_ID,
    IMAGE_PAD_ID,
    Inkling2DummyInputsBuilder,
    Inkling2MultiModalProcessor,
)

EXPERTS, HIDDEN, INTER = 2, 64, 64


def _moe(mxfp8: bool) -> RBLNInkling2MoE:
    config = SimpleNamespace(
        n_shared_experts=0,
        n_routed_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        num_experts_per_tok=1,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
    )
    with set_default_torch_dtype(torch.bfloat16):
        return RBLNInkling2MoE(config, mxfp8)


def test_mxfp8_rows_deinterleave_and_stay_quantized():
    moe = _moe(mxfp8=True)
    rows = torch.arange(2 * INTER)
    # Row ids as raw bytes: fp8 cannot hold them as values.
    weight_rows = rows[None, :, None].expand_as(moe.w13_weight).to(torch.uint8)
    moe.w13_weight.data = weight_rows.view(torch.float8_e4m3fn)
    scale_rows = rows[None, :, None].expand_as(moe.w13_weight_scale)
    moe.w13_weight_scale.data = scale_rows.to(torch.uint8)

    moe.process_weights_after_loading()

    order = torch.cat([rows[0::2], rows[1::2]])
    assert moe.w13_weight.dtype == torch.float8_e4m3fn
    assert torch.equal(moe.w13_weight[0, :, 0].view(torch.uint8).long(), order)
    assert moe.w13_weight_scale.dtype == torch.uint8
    assert torch.equal(moe.w13_weight_scale[0, :, 0].long(), order)


def test_mxfp8_experts_reach_custom_moe_with_their_e8m0_scales():
    moe = _moe(mxfp8=True)
    moe.gate_weight.data.normal_()
    moe.gate_bias.data.zero_()
    tokens = torch.randn(4, HIDDEN, dtype=torch.bfloat16)
    with patch.object(torch.ops.rbln_custom_ops, "custom_moe") as custom_moe:
        custom_moe.return_value = torch.zeros_like(tokens)
        moe(tokens)
    args, kwargs = custom_moe.call_args
    assert {arg.dtype for arg in args[1:4]} == {torch.float8_e4m3fn}
    for name in ("gate_proj_scale", "up_proj_scale", "down_proj_scale"):
        assert kwargs[name].dtype == torch.uint8
    assert kwargs["group_size"] == 32
    assert "weight_dtype" not in kwargs
    assert not any(name.endswith("_scale_2") for name in kwargs)


def test_nvfp4_rows_deinterleave_and_amax_becomes_the_second_scale():
    moe = _moe(mxfp8=False)
    generator = torch.Generator().manual_seed(0)
    rows = torch.arange(2 * INTER)
    moe.w13_weight.data = rows[None, :, None].expand_as(moe.w13_weight).to(torch.uint8)
    # Row ids as raw bytes: fp8 cannot hold them as values.
    scale_rows = rows[None, :, None].expand_as(moe.w13_weight_scale)
    moe.w13_weight_scale.data = scale_rows.to(torch.uint8).view(torch.float8_e4m3fn)
    amax = {}
    for name in ("w13", "w2"):
        getattr(moe, f"{name}_weight_amax").data = torch.rand(
            EXPERTS, generator=generator
        )
        getattr(moe, f"{name}_weight_outer_scale_denominator").data.fill_(4.0)
        amax[name] = getattr(moe, f"{name}_weight_amax").data.clone()

    moe.process_weights_after_loading()

    order = torch.cat([rows[0::2], rows[1::2]])
    assert torch.equal(moe.w13_weight[0, :, 0].long(), order)
    assert torch.equal(moe.w13_weight_scale[0, :, 0].view(torch.uint8).long(), order)
    for name in ("w13", "w2"):
        assert torch.equal(getattr(moe, f"{name}_weight_amax"), amax[name] / 4.0)


def test_quant_config_reads_the_mxfp8_layers_from_hf_quant_config():
    mxfp8 = "model.llm.layers.20.mlp.experts.w13_weight"
    file = {
        "model": {
            "parameter_groups": [
                {"compute_dtype": "bfloat16", "tensors": ["model.llm.embed"]},
                {"compute_dtype": "mxfp8", "tensors": [mxfp8]},
                {
                    "compute_dtype": "nvfp4",
                    "tensors": ["model.llm.layers.3.mlp.experts.w13_weight"],
                },
            ]
        }
    }
    # vLLM before 0.35 hands over config.json's ModelOpt stub instead.
    config = RBLNInkling2QuantConfig({"quant_method": "modelopt"})
    with patch.object(quant, "get_hf_file_to_dict", return_value=file) as read:
        config.maybe_update_config("thinkingmachines/Inkling-2-Mini")
    read.assert_called_once()
    assert config.is_mxfp8_layer(20)
    assert not config.is_mxfp8_layer(3)

    loop = SimpleNamespace(architectures=["Inkling2LoopForConditionalGeneration"])
    other = SimpleNamespace(architectures=["InklingForCausalLM"])
    assert RBLNInkling2QuantConfig.override_quantization_method({}, None, loop)
    assert RBLNInkling2QuantConfig.override_quantization_method({}, None, other) is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"world_size_across_dp": 2}, "one device"),
        ({"cache_dtype": "fp8_e5m2"}, "unit-scale fp8 e4m3"),
        ({"speculative_config": SimpleNamespace(method="ngram")}, "speculative"),
        ({"loop_share_cache": True}, "one KV cache per pass"),
    ],
)
def test_unsupported_serving_configs_are_refused(change, match):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                loop_config={"gate_rank": 64},
                loop_share_cache=change.get("loop_share_cache", False),
            )
        ),
        parallel_config=SimpleNamespace(
            world_size_across_dp=change.get("world_size_across_dp", 1)
        ),
        cache_config=SimpleNamespace(
            cache_dtype=change.get("cache_dtype", "auto"),
            enable_prefix_caching=change.get("enable_prefix_caching", False),
        ),
        speculative_config=change.get("speculative_config"),
    )
    with pytest.raises(NotImplementedError, match=match):
        RBLNInkling2ForConditionalGeneration(vllm_config=vllm_config)


@pytest.mark.parametrize(
    ("kv_cache_dtype", "container", "cache_dtype"),
    [("auto", torch.bfloat16, None), ("fp8", torch.uint8, torch.float8_e4m3fn)],
)
@pytest.mark.parametrize("is_local", [True, False])
def test_kv_cache_dtype_reaches_the_attention_kernel(
    monkeypatch, kv_cache_dtype, container, cache_dtype, is_local
):
    import vllm.distributed.parallel_state as parallel_state
    from vllm.config import set_current_vllm_config

    from tests.vllm.vllm_config import make_vllm_config

    batch, tokens, heads, kv_heads, dim = 1, 4, 4, 2, 64
    config = SimpleNamespace(
        hidden_size=128,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=dim,
        swa_num_attention_heads=heads,
        swa_num_key_value_heads=kv_heads,
        swa_head_dim=dim,
        sconv_kernel_size=4,
        sliding_window_size=64,
        rel_extent=128,
        d_rel=16,
        qk_l2_clip_threshold=1.0,
        rel_l2_clip_threshold=1.0,
        rms_norm_eps=1e-6,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=128,
    )
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    vllm_config = make_vllm_config(block_size=128, kv_cache_dtype=kv_cache_dtype)
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16):
        attn = RBLNInkling2Attention(config, 0, is_local, ["owner"], "attn")
    for param in attn.parameters():
        param.data.normal_()
    cache = attn.kv_caches[0]
    assert cache.get_kv_cache_spec(vllm_config).dtype == container

    x = torch.randn(batch, tokens, config.hidden_size, dtype=torch.bfloat16)
    kv = torch.randn(batch, tokens, kv_heads * dim, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        block_tables=torch.zeros(batch, 1, dtype=torch.int32),
        seq_lens=torch.zeros(batch, 1, dtype=torch.int32),
        is_prompt_sorted=False,
    )
    kernel = "sliding_window_attention_v1" if is_local else "gqa"
    with (
        patch.object(attn, "_short_convs", return_value=(kv, kv)),
        patch.object(cache, "inputs", return_value=(torch.empty(0), metadata)),
        patch.object(torch.ops.rbln_custom_ops, kernel) as op,
    ):
        op.return_value = torch.zeros(batch, kv_heads, heads // kv_heads, tokens, dim)
        attn(torch.arange(tokens)[None], x, x, x, 0)
    assert op.call_args.kwargs["cache_dtype"] == cache_dtype


# 40-pixel cells of 2 x 2 native patches, as the checkpoint.
VISION: dict[str, Any] = {
    "native_patch_size": 20,
    "adapter_merge_size": 2,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "num_hidden_layers": 2,
    "mlp_ratio": 2.0,
    "posemb_grid_size": 4,
    "projection_hidden_dim": 48,
    "projector_bias": False,
    "layer_norm_eps": 1e-5,
}
TEXT_HIDDEN = 24


def _vision_checkpoint() -> dict[str, torch.Tensor]:
    """Random `model.visual.*` tensors, q, k and v apart as in the checkpoint."""
    generator = torch.Generator().manual_seed(0)
    shapes = {}
    encoder = RBLNInkling2VisionEncoder(VISION, TEXT_HIDDEN)
    for name, param in encoder.named_parameters():
        if "qkv_proj" not in name:
            shapes[name] = param.shape
            continue
        for proj in ("q_proj", "k_proj", "v_proj"):
            shapes[name.replace("qkv_proj", proj)] = (param.shape[0] // 3,) + tuple(
                param.shape[1:]
            )
    return {
        f"model.visual.{name}": 0.2 * torch.randn(shape, generator=generator)
        for name, shape in shapes.items()
    }


def _upstream_vision(
    checkpoint: dict[str, torch.Tensor], pixels: torch.Tensor, rows: int, cols: int
) -> torch.Tensor:
    """transformers' Inkling2VisionModel on one image: its CLS row first, then
    the native patches in raster order, rotary pairs interleaved."""
    w = {name.removeprefix("model.visual."): t for name, t in checkpoint.items()}
    side, heads, grid = 20, VISION["num_attention_heads"], VISION["posemb_grid_size"]
    height, width = rows * 2, cols * 2
    image = pixels.float().view(rows, cols, 40, 40, 3).transpose(1, 2)
    image = image.reshape(height, side, width, side, 3).transpose(1, 2)
    patches = image.reshape(height * width, -1) / 127.5 - 1
    table = w["backbone.embeddings.position_embedding"].view(grid, grid, -1)
    pos = F.interpolate(
        table.permute(2, 0, 1)[None],
        (height, width),
        mode="bilinear",
        align_corners=False,
    )
    cls = (
        w["backbone.embeddings.class_embedding"]
        + w["backbone.embeddings.cls_position_embedding"]
    )
    x = patches @ w["backbone.embeddings.patch_embedding.weight"].t()
    x = torch.cat((cls[None], x + pos[0].flatten(1).t()))
    # Patches at 1-based (row, col), the CLS row at (0, 0); the pairs rotate by
    # width, then height, angles.
    row = F.pad(torch.arange(height).repeat_interleave(width) + 1, (1, 0))
    col = F.pad(torch.arange(width).repeat(height) + 1, (1, 0))
    half = VISION["hidden_size"] // heads // 2
    inv_freq = 10000.0 ** -(torch.arange(0, half, 2).float() / half)
    angles = torch.cat((col[:, None] * inv_freq, row[:, None] * inv_freq), dim=-1)
    angles = angles.repeat_interleave(2, dim=-1)[:, None]

    def rope(t: torch.Tensor) -> torch.Tensor:
        pairs = t.unflatten(-1, (-1, 2))
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        return (t * angles.cos() + rotated * angles.sin()).transpose(0, 1)

    def linear(name: str, t: torch.Tensor) -> torch.Tensor:
        return F.linear(t, w[f"{name}.weight"], w.get(f"{name}.bias"))

    def norm(name: str, t: torch.Tensor) -> torch.Tensor:
        weight, bias = w[f"{name}.weight"], w[f"{name}.bias"]
        return F.layer_norm(t, weight.shape, weight, bias, VISION["layer_norm_eps"])

    x = norm("backbone.ln_pre", x)
    for i in range(VISION["num_hidden_layers"]):
        layer = f"backbone.layers.{i}"
        h = norm(f"{layer}.ln_1", x)
        q, k, v = (
            linear(f"{layer}.self_attn.{p}_proj", h).unflatten(-1, (heads, -1))
            for p in "qkv"
        )
        out = F.scaled_dot_product_attention(rope(q), rope(k), v.transpose(0, 1))
        out = linear(f"{layer}.self_attn.out_proj", out.transpose(0, 1).flatten(1))
        x = x + w[f"{layer}.ls_1.gamma"] * out
        h = F.gelu(linear(f"{layer}.mlp.c_fc", norm(f"{layer}.ln_2", x)))
        x = x + w[f"{layer}.ls_2.gamma"] * linear(f"{layer}.mlp.c_proj", h)
    tokens = x[1:].view(rows, 2, cols, 2, -1).transpose(1, 2).reshape(rows * cols, -1)
    return linear("proj_out", F.gelu(linear("proj_in", tokens)))


@pytest.fixture
def vision_model():
    model = RBLNInkling2ForConditionalGeneration.__new__(
        RBLNInkling2ForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.model = SimpleNamespace(num_layers=0, core=[])
    model.visual = RBLNInkling2VisionEncoder(VISION, TEXT_HIDDEN)
    model.mm_encoder_patch_buckets = [16, 64]
    checkpoint = _vision_checkpoint()
    model.load_weights(checkpoint.items())
    return model, checkpoint


def test_images_match_upstream_in_any_bucket(vision_model):
    model, checkpoint = vision_model
    model.compile_mm_encoder(lambda encoder: Mock(wraps=encoder))
    encoder = model._mm_encoder.encoder
    # The 3 x 2 image lands on the 3 x 4 one's stale rows in the 64-patch
    # bucket; the 2 x 2 one fills the 16-patch bucket.
    grids = [(3, 4), (3, 2), (2, 2)]
    generator = torch.Generator().manual_seed(1)
    images = [
        torch.randint(0, 256, (rows * cols, 40, 40, 3), generator=generator)
        for rows, cols in grids
    ]
    images[1][-1, 30:] = -1
    images = [image.to(torch.bfloat16) for image in images]

    embeds = model.embed_multimodal(
        vision_pixels=torch.cat(images),
        vision_grid_thw=torch.tensor([[1, rows, cols] for rows, cols in grids]),
    )

    assert [call.args[0].shape[0] for call in encoder.call_args_list] == [64, 64, 16]
    for got, image, (rows, cols) in zip(embeds, images, grids, strict=True):
        want = _upstream_vision(checkpoint, image, rows, cols)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_warmup_runs_the_encoder_once_over_each_bucket(vision_model):
    model, _ = vision_model
    model.compile_mm_encoder(lambda encoder: Mock(wraps=encoder))
    encoder = model._mm_encoder.encoder

    model.warmup_mm_encoder()

    assert [call.args[0].shape[0] for call in encoder.call_args_list] == [64, 16]
    # Warm-up compiles the shapes a request's image arrives in.
    request, _ = model._encoder_inputs(torch.zeros(4, 40, 40, 3), 2, 2)
    assert [(x.shape, x.dtype) for x in encoder.call_args_list[-1].args] == [
        (x.shape, x.dtype) for x in request
    ]


def test_vision_layers_trace_as_regions(vision_model):
    from vllm_rbln.compilation.compiler import compile

    model, _ = vision_model
    graphs = []

    def capture(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    model.compile_mm_encoder(
        lambda encoder: compile(
            encoder, backend=capture, fullgraph=True, use_cache=False
        )
    )
    model.warmup_mm_encoder()

    assert len(graphs) == 2
    for graph in graphs:
        calls = [
            node
            for node in graph.graph.nodes
            if node.target is torch.ops.higher_order.invoke_subgraph
        ]
        assert len(calls) == VISION["num_hidden_layers"]


def _build_with_token_budgets(monkeypatch, budgets, *, max_model_len):
    """The model with its text half stubbed out."""
    for name in ("RBLNInkling2Model", "ParallelLMHead", "LogitsProcessor"):
        monkeypatch.setattr(inkling2, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(
        inkling2.MULTIMODAL_REGISTRY,
        "get_processing_info",
        lambda config: RBLNInkling2ProcessingInfo(SimpleNamespace(model_config=config)),
    )
    text_config = SimpleNamespace(
        loop_config=None,
        hidden_size=TEXT_HIDDEN,
        padded_vocab_size=8,
        vocab_size=8,
        final_logit_softcapping=None,
    )
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda modality: 1)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_config,
            hf_config=SimpleNamespace(vision_config=VISION),
            max_model_len=max_model_len,
            get_multimodal_config=lambda: mm_config,
        ),
        parallel_config=SimpleNamespace(world_size_across_dp=1),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        speculative_config=None,
        additional_config=RBLNConfig(
            encoder_token_budgets=budgets, prefill_chunk_size=512
        ),
    )
    return RBLNInkling2ForConditionalGeneration(vllm_config=vllm_config)


@pytest.mark.parametrize(
    ("budgets", "max_model_len", "buckets"),
    [
        ([256, 64], 256, [256, 1024]),
        # Unset: 128, 256 and 512 output tokens, then the largest image, 103 x
        # 103 cells from the model card's 4096 pixels a side.
        ([], 131072, [512, 1024, 2048, 42436]),
        # The largest image is the square whose tokens fit: 64 x 64 cells.
        ([], 4096, [512, 1024, 2048, 16384]),
        ([], 144, [512, 576]),
    ],
)
def test_token_budgets_resolve_to_patch_buckets(
    monkeypatch, budgets, max_model_len, buckets
):
    model = _build_with_token_budgets(monkeypatch, budgets, max_model_len=max_model_len)

    assert model.mm_encoder_patch_buckets == buckets


def test_token_budgets_below_the_largest_image_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="must reach 256 output tokens"):
        _build_with_token_budgets(monkeypatch, [64], max_model_len=256)


def _processor(monkeypatch, max_model_len):
    """The RBLN processor on upstream's image preprocessing, no tokenizer."""
    monkeypatch.setattr(
        Inkling2MultiModalProcessor,
        "_apply_hf_processor_main",
        lambda self, items, kwargs: BatchFeature(
            self.info.image_processor.preprocess(items.get("image").data)
        ),
    )
    mm_config = MultiModalConfig()
    model_config = SimpleNamespace(
        model="thinkingmachines/Inkling-2-Mini",
        max_model_len=max_model_len,
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
    )
    info = RBLNInkling2ProcessingInfo(InputProcessingContext(model_config, None))
    return RBLNInkling2MultiModalProcessor(info, Inkling2DummyInputsBuilder(info))


def test_images_above_the_largest_bucket_are_refused(monkeypatch):
    # max_model_len 144: upstream's dummy image is 480 pixels a side.
    processor = _processor(monkeypatch, 144)
    dummy = processor.dummy_inputs.get_dummy_mm_data(144, {"image": 1}, {})
    parse = processor.data_parser.parse_mm_data

    processor._apply_hf_processor_main(parse(dummy), {})
    with pytest.raises(
        ValueError, match="13x12 cells .* 156 tokens, more than the 144"
    ):
        processor._apply_hf_processor_main(
            parse({"image": [Image.new("RGB", (480, 481))]}), {}
        )


def test_images_up_to_the_model_cards_4096_pixels_are_taken(monkeypatch):
    processor = _processor(monkeypatch, 131072)
    parse = processor.data_parser.parse_mm_data

    processor._apply_hf_processor_main(
        parse({"image": [Image.new("RGB", (4096, 4096))]}), {}
    )
    with pytest.raises(
        ValueError, match="104x103 cells .* 10712 tokens, more than the 10609"
    ):
        processor._apply_hf_processor_main(
            parse({"image": [Image.new("RGB", (4096, 4121))]}), {}
        )


def test_the_chat_templates_seed_becomes_one_pad_per_image_token(monkeypatch):
    # The checkpoint's template renders an image as the marker and one seed.
    processor = _processor(monkeypatch, 144)
    items = processor.data_parser.parse_mm_data(
        {"image": [Image.new("RGB", (80, 120))]}
    )

    out = processor.apply(
        ProcessorInputs([1, IMAGE_MARKER_ID, IMAGE_PAD_ID, 7], items),
        TimingContext(enabled=False),
    )

    assert out["prompt_token_ids"] == [1, IMAGE_MARKER_ID, *[IMAGE_PAD_ID] * 6, 7]
    dummy = processor.get_dummy_inputs(144, {"image": 2}, {})
    assert dummy.prompt == [IMAGE_MARKER_ID, IMAGE_PAD_ID] * 2
