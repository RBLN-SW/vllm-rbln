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

"""The RBLN Gemma4 model's own parts, on CPU and without a checkpoint: the
vision encoder against HF's, its graph buckets, and the in-graph merge of
image embeddings."""

import operator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers import Gemma4VisionConfig, Gemma4VisionModel
from vllm.forward_context import get_forward_context, override_forward_context
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.model_executor.models.gemma4 import Gemma4Attention
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration

import vllm_rbln.models.gemma4.model as gemma4
from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.compilation.compiler import compile, mark_decoder_regions
from vllm_rbln.config import RBLNConfig
from vllm_rbln.models.gemma4.model import (
    Gemma4ForConditionalGeneration as RBLNGemma4ForConditionalGeneration,
)
from vllm_rbln.v1.attention.backends.flash_attention import RBLNFlashAttentionMetadata
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

POOL = 3


class _Identity(nn.Module):
    def forward(self, inputs_embeds):
        return inputs_embeds


def _bare_model(**attrs) -> RBLNGemma4ForConditionalGeneration:
    model = RBLNGemma4ForConditionalGeneration.__new__(
        RBLNGemma4ForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.mm_prefix_attn_layers = []
    for key, value in attrs.items():
        setattr(model, key, value)
    return model


def _vision_tower() -> Gemma4VisionModel:
    torch.manual_seed(0)
    config = Gemma4VisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        patch_size=2,
        pooling_kernel_size=POOL,
        position_embedding_size=16,
        standardize=True,
    )
    tower = Gemma4VisionModel(config).eval()
    with torch.no_grad():
        for param in tower.parameters():
            param.normal_(std=0.2)
        tower.std_bias.normal_()
        tower.std_scale.uniform_(0.5, 1.5)
    return tower


def _image(width: int, height: int, num_patches: int):
    """A row-major patch grid, padded the way the processor pads it."""
    grid = [(x, y) for y in range(height) for x in range(width)]
    positions = torch.full((num_patches, 2), -1)
    positions[: len(grid)] = torch.tensor(grid)
    pixels = torch.rand(num_patches, 3 * 2 * 2)
    pixels[len(grid) :] = 0
    return pixels, positions


def test_logits_processor_delegates_to_language_model():
    processor = nn.Identity()
    model = _bare_model(language_model=nn.Module())
    model.language_model.logits_processor = processor

    assert model.logits_processor is processor


def _manager(tower, budgets, compile_fn=None):
    """The model over `tower`, its vision encoder under the encoder graph
    manager at `budgets` soft tokens (POOL**2 patches each)."""
    model = _bare_model(
        vision_tower=tower,
        embed_vision=_Identity(),
        vision_input_norm=nn.Identity(),
        model_dtype=torch.float32,
        config=SimpleNamespace(vision_config=tower.config),
    )
    manager = RBLNEncoderGraphManager(model, budgets, "cpu")
    manager.compile(compile_fn or (lambda module: module))
    return manager


def _encode(manager, pixels, positions):
    (embeds,) = manager.execute(
        {"pixel_values": pixels[None], "pixel_position_ids": positions[None]}
    )
    return embeds


@pytest.mark.parametrize("valid_rows", [[0, 1, 2], [0, 2, 5]])
def test_an_image_s_run_takes_its_valid_patches_in_order(valid_rows):
    pixels = torch.arange(18, dtype=torch.bfloat16).view(6, 3)
    positions = torch.full((6, 2), -1)
    positions[valid_rows] = torch.tensor([[2, 0], [1, 0], [0, 0]])
    model = _bare_model(
        vision_tower=SimpleNamespace(config=SimpleNamespace(num_channels=3)),
        vision_input_norm=nn.Identity(),
        model_dtype=pixels.dtype,
    )

    ((patches, run_positions, padding, key_bias),) = (
        model.prepare_rbln_encoder_replay_buffers(
            {"pixel_values": pixels[None], "pixel_position_ids": positions[None]}
        )
    )

    torch.testing.assert_close(patches[0], pixels[valid_rows])
    torch.testing.assert_close(run_positions[0], positions[valid_rows])
    assert padding.shape == (1, 3) and key_bias.shape == (1, 1, 3)
    # Leading valid patches are staged from the request's own storage.
    assert (patches.data_ptr() == pixels.data_ptr()) == (valid_rows == [0, 1, 2])


def test_the_vision_encoder_matches_hfs():
    # The encoder pads every image to its budget and masks the padding keys;
    # what comes back must be HF's soft tokens for the image alone.
    tower = _vision_tower()
    manager = _manager(tower, [9])
    pixels, positions = _image(9, 9, num_patches=81)

    with torch.no_grad():
        got = _encode(manager, pixels, positions)
        expected = tower(
            pixel_values=pixels[None], pixel_position_ids=positions[None]
        ).last_hidden_state

    assert got.shape == (9 * 9 // POOL**2, 32)
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


def test_a_smaller_image_matches_upstream_when_reusing_vision_buffers():
    tower = _vision_tower()
    manager = _manager(tower, [10], compile_fn=lambda module: Mock(wraps=module))
    large_pixels, large_positions = _image(9, 9, num_patches=90)
    small_pixels, small_positions = _image(6, 3, num_patches=90)

    with torch.inference_mode():
        _encode(manager, large_pixels, large_positions)
        actual = _encode(manager, small_pixels, small_positions)
        expected = tower(
            pixel_values=small_pixels[None], pixel_position_ids=small_positions[None]
        ).last_hidden_state

    large_inputs, small_inputs = (call.args for call in manager.encoder.call_args_list)
    assert [x.data_ptr() for x in small_inputs] == [x.data_ptr() for x in large_inputs]
    torch.testing.assert_close(small_inputs[0][0, 18:81], large_pixels[18:81])
    assert actual.shape == (2, 32)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_the_rotary_tables_are_built_once_not_per_image(monkeypatch):
    # The encoder looks up HF's cos and sin for each patch in the graph, so the
    # host computes none per image and the soft tokens stay HF's.
    tower = _vision_tower()
    manager = _manager(tower, [9])
    first, second = _image(6, 3, num_patches=81), _image(3, 9, num_patches=81)
    with torch.no_grad():
        _encode(manager, *first)
        expected = tower(
            pixel_values=second[0][None], pixel_position_ids=second[1][None]
        ).last_hidden_state
        monkeypatch.setattr(
            tower.encoder.rotary_emb,
            "forward",
            Mock(side_effect=AssertionError("rotary computed per image")),
        )

        got = _encode(manager, *second)

    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


def test_a_drafter_other_than_the_mtp_assistant_is_refused():
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        speculative_config=SimpleNamespace(
            method="eagle3", use_gemma4_mtp=lambda: False
        ),
    )

    with pytest.raises(ValueError, match="only with its MTP assistant"):
        RBLNGemma4ForConditionalGeneration(vllm_config=vllm_config)


def test_the_mtp_assistant_is_refused_under_pipeline_parallel():
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1, pipeline_parallel_size=2),
        speculative_config=SimpleNamespace(method="mtp", use_gemma4_mtp=lambda: True),
    )

    with pytest.raises(ValueError, match="pipeline_parallel_size=1 only"):
        RBLNGemma4ForConditionalGeneration(vllm_config=vllm_config)


def _recording_manager(budgets):
    """A manager whose compiled encoder records the patch count it is called at."""
    calls = []

    def encoder(patches, positions, padding, *rest):
        calls.append((patches.shape[1], int((~padding).sum())))
        return torch.zeros(patches.shape[1] // POOL**2, 32)

    return _manager(_vision_tower(), budgets, compile_fn=lambda module: encoder), calls


@pytest.mark.parametrize("width, height, bucket", [(6, 3, 18), (9, 3, 45)])
def test_an_image_takes_the_smallest_bucket_holding_it(width, height, bucket):
    manager, calls = _recording_manager([2, 5, 10])
    pixels, positions = _image(width, height, num_patches=90)

    _encode(manager, pixels, positions)

    assert calls == [(bucket, width * height)]


def test_warm_up_runs_every_bucket_once():
    manager, calls = _recording_manager([2, 5, 10])

    manager.warmup()

    assert [patches for patches, _ in calls] == [90, 45, 18]


def _vllm_config(
    *,
    budgets,
    chunk=512,
    per_layer_input=0,
    limits=None,
):
    limits = {"image": 1, "video": 1} if limits is None else limits
    mm_config = SimpleNamespace(get_limit_per_prompt=lambda m: limits.get(m, 0))
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_size=1),
        speculative_config=None,
        model_config=SimpleNamespace(
            max_model_len=32768,
            get_multimodal_config=lambda: mm_config,
            hf_config=SimpleNamespace(
                text_config=SimpleNamespace(hidden_size_per_layer_input=per_layer_input)
            ),
        ),
        additional_config=RBLNConfig(
            encoder_token_budgets=budgets, prefill_chunk_size=[chunk]
        ),
    )


def _built_model(monkeypatch, *, default, attention_layers=(), **config):
    """The model as construction resolves it, upstream's model left out."""

    def upstream_init(self, **kwargs):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(attention_layers)

    monkeypatch.setattr(
        Gemma4ForConditionalGeneration,
        "__init__",
        upstream_init,
    )
    monkeypatch.setattr(gemma4, "mm_soft_token_default", lambda info: default)
    monkeypatch.setattr(
        gemma4,
        "MULTIMODAL_REGISTRY",
        SimpleNamespace(
            create_processor=lambda model_config: SimpleNamespace(info=None)
        ),
    )
    model = RBLNGemma4ForConditionalGeneration.__new__(
        RBLNGemma4ForConditionalGeneration
    )
    model.config = SimpleNamespace(vision_config=SimpleNamespace(pooling_kernel_size=3))
    model.__init__(vllm_config=_vllm_config(**config))
    return model


@pytest.mark.parametrize("use_mm_prefix", [False, True])
def test_mm_prefix_mask_selects_only_sliding_layers(monkeypatch, use_mm_prefix):
    layers = []
    for is_sliding in (True, False):
        layer = Gemma4Attention.__new__(Gemma4Attention)
        nn.Module.__init__(layer)
        layer.is_sliding = is_sliding
        layer.attn = SimpleNamespace(use_mm_prefix=use_mm_prefix)
        layers.append(layer)

    model = _built_model(monkeypatch, default=280, budgets=[], attention_layers=layers)

    assert model.layers[0].attn.use_mm_prefix == use_mm_prefix
    assert model.layers[1].attn.use_mm_prefix == use_mm_prefix
    assert model.mm_prefix_attn_layers == ([layers[0].attn] if use_mm_prefix else [])


@pytest.mark.parametrize(
    "budgets, resolved",
    [([], [70, 140, 280]), ([560, 70], [70, 560])],
)
def test_the_encoder_budgets_follow_encoder_token_budgets(budgets, resolved):
    vllm_config = _vllm_config(budgets=budgets)
    assert (
        RBLNGemma4ForConditionalGeneration.get_rbln_encoder_token_budgets(vllm_config)
        == resolved
    )


def test_unset_budgets_follow_the_prefill_chunk_not_the_default():
    vllm_config = _vllm_config(budgets=[], chunk=2048)
    assert RBLNGemma4ForConditionalGeneration.get_rbln_encoder_token_budgets(
        vllm_config
    ) == [70, 140, 280, 560, 1120]


def test_a_chunk_holding_no_budget_is_refused(monkeypatch):
    with pytest.raises(ValueError, match=r"chunk \(64\) holds no Gemma4"):
        _built_model(monkeypatch, default=280, budgets=[], chunk=64)


def test_text_only_serving_resolves_no_budgets(monkeypatch):
    # No image can arrive, so neither a short chunk nor the default matters.
    _built_model(monkeypatch, default=280, budgets=[], chunk=64, limits={})
    vllm_config = _vllm_config(budgets=[], chunk=64, limits={})
    assert (
        RBLNGemma4ForConditionalGeneration.get_rbln_encoder_token_budgets(vllm_config)
        == []
    )


def test_video_only_serving_skips_the_image_default(monkeypatch):
    _built_model(monkeypatch, default=560, budgets=[70], limits={"video": 1})


@pytest.mark.parametrize("budgets, chunk", [([], 512), ([70, 140], 2048)])
def test_a_default_above_the_largest_budget_is_refused(monkeypatch, budgets, chunk):
    with pytest.raises(ValueError, match=r"max_soft_tokens=560, .* above (280|140)"):
        _built_model(monkeypatch, default=560, budgets=budgets, chunk=chunk)


def test_budgets_the_processor_never_emits_are_refused(monkeypatch):
    with pytest.raises(ValueError, match=r"\[100, 300\] are not Gemma4"):
        _built_model(monkeypatch, default=280, budgets=[300, 100, 280])


def test_variants_with_per_layer_inputs_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="per-layer inputs"):
        _built_model(monkeypatch, default=280, budgets=[], per_layer_input=256)


@pytest.mark.parametrize("scale_first", [True, False])
def test_each_expert_down_projection_is_scaled_once(monkeypatch, scale_first):
    loaded = {}

    def load_weights(self, weights):
        loaded.update(weights)
        return set(loaded)

    monkeypatch.setattr(Gemma4ForConditionalGeneration, "load_weights", load_weights)
    prefix = "model.language_model.layers.0."
    scale = (prefix + "router.per_expert_scale", torch.tensor([2.0, 3.0]))
    down = (prefix + "experts.down_proj", torch.ones(2, 4, 5))
    other = (prefix + "experts.gate_up_proj", torch.ones(2, 10, 4))
    weights = [scale, down, other] if scale_first else [down, other, scale]

    _bare_model().load_weights(weights)

    torch.testing.assert_close(
        loaded[down[0]], torch.ones(2, 4, 5) * torch.tensor([2.0, 3.0]).view(-1, 1, 1)
    )
    assert set(loaded) == {scale[0], down[0], other[0]}


def _processing_info(engine_kwargs, processor_default, default_output_length):
    """Upstream's merge: the request's kwargs over the engine's."""
    image_processor = SimpleNamespace(max_soft_tokens=processor_default)
    vision_config = SimpleNamespace(default_output_length=default_output_length)
    return SimpleNamespace(
        ctx=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(vision_config=vision_config)
            ),
            get_merged_mm_kwargs=lambda kwargs: {**engine_kwargs, **kwargs},
        ),
        get_hf_processor=lambda: SimpleNamespace(image_processor=image_processor),
    )


def test_the_engines_budget_overrides_the_processors():
    info = _processing_info({"images_kwargs": {"max_soft_tokens": 1120}}, 280, 280)
    assert gemma4.mm_soft_token_default(info) == 1120


def test_a_default_output_length_the_processor_ignores_is_refused():
    # HF would cut a 280-token image that upstream counts as 70.
    info = _processing_info({}, 280, 70)
    with pytest.raises(ValueError, match="--mm-processor-kwargs"):
        gemma4.mm_soft_token_default(info)
    info = _processing_info({"max_soft_tokens": 70}, 280, 70)
    assert gemma4.mm_soft_token_default(info) == 70


def test_an_unsupported_budget_is_refused():
    info = _processing_info({"max_soft_tokens": 100}, 280, 280)
    with pytest.raises(ValueError, match="not one of"):
        gemma4.mm_soft_token_default(info)


def test_construction_builds_the_hf_processor_of_every_budget(monkeypatch):
    # Upstream caches the HF processor per max_soft_tokens; building each one
    # up front keeps a request's first use of a budget from paying for it.
    info = _processing_info({}, 280, 280)
    built = []
    plain = info.get_hf_processor

    def get_hf_processor(**kwargs):
        built.append(kwargs)
        return plain()

    info.get_hf_processor = get_hf_processor

    def upstream_init(self, *args, **kwargs):
        self.info = info

    monkeypatch.setattr(
        gemma4.gemma4_mm.Gemma4MultiModalProcessor, "__init__", upstream_init
    )
    gemma4.RBLNGemma4MultiModalProcessor()

    assert [kwargs["max_soft_tokens"] for kwargs in built if kwargs] == [
        70,
        140,
        280,
        560,
        1120,
    ]


@pytest.mark.parametrize("compiled", [False, True])
def test_prefix_mask_is_shared_and_does_not_escape_forward(monkeypatch, compiled):
    class Decoder(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.attn = nn.Module()
            self.attn.layer_name = f"layer.{index}"
            self.attn.sliding_window = 4
            self.attn.impl = SimpleNamespace(scale=torch.tensor(1.0))

        def forward(self, x):
            metadata = get_forward_context().attn_metadata[self.attn.layer_name]
            return x * self.attn.impl.scale + metadata.swa_attn_masks[0, 0, 1, 3]

    def upstream_forward(self, input_ids, positions, *args, **kwargs):
        masks = [
            get_forward_context().attn_metadata[layer.attn.layer_name].swa_attn_masks
            for layer in self.layers
        ]
        assert masks[0] is not None
        assert all(mask is masks[0] for mask in masks)
        for layer in self.layers:
            positions = layer(positions)
        return positions

    monkeypatch.setattr(Gemma4ForConditionalGeneration, "forward", upstream_forward)
    model = _bare_model(
        layers=nn.ModuleList([Decoder(i) for i in range(3)]),
        start_layer=0,
        end_layer=3,
        model_dtype=torch.float32,
    )
    model.mm_prefix_attn_layers = [layer.attn for layer in model.layers]
    metadata = RBLNFlashAttentionMetadata(
        seq_lens=torch.tensor([[0]]),
        block_tables=torch.arange(4),
        is_prefill=True,
        swa_appends=True,
        mm_prefix_row_ends=torch.tensor([0, 3, 3, 3]),
        kv_caches=[torch.zeros(4, 2, 1, 1, 4, 32) for _ in model.layers],
        kv_cache_positions={
            layer.layer_name: i for i, layer in enumerate(model.mm_prefix_attn_layers)
        },
    )
    context = SimpleNamespace(
        attn_metadata={
            layer.layer_name: metadata for layer in model.mm_prefix_attn_layers
        },
        additional_kwargs={},
        dp_metadata=None,
    )
    graphs = []

    def backend(graph, inputs, **options):
        graphs.append(graph)
        return graph.forward

    forward = model.forward
    if compiled:
        mark_decoder_regions(model)
        forward = compile(
            forward,
            backend=backend,
            fullgraph=True,
            use_direct_dispatch=True,
            use_cache=False,
        )
    with override_forward_context(context):
        for row_ends, expected in [([0, 3, 3, 3], 3), ([0, 1, 2, 3], 0)]:
            metadata.mm_prefix_row_ends = torch.tensor(row_ends)
            result = forward(None, torch.zeros(4))
            torch.testing.assert_close(result, torch.full((4,), float(expected)))
            assert metadata.swa_attn_masks is None
    if compiled:
        assert len(graphs) == 1
        nodes = list(graphs[0].graph.nodes)
        assert sum(node.target is operator.le for node in nodes) == 1
        assert len(nodes[-1].args[0]) == 1
        assert (
            sum(node.target is torch.ops.higher_order.invoke_subgraph for node in nodes)
            == 3
        )


def test_prefix_mask_is_restored_when_forward_raises(monkeypatch):
    def upstream_forward(self, *args, **kwargs):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(Gemma4ForConditionalGeneration, "forward", upstream_forward)
    attn = SimpleNamespace(layer_name="layer.0", sliding_window=4)
    model = _bare_model(model_dtype=torch.float32)
    model.mm_prefix_attn_layers = [attn]
    metadata = RBLNFlashAttentionMetadata(
        seq_lens=torch.tensor([[0]]),
        block_tables=torch.arange(4),
        is_prefill=True,
        swa_appends=True,
        mm_prefix_row_ends=torch.tensor([0, 3, 3, 3]),
        kv_caches=[torch.zeros(4, 2, 1, 1, 4, 32)],
        kv_cache_positions={"layer.0": 0},
    )
    context = SimpleNamespace(
        attn_metadata={"layer.0": metadata}, additional_kwargs={}, dp_metadata=None
    )

    with override_forward_context(context), pytest.raises(RuntimeError):
        model.forward(None, torch.zeros(4))

    assert metadata.swa_attn_masks is None


@pytest.mark.parametrize("start", [0, 1023, 1024, 1025, 262144, 264192])
def test_prefix_mask_block_boundaries(start):
    row_ends = torch.tensor([0, 3, 3, 3])
    mask = gemma4._build_mm_prefix_sliding_mask(
        row_ends,
        torch.tensor([[start]]),
        1024,
        1024,
        torch.bfloat16,
    )
    first_key = max(start - 1024 + 1, 0) // 1024 * 1024
    keys = torch.arange(mask.size(-1), dtype=torch.int64) + first_key
    rows = torch.arange(4, dtype=torch.int64) + start
    expected = (keys[None, :] <= (row_ends + start)[:, None]) & (
        keys[None, :] > (rows - 1024)[:, None]
    )
    torch.testing.assert_close(mask[0, 0], expected.to(mask.dtype), rtol=0, atol=0)


def _upstream_language_model(monkeypatch, moe: bool) -> None:
    """Build upstream's Gemma4ForCausalLM as two decoder layers, one with an
    MLP and attention, without a checkpoint."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models import gemma4 as upstream

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        layers = []
        for _ in range(2):
            layer = upstream.Gemma4DecoderLayer.__new__(upstream.Gemma4DecoderLayer)
            nn.Module.__init__(layer)
            layer.enable_moe_block = moe
            layer.mlp = upstream.Gemma4MLP.__new__(upstream.Gemma4MLP)
            nn.Module.__init__(layer.mlp)
            attn = nn.Module()
            layer.self_attn = SimpleNamespace(attn=attn)
            layers.append(layer)
        self.model = SimpleNamespace(
            layers=layers, start_layer=0, end_layer=2, norm=RMSNorm(8, eps=1e-6)
        )

    monkeypatch.setattr(upstream.Gemma4ForCausalLM, "__init__", upstream_init)


@pytest.fixture
def current_vllm_config():
    from vllm.config import CompilationConfig, set_current_vllm_config

    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )
    with set_current_vllm_config(config):
        yield config


@pytest.mark.parametrize("moe", [False, True])
def test_the_language_model_takes_the_rbln_layers(
    monkeypatch, current_vllm_config, moe
):
    from vllm_rbln.model_executor.layers.attention import RBLNAttention
    from vllm_rbln.models.gemma4 import model as rbln

    _upstream_language_model(monkeypatch, moe)
    model = rbln.Gemma4ForCausalLM(vllm_config=current_vllm_config)

    for layer in model.model.layers:
        assert type(layer) is rbln.Gemma4DecoderLayer
        assert type(layer.mlp) is rbln.Gemma4MLP
        assert type(layer.self_attn.attn) is RBLNAttention
    # A dense layer leaves the decode residual cut, which the final norm reads.
    assert (type(model.model.norm) is rbln.ResidualReadNorm) is not moe
    assert model.model.norm.variance_epsilon == 1e-6


@pytest.mark.parametrize("prefix, prepares", [("", True), ("language_model", False)])
def test_only_a_top_level_language_model_prepares_its_weights(
    monkeypatch, current_vllm_config, prefix, prepares
):
    # Inside the multimodal model the weights reach it in more than one call,
    # so the multimodal model folds and splits them in one.
    from vllm.model_executor.models import gemma4 as upstream

    from vllm_rbln.models.gemma4 import model as rbln

    _upstream_language_model(monkeypatch, moe=False)
    loaded: list[tuple[str, torch.Tensor]] = []

    def upstream_load(self, weights):
        loaded.extend(weights)
        return set()

    monkeypatch.setattr(upstream.Gemma4ForCausalLM, "load_weights", upstream_load)
    monkeypatch.setattr(rbln, "split_gate_up_weights", lambda model: {"split"})
    model = rbln.Gemma4ForCausalLM(vllm_config=current_vllm_config, prefix=prefix)

    names = model.load_weights([("model.norm.weight", torch.ones(1))])

    assert ("split" in names) is prepares
    assert [name for name, _ in loaded] == ["model.norm.weight"]


def test_the_mtp_assistant_reads_through_the_rbln_layers(monkeypatch):
    from vllm.model_executor.models import gemma4_mtp

    from vllm_rbln.model_executor.layers.attention import RBLNAttention
    from vllm_rbln.models.gemma4 import model as rbln

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        layer = nn.Module()
        layer.self_attn = SimpleNamespace(attn=nn.Module())
        layer.mlp = nn.Module()
        self.model = SimpleNamespace(layers=[layer])

    monkeypatch.setattr(gemma4_mtp.Gemma4MTP, "__init__", upstream_init)
    layer = rbln.Gemma4MTP(vllm_config=Mock()).model.layers[0]

    assert type(layer.self_attn.attn) is RBLNAttention
    assert type(layer.mlp) is rbln.Gemma4MLP


def test_the_draft_attention_hands_the_kernel_no_key(monkeypatch):
    # The assistant only queries; the kernel reads the target's KV and writes none.
    import vllm_rbln.model_executor.layers.attention as attention

    seen: dict[str, object] = {}

    def kernel(layer, query, key, value, kv_cache, metadata, output):
        seen.update(query=query.shape, key=key, value=value)
        return output

    layer = attention.RBLNAttention.__new__(attention.RBLNAttention)
    nn.Module.__init__(layer)
    layer.layer_name, layer.num_heads, layer.num_kv_heads, layer.head_size = (
        "draft.0",
        4,
        2,
        8,
    )
    layer.impl = SimpleNamespace(forward=kernel)
    monkeypatch.setattr(
        attention,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"draft.0": None}),
    )
    monkeypatch.setattr(attention, "resolve_kv_cache", lambda metadata, name: None)

    out = layer(torch.zeros(3, 1, 32), None, None)

    assert seen == {"query": (3, 4, 8), "key": None, "value": None}
    assert out.shape == (3, 1, 32)


def test_the_processor_rescales_the_patches():
    # The compiled tower takes [0, 1] patches; upstream's Gemma4 has the model
    # rescale raw uint8 ones on the device (mm_device_do_normalize).
    config = make_vllm_config(
        model="google/gemma-4-26B-A4B-it",
        max_model_len=64,
        block_size=64,
        max_num_batched_tokens=64,
    )

    assert not config.model_config.multimodal_config.mm_device_do_normalize


def test_an_image_counts_its_own_patches_not_the_batch_s_widest(current_vllm_config):
    from vllm_rbln.models.gemma4 import model as rbln

    model = rbln.Gemma4ForConditionalGeneration.__new__(
        rbln.Gemma4ForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.config = SimpleNamespace(vision_config=SimpleNamespace(pooling_kernel_size=2))
    model.vision_tower = SimpleNamespace(config=model.config.vision_config)
    # The batch's widest image has 12 patches; the other 8, then 4 of padding.
    positions = torch.zeros(2, 12, 2, dtype=torch.long)
    positions[1, 8:] = -1
    frames = torch.zeros(3, 12, 2, dtype=torch.long)
    frames[:, 4:] = -1

    images = model.get_encoder_cudagraph_item_specs(
        {"pixel_values": torch.zeros(2, 12, 6), "pixel_position_ids": positions}
    )
    videos = model.get_encoder_cudagraph_item_specs(
        {
            "pixel_values_videos": torch.zeros(3, 12, 6),
            "pixel_position_ids_videos": frames,
            "video_frame_counts": torch.tensor([2, 1]),
        }
    )

    assert [(s.input_size, s.output_tokens) for s in images] == [(12, 3), (8, 2)]
    assert [(s.input_size, s.output_tokens) for s in videos] == [(8, 2), (4, 1)]


def test_the_mlp_runs_the_split_gate_and_up_as_the_merged_weight():
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_rbln.models.gemma4 import model as rbln

    torch.manual_seed(0)
    gate_up, down = torch.randn(2 * 6, 4), torch.randn(4, 6)
    mlp = rbln.Gemma4MLP.__new__(rbln.Gemma4MLP)
    nn.Module.__init__(mlp)
    mlp.gate_up_proj = nn.Module()
    mlp.gate_up_proj.weight = nn.Parameter(gate_up.clone(), requires_grad=False)
    mlp.gate_up_proj.quant_method = object.__new__(UnquantizedLinearMethod)
    mlp.down_proj = lambda x: (x @ down.T, None)
    mlp.act_fn = SimpleNamespace(approximate="tanh")
    model = nn.Module()
    model.mlp = mlp

    assert rbln.split_gate_up_weights(model) == {"mlp.gate_weight", "mlp.up_weight"}

    x = torch.randn(2, 3, 4)
    gate, up = (x @ gate_up.T).chunk(2, dim=-1)
    expected = (torch.nn.functional.gelu(gate, approximate="tanh") * up) @ down.T
    torch.testing.assert_close(mlp(x), expected)


def test_the_mtp_assistant_splits_its_mlp_weights_after_loading(monkeypatch):
    from vllm.model_executor.models import gemma4_mtp

    from vllm_rbln.models.gemma4 import model as rbln

    monkeypatch.setattr(gemma4_mtp.Gemma4MTP, "load_weights", lambda self, w: {"a"})
    monkeypatch.setattr(rbln, "split_gate_up_weights", lambda model: {"split"})
    assistant = rbln.Gemma4MTP.__new__(rbln.Gemma4MTP)

    assert assistant.load_weights([]) == {"a", "split"}


def test_kv_shared_layers_are_refused(monkeypatch, current_vllm_config):
    from vllm_rbln.models.gemma4 import model as rbln

    _upstream_language_model(monkeypatch, moe=False)
    current_vllm_config.model_config.hf_text_config.num_kv_shared_layers = 2

    with pytest.raises(NotImplementedError, match="KV-shared"):
        rbln.Gemma4ForCausalLM(vllm_config=current_vllm_config)


def test_a_moe_layer_routes_on_the_residual_and_scales_its_output():
    from vllm_rbln.models.gemma4 import model as rbln

    seen = {}

    def norm(scale):
        return lambda x: x * scale

    def router(x):
        seen["router_input"] = x
        return x

    def experts(hidden_states, router):
        seen["experts_input"] = hidden_states
        return router(None)

    layer = rbln.Gemma4DecoderLayer.__new__(rbln.Gemma4DecoderLayer)
    nn.Module.__init__(layer)
    for name, scale in (
        ("input_layernorm", 2.0),
        ("post_attention_layernorm", 3.0),
        ("pre_feedforward_layernorm", 5.0),
        ("post_feedforward_layernorm_1", 7.0),
        ("pre_feedforward_layernorm_2", 11.0),
        ("post_feedforward_layernorm_2", 13.0),
        ("post_feedforward_layernorm", 17.0),
    ):
        setattr(layer, name, norm(scale))
    layer.enable_moe_block = True
    layer.self_attn = lambda positions, hidden_states: hidden_states
    layer.mlp = lambda x: x
    layer.router = router
    layer.experts = experts
    layer.per_layer_input_gate = None
    layer.layer_scalar = torch.tensor(0.5)
    x = torch.ones(1, 2, 4)

    out, residual = layer(torch.zeros(1, 2), x, None)

    attn = x + 3.0 * (2.0 * x)  # residual + post_attention_norm(attn(input_norm))
    moe = 7.0 * (5.0 * attn) + 13.0 * attn  # mlp branch + experts(router logits)
    assert residual is None
    torch.testing.assert_close(seen["router_input"], attn)
    torch.testing.assert_close(seen["experts_input"], 11.0 * attn)
    torch.testing.assert_close(out, (attn + 17.0 * moe) * 0.5)


@pytest.mark.parametrize("scale_first", [True, False])
def test_each_expert_down_projection_takes_its_per_expert_scale(
    monkeypatch, scale_first
):
    from vllm.model_executor.models import gemma4 as upstream_gemma4

    loaded = {}

    def upstream_load_weights(self, weights):
        loaded.update(weights)
        return set(loaded)

    monkeypatch.setattr(
        upstream_gemma4.Gemma4ForCausalLM, "load_weights", upstream_load_weights
    )
    monkeypatch.setattr(gemma4, "split_gate_up_weights", lambda model: set())
    prefix = "model.language_model.layers.0."
    down = torch.ones(2, 3, 4)
    scale = torch.tensor([2.0, 5.0])
    weights = [(prefix + "router.per_expert_scale", scale)]
    weights.insert(0 if not scale_first else 1, (prefix + "experts.down_proj", down))
    weights.append(("model.language_model.norm.weight", torch.ones(3)))

    model = object.__new__(gemma4.Gemma4ForCausalLM)
    # The top-level language model, the one that folds the scales.
    model.__dict__["prepares_weights"] = True
    gemma4.Gemma4ForCausalLM.load_weights(model, iter(weights))

    torch.testing.assert_close(loaded[prefix + "experts.down_proj"][0], down[0] * 2)
    torch.testing.assert_close(loaded[prefix + "experts.down_proj"][1], down[1] * 5)
    assert "model.language_model.norm.weight" in loaded


class _Layers(list):
    """`model_arch_config` as the hook reads it: indexable per layer."""

    @property
    def total_num_hidden_layers(self) -> int:
        return len(self)


def _head_sizes_config() -> SimpleNamespace:
    """One sliding (256) and one full (512) layer, Gemma4's head sizes."""
    layers = _Layers([SimpleNamespace(head_size=256), SimpleNamespace(head_size=512)])
    model_config = SimpleNamespace(
        model_arch_config=layers,
        hf_text_config=SimpleNamespace(
            layer_types=["sliding_attention", "full_attention"]
        ),
    )
    return SimpleNamespace(
        model_config=model_config,
        attention_config=SimpleNamespace(backend=None, flash_attn_version=None),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )


@pytest.mark.parametrize(
    "arch", ["Gemma4ForCausalLM", "Gemma4ForConditionalGeneration"]
)
def test_the_attention_backend_is_left_to_the_platform(arch):
    config = _head_sizes_config()
    MODELS_CONFIG_MAP[arch].verify_and_update_config(config)
    assert config.attention_config.backend is None
