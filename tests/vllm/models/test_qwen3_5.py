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

"""The RBLN Qwen3.5 image and video paths (one padded image or video frame at a
time, full attention with the padding masked) track upstream's vision tower on
the same weights."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import MultiModalBudget

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.config import RBLNConfig
from vllm_rbln.models.qwen2_5_vl import model as qwen2_5_vl
from vllm_rbln.models.qwen3_5 import model as qwen3_5
from vllm_rbln.models.qwen3_5.model import Qwen3_5ForConditionalGeneration as RBLNModel
from vllm_rbln.models.qwen3_5.model import Qwen3NextAttention, Qwen3NextSparseMoeBlock
from vllm_rbln.models.qwen3_vl import model as qwen3_vl
from vllm_rbln.models.qwen3_vl.model import RBLNQwen3VLMultiModalProcessor
from vllm_rbln.v1.attention.backends.gdn_attn import grouped_qkv_rows
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

PATCH, MERGE, TEMPORAL = 16, 2, 2


def test_load_weights_moves_the_block_scales_with_the_qkv_rows(monkeypatch):
    # Two key heads of 4 rows, one value head each: [q0 q1 | k0 k1 | v0 v1 | z],
    # block-FP8 with a scale for every 2 x 4 block, so two scale rows a head.
    heads_k, ratio, head_dim, hidden, block = 2, 1, 4, 4, 2
    qkv_rows = (2 * heads_k + heads_k * ratio) * head_dim
    torch.manual_seed(0)
    weight = torch.randn(qkv_rows + heads_k * ratio * head_dim, hidden)
    weight = weight.to(torch.float8_e4m3fn)
    scale = torch.rand(weight.shape[0] // block, hidden // block) + 0.5
    conv = torch.randn(qkv_rows, 1, 4)
    attn = SimpleNamespace(
        num_k_heads=heads_k,
        num_v_heads=heads_k * ratio,
        tp_size=1,
        head_k_dim=head_dim,
        in_proj_qkvz=SimpleNamespace(
            weight=weight.clone(),
            weight_scale_inv=scale.clone(),
            weight_block_size=[block, block],
        ),
        conv1d=SimpleNamespace(weight=conv.clone()),
    )
    model = object.__new__(RBLNModel)
    model.language_model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(linear_attn=attn), SimpleNamespace()]
        )
    )
    monkeypatch.setattr(
        Qwen3_5ForConditionalGeneration, "load_weights", lambda self, weights: set()
    )
    model.load_weights([])

    def dequantize(w, s):
        n, k = w.shape
        blocks = w.float().view(n // block, block, k // block, block)
        return (blocks * s[:, None, :, None]).reshape(n, k)

    rows = grouped_qkv_rows(heads_k, ratio, head_dim)
    expected = dequantize(weight, scale)
    expected[:qkv_rows] = expected[rows]
    proj = attn.in_proj_qkvz
    torch.testing.assert_close(dequantize(proj.weight, proj.weight_scale_inv), expected)
    torch.testing.assert_close(attn.conv1d.weight[:qkv_rows], conv[rows])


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
            config = Qwen3_5VisionConfig(
                depth=2,
                hidden_size=64,
                intermediate_size=128,
                num_heads=4,
                patch_size=PATCH,
                spatial_merge_size=MERGE,
                temporal_patch_size=TEMPORAL,
                num_position_embeddings=64,
                out_hidden_size=32,
                hidden_act="gelu_pytorch_tanh",
            )
            torch.manual_seed(0)
            tower = Qwen3_VisionTransformer(config, norm_eps=1e-6).float()
            for param in tower.parameters():
                param.data.normal_(0, 0.05)
            yield tower
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


def test_video_pruning_is_refused():
    vllm_config = make_vllm_config(model="Qwen/Qwen3.5-4B", video_pruning_rate=0.5)
    with pytest.raises(NotImplementedError, match="--video-pruning-rate"):
        RBLNModel(vllm_config=vllm_config)


@pytest.mark.parametrize(
    "mm_processor_kwargs",
    [
        None,
        {"max_pixels": 4194304},
        {"size": {"longest_edge": 2 * 256 * 256}},
    ],
)
def test_video_budgets_follow_upstream_encoder_budget(mm_processor_kwargs):
    vllm_config = make_vllm_config(
        model="Qwen/Qwen3.5-4B",
        max_num_batched_tokens=512,
        limit_mm_per_prompt={"image": 0, "video": 1},
        mm_processor_kwargs=mm_processor_kwargs,
    )
    budget = MultiModalBudget(vllm_config, MULTIMODAL_REGISTRY, enable_cache=False)

    budgets = RBLNModel.get_rbln_encoder_token_budgets(vllm_config)

    assert budgets[-1] == budget.mm_max_toks_per_item["video"]


def _token_budgets(monkeypatch, budgets, *, max_tokens=256, prefill_chunk_size=512):
    """The budgets the encoder compiles for: a largest image of `max_tokens`
    output tokens (1024 patches unless given) and the given budgets. As a dict,
    `max_tokens` is the largest frame of each modality that is on."""
    bounds = max_tokens if isinstance(max_tokens, dict) else {"image": max_tokens}
    info = SimpleNamespace(get_mm_max_tokens_per_item=lambda **kwargs: bounds)
    monkeypatch.setattr(
        qwen2_5_vl.MULTIMODAL_REGISTRY, "get_processing_info", lambda model_config: info
    )
    mm_config = SimpleNamespace(
        get_limit_per_prompt=lambda modality: int(modality in bounds)
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_multimodal_config=lambda: mm_config,
            max_model_len=8192,
            hf_config=SimpleNamespace(
                vision_config=SimpleNamespace(spatial_merge_size=MERGE)
            ),
        ),
        additional_config=RBLNConfig(
            encoder_token_budgets=budgets, prefill_chunk_size=prefill_chunk_size
        ),
    )
    return RBLNModel.get_rbln_encoder_token_budgets(vllm_config)


@pytest.mark.parametrize(
    ("budgets", "resolved"),
    [
        ([256, 64], [64, 256]),
        ([64, 300], [64, 300]),
    ],
)
def test_token_budgets_resolve_sorted(monkeypatch, budgets, resolved):
    assert _token_budgets(monkeypatch, budgets) == resolved


@pytest.mark.parametrize(
    ("prefill_chunk_size", "max_tokens", "budgets"),
    [
        # 128, 256 and 512 output tokens, then the processor's largest image.
        (128, 16384, [128, 256, 512, 16384]),
        # A longer prefill chunk extends the budgets to its own length.
        (1024, 16384, [128, 256, 512, 1024, 16384]),
        ([512, 1536], 16384, [128, 256, 512, 1024, 1536, 16384]),
        # Only the budgets below the largest image are kept.
        (512, 256, [128, 256]),
        (512, 64, [64]),
    ],
)
def test_unset_token_budgets_reach_the_prefill_chunk_and_the_largest_image(
    monkeypatch, prefill_chunk_size, max_tokens, budgets
):
    assert (
        _token_budgets(
            monkeypatch,
            [],
            max_tokens=max_tokens,
            prefill_chunk_size=prefill_chunk_size,
        )
        == budgets
    )


@pytest.mark.parametrize(
    ("bounds", "largest"),
    [
        ({"video": 192}, 192),
        ({"image": 256, "video": 192}, 256),
        ({"image": 64, "video": 192}, 192),
    ],
)
def test_the_largest_budget_holds_a_frame_of_each_modality_that_is_on(
    monkeypatch, bounds, largest
):
    assert _token_budgets(monkeypatch, [], max_tokens=bounds)[-1] == largest


def test_no_budgets_without_images_or_video(monkeypatch):
    assert _token_budgets(monkeypatch, [], max_tokens={}) == []


def test_token_budgets_below_the_largest_image_are_refused(monkeypatch):
    # No bucket would hold the processor's largest image.
    with pytest.raises(ValueError, match="must reach 256 output tokens"):
        _token_budgets(monkeypatch, [64])


def test_a_request_frame_above_the_start_up_limit_is_refused(monkeypatch):
    # The engine starts with a limit of 256 output tokens for an image, 1024
    # patches, and of 64 for a video frame, 256 patches.
    processor = RBLNQwen3VLMultiModalProcessor.__new__(RBLNQwen3VLMultiModalProcessor)
    processor.info = SimpleNamespace(
        ctx=SimpleNamespace(model_config=SimpleNamespace(max_model_len=8192)),
        get_mm_max_tokens_per_item=lambda **kwargs: {"image": 256, "video": 64},
        get_hf_config=lambda: SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=MERGE)
        ),
    )
    outputs = {
        "pixel_values": torch.zeros(1),
        "image_grid_thw": torch.tensor([[1, 32, 32]]),
    }
    monkeypatch.setattr(
        qwen3_vl.qwen3_vl.Qwen3VLMultiModalProcessor,
        "_apply_hf_processor_main",
        lambda self, mm_items, hf_kwargs: outputs,
    )

    assert processor._apply_hf_processor_main(None, {}) is outputs

    # A request that raised max_pixels: 34 x 32 = 1088 patches.
    grids = torch.tensor([[1, 32, 32], [1, 34, 32]])
    outputs = {"pixel_values": torch.zeros(1), "image_grid_thw": grids}
    with pytest.raises(ValueError, match="1088 patches per frame, more than the 1024"):
        processor._apply_hf_processor_main(None, {})

    # Sent as embeddings, the same grids skip the encoder and are let through.
    outputs = {"image_embeds": torch.zeros(1), "image_grid_thw": grids}
    assert processor._apply_hf_processor_main(None, {}) is outputs

    # A video is held to one frame: four of 16 x 16 pass with 1024 patches in
    # all, and one of 18 x 16 = 288 patches is refused.
    grids = torch.tensor([[4, 16, 16]])
    outputs = {"pixel_values_videos": torch.zeros(1), "video_grid_thw": grids}
    assert processor._apply_hf_processor_main(None, {}) is outputs

    grids = torch.tensor([[2, 18, 16]])
    outputs = {"pixel_values_videos": torch.zeros(1), "video_grid_thw": grids}
    with pytest.raises(ValueError, match="288 patches per frame, more than the 256"):
        processor._apply_hf_processor_main(None, {})


def _encoder_graph_manager(visual, compile_fn=Mock):
    """The proto model over `visual`, with patch buckets of 64 and 128, so
    token budgets of 16 and 32, under its encoder graph manager."""
    model = RBLNModel.__new__(RBLNModel)
    torch.nn.Module.__init__(model)
    model.visual = visual
    manager = RBLNEncoderGraphManager(model, [16, 32], visual.device)
    manager.compile(lambda encoder: compile_fn(wraps=encoder))
    return manager


def test_the_encoder_graph_manager_matches_upstream_for_images_and_video_frames(
    visual,
):
    manager = _encoder_graph_manager(visual)
    assert manager.token_budgets == [16, 32]
    for key, grids in (
        ("image", [[1, 8, 12], [1, 6, 4]]),
        # Clips of three and two temporal patches, one encoder run each.
        ("video", [[3, 6, 4], [2, 8, 12]]),
    ):
        sizes = [t * h * w for t, h, w in grids]
        pixels = torch.randn(sum(sizes), 3 * TEMPORAL * PATCH * PATCH)
        pixel_key = "pixel_values" if key == "image" else "pixel_values_videos"
        with torch.inference_mode():
            expected = visual(pixels, grid_thw=grids).split(
                [n // (MERGE * MERGE) for n in sizes]
            )
            embeds = manager.execute(
                {pixel_key: pixels, f"{key}_grid_thw": torch.tensor(grids)}
            )

        assert len(embeds) == len(expected)
        for got, want in zip(embeds, expected):
            torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)
    # Each frame at the smallest bucket that holds it.
    runs = [call.args[0].shape[0] for call in manager.encoder.call_args_list]
    assert runs == [128, 64, 64, 64, 64, 128, 128]


def test_the_key_mask_hides_the_rows_a_larger_frame_left(visual):
    manager = _encoder_graph_manager(visual)
    patch_dim = 3 * TEMPORAL * PATCH * PATCH
    with torch.inference_mode():
        for grid in ([1, 8, 8], [1, 6, 4]):
            manager.execute(
                {
                    "pixel_values": torch.randn(grid[1] * grid[2], patch_dim),
                    "image_grid_thw": torch.tensor([grid]),
                }
            )

    large, small = (call.args for call in manager.encoder.call_args_list)
    assert [x.data_ptr() for x in small] == [x.data_ptr() for x in large]
    # The key mask is staged in full; the other inputs keep the larger frame's
    # rows past the smaller one, which the mask hides.
    key_bias = small[-1]
    assert (key_bias[..., :24] == 0).all() and (key_bias[..., 24:] == -30000).all()


def test_a_frame_above_every_token_budget_is_refused(visual):
    manager = _encoder_graph_manager(visual)
    pixels = torch.zeros(8 * 24, 3 * TEMPORAL * PATCH * PATCH)

    with pytest.raises(ValueError, match="48 output tokens exceeds .* budget, 32"):
        manager.execute(
            {"pixel_values": pixels, "image_grid_thw": torch.tensor([[1, 8, 24]])}
        )


def test_warm_up_runs_the_compiled_encoder_once_a_budget(visual):
    manager = _encoder_graph_manager(visual)

    manager.warmup()

    shapes = [call.args[0].shape[0] for call in manager.encoder.call_args_list]
    assert shapes == [128, 64]


def test_vision_blocks_trace_as_regions_with_shared_weights(visual):
    from vllm_rbln.compilation.compiler import compile

    original_keys = list(visual.state_dict())
    encoder = qwen3_vl._RBLNQwen3VisionEncoder(visual).eval()
    graphs = []

    def capture(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    compiled = compile(encoder, backend=capture, fullgraph=True, use_cache=False)
    rotary_dim = visual.blocks[0].attn.hidden_size_per_attention_head // 2
    with torch.inference_mode():
        for patches in (8, 12):
            angles = torch.randn(patches, rotary_dim)
            key_bias = torch.zeros(1, 1, patches)
            key_bias[..., -4:] = -30000.0
            inputs = (
                torch.randn(patches, 3 * TEMPORAL * PATCH * PATCH),
                torch.randn(patches, visual.hidden_size),
                angles.cos(),
                angles.sin(),
                key_bias,
            )
            torch.testing.assert_close(
                compiled(*inputs), encoder(*inputs), rtol=0, atol=0
            )
    # One graph per bucket shape, each calling one region per vision block.
    assert len(graphs) == 2
    for graph in graphs:
        calls = [
            node
            for node in graph.graph.nodes
            if node.target is torch.ops.higher_order.invoke_subgraph
        ]
        assert len(calls) == len(visual.blocks)
    assert list(visual.state_dict()) == original_keys
    assert {id(p) for p in encoder.parameters()} == {id(p) for p in visual.parameters()}


class TestProjectQkvGate:
    """q, k, v and the gate all keep the leading dims of `qkv`, so the gated
    product never broadcasts [tokens, hidden] against [batch, 1, hidden]."""

    HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8

    def _layer(self, gate: bool):
        layer = SimpleNamespace(
            attn_output_gate=gate,
            num_heads=self.HEADS,
            num_kv_heads=self.KV_HEADS,
            head_dim=self.HEAD_DIM,
            q_size=self.HEADS * self.HEAD_DIM,
            kv_size=self.KV_HEADS * self.HEAD_DIM,
            q_norm=lambda x: x * 2.0,
            k_norm=lambda x: x * 3.0,
            rotary_emb=lambda positions, q, k: (q + 1.0, k - 1.0),
        )
        return layer, Qwen3NextAttention._project_qkv_gate

    @pytest.mark.parametrize("gate", [True, False])
    def test_leading_dims_are_kept(self, gate):
        layer, project = self._layer(gate)
        width = layer.q_size * (2 if gate else 1) + 2 * layer.kv_size
        torch.manual_seed(0)
        qkv = torch.randn(2, 3, width)
        positions = torch.zeros(2, 3, dtype=torch.long)
        q, k, v, g = project(layer, qkv, positions)
        assert q.shape == (2, 3, layer.q_size)
        assert k.shape == (2, 3, layer.kv_size)
        assert v.shape == (2, 3, layer.kv_size)
        assert (g is None) is not gate
        if gate:
            assert g.shape == (2, 3, layer.q_size)
        # The same math as the flattened [tokens, ...] form upstream computes.
        q_flat, k_flat, v_flat, g_flat = project(
            layer, qkv.reshape(6, width), positions.reshape(6)
        )
        assert torch.equal(q.reshape(6, -1), q_flat)
        assert torch.equal(k.reshape(6, -1), k_flat)
        assert torch.equal(v.reshape(6, -1), v_flat)
        if gate:
            assert torch.equal(g.reshape(6, -1), g_flat)

    def test_gate_splits_per_head(self):
        # q_gate interleaves [q | gate] per head; the chunk must follow that layout.
        layer, project = self._layer(True)
        qkv = torch.zeros(1, 1, layer.q_size * 2 + 2 * layer.kv_size)
        per_head = qkv[..., : layer.q_size * 2].view(
            1, 1, self.HEADS, 2 * self.HEAD_DIM
        )
        per_head[..., : self.HEAD_DIM] = 1.0  # q half of every head
        per_head[..., self.HEAD_DIM :] = 5.0  # gate half
        q, _, _, g = project(layer, qkv, torch.zeros(1, 1, dtype=torch.long))
        assert torch.all(q == 1.0 * 2.0 + 1.0)  # q_norm then rotary
        assert torch.all(g == 5.0)


class TestMoeForward:
    """The MoE block keeps the RBLN [batch, seq, hidden] layout, routes through
    the gate as a callable, and adds the shared expert itself."""

    def _block(self, shared: bool):
        seen = {}

        def experts(hidden_states, router):
            seen["router_logits"] = router(hidden_states)
            return hidden_states * 10.0

        block = SimpleNamespace(
            tp_size=1,
            gate=lambda h: (h.sum(-1, keepdim=True), None),
            experts=experts,
            shared_expert=(lambda h: h + 1.0) if shared else None,
        )
        return block, Qwen3NextSparseMoeBlock.forward, seen

    @pytest.mark.parametrize("shared", [True, False])
    def test_layout_router_and_shared_expert(self, shared):
        block, forward, seen = self._block(shared)
        hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        out = forward(block, hidden)
        expected = hidden * 10.0 + ((hidden + 1.0) if shared else 0.0)
        assert out.shape == (2, 3, 4)
        assert torch.equal(out, expected)
        # The router the experts received is the gate's logits, bias dropped.
        assert torch.equal(seen["router_logits"], hidden.sum(-1, keepdim=True))

    def test_flat_hidden_states_are_refused(self):
        block, forward, _ = self._block(True)
        with pytest.raises(AssertionError):
            forward(block, torch.zeros(6, 4))


def _module(cls, **attrs):
    module = object.__new__(cls)
    torch.nn.Module.__init__(module)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _decoder_layer(layer_type: str, moe: bool, name: str = "") -> torch.nn.Module:
    from vllm.model_executor.models import qwen3_next

    attn = _module(torch.nn.Module, layer_name=name)
    return _module(
        torch.nn.Module,
        layer_type=layer_type,
        self_attn=_module(qwen3_next.Qwen3NextAttention, attn=attn),
        mlp=(
            _module(qwen3_next.Qwen3NextSparseMoeBlock) if moe else torch.nn.Identity()
        ),
    )


def test_only_full_attention_and_sparse_blocks_take_the_rbln_classes():
    from vllm.model_executor.models import qwen3_next

    from vllm_rbln.model_executor.layers.attention import RBLNAttention

    full = _decoder_layer("full_attention", moe=True)
    linear = _decoder_layer("linear_attention", moe=False)

    for layer in (full, linear):
        qwen3_5.use_rbln_layers(layer)

    assert type(full.self_attn) is Qwen3NextAttention
    assert type(full.self_attn.attn) is RBLNAttention
    assert type(full.mlp) is Qwen3NextSparseMoeBlock
    assert type(linear.self_attn) is qwen3_next.Qwen3NextAttention
    assert type(linear.mlp) is torch.nn.Identity


def test_the_mtp_layers_are_numbered_past_the_target_s(monkeypatch):
    from vllm.model_executor.models import qwen3_5_mtp

    context = {}
    names = ["mtp.layers.0.self_attn.attn", "mtp.layers.1.self_attn.attn"]

    def upstream_init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        layers = [_decoder_layer("full_attention", True, name) for name in names]
        for layer in layers:
            context[layer.self_attn.attn.layer_name] = layer.self_attn.attn
        self.model = SimpleNamespace(mtp_start_layer_idx=24, layers=layers)

    monkeypatch.setattr(qwen3_5_mtp.Qwen3_5MTP, "__init__", upstream_init)
    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=context)
    )

    drafter = qwen3_5.Qwen3_5MTP(vllm_config=vllm_config)

    renamed = ["mtp.layers.24.self_attn.attn", "mtp.layers.25.self_attn.attn"]
    assert list(context) == renamed
    for layer, name in zip(drafter.model.layers, renamed, strict=True):
        assert layer.self_attn.attn.layer_name == name
        assert context[name] is layer.self_attn.attn
        assert type(layer.mlp) is Qwen3NextSparseMoeBlock
