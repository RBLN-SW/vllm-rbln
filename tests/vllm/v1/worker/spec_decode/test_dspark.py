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

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vllm_rbln.v1.worker.spec_decode.dflash.speculator as dflash_module
import vllm_rbln.v1.worker.spec_decode.dspark.speculator as dspark_module
from tests.vllm.v1.worker.spec_decode.test_dflash import _speculator, _write
from vllm_rbln.v1.worker.input_stager import InputStager
from vllm_rbln.v1.worker.spec_decode import init_speculator
from vllm_rbln.v1.worker.spec_decode.dspark.speculator import DSparkSpeculator


def test_mrv2_dispatch_resolves_dspark(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    seen: dict = {}

    def initialize(self, vllm_config, req_states, device):
        seen.update(config=vllm_config, states=req_states, device=device)

    monkeypatch.setattr(DSparkSpeculator, "__init__", initialize)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            speculator_config=object.__new__(DSparkSpeculatorConfig), method="dspark"
        )
    )
    state = object()
    result = init_speculator(config, torch.device("cpu"), state)
    assert isinstance(result, DSparkSpeculator)
    assert seen == dict(config=config, states=state, device=torch.device("cpu"))


@pytest.mark.parametrize("anchor", [True, False])
def test_dspark_uses_its_loader_and_anchor_setting(monkeypatch, anchor):
    speculator = object.__new__(DSparkSpeculator)
    speculator.vllm_config = object()
    speculator.speculative_config = SimpleNamespace(
        enable_adaptive_verification=False,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(sample_from_anchor=anchor)
        ),
    )
    draft, target = object(), object()
    seen = []

    def load(target, config):
        seen.append((target, config))
        return draft

    monkeypatch.setattr(dspark_module, "load_dspark_model", load)
    speculator._validate_draft_model = lambda model: seen.append(model)
    assert speculator.load_draft_model(target, set()) is draft
    assert speculator.sample_from_anchor == anchor
    assert seen == [(target, speculator.vllm_config), draft]


def test_dspark_refuses_adaptive_verification_before_loading():
    speculator = object.__new__(DSparkSpeculator)
    speculator.speculative_config = SimpleNamespace(enable_adaptive_verification=True)
    with pytest.raises(NotImplementedError, match="adaptive verification"):
        speculator.load_draft_model(None, set())


@pytest.mark.parametrize("target_kind", ["muse", "text", "wrapped"])
@pytest.mark.parametrize("weights", ["shared", "own", "reduced-head"])
def test_loader_preserves_target_structure_and_draft_weights(
    monkeypatch, tmp_path, target_kind, weights
):
    from vllm.model_executor import model_loader
    from vllm.model_executor.models import muse_glimmer
    from vllm.v1.worker.gpu.spec_decode import utils as spec_utils
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    from vllm_rbln.models.muse_glimmer.model import MuseGlimmerForCausalLM

    output_vocab = 64 if weights == "reduced-head" else 128
    config = _dspark_config(
        tmp_path,
        target_kind="muse" if target_kind == "muse" else "qwen3",
        output_vocab=output_vocab,
    )

    inner = muse_glimmer.MuseGlimmerModel.__new__(muse_glimmer.MuseGlimmerModel)
    torch.nn.Module.__init__(inner)
    inner.embed_tokens = torch.nn.Embedding(128, 128)
    inner.embed_norm = torch.nn.Identity()
    if target_kind == "muse":
        target = MuseGlimmerForCausalLM.__new__(MuseGlimmerForCausalLM)
        torch.nn.Module.__init__(target)
        target._language_model_names = ["model"]
        target.configure_mm_token_handling(128, [128, 129])
    else:
        target = torch.nn.Module()
    target.model = inner
    target.lm_head = torch.nn.Linear(128, 128, bias=False)
    language_model = inner if target_kind == "muse" else target
    if target_kind == "wrapped":
        wrapper = torch.nn.Module()
        wrapper.language_model = target
        wrapper.get_language_model = lambda: language_model
        target = wrapper
    target_parameters = dict(target.named_parameters())
    image_embedding = torch.ones(1, 128)
    input_ids = torch.tensor([3, 128, 5])
    is_image = torch.tensor([False, True, False])
    if target_kind == "muse":
        before = target.embed_input_ids(
            input_ids, [image_embedding], is_multimodal=is_image
        )

    draft = torch.nn.Module()
    draft.model = torch.nn.Module()
    draft.model.embed_tokens = torch.nn.Embedding(128, 128)
    draft.lm_head = torch.nn.Linear(128, output_vocab, bias=False)
    draft.has_own_embed_tokens = draft.has_own_lm_head = weights == "own"
    own_embed, own_head = draft.model.embed_tokens, draft.lm_head
    layer = torch.nn.Module()
    layer.self_attn = torch.nn.Module()
    layer.self_attn.attention_sink_bias = None
    layer.self_attn.attn = SimpleNamespace(kv_cache_dtype="auto")
    draft.model.layers = torch.nn.ModuleList([layer])
    monkeypatch.setattr(model_loader, "get_model", lambda **kw: draft)
    for module in (spec_utils, eagle_utils):
        monkeypatch.setattr(
            module, "get_pp_group", lambda: SimpleNamespace(world_size=1)
        )

    speculator = object.__new__(DSparkSpeculator)
    speculator.vllm_config = config
    speculator.speculative_config = config.speculative_config
    assert speculator.load_draft_model(target, set()) is draft
    expected_embed = own_embed if weights == "own" else inner.embed_tokens
    head_owner = target.language_model if target_kind == "wrapped" else target
    expected_head = head_owner.lm_head if weights == "shared" else own_head
    assert draft.model.embed_tokens is expected_embed
    assert draft.lm_head is expected_head
    current_parameters = dict(target.named_parameters())
    assert current_parameters.keys() == target_parameters.keys()
    assert all(
        current_parameters[name] is value for name, value in target_parameters.items()
    )
    if target_kind != "text":
        assert target.get_language_model() is language_model
    assert not hasattr(inner, "model")
    if target_kind == "muse":
        after = target.embed_input_ids(
            input_ids, [image_embedding], is_multimodal=is_image
        )
        torch.testing.assert_close(after, before)
        torch.testing.assert_close(after[1:2], image_embedding)
        torch.testing.assert_close(
            after[~is_image], inner.embed_input_ids(input_ids[~is_image])
        )


def test_markov_conditions_on_target_ids_and_maps_output_once(monkeypatch):
    speculator = object.__new__(DSparkSpeculator)
    speculator.num_speculative_steps = 3
    speculator.d2t = np.array([2, 3, 4, 5])
    seen = []

    def embed(previous):
        seen.append(previous.tolist())
        return previous

    speculator.model = SimpleNamespace(
        compute_draft_logits=lambda h: torch.zeros(len(h), 4),
        markov_embed=embed,
        markov_bias=lambda prev: torch.nn.functional.one_hot(
            (prev // 2) % 4, 4
        ).float(),
        map_draft_to_target=lambda ids: ids + torch.tensor(speculator.d2t)[ids],
    )
    monkeypatch.setattr(torch.ops.rbln, "argmax", lambda x: x.argmax(-1))
    ids = speculator._draft_token_ids(
        torch.zeros(6, 4), torch.tensor([[2, 0, 0], [6, 0, 0]])
    )
    assert seen == [[2, 6], [4, 8], [6, 2]]
    assert ids.tolist() == [1, 2, 3, 3, 0, 1]
    assert speculator._to_target_ids(ids, 6).tolist() == [4, 6, 8, 8, 2, 4]


@pytest.mark.parametrize("anchor", [True, False])
def test_query_rows_follow_anchor_or_fill_in_layout(monkeypatch, anchor):
    speculator = _speculator(k=3)
    speculator.sample_from_anchor = anchor
    speculator.num_query_per_req = 3 + int(not anchor)
    speculator.vllm_config = None
    speculator.device = "cpu"
    speculator.d2t = None
    speculator.mask_token_id = 99
    speculator.attn_groups = []
    speculator.block_tables = SimpleNamespace(gather_block_tables=lambda *a: ())
    speculator.kv_caches = lambda: SimpleNamespace(bases=None)
    speculator._step_padding = lambda n, q, **kwargs: (2, {})
    speculator.input_stager = InputStager(torch.device("cpu"))
    seen: dict = {}

    def query(input_ids, positions, rows):
        seen.update(
            ids=input_ids.tolist(), positions=positions.tolist(), rows=rows.tolist()
        )
        return rows

    speculator.query_pass = query
    monkeypatch.setattr(dflash_module, "build_attn_metadata", lambda *a: {})
    monkeypatch.setattr(dflash_module, "stage_attn_metadata", lambda *a: None)
    monkeypatch.setattr(
        dflash_module, "set_forward_context", lambda *a, **k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dflash_module, "build_kv_cache_forward_context_kwargs", lambda b: {}
    )
    result = speculator._run_query_pass(
        np.array([0]), np.array([5]), np.array([7]), False
    )
    width = speculator.num_query_per_req
    offset = int(not anchor)
    assert seen["ids"][0] == [7] + [99] * (width - 1)
    assert seen["positions"][0] == list(range(5, 5 + width))
    assert seen["rows"] == [offset + r * width + c for r in range(2) for c in range(3)]
    assert result.tolist() == list(range(offset, offset + 3))


def test_context_write_skips_reclaimed_window_pages():
    cache = _write(_speculator(), [0, 0, 0, 0], [2, 3, 4, 5], [[0, 6, 0, 0]])
    assert not cache[0].any()
    assert cache[6, 0, 0, 0, :2, 0].tolist() == [3.0, 4.0]


@pytest.mark.parametrize("block", [512, 1024, 8192])
def test_minimax_and_draft_kernel_blocks_remain_compatible(monkeypatch, block):
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        SlidingWindowSpec,
    )
    from vllm.v1.worker.utils import AttentionGroup, prepare_kernel_block_sizes

    from tests.vllm.vllm_config import make_vllm_config
    from vllm_rbln.models.minimax_m3.attention import (
        RBLNMiniMaxM3IndexerBackend,
        RBLNMiniMaxM3SparseBackend,
    )
    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionBackend,
    )

    cfg = make_vllm_config(
        max_model_len=32768, block_size=block, enable_prefix_caching=True
    )
    cfg.cache_config.kv_cache_layout = "LBNHC"
    common = dict(block_size=block, dtype=torch.bfloat16, head_size=128)
    main = FullAttentionSpec(**common, num_kv_heads=4)
    indexer = FullAttentionSpec(**common, num_kv_heads=1, head_size_v=0)
    draft = SlidingWindowSpec(**common, num_kv_heads=8, sliding_window=1024)
    specs = {f"main.{i}": main for i in range(60)}
    specs.update({f"indexer.{i}": indexer for i in range(3, 60)})
    specs.update({f"draft.{i}": draft for i in range(6)})
    groups = get_kv_cache_groups(cfg, specs)
    backends = {
        "main": RBLNMiniMaxM3SparseBackend,
        "indexer": RBLNMiniMaxM3IndexerBackend,
        "draft": RBLNFlashAttentionBackend,
    }
    attn_groups = [
        [
            AttentionGroup(
                backends[g.layer_names[0].split(".")[0]],
                g.layer_names,
                g.kv_cache_spec,
                gid,
            )
        ]
        for gid, g in enumerate(groups)
    ]
    from vllm_rbln.models.minimax_m3.model import MiniMaxM3ModelState
    from vllm_rbln.v1.worker.model_states.interface import ModelState

    cache = KVCacheConfig(64, [], groups)

    def init_backend(self, config):
        sizes = prepare_kernel_block_sizes(config, attn_groups)
        for gid, group_list in enumerate(attn_groups):
            for group in group_list:
                group.create_metadata_builders(
                    cfg, torch.device("cpu"), kernel_block_size=sizes[gid]
                )
        return attn_groups, None, sizes

    monkeypatch.setattr(ModelState, "init_attn_backend", init_backend)
    state = object.__new__(MiniMaxM3ModelState)
    state.vllm_config = cfg
    state.device = torch.device("cpu")
    _, _, sizes = state.init_attn_backend(cache)
    target_sizes = {
        sizes[gid]
        for gid, group in enumerate(groups)
        if not group.layer_names[0].startswith("draft.")
    }
    assert len(target_sizes) == 1, [
        (g.layer_names[0], g.kv_cache_spec.block_size, size)
        for g, size in zip(groups, sizes)
    ]
    from tests.vllm.v1.attention.utils import (
        build_metadata,
        make_common_attn_metadata,
    )

    widths = set()
    for gid, group_list in enumerate(attn_groups):
        if groups[gid].layer_names[0].startswith("draft."):
            continue
        expected = (cfg.model_config.max_model_len + sizes[gid] - 1) // sizes[gid]
        table = torch.arange(expected + 3).view(1, -1)
        common_metadata = make_common_attn_metadata(
            num_reqs=1,
            query_start_loc=torch.tensor([0, 1]),
            seq_lens=torch.tensor([1]),
            block_table_tensor=table,
        )
        metadata = build_metadata(
            group_list[0].get_metadata_builder(),
            common_metadata,
            torch.tensor([[0]]),
            batch_pad=1,
            is_prefill=False,
        )
        assert metadata.block_tables.shape[-1] == expected
        assert common_metadata.block_table_tensor.shape[-1] == expected + 3
        widths.add(metadata.block_tables.shape[-1])
    assert len(widths) == 1


@pytest.mark.parametrize("causal", [False, True])
def test_draft_metadata_uses_its_causality_without_mutating_target(causal):
    from vllm.v1.kv_cache_interface import FullAttentionSpec
    from vllm.v1.worker.utils import AttentionGroup

    from tests.vllm.vllm_config import make_vllm_config
    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionBackend,
    )

    cfg = make_vllm_config(max_model_len=32, block_size=16)
    target, draft = torch.nn.Module(), torch.nn.Module()
    cfg.compilation_config.static_forward_context = {"target": target, "draft": draft}
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    group = AttentionGroup(RBLNFlashAttentionBackend, ["target", "draft"], spec, 0)
    group.create_metadata_builders(cfg, torch.device("cpu"))
    original = group.get_metadata_builder()
    speculator = _speculator()
    speculator.causal = causal
    speculator.vllm_config = cfg
    speculator.device = torch.device("cpu")
    speculator.model = SimpleNamespace(
        modules=lambda: [draft], get_draft_kv_cache_layer_names=lambda: ["draft"]
    )
    speculator.set_attn(
        [[group]],
        None,
        lambda: None,
        None,
        lambda: None,
        None,
        SimpleNamespace(supports_mm_inputs=False),
    )
    draft_group = speculator.attn_groups[0][0]
    assert draft_group.layer_names == ["draft"]
    assert draft_group.get_metadata_builder().is_causal == causal
    assert group.layer_names == ["target", "draft"]
    assert group.get_metadata_builder() is original and original.is_causal


def test_projection_buckets_own_separate_input_buffers():
    speculator = _speculator(k=2)
    speculator.device = torch.device("cpu")
    speculator.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32)
    )
    speculator.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(dflash_config={"mask_token_id": 7})
        )
    )
    speculator.model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=4),
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(
                        qkv_proj=SimpleNamespace(weight=torch.zeros(12, 4))
                    )
                )
            ]
        ),
    )
    speculator.compile_graphs(lambda fn: fn)
    small, large = speculator.proj_buckets
    assert speculator.proj_states[small].shape == (small, 4)
    assert speculator.proj_states[large].shape == (large, 4)
    assert (
        speculator.proj_states[small].data_ptr()
        != speculator.proj_states[large].data_ptr()
    )
    assert (
        speculator.proj_positions[small].data_ptr()
        != speculator.proj_positions[large].data_ptr()
    )


def _dspark_config(tmp_path, *, anchor=True, target_kind="qwen3", output_vocab=128):
    from transformers import Qwen3Config
    from transformers.models.muse_glimmer.configuration_muse_glimmer import (
        MuseGlimmerConfig,
        MuseGlimmerTextConfig,
        MuseGlimmerVisionConfig,
    )
    from vllm.engine.arg_utils import EngineArgs

    target, draft = tmp_path / "target", tmp_path / "draft"
    common = dict(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
    )
    steps = 15 if target_kind == "muse" else 3
    if target_kind == "muse":
        MuseGlimmerConfig(
            architectures=["MuseGlimmerForCausalLM"],
            text_config=MuseGlimmerTextConfig(
                sliding_window=16,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
                **common,
            ),
            vision_config=MuseGlimmerVisionConfig(
                hidden_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                intermediate_size=128,
            ),
        ).save_pretrained(target)
    else:
        Qwen3Config(architectures=["Qwen3ForCausalLM"], **common).save_pretrained(
            target
        )
    Qwen3Config(
        architectures=["Qwen3DSparkModel"],
        draft_vocab_size=output_vocab,
        sample_from_anchor=anchor,
        markov_rank=32,
        block_size=steps,
        dflash_config={
            "mask_token_id": 127,
            "target_layer_ids": [0, 1],
            "causal": True,
        },
        **common,
    ).save_pretrained(draft)
    return EngineArgs(
        model=str(target),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=128,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        block_size=16,
        additional_config={"prefill_chunk_size": [128]},
        speculative_config={
            "method": "dspark",
            "model": str(draft),
            "num_speculative_tokens": steps,
            "draft_sample_method": "greedy",
        },
    ).create_engine_config()


@pytest.mark.parametrize("anchor", [True, False])
@pytest.mark.parametrize("target_kind", ["qwen3", "muse"])
def test_real_dspark_config_reaches_the_mrv2_speculator(tmp_path, anchor, target_kind):
    from vllm_rbln.v1.worker.states import RequestState

    cfg = _dspark_config(tmp_path, anchor=anchor, target_kind=target_kind)
    steps = 15 if target_kind == "muse" else 3
    result = init_speculator(
        cfg, torch.device("cpu"), RequestState(2, 128, 128, torch.device("cpu"))
    )
    assert isinstance(result, DSparkSpeculator)
    assert cfg.speculative_config.method == "dspark"
    assert cfg.speculative_config.speculator_config.num_lookahead_tokens == steps + int(
        not anchor
    )
    assert cfg.scheduler_config.max_num_scheduled_tokens == 128
