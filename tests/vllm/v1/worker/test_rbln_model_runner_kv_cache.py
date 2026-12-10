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

# KV cache initialization on a real runner: the backend-driven base/view split
# and the per-group attention metadata over it. test_kv_cache_bindings.py covers
# the consumer of those recipes; this is the producer.

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig
from vllm.config import set_current_vllm_config
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec, SlidingWindowSpec

import vllm_rbln.v1.worker.rbln_model_runner as mr
from tests.vllm.v1.worker.utils import BLOCK_SIZE, make_kv_cache_config, schedule_new
from vllm_rbln.forward_context import set_forward_context
from vllm_rbln.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    RBLNGDNBlockAuxCache,
    RBLNQwenGatedDeltaNetAttention,
)
from vllm_rbln.v1.attention.backends.flash_attention import RBLNFlashAttentionMetadata
from vllm_rbln.v1.attention.backends.gdn_attn import RBLNGDNAttentionMetadata
from vllm_rbln.v1.attention.backends.glm5_next import RBLNGlm5NextIndexerBackend
from vllm_rbln.v1.attention.backends.mla.indexer import RBLNDeepseekV32IndexerBackend
from vllm_rbln.v1.attention.indexer_kv_dtype import is_fp8_rbln_indexer
from vllm_rbln.v1.attention.kv_cache_bindings import (
    KVCacheViewInfo,
    kv_cache_tensor_key,
    materialize_kv_cache_view,
    resolve_kv_cache,
)
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec

pytestmark = pytest.mark.use_device


@pytest.mark.usefixtures("cr13")
@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("sub_block_cache", [False, True])
@pytest.mark.parametrize(
    "backend, cache_dtype, indexer_kv_dtype, chunks, rejected",
    [
        (RBLNDeepseekV32IndexerBackend, "fp8", "auto", [96], True),
        (RBLNDeepseekV32IndexerBackend, "fp8", "auto", [64, 96], True),
        (RBLNDeepseekV32IndexerBackend, "fp8", "auto", [96, 128], True),
        (RBLNDeepseekV32IndexerBackend, "fp8", "auto", [64, 96, 128], True),
        (RBLNDeepseekV32IndexerBackend, "fp8_e4m3", "auto", [96], True),
        (RBLNDeepseekV32IndexerBackend, "fp8", "auto", [128], False),
        (RBLNDeepseekV32IndexerBackend, "fp8", "auto", [64, 128], False),
        (RBLNDeepseekV32IndexerBackend, "auto", "auto", [96], False),
        # The check follows the indexer dtype, not --kv-cache-dtype.
        (RBLNDeepseekV32IndexerBackend, "auto", "fp8", [96], True),
        (RBLNDeepseekV32IndexerBackend, "fp8", "bf16", [96], False),
        (RBLNGlm5NextIndexerBackend, "fp8", "auto", [64, 96], False),
        (RBLNGlm5NextIndexerBackend, "fp8", "auto", [96, 128], False),
    ],
)
def test_indexer_prefill_block_alignment(
    make_model_runner,
    monkeypatch,
    backend,
    cache_dtype,
    indexer_kv_dtype,
    chunks,
    rejected,
    prefix_caching,
    sub_block_cache,
):
    runner = make_model_runner(
        init_kv_cache=False,
        kv_cache_dtype=cache_dtype,
        attention_config={"indexer_kv_dtype": indexer_kv_dtype},
        enable_prefix_caching=prefix_caching,
        additional_config={
            "prefill_chunk_size": chunks,
            "enable_sub_block_cache": sub_block_cache,
        },
    )
    layer = runner.compilation_config.static_forward_context["layer.0"]
    monkeypatch.setattr(layer, "get_attn_backend", lambda: backend)
    glm = backend is RBLNGlm5NextIndexerBackend
    spec = MLAAttentionSpec(
        block_size=1024,
        num_kv_heads=1,
        head_size=128,
        dtype=(
            torch.float8_e4m3fn
            if not glm
            and is_fp8_rbln_indexer(cache_dtype, runner.vllm_config.attention_config)
            else torch.bfloat16
        ),
        tokens_per_state=4 if glm else 1,
    )
    config = make_kv_cache_config(runner, spec=spec)
    with (
        pytest.raises(ValueError, match="FP8 DSA indexer scale cache")
        if rejected
        else nullcontext()
    ):
        runner.initialize_kv_cache(config)
        assert runner._kernel_block_sizes == [1024]


def _one_group_two_layers(make_model_runner):
    """A runner whose single KV cache group holds two layers, so they share one
    allocation -- the only shape in which the deduplicated bindings turn on."""
    runner = make_model_runner(layers=("layer.0", "layer.1"), init_kv_cache=False)
    runner.initialize_kv_cache(
        make_kv_cache_config(runner, groups=[("layer.0", "layer.1")])
    )
    return runner


def _attention_and_gdn(make_model_runner, tmp_path, block_size, attention, gdn):
    """A runner with a full-attention layer and a GatedDeltaNet layer, a group
    each, the state declared as that attention's KV block. Returns it with the
    cache config to initialize it from."""
    LlamaConfig(
        hidden_size=1024,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=8192,
        architectures=["LlamaForCausalLM"],
    ).save_pretrained(tmp_path)
    config = EngineArgs(
        model=str(tmp_path),
        dtype="bfloat16",
        block_size=block_size,
        max_model_len=8192,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enable_chunked_prefill=True,
    ).create_engine_config()
    runner = make_model_runner(
        vllm_config=config, layers=(attention, gdn), init_kv_cache=False
    )
    layer = object.__new__(RBLNQwenGatedDeltaNetAttention)
    runner.compilation_config.static_forward_context[gdn] = layer
    cache_config = make_kv_cache_config(
        runner, groups=[(attention,), (gdn,)], num_blocks=4, block_size=block_size
    )
    attention_spec = cache_config.kv_cache_groups[0].kv_cache_spec
    cache_config.kv_cache_groups[1].kv_cache_spec = MambaSpec(
        block_size=config.model_config.max_model_len,
        shapes=((2, 4, 1, block_size, 256),),
        dtypes=(torch.bfloat16,),
        page_size_padded=attention_spec.page_size_bytes,
        mamba_type=layer.mamba_type,
    )
    return runner, cache_config


class TestReshapeKVCacheTensors:
    @pytest.mark.parametrize("block_size", [256, 384, 1024])
    def test_padded_gdn_keeps_shared_kv_view(
        self, make_model_runner, tmp_path, block_size
    ):
        runner, cache_config = _attention_and_gdn(
            make_model_runner, tmp_path, block_size, "layer.0", "layer.1"
        )
        runner.initialize_kv_cache(cache_config)
        context = runner.compilation_config.static_forward_context
        state_spec = cache_config.kv_cache_groups[1].kv_cache_spec
        assert len(runner.kv_cache_bases) == 1
        info = runner.kv_cache_view_infos[runner.kv_cache_positions["layer.1"]]
        state = materialize_kv_cache_view(runner.kv_cache_bases, info)
        assert tuple(state.shape) == (4, *state_spec.shapes[0])
        assert kv_cache_tensor_key(state) == kv_cache_tensor_key(
            context["layer.0"].kv_cache
        )
        assert state.stride(0) * state.element_size() == state_spec.page_size_bytes
        assert state_spec.real_page_size_bytes == state_spec.page_size_bytes

    # Technique from upstream's test_kv_cache_stride_order: drive the real
    # backend rather than a fake, so the assertions hold for the backend in use.
    def test_backend_stride_order_permutes_base_but_not_the_view(
        self, make_model_runner, monkeypatch
    ):
        runner = make_model_runner()
        config = runner.kv_cache_config
        raw = runner._allocate_kv_cache_tensors(config)
        kernel_block_sizes = runner._kernel_block_sizes

        caches, _, infos, _ = runner._reshape_kv_cache_tensors(
            config, raw, kernel_block_sizes
        )
        semantic_shape = tuple(caches["layer.0"].shape)
        identity = tuple(range(len(semantic_shape)))
        assert caches["layer.0"].is_contiguous()
        assert infos["layer.0"].permute_order == identity

        # The K/V split outermost instead of blocks. vllm 0.30.0 dropped the
        # base declaration, so only the RBLN backends that want an order define
        # one; raising=False stands this backend up as one of them.
        order = (1, 0) + identity[2:]
        monkeypatch.setattr(
            runner.attn_groups[0][0].backend,
            "get_kv_cache_stride_order",
            staticmethod(lambda *args, **kwargs: order),
            raising=False,
        )
        caches, bases, infos, _ = runner._reshape_kv_cache_tensors(
            config, raw, kernel_block_sizes
        )

        permuted_shape = tuple(semantic_shape[i] for i in order)
        cache, base, info = caches["layer.0"], bases["layer.0"], infos["layer.0"]

        # The layer still sees the semantic shape; only the allocation moved.
        assert tuple(cache.shape) == semantic_shape
        assert tuple(base.shape) == permuted_shape
        assert not cache.is_contiguous()

        # The view aliases the base, and the recorded recipe reproduces it.
        assert cache.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
        assert info.view_shape == permuted_shape
        assert info.permute_order == tuple(
            order.index(i) for i in range(len(semantic_shape))
        )


class TestKVCacheBaseBindings:
    def test_disabled_when_no_layers_share_an_allocation(self, make_model_runner):
        # One base per layer means the indirection buys nothing, so the runner
        # drops it and the eager per-layer cache list is used instead.
        runner = make_model_runner()
        assert runner.kv_cache_bases == []
        assert runner.kv_cache_view_infos == []

    def test_a_shared_buffer_is_bound_in_the_full_attention_shape(
        self, make_model_runner
    ):
        # A sliding-window layer ahead of a full-attention one on one buffer, its
        # kernel on its window: the two views differ, and the graph input must
        # be the full-attention layer's, the one the static address names.
        window = BLOCK_SIZE // 4
        runner = make_model_runner(
            layers=("layer.0", "layer.1"),
            init_kv_cache=False,
        )
        full = make_kv_cache_config(runner).kv_cache_groups[0].kv_cache_spec
        sliding = SlidingWindowSpec(
            block_size=full.block_size,
            num_kv_heads=full.num_kv_heads,
            head_size=full.head_size,
            dtype=full.dtype,
            sliding_window=window,
        )
        runner.initialize_kv_cache(
            make_kv_cache_config(
                groups=[("layer.0",), ("layer.1",)], specs=[sliding, full]
            )
        )
        window_info, full_info = runner.kv_cache_view_infos
        assert window_info.view_shape != full_info.view_shape
        assert [tuple(b.shape) for b in runner.kv_cache_bases] == [full_info.view_shape]

    @pytest.mark.parametrize("drafter_shares", [True, False])
    def test_the_bound_shape_follows_whether_a_drafter_shares_the_kv(
        self, make_model_runner, drafter_shares
    ):
        # The same buffer, read by a drafter layer too: bound as the sliding-window
        # layer views it, so the full-attention layer is copied whole on a hit.
        # A drafter with its own KV leaves the full-attention binding alone.
        runner = make_model_runner(
            layers=("layer.0", "layer.1", "draft.0"),
            init_kv_cache=False,
        )
        if drafter_shares:
            context = runner.compilation_config.static_forward_context
            context["draft.0"].kv_sharing_target_layer_name = "layer.0"
        runner.drafter = object.__new__(mr.RBLNEagleProposer)
        runner.drafter._draft_attn_layer_names = {"draft.0"}
        # Only its layer names matter here, not its attention metadata.
        runner.drafter.initialize_attn_backend = lambda *args: None
        assert ("draft.0" in runner.get_kv_cache_spec()) != drafter_shares
        full = runner.get_kv_cache_spec()["layer.1"]
        sliding = SlidingWindowSpec(
            block_size=full.block_size,
            num_kv_heads=full.num_kv_heads,
            head_size=full.head_size,
            dtype=full.dtype,
            sliding_window=BLOCK_SIZE // 4,
        )
        full_group = ("layer.1",) if drafter_shares else ("layer.1", "draft.0")
        runner.initialize_kv_cache(
            make_kv_cache_config(
                groups=[("layer.0",), full_group], specs=[sliding, full]
            )
        )
        infos = dict(zip(runner.kv_cache_names, runner.kv_cache_view_infos))
        assert infos["layer.0"].view_shape != infos["layer.1"].view_shape
        bound = infos["layer.0" if drafter_shares else "layer.1"].view_shape
        assert {tuple(b.shape) for b in runner.kv_cache_bases} == {bound}
        assert runner.kv_cache_whole_block_copy == (
            {"layer.1"} if drafter_shares else set()
        )


class TestSubBlockSettingAtKvInit:
    def test_a_sub_block_setting_is_refused_before_warm_up(self, make_model_runner):
        # The scheduler refuses it too, but only once warm-up has run.
        runner = make_model_runner(
            init_kv_cache=False,
            additional_config={"enable_sub_block_cache": False, "sub_block_size": 16},
        )
        with pytest.raises(ValueError, match="enable_sub_block_cache=False"):
            runner.initialize_kv_cache(make_kv_cache_config(runner))


@pytest.mark.parametrize("window", [8, 128])
def test_fixed_state_survives_attention_pool_resize(make_model_runner, window):
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec

    from vllm_rbln.model_executor.models.deepseek_v4 import RBLNDeepseekV4WindowCache
    from vllm_rbln.v1.kv_cache import RBLNFixedKVCacheTensor
    from vllm_rbln.v1.worker.dynamic_kv_sizer import kv_cache_config_at

    runner = make_model_runner(init_kv_cache=False)
    cache = RBLNDeepseekV4WindowCache(
        "layer.1", window, 768, torch.uint8, max(64, window)
    )
    spec = cache.get_kv_cache_spec(runner.vllm_config)
    config = make_kv_cache_config(runner)
    extent = spec.num_state_slots * spec.page_size_bytes
    total = config.kv_cache_tensors[0].size + extent
    config.kv_cache_tensors.append(
        RBLNFixedKVCacheTensor(
            size=total,
            layers=["layer.1"],
            layer_stride=extent,
            block_stride=spec.page_size_bytes,
            offset=config.kv_cache_tensors[0].size,
        )
    )
    config.kv_cache_tensors[0].size = total
    config.kv_cache_groups.append(KVCacheGroupSpec(["layer.1"], spec))
    runner.initialize_kv_cache(config)
    before = runner.fixed_kv_cache_tensors["layer.1"]
    assert cache.kv_cache.shape == (spec.num_state_slots, spec.block_size, 768)
    assert runner._kernel_block_sizes[1] == spec.block_size
    assert (
        runner.input_batch.block_table[1].get_cpu_tensor().shape[1]
        == (runner.max_model_len + spec.block_size - 1) // spec.block_size
    )
    assert set(runner.kv_cache_allocations.values()) == {"layer.0"}
    assert not getattr(cache.kv_cache, "_dynamo_dynamic_indices", set())

    resized = kv_cache_config_at(config, 2 * config.num_blocks)
    runner.initialize_kv_cache_tensors(resized, runner._kernel_block_sizes)
    assert runner.fixed_kv_cache_tensors["layer.1"] is before
    assert cache.kv_cache.shape == (spec.num_state_slots, spec.block_size, 768)
    assert set(runner.kv_cache_allocations.values()) == {"layer.0"}
    assert runner.kv_caches[0].shape[0] == resized.num_blocks


class TestCachePositionsFollowCacheOrder:
    """Lookup uses the rank-local order even with variable cache counts."""

    @staticmethod
    def _bind(make_model_runner, names):
        runner = make_model_runner(layers=names, init_kv_cache=False)
        ctx = runner.compilation_config.static_forward_context

        runner.initialize_kv_cache(make_kv_cache_config(runner, groups=[names]))

        positions = runner.kv_cache_positions
        # Whatever the index, it must reach the layer's own bound cache.
        for name in names:
            assert runner.kv_caches[positions[name]] is ctx[name].kv_cache
        return runner

    def test_minimax_m3_dense_layers_own_no_indexer_cache(self, make_model_runner):
        names = (
            "model.layers.0.self_attn.attn",  # dense: K/V only
            "model.layers.1.self_attn.attn",  # sparse: K/V ...
            "model.layers.1.self_attn.attn.indexer",  # ... and the indexer keys
            "model.layers.2.self_attn.attn",  # dense again
        )
        runner = self._bind(make_model_runner, names)
        assert runner.kv_cache_names == list(names)
        assert runner.kv_cache_positions == {name: i for i, name in enumerate(names)}

    def test_draft_alias_uses_the_target_allocation(self, make_model_runner):
        target = "model.layers.12.self_attn.attn"
        draft = "draft.layers.0.self_attn.attn"
        runner = make_model_runner(layers=(target, draft), init_kv_cache=False)
        context = runner.compilation_config.static_forward_context
        context[draft].kv_sharing_target_layer_name = target
        assert draft not in runner.get_kv_cache_spec()

        runner.initialize_kv_cache(make_kv_cache_config(runner, groups=[(target,)]))

        cache = context[target].kv_cache
        assert context[draft].kv_cache is cache
        assert runner.kv_cache_names == [draft, target]
        assert runner.kv_caches[runner.kv_cache_positions[draft]] is cache
        assert runner.kv_cache_allocations == {kv_cache_tensor_key(cache): target}

    def test_dsa_fp8_keeps_three_caches_per_layer_in_order(self, make_model_runner):
        # DeepSeek-V3.2 / A.X-K3 under KV8: MLA latent, indexer keys, and the
        # indexer's fp16 scale cache.
        names = tuple(
            f"model.layers.{layer}.self_attn.{module}"
            for layer in (0, 1)
            for module in ("attn", "indexer.k_cache", "indexer.k_cache.scale_cache")
        )
        runner = self._bind(make_model_runner, names)
        assert runner.kv_cache_names == list(names)
        assert runner.kv_cache_positions == {name: i for i, name in enumerate(names)}

    @pytest.mark.parametrize("last_stage", [False, True])
    def test_mtp_layer_sits_after_the_target_layers(
        self, make_model_runner, last_stage
    ):
        from tests.vllm.v1.worker.utils import make_runner_config

        config = make_runner_config()
        num_layers = config.model_config.get_total_num_hidden_layers()
        start = num_layers - 2 if last_stage else 0
        names = (
            f"model.layers.{start}.self_attn.attn",
            f"model.layers.{start + 1}.self_attn.attn",
            # An MTP / nextn layer is named past the target's layer count.
            f"model.layers.{num_layers}.self_attn.attn",
        )
        runner = make_model_runner(
            vllm_config=config, layers=names, init_kv_cache=False
        )
        ctx = runner.compilation_config.static_forward_context
        runner.initialize_kv_cache(make_kv_cache_config(runner, groups=[names]))
        assert runner.kv_cache_names == list(names)
        assert runner.kv_cache_positions == {name: i for i, name in enumerate(names)}
        assert runner.kv_caches[2] is ctx[names[-1]].kv_cache


class TestBlockAuxKVCaches:
    def test_stock_mp_connector_accepts_multidimensional_owned_buffers(
        self, make_model_runner, monkeypatch
    ):
        module = pytest.importorskip("lmcache.integration.vllm.lmcache_mp_connector")
        connector = object.__new__(module.LMCacheMPConnector)
        registered: list = []
        connector.worker_adapter = SimpleNamespace(
            register_kv_caches=lambda caches, **kw: registered.append((caches, kw))
        )
        connector._dcp_size = 1
        connector.dispatcher = None
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: connector)
        runner = self._runner_with_aux(
            make_model_runner,
            monkeypatch,
            [RBLNBlockAuxSpec("layer.0", (3, 1, 128, 64), torch.bfloat16)],
        )
        connector._kv_cache_config = runner.kv_cache_config
        connector._vllm_config = runner.vllm_config
        runner.vllm_config.cache_config.kv_cache_layout = "LBHNC"
        runner.register_kv_caches_with_connector()
        ((caches, metadata),) = registered
        kernel_cache = runner.kv_caches[runner.kv_cache_names.index("layer.1")]
        assert kernel_cache.ndim == 5
        assert caches["layer.1"].shape == (kernel_cache.shape[0], 1, 3 * 128 * 64)
        assert caches["layer.1"].data_ptr() == kernel_cache.data_ptr()
        assert metadata["engine_group_infos"]

    def test_initialization_inventories_shared_main_and_aux_allocations(
        self, make_model_runner, monkeypatch
    ):
        runner = make_model_runner(layers=("layer.0", "layer.1"), init_kv_cache=False)
        context = runner.compilation_config.static_forward_context
        for i, owner in ((2, "layer.0"), (3, "layer.1")):
            RBLNGDNBlockAuxCache(f"layer.{i}", owner, (4, 64), torch.bfloat16)
        aux = {
            n: s
            for n, s in runner.get_kv_cache_spec().items()
            if isinstance(s, RBLNBlockAuxSpec)
        }
        config = make_kv_cache_config(
            runner, groups=[("layer.0",), ("layer.1",)], owned_specs=aux
        )
        runner.initialize_kv_cache(config)
        assert runner.kv_cache_allocations == {
            kv_cache_tensor_key(runner.kv_caches[0]): "layer.0",
            kv_cache_tensor_key(runner.kv_caches[2]): "layer.2",
        }

        old_allocations = runner.kv_cache_allocations.copy()
        replacement = make_kv_cache_config(
            runner, groups=[("layer.0",), ("layer.1",)], num_blocks=20, owned_specs=aux
        )
        runner.initialize_kv_cache_tensors(replacement, runner._kernel_block_sizes)
        assert list(runner.kv_cache_allocations.values()) == list(
            old_allocations.values()
        )
        assert runner.kv_cache_allocations.keys().isdisjoint(old_allocations)
        for key, name in runner.kv_cache_allocations.items():
            assert key == kv_cache_tensor_key(context[name].kv_cache)

    def test_connectors_register_only_the_transferred_aux_specs(
        self, make_model_runner, monkeypatch
    ):
        # The GLM-5.3 kinds: a conv ring, a tail ring that is not prefix-cacheable
        # but must still move, and a KDA draft only this engine's verify reads.
        registered: list = []
        connector = SimpleNamespace(
            register_kv_caches=registered.append,
            set_host_xfer_buffer_ops=lambda _op: None,
        )
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: connector)
        runner = self._runner_with_aux(
            make_model_runner,
            monkeypatch,
            [
                self._aux("layer.0"),
                self._aux("layer.0", prefix_cacheable=False),
                self._aux("layer.0", prefix_cacheable=False, verify_only=True),
            ],
        )
        assert set(runner.aux_kv_cache_specs) == {"layer.1", "layer.2", "layer.3"}
        runner.register_kv_caches_with_connector()
        assert [set(caches) for caches in registered] == [
            {"layer.0", "layer.1", "layer.2"}
        ]

    @pytest.mark.parametrize("strict_producer", [False, True])
    def test_a_strict_producer_does_not_allocate_a_verify_only_aux(
        self, make_model_runner, monkeypatch, strict_producer
    ):
        draft = self._aux("layer.0", verify_only=True)
        runner = self._runner_with_aux(
            make_model_runner,
            monkeypatch,
            [self._aux("layer.0"), draft],
            strict_producer=strict_producer,
        )
        if strict_producer:
            assert set(runner.aux_kv_cache_specs) == {"layer.1"}
            assert "layer.2" not in runner.kv_cache_names
            assert "layer.2" not in runner.kv_cache_positions
        else:
            assert set(runner.aux_kv_cache_specs) == {"layer.1", "layer.2"}
            assert runner.kv_cache_positions["layer.2"] == 2

    def _runner_with_aux(
        self, make_model_runner, monkeypatch, auxes, strict_producer=False
    ):
        """A runner whose `layer.{1..}` are `auxes`, KV cache initialized."""
        runner = make_model_runner(init_kv_cache=False)
        runner.is_strict_kv_producer = strict_producer
        for i, spec in enumerate(auxes, start=1):
            RBLNGDNBlockAuxCache(
                f"layer.{i}",
                spec.owner,
                spec.block_shape,
                spec.dtype,
                prefix_cacheable=spec.prefix_cacheable,
                verify_only=spec.verify_only,
            )
        aux = {
            n: s
            for n, s in runner.get_kv_cache_spec().items()
            if isinstance(s, RBLNBlockAuxSpec)
        }
        runner.initialize_kv_cache(
            make_kv_cache_config(
                runner,
                groups=[("layer.0",)],
                owned_specs=aux,
            )
        )
        return runner

    @staticmethod
    def _aux(
        owner,
        shape=(4, 64),
        dtype=torch.bfloat16,
        prefix_cacheable=True,
        verify_only=False,
    ):
        return RBLNBlockAuxSpec(
            owner,
            shape,
            dtype,
            prefix_cacheable=prefix_cacheable,
            verify_only=verify_only,
        )

    def _allocate(self, runner, config, monkeypatch, auxes, views=None):
        from copy import copy
        from dataclasses import replace

        from vllm.v1.core import kv_cache_utils

        from vllm_rbln.patches.owned_cache import attach_owned_caches

        monkeypatch.setattr(mr, "dynamic_kv_enabled", lambda _config: False)
        if views:
            group = config.kv_cache_groups[1]
            spec = group.kv_cache_spec
            group.kv_cache_spec = replace(
                spec,
                num_kv_heads=spec.num_kv_heads * 2,
                head_size=spec.head_size // 2,
                head_size_v=spec.head_size_v // 2,
            )
        engine = copy(runner.vllm_config)
        engine.cache_config = copy(engine.cache_config)
        engine.cache_config.num_gpu_blocks_override = config.num_blocks
        engine.cache_config.kv_cache_layout = "LBHNC"
        config = kv_cache_utils.get_kv_cache_config_from_groups(
            engine, attach_owned_caches(config.kv_cache_groups, auxes), 1 << 30
        )
        runner.aux_kv_cache_specs = auxes
        raw = runner._allocate_kv_cache_tensors(config)
        caches: dict = {}
        bases: dict = {}
        infos = {
            layer: KVCacheViewInfo(
                view_shape=(views or {}).get(layer, (config.num_blocks,))
            )
            for tensor in config.kv_cache_tensors
            for layer in tensor.layers
        }
        axes: dict = {}
        runner._reshape_owned_kv_caches(config, raw, caches, bases, infos, axes)
        return caches, infos, axes

    def test_owners_on_one_extent_share_by_ordinal(
        self, make_model_runner, monkeypatch
    ):
        # Two groups overlay one extent: their layers never hold one block at
        # once, so an owner's k-th aux cache of a kind shares the other's k-th.
        runner = make_model_runner(layers=("layer.0", "layer.1"), init_kv_cache=False)
        config = make_kv_cache_config(runner, groups=[("layer.0",), ("layer.1",)])
        caches, infos, axes = self._allocate(
            runner,
            config,
            monkeypatch,
            {
                "aux.0.a": self._aux("layer.0"),
                "aux.0.b": self._aux("layer.0"),
                "aux.1.a": self._aux("layer.1"),
                "aux.1.f": self._aux("layer.1", dtype=torch.float16),
            },
        )
        assert tuple(caches["aux.0.a"].shape) == (config.num_blocks, 4, 64)
        assert caches["aux.0.a"] is not caches["aux.0.b"]
        assert caches["aux.1.a"].data_ptr() == caches["aux.0.a"].data_ptr()
        assert caches["aux.1.f"].dtype == torch.float16
        assert infos["aux.1.f"].view_shape == (config.num_blocks, 4, 64)
        assert set(axes.values()) == {0}

    def test_owners_viewing_one_extent_differently_do_not_share(
        self, make_model_runner, monkeypatch
    ):
        # A sliding window views the extent in kernel blocks, a full layer in
        # cache blocks.
        runner = make_model_runner(layers=("layer.0", "layer.1"), init_kv_cache=False)
        config = make_kv_cache_config(runner, groups=[("layer.0",), ("layer.1",)])
        n = config.num_blocks
        caches, _, _ = self._allocate(
            runner,
            config,
            monkeypatch,
            {"aux.0": self._aux("layer.0"), "aux.1": self._aux("layer.1")},
            views={"layer.0": (2 * n, 8), "layer.1": (n, 16)},
        )
        assert caches["aux.0"] is not caches["aux.1"]

    def test_owners_on_distinct_extents_do_not_share(
        self, make_model_runner, monkeypatch
    ):
        runner = make_model_runner(layers=("layer.0", "layer.1"), init_kv_cache=False)
        config = make_kv_cache_config(runner, groups=[("layer.0", "layer.1")])
        caches, _, _ = self._allocate(
            runner,
            config,
            monkeypatch,
            {"aux.0": self._aux("layer.0"), "aux.1": self._aux("layer.1")},
        )
        assert caches["aux.0"] is not caches["aux.1"]


class TestHostBufferCopyOp:
    def test_the_registered_op_reads_the_axes_at_call_time(
        self, make_model_runner, monkeypatch
    ):
        # A host-staging connector moves blocks through the op registered here.
        # A dynamic-KV reallocation replaces `kv_cache_block_axes`, so an op
        # holding the dict it was registered with would keep copying by the
        # axes of a cache that no longer exists.
        captured: list = []
        seen: dict = {}
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(
            mr,
            "get_kv_transfer_group",
            lambda: SimpleNamespace(
                register_kv_caches=lambda _caches: None,
                set_host_xfer_buffer_ops=captured.append,
            ),
        )
        monkeypatch.setattr(
            mr, "copy_host_device_kv_blocks", lambda *a, **kw: seen.update(kw)
        )

        runner = make_model_runner(init_kv_cache=False)
        runner.initialize_kv_cache(make_kv_cache_config(runner, groups=[("layer.0",)]))
        runner.register_kv_caches_with_connector()
        runner.kv_cache_block_axes = {"layer.0": 1}
        captured[0]({}, {}, [], [], "h2d")

        assert seen == {"block_axes": {"layer.0": 1}}


class TestRegisterKvCachesWithConnector:
    """The connector is handed the storage the runner holds when it is called.

    Each cache goes out as the runner's own tensor, or as a view of it where
    connectors need another shape. The worker registers after
    `initialize_kv_cache` on a run that keeps that cache, and again after a
    dynamic-KV resize has rebuilt every tensor.
    """

    @staticmethod
    def _registrations(monkeypatch) -> list[dict]:
        registered: list[dict] = []
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(
            mr,
            "get_kv_transfer_group",
            lambda: SimpleNamespace(
                register_kv_caches=registered.append,
                set_host_xfer_buffer_ops=lambda _op: None,
            ),
        )
        return registered

    def test_the_caches_registered_are_the_ones_bound(
        self, make_model_runner, monkeypatch
    ):
        registered = self._registrations(monkeypatch)
        runner = make_model_runner(
            layers=("layer.0", "layer.1"),
            init_kv_cache=False,
            additional_config={"enable_sub_block_cache": False},
        )
        runner.initialize_kv_cache(
            make_kv_cache_config(runner, groups=[("layer.0", "layer.1")])
        )

        runner.register_kv_caches_with_connector()

        # In layer-index order: NIXL numbers its transfer regions by iteration
        # order, and the peer matches regions to layers by that same order.
        assert list(registered[0]) == runner.kv_cache_names
        assert [id(t) for t in registered[0].values()] == [
            id(t) for t in runner.kv_caches
        ]

    def test_layers_that_share_a_buffer_are_each_registered(
        self, make_model_runner, monkeypatch
    ):
        # One layer per group, so the groups overlay and both layers share one
        # buffer. A token-level connector addresses each layer through its own
        # view and group, so it needs both, not one per buffer.
        registered = self._registrations(monkeypatch)
        runner = make_model_runner(
            layers=("layer.0", "layer.1"),
            init_kv_cache=False,
            additional_config={"enable_sub_block_cache": False},
        )
        runner.initialize_kv_cache(
            make_kv_cache_config(runner, groups=[("layer.0",), ("layer.1",)])
        )
        assert runner.kv_caches[0].untyped_storage().data_ptr() == (
            runner.kv_caches[1].untyped_storage().data_ptr()
        )

        runner.register_kv_caches_with_connector()

        assert list(registered[0]) == runner.kv_cache_names
        assert [id(t) for t in registered[0].values()] == [
            id(t) for t in runner.kv_caches
        ]

    def test_a_flat_cache_is_registered_with_a_unit_trailing_dim(
        self, make_model_runner, monkeypatch
    ):
        # The DSA indexer's fp16 scale cache is allocated [num_blocks,
        # block_size]. Connectors read every per-token cache with a trailing
        # width, so they get a [num_blocks, block_size, 1] view of it; the
        # kernels keep the flat tensor, and every other cache goes out as is.
        registered = self._registrations(monkeypatch)
        runner = make_model_runner(
            layers=("layer.0", "layer.1"),
            init_kv_cache=False,
            additional_config={"enable_sub_block_cache": False},
        )
        runner.initialize_kv_cache(
            make_kv_cache_config(runner, groups=[("layer.0", "layer.1")])
        )
        flat = torch.zeros(4, 16, dtype=torch.float16)
        runner.kv_caches[1] = flat

        runner.register_kv_caches_with_connector()

        attn, scale = registered[0].values()
        assert attn is runner.kv_caches[0]
        assert tuple(scale.shape) == (4, 16, 1)
        assert scale.data_ptr() == flat.data_ptr()
        assert runner.kv_caches[1] is flat

    def test_a_rebuilt_cache_is_what_the_second_call_registers(
        self, make_model_runner, monkeypatch
    ):
        # `DynamicKvSizer.reallocate` rebuilds the tensors after warm-up. A
        # registration holding the first set would name freed memory.
        registered = self._registrations(monkeypatch)
        runner = make_model_runner()
        runner.register_kv_caches_with_connector()

        runner.initialize_kv_cache_tensors(
            runner.kv_cache_config, runner._kernel_block_sizes
        )
        runner.register_kv_caches_with_connector()

        first, second = registered
        assert all(
            before is not after
            for before, after in zip(first.values(), second.values(), strict=True)
        )
        assert [id(t) for t in second.values()] == [id(t) for t in runner.kv_caches]


class TestBuildAttentionMetadata:
    def test_one_build_per_group_shared_across_its_layers(
        self, make_model_runner, monkeypatch
    ):
        # Attention metadata is built once per group and handed to every layer in
        # it, with the deduplicated KV bindings attached.
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        runner = _one_group_two_layers(make_model_runner)
        runner._update_states(schedule_new("a", "b"))

        runner.query_start_loc[:3] = torch.tensor([0, 1, 2], dtype=torch.int32)
        runner.seq_lens[:2] = torch.tensor([4, 4], dtype=torch.int32)

        attn_metadata, spec_common = runner._build_attention_metadata(
            num_tokens=2, num_reqs=2, max_query_len=1, num_reqs_padded=4
        )

        assert spec_common is None
        assert set(attn_metadata) == {"layer.0", "layer.1"}
        assert attn_metadata["layer.0"] is attn_metadata["layer.1"]

        # Each layer owns its allocation, so there is nothing to deduplicate
        # and the metadata carries the per-layer caches directly.
        metadata = attn_metadata["layer.0"]
        assert metadata.kv_caches is runner.kv_caches
        assert metadata.kv_cache_view_infos is None


class TestGatedDeltaNetOnTheAttentionPool:
    """A GatedDeltaNet state on the pool of a full-attention cache, with its
    conv ring beside it: the caches in decoder order, and a step built from
    each group's own block table over the one base both views share."""

    GDN = "model.layers.0.linear_attn"
    RING = "model.layers.0.linear_attn.conv_ring"
    ATTN = "model.layers.1.self_attn.attn"

    @pytest.fixture
    def runner(self, make_model_runner, tmp_path):
        # The attention layer is created first; the decoder runs it second.
        runner, cache_config = _attention_and_gdn(
            make_model_runner, tmp_path, 256, self.ATTN, self.GDN
        )
        with set_current_vllm_config(runner.vllm_config):
            ring = RBLNGDNBlockAuxCache(
                self.RING,
                owner=self.GDN,
                block_shape=(3, 1, 2, 64),
                dtype=torch.bfloat16,
            )
        cache_config = make_kv_cache_config(
            runner,
            groups=[g.layer_names for g in cache_config.kv_cache_groups],
            specs=[g.kv_cache_spec for g in cache_config.kv_cache_groups],
            num_blocks=cache_config.num_blocks,
            owned_specs={self.RING: ring.get_kv_cache_spec(runner.vllm_config)},
        )
        runner.initialize_kv_cache(cache_config)
        return runner

    def test_caches_follow_the_decoder_order(self, runner):
        names = [self.GDN, self.RING, self.ATTN]
        assert runner.kv_cache_names == names
        context = runner.compilation_config.static_forward_context
        for position, name in enumerate(names):
            assert runner.kv_cache_positions[name] == position
            assert runner.kv_caches[position] is context[name].kv_cache

    def test_each_group_builds_from_its_own_block_table(self, runner, monkeypatch):
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        # A request's (attention blocks, state blocks).
        runner._update_states(
            schedule_new("a", "b", block_ids=[([1], [2]), ([3], [1])])
        )
        runner.query_start_loc[:3] = torch.tensor([0, 1, 2], dtype=torch.int32)
        runner.seq_lens[:2] = torch.tensor([4, 4], dtype=torch.int32)

        attn_metadata, _ = runner._build_attention_metadata(
            num_tokens=2, num_reqs=2, max_query_len=1, num_reqs_padded=4
        )

        attention, state = attn_metadata[self.ATTN], attn_metadata[self.GDN]
        assert attention.block_tables[:2, 0].tolist() == [1, 3]
        assert isinstance(state, RBLNGDNAttentionMetadata)
        assert state.load_blocks.tolist() == [2, 1, 0, 0]
        # The two views are recipes over one base, which reaches the graph once.
        infos = runner.kv_cache_view_infos
        assert state.kv_cache_view_infos is attention.kv_cache_view_infos is infos
        state_info, ring_info, attention_info = infos
        assert state_info.base_index == attention_info.base_index
        assert state_info.view_shape == attention_info.view_shape
        assert ring_info.base_index != state_info.base_index


class TestCacheNameResolution:
    """Index-share skip layers own no indexer cache, including after a resize."""

    # The fp8 DSA layout, three caches per decoder layer: the attention cache,
    # the indexer's key cache and its fp16 scale cache. Decoder layer 1 shares
    # layer 0's top-k and owns the attention cache alone.
    LAYERS = (
        "model.layers.0.self_attn.attn",
        "model.layers.0.self_attn.indexer.k_cache",
        "model.layers.0.self_attn.indexer.k_cache.scale_cache",
        "model.layers.1.self_attn.attn",
        "model.layers.2.self_attn.attn",
        "model.layers.2.self_attn.indexer.k_cache",
        "model.layers.2.self_attn.indexer.k_cache.scale_cache",
    )

    @classmethod
    def _assert_each_layer_reads_its_own_cache(cls, runner) -> None:
        forward_context = runner.compilation_config.static_forward_context
        metadata = RBLNFlashAttentionMetadata(
            seq_lens=torch.empty(0), block_tables=torch.empty(0), is_prefill=False
        )
        runner.bind_kv_cache_to_metadata(metadata)
        with set_forward_context(
            None,
            runner.vllm_config,
            **runner.kv_cache_forward_context_kwargs(),
        ):
            for name in cls.LAYERS:
                expected = forward_context[name].kv_cache
                actual = resolve_kv_cache(metadata, name)
                assert actual.shape == expected.shape
                assert actual.stride() == expected.stride()
                assert kv_cache_tensor_key(actual) == kv_cache_tensor_key(expected)

    @pytest.mark.parametrize("shared", [False, True])
    def test_after_initialization_and_after_a_rebind(self, make_model_runner, shared):
        runner = make_model_runner(layers=self.LAYERS, init_kv_cache=False)

        groups = [self.LAYERS[::2], self.LAYERS[1::2]] if shared else [self.LAYERS]
        runner.initialize_kv_cache(make_kv_cache_config(runner, groups=groups))
        assert bool(runner.kv_cache_bases) == shared
        self._assert_each_layer_reads_its_own_cache(runner)

        # A dynamic-KV resize rebuilds every tensor and binds them again.
        before = list(runner.kv_caches)
        runner.initialize_kv_cache_tensors(
            runner.kv_cache_config, runner._kernel_block_sizes
        )

        assert all(
            old is not new for old, new in zip(before, runner.kv_caches, strict=True)
        )
        self._assert_each_layer_reads_its_own_cache(runner)
