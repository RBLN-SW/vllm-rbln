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

import pytest
import torch
from vllm.v1.core import kv_cache_utils
from vllm.v1.engine import core as engine_core
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.models.deepseek_v4.model import RBLNDeepseekV4ForCausalLM
from vllm_rbln.v1.core.kv_cache_config_builder import RBLNKVCacheConfigBuilder
from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

_groups = RBLNDeepseekV4ForCausalLM.get_kv_cache_groups


@pytest.fixture
def cache_config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v4"),
            max_model_len=64,
            original_max_model_len=64,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, decode_context_parallel_size=1
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        device_config=SimpleNamespace(device_type="rbln"),
        num_prefill_lookahead_tokens=0,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            enable_extensible_kv_cache=False,
            resolved_gpu_memory_utilization=0.9,
        ),
    )


@pytest.fixture
def cache_specs():
    return {
        "csa": MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=32, dtype=torch.uint8
        ),
        "hca": MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=32,
            dtype=torch.uint8,
            tokens_per_state=4,
        ),
        "swa": RBLNDeepseekV4WindowSpec(
            num_state_slots=3,
            blocks_per_request=1,
            sliding_window=8,
            block_size=8,
            num_kv_heads=1,
            head_size=32,
            dtype=torch.uint8,
        ),
        "compressor": RBLNDeepseekV4WindowSpec(
            num_state_slots=3,
            blocks_per_request=1,
            sliding_window=4,
            block_size=4,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float32,
        ),
    }


@pytest.mark.parametrize("prefix_unit", [None, 8])
@pytest.mark.parametrize("windows_only", [False, True])
def test_window_pages_hash_finely_without_changing_physical_sizes(
    cache_config, cache_specs, prefix_unit, windows_only
):
    from dataclasses import replace

    from vllm.v1.engine.core import resolve_kv_cache_block_sizes
    from vllm.v1.kv_cache_interface import KVCacheConfig

    cache_config.cache_config.enable_prefix_caching = True
    cache_config.cache_config.prefix_match_unit = prefix_unit
    cache_config.cache_config.block_size = 16
    cache_config.kv_transfer_config = None
    specs = {
        name: replace(spec, prefix_match_unit=prefix_unit)
        if isinstance(spec, RBLNDeepseekV4WindowSpec)
        else spec
        for name, spec in cache_specs.items()
        if not windows_only or isinstance(spec, RBLNDeepseekV4WindowSpec)
    }
    kv_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=_groups(cache_config, specs),
    )
    assert resolve_kv_cache_block_sizes(kv_config, cache_config) == (
        8 if windows_only else 64,
        4,
    )
    assert sorted(g.kv_cache_spec.block_size for g in kv_config.kv_cache_groups) == (
        [4, 8] if windows_only else [4, 8, 16, 64]
    )


def test_partial_prefix_boundary_must_align_compressed_entries(
    cache_config, cache_specs
):
    from dataclasses import replace

    from vllm.v1.engine.core import resolve_kv_cache_block_sizes
    from vllm.v1.kv_cache_interface import KVCacheConfig

    cache_config.cache_config.enable_prefix_caching = True
    cache_config.cache_config.prefix_match_unit = 2
    cache_config.cache_config.block_size = 16
    cache_config.kv_transfer_config = None
    specs = {
        name: replace(spec, prefix_match_unit=2)
        if isinstance(spec, RBLNDeepseekV4WindowSpec)
        else spec
        for name, spec in cache_specs.items()
    }
    kv = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=_groups(cache_config, specs),
    )
    with pytest.raises(ValueError, match="must be a multiple"):
        resolve_kv_cache_block_sizes(kv, cache_config)


@pytest.mark.parametrize("num_blocks", [6, 13])
def test_fixed_windows_are_reserved_before_paged_sizing(
    cache_config, cache_specs, num_blocks
):
    from vllm_rbln.patches.dynamic_kv import check_enough_kv_cache_blocks_after_resize
    from vllm_rbln.v1.worker.dynamic_kv_sizer import kv_cache_config_at

    groups = _groups(cache_config, cache_specs)
    page = cache_specs["csa"].page_size_bytes + cache_specs["hca"].page_size_bytes
    fixed = 3 * (
        cache_specs["swa"].page_size_bytes + cache_specs["compressor"].page_size_bytes
    )
    memory = fixed + num_blocks * page
    cfg = engine_core.get_kv_cache_configs(
        cache_config, [cache_specs], [memory], groups
    )[0]
    assert RBLNKVCacheConfigBuilder()._get_pool_bytes_per_block(None, groups) == page
    assert cfg.num_blocks == num_blocks
    check_enough_kv_cache_blocks_after_resize(cache_config, cfg)
    with pytest.raises(ValueError, match="needs 6"):
        check_enough_kv_cache_blocks_after_resize(
            cache_config, kv_cache_config_at(cfg, 5)
        )
    assert sum(t.layer_stride for t in cfg.kv_cache_tensors) == memory
    assert kv_cache_utils.get_max_concurrency_for_kv_cache_config(
        cache_config, cfg
    ) == min((num_blocks - 1) / 5, 2)


@pytest.mark.parametrize("block_size", [1024, 2048])
@pytest.mark.parametrize("prefix_unit", [None, 512, 8192])
@pytest.mark.parametrize("pp", [False, True])
def test_compressed_caches_share_ids_but_keep_separate_storage(
    cache_config, cache_specs, block_size, prefix_unit, pp
):
    from dataclasses import replace

    from vllm.v1.engine.core import resolve_kv_cache_block_sizes

    from vllm_rbln.models.deepseek_v4.model import _paged_block_size
    from vllm_rbln.v1.worker.dynamic_kv_sizer import kv_cache_config_at

    cache_config.cache_config.block_size = block_size
    cache_config.cache_config.enable_prefix_caching = True
    cache_config.cache_config.prefix_match_unit = prefix_unit
    cache_config.kv_transfer_config = None
    specs = {
        name: MLAAttentionSpec(
            block_size=_paged_block_size(cache_config, ratio),
            num_kv_heads=1,
            head_size=width,
            dtype=torch.uint8,
            tokens_per_state=ratio,
        )
        for name, ratio, width in [("csa", 4, 768), ("hca", 128, 768), ("key", 4, 128)]
    }
    specs["swa"] = replace(cache_specs["swa"], prefix_match_unit=prefix_unit)
    groups = _groups(cache_config, specs)
    assert len(groups) == 2
    assert groups[0].layer_names == ["csa", "hca", "key"]
    workers = (
        [
            {name: spec for name, spec in specs.items() if name != "hca"},
            {"hca": specs["hca"]},
        ]
        if pp
        else [specs]
    )
    memories = [
        sum(
            (3 if name == "swa" else 6) * spec.page_size_bytes
            for name, spec in worker.items()
        )
        for worker in workers
    ]
    configs = engine_core.get_kv_cache_configs(cache_config, workers, memories, groups)
    assert resolve_kv_cache_block_sizes(configs[0], cache_config) == (
        max(block_size, prefix_unit or block_size),
        8,
    )
    for cfg in configs:
        assert cfg.num_blocks == 6
        for count in (6, 13):
            resized = kv_cache_config_at(cfg, count)
            end = 0
            for tensor in resized.kv_cache_tensors:
                (name,) = tensor.layers
                slots = 3 if name == "swa" else count
                assert tensor.offset == end
                assert tensor.layer_stride == slots * specs[name].page_size_bytes
                end += tensor.layer_stride
            assert all(tensor.size == end for tensor in resized.kv_cache_tensors)


@pytest.mark.parametrize("override", [None, 6])
def test_pp_reconciliation_keeps_fixed_windows(cache_config, cache_specs, override):
    cache_config.cache_config.num_gpu_blocks_override = override
    workers = [
        {"csa": cache_specs["csa"], "swa": cache_specs["swa"]},
        {"hca": cache_specs["hca"]},
        {"compressor": cache_specs["compressor"]},
    ]
    memories = [
        3 * cache_specs["swa"].page_size_bytes
        + 10 * cache_specs["csa"].page_size_bytes,
        6 * cache_specs["hca"].page_size_bytes,
        3 * cache_specs["compressor"].page_size_bytes,
    ]
    configs = engine_core.get_kv_cache_configs(
        cache_config, workers, memories, _groups(cache_config, cache_specs)
    )
    for cfg, memory in zip(configs, memories, strict=True):
        assert cfg.num_blocks == 6
        assert sum(t.layer_stride for t in cfg.kv_cache_tensors) <= memory
        for tensor in cfg.kv_cache_tensors:
            spec = cache_specs[tensor.layers[0]]
            slots = (
                spec.num_state_slots
                if isinstance(spec, RBLNDeepseekV4WindowSpec)
                else 6
            )
            assert tensor.layer_stride == slots * spec.page_size_bytes


def test_auto_fit_accounts_for_fixed_windows_and_null_block(cache_config, cache_specs):
    cache_config.model_config.original_max_model_len = -1
    page = cache_specs["csa"].page_size_bytes + cache_specs["hca"].page_size_bytes
    fixed = 3 * (
        cache_specs["swa"].page_size_bytes + cache_specs["compressor"].page_size_bytes
    )
    cfg = engine_core.get_kv_cache_configs(
        cache_config,
        [cache_specs],
        [fixed + 5 * page],
        _groups(cache_config, cache_specs),
    )[0]
    assert cache_config.model_config.max_model_len == 48
    assert cfg.num_blocks == 5


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.uint8])
def test_non_v4_states_keep_upstream_block_accounting(dtype):
    spec = MambaSpec(block_size=16, shapes=((8, 32),), dtypes=(dtype,))
    groups = [
        KVCacheGroupSpec(["layer.0", "layer.1"], spec),
        KVCacheGroupSpec(["layer.2"], spec),
    ]
    assert RBLNKVCacheConfigBuilder()._get_pool_bytes_per_block(None, groups) is None


def test_glm_states_do_not_add_to_the_shared_attention_pool():
    specs = {
        "mla": MLAAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=32, dtype=torch.uint8
        ),
        "indexer": MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.uint8,
            tokens_per_state=4,
        ),
    }
    uniform = UniformTypeKVCacheSpecs.from_specs(specs)
    assert uniform is not None
    groups = [
        KVCacheGroupSpec(list(specs), uniform),
        KVCacheGroupSpec(
            ["kda"],
            MambaSpec(block_size=16, shapes=((16, 32),), dtypes=(torch.uint8,)),
        ),
    ]
    assert RBLNKVCacheConfigBuilder()._get_pool_bytes_per_block(None, groups) is None


def test_window_allocation_is_bounded_by_running_requests():
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="deepseek_v4")
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=64, prefix_cache_retention_interval=None
        ),
    )
    window = RBLNDeepseekV4WindowSpec(
        num_state_slots=3,
        blocks_per_request=1,
        sliding_window=128,
        block_size=256,
        num_kv_heads=1,
        head_size=768,
        dtype=torch.uint8,
    )
    groups = _groups(
        config,
        {
            "layers.0.attn": MLAAttentionSpec(
                block_size=2048,
                num_kv_heads=1,
                head_size=768,
                tokens_per_state=4,
                dtype=torch.uint8,
            ),
            "layers.0.window": window,
        },
    )
    cfg = RBLNKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, groups, 64)
    state = next(t for t in cfg.kv_cache_tensors if t.layers == ["layers.0.window"])
    assert cfg.num_blocks == 64
    assert state.layer_stride == 3 * window.page_size_bytes

    from vllm_rbln.v1.worker.dynamic_kv_sizer import kv_cache_config_at

    resized = kv_cache_config_at(cfg, 128)
    state_after = next(t for t in resized.kv_cache_tensors if t.layers == state.layers)
    assert state_after.layer_stride == state.layer_stride
    assert (
        resized.kv_cache_tensors[0].layer_stride
        == 2 * cfg.kv_cache_tensors[0].layer_stride
    )


def test_state_pool_reuses_finished_requests_without_consuming_attention_ids():
    from vllm.v1.core.block_pool import BlockPool

    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowManager

    attention = BlockPool(64, False, 16)
    state = RBLNDeepseekV4WindowManager(
        RBLNDeepseekV4WindowSpec(
            num_state_slots=3,
            blocks_per_request=1,
            sliding_window=128,
            block_size=256,
            num_kv_heads=1,
            head_size=768,
            dtype=torch.uint8,
        ),
        block_pool=attention,
        enable_caching=False,
        kv_cache_group_id=1,
        scheduler_block_size=1024,
    )
    a = state.allocate_new_blocks("a", 100, 100)[0]
    b = state.allocate_new_blocks("b", 100, 100)[0]
    assert 0 < a.block_id < 3 and 0 < b.block_id < 3
    assert a.block_id != b.block_id
    assert attention.get_num_free_blocks() == 63
    assert state.get_num_blocks_to_allocate("c", 100, [], 0, 0, 100) > 63
    state.free("a")
    assert state.get_num_blocks_to_allocate("c", 100, [], 0, 0, 100) == 0
    c = state.allocate_new_blocks("c", 100, 100)[0]
    assert c is a
    assert state.req_to_blocks["b"] == [b]
    assert attention.get_num_free_blocks() == 63

    pending = state.pop_blocks_for_free("b")
    assert pending == [b]
    assert state.block_pool.get_num_free_blocks() == 0
    attention.free_blocks(reversed(pending))
    assert state.block_pool.get_num_free_blocks() == 1
    assert attention.get_num_free_blocks() == 63
