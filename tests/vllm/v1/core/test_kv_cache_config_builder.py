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
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.engine import core as engine_core
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheTensor,
    SlidingWindowSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_rbln.v1.core.kv_cache_config_builder import (
    RBLNKVCacheConfigBuilder,
    fixed_pool_bytes,
)
from vllm_rbln.v1.kv_cache import RBLNDraftWindowSpec, RBLNFixedKVCacheTensor
from vllm_rbln.v1.worker.dynamic_kv_sizer import kv_cache_config_at

# A target of two KV heads beside a draft of eight: the draft's page is four
# of the target's.
TARGET = dict(block_size=64, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)
DRAFT = dict(block_size=64, num_kv_heads=8, head_size=8, dtype=torch.bfloat16)


@pytest.fixture
def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="muse_glimmer"),
            supports_kv_cache_grouping=False,
            max_model_len=256,
            original_max_model_len=256,
        ),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False, max_num_seqs=3
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, decode_context_parallel_size=1
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        device_config=SimpleNamespace(device_type="rbln"),
        max_in_flight_tokens=16,
        num_prefill_lookahead_tokens=0,
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            enable_extensible_kv_cache=False,
            resolved_gpu_memory_utilization=0.9,
        ),
    )


@pytest.fixture
def specs():
    return {
        "t.0": FullAttentionSpec(**TARGET),
        # The sliding window's kernel blocks align it, without padding its page.
        "t.1": SlidingWindowSpec(
            **TARGET, sliding_window=32, block_stride_alignment=MultipleOf(16)
        ),
        "d.0": RBLNDraftWindowSpec(**DRAFT, sliding_window=32),
        "d.1": RBLNDraftWindowSpec(**DRAFT, sliding_window=32),
    }


def test_the_draft_windows_neither_resize_the_target_nor_take_its_pages(config, specs):
    groups = RBLNKVCacheConfigBuilder().get_kv_cache_groups(config, specs)

    assert [g.layer_names for g in groups] == [["t.0"], ["t.1"], ["d.0", "d.1"]]
    assert [g.kv_cache_spec.block_size for g in groups] == [64, 64, 64]
    # Three requests of a 32-token window and 16 tokens in flight: two blocks
    # each, and the null block.
    assert groups[2].kv_cache_spec.num_state_slots == 7
    assert specs["d.0"] == groups[2].kv_cache_spec


@pytest.mark.parametrize("num_blocks", [7, 12])
def test_the_draft_windows_are_charged_before_the_paged_blocks(
    config, specs, num_blocks
):
    groups = RBLNKVCacheConfigBuilder().get_kv_cache_groups(config, specs)
    page = specs["t.0"].page_size_bytes
    draft_page = specs["d.0"].page_size_bytes
    fixed = 2 * 7 * draft_page
    assert fixed_pool_bytes(groups) == fixed

    cfg = engine_core.get_kv_cache_configs(
        config, [specs], [fixed + num_blocks * page], groups
    )[0]

    assert cfg.num_blocks == num_blocks
    regions = {
        tuple(t.layers): (type(t), t.offset, t.layer_stride)
        for t in cfg.kv_cache_tensors
    }
    paged = num_blocks * page
    assert regions == {
        ("t.0",): (KVCacheTensor, 0, paged),
        ("t.1",): (KVCacheTensor, 0, paged),
        ("d.0",): (RBLNFixedKVCacheTensor, paged, 7 * draft_page),
        ("d.1",): (RBLNFixedKVCacheTensor, paged + 7 * draft_page, 7 * draft_page),
    }
    assert {t.size for t in cfg.kv_cache_tensors} == {paged + fixed}


def test_a_resize_grows_only_the_paged_blocks(config, specs):
    builder = RBLNKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, specs)
    cfg = builder.get_kv_cache_config_from_groups(config, groups, 4)

    resized = kv_cache_config_at(cfg, 11)

    assert resized.kv_cache_tensors == (
        builder.get_kv_cache_config_from_groups(config, groups, 11).kv_cache_tensors
    )
