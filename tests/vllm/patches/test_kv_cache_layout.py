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

import torch
from vllm.v1.core import kv_cache_utils
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_rbln.v1.kv_cache import RBLNScratchMambaSpec
from vllm_rbln.v1.worker.utils import kv_cache_extents


def _config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type="qwen3_5_text"),
            get_total_num_hidden_layers=lambda: 8,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC,
        ),
    )


def test_side_state_pages_get_groups_and_tensors_of_their_own():
    """A GDN layer's conv ring and draft records keep their own pages: each kind is
    a group, and every layer's blocks are one contiguous run of its page."""
    attention = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    state = MambaSpec(
        block_size=16, shapes=((2, 2, 1, 16, 64),), dtypes=(torch.bfloat16,)
    )
    conv = MambaSpec(block_size=16, shapes=((4, 1, 2, 64),), dtypes=(torch.bfloat16,))
    drafts = RBLNScratchMambaSpec(
        block_size=16, shapes=((2, 5, 1, 64),), dtypes=(torch.bfloat16,)
    )
    assert state.page_size_bytes == attention.page_size_bytes
    specs = {}
    for layer in range(8):
        prefix = f"model.layers.{layer}"
        if layer % 4 == 3:
            specs[f"{prefix}.self_attn.attn"] = attention
        else:
            specs[f"{prefix}.linear_attn"] = state
            specs[f"{prefix}.linear_attn.conv_ring"] = conv
            specs[f"{prefix}.linear_attn.drafts"] = drafts

    config = _config()
    groups = kv_cache_utils.get_kv_cache_groups(config, dict(specs))
    by_spec = {
        group.kv_cache_spec: group.layer_names
        for group in groups
        if group.kv_cache_spec in (conv, drafts)
    }
    assert sorted(by_spec[conv]) == sorted(n for n, s in specs.items() if s is conv)
    assert sorted(by_spec[drafts]) == sorted(n for n, s in specs.items() if s is drafts)
    assert all(
        group.kv_cache_spec.page_size_padded is None
        for group in groups
        if isinstance(group.kv_cache_spec, MambaSpec)
    )

    blocks = 10
    per_block = kv_cache_utils._get_kv_cache_bytes_per_block(groups)
    cache = kv_cache_utils.get_kv_cache_config_from_groups(
        config, groups, blocks * per_block
    )
    assert cache.num_blocks == blocks
    extents = kv_cache_extents(cache)
    assert set(extents) == set(specs)
    for name, (start, length) in extents.items():
        assert length == specs[name].page_size_bytes * blocks
    # Each page size is a region of its own; a state slot aliases an attention one.
    side = {name for name, spec in specs.items() if spec in (conv, drafts)}
    main_end = max(
        start + n for name, (start, n) in extents.items() if name not in side
    )
    assert all(extents[name][0] >= main_end for name in side)
    assert len({extents[name] for name in side}) == len(side)
    attention_extents = {
        extents[name] for name, spec in specs.items() if spec is attention
    }
    assert {extents[name] for name, spec in specs.items() if spec is state} <= (
        attention_extents
    )
    assert per_block == (
        2 * attention.page_size_bytes
        + 6 * conv.page_size_bytes
        + 6 * drafts.page_size_bytes
    )
