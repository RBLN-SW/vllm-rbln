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

"""A prefix hit below the block for a model whose KV cache groups are attention.

Upstream hashes below the block only next to a Mamba "align" group, and hands a
lone group to ``UnitaryKVCacheCoordinator``, which hashes whole blocks. An RBLN
block is 1k-4k tokens, so attention groups need the hit inside it too. The
replacements here resolve the unit in the engine core and build
``RBLNHybridKVCacheCoordinator`` for those groups. ``patches.deepseek_v4``
patches two of the three targets too and installs those two by wrapping them,
since the registry takes one patch a target.
"""

from __future__ import annotations

import math

from vllm.config import VllmConfig
from vllm.v1.core import kv_cache_coordinator, kv_cache_utils
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from vllm_rbln.patches.registry import register_patch
from vllm_rbln.v1.core.rbln_kv_cache_coordinator import (
    RBLNHybridKVCacheCoordinator,
    attention_groups,
    prefix_match_unit_in_use,
)

# Held at import time: the registry replaces the attributes outright.
original_resolve_kv_cache_block_sizes = kv_cache_utils.resolve_kv_cache_block_sizes
original_get_kv_cache_coordinator = kv_cache_coordinator.get_kv_cache_coordinator
original_resolve_cache_hit_alignment_tokens = (
    kv_cache_utils.resolve_cache_hit_alignment_tokens
)


def resolve_kv_cache_block_sizes(
    kv_cache_config: KVCacheConfig, vllm_config: VllmConfig
) -> tuple[int, int]:
    unit = prefix_match_unit_in_use(kv_cache_config, vllm_config)
    if unit is None:
        return original_resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    # As upstream: the scheduler's block is one every group's block divides.
    return (
        math.lcm(
            *(g.kv_cache_spec.block_size for g in kv_cache_config.kv_cache_groups)
        ),
        unit,
    )


@register_patch(
    target="vllm.v1.engine.core.resolve_cache_hit_alignment_tokens",
    reason=(
        "upstream aligns a hit to the block unless the model has a Mamba 'align' "
        "group, so attention groups hashed below their block would still hit "
        "at the block alone. TODO(vllm-rbln): delete when upstream takes a "
        "partial hit without a Mamba group."
    ),
)
def resolve_cache_hit_alignment_tokens(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    scheduler_block_size: int,
    hash_block_size: int,
) -> int:
    if prefix_match_unit_in_use(kv_cache_config, vllm_config) is not None:
        return hash_block_size
    return original_resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, scheduler_block_size, hash_block_size
    )


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig, **kwargs
) -> KVCacheCoordinator:
    groups = kv_cache_config.kv_cache_groups
    hash_block_size = kwargs["hash_block_size"]
    if not kwargs["enable_caching"] or all(
        group.kv_cache_spec.block_size <= hash_block_size for group in groups
    ):
        return original_get_kv_cache_coordinator(kv_cache_config, **kwargs)
    # The engine core's alignment says whether attention groups hit below the
    # block: upstream hashes groups of several block sizes below it either way.
    if kv_cache_config.cache_hit_alignment_tokens in (
        None,
        hash_block_size,
    ) and attention_groups(
        groups,
        [
            KVCacheSpecRegistry.get_manager_class(group.kv_cache_spec, group.role)
            for group in groups
        ],
    ):
        return RBLNHybridKVCacheCoordinator(kv_cache_config, **kwargs)
    if len(groups) == 1:
        # The hybrid coordinator takes the factory's own arguments.
        return HybridKVCacheCoordinator(kv_cache_config, **kwargs)
    return original_get_kv_cache_coordinator(kv_cache_config, **kwargs)
