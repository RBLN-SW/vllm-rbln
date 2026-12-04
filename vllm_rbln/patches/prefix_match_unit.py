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

"""A prefix hit below the block for a model of one full-attention KV cache group.

Upstream hashes below the block only next to a Mamba "align" group, and hands a
lone group to ``UnitaryKVCacheCoordinator``, which hashes whole blocks. An RBLN
block is 1k-4k tokens, so that group needs the hit inside it too. The
replacements here resolve the unit in the engine core and build
``RBLNHybridKVCacheCoordinator`` for it. ``patches.deepseek_v4`` patches two of
the three targets too and installs those two by wrapping them, since the
registry takes one patch a target.
"""

from __future__ import annotations

from vllm.config import VllmConfig
from vllm.v1.core import kv_cache_coordinator, kv_cache_utils
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

from vllm_rbln.patches.registry import register_patch
from vllm_rbln.v1.core.rbln_kv_cache_coordinator import (
    RBLNHybridKVCacheCoordinator,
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
    return kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size, unit


@register_patch(
    target="vllm.v1.engine.core.resolve_cache_hit_alignment_tokens",
    reason=(
        "upstream aligns a hit to the block unless the model has a Mamba 'align' "
        "group, so a lone full-attention group hashed below its block would "
        "still hit at the block alone. TODO(vllm-rbln): delete when upstream "
        "takes a partial hit without a Mamba group."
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
    if (
        not kwargs["enable_caching"]
        or len(groups) != 1
        or groups[0].kv_cache_spec.block_size <= kwargs["hash_block_size"]
    ):
        return original_get_kv_cache_coordinator(kv_cache_config, **kwargs)
    spec = groups[0].kv_cache_spec
    if (
        KVCacheSpecRegistry.get_manager_class(spec, groups[0].role)
        is FullAttentionManager
        and spec.prefix_cacheable
    ):
        return RBLNHybridKVCacheCoordinator(kv_cache_config, **kwargs)
    # Upstream's unitary coordinator asserts the hash is the block. The hybrid
    # one takes the factory's own arguments.
    return HybridKVCacheCoordinator(kv_cache_config, **kwargs)
