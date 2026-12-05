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

import functools
from collections import defaultdict
from dataclasses import fields, replace

from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    SlidingWindowSpec,
)

from vllm_rbln.patches.registry import register_patch


def _attention_storage_pools(
    groups: list[KVCacheGroupSpec],
) -> list[list[KVCacheGroupSpec]]:
    # Uniform-type fallback and recurrent caches have their own layout rules.
    if not all(isinstance(group.kv_cache_spec, AttentionSpec) for group in groups):
        return [groups]
    pools = defaultdict(list)
    for group in groups:
        if not group.layer_names:
            continue
        spec = group.kv_cache_spec
        storage_type = type(spec)
        if storage_type in (
            FullAttentionSpec,
            SlidingWindowSpec,
            ChunkedLocalAttentionSpec,
        ):
            storage_type = AttentionSpec
        geometry = tuple(
            (field.name, getattr(spec, field.name))
            for field in fields(spec)
            if field.name
            not in (
                "sliding_window",
                "attention_chunk_size",
                "non_causal",
                "extra_retained_tokens",
            )
        )
        pools[storage_type, geometry].append(group)
    return list(pools.values())


@register_patch(
    target="vllm.v1.core.kv_cache_utils._get_kv_cache_bytes_per_block",
    reason=(
        "Upstream has no physical-pool compatibility hook. Differently shaped "
        "RBLN attention caches cannot share a device tensor with incompatible "
        "compiled sharding. Capacity, admission and rank reconciliation must "
        "include every separate storage pool."
    ),
    build=True,
)
def _build_cache_bytes_per_block():
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils._get_kv_cache_bytes_per_block

    @functools.wraps(original)
    def bytes_per_block(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
        return sum(original(pool) for pool in _attention_storage_pools(kv_cache_groups))

    return bytes_per_block


@register_patch(
    target="vllm.v1.core.kv_cache_utils.get_kv_cache_config_from_groups",
    reason=(
        "Upstream aliases every attention group at offset zero and exposes no "
        "physical-pool compatibility hook. RBLN device-tensor sharding must stay "
        "consistent across compiled modules, so incompatible cache geometries "
        "need distinct extents while retaining the scheduler's hybrid groups."
    ),
    build=True,
)
def _build_cache_config_from_groups():
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils.get_kv_cache_config_from_groups

    @functools.wraps(original)
    def cache_config_from_groups(
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        available_memory: int,
    ) -> KVCacheConfig:
        pools = _attention_storage_pools(kv_cache_groups)
        config = original(vllm_config, kv_cache_groups, available_memory)
        if len(pools) <= 1:
            return config
        tensors: list[KVCacheTensor] = []
        offset = 0
        total_size = (
            kv_cache_utils._get_kv_cache_bytes_per_block(kv_cache_groups)
            * config.num_blocks
        )
        for pool in pools:
            size = (
                kv_cache_utils._get_kv_cache_bytes_per_block(pool) * config.num_blocks
            )
            pool_config = original(vllm_config, pool, size)
            tensors.extend(
                replace(tensor, offset=tensor.offset + offset, size=total_size)
                for tensor in pool_config.kv_cache_tensors
            )
            offset += size
        return replace(config, kv_cache_tensors=tensors)

    return cache_config_from_groups
