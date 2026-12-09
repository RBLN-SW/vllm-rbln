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

from collections import defaultdict
from dataclasses import fields, replace

from vllm.config import VllmConfig
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ChunkedLocalAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec, RBLNFixedKVCacheTensor


def attention_storage_pools(
    groups: list[KVCacheGroupSpec],
) -> list[list[KVCacheGroupSpec]]:
    # Uniform fallback and recurrent caches have separate placement rules.
    if not all(isinstance(group.kv_cache_spec, AttentionSpec) for group in groups):
        return [groups]
    pools: dict[tuple, list[KVCacheGroupSpec]] = defaultdict(list)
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
            if field.compare
            and field.name
            not in (
                "sliding_window",
                "attention_chunk_size",
                "non_causal",
                "extra_retained_tokens",
            )
        )
        pools[storage_type, geometry].append(group)
    return list(pools.values())


def window_pool_pages(
    kv_cache_groups: list[KVCacheGroupSpec],
) -> list[tuple[str, int, int | None]] | None:
    """Each layer's page bytes and, for a DeepSeek-V4 window, its fixed slot
    count (None for a paged cache); None when no group is a window."""
    if not any(
        isinstance(group.kv_cache_spec, RBLNDeepseekV4WindowSpec)
        for group in kv_cache_groups
    ):
        return None
    pages: list[tuple[str, int, int | None]] = []
    for group in kv_cache_groups:
        spec = group.kv_cache_spec
        if isinstance(spec, RBLNDeepseekV4WindowSpec):
            pages += [
                (name, spec.page_size_bytes, spec.num_state_slots)
                for name in group.layer_names
            ]
        else:
            assert isinstance(spec, UniformTypeKVCacheSpecs), spec
            pages += [
                (name, spec.kv_cache_specs[name].page_size_bytes, None)
                for name in group.layer_names
            ]
    return pages


def fixed_pool_bytes(kv_cache_groups: list[KVCacheGroupSpec]) -> int:
    """The bytes of the fixed-capacity caches, which no block count scales."""
    pages = window_pool_pages(kv_cache_groups) or []
    return sum(page * slots for _, page, slots in pages if slots is not None)


class RBLNKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Upstream's placement, with separate extents for incompatible attention
    cache views and model-specific placement for recurrent and fixed caches.

    Recurrent states that the model groups onto MLA latent blocks (GLM-5.3's
    KDA): each state group's i-th layer shares the i-th MLA latent cache, and
    the indexer caches follow. Under a layer-outer layout upstream refuses
    several groups of mixed page sizes.

    DeepSeek-V4's windows: every layer takes a region of its own, since the
    paged caches' and the windows' pages differ in size and in how the
    compiler cuts them over the chiplets, and a window's region holds its fixed
    slot count whatever the paged block count."""

    def _get_pool_bytes_per_block(
        self, vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroupSpec]
    ) -> int | None:
        pages = window_pool_pages(kv_cache_groups)
        if pages is not None:
            return sum(page for _, page, slots in pages if slots is None)
        pools = attention_storage_pools(kv_cache_groups)
        if len(pools) <= 1:
            return None
        layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
        return sum(
            kv_cache_planning._get_kv_cache_bytes_per_block(pool, layout)
            for pool in pools
        )

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        num_blocks: int,
    ) -> KVCacheConfig:
        if (pages := window_pool_pages(kv_cache_groups)) is not None:
            return self._window_pool_config(
                vllm_config, kv_cache_groups, pages, num_blocks
            )
        pools = attention_storage_pools(kv_cache_groups)
        if len(pools) > 1:
            # RSD can split incompatible cache views differently. Give them
            # separate extents while retaining the scheduler's logical groups.
            configs = [
                super(RBLNKVCacheConfigBuilder, self).get_kv_cache_config_from_groups(
                    vllm_config, pool, num_blocks
                )
                for pool in pools
            ]
            sizes = [max(t.size for t in config.kv_cache_tensors) for config in configs]
            total_size, offset = sum(sizes), 0
            tensors: list[KVCacheTensor] = []
            for config, size in zip(configs, sizes, strict=True):
                tensors.extend(
                    replace(t, offset=t.offset + offset, size=total_size)
                    for t in config.kv_cache_tensors
                )
                offset += size
            return replace(
                configs[0], kv_cache_tensors=tensors, kv_cache_groups=kv_cache_groups
            )
        attn_groups = [
            group
            for group in kv_cache_groups
            if isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
        ]
        state_groups = [
            group
            for group in kv_cache_groups
            if isinstance(group.kv_cache_spec, MambaSpec)
        ]
        if (
            not state_groups
            or len(attn_groups) != 1
            or len(attn_groups) + len(state_groups) != len(kv_cache_groups)
            or not all(
                type(spec) is MLAAttentionSpec
                for spec in attn_groups[0].kv_cache_spec.kv_cache_specs.values()
            )
        ):
            return super().get_kv_cache_config_from_groups(
                vllm_config, kv_cache_groups, num_blocks
            )
        attn_specs = attn_groups[0].kv_cache_spec.kv_cache_specs
        names = attn_groups[0].layer_names
        mla_names = [name for name in names if attn_specs[name].tokens_per_state == 1]
        idx_names = [name for name in names if attn_specs[name].tokens_per_state > 1]
        # GLM-5.3's layout: a state layer takes the page of the MLA layer at its
        # index, and the indexer caches follow the MLA caches.
        assert idx_names, "an MLA model with recurrent states but no DSA indexer"
        assert all(len(group.layer_names) <= len(mla_names) for group in state_groups)
        (mla_page,) = {attn_specs[name].page_size_bytes for name in mla_names}
        (idx_page,) = {attn_specs[name].page_size_bytes for name in idx_names}
        assert all(
            group.kv_cache_spec.page_size_bytes == mla_page for group in state_groups
        )
        size = (len(mla_names) * mla_page + len(idx_names) * idx_page) * num_blocks
        kv_cache_tensors = []
        for index, name in enumerate(mla_names):
            layers = [name] + [
                group.layer_names[index]
                for group in state_groups
                if index < len(group.layer_names)
            ]
            kv_cache_tensors += [
                KVCacheTensor(
                    size=size,
                    layers=[layer],
                    layer_stride=mla_page * num_blocks,
                    block_stride=mla_page,
                    offset=index * mla_page * num_blocks,
                )
                for layer in layers
            ]
        idx_base = len(mla_names) * mla_page * num_blocks
        kv_cache_tensors += [
            KVCacheTensor(
                size=size,
                layers=[name],
                layer_stride=idx_page * num_blocks,
                block_stride=idx_page,
                offset=idx_base + index * idx_page * num_blocks,
            )
            for index, name in enumerate(idx_names)
        ]
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=kv_cache_tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )

    def _window_pool_config(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        pages: list[tuple[str, int, int | None]],
        num_blocks: int,
    ) -> KVCacheConfig:
        extents = [
            page * (num_blocks if slots is None else slots) for _, page, slots in pages
        ]
        size = sum(extents)
        tensors: list[KVCacheTensor] = []
        offset = 0
        for (name, page, slots), extent in zip(pages, extents, strict=True):
            tensor_type = KVCacheTensor if slots is None else RBLNFixedKVCacheTensor
            tensors.append(
                tensor_type(
                    size=size,
                    layers=[name],
                    layer_stride=extent,
                    block_stride=page,
                    offset=offset,
                )
            )
            offset += extent
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )
