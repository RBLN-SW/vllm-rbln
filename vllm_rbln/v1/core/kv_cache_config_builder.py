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
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _pool_bytes_per_block_from_builder,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.v1.kv_cache import (
    RBLNDeepseekV4WindowSpec,
    RBLNDraftWindowSpec,
    RBLNFixedKVCacheTensor,
)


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
    return sum(page * slots for _, page, slots in pages if slots is not None) + sum(
        len(group.layer_names)
        * group.kv_cache_spec.page_size_bytes
        * group.kv_cache_spec.num_state_slots
        for group in kv_cache_groups
        if isinstance(group.kv_cache_spec, RBLNDraftWindowSpec)
    )


class RBLNKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Upstream's grouping and placement, except in three layouts upstream
    cannot express.

    Causal sliding-window drafts (`RBLNDraftWindowSpec`): grouped apart from
    the target, whose pages they would otherwise resize, and placed after the
    target's pages, a region of the draft pool's slots a layer.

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
        paged = [
            group
            for group in kv_cache_groups
            if not isinstance(group.kv_cache_spec, RBLNDraftWindowSpec)
        ]
        if len(paged) == len(kv_cache_groups):
            return None
        return _pool_bytes_per_block_from_builder(self, vllm_config, paged)

    def get_kv_cache_groups(
        self, vllm_config: VllmConfig, kv_cache_spec: dict[str, KVCacheSpec]
    ) -> list[KVCacheGroupSpec]:
        drafts = [
            name
            for name, spec in kv_cache_spec.items()
            if isinstance(spec, RBLNDraftWindowSpec)
        ]
        if not drafts:
            return super().get_kv_cache_groups(vllm_config, kv_cache_spec)
        target = {
            name: spec for name, spec in kv_cache_spec.items() if name not in drafts
        }
        groups = super().get_kv_cache_groups(vllm_config, target)
        # Upstream's grouping updates the specs it is given in place.
        kv_cache_spec.update(target)
        names_by_spec: defaultdict[KVCacheSpec, list[str]] = defaultdict(list)
        for name in drafts:
            spec = kv_cache_spec[name]
            blocks = spec.max_admission_blocks_per_request(
                max_in_flight_tokens=vllm_config.max_in_flight_tokens,
                max_model_len=vllm_config.model_config.max_model_len,
            )
            spec = replace(
                spec,
                num_state_slots=vllm_config.scheduler_config.max_num_seqs * blocks + 1,
            )
            kv_cache_spec[name] = spec
            names_by_spec[spec].append(name)
        return groups + [
            KVCacheGroupSpec(names, spec) for spec, names in names_by_spec.items()
        ]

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
        drafts = [
            group
            for group in kv_cache_groups
            if isinstance(group.kv_cache_spec, RBLNDraftWindowSpec)
        ]
        if drafts:
            config = self.get_kv_cache_config_from_groups(
                vllm_config,
                [group for group in kv_cache_groups if group not in drafts],
                num_blocks,
            )
            regions = [
                (name, group.kv_cache_spec)
                for group in drafts
                for name in group.layer_names
            ]
            offset = max((t.size for t in config.kv_cache_tensors), default=0)
            size = offset + sum(
                spec.page_size_bytes * spec.num_state_slots for _, spec in regions
            )
            tensors = [replace(t, size=size) for t in config.kv_cache_tensors]
            for name, spec in regions:
                tensors.append(
                    RBLNFixedKVCacheTensor(
                        size=size,
                        layers=[name],
                        layer_stride=spec.page_size_bytes * spec.num_state_slots,
                        block_stride=spec.page_size_bytes,
                        offset=offset,
                    )
                )
                offset += spec.page_size_bytes * spec.num_state_slots
            return replace(
                config, kv_cache_tensors=tensors, kv_cache_groups=kv_cache_groups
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
