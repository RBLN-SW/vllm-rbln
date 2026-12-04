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

from vllm.config import VllmConfig
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)


class RBLNKVCacheConfigBuilder(DefaultKVCacheConfigBuilder):
    """Upstream's placement, except recurrent states that the model groups onto
    MLA latent blocks (GLM-5.3's KDA): each state group's i-th layer shares the
    i-th MLA latent cache, and the indexer caches follow, as vLLM 0.31 placed
    GLM-5.3. Upstream's placement cannot express it: under a layer-outer layout
    it refuses several groups of mixed page sizes."""

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroupSpec],
        num_blocks: int,
    ) -> KVCacheConfig:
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
