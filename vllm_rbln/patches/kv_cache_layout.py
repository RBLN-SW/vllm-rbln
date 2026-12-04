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

"""KV cache groups whose pages differ, each page size on tensors of its own.

An RBLN kernel takes a layer's cache as one contiguous ``[blocks, ...]`` tensor,
so a layer's block stride is its own page. Upstream instead pads small Mamba
pages up to the common page or packs mixed pages side by side in a block; both
put a gap between a layer's blocks.
"""

import functools
from collections import Counter

from vllm_rbln.patches.registry import register_patch


def page_regions(kv_cache_groups: list) -> dict[int, list[list[str]]] | None:
    """Tensor slots by page size, or None when upstream lays the groups out.

    The i-th layer of a page size in each group takes that page's i-th slot; the
    layers of one slot share a tensor, as upstream aliases groups whose pages
    match. Distinct page sizes never share one.
    """
    from vllm.v1.core import kv_cache_utils

    if len(kv_cache_groups) < 2:
        return None
    if kv_cache_utils._glm5_next_tensor_layout(kv_cache_groups) is not None:
        return None
    regions: dict[int, list[list[str]]] = {}
    for group in kv_cache_groups:
        taken: Counter[int] = Counter()
        for name in group.layer_names:
            spec = kv_cache_utils._get_per_layer_spec(group, name)
            page = spec.page_size_bytes
            slots = regions.setdefault(page, [])
            if taken[page] == len(slots):
                slots.append([])
            slots[taken[page]].append(name)
            taken[page] += 1
    return regions if len(regions) > 1 else None


@register_patch(
    target="vllm.v1.core.kv_cache_utils.get_kv_cache_groups",
    reason=(
        "Upstream unifies a hybrid model's pages by padding small Mamba pages, "
        "which leaves a gap between a layer's blocks; an RBLN kernel takes each "
        "cache as contiguous blocks. A Mamba page smaller than the model's "
        "largest gets a group per spec, laid out on its own tensors. Upstream "
        "has no spec that shares another layer's block table; a side attention "
        "spec joins its owner's group."
    ),
    build=True,
)
def _build_get_kv_cache_groups():
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.kv_cache_interface import (
        KVCacheGroupSpec,
        MambaSpec,
        UniformTypeKVCacheSpecs,
    )

    from vllm_rbln.v1.kv_cache import RBLNSideAttentionSpec, RBLNSideSlidingWindowSpec

    original = kv_cache_utils.get_kv_cache_groups

    @functools.wraps(original)
    def get_kv_cache_groups(vllm_config, kv_cache_spec):
        beside = {
            name: spec
            for name, spec in kv_cache_spec.items()
            if isinstance(spec, (RBLNSideAttentionSpec, RBLNSideSlidingWindowSpec))
        }
        rest = {n: s for n, s in kv_cache_spec.items() if n not in beside}
        # The buffers beside a recurrent state: a short-conv ring, MTP drafts.
        page = max((s.page_size_bytes for s in rest.values()), default=0)
        side = {
            name: spec
            for name, spec in rest.items()
            if isinstance(spec, MambaSpec) and spec.page_size_bytes < page
        }
        if not side and not beside:
            return original(vllm_config, kv_cache_spec)
        rest = {n: s for n, s in rest.items() if n not in side}
        groups = original(vllm_config, rest)
        kv_cache_spec.update(rest)
        for group in groups:
            joining = {
                name: spec
                for name, spec in beside.items()
                if spec.owner in group.layer_names
            }
            if not joining:
                continue
            specs = {
                name: kv_cache_utils._get_per_layer_spec(group, name)
                for name in group.layer_names
            } | joining
            group.layer_names = list(specs)
            group.kv_cache_spec = UniformTypeKVCacheSpecs.from_specs(specs)
            assert group.kv_cache_spec is not None, specs
        joined = {name for group in groups for name in group.layer_names}
        assert beside.keys() <= joined, f"no owner group: {beside.keys() - joined}"
        by_spec: dict = {}
        for name, spec in side.items():
            by_spec.setdefault(spec, []).append(name)
        return groups + [
            KVCacheGroupSpec(names, spec, enable_kv_transfer=spec.prefix_cacheable)
            for spec, names in by_spec.items()
        ]

    return get_kv_cache_groups


@register_patch(
    target="vllm.v1.core.kv_cache_utils._get_kv_cache_bytes_per_block",
    reason=(
        "Upstream sizes a block by the widest group or packs mixed pages in one "
        "block stride; with page_regions each page size has its own tensors, so "
        "a block costs every slot's page."
    ),
    build=True,
)
def _build_get_kv_cache_bytes_per_block():
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils._get_kv_cache_bytes_per_block

    @functools.wraps(original)
    def _get_kv_cache_bytes_per_block(kv_cache_groups):
        regions = page_regions(kv_cache_groups)
        if regions is None:
            return original(kv_cache_groups)
        return sum(page * len(slots) for page, slots in regions.items())

    return _get_kv_cache_bytes_per_block


@register_patch(
    target="vllm.v1.core.kv_cache_utils.get_kv_cache_config_from_groups",
    reason=(
        "Upstream aliases every group from byte 0 and strides mixed pages by the "
        "widest group, so a small page's blocks are not contiguous. page_regions "
        "gives each page size its own tensors, each slot's layers aliased."
    ),
    build=True,
)
def _build_get_kv_cache_config_from_groups():
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    original = kv_cache_utils.get_kv_cache_config_from_groups

    @functools.wraps(original)
    def get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, available_memory):
        regions = page_regions(kv_cache_groups)
        if regions is None or vllm_config.attention_config.hisparse_config is not None:
            return original(vllm_config, kv_cache_groups, available_memory)
        bytes_per_block = sum(page * len(slots) for page, slots in regions.items())
        num_blocks = kv_cache_utils.may_override_num_blocks(
            vllm_config, available_memory // bytes_per_block
        )
        size = bytes_per_block * num_blocks
        tensors: list[KVCacheTensor] = []
        offset = 0
        for page, slots in regions.items():
            for slot in slots:
                tensors.extend(
                    KVCacheTensor(
                        size=size,
                        layers=[name],
                        layer_stride=page * num_blocks,
                        block_stride=page,
                        offset=offset,
                    )
                    for name in slot
                )
                offset += page * num_blocks
        return KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )

    return get_kv_cache_config_from_groups
