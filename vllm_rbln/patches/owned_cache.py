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
from copy import copy
from dataclasses import replace
from math import prod

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    MambaSpec,
)

from vllm_rbln.patches.deepseek_v4 import (
    _deepseek_v4_pages,
    _is_deepseek_v4,
    deepseek_v4_kv_cache_groups,
)
from vllm_rbln.patches.registry import register_patch
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec, RBLNOwnedCacheSpecs


def owner_groups(groups: list[KVCacheGroupSpec]) -> list[KVCacheGroupSpec]:
    return [
        replace(
            group,
            layer_names=[n for n in group.layer_names if n not in spec.aux_specs],
            kv_cache_spec=spec.owner_spec,
        )
        if isinstance(spec := group.kv_cache_spec, RBLNOwnedCacheSpecs)
        else group
        for group in groups
    ]


def owned_specs(groups: list[KVCacheGroupSpec]) -> dict[str, RBLNBlockAuxSpec]:
    return {
        name: aux
        for group in groups
        if isinstance(group.kv_cache_spec, RBLNOwnedCacheSpecs)
        for name, aux in group.kv_cache_spec.aux_specs.items()
        if aux.owner in group.layer_names
    }


def attach_owned_caches(
    groups: list[KVCacheGroupSpec], auxiliaries: dict[str, RBLNBlockAuxSpec]
) -> list[KVCacheGroupSpec]:
    from vllm.v1.core.kv_cache_utils import _get_per_layer_spec

    result = []
    joined: set[str] = set()
    for group in groups:
        aux = {n: s for n, s in auxiliaries.items() if s.owner in group.layer_names}
        if not aux:
            result.append(group)
            continue
        specs = {n: _get_per_layer_spec(group, n) for n in group.layer_names}
        for name, side in aux.items():
            if side.verify_only:
                continue
            owner = specs[side.owner]
            if isinstance(owner, MambaSpec):
                specs[name] = replace(
                    owner,
                    shapes=(side.block_shape,),
                    dtypes=(side.dtype,),
                    page_size_padded=None,
                )
            else:
                specs[name] = replace(
                    owner,
                    num_kv_heads=1,
                    head_size=prod(side.block_shape),
                    head_size_v=0,
                    dtype=side.dtype,
                    tokens_per_state=owner.block_size,
                    page_size_padded=None,
                )
            assert specs[name].page_size_bytes == side.page_size_bytes
        result.append(
            replace(
                group,
                layer_names=list(specs),
                kv_cache_spec=RBLNOwnedCacheSpecs(
                    block_size=group.kv_cache_spec.block_size,
                    kv_cache_specs=specs,
                    owner_spec=group.kv_cache_spec,
                    aux_specs=aux,
                ),
            )
        )
        joined.update(aux)
    assert joined == auxiliaries.keys(), (
        f"Missing cache owners: {auxiliaries.keys() - joined}"
    )
    return result


def owned_regions(groups: list[KVCacheGroupSpec]) -> dict[tuple, list[str]]:
    from vllm.v1.core.kv_cache_utils import _get_per_layer_spec

    native = owner_groups(groups)
    independent = _deepseek_v4_pages(native) is not None
    homes = {}
    for group in native:
        by_spec = defaultdict(list)
        for name in group.layer_names:
            by_spec[_get_per_layer_spec(group, name)].append(name)
        offset = 0
        for spec, names in by_spec.items():
            view = (
                (spec.shapes, spec.dtypes)
                if isinstance(spec, MambaSpec)
                else (spec.num_states, spec.num_kv_heads, spec.head_size, spec.dtype)
            )
            for name in names:
                homes[name] = (
                    name if independent else offset,
                    spec.page_size_bytes,
                    view,
                )
                offset += spec.page_size_bytes
    ordinals: defaultdict[tuple, int] = defaultdict(int)
    regions: dict[tuple, list[str]] = {}
    for name, spec in owned_specs(groups).items():
        kind = (spec.owner, spec.block_shape, spec.dtype)
        key = (homes[spec.owner], spec.block_shape, spec.dtype, ordinals[kind])
        ordinals[kind] += 1
        regions.setdefault(key, []).append(name)
    return regions


@register_patch(
    target="vllm.v1.core.kv_cache_utils._project_kv_cache_groups_to_worker",
    reason=(
        "vLLM 0.31 rebuilds UniformTypeKVCacheSpecs on PP projection, dropping "
        "the owner relationship and allocation-only verification workspace. "
        "Project owners first, then attach their local components. Replace this "
        "adapter with the upstream platform cache builder after the version bump."
    ),
    build=True,
)
def _build_project_owned_caches():
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils._project_kv_cache_groups_to_worker

    @functools.wraps(original)
    def project(groups, worker_spec):
        aux = owned_specs(groups)
        if not aux:
            return original(groups, worker_spec)
        projected = original(owner_groups(groups), worker_spec)
        return attach_owned_caches(
            projected, {n: s for n, s in aux.items() if n in worker_spec}
        )

    return project


@register_patch(
    target="vllm.v1.core.kv_cache_utils.get_kv_cache_groups",
    reason=(
        "RBLN components must join their owner's existing block table. "
        "DeepSeek-V4 also requires whole per-layer tensors and separate bounded "
        "window pools. Use the upstream platform cache builder after the bump."
    ),
    build=True,
)
def _build_get_kv_cache_groups():
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils.get_kv_cache_groups

    @functools.wraps(original)
    def get_kv_cache_groups(vllm_config, kv_cache_spec):
        aux = {
            n: s for n, s in kv_cache_spec.items() if isinstance(s, RBLNBlockAuxSpec)
        }
        native = {n: s for n, s in kv_cache_spec.items() if n not in aux}
        groups = deepseek_v4_kv_cache_groups(vllm_config, native)
        if groups is None:
            groups = original(vllm_config, native)
        kv_cache_spec.update(native)
        return attach_owned_caches(groups, aux) if aux else groups

    return get_kv_cache_groups


@register_patch(
    target="vllm.v1.core.kv_cache_utils._get_kv_cache_bytes_per_block",
    reason=(
        "Budget shared owner components once per physical buffer. Upstream's "
        "largest-group estimate also cannot represent DeepSeek-V4's separate "
        "per-layer regions; fixed window pools do not grow with the paged pool."
    ),
    build=True,
)
def _build_get_kv_cache_bytes_per_block():
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils._get_kv_cache_bytes_per_block

    @functools.wraps(original)
    def _get_kv_cache_bytes_per_block(kv_cache_groups):
        if aux := owned_specs(kv_cache_groups):
            return _get_kv_cache_bytes_per_block(owner_groups(kv_cache_groups)) + sum(
                aux[names[0]].page_size_bytes
                for names in owned_regions(kv_cache_groups).values()
            )
        pages = _deepseek_v4_pages(kv_cache_groups)
        if pages is None:
            return original(kv_cache_groups)
        return sum(page for _, page, slots in pages if slots is None)

    return _get_kv_cache_bytes_per_block


@register_patch(
    target="vllm.v1.core.kv_cache_utils.get_kv_cache_config_from_groups",
    reason=(
        "Allocate contiguous owner components while preserving existing "
        "cross-group aliases. DeepSeek-V4 uses independent per-layer regions "
        "because its paged and window caches have different chiplet layouts."
    ),
    build=True,
)
def _build_get_kv_cache_config_from_groups():
    from vllm.v1.core import kv_cache_utils

    from vllm_rbln.v1.kv_cache import RBLNFixedKVCacheTensor

    original = kv_cache_utils.get_kv_cache_config_from_groups

    @functools.wraps(original)
    def get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, available_memory):
        if owned_specs(kv_cache_groups):
            native = owner_groups(kv_cache_groups)
            aux = owned_specs(kv_cache_groups)
            regions = owned_regions(kv_cache_groups)
            per_block = sum(aux[names[0]].page_size_bytes for names in regions.values())
            config = copy(vllm_config)
            config.cache_config = copy(vllm_config.cache_config)
            # Probe at one block to separate fixed bytes from pool growth.
            # Planning does not allocate tensors.
            config.cache_config.num_gpu_blocks_override = 1
            unit = get_kv_cache_config_from_groups(config, native, available_memory)
            native_per_block = kv_cache_utils._get_kv_cache_bytes_per_block(native)
            fixed_bytes = max(t.size for t in unit.kv_cache_tensors) - native_per_block
            num_blocks = kv_cache_utils.may_override_num_blocks(
                vllm_config,
                max(0, available_memory - fixed_bytes)
                // (native_per_block + per_block),
            )
            config.cache_config.num_gpu_blocks_override = num_blocks
            cache = get_kv_cache_config_from_groups(config, native, available_memory)
            offset = max(t.size for t in cache.kv_cache_tensors)
            total = offset + per_block * num_blocks
            for tensor in cache.kv_cache_tensors:
                tensor.size = total
            for names in regions.values():
                page = aux[names[0]].page_size_bytes
                cache.kv_cache_tensors.extend(
                    KVCacheTensor(
                        size=total,
                        layers=[name],
                        layer_stride=page * num_blocks,
                        block_stride=page,
                        offset=offset,
                    )
                    for name in names
                )
                offset += page * num_blocks
            cache.kv_cache_groups = kv_cache_groups
            return cache
        pages = (
            _deepseek_v4_pages(kv_cache_groups)
            if _is_deepseek_v4(vllm_config)
            else None
        )
        if pages is None:
            return original(vllm_config, kv_cache_groups, available_memory)
        fixed_bytes = sum(page * slots for _, page, slots in pages if slots is not None)
        bytes_per_block = sum(page for _, page, slots in pages if slots is None)
        num_blocks = kv_cache_utils.may_override_num_blocks(
            vllm_config,
            (available_memory - fixed_bytes) // bytes_per_block
            if bytes_per_block
            else 1,
        )
        size = fixed_bytes + bytes_per_block * num_blocks
        if vllm_config.cache_config.num_gpu_blocks_override is None and (
            num_blocks < 1 or size > available_memory
        ):
            raise ValueError(
                "DeepSeek-V4 fixed state slots exceed the available KV budget; "
                "reduce max_num_seqs or increase the KV memory budget."
            )
        tensors, offset = [], 0
        for name, page, slots in pages:
            extent = page * (num_blocks if slots is None else slots)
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

    return get_kv_cache_config_from_groups


@register_patch(
    target="vllm.v1.engine.core.get_kv_cache_configs",
    reason=(
        "vLLM 0.31 has no platform cache builder. RBLN needs owner-bound "
        "components without extra block IDs, allocation-only verification "
        "workspace, and fixed window pools preserved through PP reconciliation. "
        "Replace this adapter with the upstream builder after the version bump."
    ),
    build=True,
)
def _build_get_kv_cache_configs():
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.engine import core as engine_core
    from vllm.v1.kv_cache_interface import KVCacheSpecRegistry

    from vllm_rbln.v1.worker.utils import rescale_kv_cache_config

    original = engine_core.get_kv_cache_configs

    @functools.wraps(original)
    def get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory):
        from vllm.v1.kv_cache_interface import SlidingWindowSpec, iter_layer_specs

        if not _is_deepseek_v4(vllm_config) and not any(
            isinstance(s, RBLNBlockAuxSpec)
            for specs in kv_cache_specs
            for s in specs.values()
        ):
            return original(vllm_config, kv_cache_specs, available_memory)
        merged: dict[str, KVCacheSpec] = {}
        for specs in kv_cache_specs:
            for name, spec in specs.items():
                assert name not in merged or merged[name] == spec
                merged[name] = spec
        extra_tokens = max(0, vllm_config.num_prefill_lookahead_tokens - 1)
        for name, spec in merged.items():
            if isinstance(spec, SlidingWindowSpec):
                merged[name] = replace(spec, extra_retained_tokens=extra_tokens)
        global_groups = kv_cache_utils.get_kv_cache_groups(vllm_config, merged)
        for group in global_groups:
            KVCacheSpecRegistry.check_kv_cache_spec_registry(
                {str(i): s for i, s in enumerate(iter_layer_specs(group.kv_cache_spec))}
            )
        projected = [
            kv_cache_utils._project_kv_cache_groups_to_worker(global_groups, specs)
            for specs in kv_cache_specs
        ]
        page_bytes = [kv_cache_utils._pool_bytes_per_block(g) for g in projected]
        override = vllm_config.cache_config.num_gpu_blocks_override
        if override is not None:
            available_memory = [
                override * page
                + sum(
                    size * slots
                    for _, size, slots in (
                        _deepseek_v4_pages(owner_groups(groups)) or []
                    )
                    if slots is not None
                )
                for groups, page in zip(projected, page_bytes)
            ]
        check_memory = [
            memory - page for memory, page in zip(available_memory, page_bytes)
        ]
        if vllm_config.model_config.original_max_model_len == -1:
            kv_cache_utils._auto_fit_max_model_len(vllm_config, projected, check_memory)
        for groups, memory in zip(projected, check_memory):
            kv_cache_utils._check_enough_kv_cache_memory(
                memory,
                functools.partial(
                    kv_cache_utils._max_memory_usage_bytes_from_groups,
                    vllm_config,
                    groups,
                ),
                vllm_config.model_config.max_model_len,
                functools.partial(
                    kv_cache_utils._estimate_max_model_len_from_groups,
                    vllm_config,
                    groups,
                ),
            )
        configs = [
            kv_cache_utils.get_kv_cache_config_from_groups(vllm_config, groups, memory)
            for groups, memory in zip(projected, available_memory)
        ]
        num_blocks = min(
            (cfg.num_blocks for cfg, page in zip(configs, page_bytes) if page),
            default=1,
        )
        for cfg in configs:
            rescale_kv_cache_config(cfg, num_blocks)
            cfg.kv_tp_replicas = kv_cache_utils.kv_cache_groups_tp_replicas(
                cfg.kv_cache_groups,
                vllm_config.parallel_config.tensor_parallel_size,
                vllm_config.parallel_config.decode_context_parallel_size,
            )
        return configs

    return get_kv_cache_configs
