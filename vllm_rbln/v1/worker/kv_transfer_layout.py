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

"""Engine-owned block-state geometry for the standard MP connector."""

from copy import deepcopy
from dataclasses import replace
from math import prod

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec, RBLNSlidingWindowSpec


def discover_block_aux_specs(vllm_config: VllmConfig) -> dict[str, RBLNBlockAuxSpec]:
    """Read the per-block regions declared by the loaded engine layers."""
    specs: dict[str, RBLNBlockAuxSpec] = {}
    for name, module in vllm_config.compilation_config.static_forward_context.items():
        get_spec = getattr(module, "get_aux_cache_spec", None)
        if get_spec is not None and (spec := get_spec(vllm_config)) is not None:
            if not isinstance(spec, RBLNBlockAuxSpec):
                raise TypeError(f"{name}: expected RBLNBlockAuxSpec, got {type(spec)}")
            specs[name] = spec
    return specs


class BlockStateTransferLayout:
    """Describe existing kernel allocations through standard cache groups.

    The scheduler's groups and block ids are unchanged. Recurrent and auxiliary
    regions register as dense byte rows beside their owners; no buffer is copied
    or allocated. Native connectors continue to receive the kernel geometry.

    A sliding window narrower than a scheduler block is served by kernel pages
    of window size, several per block. The connector moves whole blocks: the
    pages register as one block-sized view and the reported window rounds up to
    whole blocks, which still covers every page the scheduler keeps.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        native_config: KVCacheConfig,
        aux_specs: dict[str, RBLNBlockAuxSpec],
    ) -> None:
        self.block_states: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
        self.paged_windows: set[str] = set()
        projected_groups: list[dict[str, KVCacheSpec]] = []
        owners: dict[str, tuple[int, KVCacheSpec]] = {}
        missing_group = None
        group_gap = None
        for index, group in enumerate(native_config.kv_cache_groups):
            spec = group.kv_cache_spec
            transferred = group.enable_kv_transfer and spec.prefix_cacheable
            if transferred and not group.layer_names:
                missing_group = index if missing_group is None else missing_group
            elif transferred and missing_group is not None and group_gap is None:
                group_gap = ValueError(
                    f"Pipeline stage has no layer of cache group {missing_group} "
                    f"before group {index}; MP object groups would be misnumbered"
                )
            layer_specs = (
                spec.kv_cache_specs
                if isinstance(spec, UniformTypeKVCacheSpecs)
                else dict.fromkeys(group.layer_names, spec)
            )
            projected: dict[str, KVCacheSpec] = {}
            for name in group.layer_names:
                layer_spec = layer_specs[name]
                owners[name] = index, layer_spec
                if not transferred or not layer_spec.prefix_cacheable:
                    continue
                if isinstance(layer_spec, MambaSpec):
                    if len(layer_spec.shapes) != 1 or len(layer_spec.dtypes) != 1:
                        raise ValueError(f"{name}: expected one RBLN recurrent state")
                    shape, dtype = layer_spec.shapes[0], layer_spec.dtypes[0]
                    self.block_states[name] = shape, dtype
                    width = layer_spec.real_page_size_bytes
                    layer_spec = replace(
                        layer_spec,
                        shapes=((width,),),
                        dtypes=(torch.int8,),
                        page_size_padded=None,
                    )
                elif isinstance(layer_spec, RBLNSlidingWindowSpec):
                    raise ValueError(
                        f"{name}: a sliding window shifted in place inside one "
                        "block has no per-chunk blocks for the MP connector"
                    )
                elif (
                    isinstance(layer_spec, SlidingWindowSpec)
                    and layer_spec.sliding_window % layer_spec.block_size
                ):
                    self.paged_windows.add(name)
                    window = cdiv(layer_spec.sliding_window, layer_spec.block_size)
                    layer_spec = replace(
                        layer_spec, sliding_window=window * layer_spec.block_size
                    )
                projected[name] = layer_spec
            projected_groups.append(projected)

        for name, aux in aux_specs.items():
            if not aux.prefix_cacheable or aux.verify_only:
                continue
            if aux.owner not in owners:
                raise ValueError(f"{name}: unknown KV cache owner {aux.owner!r}")
            index, owner_spec = owners[aux.owner]
            projected = projected_groups[index]
            if aux.owner not in projected:
                continue
            if name in owners:
                raise ValueError(f"{name}: auxiliary cache is already a grouped layer")
            width = aux.page_size_bytes
            if isinstance(owner_spec, MambaSpec):
                spec = replace(
                    owner_spec,
                    shapes=((width,),),
                    dtypes=(torch.int8,),
                    page_size_padded=None,
                )
            elif isinstance(owner_spec, MLAAttentionSpec):
                if aux.head_axis is not None:
                    raise ValueError(
                        f"{name}: a sharded auxiliary cannot inherit its MLA "
                        "owner's replicated transfer semantics"
                    )
                spec = replace(
                    owner_spec,
                    tokens_per_state=owner_spec.block_size,
                    head_size=width,
                    dtype=torch.int8,
                    page_size_padded=None,
                    storage_block_size=None,
                    alignment=None,
                    state_content_bytes=None,
                    num_head_slots=None,
                )
            else:
                raise ValueError(
                    f"{name}: block-state owner must be Mamba or MLA, "
                    f"got {type(owner_spec).__name__}"
                )
            projected[name] = spec
            self.block_states[name] = aux.block_shape, aux.dtype
        groups = []
        for group, projected in zip(
            native_config.kv_cache_groups, projected_groups, strict=True
        ):
            spec = group.kv_cache_spec
            original = (
                spec.kv_cache_specs
                if isinstance(spec, UniformTypeKVCacheSpecs)
                else dict.fromkeys(group.layer_names, spec)
            )
            if projected == original:
                groups.append(group)
                continue
            if projected:
                first = next(iter(projected.values()))
                spec = (
                    first
                    if all(value == first for value in projected.values())
                    else UniformTypeKVCacheSpecs(
                        block_size=spec.block_size, kv_cache_specs=projected
                    )
                )
            groups.append(
                replace(group, layer_names=list(projected), kv_cache_spec=spec)
            )
        # Only a projected config renumbers groups; a native one passes as is.
        if group_gap is not None and self.projects:
            raise group_gap
        if not any(group.layer_names for group in groups):
            raise ValueError(
                "LMCache MP cannot register a stage with no transferable caches"
            )
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        if self.block_states and extra.get(
            "lmcache.mp.mp_transfer_mode", "auto"
        ) not in ("auto", "engine_driven"):
            raise ValueError("RBLN block-state transfer requires engine_driven mode")
        self.kv_cache_config = replace(
            native_config,
            kv_cache_groups=groups,
            kv_cache_tensors=deepcopy(native_config.kv_cache_tensors),
        )

    @property
    def projects(self) -> bool:
        """Whether any cache registers differently from the kernel geometry."""
        return bool(self.block_states or self.paged_windows)

    def register_caches(
        self, caches: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Return live allocations in owner-group order, with byte-row state views.

        Unknown names (draft aliases and non-transferred scratch) are excluded.
        Shape, dtype, block count and contiguity must match the engine declaration.
        A call after resizing rebuilds every view from the new kernel tensors.
        """
        result: dict[str, torch.Tensor] = {}
        for group in self.kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                cache = caches[name]
                if name in self.block_states:
                    shape, dtype = self.block_states[name]
                    actual = tuple(cache.shape[1:])
                    if (
                        cache.dtype != dtype
                        or actual != shape
                        or cache.shape[0] != self.kv_cache_config.num_blocks
                        or not cache.is_contiguous()
                    ):
                        raise ValueError(
                            f"{name}: expected {self.kv_cache_config.num_blocks} "
                            f"contiguous blocks of {shape} {dtype}, got "
                            f"{tuple(cache.shape)} {cache.dtype} "
                            f"stride {cache.stride()}"
                        )
                    cache = cache.view(cache.shape[0], 1, prod(shape)).view(torch.int8)
                elif name in self.paged_windows:
                    blocks = self.kv_cache_config.num_blocks
                    pages = cache.shape[0]
                    if pages % blocks or not cache.is_contiguous():
                        raise ValueError(
                            f"{name}: expected contiguous kernel pages tiling "
                            f"{blocks} blocks, got {tuple(cache.shape)} "
                            f"stride {cache.stride()}"
                        )
                    *head, tokens, width = cache.shape[1:]
                    cache = cache.view(blocks, *head, tokens * pages // blocks, width)
                elif cache.dim() == 2:
                    cache = cache.unsqueeze(-1)
                result[name] = cache
        return result
