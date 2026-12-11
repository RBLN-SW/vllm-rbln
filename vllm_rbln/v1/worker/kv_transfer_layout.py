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

"""Engine-owned kernel-block window geometry for connectors that address blocks."""

from copy import deepcopy
from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.v1.kv_cache import RBLNSlidingWindowSpec


class PagedWindowTransferLayout:
    """Describe existing kernel allocations through standard cache groups.

    The scheduler's groups and block ids are unchanged, and no buffer is copied
    or allocated. Native connectors continue to receive the kernel geometry.

    A sliding window narrower than a scheduler block is served by kernel blocks
    of window size, several per scheduler block. The connector moves whole
    scheduler blocks: the kernel blocks register as one block-sized view and the
    reported window rounds up to whole blocks, which still covers every kernel
    block the scheduler keeps.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        native_config: KVCacheConfig,
    ) -> None:
        self.paged_windows: set[str] = set()
        projected_groups: list[dict[str, KVCacheSpec]] = []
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
                    f"before group {index}; the connector's groups would be misnumbered"
                )
            layer_specs = (
                spec.kv_cache_specs
                if isinstance(spec, UniformTypeKVCacheSpecs)
                else dict.fromkeys(group.layer_names, spec)
            )
            projected: dict[str, KVCacheSpec] = {}
            for name in group.layer_names:
                layer_spec = layer_specs[name]
                if not transferred or not layer_spec.prefix_cacheable:
                    continue
                if isinstance(layer_spec, RBLNSlidingWindowSpec):
                    raise ValueError(
                        f"{name}: a sliding window shifted in place inside one "
                        "block has no per-chunk blocks for a block-addressed connector"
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
                "A block-addressed connector cannot register a stage with no "
                "transferable caches"
            )
        self.kv_cache_config = replace(
            native_config,
            kv_cache_groups=groups,
            kv_cache_tensors=deepcopy(native_config.kv_cache_tensors),
        )

    @property
    def projects(self) -> bool:
        """Whether any cache registers differently from the kernel geometry."""
        return bool(self.paged_windows)

    def register_caches(
        self, caches: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Return live allocations in group order, kernel-block windows as blocks.

        Unknown names (draft aliases and non-transferred scratch) are excluded.
        A call after resizing rebuilds every view from the new kernel tensors.
        """
        result: dict[str, torch.Tensor] = {}
        for group in self.kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                cache = caches[name]
                if name in self.paged_windows:
                    blocks = self.kv_cache_config.num_blocks
                    kernel_blocks = cache.shape[0]
                    if kernel_blocks % blocks or not cache.is_contiguous():
                        raise ValueError(
                            f"{name}: expected contiguous kernel blocks tiling "
                            f"{blocks} blocks, got {tuple(cache.shape)} "
                            f"stride {cache.stride()}"
                        )
                    *head, tokens, width = cache.shape[1:]
                    cache = cache.view(
                        blocks, *head, tokens * kernel_blocks // blocks, width
                    )
                elif cache.dim() == 2:
                    cache = cache.unsqueeze(-1)
                result[name] = cache
        return result
