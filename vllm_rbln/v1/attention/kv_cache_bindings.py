# Copyright 2025 Rebellions Inc. All rights reserved.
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

import math
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from vllm.forward_context import get_forward_context

if TYPE_CHECKING:
    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionMetadata,
    )
    from vllm_rbln.v1.attention.backends.gdn_attn import RBLNGDNAttentionMetadata


def _storage_key(tensor: torch.Tensor) -> tuple[int, int]:
    """Return a hashable key that identifies the tensor's underlying storage.

    Meta tensors have no real storage, so we use the storage object identity
    which is shared across views of the same base tensor.
    """
    storage = tensor.untyped_storage()
    if tensor.device.type == "meta":
        return (id(storage), storage.nbytes())
    return (storage.data_ptr(), storage.nbytes())


def kv_cache_tensor_key(
    tensor: torch.Tensor,
) -> tuple[torch.device, int, int, int, int]:
    """A cache's byte window, independent of its dtype or dense view shape."""
    return (
        tensor.device,
        *_storage_key(tensor),
        tensor.storage_offset() * tensor.element_size(),
        tensor.numel() * tensor.element_size(),
    )


@dataclass(frozen=True)
class KVCacheViewInfo:
    base_index: int = -1
    view_dtype: torch.dtype | None = None
    view_shape: tuple[int, ...] | None = None
    permute_order: tuple[int, ...] | None = None
    select_index: int | None = None
    # Axis of `view_shape` taken from the base at view time, scaled by
    # dynamic_scale = (num, den), so a dynamic num_blocks is not specialized.
    dynamic_axis: int | None = None
    dynamic_scale: tuple[int, int] = (1, 1)


def build_kv_cache_base_bindings(
    kv_cache_bases_by_layer: dict[str, torch.Tensor],
    kv_cache_view_infos_by_layer: dict[str, KVCacheViewInfo],
    canonical_layers: Collection[str],
    *,
    layer_names: Sequence[str],
) -> tuple[list[torch.Tensor], list[KVCacheViewInfo]]:
    """Deduplicate KV cache inputs by storage and capture per-layer view info.

    Layers share an input only where they also view the storage in one shape, so
    every input is bound in the shape its layers read and each view of a storage
    is its own graph input. A storage its layers view in more than one dtype is
    bound once, in the shape of its layer in `canonical_layers` (every such
    storage needs one), and the other layers view that base.
    """
    assert len(layer_names) == len(kv_cache_view_infos_by_layer) and set(
        layer_names
    ) == set(kv_cache_view_infos_by_layer), (
        "KV cache order must name every cache exactly once"
    )
    base_tensors: list[torch.Tensor] = []
    view_infos: list[KVCacheViewInfo] = []
    base_index_by_view: dict[tuple, int] = {}
    canonical_bases = {
        kv_cache_tensor_key(kv_cache_bases_by_layer[name]): kv_cache_bases_by_layer[
            name
        ]
        for name in canonical_layers
    }

    dtypes_by_window: dict[tuple, set[torch.dtype]] = defaultdict(set)
    for layer_name in layer_names:
        base_tensor = kv_cache_bases_by_layer[layer_name]
        dtypes_by_window[kv_cache_tensor_key(base_tensor)].add(base_tensor.dtype)

    for layer_name in layer_names:
        base_tensor = kv_cache_bases_by_layer[layer_name]
        # The byte window and not just the storage: layers share a buffer only
        # where they are the same cache, and collapsing distinct windows would
        # hand every one of them the first window's bytes.
        window = kv_cache_tensor_key(base_tensor)
        per_view = len(dtypes_by_window[window]) == 1
        view_key = (*window, tuple(base_tensor.shape)) if per_view else window
        base_index = base_index_by_view.get(view_key)
        if base_index is None:
            base_index = len(base_tensors)
            base_index_by_view[view_key] = base_index
            if per_view:
                base_tensors.append(base_tensor)
            else:
                assert window in canonical_bases, (
                    f"the KV cache storage of {layer_name} has no layer in "
                    "canonical_layers"
                )
                base_tensors.append(canonical_bases[window])

        view_info = kv_cache_view_infos_by_layer[layer_name]
        if view_info.view_dtype == base_tensors[base_index].dtype:
            # Only layers of another dtype on the base's extent take a dtype view.
            view_info = replace(view_info, view_dtype=None)
        if view_info.dynamic_axis is not None and view_info.view_shape is not None:
            axis = view_info.dynamic_axis
            # materialize_kv_cache_view reads the extent after the dtype view.
            as_viewed = base_tensors[base_index]
            if view_info.view_dtype is not None:
                as_viewed = as_viewed.view(view_info.view_dtype)
            view_info = replace(
                view_info,
                dynamic_scale=_reduced_ratio(
                    view_info.view_shape[axis], int(as_viewed.shape[axis])
                ),
            )
        view_infos.append(replace(view_info, base_index=base_index))

    return base_tensors, view_infos


def attention_block_axis(use_custom_kernel: bool) -> int:
    """Which axis of the paged attention KV cache `num_blocks` sits on.

    The layout belongs to whichever kernel reads the cache: rbln_custom_ops
    reads `[num_blocks, 2, ...]`, rbln_triton_ops still reads
    `[2, num_blocks, ...]`, and `use_custom_kernel` is what routes attention to
    the latter. A setting of its own could disagree with the namespace in use,
    and nothing would catch that. Goes away once the triton kernels move.
    """
    return 1 if use_custom_kernel else 0


def kv_cache_dynamic_axis(
    attn_backend: Any,
    kernel_num_blocks: int,
    kernel_block_size: int,
    kv_cache_spec: Any,
    cache_dtype: str,
    stride_order: Sequence[int],
) -> int:
    """The axis of the backend's KV shape (in stride order) that grows with
    `num_blocks`: `attention_block_axis` for the paged layout, dim 0 for MLA's
    `[num_blocks, block_size, latent]`, wherever the stride order puts it."""

    def shape(num_blocks: int) -> tuple[int, ...]:
        raw = attn_backend.get_kv_cache_shape(
            num_blocks,
            kernel_block_size,
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size,
            cache_dtype_str=cache_dtype,
        )
        return tuple(raw[i] for i in stride_order)

    at_n, at_n1 = shape(kernel_num_blocks), shape(kernel_num_blocks + 1)
    axes = [i for i, (a, b) in enumerate(zip(at_n, at_n1)) if a != b]
    if len(axes) != 1:
        raise ValueError(
            f"KV cache shape {at_n} does not grow along exactly one dim with "
            f"num_blocks (changed dims: {axes})"
        )
    return axes[0]


def _reduced_ratio(numerator: int, denominator: int) -> tuple[int, int]:
    g = math.gcd(numerator, denominator)
    return numerator // g, denominator // g


def materialize_kv_cache_view(
    base_tensors: list[torch.Tensor], view_info: KVCacheViewInfo
) -> torch.Tensor:
    """Rebuild a layer-local KV cache view from a deduplicated base tensor."""
    tensor = base_tensors[view_info.base_index]
    if view_info.view_dtype is not None:
        tensor = tensor.view(view_info.view_dtype)
    if view_info.view_shape is not None:
        shape = list(view_info.view_shape)
        if view_info.dynamic_axis is not None:
            axis = view_info.dynamic_axis
            num, den = view_info.dynamic_scale
            extent = tensor.shape[axis]
            if den > 1:
                # Lets dynamo simplify extent // den; a -1 here leaves an
                # unsimplified floordiv in every other dim.
                torch._check(extent % den == 0)
                extent = extent // den
            shape[axis] = extent * num
        tensor = tensor.view(shape)
    if view_info.permute_order is not None:
        tensor = tensor.permute(*view_info.permute_order)
    if view_info.select_index is not None:
        tensor = tensor.select(0, view_info.select_index)
    return tensor


# NOTE(RBLN) - To represent kv cache as model input,
# modify attention instead of using the attention layer's embedded
# kv cache (self.kv_cache); use attention metadata's kv cache.
# attention metadata's kv cache must equal the attention layer's
# embedded kv cache.
def resolve_kv_cache(
    attn_metadata: "RBLNFlashAttentionMetadata | RBLNGDNAttentionMetadata",
    cache_name: str,
) -> torch.Tensor:
    """Resolve the KV cache for a given layer, either from deduplicated
    base tensors (for torch.export compatibility) or from the direct list."""
    position = attn_metadata.kv_cache_positions[cache_name]
    kv_cache_view_infos = getattr(attn_metadata, "kv_cache_view_infos", None)
    forward_context = get_forward_context()
    additional_kwargs = getattr(forward_context, "additional_kwargs", {}) or {}
    kv_cache_bases = additional_kwargs.get("kv_cache_bases")
    if kv_cache_bases and kv_cache_view_infos:
        assert position < len(kv_cache_view_infos)
        return materialize_kv_cache_view(kv_cache_bases, kv_cache_view_infos[position])

    assert attn_metadata.kv_caches is not None
    assert position < len(attn_metadata.kv_caches)
    return attn_metadata.kv_caches[position]


def attach_kv_cache_bindings(
    attn_metadata: Any,
    kv_caches: list[torch.Tensor] | None,
    kv_cache_bases: list[torch.Tensor] | None,
    kv_cache_view_infos: list[KVCacheViewInfo] | None,
    kv_cache_positions: dict[str, int],
) -> None:
    """Attach either per-layer KV views or deduplicated bases to metadata."""
    attn_metadata.kv_cache_positions = kv_cache_positions
    if kv_cache_bases and kv_cache_view_infos:
        attn_metadata.kv_caches = None
        attn_metadata.kv_cache_view_infos = kv_cache_view_infos
        return

    attn_metadata.kv_caches = kv_caches
    attn_metadata.kv_cache_view_infos = None


def build_kv_cache_forward_context_kwargs(
    kv_cache_bases: list[torch.Tensor] | None,
) -> dict[str, tuple[torch.Tensor, ...]]:
    if not kv_cache_bases:
        return {}
    return {"kv_cache_bases": tuple(kv_cache_bases)}


def validate_shared_attention_kv_cache_contiguity(
    kv_caches: dict[str, torch.Tensor],
    kv_cache_bases_by_layer: dict[str, torch.Tensor],
    kv_cache_view_infos_by_layer: dict[str, KVCacheViewInfo],
) -> None:
    layers_by_storage: dict[tuple[int, int], list[str]] = defaultdict(list)

    for layer_name in kv_cache_view_infos_by_layer:
        base_tensor = kv_cache_bases_by_layer.get(layer_name)
        kv_cache = kv_caches.get(layer_name)
        if base_tensor is None or kv_cache is None:
            continue
        storage_key = _storage_key(base_tensor)
        layers_by_storage[storage_key].append(layer_name)

    for layer_names in layers_by_storage.values():
        if len(layer_names) <= 1:
            continue

        non_contiguous = [
            layer_name
            for layer_name in layer_names
            if not kv_caches[layer_name].is_contiguous()
        ]
        if not non_contiguous:
            continue

        layer_summaries = ", ".join(
            (
                f"{layer_name}(shape={tuple(kv_caches[layer_name].shape)}, "
                f"stride={tuple(kv_caches[layer_name].stride())})"
            )
            for layer_name in non_contiguous
        )
        raise ValueError(
            "Shared attention KV cache tensors must be contiguous. "
            f"Non-contiguous layers: {layer_summaries}"
        )


ViewKey = tuple[torch.dtype, tuple[int, ...]]


def kv_view_layouts_from_programs(
    programs: Sequence[Any], views: Collection[ViewKey]
) -> dict[ViewKey, Any]:
    """The device layout each KV view's input port declares, by (dtype, view shape).

    A dynamic dim of a port matches any extent. A view whose ports declare more
    than one layout is left out.
    """
    from rebel._C import vmem

    found: dict[ViewKey, set[int]] = defaultdict(set)
    for program in programs:
        executor = program.runtime._executor
        for port, spec in enumerate(program.input_specs):
            pattern = _port_shape_pattern(spec)
            matches = [
                view
                for view in views
                if view[0] == spec.dtype
                and len(view[1]) == len(pattern)
                and all(p is None or p == d for p, d in zip(pattern, view[1]))
            ]
            if not matches or not executor.has_input_device_config(port):
                continue
            layout = vmem.create_view_layout(executor.get_input_device_config(port))
            for view in matches:
                found[view].add(layout)
    return {
        view: torch.rbln.ViewLayout(next(iter(ids)), view[0], view[1], ())
        for view, ids in found.items()
        if len(ids) == 1
    }


def _port_shape_pattern(spec: Any) -> tuple[int | None, ...]:
    placement = spec.physical_placement
    if placement is None or len(placement.shape) != len(spec.shape):
        return tuple(spec.shape)
    return tuple(
        size if isinstance(dim, int) else None
        for size, dim in zip(spec.shape, placement.shape)
    )


def sub_block_copy_pairs(
    kv_cache: torch.Tensor,
    axis: int,
    src: int,
    dst: int,
    num_tokens: int,
    per_block: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """(dst, src) views of the first num_tokens rows of a manager block.

    A manager block is per_block kernel blocks on `axis`: the leading whole
    kernel blocks go as they are, the rest as the head rows of the next one.
    """
    kernel_rows = kv_cache.shape[-2]
    whole, tail = divmod(num_tokens, kernel_rows)
    whole = min(whole, per_block)
    pairs = []
    if whole:
        pairs.append(
            (
                kv_cache.narrow(axis, dst * per_block, whole),
                kv_cache.narrow(axis, src * per_block, whole),
            )
        )
    if tail and whole < per_block:
        pairs.append(
            (
                kv_cache.narrow(axis, dst * per_block + whole, 1)[..., :tail, :],
                kv_cache.narrow(axis, src * per_block + whole, 1)[..., :tail, :],
            )
        )
    return pairs
