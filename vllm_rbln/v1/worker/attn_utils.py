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

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
)
from vllm.v1.worker.gpu.attn_utils import get_shared_kv_cache_layers
from vllm.v1.worker.utils import AttentionGroup, bind_kv_cache_to_layers

from vllm_rbln.logger import init_logger
from vllm_rbln.v1.attention.kv_cache_bindings import (
    KVCacheViewInfo,
    attach_kv_cache_bindings,
    build_kv_cache_base_bindings,
    kv_cache_dynamic_axis,
    validate_shared_attention_kv_cache_contiguity,
)
from vllm_rbln.v1.core.utils import is_strict_kv_producer
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec, RBLNFixedKVCacheTensor
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.utils import (
    canonical_kv_layers,
    dynamic_kv_enabled,
    get_kv_cache_names,
    kv_cache_extents,
)

logger = init_logger(__name__)


@dataclass
class KVCaches:
    """The KV caches as the graph takes them.

    `caches[i]` is layer `names[i]`'s view. When layers share a storage,
    `bases` holds one tensor a storage and `view_infos[i]` how the graph views
    layer i out of it; both stay empty when no storage is shared, and the
    graph takes the views themselves.
    """

    names: list[str]
    caches: list[torch.Tensor]
    positions: dict[str, int]
    bases: list[torch.Tensor]
    view_infos: list[KVCacheViewInfo]
    # Layer name -> which axis of its view a block indexes.
    block_axes: dict[str, int]


def init_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    attn_groups: list[list[AttentionGroup]],
    kernel_block_sizes: list[int],
    device: torch.device,
    fixed_buffers: dict[str, torch.Tensor],
) -> KVCaches:
    """Allocate the planned KV cache and bind it to the attention layers.

    One buffer an extent rather than one pool the layers slice: a graph input
    is a whole tensor, and Dynamo refuses a slice's offset. Layers on one extent
    share its buffer. A recurrent state (`MambaSpec`) is one state a block. A
    layer's block-aux caches (`get_aux_cache_spec`) sit outside the plan, a row
    a block, on tensors of their own that the owners on one extent share.

    A fixed-capacity cache (`RBLNFixedKVCacheTensor`) does not grow with the
    block count: it is allocated once into `fixed_buffers`, which the caller
    keeps across a dynamic-KV resize, and its block axis is not dynamic.
    """
    extent_of = kv_cache_extents(kv_cache_config)
    fixed = {
        name
        for tensor in kv_cache_config.kv_cache_tensors
        if isinstance(tensor, RBLNFixedKVCacheTensor)
        for name in tensor.layers
    }
    buffers: dict[tuple[int, int], torch.Tensor] = {
        extent: torch.empty(extent[1], dtype=torch.int8, device=device)
        for extent in {e for name, e in extent_of.items() if name not in fixed}
    }
    for name in fixed:
        if name not in fixed_buffers:
            fixed_buffers[name] = torch.empty(
                extent_of[name][1], dtype=torch.int8, device=device
            )
        buffers[extent_of[name]] = fixed_buffers[name]
    cache_dtype = vllm_config.cache_config.cache_dtype
    dynamic = dynamic_kv_enabled(vllm_config)

    # A layer that reads another's KV (Gemma4 MTP's draft) views its cache.
    shared = get_shared_kv_cache_layers(vllm_config)
    kv_caches: dict[str, torch.Tensor] = {}
    bases_by_layer: dict[str, torch.Tensor] = {}
    view_infos_by_layer: dict[str, KVCacheViewInfo] = {}
    block_axes: dict[str, int] = {}
    layer_specs: dict[str, KVCacheSpec] = {}
    for groups in attn_groups:
        for attn_group in groups:
            spec = attn_group.kv_cache_spec
            if isinstance(spec, MambaSpec):
                if len(spec.shapes) != 1 or (
                    spec.real_page_size_bytes != spec.page_size_bytes
                ):
                    raise NotImplementedError(
                        "RBLN allocates a MambaSpec of one state that fills its "
                        f"page, got {spec}"
                    )
                for layer_name in attn_group.layer_names:
                    layer_specs[layer_name] = spec
                    raw = buffers[extent_of[layer_name]]
                    shape = (raw.numel() // spec.page_size_bytes, *spec.shapes[0])
                    typed_base = raw.view(spec.dtypes[0]).view(shape)
                    kv_caches[layer_name] = typed_base
                    if dynamic:
                        torch._dynamo.mark_dynamic(typed_base, 0)
                    block_axes[layer_name] = 0
                    bases_by_layer[layer_name] = typed_base
                    view_infos_by_layer[layer_name] = KVCacheViewInfo(
                        view_dtype=spec.dtypes[0],
                        view_shape=shape,
                        permute_order=tuple(range(len(shape))),
                        dynamic_axis=0 if dynamic else None,
                    )
                continue
            if not isinstance(spec, AttentionSpec):
                raise NotImplementedError(
                    f"The RBLN model runner does not allocate {spec} yet."
                )
            backend = attn_group.backend
            kernel_block_size = kernel_block_sizes[attn_group.kv_cache_group_id]
            for layer_name in attn_group.layer_names:
                if layer_name in shared:
                    continue
                layer_specs[layer_name] = spec
                raw = buffers[extent_of[layer_name]]
                assert raw.numel() % spec.page_size_bytes == 0
                kernel_num_blocks = (raw.numel() // spec.page_size_bytes) * (
                    spec.block_size // kernel_block_size
                )
                shape = backend.get_kv_cache_shape(
                    kernel_num_blocks,
                    kernel_block_size,
                    spec.num_kv_heads,
                    spec.head_size,
                    cache_dtype_str=cache_dtype,
                )
                try:
                    stride_order = backend.get_kv_cache_stride_order()
                    assert len(stride_order) == len(shape)
                except (AttributeError, NotImplementedError):
                    stride_order = tuple(range(len(shape)))
                # Allocate in the backend's stride order and view it back in the
                # backend's shape, which may leave the view non-contiguous.
                shape = tuple(shape[i] for i in stride_order)
                inv_order = [stride_order.index(i) for i in range(len(stride_order))]
                base_block_axis = kv_cache_dynamic_axis(
                    backend,
                    kernel_num_blocks,
                    kernel_block_size,
                    spec,
                    cache_dtype,
                    stride_order,
                )
                view_block_axis = inv_order.index(base_block_axis)
                block_axes[layer_name] = view_block_axis
                # A backend-native shape, so export never sees one giant dim.
                typed_base = raw.view(spec.dtype).view(shape)
                kv_caches[layer_name] = typed_base.permute(*inv_order)
                layer_dynamic = dynamic and layer_name not in fixed
                if layer_dynamic:
                    # The graph input when no base is shared across layers;
                    # a no-op otherwise.
                    torch._dynamo.mark_dynamic(kv_caches[layer_name], view_block_axis)
                bases_by_layer[layer_name] = typed_base
                view_infos_by_layer[layer_name] = KVCacheViewInfo(
                    view_dtype=spec.dtype,
                    view_shape=shape,
                    permute_order=tuple(inv_order),
                    dynamic_axis=base_block_axis if layer_dynamic else None,
                )

    for layer_name, target in shared.items():
        kv_caches[layer_name] = kv_caches[target]
        bases_by_layer[layer_name] = bases_by_layer[target]
        view_infos_by_layer[layer_name] = view_infos_by_layer[target]
        block_axes[layer_name] = block_axes[target]

    aux_tensors: dict[tuple, torch.Tensor] = {}
    ordinals: defaultdict[tuple, int] = defaultdict(int)
    forward_context = vllm_config.compilation_config.static_forward_context
    strict_kv_producer = is_strict_kv_producer(vllm_config)
    # An encoder-only instance registers the language model's layers but
    # caches none of them, so no owner holds a block to hang an aux cache on.
    aux_candidates = forward_context.items() if kv_cache_config.kv_cache_groups else ()
    for layer_name, module in aux_candidates:
        get_aux_spec = getattr(module, "get_aux_cache_spec", None)
        if get_aux_spec is None:
            continue
        aux_spec = get_aux_spec(vllm_config)
        assert isinstance(aux_spec, RBLNBlockAuxSpec), aux_spec
        if aux_spec.verify_only and strict_kv_producer:
            # A producer verifies no drafts, so nothing reads it.
            continue
        shape = (kv_cache_config.num_blocks, *aux_spec.block_shape)
        kind = (aux_spec.owner, shape, aux_spec.dtype)
        home = (
            extent_of[aux_spec.owner],
            view_infos_by_layer[aux_spec.owner].view_shape,
        )
        key = (home, shape, aux_spec.dtype, ordinals[kind])
        ordinals[kind] += 1
        if (cache := aux_tensors.get(key)) is None:
            cache = torch.empty(shape, dtype=aux_spec.dtype, device=device)
            if dynamic:
                torch._dynamo.mark_dynamic(cache, 0)
            aux_tensors[key] = cache
        kv_caches[layer_name] = cache
        block_axes[layer_name] = 0
        bases_by_layer[layer_name] = cache
        view_infos_by_layer[layer_name] = KVCacheViewInfo(
            view_dtype=aux_spec.dtype,
            view_shape=shape,
            permute_order=tuple(range(len(shape))),
            dynamic_axis=0 if dynamic else None,
        )

    validate_shared_attention_kv_cache_contiguity(
        kv_caches, bases_by_layer, view_infos_by_layer
    )
    names = get_kv_cache_names(kv_caches)
    # An aux cache is outside the plan, so no canonical layer names its
    # storage; the aux layers on one view it in one shape.
    bases, view_infos = build_kv_cache_base_bindings(
        bases_by_layer,
        view_infos_by_layer,
        canonical_kv_layers(kv_cache_config, layer_specs)
        | {name for name in kv_caches if name not in extent_of and name not in shared},
        layer_names=names,
    )
    # Each layer on a storage of its own: the views are the graph inputs.
    if len(bases) == len(view_infos):
        bases, view_infos = [], []
    if dynamic and bases:
        # The graph inputs then, the per-layer views built inside the graph.
        base_axes = {
            info.base_index: info.dynamic_axis
            for info in view_infos
            if info.dynamic_axis is not None
        }
        for index, axis in base_axes.items():
            torch._dynamo.mark_dynamic(bases[index], axis)
    if dynamic:
        logger.info(
            "[Dynamic KV] mark_dynamic applied to %d %s.",
            len(bases) or len(names),
            "deduped base(s)" if bases else "layer(s)",
        )

    # Bound on the layers too, for the code that reads them there. Attention
    # reads the cache from its metadata instead.
    bind_kv_cache_to_layers(kv_caches, forward_context)

    return KVCaches(
        names=names,
        caches=[kv_caches[name] for name in names],
        positions={name: i for i, name in enumerate(names)},
        bases=bases,
        view_infos=view_infos,
        block_axes=block_axes,
    )


def map_to_kernel_block_table(
    block_table: np.ndarray, attn_group: AttentionGroup
) -> np.ndarray:
    """Upstream's `AttentionGroup.map_to_kernel_block_table` on the host: kernel
    block j of block b is b * stride + j. A null entry stays null, so the
    entries past a request's blocks stay the null block the RBLN prefill's
    multi-block store needs there.

    Runs every step on a table `max_model_len` wide, so only the non-null
    entries are mapped: a sliding-window row, the only kind split today, holds
    a window's worth of blocks however long the request is."""
    if attn_group.kernel_block_size is None:
        return block_table
    per_block = attn_group.kv_cache_spec.block_size // attn_group.kernel_block_size
    stride = attn_group.kernel_block_stride or per_block
    kernel = np.full((*block_table.shape, per_block), NULL_BLOCK_ID, dtype=np.int32)
    rows, cols = np.nonzero(block_table != NULL_BLOCK_ID)
    kernel[rows, cols] = block_table[rows, cols, None] * stride + np.arange(
        per_block, dtype=np.int32
    )
    return kernel.reshape(*block_table.shape[:-1], -1)


def build_attn_metadata(
    input_batch: InputBatch,
    block_tables: tuple[np.ndarray, ...],
    attn_groups: list[list[AttentionGroup]],
    kv_caches: KVCaches,
    build_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Upstream's loop: a `CommonAttentionMetadata` a KV cache group, a build
    an attention group, the KV caches bound in.

    The RBLN keywords pick the compiled graph: the decode batch is padded to
    `num_reqs_after_padding`, and a step that is not a decode runs the prefill
    graph. The result stays on the host until `stage_attn_metadata`.
    `build_kwargs` are the model state's RBLN keywords, which only the builders
    of that model's attention take.
    """
    num_reqs = input_batch.num_reqs
    query_lens = input_batch.num_scheduled_tokens
    # Each request's query is its row of the input, a verification window's
    # slack and shift included; seq_lens count its scheduled tokens.
    window_lens = np.full(num_reqs, input_batch.input_ids.shape[1])
    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.from_numpy(np.cumsum(window_lens))
    seq_lens = torch.from_numpy(
        (input_batch.num_computed_tokens_np + query_lens).astype(np.int32)
    )
    positions = torch.from_numpy(input_batch.positions.reshape(-1))
    attn_metadata: dict[str, Any] = {}
    for groups, block_table in zip(attn_groups, block_tables, strict=True):
        common_attn_metadata = CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc,
            seq_lens=seq_lens,
            num_reqs=num_reqs,
            num_actual_tokens=int(window_lens.sum()),
            max_query_len=int(window_lens.max()),
            max_seq_len=int(seq_lens.max()),
            block_table_tensor=torch.from_numpy(block_table),
            # RBLN kernels write the cache through the block table.
            # Each attention group maps it to its kernel blocks below.
            slot_mapping=torch.tensor(0),
            positions=positions,
            is_prefilling=torch.from_numpy(input_batch.is_prefilling_np),
        )
        for attn_group in groups:
            metadata = attn_group.get_metadata_builder().build(
                0,
                replace(
                    common_attn_metadata,
                    block_table_tensor=torch.from_numpy(
                        map_to_kernel_block_table(block_table, attn_group)
                    ),
                ),
                batch_pad=input_batch.num_reqs_after_padding,
                is_prefill=not input_batch.decode_graph_eligible,
                defer_staging=True,
                **(build_kwargs or {}),
            )
            attach_kv_cache_bindings(
                metadata,
                kv_caches.caches,
                kv_caches.bases,
                kv_caches.view_infos,
                kv_cache_positions=kv_caches.positions,
            )
            for layer_name in attn_group.layer_names:
                attn_metadata[layer_name] = metadata
    return attn_metadata


def stage_attn_metadata(
    attn_groups: list[list[AttentionGroup]], attn_metadata: dict[str, Any]
) -> None:
    """Copy what `build_attn_metadata` built to the builders' device buffers,
    right before the forward. A copy waits for the device to drain the last
    step, so every host step of this one goes before the first."""
    for groups in attn_groups:
        for attn_group in groups:
            attn_group.get_metadata_builder().stage(
                attn_metadata[attn_group.layer_names[0]]
            )
