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

"""GLM-5.3 in the upstream GPU engine's KV format, over D2D registration.

A consumer rank receives every transfer into block-major HBM staging instead
of its KV cache: bf16 latents, fp32 KDA states, e4m3fn indexer keys with fp32
scales, and KDA conv history in the upstream layout. Compiled graphs turn each
staging block into the CR13 pages, which are then copied into the KV cache.
The indexer tail ring keeps the CR13 format.

A staging allocation is read by one graph in one dtype, in whole 128 B lines:
any other read gets a runtime-private copy that later RDMA writes never reach.
"""

import bisect
import dataclasses
import time
from typing import Any, NamedTuple

import numpy as np
import torch
from rebel.kv_cache import aligned_tensor
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlAgentMetadata
from vllm.v1.kv_cache_interface import KVCacheConfig, UniformTypeKVCacheSpecs

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.metadata import (
    ChipletSplitAxis,
    RblnNixlAgentMetadata,
    connector_option,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.registration import (
    RSD_SHARDS,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.state import (
    Piece,
    _grid_descs,
)
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.attention.backends.glm5_next import (
    KDA_CONV,
    KDA_STATE,
    kda_cache_name,
    kda_cache_role,
    kda_rank_groups,
)
from vllm_rbln.v1.kv_cache import RBLNMambaSpec

from . import kv_format
from .staging import (
    bound,
    bound_bytes,
    fp8_keys,
    intercepted,
    line_position,
    publish_as_upstream,
    query_upstream_peer,
    wait_device,
)

logger = init_logger(__name__)

# Staging segments the descriptors of a converted region are computed in. They
# name no memory; `_locate` maps them to a block allocation before any prep.
_VIRTUAL_BASE = 1 << 56
# The pooled index-K page of the upstream GPU engine: 64 pools of 4 tokens,
# their keys then their fp32 scales.
_INDEXER_SUBPAGE_POOLS = 64
_LINE = 128
# An int8 line reaches a graph with its 8 B groups in this order.
_LINE_ORDER = [a * 64 + b * 8 + c for b in range(8) for a in range(2) for c in range(8)]


def _gpu_backend(worker) -> str:
    return connector_option(worker.vllm_config, "gpu_attn_backend", "FLASH_ATTN")


class _Entry(NamedTuple):
    tensor: torch.Tensor
    offset: int
    block_bytes: int


class _Area(NamedTuple):
    base: int
    span: int
    block_len: int
    #: The entry's storage address, or (kind, index) of a converted region.
    key: Any
    kind: str
    #: Where the key's bytes start in a block allocation of `kind`, and where
    #: this area's slice starts inside them.
    segment: int
    slice_offset: int


def _dlf16_pages(layers: int, heads: int, dim: int = kv_format.KDA_DIM):
    """fp32 [layers, heads * dim, dim] states -> CR13 dlfloat16 state pages.

    The device computes an fp32 graph in dlfloat16, so sign, exponent and
    mantissa come out exact. `exp2` does not compile; the exponent is found by
    six conditional doublings.
    """
    unpermute = torch.zeros(_LINE, _LINE, dtype=torch.bfloat16)
    unpermute[list(range(_LINE)), _LINE_ORDER] = 1
    unpermute = unpermute.to("rbln")

    def pages(x):
        v = x.view(layers, heads, dim, dim).transpose(-1, -2)
        v = v.reshape(layers, heads, dim, dim // 64, 64).transpose(2, 3).reshape(-1, 64)
        sign = torch.where(v < 0.0, 1.0, 0.0)
        a = v.abs()
        nonzero = torch.where(a > 0.0, 1.0, 0.0)
        shift = 0.0
        for k in (32, 16, 8, 4, 2, 1):
            small = a < 2.0 ** (33 - k)
            a = torch.where(small, a * 2.0**k, a)
            shift = shift + torch.where(small, float(k), 0.0)
        mantissa = (a - 2.0**32) * 2.0**-23 * nonzero
        top = torch.where(mantissa < 256.0, 0.0, 1.0)
        low = mantissa - 256.0 * top
        high = 128.0 * sign + (2.0 * (63.0 - shift) + top) * nonzero
        b = torch.stack([low, high], -1).reshape(-1, _LINE)
        b = b - 256.0 * torch.where(b < 128.0, 0.0, 1.0)
        return (
            torch.matmul(b.to(torch.bfloat16), unpermute)
            .to(torch.uint8)
            .view(layers, -1)
        )

    return pages


def _pow2_scales(pools: int):
    """int8 lines of `pools` fp32 powers of two per sub-page -> float16 values.

    A power of two is its exponent field alone, which bytes 2 and 3 of the
    fp32 hold.
    """

    def selector(line, byte):
        m = torch.zeros(_LINE, pools, dtype=torch.float32)
        for j in range(32):
            m[line_position(4 * j + byte), line * 32 + j] = 1
        return m.to("rbln")

    low0, high0, low1, high1 = (
        selector(0, 2),
        selector(0, 3),
        selector(1, 2),
        selector(1, 3),
    )

    def values(lines):
        f = lines.to(torch.float32)
        l0, l1 = f[:, :, 0, :], f[:, :, 1, :]
        odd = torch.where(
            torch.matmul(l0, low0) + torch.matmul(l1, low1) < 0.0, 1.0, 0.0
        )
        m = torch.clamp(
            2.0 * (torch.matmul(l0, high0) + torch.matmul(l1, high1)) + odd - 97.0,
            0.0,
            61.0,
        )
        r = torch.full_like(m, 2.0**-30)
        for k in (5, 4, 3, 2, 1, 0):
            bit = m >= 2.0**k
            r = torch.where(bit, r * 2.0 ** (2**k), r)
            m = torch.where(bit, m - 2.0**k, m)
        return r.to(torch.float16)

    return values


def _fp8_codes(x):
    """bf16 latent rows -> CR13 fp8 codes as uint8, the latent page's dtype."""
    v = x.to(torch.float8_e4m3fn).to(torch.float32)
    s = x
    for _ in range(3):
        s = torch.clamp(s, -1.0, 1.0) * 2.0**64
    a = v.abs()
    t = a * 128.0
    e = 0.0
    for k in (8, 4, 2, 1):
        bit = t >= 2.0**k
        t = torch.where(bit, t * 2.0**-k, t)
        e = e + torch.where(bit, float(k), 0.0)
    b = (8.0 * e + 8.0 * t - 8.0) * torch.where(a > 0.0, 1.0, 0.0)
    return (b - 128.0 * torch.where(s < 0.0, 1.0, 0.0)).to(torch.uint8)


def _compiled(fn, inputs, *extra):
    """Compile `fn` and run it on every staging block once: the first run of a
    graph on a new input allocation is slow, and a step must not pay it."""
    graph = torch.compile(fn, backend="rbln", dynamic=False)
    with torch.inference_mode():
        for x in inputs:
            out = graph(x, *extra)
            for o in out if isinstance(out, tuple) else (out,):
                o.reshape(-1)[-8:].cpu()
    return graph


def conv_runs(
    lo: int, hi: int, kind_channels: int, tp: int, rank: int, per_channel: int
) -> list[tuple[int, int, int]]:
    """(local offset, remote offset, length) of the byte runs that channels
    `[lo, hi)` of this rank's conv slab are in the GPU page.

    The slab is this rank's channels of each kind side by side; the GPU page
    holds every rank's channels of a kind side by side, kind by kind.
    """
    runs = []
    c = lo
    while c < hi:
        kind, within = divmod(c, kind_channels)
        end = min(hi, (kind + 1) * kind_channels)
        remote = kind * kind_channels * tp + rank * kind_channels + within
        runs.append(
            ((c - lo) * per_channel, remote * per_channel, (end - c) * per_channel)
        )
        c = end
    return runs


class _Glm5Regions:
    """Which registered regions carry which GLM-5.3 cache."""

    _gpu_names: list[str]
    #: A KDA conv ring's `[taps, kinds, rows, lanes]` and dtype by cache name:
    #: the runner registers a Mamba group's cache as one int8 row a block.
    _ring_frames: dict[str, tuple[tuple[int, ...], torch.dtype]]

    def __init__(
        self, vllm_config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig
    ) -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._ring_frames = {}
        for group in kv_cache_config.kv_cache_groups:
            for name in group.layer_names:
                spec = group.kv_cache_spec
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    spec = spec.kv_cache_specs[name]
                if isinstance(spec, RBLNMambaSpec) and spec.head_axis is not None:
                    self._ring_frames[name] = (tuple(spec.shapes[0]), spec.dtypes[0])

    def _register_kv_caches_impl(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._gpu_names = list(kv_caches)
        super()._register_kv_caches_impl(kv_caches)

    def _ring(self, name: str, entry: torch.Tensor) -> torch.Tensor:
        shape, dtype = self._ring_frames[name]
        return entry.view(dtype).view(entry.shape[0], *shape)

    def _latent_regions(self, regions, geoms) -> list[int]:
        if len(self._gpu_names) != len(regions):
            raise RuntimeError(
                f"RBLN NIXL: {len(self._gpu_names)} KV cache name(s) for "
                f"{len(regions)} region(s); the GLM-5.3 GPU format names a region "
                "by its cache"
            )
        return [
            i
            for i, (name, geom) in enumerate(zip(self._gpu_names, geoms))
            if name.endswith(".attn.0") and geom.axis is ChipletSplitAxis.TOKEN
        ]

    def _state_regions(self, regions, geoms, latent) -> list[tuple[int, int]]:
        """KDA state regions as (region, index of the latent whose storage holds it)."""
        storage = {regions[i][0].data_ptr(): j for j, i in enumerate(latent)}
        return [
            (i, storage[regions[i][0].data_ptr()])
            for i, (name, geom) in enumerate(zip(self._gpu_names, geoms))
            if name.endswith(".attn.0")
            and geom.axis is ChipletSplitAxis.BLOCK
            and regions[i][0].data_ptr() in storage
        ]

    def _indexer_regions(self, geoms) -> list[tuple[int, int]]:
        """Indexer key regions as (key region, its scale cache's region)."""
        return [
            (i, self._gpu_names.index(name[:-1] + "2"))
            for i, (name, geom) in enumerate(zip(self._gpu_names, geoms))
            if name.endswith(".attn.1") and geom.axis is ChipletSplitAxis.TOKEN
        ]

    def _conv_regions(self, regions):
        """KDA conv ring regions as (region, index of its storage), and the
        storages in the ring's frame."""
        storages: list[torch.Tensor] = []
        out = []
        for i, name in enumerate(self._gpu_names):
            if name not in self._ring_frames:
                continue
            entry = regions[i][0]
            ptrs = [e.data_ptr() for e in storages]
            if entry.data_ptr() not in ptrs:
                storages.append(self._ring(name, entry))
                ptrs.append(entry.data_ptr())
            out.append((i, ptrs.index(entry.data_ptr())))
        return out, storages


class Glm5GpuConsumer(_Glm5Regions):
    """Receives GLM-5.3 KV in the GPU format and converts it on device."""

    def _region_geometries(self, regions):
        geoms, area_descs = super()._region_geometries(regions)
        geoms = list(geoms)
        latent = self._latent_regions(regions, geoms)
        conv_regions, convs = self._conv_regions(regions)
        rings = {e.data_ptr() for e in convs}
        entries: dict[int, torch.Tensor] = {}
        cache_areas: dict[int, tuple[int, int, int, int]] = {}
        areas: dict[int, _Area] = {}
        for (entry, _, offset, _), geom in zip(regions, geoms, strict=True):
            ptr = entry.data_ptr()
            entries[ptr] = entry
            block_len = entry.numel() * entry.element_size() // entry.shape[0]
            block_len //= geom.slices
            for place in geom.areas:
                if place.block_len != block_len:
                    raise RuntimeError(
                        f"RBLN NIXL: a region block of {place.block_len}B on an "
                        f"area block of {block_len}B"
                    )
                base = place.device_addr - offset // geom.slices
                cache_areas[base] = (ptr, block_len, place.slice_id * block_len)
        if set(cache_areas) != {addr for addr, _ in area_descs}:
            raise RuntimeError(
                "RBLN NIXL: the areas derived from the region geometries are not "
                "the registered ones"
            )
        block_counts = {entry.shape[0] for entry in entries.values()}
        if len(block_counts) != 1:
            raise RuntimeError(
                f"RBLN NIXL: KV entries hold {sorted(block_counts)} blocks"
            )
        (nblocks,) = block_counts

        def restage(i, kind, index, block_len, segment):
            """Point region `i` at a virtual staging segment of its own."""
            places = []
            for p in geoms[i].areas:
                order = {"latent": 0, "state": 128, "indexer": 512, "conv": 1024}[kind]
                base = _VIRTUAL_BASE + ((order + index * 8 + p.slice_id) << 36)
                areas[base] = _Area(
                    base,
                    nblocks * block_len,
                    block_len,
                    (kind, index),
                    kind,
                    segment,
                    p.slice_id * block_len,
                )
                places.append(type(p)(base, block_len, p.slice_id))
            geoms[i] = geoms[i]._replace(areas=tuple(places))

        latent_entries, latent_size = [], 0
        for j, i in enumerate(latent):
            block_len = 2 * geoms[i].areas[0].block_len
            slices = geoms[i].slices
            restage(i, "latent", j, block_len, latent_size)
            latent_entries.append(regions[i][0])
            latent_size += slices * block_len
        states = self._state_regions(regions, geoms, latent)
        for i, j in states:
            like = geoms[latent[j]]
            if geoms[i].slices != like.slices:
                raise RuntimeError(
                    "RBLN NIXL: a KDA state region is cut unlike the latent on "
                    "its storage"
                )
            block_len = like.areas[0].block_len
            restage(i, "state", j, block_len, j * like.slices * block_len)
        indexers, indexer_size = [], 0
        for j, (i, k) in enumerate(self._indexer_regions(geoms)):
            entry, slices = regions[i][0], geoms[i].slices
            pools = geoms[i].areas[0].block_len // entry.shape[-1]
            block_len = pools * (entry.shape[-1] + 4)
            if block_len % _LINE:
                raise RuntimeError(
                    f"RBLN NIXL: an indexer sub-page of {block_len}B is not whole "
                    f"{_LINE}B lines"
                )
            restage(i, "indexer", j, block_len, indexer_size)
            indexers.append((entry, regions[k][0], slices, pools))
            indexer_size += slices * block_len
        conv_page = 0
        for i, j in conv_regions:
            taps, kinds, rows, lanes = convs[j].shape[1:]
            conv_page = (taps - 1) * kinds * rows * lanes * convs[j].element_size()
            restage(i, "conv", j, conv_page // geoms[i].slices, j * conv_page)
        # What stays in its own format keeps its cache's areas as the address
        # space, on staging that holds nothing else: a scale cache arrives again
        # inside the indexer sub-page, so its own copy is received and dropped.
        restaged = rings | {t.data_ptr() for t in latent_entries}
        restaged |= {key.data_ptr() for key, _, _, _ in indexers}
        dropped = {scale.data_ptr() for _, scale, _, _ in indexers}
        offsets = {"plain": 0, "sink": 0}
        placed: dict[int, tuple[str, int]] = {}
        self._plain_entries: dict[int, _Entry] = {}
        for ptr, entry in entries.items():
            if ptr in restaged:
                continue
            kind = "sink" if ptr in dropped else "plain"
            block_bytes = entry.numel() * entry.element_size() // nblocks
            placed[ptr] = (kind, offsets[kind])
            if kind == "plain":
                if entry.dtype != torch.bfloat16:
                    raise RuntimeError(
                        "RBLN NIXL: a KV entry the GLM-5.3 GPU format leaves as "
                        f"it is holds {entry.dtype}, and its staging is bfloat16"
                    )
                self._plain_entries[ptr] = _Entry(entry, offsets[kind], block_bytes)
            offsets[kind] += block_bytes
        for base, (ptr, block_len, slice_offset) in cache_areas.items():
            if ptr in placed:
                kind, segment = placed[ptr]
                areas[base] = _Area(
                    base,
                    nblocks * block_len,
                    block_len,
                    ptr,
                    kind,
                    segment,
                    slice_offset,
                )
        sizes = {
            "plain": offsets["plain"],
            "sink": offsets["sink"],
            "latent": latent_size,
            "state": latent_size if states else 0,
            "indexer": indexer_size,
            "conv": conv_page * len(convs),
        }
        blocks: dict[str, list[torch.Tensor]] = {kind: [] for kind in sizes}
        devs: dict[str, list[int]] = {kind: [] for kind in sizes}
        for _ in range(nblocks):
            for kind, size in sizes.items():
                if size:
                    # A copy between allocations of different dtypes leaves
                    # the device, and the pass-through pages are bfloat16.
                    tensor, dev = (
                        bound((size // 2,), torch.bfloat16)
                        if kind == "plain"
                        else bound_bytes(size)
                    )
                    blocks[kind].append(tensor)
                    devs[kind].append(dev)

        table = sorted(areas.values())
        self._staged_areas = table
        self._staged_bases = [a.base for a in table]
        self._staged_devs = devs
        self._kv_entries = list(entries.values())
        kinds_of: dict[int, str] = {}
        for i in latent:
            kinds_of[i] = "latent"
        for i, _ in states:
            kinds_of[i] = "state"
        for i, _ in self._indexer_regions(geoms):
            kinds_of[i] = "indexer"
        for i, _ in conv_regions:
            kinds_of[i] = "conv"
        for i, (entry, _, _, _) in enumerate(regions):
            if i not in kinds_of and entry.data_ptr() in self._plain_entries:
                kinds_of[i] = "plain"
        self._region_kinds = kinds_of
        self._plain_blocks = blocks["plain"]
        self._staged_rows: list[tuple[Any, Any]] = []
        self._staged_pending: dict[str, dict] = {}
        self._staged_tokens: dict[str, int] = {}
        self._latents = latent_entries
        self._indexers = indexers
        self._convs = convs
        self._conv_index = dict(conv_regions)

        if convs:
            taps, kinds, rows, lanes = convs[0].shape[1:]
            num_convs = len(convs)
            self._conv_in = [
                t.view(torch.bfloat16).view(num_convs, -1, 64) for t in blocks["conv"]
            ]
            # Slot of the ring a history step lands in, per position of the next
            # token modulo the ring.
            self._conv_slots = []
            for r in range(taps):
                m = torch.zeros(taps, taps - 1, dtype=torch.bfloat16)
                for slot in range(taps):
                    step = (slot - r + taps - 1) % taps
                    if step < taps - 1:
                        m[slot, step] = 1
                self._conv_slots.append(m.to("rbln"))

            def ring(x, slots):
                steps = x.reshape(num_convs, kinds, rows * lanes, taps - 1).permute(
                    0, 3, 1, 2
                )
                steps = steps.reshape(num_convs, taps - 1, kinds * rows * lanes)
                return torch.matmul(slots, steps).reshape(
                    num_convs, taps, kinds, rows, lanes
                )

            self._conv_graph = _compiled(ring, self._conv_in, self._conv_slots[0])

        if indexers:
            _, _, sub, pools = indexers[0]
            dim = indexers[0][0].shape[-1]
            if (pools, dim) != (64, _LINE):
                raise RuntimeError(
                    f"RBLN NIXL: an indexer sub-page of {pools} pool(s) of {dim}B; "
                    "the conversion graph is built for 64 of 128"
                )
            num_indexers = len(indexers)
            self._indexer_in = [
                t.view(torch.int8).view(num_indexers, sub, -1, dim)
                for t in blocks["indexer"]
            ]
            keys_of, scales_of = fp8_keys(dim), _pow2_scales(pools)

            def keys_and_scales(x):
                keys = keys_of(x[:, :, :pools, :].reshape(-1, dim))
                return keys.view(num_indexers, sub * pools, dim), scales_of(
                    x[:, :, pools:, :]
                )

            self._indexer_graph = _compiled(keys_and_scales, self._indexer_in)
            # A graph output is stored as IEEE float16 and the scale cache as
            # bfloat16, so a copy between them goes through the host. All
            # blocks of a request go through it once, into a tensor stored
            # like the cache.
            shape = (nblocks, num_indexers, sub * pools)
            self._scale_gather = torch.empty(shape, dtype=torch.float16, device="rbln")
            torch.rbln.bind_device_memory(self._scale_gather)
            self._scale_like_cache = torch.zeros(
                shape, dtype=torch.float16, device="rbln"
            )
            torch.rbln.set_device_alloc(
                self._scale_like_cache,
                [torch.rbln.DevicePlacement(0, 0)],
                physical_dtype=torch.bfloat16,
            )
            self._scale_like_cache.copy_(torch.zeros(shape, dtype=torch.float16))

        if states:
            heads = latent_entries[0].select(0, 0).numel() // (2 * _LINE * _LINE)
            self._state_in = [
                t.view(torch.float32).view(len(latent), -1, _LINE)
                for t in blocks["state"]
            ]
            self._state_graph = _compiled(
                _dlf16_pages(len(latent), heads), self._state_in
            )
        if latent:
            tokens = latent_entries[0].shape[1]
            self._latent_in = [
                t.view(torch.bfloat16).view(len(latent), tokens, -1)
                for t in blocks["latent"]
            ]
            self._latent_graph = _compiled(_fp8_codes, self._latent_in)
        logger.info(
            "RBLN NIXL: GLM-5.3 GPU-format staging on rank %d: %d block(s) of %s "
            "KiB for %d latent, %d KDA state, %d indexer and %d conv cache(s).",
            self.tp_rank,
            nblocks,
            {kind: size >> 10 for kind, size in sizes.items()},
            len(latent),
            len(states),
            len(indexers),
            len(convs),
        )
        return geoms, [(d, sizes[kind]) for kind in sizes for d in devs[kind]]

    def _locate(self, addr: int):
        """Descriptor address -> (key, block, staging address, offset in the key)."""
        i = bisect.bisect_right(self._staged_bases, addr) - 1
        if i < 0:
            return None
        area = self._staged_areas[i]
        if addr >= area.base + area.span:
            return None
        block, inner = divmod(addr - area.base, area.block_len)
        inner += area.slice_offset
        return (
            area.key,
            block,
            self._staged_devs[area.kind][block] + area.segment + inner,
            inner,
        )

    def _local_descs_on_staging(self, register, *args, **kwargs):
        if getattr(self, "_staging_descs", False):
            return register(*args, **kwargs)
        agent = self.nixl_wrapper
        seen: list[Any] = []

        def get_xfer_descs(rows, mem_type):
            staged = rows.copy()
            for row in staged:
                hit = self._locate(int(row[0]))
                if hit is None:
                    raise RuntimeError(
                        f"RBLN NIXL: local descriptor {hex(int(row[0]))} is outside "
                        "the KV cache areas the staging stands in for"
                    )
                row[0] = hit[2]
            seen.append(rows.copy())
            return agent.get_xfer_descs(staged, mem_type)

        def prep_xfer_dlist(agent_name, descs, *a, **k):
            handle = agent.prep_xfer_dlist(agent_name, descs, *a, **k)
            self._staged_rows.append((handle, seen.pop()))
            return handle

        self._staging_descs = True
        try:
            with intercepted(
                self, get_xfer_descs=get_xfer_descs, prep_xfer_dlist=prep_xfer_dlist
            ):
                return register(*args, **kwargs)
        finally:
            self._staging_descs = False

    def register_local_xfer_handler(self, block_size: int, **kwargs):
        return self._local_descs_on_staging(
            super().register_local_xfer_handler, block_size, **kwargs
        )

    def _register_shard_local_xfer_handler(self, *args, **kwargs):
        return self._local_descs_on_staging(
            super()._register_shard_local_xfer_handler, *args, **kwargs
        )

    def _read_blocks_for_req(self, req_id, meta) -> None:
        received = self._staged_pending.setdefault(req_id, {})
        self._staged_tokens[req_id] = int(meta.remote.num_tokens or 0)
        agent = self.nixl_wrapper

        def make_prepped_xfer(op, local_handle, local_indices, *args, **kwargs):
            if op == "READ":
                rows = next(
                    (
                        r
                        for h, r in self._staged_rows
                        if h is local_handle or h == local_handle
                    ),
                    None,
                )
                if rows is None:
                    raise RuntimeError(
                        "RBLN NIXL: a READ uses a local descriptor list that was "
                        "not mapped to the staging"
                    )
                for i in local_indices:
                    hit = self._locate(int(rows[int(i)][0]))
                    assert hit is not None
                    key, block, _, inner = hit
                    received.setdefault((key, block), []).append(
                        (inner, inner + int(rows[int(i)][1]))
                    )
            return agent.make_prepped_xfer(
                op, local_handle, local_indices, *args, **kwargs
            )

        with intercepted(self, make_prepped_xfer=make_prepped_xfer):
            super()._read_blocks_for_req(req_id, meta)
        if not received:
            del self._staged_pending[req_id], self._staged_tokens[req_id]

    def _pop_done_transfers(self, transfers):
        done, failed = super()._pop_done_transfers(transfers)
        if transfers is self._recving_transfers:
            for req_id in failed:
                self._staged_pending.pop(req_id, None)
                self._staged_tokens.pop(req_id, None)
            for req_id in done - failed:
                if req_id in self._staged_pending:
                    self._move_to_kv_cache(req_id)
        return done, failed

    def _move_to_kv_cache(self, req_id: str) -> None:
        start = time.perf_counter()
        received = self._staged_pending.pop(req_id)
        num_tokens = self._staged_tokens.pop(req_id)
        by_kind: dict[str, dict[int, list]] = {
            kind: {} for kind in ("plain", "latent", "state", "indexer", "conv")
        }
        for (key, block), spans in sorted(
            received.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])
        ):
            if isinstance(key, tuple):
                by_kind[key[0]].setdefault(block, []).append(key[1])
                continue
            if key not in self._plain_entries:
                continue
            covered = sorted(spans)
            whole = self._plain_entries[key].block_bytes
            end = 0
            for lo, hi in covered:
                if lo > end:
                    break
                end = max(end, hi)
            if end != whole or covered[0][0] != 0:
                raise RuntimeError(
                    f"RBLN NIXL: a page of {whole}B arrived in spans "
                    f"{covered[:4]}; the staging moves whole pages"
                )
            by_kind["plain"].setdefault(block, []).append(key)
        # A region read in pieces names its block once per piece.
        for kind in ("latent", "state", "indexer", "conv"):
            for block, layers in by_kind[kind].items():
                by_kind[kind][block] = list(dict.fromkeys(layers))

        dst: list[torch.Tensor] = []
        src: list[torch.Tensor] = []
        for block, keys in by_kind["plain"].items():
            flat = self._plain_blocks[block]
            for key in keys:
                entry = self._plain_entries[key]
                page = entry.tensor.select(0, block)
                dst.append(page)
                lo = entry.offset // 2
                src.append(flat[lo : lo + entry.block_bytes // 2].reshape(page.shape))
        for block, layers in by_kind["state"].items():
            pages = self._state_graph(self._state_in[block])
            for j in layers:
                page = self._latents[j].select(0, block)
                dst.append(page)
                src.append(pages[j].view(page.dtype).reshape(page.shape))
        for block, storages in by_kind["conv"].items():
            slots = self._conv_slots[num_tokens % len(self._conv_slots)]
            out = self._conv_graph(self._conv_in[block], slots)
            for j in storages:
                dst.append(self._convs[j].select(0, block))
                src.append(out[j])
        scales = []
        for block, layers in by_kind["indexer"].items():
            keys, lines = self._indexer_graph(self._indexer_in[block])
            scales.append((block, lines, layers))
            for j in layers:
                page = self._indexers[j][0].select(0, block)
                dst.append(page)
                src.append(keys[j].reshape(page.shape))
        for block, layers in by_kind["latent"].items():
            out = self._latent_graph(self._latent_in[block])
            for j in layers:
                dst.append(self._latents[j].select(0, block))
                src.append(out[j])
        if dst:
            torch._foreach_copy_(dst, src)
            wait_device(*self._kv_entries)
        if scales:
            gather, like_cache = self._scale_gather, self._scale_like_cache
            n = len(scales)
            torch._foreach_copy_(
                [gather[i] for i in range(n)],
                [lines.reshape(gather.shape[1:]) for _, lines, _ in scales],
            )
            like_cache[:n].copy_(gather[:n])
            pages = [
                self._indexers[j][1].select(0, block)
                for block, _, layers in scales
                for j in layers
            ]
            wait_device(like_cache)
            torch._foreach_copy_(
                pages,
                [
                    like_cache[i, j].reshape(pages[0].shape)
                    for i, (_, _, layers) in enumerate(scales)
                    for j in layers
                ],
            )
            wait_device()
        logger.debug(
            "GLM-5.3 GPU-format staging -> KV cache: req %s, %d page(s) in %.3f ms",
            req_id,
            len(received),
            (time.perf_counter() - start) * 1e3,
        )

    # ---- a GPU peer: one whole page a layer, no chiplet areas ----

    _gpu_peers: set[str]

    def _query_agent_meta(
        self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id
    ):
        backend = _gpu_backend(self)
        base, rtt, offset = query_upstream_peer(
            self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id, backend
        )
        if base.block_size != self.block_size:
            raise RuntimeError(
                f"RBLN NIXL: GPU peer {expected_engine_id} runs "
                f"{base.block_size}-token blocks and this engine "
                f"{self.block_size}-token ones"
            )
        if not base.region_names or not base.region_group_ids:
            raise RuntimeError(
                f"RBLN NIXL: GPU peer {expected_engine_id} names no region, and the "
                "GLM-5.3 caches pair by name"
            )
        # A GPU engine names a KDA layer's conv and ssm state; this rank names
        # the same bytes by the head group it holds, one group a rank here.
        groups = kda_rank_groups(self.vllm_config, self.topo.tp_size)
        if groups != 1:
            raise RuntimeError(
                "RBLN NIXL: a GPU peer's KDA state pairs with one state cache a "
                f"rank, and this rank holds {groups}"
            )

        def ours(name):
            prefix, sep, role = name.rpartition(".")
            if sep and role in ("ssm", "conv"):
                return kda_cache_name(
                    prefix, KDA_STATE if role == "ssm" else KDA_CONV, 0, groups
                )
            return name

        names = [ours(n) for n in base.region_names]
        n = len(base.kv_caches_base_addr)
        meta = RblnNixlAgentMetadata(
            **{
                f.name: getattr(base, f.name)
                for f in dataclasses.fields(NixlAgentMetadata)
                if f.name != "region_names"
            },
            region_names=names,
            kv_area_slices=[[0]] * n,
            kv_split_axes=[ChipletSplitAxis.HEAD] * n,
            kv_per_block=1,
        )
        if not hasattr(self, "_gpu_peers"):
            self._gpu_peers = set()
        self._gpu_peers.add(expected_engine_id)
        return meta, rtt, offset

    def _peer_kda_names(self, nixl_agent_meta, remote_tp_rank, remote_tp_size):
        if nixl_agent_meta.engine_id in getattr(self, "_gpu_peers", ()):
            return nixl_agent_meta
        return super()._peer_kda_names(nixl_agent_meta, remote_tp_rank, remote_tp_size)

    def _gpu_peer_plan(self, meta) -> tuple[list[int], list[list[Piece]]]:
        """One piece an entry: our area against the part of the peer's whole
        page its slice is, or of this rank's head band of it."""
        peer_index = {name: i for i, name in enumerate(meta.region_names)}
        areas, tp, rank = self._kv_areas, self.topo.tp_size, self.tp_rank
        tokens_per_slice = self.block_size // RSD_SHARDS
        region_ids: list[int] = []
        plans: list[list[Piece]] = []
        for logical, name in enumerate(self._gpu_names):
            kind = self._region_kinds.get(logical)
            peer = peer_index.get(name)
            if kind is None or peer is None:
                continue
            page = meta.block_lens[peer]
            geometry = self._logical_region_geometry[logical]
            slices = geometry.slices
            for k, place in enumerate(geometry.areas):
                region_id = logical * areas + k
                length = self.block_len_per_layer[region_id]
                # Replicas of a slice each read it; a cut slice reads its part.
                slice_id = place.slice_id
                if kind in ("latent", "indexer", "plain"):
                    expect = length * slices
                    tokens = (
                        slice_id * tokens_per_slice,
                        (slice_id + 1) * tokens_per_slice,
                    )
                    runs = [(0, slice_id * length, length)]
                elif kind == "state":
                    expect = length * slices * tp
                    tokens = (0, self.block_size)
                    runs = [(0, (rank * slices + slice_id) * length, length)]
                else:
                    conv = self._convs[self._conv_index[logical]]
                    taps, kinds, rows, lanes = conv.shape[1:]
                    per_channel = (taps - 1) * conv.element_size()
                    kind_channels = rows * lanes
                    slab = kinds * kind_channels
                    expect = slab * tp * per_channel
                    tokens = (0, self.block_size)
                    runs = conv_runs(
                        slice_id * slab // slices,
                        (slice_id + 1) * slab // slices,
                        kind_channels,
                        tp,
                        rank,
                        per_channel,
                    )
                if page != expect:
                    raise RuntimeError(
                        f"RBLN NIXL: GPU peer region {name} is {page}B a block, and "
                        f"this rank's {kind} staging expects {expect}B"
                    )
                for local_offset, remote_offset, run in runs:
                    region_ids.append(region_id)
                    plans.append(
                        [Piece(local_offset, peer, remote_offset, run, 1, tokens)]
                    )
        if not region_ids:
            raise RuntimeError(
                "RBLN NIXL: no region of this rank pairs with the GPU peer"
            )
        return region_ids, plans

    def _head_matched_plan(
        self,
        nixl_agent_meta,
        remote_tp_rank,
        remote_tp_size,
        registered_layer_names=None,
        peer_areas=None,
    ):
        if nixl_agent_meta.engine_id in getattr(self, "_gpu_peers", ()):
            return self._gpu_peer_plan(nixl_agent_meta)
        return super()._head_matched_plan(
            nixl_agent_meta,
            remote_tp_rank,
            remote_tp_size,
            registered_layer_names,
            peer_areas,
        )

    def _add_remote_agent_head_matched(
        self,
        nixl_agent_meta,
        remote_tp_rank,
        remote_tp_size,
        remote_dcp_size=1,
        registered_layer_names=None,
    ):
        engine_id = nixl_agent_meta.engine_id
        if engine_id not in getattr(self, "_gpu_peers", ()):
            return super()._add_remote_agent_head_matched(
                nixl_agent_meta,
                remote_tp_rank,
                remote_tp_size,
                remote_dcp_size,
                registered_layer_names,
            )
        agent_key = divmod(remote_tp_rank, remote_tp_size)
        if agent_key in self._remote_agents.get(engine_id, {}):
            return self._remote_agents[engine_id][agent_key]
        self._refuse_decode_context_parallel(remote_dcp_size)
        _, plans = self._gpu_peer_plan(nixl_agent_meta)
        bases = np.asarray(nixl_agent_meta.kv_caches_base_addr, dtype=np.uint64)
        lens = np.asarray(nixl_agent_meta.block_lens, dtype=np.uint64)
        blocks = np.arange(nixl_agent_meta.num_blocks, dtype=np.uint64)
        parts = []
        for (piece,) in plans:
            starts = (
                bases[piece.remote_region]
                + blocks * lens[piece.remote_region]
                + piece.remote_offset
            )
            parts.append(
                _grid_descs(starts, piece.length, (1, 1), nixl_agent_meta.device_id)
            )
        blocks_data = np.concatenate(parts)
        self._register_remote_engine_prelude(
            nixl_agent_meta, remote_tp_size, remote_dcp_size
        )
        remote_agent_name = self.nixl_wrapper.add_remote_agent(
            nixl_agent_meta.agent_metadata
        )
        if engine_id not in self.dst_num_blocks:
            self._record_remote_region_ledger(engine_id, nixl_agent_meta)
        self.kv_caches_base_addr[engine_id][remote_tp_rank] = (
            nixl_agent_meta.kv_caches_base_addr
        )
        (mem_type,) = set(self.dst_region_mem_types[engine_id])
        descs = self.nixl_wrapper.get_xfer_descs(blocks_data, mem_type)
        self.dst_xfer_side_handles[engine_id][remote_tp_rank] = (
            self.nixl_wrapper.prep_xfer_dlist(remote_agent_name, descs)
        )
        logger.info(
            "RBLN NIXL: %d remote descriptor(s) from GPU peer %s rank %d over "
            "%d piece(s) a block.",
            len(blocks_data),
            engine_id,
            remote_tp_rank,
            len(plans),
        )
        return remote_agent_name


class Glm5GpuProducer(_Glm5Regions):
    """An RBLN prefill engine serving GLM-5.3 KV the way a GPU engine's
    connector advertises it: one whole page a layer and block, in host memory,
    under upstream's metadata and hash.

    The pages are rewritten on the host after the step that finishes a
    prompt, which a GPU engine's own cache would not cost. A KDA layer's state
    is one page over every head, named `<layer>.ssm`, and its conv history
    `<layer>.conv`, as the two regions upstream registers for a Mamba-style
    layer. It exists to exercise `Glm5GpuConsumer`.
    """

    #: Block ids per request still being prefilled; None until registration.
    _serving: dict[str, list[list[int]]] | None = None

    def _region_geometries(self, regions):
        geoms, area_descs = super()._region_geometries(regions)
        names = self._gpu_names
        nblocks = regions[0][0].shape[0]
        groups = kda_rank_groups(self.vllm_config, self.topo.tp_size)
        groups_by_layer = self.kv_cache_config.transfer_group_index_by_layer
        # Blocks come per KV-cache group, regions pair by transfer group.
        kv_groups_by_layer = {
            name: gi
            for gi, group in enumerate(self.kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }

        def group_of(name):
            return groups_by_layer[name]

        def kv_group_of(name):
            return kv_groups_by_layer[name]

        entry_of = {
            name: self._ring(name, regions[i][0])
            if name in self._ring_frames
            else regions[i][0]
            for i, name in enumerate(names)
        }
        latent = {names[i] for i in self._latent_regions(regions, geoms)}
        indexer = {names[i]: names[k] for i, k in self._indexer_regions(geoms)}
        scales = set(indexer.values())
        kda_states: dict[str, list[str]] = {}
        kda_conv: dict[str, str] = {}
        for name in names:
            if name not in self._block_state_layers:
                continue
            prefix, role, group = kda_cache_role(name, groups)
            if role == KDA_STATE:
                kda_states.setdefault(prefix, [None] * groups)[group] = name
            elif role == KDA_CONV:
                kda_conv[prefix] = name
            else:
                raise RuntimeError(
                    f"RBLN NIXL: the GPU format of a KDA {role} cache ({name}) "
                    "is not described"
                )
        kda_names = set().union(*kda_states.values()) | set(kda_conv.values())
        served: list[tuple[str, str, int, int]] = []
        self._kv_group: dict[str, int] = {}
        for name in names:
            entry = entry_of[name]
            page = entry[0].numel() * entry.element_size()
            if name in latent:
                served.append((name, "latent", page * 2, group_of(name)))
                self._kv_group[name] = kv_group_of(name)
            elif name in indexer:
                pools = entry.shape[1]
                served.append(
                    (name, "indexer", pools * (entry.shape[-1] + 4), group_of(name))
                )
                self._kv_group[name] = kv_group_of(name)
            elif name in scales or name in kda_names:
                continue
            else:
                served.append((name, "plain", page, group_of(name)))
                self._kv_group[name] = kv_group_of(name)
        for prefix, members in kda_states.items():
            if any(m is None for m in members):
                raise RuntimeError(
                    f"RBLN NIXL: KDA layer {prefix} is missing a state group"
                )
            owner_group = group_of(members[0])
            self._kv_group[f"{prefix}.ssm"] = kv_group_of(members[0])
            for m in members:
                self._kv_group[m] = kv_group_of(m)
            self._kv_group[f"{prefix}.conv"] = kv_group_of(kda_conv[prefix])
            heads = entry_of[members[0]][0].numel() // (2 * kv_format.KDA_DIM**2)
            served.append(
                (
                    f"{prefix}.ssm",
                    "state",
                    groups * heads * kv_format.KDA_DIM**2 * 4,
                    owner_group,
                )
            )
            conv = entry_of[kda_conv[prefix]]
            taps, kinds, rows, lanes = conv.shape[1:]
            served.append(
                (
                    f"{prefix}.conv",
                    "conv",
                    (taps - 1) * kinds * rows * lanes * conv.element_size(),
                    group_of(kda_conv[prefix]),
                )
            )
        self._host_pages: dict[str, torch.Tensor] = {}
        for name, _, page, _ in served:
            self._host_pages[name] = (
                aligned_tensor(nblocks * page // 2)
                .view(torch.uint8)
                .view(nblocks, page)
            )
        ranges = [(t.data_ptr(), t.numel(), 0, "") for t in self._host_pages.values()]
        descs = self.nixl_wrapper.get_reg_descs(ranges, "DRAM")
        self.nixl_wrapper.register_memory(descs, backends=["RBLN"])
        self._registered_descs.append(descs)
        self._served = served
        self._entry_of = entry_of
        self._kda_states, self._kda_conv, self._indexer_scale = (
            kda_states,
            kda_conv,
            indexer,
        )
        self._serving = {}
        self._prompt_left: dict[str, int] = {}
        self._prompt_len: dict[str, int] = {}
        logger.info(
            "RBLN NIXL: GLM-5.3 GPU-format host pages on rank %d: %d region(s), "
            "%d block(s), %.1f MiB.",
            self.tp_rank,
            len(served),
            nblocks,
            sum(t.numel() for t in self._host_pages.values()) / 2**20,
        )
        return geoms, area_descs

    def _publish_handshake_metadata(self, base_meta: NixlAgentMetadata) -> None:
        super()._publish_handshake_metadata(base_meta)
        if self._serving is None:
            return
        nblocks = next(iter(self._host_pages.values())).shape[0]
        backend = _gpu_backend(self)
        publish_as_upstream(
            self,
            dataclasses.replace(
                base_meta,
                kv_caches_base_addr=[
                    self._host_pages[n].data_ptr() for n, _, _, _ in self._served
                ],
                num_blocks=nblocks,
                block_lens=[page for _, _, page, _ in self._served],
                block_strides=[page for _, _, page, _ in self._served],
                region_num_blocks=[nblocks] * len(self._served),
                region_group_ids=[group for _, _, _, group in self._served],
                region_names=[n for n, _, _, _ in self._served],
                region_mem_types=["DRAM"] * len(self._served),
                attn_backend_name=backend,
                physical_blocks_per_logical_kv_block=1,
            ),
            backend,
        )

    def on_step_executed(self, scheduler_output) -> None:
        serving = self._serving
        if serving is None:
            return
        for req in scheduler_output.scheduled_new_reqs:
            serving[req.req_id] = [list(group) for group in req.block_ids]
            self._prompt_len[req.req_id] = len(req.prompt_token_ids or ())
            self._prompt_left[req.req_id] = self._prompt_len[req.req_id] - int(
                req.num_computed_tokens or 0
            )
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, new in zip(cached.req_ids, cached.new_block_ids):
            if new is not None and req_id in serving:
                for have, more in zip(serving[req_id], new):
                    have.extend(more)
        for req_id in scheduler_output.finished_req_ids:
            serving.pop(req_id, None)
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            if req_id not in serving:
                continue
            self._prompt_left[req_id] -= num_tokens
            # A producer stops one token short of the prompt.
            if self._prompt_left[req_id] > 1:
                continue
            done = self._prompt_len[req_id] - self._prompt_left[req_id]
            self._write_host_pages(serving[req_id], done)

    def _write_host_pages(self, blocks: list[list[int]], done: int) -> None:
        for name, kind, _, _ in self._served:
            host = self._host_pages[name]
            for i, b in enumerate(blocks[self._kv_group[name]]):
                if kind == "latent":
                    rows = kv_format.latent_to_gpu_bf16(
                        self._entry_of[name].select(0, b).cpu()
                    )
                    # The consumer's cast keeps the sign of a tiny negative,
                    # not of a negative zero.
                    rows[(rows == 0) & torch.signbit(rows)] = -(2.0**-10)
                    raw = rows
                elif kind == "indexer":
                    key = self._entry_of[name].select(0, b).cpu()
                    scale = self._entry_of[self._indexer_scale[name]].select(0, b).cpu()
                    raw = kv_format.indexer_to_gpu(
                        key, scale.float().reshape(-1), _INDEXER_SUBPAGE_POOLS
                    )
                elif kind == "plain":
                    raw = self._entry_of[name].select(0, b).cpu()
                elif kind == "state":
                    # The state caches of one layer sit in distinct KV-cache
                    # groups, so each has its own block of the request.
                    prefix = name[: -len(".ssm")]
                    raw = torch.cat(
                        [
                            kv_format.state_to_gpu(
                                self._entry_of[m]
                                .select(0, blocks[self._kv_group[m]][i])
                                .cpu(),
                                self._entry_of[m][0].numel()
                                // (2 * kv_format.KDA_DIM**2),
                            )
                            for m in self._kda_states[prefix]
                        ]
                    )
                else:
                    ring = (
                        self._entry_of[self._kda_conv[name[: -len(".conv")]]]
                        .select(0, b)
                        .cpu()
                    )
                    taps = ring.shape[0]
                    history = torch.stack(
                        [ring[(done - (taps - 1) + t) % taps] for t in range(taps - 1)]
                    )
                    # The ring holds, per tap, q and k of every head group and
                    # then v of every group; the GPU page holds q, k and v of
                    # every head in turn.
                    groups = history.shape[1] // 3
                    order = (
                        [2 * g for g in range(groups)]
                        + [2 * g + 1 for g in range(groups)]
                        + [2 * groups + g for g in range(groups)]
                    )
                    raw = history[:, order].reshape(taps - 1, -1).permute(1, 0)
                host[b].copy_(raw.contiguous().view(torch.uint8).reshape(-1))
