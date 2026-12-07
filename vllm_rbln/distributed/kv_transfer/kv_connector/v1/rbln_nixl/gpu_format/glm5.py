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
import time
from typing import Any, NamedTuple

import torch

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.metadata import (
    ChipletSplitAxis,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.registration import (
    RSD_SHARDS,
)
from vllm_rbln.logger import init_logger

from . import kv_format
from .staging import bound_bytes, intercepted, wait_device

logger = init_logger(__name__)

# Staging segments the descriptors of a converted region are computed in. They
# name no memory; `_locate` maps them to a block allocation before any prep.
_VIRTUAL_BASE = 1 << 56
_LINE = 128
# An int8 line reaches a graph with its 8 B groups in this order.
_LINE_ORDER = [a * 64 + b * 8 + c for b in range(8) for a in range(2) for c in range(8)]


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


def _line_position(r: int) -> int:
    return ((r % 16) // 8) * 64 + (r // 16) * 8 + r % 8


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
            m[_line_position(4 * j + byte), line * 32 + j] = 1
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


def _fp8_keys(dim: int):
    """int8 lines of e4m3fn codes -> the same values as a float8 tensor.

    The device stores a float8 output by the CR13 rule, and only a float8
    output copies into the float8 KV page without leaving the device.
    """
    q = torch.zeros(dim, dim, dtype=torch.float32)
    q[[_line_position(r) for r in range(dim)], list(range(dim))] = 1
    q = q.to("rbln")

    def keys(lines):
        c = torch.matmul(lines.to(torch.float32), q)
        negative = c < 0.0
        mag = torch.where(negative, c + 128.0, c)
        pow2 = torch.ones_like(mag)
        for k in (3, 2, 1, 0):
            bit = mag >= 8.0 * 2**k
            pow2 = torch.where(bit, pow2 * 2.0 ** (2**k), pow2)
            mag = torch.where(bit, mag - 8.0 * 2**k, mag)
        v = torch.where(pow2 > 1.0, (8.0 + mag) * pow2 * 2.0**-10, mag * 2.0**-9)
        # The device stores an exact -0.0 as 0x00 and a tiny negative as 0x80.
        v = torch.where(
            negative, torch.where(v > 0.0, -v, torch.full_like(v, -(2.0**-12))), v
        )
        return v.to(torch.float8_e4m3fn)

    return keys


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


class _Glm5Regions:
    """Which registered regions carry which GLM-5.3 cache."""

    _gpu_names: list[str]

    def _register_kv_caches_impl(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._gpu_names = list(kv_caches)
        super()._register_kv_caches_impl(kv_caches)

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

    def _conv_regions(self, regions, geoms):
        """KDA conv ring regions as (region, index of its storage), and the storages."""
        storages: list[torch.Tensor] = []
        out = []
        for i, geom in enumerate(geoms):
            entry = regions[i][0]
            if (
                entry.dim() == 5
                and geom.axis is ChipletSplitAxis.BLOCK
                and geom.slices > 1
            ):
                ptrs = [e.data_ptr() for e in storages]
                if entry.data_ptr() not in ptrs:
                    storages.append(entry)
                    ptrs.append(entry.data_ptr())
                out.append((i, ptrs.index(entry.data_ptr())))
        return out, storages


class Glm5GpuConsumer(_Glm5Regions):
    """Receives GLM-5.3 KV in the GPU format and converts it on device."""

    def _region_geometries(self, regions):
        geoms, area_descs = super()._region_geometries(regions)
        geoms = list(geoms)
        latent = self._latent_regions(regions, geoms)
        entries: dict[int, _Entry] = {}
        rings: set[int] = set()
        areas: dict[int, _Area] = {}
        plain_size = 0
        for (entry, _, offset, _), geom in zip(regions, geoms, strict=True):
            ptr = entry.data_ptr()
            nblocks = entry.shape[0]
            block_bytes = entry.numel() * entry.element_size() // nblocks
            if ptr not in entries:
                if entry.dim() == 5 and geom.slices > 1:
                    rings.add(ptr)
                    entries[ptr] = _Entry(entry, 0, block_bytes)
                else:
                    entries[ptr] = _Entry(entry, plain_size, block_bytes)
                    plain_size += block_bytes
            block_len = block_bytes // geom.slices
            for place in geom.areas:
                if place.block_len != block_len:
                    raise RuntimeError(
                        f"RBLN NIXL: a region block of {place.block_len}B on an "
                        f"area block of {block_len}B"
                    )
                base = place.device_addr - offset // geom.slices
                areas[base] = _Area(
                    base,
                    nblocks * block_len,
                    block_len,
                    ptr,
                    "ring" if ptr in rings else "plain",
                    entries[ptr].offset,
                    place.slice_id * block_len,
                )
        if set(areas) != {addr for addr, _ in area_descs}:
            raise RuntimeError(
                "RBLN NIXL: the areas derived from the region geometries are not "
                "the registered ones"
            )
        block_counts = {e.tensor.shape[0] for e in entries.values()}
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
        indexers, indexer_size, converted = [], 0, set()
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
            converted.update((entry.data_ptr(), regions[k][0].data_ptr()))
        conv_regions, convs = self._conv_regions(regions, geoms)
        if {e.data_ptr() for e in convs} != rings:
            raise RuntimeError(
                "RBLN NIXL: a 5-d KV entry cut across chiplets is not a KDA conv "
                "ring the GPU format describes"
            )
        conv_page = 0
        for i, j in conv_regions:
            taps, kinds, rows, lanes = regions[i][0].shape[1:]
            conv_page = (taps - 1) * kinds * rows * lanes * regions[i][0].element_size()
            restage(i, "conv", j, conv_page // geoms[i].slices, j * conv_page)
        sizes = {
            "plain": plain_size,
            "latent": latent_size,
            "state": latent_size if states else 0,
            "indexer": indexer_size,
            "conv": conv_page * len(convs),
        }
        if plain_size % _LINE:
            raise RuntimeError(
                f"RBLN NIXL: the unconverted staging of {plain_size}B is not whole "
                f"{_LINE}B lines"
            )
        blocks: dict[str, list[torch.Tensor]] = {kind: [] for kind in sizes}
        devs: dict[str, list[int]] = {kind: [] for kind in sizes}
        for _ in range(nblocks):
            for kind, size in sizes.items():
                if size:
                    tensor, dev = bound_bytes(size)
                    blocks[kind].append(tensor)
                    devs[kind].append(dev)

        table = sorted(a for a in areas.values() if a.kind != "ring")
        self._staged_areas = table
        self._staged_bases = [a.base for a in table]
        self._staged_devs = devs
        self._staged_entries = entries
        self._staged_rows: list[tuple[Any, Any]] = []
        self._staged_pending: dict[str, dict] = {}
        self._staged_tokens: dict[str, int] = {}
        self._latents = latent_entries
        self._indexers = indexers
        self._indexer_storages = converted
        self._convs = convs

        passed_through = [
            e.tensor
            for ptr, e in entries.items()
            if ptr not in rings
            and ptr not in converted
            and not (states and ptr in {t.data_ptr() for t in latent_entries})
        ]
        if not all(t.dtype == torch.bfloat16 for t in passed_through):
            raise RuntimeError(
                "RBLN NIXL: a KV entry the GLM-5.3 GPU format leaves as it is "
                f"holds {sorted({str(t.dtype) for t in passed_through})}, and the "
                "pass-through graph reads bfloat16"
            )
        self._plain_in = [t.view(torch.bfloat16).view(-1, 64) for t in blocks["plain"]]
        self._plain_graph = _compiled(lambda x: x * 1.0, self._plain_in)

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
            keys_of, scales_of = _fp8_keys(dim), _pow2_scales(pools)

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
            # A scale cache is still read as its own region, and arrives again
            # inside the indexer sub-page, which is the copy that is converted.
            if key in self._indexer_storages:
                continue
            covered = sorted(spans)
            whole = self._staged_entries[key].block_bytes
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

        dst: list[torch.Tensor] = []
        src: list[torch.Tensor] = []
        for block, keys in by_kind["plain"].items():
            flat = self._plain_graph(self._plain_in[block]).reshape(-1)
            for key in keys:
                entry = self._staged_entries[key]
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
            wait_device(
                *(e.tensor for e in self._staged_entries.values()), *self._latents
            )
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


class Glm5GpuProducer(_Glm5Regions):
    """An RBLN prefill engine serving GLM-5.3 KV in the GPU format.

    Each converted cache is served from a copy this rank rewrites on the host
    after the step that finishes a prompt, so it costs what a GPU engine's
    cache would not. It exists to exercise `Glm5GpuConsumer`.
    """

    #: Block ids per request still being prefilled; None until registration.
    _serving: dict[str, list[list[int]]] | None = None

    def _region_geometries(self, regions):
        geoms, area_descs = super()._region_geometries(regions)
        geoms, area_descs = list(geoms), list(area_descs)

        def serve(i, stage, dev):
            nblocks, block_len = stage.shape[1], stage.shape[2]
            geoms[i] = geoms[i]._replace(
                areas=tuple(
                    type(p)(
                        dev + p.slice_id * nblocks * block_len, block_len, p.slice_id
                    )
                    for p in geoms[i].areas
                )
            )

        def staged(slices, nblocks, block_len):
            tensor, dev = bound_bytes(slices * nblocks * block_len)
            area_descs.append((dev, tensor.numel()))
            return tensor.view(slices, nblocks, block_len), dev

        latent = self._latent_regions(regions, geoms)
        latent_stages = []
        self._served_latents = []
        for i in latent:
            entry, geom = regions[i][0], geoms[i]
            stage, dev = staged(
                geom.slices, entry.shape[0], 2 * geom.areas[0].block_len
            )
            serve(i, stage, dev)
            latent_stages.append((stage, dev))
            self._served_latents.append((self._gpu_names[i], entry, stage))
        self._served_states = []
        for i, j in self._state_regions(regions, geoms, latent):
            stage, dev = latent_stages[j]
            geom = geoms[i]
            if (
                geom.slices != stage.shape[0]
                or 2 * geom.areas[0].block_len != stage.shape[2]
            ):
                raise RuntimeError(
                    "RBLN NIXL: a KDA state region is cut unlike the latent on "
                    "its storage"
                )
            serve(i, stage, dev)
            self._served_states.append((self._gpu_names[i], regions[i][0], stage))
        self._served_indexers = []
        for i, k in self._indexer_regions(geoms):
            entry, geom = regions[i][0], geoms[i]
            pools = geom.areas[0].block_len // entry.shape[-1]
            stage, dev = staged(
                geom.slices, entry.shape[0], pools * (entry.shape[-1] + 4)
            )
            serve(i, stage, dev)
            self._served_indexers.append(
                (self._gpu_names[i], entry, regions[k][0], stage, pools)
            )
        conv_regions, convs = self._conv_regions(regions, geoms)
        conv_stages = []
        for entry in convs:
            taps, kinds, rows, lanes = entry.shape[1:]
            history = (taps - 1) * kinds * rows * lanes * entry.element_size()
            conv_stages.append(
                staged(RSD_SHARDS, entry.shape[0], history // RSD_SHARDS)
            )
        self._served_convs = []
        for i, j in conv_regions:
            if geoms[i].slices != RSD_SHARDS:
                raise RuntimeError(
                    f"RBLN NIXL: a KDA conv ring cut {geoms[i].slices} ways"
                )
            serve(i, *conv_stages[j])
            self._served_convs.append(
                (self._gpu_names[i], regions[i][0], conv_stages[j][0])
            )
        self._serving = {}
        self._prompt_left: dict[str, int] = {}
        self._prompt_len: dict[str, int] = {}
        return geoms, area_descs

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
        group_of = {
            name: gi
            for gi, group in enumerate(self.kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }

        def write(stage, block, raw):
            raw = raw.contiguous().view(torch.uint8).reshape(stage.shape[0], -1)
            for i in range(stage.shape[0]):
                stage[i, block].copy_(raw[i])

        written = False
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            if req_id not in serving:
                continue
            self._prompt_left[req_id] -= num_tokens
            # A producer stops one token short of the prompt.
            if self._prompt_left[req_id] > 1:
                continue
            blocks = serving[req_id]
            for name, entry, stage in self._served_latents:
                for b in blocks[group_of[name]]:
                    rows = kv_format.latent_to_gpu_bf16(entry.select(0, b).cpu())
                    # The consumer's cast keeps the sign of a tiny negative,
                    # not of a negative zero.
                    rows[(rows == 0) & torch.signbit(rows)] = -(2.0**-10)
                    write(stage, b, rows)
            for name, entry, stage in self._served_states:
                for b in blocks[group_of[name]]:
                    page = entry.select(0, b).cpu()
                    heads = page.numel() // (2 * kv_format.KDA_DIM * kv_format.KDA_DIM)
                    write(stage, b, kv_format.state_to_gpu(page, heads))
            done = self._prompt_len[req_id] - self._prompt_left[req_id]
            for name, entry, stage in self._served_convs:
                for b in blocks[group_of[name.rsplit(".", 1)[0] + ".0"]]:
                    ring = entry.select(0, b).cpu()
                    taps = ring.shape[0]
                    history = torch.stack(
                        [ring[(done - (taps - 1) + t) % taps] for t in range(taps - 1)]
                    )
                    write(
                        stage,
                        b,
                        history.reshape(taps - 1, history.shape[1], -1).permute(
                            1, 2, 0
                        ),
                    )
            for name, key_entry, scale_entry, stage, pools in self._served_indexers:
                for b in blocks[group_of[name]]:
                    key = key_entry.select(0, b).cpu()
                    scale = scale_entry.select(0, b).cpu().float().reshape(-1)
                    write(stage, b, kv_format.indexer_to_gpu(key, scale, pools))
            written = True
        if written:
            wait_device(
                *(t[2] for t in self._served_latents),
                *(t[3] for t in self._served_indexers),
                *(t[2] for t in self._served_convs),
            )
