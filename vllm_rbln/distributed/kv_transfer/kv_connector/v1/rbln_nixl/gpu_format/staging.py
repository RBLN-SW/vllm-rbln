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

"""What every GPU-format staging shares: bound HBM, the device wait, and a
window into the calls a worker makes on its NIXL agent."""

import dataclasses
import time
from contextlib import contextmanager

import msgspec
import torch
from rebel._C import vmem
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlAgentMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    GET_META_MSG,
    NixlHandshakePayload,
    compute_nixl_compatibility_hash,
)

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.metadata import (
    RblnNixlAgentMetadata,
)


def bound(shape, dtype: torch.dtype = torch.uint8) -> tuple[torch.Tensor, int]:
    """A device tensor on one flat HBM area, and that area's address.

    The dtype is the allocation's: a copy between allocations of different
    dtypes leaves the device, whatever views the two are seen through.
    """
    import nixl_rbln

    tensor = torch.empty(shape, dtype=dtype, device="rbln")
    torch.rbln.bind_device_memory(tensor)
    areas = nixl_rbln.entry_areas(tensor.data_ptr())
    size = tensor.numel() * tensor.element_size()
    if len(areas) != 1 or int(areas[0].size) < size:
        raise RuntimeError(
            f"RBLN NIXL: a staging allocation of {size}B is not one flat area"
        )
    return tensor, int(areas[0].device_addr)


def bound_bytes(size: int) -> tuple[torch.Tensor, int]:
    return bound((size,))


def wait_device(*written: torch.Tensor) -> None:
    """Return once the copies issued so far have landed in `written`."""
    for ptr in {t.untyped_storage().data_ptr() for t in written}:
        vmem.ensure_synced_on_device(ptr)
    event = torch.rbln.Event()
    event.record(torch.rbln.current_stream())
    event.synchronize()


def line_position(r: int) -> int:
    """Where a graph sees byte `r` of a 128 B line it reads as int8: the line
    arrives with its 8 B groups interleaved."""
    return ((r % 16) // 8) * 64 + (r // 16) * 8 + r % 8


def fp8_keys(dim: int):
    """int8 lines of e4m3fn codes -> the same values as a float8 tensor.

    The device stores a float8 output by the CR13 rule, and only a float8
    output copies into the float8 KV page without leaving the device.
    """
    q = torch.zeros(dim, dim, dtype=torch.float32)
    q[[line_position(r) for r in range(dim)], list(range(dim))] = 1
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


def signed_fp8_reencode(f):
    """OCP e4m3fn code -> CR13 fp8 code, on codes a graph read as int8.

    CR13 has a normal binade where e4m3fn has subnormals, and one NaN code.
    """
    u = -f
    negative = torch.clamp(u, 0, 1)
    below_nan = torch.clamp(u - 1, 0, 1)
    code = f + 128 * negative
    subnormal = torch.clamp(torch.minimum(code, 8 - code), min=0)
    return code - subnormal - 128 * below_nan


class _Intercepted:
    def __init__(self, agent, overrides):
        self._agent = agent
        self._overrides = overrides

    def __getattr__(self, name):
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._agent, name)


@contextmanager
def intercepted(worker, **overrides):
    """Answer the named agent calls ourselves while the block runs.

    Upstream builds its descriptor lists inside methods that also prep them,
    and a staging address has to replace the cache's before the prep.
    """
    agent = worker.nixl_wrapper
    worker.nixl_wrapper = _Intercepted(agent, overrides)
    try:
        yield agent
    finally:
        worker.nixl_wrapper = agent


class HbmStagedHostPath:
    """The host-staging registration path with its buffers on the device.

    Upstream registers `host_xfer_buffers` by `data_ptr()`. Bound to flat HBM
    and registered as VRAM, those pointers are replaced by the device
    addresses at the one call that hands the ranges to NIXL.
    """

    _hbm_spans: list[tuple[int, int, int]]

    def _bind_staging(self, shape, dtype: torch.dtype = torch.uint8) -> torch.Tensor:
        tensor, dev = bound(shape, dtype)
        self._hbm_spans.append(
            (tensor.data_ptr(), tensor.numel() * tensor.element_size(), dev)
        )
        return tensor

    def _hbm_addr(self, addr: int) -> int:
        for vaddr, size, dev in self._hbm_spans:
            if vaddr <= addr < vaddr + size:
                return dev + (addr - vaddr)
        raise RuntimeError(
            f"RBLN NIXL: address {hex(addr)} is not in any HBM staging buffer"
        )

    def _registered_ranges(self, ranges):
        """The ranges to register in place of the `data_ptr()` ones, with the
        region bases moved to the address space they are in."""
        bases = self.kv_caches_base_addr[self.engine_id]
        bases[self.tp_rank] = [self._hbm_addr(a) for a in bases[self.tp_rank]]
        return [(self._hbm_addr(a), n, d, s) for a, n, d, s in ranges]

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        agent = self.nixl_wrapper
        registered = None

        def get_reg_descs(ranges, mem_type):
            nonlocal registered
            if mem_type == "VRAM":
                if registered is None:
                    registered = self._registered_ranges(ranges)
                ranges = registered
            return agent.get_reg_descs(ranges, mem_type)

        with intercepted(self, get_reg_descs=get_reg_descs):
            super().register_kv_caches(kv_caches)


class BlockMajorStaging(HbmStagedHostPath):
    """Host-path staging laid out block-major: per staging block, one bound
    allocation per group of layers, so a graph reads a whole allocation.

    vLLM still computes descriptors per layer, against tensors that are never
    bound and so are an address space only. Their addresses are mapped to
    (block allocation, layer offset) when the local descriptors are prepped.
    """

    def _allocate_block_major(
        self,
        layers: dict[str, torch.Tensor],
        groups: list[list[str]],
        dtypes: list[torch.dtype],
    ) -> list[list[torch.Tensor]]:
        num_blocks = next(iter(layers.values())).shape[0]
        self._block_spans: list[tuple[int, int, int, int, int]] = []
        self._block_devs: list[list[int]] = []
        self._block_sizes: list[int] = []
        blocks = []
        for group, (names, dtype) in enumerate(zip(groups, dtypes, strict=True)):
            size = 0
            for n in names:
                page = layers[n][0].numel() * layers[n].element_size()
                self._block_spans.append(
                    (layers[n].data_ptr(), page, num_blocks, group, size)
                )
                size += page
            allocated = [
                bound((size // dtype.itemsize,), dtype)
                for _ in range(num_blocks if size else 0)
            ]
            blocks.append([tensor for tensor, _ in allocated])
            self._block_devs.append([dev for _, dev in allocated])
            self._block_sizes.append(size)
        return blocks

    def _registered_ranges(self, ranges):
        device_id = ranges[0][2]
        return [
            (dev, size, device_id, "")
            for devs, size in zip(self._block_devs, self._block_sizes)
            for dev in devs
        ]

    def _block_addr(self, addr: int) -> int:
        for base, page, num_blocks, group, offset in self._block_spans:
            if base <= addr < base + page * num_blocks:
                block, inner = divmod(addr - base, page)
                return self._block_devs[group][block] + offset + inner
        raise RuntimeError(
            f"RBLN NIXL: local descriptor {hex(addr)} is outside the staging"
        )

    def register_local_xfer_handler(self, block_size: int, **kwargs):
        agent = self.nixl_wrapper

        def get_xfer_descs(rows, mem_type):
            staged = rows.copy()
            for row in staged:
                row[0] = self._block_addr(int(row[0]))
            return agent.get_xfer_descs(staged, mem_type)

        with intercepted(self, get_xfer_descs=get_xfer_descs):
            return super().register_local_xfer_handler(block_size, **kwargs)


def query_upstream_peer(
    worker, sock, remote_pp_rank: int, remote_tp_rank: int, engine_id: str, backend: str
) -> tuple[NixlAgentMetadata, float, float]:
    """A GPU engine's handshake answer, its round trip time and clock offset.

    The peer is upstream vLLM, so its hash is upstream's for the attention
    backend it runs and its metadata carries no RBLN field.
    """
    start = time.perf_counter()
    sock.send(msgspec.msgpack.encode((GET_META_MSG, remote_pp_rank, remote_tp_rank)))
    payload_bytes, perf_bytes = sock.recv_multipart()
    recv = time.perf_counter()
    payload = msgspec.msgpack.Decoder(NixlHandshakePayload).decode(payload_bytes)
    expected = compute_nixl_compatibility_hash(
        worker.vllm_config, backend, transfer_mode=worker._TRANSFER_MODE
    )
    if payload.compatibility_hash != expected:
        raise RuntimeError(
            f"RBLN NIXL: GPU peer {engine_id} sent compatibility hash "
            f"{payload.compatibility_hash[:16]}, and upstream's for the "
            f"{backend} backend is {expected[:16]}."
        )
    meta = msgspec.msgpack.Decoder(NixlAgentMetadata).decode(
        payload.agent_metadata_bytes
    )
    if meta.engine_id != engine_id:
        raise RuntimeError(
            f"RBLN NIXL: GPU peer engine id {meta.engine_id} != {engine_id}"
        )
    return (
        meta,
        recv - start,
        msgspec.msgpack.decode(perf_bytes) - (start + recv) / 2,
    )


def as_rbln_metadata(worker, meta: NixlAgentMetadata) -> RblnNixlAgentMetadata:
    """Upstream metadata with the RBLN fields this worker pairs regions by,
    filled with its own geometry: a GPU peer's region is whole on one area."""
    geometry = worker._logical_region_geometry
    return RblnNixlAgentMetadata(
        **{
            f.name: getattr(meta, f.name) for f in dataclasses.fields(NixlAgentMetadata)
        },
        kv_area_slices=[[p.slice_id for p in g.areas] for g in geometry],
        kv_split_axes=[g.axis for g in geometry],
        kv_per_block=worker._kv_per_block,
    )


def publish_as_upstream(worker, meta: NixlAgentMetadata, backend: str) -> None:
    worker.xfer_handshake_metadata = NixlHandshakePayload(
        compatibility_hash=compute_nixl_compatibility_hash(
            worker.vllm_config, backend, transfer_mode=worker._TRANSFER_MODE
        ),
        agent_metadata_bytes=msgspec.msgpack.Encoder().encode(meta),
    )
