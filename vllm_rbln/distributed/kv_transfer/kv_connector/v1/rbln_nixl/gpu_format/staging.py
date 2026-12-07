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
        return [(self._hbm_addr(a), n, d, s) for a, n, d, s in ranges]

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        agent = self.nixl_wrapper
        remapped = False

        def get_reg_descs(ranges, mem_type):
            nonlocal remapped
            if mem_type == "VRAM":
                if not remapped:
                    bases = self.kv_caches_base_addr[self.engine_id]
                    bases[self.tp_rank] = [
                        self._hbm_addr(a) for a in bases[self.tp_rank]
                    ]
                    remapped = True
                ranges = self._registered_ranges(ranges)
            return agent.get_reg_descs(ranges, mem_type)

        with intercepted(self, get_reg_descs=get_reg_descs):
            super().register_kv_caches(kv_caches)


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
