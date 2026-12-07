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

"""MiniMax-M3 in the upstream GPU engine's page format, received by a
consumer of another TP degree.

A GPU K/V page is LBHNC e4m3fn, `[H, N, K||V]`, cut into the MSA kernel's
128-token blocks, and an index-K page is `[N, 128]`, e4m3fn under
`indexer_kv_dtype=fp8`. A consumer rank reads its head out of every kernel
block of a manager block: one contiguous run each, landing in token order.
The CR13 page `[K/V, H, 1, N, D]` gives a rank no such run, which is why the
pair is this format even between two RBLN engines of different TP degrees.

The consumer's staging is block-major, as `ds_mla`'s is.
"""

import dataclasses
import time

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import CopyBlocksOp
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlAgentMetadata

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.metadata import (
    connector_option,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_transfer_topology import (
    is_latent,
)
from vllm_rbln.logger import init_logger

from . import kv_format
from .staging import (
    BlockMajorStaging,
    as_rbln_metadata,
    fp8_keys,
    publish_as_upstream,
    query_upstream_peer,
    signed_fp8_reencode,
    wait_device,
)

logger = init_logger(__name__)

_KERNEL_BLOCK = 128
_LINE = 128
_FP8_DTYPES = (torch.uint8, torch.float8_e4m3fn)


def _gpu_backend(worker) -> str:
    return connector_option(worker.vllm_config, "gpu_attn_backend", "FLASH_ATTN")


def _is_kv_page(page: torch.Tensor) -> bool:
    return page.dim() >= 4 and page.shape[0] == 2


def _interleave() -> torch.Tensor:
    order = [a * 64 + b * 8 + c for b in range(8) for a in range(2) for c in range(8)]
    matrix = torch.zeros(_LINE, _LINE, dtype=torch.bfloat16)
    matrix[order, list(range(_LINE))] = 1
    return matrix.to("rbln")


class _MsaRegions:
    """Host-path registration of attention layers beside a key-only indexer."""

    def _layer_page_sizes(self, layer_names) -> set[int]:
        sizes = super()._layer_page_sizes(layer_names)
        # The lengths, strides and head bands this path uses are read per
        # region, so the check has nothing left to guard here.
        return {max(sizes)} if len(sizes) > 1 else sizes

    def _publish_handshake_metadata(self, base_meta: NixlAgentMetadata) -> None:
        if self.kv_buffer_device != "cpu":
            raise RuntimeError(
                "RBLN NIXL: gpu_kv_format 'minimax_m3' rides the host-staging "
                "registration; set kv_buffer_device='cpu'"
            )
        names = list(self.local_seen_layer_names)
        per_layer = len(self._logical_region_geometry) // len(names)
        # Host staging records every region as attention; the indexer is not.
        self._logical_region_latent = [
            is_latent(self._unwrapped_layer_spec(n))
            for n in names
            for _ in range(per_layer)
        ]
        super()._publish_handshake_metadata(base_meta)


class MinimaxM3GpuConsumer(_MsaRegions, BlockMajorStaging):
    """Receives one head's K/V kernel blocks and the index-K pages into
    block-major HBM staging and converts them on device."""

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        layers = {
            name: torch.empty(cache.shape, dtype=cache.dtype, device="rbln")
            for name, cache in kv_caches.items()
        }
        self.host_xfer_buffers = layers
        self.nixl_memory_type = "VRAM"
        kv = [n for n in layers if _is_kv_page(layers[n][0])]
        indexers = [n for n in layers if n not in kv]
        page = layers[kv[0]][0]
        if tuple(page.shape[:3]) != (2, 1, 1) or page.dtype != torch.uint8:
            raise RuntimeError(
                f"RBLN NIXL: a K/V page of {tuple(page.shape)} {page.dtype} is not "
                "one head's fp8 [2, 1, 1, N, D]"
            )
        tokens, dim = page.shape[-2], page.shape[-1]
        if dim != _LINE:
            raise RuntimeError(f"RBLN NIXL: head dim {dim}, and a line is {_LINE} B")
        index_dtype = layers[indexers[0]].dtype if indexers else torch.uint8
        # A bf16 index-K page is the same bytes on both engines; its staging is
        # a bf16 allocation so the copy into the cache stays on the device.
        self._index_is_fp8 = index_dtype in _FP8_DTYPES
        blocks = self._allocate_block_major(
            layers,
            [kv, indexers],
            [torch.uint8, torch.uint8 if self._index_is_fp8 else index_dtype],
        )
        self._kv_names, self._index_names = kv, indexers
        self._kv_in = [t.view(torch.int8) for t in blocks[0]]
        self._index_blocks = blocks[1]
        interleave = _interleave()
        num_kv = len(kv)

        def kv_pages(x):
            lines = torch.matmul(x.view(-1, _LINE).to(torch.bfloat16), interleave)
            codes = signed_fp8_reencode(lines).to(torch.uint8)
            return codes.view(num_kv, tokens, 2, _LINE).permute(0, 2, 1, 3)

        self._kv_graph = torch.compile(kv_pages, backend="rbln", dynamic=False)
        self._index_graph = None
        if indexers and self._index_is_fp8:
            keys_of = fp8_keys(_LINE)
            as_float8 = index_dtype == torch.float8_e4m3fn

            def index_pages(x):
                lines = x.view(-1, _LINE)
                if as_float8:
                    return keys_of(lines)
                lines = torch.matmul(lines.to(torch.bfloat16), interleave)
                return signed_fp8_reencode(lines).to(torch.uint8)

            self._index_graph = torch.compile(
                index_pages, backend="rbln", dynamic=False
            )
            self._index_in = [t.view(torch.int8) for t in blocks[1]]
        # Compiled at engine start and run on every block: a graph's first run
        # on a new input allocation is slow.
        with torch.inference_mode():
            for b in range(len(self._kv_in)):
                self._kv_graph(self._kv_in[b]).reshape(-1)[-8:].cpu()
                if self._index_graph is not None:
                    self._index_graph(self._index_in[b]).reshape(-1)[-8:].cpu()
        self._graph_threads = torch.get_num_threads()
        logger.info(
            "RBLN NIXL: minimax_m3 GPU-format staging on rank %d, %d block(s) of "
            "%d + %d KiB for %d K/V and %d %s index-K layer(s).",
            self.tp_rank,
            len(self._kv_in),
            self._block_sizes[0] >> 10,
            self._block_sizes[1] >> 10,
            len(kv),
            len(indexers),
            index_dtype,
        )

    def _query_agent_meta(
        self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id
    ):
        backend = _gpu_backend(self)
        base, rtt, offset = query_upstream_peer(
            self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id, backend
        )
        if base.attn_backend_name != backend:
            raise RuntimeError(
                f"RBLN NIXL: GPU peer {expected_engine_id} runs "
                f"{base.attn_backend_name}, not {backend}"
            )
        return as_rbln_metadata(self, base), rtt, offset

    def _validate_whole_engine_handshake(self, nixl_agent_meta, *args, **kwargs):
        if nixl_agent_meta.block_size == self.block_size:
            return super()._validate_whole_engine_handshake(
                nixl_agent_meta, *args, **kwargs
            )
        # Upstream refuses a smaller peer block on host staging because its
        # copy cannot reassemble the pieces. One head's kernel blocks land in
        # the staging block already in token order, so there is nothing to.
        self.use_host_buffer = False
        try:
            return super()._validate_whole_engine_handshake(
                nixl_agent_meta, *args, **kwargs
            )
        finally:
            self.use_host_buffer = True

    def post_process_device_kv_on_receive(self, *args, **kwargs) -> None:
        return None

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp) -> None:
        runner = copy_operation.__self__

        def copy_blocks(src, dst, src_ids, dst_ids, direction):
            if direction != "h2d":
                raise NotImplementedError(
                    "RBLN NIXL: a minimax_m3 GPU-format consumer does not save KV"
                )
            self._gpu_pages_to_kv_cache(
                dst, src_ids, dst_ids, runner.kv_cache_block_axes
            )

        self.copy_blocks = copy_blocks

    def _gpu_pages_to_kv_cache(self, dst, src_ids, dst_ids, block_axes) -> None:
        start = time.perf_counter()
        kv, indexers = self._kv_names, self._index_names
        # The graphs guard on torch's thread count, which the worker changes
        # after start.
        threads = torch.get_num_threads()
        torch.set_num_threads(self._graph_threads)
        for bs, bd in zip(src_ids, dst_ids):
            pages = self._kv_graph(self._kv_in[bs])
            targets = [dst[n].select(block_axes[n], bd) for n in kv]
            torch._foreach_copy_(
                targets, [pages[i].reshape(t.shape) for i, t in enumerate(targets)]
            )
            if not indexers:
                continue
            if self._index_graph is not None:
                rows = self._index_graph(self._index_in[bs])
            else:
                rows = self._index_blocks[bs]
            targets = [dst[n].select(block_axes[n], bd) for n in indexers]
            rows = rows.view(len(indexers), -1)
            torch._foreach_copy_(
                targets,
                [rows[i].view(t.dtype).reshape(t.shape) for i, t in enumerate(targets)],
            )
        torch.set_num_threads(threads)
        wait_device(*dst.values())
        logger.debug(
            "minimax_m3 GPU-format staging -> KV cache: %d block(s) in %.3f ms",
            len(src_ids),
            (time.perf_counter() - start) * 1e3,
        )


class MinimaxM3GpuProducer(_MsaRegions):
    """An RBLN prefill engine serving the GPU pages from its host staging, in
    128-token kernel blocks under upstream's metadata and hash.

    Pages are rewritten on the host after every d2h copy. It exists to
    exercise `MinimaxM3GpuConsumer`.
    """

    def _publish_handshake_metadata(self, base_meta: NixlAgentMetadata) -> None:
        super()._publish_handshake_metadata(base_meta)
        backend = _gpu_backend(self)
        per_logical = base_meta.block_size // _KERNEL_BLOCK
        regions = base_meta.region_num_blocks
        publish_as_upstream(
            self,
            dataclasses.replace(
                base_meta,
                block_size=_KERNEL_BLOCK,
                physical_blocks_per_logical_kv_block=per_logical,
                num_blocks=base_meta.num_blocks * per_logical,
                block_lens=[n // per_logical for n in base_meta.block_lens],
                block_strides=[n // per_logical for n in base_meta.block_strides],
                region_num_blocks=None
                if regions is None
                else [n * per_logical for n in regions],
                attn_backend_name=backend,
            ),
            backend,
        )

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp) -> None:
        runner = copy_operation.__self__

        def copy_blocks(src, dst, src_ids, dst_ids, direction):
            copy_operation(src, dst, src_ids, dst_ids, direction)
            if direction != "d2h":
                return
            for name, buffer in dst.items():
                for block in dst_ids:
                    page = buffer.select(runner.kv_cache_block_axes[name], block)
                    if _is_kv_page(page):
                        kv_format.convert_page_inplace(page, kv_format.rbln_fp8_to_gpu)
                        heads, tokens = page.shape[1], page.shape[-2]
                        by_head = page.reshape(-1).clone()
                        by_head = by_head.view(
                            heads, tokens // _KERNEL_BLOCK, _KERNEL_BLOCK, -1
                        )
                        page.reshape(-1).copy_(by_head.permute(1, 0, 2, 3).reshape(-1))
                    elif page.dtype in _FP8_DTYPES:
                        codes = kv_format._deinterleave_halves(
                            page.clone().view(torch.uint8)
                        )
                        page.view(torch.uint8).copy_(
                            kv_format.RBLN_TO_E4M3FN[codes.long()]
                        )

        self.copy_blocks = copy_blocks
