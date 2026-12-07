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

"""Full-attention K/V in the upstream GPU engine's page format.

A GPU page is LBHNC, `[H, N, K||V]`, in bf16 or OCP e4m3fn. The CR13 page is
`[K/V, H, 1, N, D]`, and its fp8 form interleaves the head-dim halves in 8 B
chunks and encodes the byte by another rule. The consumer receives GPU pages
into HBM staging over the host-staging registration path and converts them on
device.
"""

import dataclasses
import time
from collections.abc import Callable

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import CopyBlocksOp
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlAgentMetadata

from vllm_rbln.logger import init_logger

from . import kv_format
from .staging import (
    HbmStagedHostPath,
    as_rbln_metadata,
    bound,
    publish_as_upstream,
    query_upstream_peer,
)

logger = init_logger(__name__)

_FP8_CACHE_DTYPES = ("fp8", "fp8_e4m3")


def _gpu_backend(worker) -> str:
    return worker.vllm_config.kv_transfer_config.get_from_extra_config(
        "gpu_attn_backend", "FLASH_ATTN"
    )


def _fp8_pages(head_dim: int) -> Callable[[torch.Tensor], torch.Tensor]:
    """GPU fp8 [L, H, N, K||V, D] -> CR13 fp8 [L, K/V, H, N, D], in one graph.

    The interleave is a permutation matmul over the bytes held as bf16
    integers, since a copy with an 8 B innermost run leaves the device. A
    graph reads uint8 as int8, so the re-encode is written for signed values.
    """
    perm = [
        a * (head_dim // 2) + b * 8 + c
        for b in range(head_dim // 16)
        for a in range(2)
        for c in range(8)
    ]
    interleave = torch.zeros(head_dim, head_dim, dtype=torch.bfloat16)
    interleave[perm, list(range(head_dim))] = 1
    interleave = interleave.to("rbln")

    def convert(v):
        layers, heads, tokens, _, _ = v.shape
        f = torch.matmul(v.reshape(-1, head_dim).to(torch.bfloat16), interleave)
        s = torch.clamp(-f, 0, 1)
        em = f + 128 * s
        out = (
            f
            - torch.clamp(torch.minimum(em, 8 - em), min=0)
            + 128 * (torch.clamp(f + 2, 0, 1) * s)
        )
        out = out.to(torch.uint8).view(layers, heads, tokens, 2, head_dim)
        return out.permute(0, 3, 1, 2, 4).contiguous()

    compiled = torch.compile(convert, backend="rbln", dynamic=False)
    return lambda x: compiled(x.view(torch.int8))


class FlashAttnGpuConsumer(HbmStagedHostPath):
    """Receives LBHNC K/V pages into HBM staging and converts them on device."""

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._hbm_spans = []
        self.host_xfer_buffers = {
            name: self._bind_staging(cache.shape, cache.dtype)
            for name, cache in kv_caches.items()
        }
        self.nixl_memory_type = "VRAM"
        self._conversion: dict = {}

    def _query_agent_meta(
        self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id
    ):
        backend = _gpu_backend(self)
        base, rtt, offset = query_upstream_peer(
            self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id, backend
        )
        if self.vllm_config.cache_config.cache_dtype in _FP8_CACHE_DTYPES:
            # fp8 bytes move as they are, so both sides have to quantize by
            # the same scale; a GPU engine's is 1.
            scales = {
                (float(attn._k_scale_float), float(attn._v_scale_float))
                for attn in (
                    self.vllm_config.compilation_config.static_forward_context.values()
                )
                if hasattr(attn, "_k_scale_float")
            }
            if scales - {(1.0, 1.0)}:
                raise RuntimeError(
                    f"RBLN NIXL: GPU peer {expected_engine_id} stores fp8 K/V at "
                    f"scale 1, and this engine at {sorted(scales)}"
                )
        meta = as_rbln_metadata(self, base)
        problems = []
        if set(meta.region_mem_types or []) != {"DRAM"}:
            problems.append(f"memory types {meta.region_mem_types}")
        if len(meta.kv_caches_base_addr) != len(self._logical_region_geometry):
            problems.append(
                f"{len(meta.kv_caches_base_addr)} regions != local "
                f"{len(self._logical_region_geometry)}"
            )
        if meta.attn_backend_name != backend:
            problems.append(f"attn_backend {meta.attn_backend_name}")
        if meta.kv_cache_layout != "LBHNC":
            problems.append(f"kv_cache_layout {meta.kv_cache_layout}")
        if meta.block_size != self.block_size:
            problems.append(f"block_size {meta.block_size} != {self.block_size}")
        if list(meta.block_lens) != list(self.block_len_per_layer):
            problems.append(
                f"page bytes {sorted(set(meta.block_lens))} != "
                f"{sorted(set(self.block_len_per_layer))}"
            )
        if problems:
            raise RuntimeError(
                f"RBLN NIXL: GPU peer {expected_engine_id} refused: "
                + "; ".join(problems)
            )
        return meta, rtt, offset

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp) -> None:
        runner = copy_operation.__self__

        def copy_blocks(src, dst, src_ids, dst_ids, direction):
            if direction != "h2d":
                return copy_operation(src, dst, src_ids, dst_ids, direction)
            self._gpu_pages_to_kv_cache(
                src, dst, src_ids, dst_ids, runner.kv_cache_block_axes
            )

        self.copy_blocks = copy_blocks

    def _gpu_pages_to_kv_cache(self, src, dst, src_ids, dst_ids, block_axes) -> None:
        start = time.perf_counter()
        names = list(src)
        first = src[names[0]].select(block_axes[names[0]], src_ids[0])
        geom = kv_format.geom_of_page(first)
        layers = len(names)
        heads, tokens, dim = geom.num_kv_heads, geom.block_tokens, geom.head_dim
        fp8 = first.element_size() == 1
        state = self._conversion
        if not state:
            # Copies between bound buffers keep their speed in a worker that
            # holds many unbound device tensors; copies through those do not.
            dtype = torch.uint8 if fp8 else first.dtype
            state["gpu"] = bound((layers, heads, tokens, 2, dim), dtype)[0]
            if fp8:
                state["convert"] = _fp8_pages(dim)
            else:
                state["cr13"] = bound((layers, 2, heads, tokens, dim), dtype)[0]
        gathered = state["gpu"]
        # A copy moves 2 B units either way; uint8 pages are gathered as bf16.
        as_units = (lambda t: t.view(torch.bfloat16)) if fp8 else (lambda t: t)
        last = None
        for bs, bd in zip(src_ids, dst_ids):
            torch._foreach_copy_(
                [as_units(gathered[i]) for i in range(layers)],
                [
                    as_units(
                        src[n]
                        .select(block_axes[n], bs)
                        .view(gathered.dtype)
                        .reshape(gathered[i].shape)
                    )
                    for i, n in enumerate(names)
                ],
            )
            if fp8:
                pages = state["convert"](gathered)
            else:
                pages = state["cr13"]
                pages.copy_(gathered.permute(0, 3, 1, 2, 4))
            targets = [
                dst[n].select(block_axes[n], bd).view(gathered.dtype) for n in names
            ]
            torch._foreach_copy_(
                targets, [pages[i].reshape(t.shape) for i, t in enumerate(targets)]
            )
            last = targets[-1]
        # synchronize() returns before the device is done; a readback does not.
        last.reshape(-1)[-8:].cpu()
        logger.debug(
            "flash_attn GPU-format staging -> KV cache: %d block(s) in %.3f ms",
            len(src_ids),
            (time.perf_counter() - start) * 1e3,
        )


class FlashAttnGpuProducer:
    """An RBLN prefill engine serving LBHNC pages from its host staging.

    Pages are rewritten on the host after every d2h copy. It exists to
    exercise `FlashAttnGpuConsumer`.
    """

    def _publish_handshake_metadata(self, base_meta: NixlAgentMetadata) -> None:
        super()._publish_handshake_metadata(base_meta)
        backend = _gpu_backend(self)
        publish_as_upstream(
            self,
            dataclasses.replace(
                base_meta, attn_backend_name=backend, kv_cache_layout="LBHNC"
            ),
            backend,
        )

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp) -> None:
        runner = copy_operation.__self__
        to_gpu = (
            kv_format.rbln_fp8_to_gpu
            if self.vllm_config.cache_config.cache_dtype in _FP8_CACHE_DTYPES
            else kv_format.pack_kv_lbhnc
        )

        def copy_blocks(src, dst, src_ids, dst_ids, direction):
            copy_operation(src, dst, src_ids, dst_ids, direction)
            if direction != "d2h":
                return
            for name, buffer in dst.items():
                for block in dst_ids:
                    kv_format.convert_page_inplace(
                        buffer.select(runner.kv_cache_block_axes[name], block), to_gpu
                    )

        self.copy_blocks = copy_blocks
