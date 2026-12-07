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

"""DeepSeek-style MLA with a sparse-attention indexer in the upstream GPU
engine's page format (A.X-K3).

A GPU latent row is `fp8_ds_mla`: 512 B of e4m3fn NoPE, four fp32 tile scales
and 128 B of bf16 k_pe. A GPU indexer page is 64-token kernel blocks of
`[64 x 128 B e4m3fn key | 64 x fp32 scale]`; it is one region, where CR13
keeps the scale in a cache of its own. Both scales are powers of two.

The consumer's staging is block-major: per staging block, one allocation with
that block's latent page of every layer and one with its indexer pages, so a
graph reads a whole allocation in 128 B lines.
"""

import dataclasses
import time

import torch
from rebel._C import vmem
from rebel.kv_cache import aligned_tensor
from vllm.distributed.kv_transfer.kv_connector.v1.base import CopyBlocksOp
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlAgentMetadata
from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.metadata import (
    connector_option,
)
from vllm_rbln.logger import init_logger

from . import kv_format
from .staging import (
    HbmStagedHostPath,
    as_rbln_metadata,
    bound,
    bound_bytes,
    intercepted,
    publish_as_upstream,
    query_upstream_peer,
    wait_device,
)

logger = init_logger(__name__)

_ROW, _OUT, _NOPE = kv_format.DS_MLA_ROW, kv_format.RBLN_MLA_ROW, kv_format.MLA_NOPE
_KERNEL_BLOCK, _KEY = kv_format.GPU_INDEXER_KERNEL_BLOCK, kv_format.INDEXER_DIM
_INDEXER_ROW = _KERNEL_BLOCK * (_KEY + 4)
_LINE = 128
_INTERLEAVE = [a * 64 + b * 8 + c for b in range(8) for a in range(2) for c in range(8)]


def _kind(name: str) -> str | None:
    if name.endswith(".indexer.k_cache.scale_cache"):
        return "scale"
    if name.endswith(".indexer.k_cache"):
        return "key"
    if name.endswith(".self_attn.attn"):
        return "latent"
    return None


def _gpu_backend(worker) -> str:
    return connector_option(worker.vllm_config, "gpu_attn_backend", "FLASHMLA_SPARSE")


def _signed_reencode(f):
    """OCP e4m3fn code -> CR13 fp8 code, on codes a graph read as int8."""
    s = torch.clamp(-f, 0, 1)
    em = f + 128 * s
    return (
        f
        - torch.clamp(torch.minimum(em, 8 - em), min=0)
        + 128 * (torch.clamp(f + 2, 0, 1) * s)
    )


def _line_shuffle(i: int) -> int:
    """Memory byte of a line that a graph sees as int8 element `i`."""
    q, r = divmod(i % _LINE, 8)
    return _LINE * (i // _LINE) + 8 * (q // 2 if q % 2 == 0 else 8 + q // 2) + r


def _selector(rows: int, cols: int, pairs) -> torch.Tensor:
    m = torch.zeros(rows, cols, dtype=torch.bfloat16)
    for i, j in pairs:
        m[i, j] = 1
    return m.to("rbln")


def _conversion_graphs(latents: int, indexers: int, tokens: int):
    """(latent graph, indexer graph) over one block-major staging block."""
    kernel_blocks = tokens // _KERNEL_BLOCK
    rows = latents * tokens
    interleave = torch.zeros(_LINE, _LINE, dtype=torch.bfloat16)
    interleave[_INTERLEAVE, list(range(_LINE))] = 1
    interleave = interleave.to("rbln")

    # Eight 656 B rows are 41 whole lines, and row j of a group starts
    # 656 * j mod 128 bytes into a 768 B window of them; one 0/1 matrix per
    # position moves its bytes to the CR13 row.
    group, head = 8, _NOPE + 16
    kpe_at, lines, window = _OUT - (_ROW - head), _ROW * 8 // _LINE, _OUT // _LINE
    moves = torch.zeros(group, _OUT, _OUT, dtype=torch.bfloat16)
    for j in range(group):
        shift = _ROW * j % _LINE
        pairs = [
            (shift + _LINE * (n // _LINE) + _INTERLEAVE[n % _LINE], n)
            for n in range(_NOPE)
        ]
        # A power-of-two fp32 scale is exact in bf16: its two high bytes.
        pairs += [
            (shift + _NOPE + 4 * i + 2 + b, _NOPE + 2 * i + b)
            for i in range(4)
            for b in range(2)
        ]
        pairs += [(shift + head + k, kpe_at + k) for k in range(_ROW - head)]
        for a, c in pairs:
            moves[j, _line_shuffle(a), _line_shuffle(c)] = 1
    nope_moves = moves[:, :, :_NOPE].contiguous().to("rbln")
    tail_moves = moves[:, :, _NOPE:].contiguous().to("rbln")

    def latent_pages(x):
        ln = x.view(rows // group, lines, _LINE)
        outs = []
        for j in range(group):
            first = _ROW * j // _LINE
            w = ln[:, first : first + window, :].reshape(rows // group, _OUT)
            w = w.to(torch.bfloat16)
            outs.append(
                _signed_reencode(torch.matmul(w, nope_moves[j])).to(torch.uint8)
            )
            outs.append(torch.matmul(w, tail_moves[j]).to(torch.uint8))
        return torch.cat(outs, dim=1).reshape(rows, _OUT)

    high = _selector(
        256,
        _KERNEL_BLOCK,
        [(_line_shuffle(4 * m + 3), m) for m in range(_KERNEL_BLOCK)],
    )
    low = _selector(
        256,
        _KERNEL_BLOCK,
        [(_line_shuffle(4 * m + 2), m) for m in range(_KERNEL_BLOCK)],
    )
    # The compiler does not lower exp2, so the fp32 exponent field picks its
    # power of two from a table through a one-hot matmul.
    pow2 = torch.tensor([0.0] + [2.0 ** (e - 127) for e in range(1, 256)])
    pow2 = pow2.to(torch.bfloat16).view(256, 1).to("rbln")
    exponents = torch.arange(256, dtype=torch.bfloat16).to("rbln")
    key_lines = _KERNEL_BLOCK * _KEY // _LINE

    def keys_and_scales(x):
        ln = x.view(indexers * kernel_blocks, _INDEXER_ROW // _LINE, _LINE)
        keys = ln[:, :key_lines, :].reshape(-1, _LINE).to(torch.bfloat16)
        keys = _signed_reencode(torch.matmul(keys, interleave)).to(torch.uint8)
        sl = ln[:, key_lines:, :].reshape(-1, 256).to(torch.bfloat16)
        e = 2 * torch.matmul(sl, high) + torch.clamp(-torch.matmul(sl, low), 0, 1)
        scales = torch.matmul((e.unsqueeze(-1) == exponents).to(torch.bfloat16), pow2)
        return keys, scales.reshape(indexers, tokens)

    return (
        torch.compile(latent_pages, backend="rbln", dynamic=False),
        torch.compile(keys_and_scales, backend="rbln", dynamic=False),
    )


class _DsMlaRegions:
    """The transfer regions of the GPU layout: a latent and an indexer page a
    layer, the indexer scale riding inside the indexer page."""

    _scale_caches: dict[str, torch.Tensor]

    def _layer_page_sizes(self, layer_names) -> set[int]:
        names = list(layer_names)
        sizes = super()._layer_page_sizes(names)
        # The check this feeds guards head bands, and a latent has none.
        if len(sizes) > 1 and all(self._layer_kv_heads(n) is None for n in names):
            return {max(sizes)}
        return sizes

    def _canonical_kv_layers(self) -> set[str]:
        return {n for n in super()._canonical_kv_layers() if _kind(n) != "scale"}

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        def gpu_spec(spec, kind):
            head = _ROW if kind == "latent" else _KEY + 4
            return dataclasses.replace(
                spec, head_size=head, dtype=torch.uint8, cache_dtype_str="auto"
            )

        self._scale_caches = {}
        for name, cache in kv_caches.items():
            kind = _kind(name)
            if kind == "scale":
                self._scale_caches[name] = cache
                self._layer_specs.pop(name, None)
            elif kind is not None:
                spec = self._layer_specs[name]
                if isinstance(spec, UniformTypeKVCacheSpecs):
                    self._layer_specs[name] = dataclasses.replace(
                        spec,
                        kv_cache_specs={
                            **spec.kv_cache_specs,
                            name: gpu_spec(spec.kv_cache_specs[name], kind),
                        },
                    )
                else:
                    self._layer_specs[name] = gpu_spec(spec, kind)
        if not self._scale_caches:
            raise RuntimeError(
                "RBLN NIXL: gpu_kv_format 'ds_mla' needs an fp8 sparse-attention "
                "indexer, whose scale cache no KV cache here is"
            )
        super().register_kv_caches(kv_caches)

    @staticmethod
    def _gpu_page_shapes(kv_caches: dict[str, torch.Tensor]) -> dict[str, tuple]:
        shapes = {}
        for name, cache in kv_caches.items():
            num_blocks, tokens = cache.shape[0], cache.shape[1]
            kind = _kind(name)
            if kind == "latent":
                shapes[name] = (num_blocks, tokens, _ROW)
            elif kind == "key":
                shapes[name] = (num_blocks, tokens // _KERNEL_BLOCK, _INDEXER_ROW)
            else:
                raise RuntimeError(
                    f"RBLN NIXL: unexpected ds_mla transfer layer {name}"
                )
        return shapes


class DsMlaGpuConsumer(_DsMlaRegions, HbmStagedHostPath):
    """Receives fp8_ds_mla latents and GPU indexer pages into block-major HBM
    staging and converts them on device."""

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._hbm_spans = []
        # vLLM computes descriptors against these per-layer buffers; no
        # transfer lands in them. `_block_addr` maps their addresses to the
        # block-major allocations.
        layers = {
            name: self._bind_staging(shape)
            for name, shape in self._gpu_page_shapes(kv_caches).items()
        }
        self.host_xfer_buffers = layers
        self.nixl_memory_type = "VRAM"
        latents = [n for n in layers if _kind(n) == "latent"]
        indexers = [n for n in layers if _kind(n) == "key"]
        num_blocks = layers[latents[0]].shape[0]
        self._block_spans = []
        sizes = [0, 0]
        for group, names in enumerate((latents, indexers)):
            for n in names:
                page = layers[n][0].numel()
                self._block_spans.append(
                    (
                        self._hbm_addr(layers[n].data_ptr()),
                        page,
                        num_blocks,
                        group,
                        sizes[group],
                    )
                )
                sizes[group] += page
        blocks: tuple[list, list] = ([], [])
        self._block_devs: tuple[list, list] = ([], [])
        for _ in range(num_blocks):
            for group in (0, 1):
                tensor, dev = bound_bytes(sizes[group])
                blocks[group].append(tensor)
                self._block_devs[group].append(dev)
        self._block_sizes = sizes
        self._latent_names, self._indexer_names = latents, indexers
        self._tokens = layers[latents[0]].shape[1]
        self._latent_in = [t.view(torch.int8) for t in blocks[0]]
        self._indexer_in = [t.view(torch.int8) for t in blocks[1]]
        self._latent_graph, self._indexer_graph = _conversion_graphs(
            len(latents), len(indexers), self._tokens
        )
        # Compiled at engine start, under inference mode as a step runs, and
        # run on every block: a graph's first run on a new input allocation is
        # slow, and a recompile inside a step outlasts the step timeout.
        with torch.inference_mode():
            for b in range(num_blocks):
                self._latent_graph(self._latent_in[b]).reshape(-1)[-8:].cpu()
                self._indexer_graph(self._indexer_in[b])[0].reshape(-1)[-8:].cpu()
        self._graph_threads = torch.get_num_threads()
        self._key_bridge: torch.Tensor | None = None
        logger.info(
            "RBLN NIXL: ds_mla GPU-format staging, %d block(s) of %d + %d KiB for "
            "%d latent and %d indexer layer(s).",
            num_blocks,
            sizes[0] >> 10,
            sizes[1] >> 10,
            len(latents),
            len(indexers),
        )

    def _registered_ranges(self, ranges):
        device_id = ranges[0][2]
        return [
            (dev, self._block_sizes[group], device_id, "")
            for group in (0, 1)
            for dev in self._block_devs[group]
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

    def _query_agent_meta(
        self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id
    ):
        backend = _gpu_backend(self)
        base, rtt, offset = query_upstream_peer(
            self, sock, remote_pp_rank, remote_tp_rank, expected_engine_id, backend
        )
        # A GPU engine's block is a 64-token kernel block, and a manager
        # block's kernel blocks are contiguous: fold them back into ours.
        r = base.physical_blocks_per_logical_kv_block
        folded = dataclasses.replace(
            base,
            block_size=base.block_size * r,
            num_blocks=base.num_blocks // r,
            block_lens=[x * r for x in base.block_lens],
            block_strides=[x * r for x in base.block_strides],
            region_num_blocks=None
            if base.region_num_blocks is None
            else [x // r for x in base.region_num_blocks],
            physical_blocks_per_logical_kv_block=1,
        )
        meta = as_rbln_metadata(self, folded)
        problems = []
        if meta.attn_backend_name != backend:
            problems.append(f"backend {meta.attn_backend_name}")
        if meta.block_size != self.block_size:
            problems.append(f"block_size {meta.block_size} != {self.block_size}")
        if len(meta.block_lens) != len(self._logical_region_geometry):
            problems.append(
                f"{len(meta.block_lens)} regions != local "
                f"{len(self._logical_region_geometry)}"
            )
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
                raise NotImplementedError(
                    "RBLN NIXL: a ds_mla GPU-format consumer does not save KV"
                )
            self._gpu_pages_to_kv_cache(
                dst, src_ids, dst_ids, runner.kv_cache_block_axes
            )

        self.copy_blocks = copy_blocks

    def _gpu_pages_to_kv_cache(self, dst, src_ids, dst_ids, block_axes) -> None:
        latents, indexers, tokens = (
            self._latent_names,
            self._indexer_names,
            self._tokens,
        )
        scale_caches = [self._scale_caches[n + ".scale_cache"] for n in indexers]
        # The graphs guard on torch's thread count, which the worker changes
        # after start.
        start = time.perf_counter()
        threads = torch.get_num_threads()
        torch.set_num_threads(self._graph_threads)
        for bs, bd in zip(src_ids, dst_ids):
            rows = self._latent_graph(self._latent_in[bs])
            keys, scales = self._indexer_graph(self._indexer_in[bs])
            latent_pages = [
                dst[n].select(block_axes[n], bd).view(torch.uint8) for n in latents
            ]
            key_pages = [dst[n].select(block_axes[n], bd) for n in indexers]
            scale_pages = [cache.select(0, bd) for cache in scale_caches]
            # The compiler emits no fp8, and a uint8 allocation copied into the
            # fp8 key cache pulls the whole cache to the host first. Pay the
            # host path on a block-sized fp8 buffer, then copy fp8 to fp8.
            if self._key_bridge is None:
                self._key_bridge = bound(
                    (len(indexers), tokens, _KEY), key_pages[0].dtype
                )[0]
            bridge = self._key_bridge
            bridge.view(torch.uint8).copy_(keys.reshape(bridge.shape))
            vmem.ensure_synced_on_device(bridge.data_ptr())
            # One foreach per destination kind: mixed into one, the pages came
            # out wrong.
            torch._foreach_copy_(
                latent_pages,
                [
                    rows[i * tokens : (i + 1) * tokens].reshape(p.shape)
                    for i, p in enumerate(latent_pages)
                ],
            )
            torch._foreach_copy_(
                key_pages, [bridge[i].reshape(p.shape) for i, p in enumerate(key_pages)]
            )
            torch._foreach_copy_(
                scale_pages,
                [scales[i].reshape(p.shape) for i, p in enumerate(scale_pages)],
            )
            wait_device()
        torch.set_num_threads(threads)
        wait_device(*dst.values(), *self._scale_caches.values())
        logger.debug(
            "ds_mla GPU-format staging -> KV cache: %d block(s) in %.3f ms",
            len(src_ids),
            (time.perf_counter() - start) * 1e3,
        )


class DsMlaGpuProducer(_DsMlaRegions):
    """An RBLN prefill engine serving the GPU layout from its host staging.

    Pages are requantized on the host at every d2h copy. It exists to exercise
    `DsMlaGpuConsumer`.
    """

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self.host_xfer_buffers = {
            name: aligned_tensor(torch.Size(shape).numel() // 2)
            .view(torch.uint8)
            .view(shape)
            for name, shape in self._gpu_page_shapes(kv_caches).items()
        }

    def _publish_handshake_metadata(self, base_meta: NixlAgentMetadata) -> None:
        super()._publish_handshake_metadata(base_meta)
        backend = _gpu_backend(self)
        r = self.block_size // _KERNEL_BLOCK
        publish_as_upstream(
            self,
            dataclasses.replace(
                base_meta,
                attn_backend_name=backend,
                block_size=_KERNEL_BLOCK,
                num_blocks=base_meta.num_blocks * r,
                block_lens=[x // r for x in base_meta.block_lens],
                block_strides=[x // r for x in base_meta.block_strides],
                region_num_blocks=None
                if base_meta.region_num_blocks is None
                else [x * r for x in base_meta.region_num_blocks],
                physical_blocks_per_logical_kv_block=r,
            ),
            backend,
        )

    def set_host_xfer_buffer_ops(self, copy_operation: CopyBlocksOp) -> None:
        runner = copy_operation.__self__

        def copy_blocks(src, dst, src_ids, dst_ids, direction):
            if direction != "d2h":
                raise NotImplementedError(
                    "RBLN NIXL: a ds_mla GPU-format producer does not load KV"
                )
            for name, host in dst.items():
                for b in dst_ids:
                    page = src[name].select(runner.kv_cache_block_axes[name], b)
                    cr13 = torch.empty(page.shape, dtype=page.dtype)
                    cr13.copy_(page)
                    if _kind(name) == "latent":
                        gpu = kv_format.rbln_to_ds_mla(cr13)
                    else:
                        scale_page = self._scale_caches[name + ".scale_cache"].select(
                            0, b
                        )
                        scale = torch.empty(scale_page.shape, dtype=scale_page.dtype)
                        scale.copy_(scale_page)
                        gpu = kv_format.rbln_indexer_to_gpu(
                            cr13.view(torch.uint8), scale.reshape(-1)
                        )
                    host[b].view(-1).copy_(gpu.view(-1))

        self.copy_blocks = copy_blocks
