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

"""KV page byte formats: upstream vLLM GPU caches and the CR13 caches they map to.

The GPU -> CR13 functions are the host reference of what the device graphs in
this package compute. The CR13 -> GPU functions exist only so an RBLN producer
can stand in for a GPU one.
"""

from dataclasses import dataclass

import torch
from rebel.ops.torch_custom_ops import kda


@dataclass(frozen=True)
class BlockGeom:
    num_kv_heads: int
    block_tokens: int
    head_dim: int

    @property
    def elems(self) -> int:
        return 2 * self.num_kv_heads * self.block_tokens * self.head_dim


def permute_kv_split(block: torch.Tensor, g: BlockGeom) -> torch.Tensor:
    """LBHNC page [H, N, K||V] -> CR13 logical page [K/V, H, N, D]."""
    h, n, d = g.num_kv_heads, g.block_tokens, g.head_dim
    return block.view(h, n, 2, d).permute(2, 0, 1, 3).contiguous()


def pack_kv_lbhnc(block: torch.Tensor, g: BlockGeom) -> torch.Tensor:
    """Inverse of permute_kv_split, for a producer standing in for a GPU."""
    h, n, d = g.num_kv_heads, g.block_tokens, g.head_dim
    return block.view(2, h, n, d).permute(1, 2, 0, 3).contiguous()


def _rbln_e4m3_decode(b: int) -> float:
    sign = -1.0 if b & 0x80 else 1.0
    e, f = (b >> 3) & 0xF, b & 7
    if e == 0 and f == 0:
        return sign * 0.0
    if e == 15 and f == 7:
        return float("nan")
    return sign * 2.0 ** (max(e, 0) - 7) * (1 + f / 8)


def _rbln_e4m3_encode(x: float) -> int:
    """The CR13 KV store rule: exponent field 0 is a normal
    binade (2^-7), |x| < 2^-7 flushes to signed zero, ties away from zero."""
    import math

    if math.isnan(x):
        return 0x7F
    sign = 0x80 if math.copysign(1.0, x) < 0 else 0
    m = abs(x)
    if m >= 448:
        return sign | 0x7E
    if m < 2.0**-7:
        return sign
    e = max(-7, min(8, math.floor(math.log2(m))))
    f = math.floor((m / 2.0**e - 1) * 8 + 0.5)
    if f >= 8:
        e, f = e + 1, 0
    return sign | ((e + 7) << 3) | f


def _lut(fn) -> torch.Tensor:
    return torch.tensor([fn(b) for b in range(256)], dtype=torch.uint8)


E4M3FN_TO_RBLN = _lut(
    lambda b: _rbln_e4m3_encode(
        torch.tensor([b], dtype=torch.uint8).view(torch.float8_e4m3fn).item()
    )
)
RBLN_TO_E4M3FN = _lut(
    lambda b: (
        torch.tensor([max(-448.0, min(448.0, _rbln_e4m3_decode(b)))])
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .item()
    )
)


def _interleave_halves(x: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    d = x.shape[-1]
    lo = x[..., : d // 2].reshape(*x.shape[:-1], d // 2 // chunk, chunk)
    hi = x[..., d // 2 :].reshape(*x.shape[:-1], d // 2 // chunk, chunk)
    return torch.stack([lo, hi], -2).reshape(x.shape)


def _deinterleave_halves(x: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    d = x.shape[-1]
    y = x.reshape(*x.shape[:-1], d // 2 // chunk, 2, chunk)
    return torch.cat(
        [
            y[..., 0, :].reshape(*x.shape[:-1], d // 2),
            y[..., 1, :].reshape(*x.shape[:-1], d // 2),
        ],
        -1,
    )


def gpu_fp8_to_rbln(block: torch.Tensor, g: BlockGeom) -> torch.Tensor:
    """LBHNC e4m3fn page -> CR13 fp8 page: K/V split, head-dim interleave and
    byte re-encode."""
    kv = permute_kv_split(block.view(torch.uint8), g)
    return E4M3FN_TO_RBLN[_interleave_halves(kv).long()]


def rbln_fp8_to_gpu(block: torch.Tensor, g: BlockGeom) -> torch.Tensor:
    """Inverse direction, for a producer standing in for a GPU."""
    h, n, d = g.num_kv_heads, g.block_tokens, g.head_dim
    kv = RBLN_TO_E4M3FN[
        _deinterleave_halves(block.view(torch.uint8).view(2, h, n, d)).long()
    ]
    return pack_kv_lbhnc(kv, g)


DS_MLA_ROW, RBLN_MLA_ROW, MLA_NOPE, MLA_TILES = 656, 768, 512, 4
INDEXER_DIM, GPU_INDEXER_KERNEL_BLOCK = 128, 64
FP8_MAX = 448.0
RBLN_E4M3_VALUE = torch.tensor(
    [_rbln_e4m3_decode(b) for b in range(256)], dtype=torch.float32
)


def _to_rbln_fp8(codes: torch.Tensor) -> torch.Tensor:
    """e4m3fn bytes [..., 128 k] -> CR13 bytes, every 128-vector interleaved."""
    shape = codes.shape
    return _interleave_halves(
        E4M3FN_TO_RBLN[codes.long()].reshape(*shape[:-1], -1, 128)
    ).reshape(shape)


def _rbln_fp8_values(codes: torch.Tensor) -> torch.Tensor:
    shape = codes.shape
    return RBLN_E4M3_VALUE[
        _deinterleave_halves(codes.reshape(*shape[:-1], -1, 128)).long()
    ].reshape(shape)


def _pow2_ceil(x: torch.Tensor) -> torch.Tensor:
    return torch.exp2(torch.ceil(torch.log2(x)))


def _e4m3fn(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(torch.uint8)


def ds_mla_to_rbln(block: torch.Tensor) -> torch.Tensor:
    """fp8_ds_mla rows -> CR13 768 B rows. Power-of-two fp32 scales are exact in bf16,
    so only the NoPE bytes are re-encoded; nothing is requantized."""
    rows = block.view(torch.uint8).reshape(-1, DS_MLA_ROW)
    out = torch.zeros(rows.shape[0], RBLN_MLA_ROW, dtype=torch.uint8)
    out[:, :MLA_NOPE] = _to_rbln_fp8(rows[:, :MLA_NOPE])
    out[:, MLA_NOPE : MLA_NOPE + 8] = (
        rows[:, 512:528]
        .contiguous()
        .view(torch.float32)
        .to(torch.bfloat16)
        .view(torch.uint8)
    )
    out[:, 640:] = rows[:, 528:]
    return out


def rbln_to_ds_mla(block: torch.Tensor) -> torch.Tensor:
    """GPU-side store of CR13 latent values: per-128 tile
    scale = pow2ceil(max(amax / 448, 1e-4)), e4m3fn round to nearest even."""
    rows = block.view(torch.uint8).reshape(-1, RBLN_MLA_ROW)
    n = rows.shape[0]
    scale = rows[:, 512:520].contiguous().view(torch.bfloat16).float()
    vals = (
        _rbln_fp8_values(rows[:, :MLA_NOPE]).view(n, MLA_TILES, 128) * scale[..., None]
    )
    s = _pow2_ceil(
        torch.clamp(vals.abs().amax(-1, keepdim=True) * (1 / FP8_MAX), min=1e-4)
    )
    out = torch.empty(n, DS_MLA_ROW, dtype=torch.uint8)
    out[:, :MLA_NOPE] = _e4m3fn(vals / s).reshape(n, MLA_NOPE)
    out[:, 512:528] = s.reshape(n, MLA_TILES).contiguous().view(torch.uint8)
    out[:, 528:] = rows[:, 640:]
    return out


def _gpu_indexer_split(block: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    kb = block.view(torch.uint8).reshape(
        -1, GPU_INDEXER_KERNEL_BLOCK * (INDEXER_DIM + 4)
    )
    keys = kb[:, : GPU_INDEXER_KERNEL_BLOCK * INDEXER_DIM].reshape(-1, INDEXER_DIM)
    scales = (
        kb[:, GPU_INDEXER_KERNEL_BLOCK * INDEXER_DIM :]
        .contiguous()
        .view(torch.float32)
        .reshape(-1)
    )
    return keys, scales


def gpu_indexer_to_rbln(block: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One GPU indexer page of whole kernel blocks -> CR13 (key page, scale page)."""
    keys, scales = _gpu_indexer_split(block)
    return _to_rbln_fp8(keys), scales.to(torch.bfloat16)


def rbln_indexer_to_gpu(key: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """GPU-side store: per-token scale = pow2ceil(max(amax, 1e-4) / 448)."""
    vals = (
        _rbln_fp8_values(key.view(torch.uint8).reshape(-1, INDEXER_DIM))
        * scale.reshape(-1, 1).float()
    )
    s = _pow2_ceil(torch.clamp(vals.abs().amax(-1, keepdim=True), min=1e-4) / FP8_MAX)
    q = _e4m3fn(vals / s).reshape(-1, GPU_INDEXER_KERNEL_BLOCK * INDEXER_DIM)
    s = s.reshape(-1, GPU_INDEXER_KERNEL_BLOCK).contiguous().view(torch.uint8)
    return torch.cat([q, s], 1).reshape(-1)


def geom_of_page(page: torch.Tensor) -> BlockGeom:
    """Geometry of one CR13 page view: [2, H, 1, N, D] or [2, H, N, D]."""
    if page.shape[0] != 2:
        raise ValueError(f"page {tuple(page.shape)} has no leading K/V axis")
    return BlockGeom(page.shape[1], page.shape[-2], page.shape[-1])


def convert_page_inplace(page: torch.Tensor, fn) -> None:
    if not page.is_contiguous():
        raise ValueError(
            f"page {tuple(page.shape)} stride {page.stride()} is not contiguous"
        )
    flat = page.view(-1)
    flat.copy_(fn(flat.clone(), geom_of_page(page)).reshape(-1))


KDA_DIM = 128


def state_to_gpu(page: torch.Tensor, heads: int) -> torch.Tensor:
    """CR13 state page (dlfloat16 S[k, v], blocked by Dv) -> upstream fp32 [H, v, k]."""
    bits = page.reshape(-1).view(torch.int16).view(heads, KDA_DIM, KDA_DIM)
    return (
        kda.dlf16_to_float(kda.from_cache_layout(bits)).transpose(-1, -2).contiguous()
    )


def state_to_rbln(state: torch.Tensor) -> torch.Tensor:
    bits = kda.to_cache_layout(kda.float_to_dlf16(state.transpose(-1, -2).contiguous()))
    return bits.contiguous().view(torch.uint8).reshape(-1)


def latent_to_gpu_bf16(rows: torch.Tensor) -> torch.Tensor:
    return _rbln_fp8_values(rows.view(torch.uint8)).to(torch.bfloat16)


def rbln_e4m3_codes(x: torch.Tensor) -> torch.Tensor:
    """Values -> CR13 fp8 codes by the CR13 store rule, vectorized."""
    x = x.float()
    sign = torch.signbit(x).to(torch.int64) << 7
    m = x.abs()
    e = torch.floor(torch.log2(m.clamp(min=2.0**-7))).clamp(-7, 8)
    f = torch.floor((m / torch.exp2(e) - 1) * 8 + 0.5)
    carry = f >= 8
    e, f = torch.where(carry, e + 1, e), torch.where(carry, torch.zeros_like(f), f)
    code = sign | ((e.to(torch.int64) + 7) << 3) | f.to(torch.int64)
    code = torch.where(m < 2.0**-7, sign, code)
    code = torch.where(m >= 448, sign | 0x7E, code)
    return torch.where(x.isnan(), torch.full_like(code, 0x7F), code).to(torch.uint8)


def latent_bf16_to_rbln(rows: torch.Tensor) -> torch.Tensor:
    shape = rows.shape
    return _interleave_halves(
        rbln_e4m3_codes(rows).reshape(*shape[:-1], -1, 128)
    ).reshape(shape)


def indexer_to_gpu(
    key: torch.Tensor, scale: torch.Tensor, storage: int
) -> torch.Tensor:
    """CR13 (key [P, 128] fp8, scale [P] fp16) -> upstream sub-pages of `storage` pools,
    each [storage x 128 e4m3fn][storage x fp32 scale], with
    scale = pow2ceil(max(amax, 1e-4) / 448)."""
    vals = (
        _rbln_fp8_values(key.view(torch.uint8).reshape(-1, INDEXER_DIM))
        * scale.reshape(-1, 1).float()
    )
    s = _pow2_ceil(torch.clamp(vals.abs().amax(-1, keepdim=True), min=1e-4) / FP8_MAX)
    q = _e4m3fn(vals / s).reshape(-1, storage * INDEXER_DIM)
    return torch.cat([q, s.reshape(-1, storage).contiguous().view(torch.uint8)], 1)


def indexer_to_rbln(
    pages: torch.Tensor, storage: int
) -> tuple[torch.Tensor, torch.Tensor]:
    kb = pages.view(torch.uint8).reshape(-1, storage * (INDEXER_DIM + 4))
    keys = kb[:, : storage * INDEXER_DIM].reshape(-1, INDEXER_DIM)
    scales = kb[:, storage * INDEXER_DIM :].contiguous().view(torch.float32).reshape(-1)
    return _to_rbln_fp8(keys), scales.to(torch.float16)
