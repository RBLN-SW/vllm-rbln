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

import itertools
from types import SimpleNamespace

import pytest
import torch

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl import gpu_format
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl.gpu_format import (
    glm5,
    kv_format,
    minimax_m3,
    staging,
)


def _vllm_config(kv_role, **extra):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role=kv_role,
            get_from_extra_config=lambda key, default: extra.get(key, default),
        )
    )


class _Base:
    pass


def test_worker_class_is_the_base_without_a_gpu_kv_format():
    assert gpu_format.worker_class(_Base, _vllm_config("kv_consumer")) is _Base


@pytest.mark.parametrize(
    "kv_format_name,kv_role,mixin",
    [
        ("glm5", "kv_producer", glm5.Glm5GpuProducer),
        ("glm5", "kv_consumer", glm5.Glm5GpuConsumer),
        ("glm5", "kv_both", glm5.Glm5GpuConsumer),
        ("minimax_m3", "kv_producer", minimax_m3.MinimaxM3GpuProducer),
        ("minimax_m3", "kv_both", minimax_m3.MinimaxM3GpuConsumer),
    ],
)
def test_worker_class_puts_the_role_mixin_ahead_of_the_base(
    kv_format_name, kv_role, mixin
):
    config = _vllm_config(kv_role, gpu_kv_format=kv_format_name)
    mro = gpu_format.worker_class(_Base, config).__mro__
    assert mro.index(mixin) < mro.index(_Base)


def test_worker_class_refuses_an_unknown_gpu_kv_format():
    with pytest.raises(ValueError, match="gpu_kv_format"):
        gpu_format.worker_class(_Base, _vllm_config("kv_consumer", gpu_kv_format="x"))


GEOMS = [(1, 16, 64), (8, 1024, 128), (4, 2048, 128), (3, 5, 16)]


@pytest.mark.parametrize("h,n,d", [g for g in GEOMS if g[0] * g[1] <= 64])
def test_lbhnc_page_puts_k_and_v_of_a_token_side_by_side(h, n, d):
    k = torch.randn(h, n, d).to(torch.bfloat16)
    v = torch.randn(h, n, d).to(torch.bfloat16)
    want = torch.empty(h, n, 2 * d, dtype=k.dtype)
    for i, j in itertools.product(range(h), range(n)):
        want[i, j, :d] = k[i, j]
        want[i, j, d:] = v[i, j]
    page = torch.stack([k, v]).unsqueeze(2)
    got = kv_format.pack_kv_lbhnc(page.reshape(-1), kv_format.BlockGeom(h, n, d))
    assert torch.equal(
        got.reshape(-1).view(torch.int16), want.reshape(-1).view(torch.int16)
    )


@pytest.mark.parametrize("h,n,d", GEOMS)
def test_bf16_page_round_trips_in_place_and_leaves_other_blocks(h, n, d):
    pages = torch.randn(3, 2, h, 1, n, d).to(torch.bfloat16)
    want = pages.clone()
    for b in (0, 2):
        kv_format.convert_page_inplace(pages[b], kv_format.pack_kv_lbhnc)
    assert not torch.equal(pages[0].view(torch.int16), want[0].view(torch.int16))
    assert torch.equal(pages[1].view(torch.int16), want[1].view(torch.int16))
    for b in (0, 2):
        kv_format.convert_page_inplace(pages[b], kv_format.permute_kv_split)
    assert torch.equal(pages.view(torch.int16), want.view(torch.int16))


def test_fp8_page_round_trips_through_the_gpu_encoding():
    geom = kv_format.BlockGeom(4, 32, 128)
    # CR13 codes whose values e4m3fn holds exactly: exponent field 0 is a
    # binade e4m3fn has no code for below 2^-6.
    codes = torch.randint(0x08, 0x77, (geom.elems,), dtype=torch.uint8)
    codes |= torch.randint(0, 2, (geom.elems,), dtype=torch.uint8) << 7
    gpu = kv_format.rbln_fp8_to_gpu(codes, geom)
    assert torch.equal(kv_format.gpu_fp8_to_rbln(gpu, geom).reshape(-1), codes)


def test_non_contiguous_page_is_refused():
    kv_first = torch.zeros(2, 4, 2, 1, 16, 8, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="not contiguous"):
        kv_format.convert_page_inplace(
            kv_first.select(1, 0), kv_format.permute_kv_split
        )


def test_cr13_fp8_keeps_normal_codes_and_remaps_exponent_zero():
    for b in range(256):
        e, f = (b >> 3) & 0xF, b & 7
        if e >= 1 and not (e == 15 and f == 7):
            assert kv_format.E4M3FN_TO_RBLN[b] == b
            assert kv_format.RBLN_TO_E4M3FN[b] == b
    assert kv_format.E4M3FN_TO_RBLN[3] == 0
    assert kv_format.E4M3FN_TO_RBLN[0x80] == 0x80


def _gpu_ds_mla_rows(n: int) -> torch.Tensor:
    vals = torch.randn(n, 4, 128) * torch.logspace(-2, 1, 4)[None, :, None]
    amax = vals.abs().amax(-1, keepdim=True)
    s = torch.exp2(torch.ceil(torch.log2(torch.clamp(amax / 448, min=1e-4))))
    q = (vals / s).to(torch.float8_e4m3fn).view(torch.uint8)
    q = torch.where((q & 0x78) == 0, q | 0x08, q)
    rows = torch.empty(n, 656, dtype=torch.uint8)
    rows[:, :512] = q.reshape(n, 512)
    rows[:, 512:528] = s.reshape(n, 4).contiguous().view(torch.uint8)
    rows[:, 528:] = torch.randn(n, 64).to(torch.bfloat16).view(torch.uint8)
    return rows


def test_ds_mla_row_maps_to_the_cr13_row_byte_by_byte():
    rows = _gpu_ds_mla_rows(3)
    out = kv_format.ds_mla_to_rbln(rows.reshape(-1))
    assert out.shape == (3, 768)
    for t, tile, j in itertools.product(range(3), range(4), range(128)):
        half, k = divmod(j, 64)
        pos = tile * 128 + (k // 8) * 16 + half * 8 + k % 8
        code = int(rows[t, tile * 128 + j])
        assert int(out[t, pos]) == int(kv_format.E4M3FN_TO_RBLN[code])
    for t in range(3):
        scales = rows[t, 512:528].view(torch.float32)
        assert torch.equal(out[t, 512:520].view(torch.bfloat16).float(), scales)
        assert not out[t, 520:640].any()
        assert torch.equal(out[t, 640:], rows[t, 528:])


def test_ds_mla_values_survive_both_directions():
    def values(rows, scale_bytes, scale_dtype):
        scales = rows[:, 512 : 512 + scale_bytes].contiguous().view(scale_dtype)
        return scales.float()[..., None]

    rows = _gpu_ds_mla_rows(256)
    gpu_vals = rows[:, :512].view(torch.float8_e4m3fn).float().view(-1, 4, 128)
    gpu_vals = gpu_vals * values(rows, 16, torch.float32)
    cr13 = kv_format.ds_mla_to_rbln(rows)
    cr13_vals = kv_format._rbln_fp8_values(cr13[:, :512]).view(-1, 4, 128)
    assert torch.equal(cr13_vals * values(cr13, 8, torch.bfloat16), gpu_vals)
    back = kv_format.rbln_to_ds_mla(cr13)
    back_vals = back[:, :512].view(torch.float8_e4m3fn).float().view(-1, 4, 128)
    assert torch.equal(back_vals * values(back, 16, torch.float32), gpu_vals)
    assert torch.equal(back[:, 528:], rows[:, 528:])


def test_gpu_indexer_page_splits_into_key_and_scale_pages():
    tokens = 256
    keys = torch.randint(0x08, 0x77, (tokens, 128), dtype=torch.uint8)
    keys |= torch.randint(0, 2, (tokens, 128), dtype=torch.uint8) << 7
    scales = torch.exp2(torch.randint(-12, -2, (tokens,)).float())
    page = torch.empty(tokens // 64, 64 * 132, dtype=torch.uint8)
    page[:, : 64 * 128] = keys.reshape(tokens // 64, -1)
    page[:, 64 * 128 :] = scales.view(torch.uint8).reshape(tokens // 64, -1)
    key, scale = kv_format.gpu_indexer_to_rbln(page.reshape(-1))
    want = kv_format._interleave_halves(kv_format.E4M3FN_TO_RBLN[keys.long()])
    assert torch.equal(key, want)
    assert scale.dtype == torch.bfloat16 and torch.equal(scale.float(), scales)
    back_keys, back_scales = kv_format._gpu_indexer_split(
        kv_format.rbln_indexer_to_gpu(key, scale)
    )
    values = keys.view(torch.float8_e4m3fn).float() * scales[:, None]
    back = back_keys.view(torch.float8_e4m3fn).float() * back_scales[:, None]
    assert torch.equal(back, values)


def test_glm5_state_page_round_trips_through_fp32():
    heads = 4
    state = torch.randn(heads, kv_format.KDA_DIM, kv_format.KDA_DIM)
    page = kv_format.state_to_rbln(state)
    assert page.numel() == heads * kv_format.KDA_DIM * kv_format.KDA_DIM * 2
    fp32 = kv_format.state_to_gpu(page, heads)
    assert torch.equal(kv_format.state_to_rbln(fp32), page)


def test_glm5_latent_page_round_trips_through_bf16():
    codes = torch.randint(0x08, 0x77, (64, 512), dtype=torch.uint8)
    codes |= torch.randint(0, 2, (64, 512), dtype=torch.uint8) << 7
    rows = kv_format.latent_to_gpu_bf16(codes)
    assert rows.dtype == torch.bfloat16
    assert torch.equal(kv_format.latent_bf16_to_rbln(rows), codes)


def test_glm5_indexer_sub_page_carries_keys_then_scales():
    pools = 64
    key = torch.randint(0x08, 0x77, (4 * pools, 128), dtype=torch.uint8)
    scale = torch.exp2(torch.randint(-8, -2, (4 * pools,)).float()).to(torch.float16)
    gpu = kv_format.indexer_to_gpu(key, scale.float(), pools)
    assert gpu.shape == (4, pools * 132)
    back_key, back_scale = kv_format.indexer_to_rbln(gpu, pools)
    want = kv_format._rbln_fp8_values(key) * scale.float()[:, None]
    assert torch.equal(
        kv_format._rbln_fp8_values(back_key) * back_scale.float()[:, None], want
    )


def test_signed_reencode_matches_the_table_on_every_code():
    codes = torch.arange(256, dtype=torch.uint8)
    as_a_graph_reads_them = codes.view(torch.int8).float()
    got = staging.signed_fp8_reencode(as_a_graph_reads_them).to(torch.int8)
    assert torch.equal(got.view(torch.uint8), kv_format.E4M3FN_TO_RBLN[codes.long()])


def test_glm5_conv_runs_follow_the_rank_band_of_each_kind():
    # 3 kinds of 4 channels on 2 ranks: this rank's slab is channels 0..11,
    # the GPU page is [kind 0: rank 0, rank 1][kind 1: ...][kind 2: ...].
    page = {}
    for kind in range(3):
        for rank in range(2):
            for c in range(4):
                page[(kind, rank, c)] = (kind * 8 + rank * 4 + c) * 6
    for lo, hi in ((0, 6), (6, 12), (3, 9)):
        runs = glm5.conv_runs(lo, hi, 4, 2, 1, 6)
        assert sum(run for _, _, run in runs) == (hi - lo) * 6
        covered = []
        for local, remote, run in runs:
            assert local == (len(covered)) * 6
            for i in range(run // 6):
                c = lo + len(covered)
                assert remote + i * 6 == page[(c // 4, 1, c % 4)]
                covered.append(c)
        assert covered == list(range(lo, hi))
