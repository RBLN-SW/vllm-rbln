# Copyright 2026 Rebellions Inc. All rights reserved.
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

import re
import types
from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

import vllm_rbln.v1.attention.kv_cache_bindings as kv_cache_bindings
from vllm_rbln.v1.attention.kv_cache_bindings import (
    KVCacheViewInfo,
    _storage_key,
    attach_kv_cache_bindings,
    build_kv_cache_base_bindings,
    build_kv_cache_forward_context_kwargs,
    kv_cache_dynamic_axis,
    kv_view_layouts_from_programs,
    materialize_kv_cache_view,
    sub_block_copy_pairs,
    validate_shared_attention_kv_cache_contiguity,
)

# A compiled graph takes every KV cache as an input, so layers sharing one
# storage collapse to a single base plus a per-layer view recipe. These pin that
# storage-identity / dedup / reconstruction pipeline.


def _layer(i: int) -> str:
    return f"model.layers.{i}.self_attn"


class TestKvCacheDynamicAxis:
    """The dynamic axis is read off the backend's shape, not assumed."""

    @staticmethod
    def _spec():
        return SimpleNamespace(num_kv_heads=8, head_size=128)

    def test_paged_layout_grows_along_dim_0(self):
        backend = SimpleNamespace(
            get_kv_cache_shape=lambda n, bs, h, hd, cache_dtype_str: (
                n,
                2,
                h,
                1,
                bs,
                hd,
            )
        )
        assert (
            kv_cache_dynamic_axis(backend, 4, 1024, self._spec(), "auto", range(6)) == 0
        )

    def test_mla_layout_grows_along_dim_0(self):
        backend = SimpleNamespace(
            get_kv_cache_shape=lambda n, bs, h, hd, cache_dtype_str: (n, bs, hd)
        )
        assert (
            kv_cache_dynamic_axis(backend, 4, 1024, self._spec(), "auto", range(3)) == 0
        )

    def test_the_stride_order_moves_the_axis(self):
        backend = SimpleNamespace(
            get_kv_cache_shape=lambda n, bs, h, hd, cache_dtype_str: (
                2,
                n,
                h,
                1,
                bs,
                hd,
            )
        )
        # Stored as [h, 2, n, ...]: num_blocks lands on dim 2.
        assert (
            kv_cache_dynamic_axis(
                backend, 4, 1024, self._spec(), "auto", (2, 0, 1, 3, 4, 5)
            )
            == 2
        )

    def test_a_shape_without_a_num_blocks_dim_is_refused(self):
        backend = SimpleNamespace(
            get_kv_cache_shape=lambda n, bs, h, hd, cache_dtype_str: (2, h, bs, hd)
        )
        with pytest.raises(ValueError, match="exactly one dim"):
            kv_cache_dynamic_axis(backend, 4, 1024, self._spec(), "auto", range(4))


class TestStorageKey:
    def test_views_of_same_base_share_key(self):
        # Views over one allocation must hash equal, so dedup collapses them.
        base = torch.zeros(4, 8)
        assert _storage_key(base[0]) == _storage_key(base[1]) == _storage_key(base)

    def test_independent_tensors_have_distinct_keys(self):
        # Separately allocated tensors are never merged into one base.
        assert _storage_key(torch.zeros(4)) != _storage_key(torch.zeros(4))

    def test_meta_tensors_keyed_by_identity_not_data_ptr(self):
        # Meta tensors all report data_ptr()==0, so the meta path keys on storage
        # identity instead.
        a = torch.empty(4, 8, device="meta")
        b = torch.empty(4, 8, device="meta")
        assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr() == 0
        assert _storage_key(a) != _storage_key(b)  # distinct via identity
        assert _storage_key(a[0]) == _storage_key(a[1])  # views still share


class TestBuildKvCacheBaseBindings:
    def test_one_cache_behind_two_layers_is_deduplicated(self):
        # What cross-layer KV sharing produces: one layer is handed another's
        # tensor. A single base, both view infos pointing at index 0.
        shared = torch.zeros(4, 8)
        bases = {_layer(0): shared, _layer(1): shared}
        infos = {_layer(0): KVCacheViewInfo(), _layer(1): KVCacheViewInfo()}
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, {_layer(0)}, layer_names=list(infos)
        )
        assert len(base_tensors) == 1
        assert [vi.base_index for vi in view_infos] == [0, 0]

    def test_distinct_windows_of_one_pool_each_get_a_base(self):
        # Every layer is a slice of the one KV pool, so sharing storage no
        # longer means sharing a cache. Collapsing these would hand both
        # layers the first slice's bytes, since nothing sets `select_index`.
        pool = torch.zeros(2, 4, 8)
        bases = {_layer(0): pool[0], _layer(1): pool[1]}
        infos = {_layer(0): KVCacheViewInfo(), _layer(1): KVCacheViewInfo()}
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, bases, layer_names=list(infos)
        )
        assert len(base_tensors) == 2
        assert [vi.base_index for vi in view_infos] == [0, 1]

    def test_distinct_storage_gets_incrementing_indices(self):
        # Independent buffers each become their own base, indexed in order.
        bases = {_layer(0): torch.zeros(4, 8), _layer(1): torch.zeros(4, 8)}
        infos = {_layer(0): KVCacheViewInfo(), _layer(1): KVCacheViewInfo()}
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, bases, layer_names=list(infos)
        )
        assert len(base_tensors) == 2
        assert [vi.base_index for vi in view_infos] == [0, 1]

    def test_view_info_fields_preserved_except_base_index(self):
        # Only base_index is filled in; the caller's reconstruction recipe
        # (dtype/shape/permute/select) is left intact.
        info = KVCacheViewInfo(view_shape=(4, 8), permute_order=(1, 0), select_index=2)
        _, view_infos = build_kv_cache_base_bindings(
            {_layer(0): torch.zeros(4, 8)},
            {_layer(0): info},
            {_layer(0)},
            layer_names=[_layer(0)],
        )
        got = view_infos[0]
        assert got.base_index == 0
        assert got.view_shape == (4, 8)
        assert got.permute_order == (1, 0)
        assert got.select_index == 2

    def test_dynamic_scale_is_taken_after_the_dtype_view(self):
        # materialize reads the extent after .view(view_dtype); a uint8 base
        # viewed as bf16 halves its trailing dim, so the scale must be taken
        # from the viewed shape or the view comes out twice too small.
        base = torch.zeros(4, 16, dtype=torch.uint8)
        info = KVCacheViewInfo(
            view_shape=(4, 8), view_dtype=torch.bfloat16, dynamic_axis=1
        )
        _, view_infos = build_kv_cache_base_bindings(
            {_layer(0): base}, {_layer(0): info}, {_layer(0)}, layer_names=[_layer(0)]
        )
        assert view_infos[0].dynamic_scale == (1, 1)
        assert materialize_kv_cache_view([base], view_infos[0]).shape == (4, 8)

    def test_a_view_to_the_bases_own_dtype_is_dropped(self):
        base = torch.zeros(4, 16, dtype=torch.uint8)
        infos = {
            _layer(0): KVCacheViewInfo(view_shape=(4, 16), view_dtype=torch.uint8),
            _layer(1): KVCacheViewInfo(
                view_shape=(4, 16), view_dtype=torch.float8_e4m3fn
            ),
        }
        _, view_infos = build_kv_cache_base_bindings(
            {_layer(0): base, _layer(1): base},
            infos,
            {_layer(0)},
            layer_names=list(infos),
        )
        assert [vi.view_dtype for vi in view_infos] == [None, torch.float8_e4m3fn]

    def test_mixed_shared_and_distinct_storage(self):
        # Two layers on one cache plus an independent third: guards the
        # dedup <-> index interaction the pure cases cannot.
        shared = torch.zeros(4, 8)
        other = torch.zeros(4, 8)
        bases = {_layer(0): shared, _layer(1): shared, _layer(2): other}
        infos = {name: KVCacheViewInfo() for name in bases}
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, {_layer(0), _layer(2)}, layer_names=list(infos)
        )
        assert len(base_tensors) == 2
        assert [vi.base_index for vi in view_infos] == [0, 0, 1]

    def test_processing_order_follows_the_supplied_layer_order(self):
        # The caller supplies the cache order independently of dict insertion.
        b0, b2, b10 = torch.zeros(1), torch.zeros(1), torch.zeros(1)
        bases = {_layer(10): b10, _layer(2): b2, _layer(0): b0}  # scrambled
        infos = {name: KVCacheViewInfo() for name in bases}
        base_tensors, _ = build_kv_cache_base_bindings(
            bases, infos, bases, layer_names=[_layer(0), _layer(2), _layer(10)]
        )
        assert base_tensors[0] is b0
        assert base_tensors[1] is b2
        assert base_tensors[2] is b10

    def test_view_infos_align_with_ordered_layers(self):
        # The forward indexes view_infos by layer position, so each must line up
        # with its layer in layer-index order.
        bases = {_layer(i): torch.zeros(1) for i in (2, 0, 1)}  # scrambled
        infos = {_layer(i): KVCacheViewInfo(select_index=i) for i in (2, 0, 1)}
        _, view_infos = build_kv_cache_base_bindings(
            bases, infos, bases, layer_names=[_layer(0), _layer(1), _layer(2)]
        )
        assert [vi.select_index for vi in view_infos] == [0, 1, 2]

    def test_view_infos_follow_the_supplied_cache_order(self):
        names = [_layer(2), _layer(0), _layer(1)]
        shared = torch.zeros(1)
        bases = {name: shared for name in reversed(names)}
        infos = {name: KVCacheViewInfo(select_index=i) for i, name in enumerate(names)}
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, {names[0]}, layer_names=names
        )
        assert len(base_tensors) == 1 and base_tensors[0] is shared
        assert [vi.select_index for vi in view_infos] == [0, 1, 2]
        assert [vi.base_index for vi in view_infos] == [0, 0, 0]

    @staticmethod
    def _hybrid():
        # One buffer read in two shapes, as sliding and full layers of a hybrid
        # model share one extent: swa [NB, 2, 8, 4], full [NB/2, 2, 2, 32].
        raw = torch.arange(4 * 2 * 8 * 4, dtype=torch.float32)
        swa = raw.view(4, 2, 8, 4)
        full = raw.view(2, 2, 2, 32)
        names = [_layer(0), _layer(1), _layer(2)]
        bases = {names[0]: swa, names[1]: full, names[2]: swa}
        infos = {
            name: KVCacheViewInfo(view_shape=tuple(base.shape))
            for name, base in bases.items()
        }
        return raw, names, bases, infos

    def test_each_shape_of_a_storage_is_its_own_input(self):
        raw, names, bases, infos = self._hybrid()
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, {names[1]}, layer_names=names
        )
        assert [tuple(b.shape) for b in base_tensors] == [(4, 2, 8, 4), (2, 2, 2, 32)]
        assert [vi.base_index for vi in view_infos] == [0, 1, 0]
        for base in base_tensors:
            assert base.data_ptr() == raw.data_ptr()
        for name, vi in zip(names, view_infos):
            got = materialize_kv_cache_view(base_tensors, vi)
            assert got.shape == bases[name].shape
            assert torch.equal(got, bases[name])

    def test_a_storage_read_in_two_dtypes_stays_one_input(self):
        raw = torch.zeros(4, 16, dtype=torch.uint8)
        names = [_layer(0), _layer(1)]
        bases = {names[0]: raw, names[1]: raw.view(torch.bfloat16).view(4, 8)}
        infos = {name: KVCacheViewInfo() for name in names}
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, {names[0]}, layer_names=names
        )
        assert len(base_tensors) == 1 and base_tensors[0] is raw
        assert [vi.base_index for vi in view_infos] == [0, 0]

    def test_views_of_distinct_windows_stay_apart(self):
        pool = torch.zeros(2, 4, 8)
        bases = {_layer(0): pool[0], _layer(1): pool[1]}
        infos = {name: KVCacheViewInfo() for name in bases}
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, (), layer_names=list(infos)
        )
        assert len(base_tensors) == 2
        assert [vi.base_index for vi in view_infos] == [0, 1]

    @pytest.mark.parametrize(
        "names", [[], ["first"], ["first", "first"], ["first", "unknown"]]
    )
    def test_cache_order_must_cover_each_view_once(self, names):
        bases = {name: torch.zeros(1) for name in ("first", "second")}
        infos = {name: KVCacheViewInfo() for name in bases}
        with pytest.raises(AssertionError, match="every cache exactly once"):
            build_kv_cache_base_bindings(bases, infos, bases, layer_names=names)


class TestMaterializeKvCacheView:
    def test_reshape_permute_select_roundtrip(self):
        # Rebuilds the exact per-layer view, aliasing the base so KV writes
        # propagate back to the shared storage.
        flat = torch.arange(2 * 3 * 4, dtype=torch.float32)
        info = KVCacheViewInfo(
            base_index=0,
            view_shape=(2, 3, 4),
            permute_order=(1, 0, 2),
            select_index=1,
        )
        out = materialize_kv_cache_view([flat], info)
        expected = flat.view(2, 3, 4).permute(1, 0, 2).select(0, 1)
        assert torch.equal(out, expected)
        assert _storage_key(out) == _storage_key(flat)  # aliases the base

    def test_dynamic_axis_is_scaled_from_the_base(self):
        # The extent is derived from the base at view time so a dynamic base dim
        # stays symbolic under dynamo; the shape comes out the same.
        base = torch.zeros(2, 4, 8, 1, 16, 4)
        finer = KVCacheViewInfo(
            base_index=0,
            view_shape=(2, 32, 8, 1, 2, 4),
            dynamic_axis=1,
            dynamic_scale=(8, 1),
        )
        out = materialize_kv_cache_view([base], finer)
        assert out.shape == (2, 32, 8, 1, 2, 4)
        assert _storage_key(out) == _storage_key(base)
        coarser = KVCacheViewInfo(
            base_index=0,
            view_shape=(2, 1, 8, 1, 64, 4),
            dynamic_axis=1,
            dynamic_scale=(1, 4),
        )
        assert materialize_kv_cache_view([base], coarser).shape == (2, 1, 8, 1, 64, 4)

    def test_bindings_record_the_view_to_base_scale(self):
        # gpt-oss: layer 0 is windowed (64 kernel blocks per block), layer 1 full.
        # Each view of the one buffer is its own base, so each is 1:1 to it.
        raw = torch.zeros(2 * 4 * 8 * 1 * 8192 * 4, dtype=torch.float16)
        windowed = raw.view(2, 256, 8, 1, 128, 4)
        full = raw.view(2, 4, 8, 1, 8192, 4)
        bases = {_layer(0): windowed, _layer(1): full}
        infos = {
            _layer(0): KVCacheViewInfo(
                view_shape=(2, 256, 8, 1, 128, 4), dynamic_axis=1
            ),
            _layer(1): KVCacheViewInfo(
                view_shape=(2, 4, 8, 1, 8192, 4), dynamic_axis=1
            ),
        }
        base_tensors, view_infos = build_kv_cache_base_bindings(
            bases, infos, {_layer(1)}, layer_names=list(infos)
        )
        assert [tuple(base.shape) for base in base_tensors] == [
            windowed.shape,
            full.shape,
        ]
        assert [vi.dynamic_scale for vi in view_infos] == [(1, 1), (1, 1)]
        for vi in view_infos:
            view = materialize_kv_cache_view(base_tensors, vi)
            assert view.shape == vi.view_shape
            assert _storage_key(view) == _storage_key(raw)

    def test_dtype_view_reinterprets_bytes(self):
        # view_dtype reinterprets the base storage as another same-width dtype
        # (used when the compiled cache dtype differs from the layer's).
        base = torch.zeros(8, dtype=torch.int32)
        out = materialize_kv_cache_view(
            [base], KVCacheViewInfo(base_index=0, view_dtype=torch.float32)
        )
        assert out.dtype == torch.float32
        assert _storage_key(out) == _storage_key(base)

    def test_dtype_then_shape_view_combined(self):
        # Production path: a raw-byte cache reinterpreted as the layer dtype and
        # then reshaped. view_dtype is applied before view_shape.
        base = torch.zeros(16, dtype=torch.int8)  # 16 bytes -> 8 float16
        info = KVCacheViewInfo(
            base_index=0, view_dtype=torch.float16, view_shape=(2, 4)
        )
        out = materialize_kv_cache_view([base], info)
        assert out.dtype == torch.float16
        assert out.shape == (2, 4)
        assert _storage_key(out) == _storage_key(base)

    def test_view_write_propagates_to_base(self):
        # Direct aliasing proof: a write through the reconstructed view lands in
        # the shared base, so KV cache updates are not silently lost to a copy.
        base = torch.zeros(2, 3, 4)
        out = materialize_kv_cache_view(
            [base], KVCacheViewInfo(base_index=0, view_shape=(2, 3, 4), select_index=1)
        )
        out.add_(5.0)
        assert torch.all(base[1] == 5.0)
        assert torch.all(base[0] == 0.0)

    def test_all_none_recipe_returns_base_unchanged(self):
        # With no transforms the base is returned as-is (identity).
        base = torch.zeros(4, 8)
        out = materialize_kv_cache_view([base], KVCacheViewInfo(base_index=0))
        assert out is base


class TestValidateSharedContiguity:
    def test_contiguous_shared_layers_pass(self):
        # Layers sharing one base are fine while their caches are contiguous.
        shared = torch.zeros(2, 4, 8)
        bases = {_layer(0): shared, _layer(1): shared}
        kv = {_layer(0): shared[0].contiguous(), _layer(1): shared[1].contiguous()}
        infos = {_layer(0): KVCacheViewInfo(), _layer(1): KVCacheViewInfo()}
        validate_shared_attention_kv_cache_contiguity(kv, bases, infos)  # no raise

    def test_noncontiguous_shared_layer_raises(self):
        # A non-contiguous cache among storage-sharing layers is rejected, with
        # the offending layer named (RBLN compile requires contiguity).
        shared = torch.zeros(4, 8)
        bases = {_layer(0): shared, _layer(1): shared}
        kv = {_layer(0): shared, _layer(1): shared.t()}  # layer 1 non-contiguous
        infos = {_layer(0): KVCacheViewInfo(), _layer(1): KVCacheViewInfo()}
        with pytest.raises(ValueError, match=re.escape(_layer(1))):
            validate_shared_attention_kv_cache_contiguity(kv, bases, infos)

    def test_single_layer_per_storage_is_skipped(self):
        # One layer per storage -> contiguity not enforced (the check targets
        # aliasing between layers, not lone caches).
        bases = {_layer(0): torch.zeros(4, 8)}
        kv = {_layer(0): torch.zeros(4, 8).t()}  # non-contiguous but alone
        infos = {_layer(0): KVCacheViewInfo()}
        validate_shared_attention_kv_cache_contiguity(kv, bases, infos)  # no raise

    def test_layers_missing_base_or_cache_are_skipped(self):
        # A layer absent from either mapping is ignored, not an error.
        shared = torch.zeros(4, 8)
        bases = {_layer(0): shared}  # layer 1 base missing
        kv = {_layer(0): shared, _layer(1): shared.t()}
        infos = {_layer(0): KVCacheViewInfo(), _layer(1): KVCacheViewInfo()}
        validate_shared_attention_kv_cache_contiguity(kv, bases, infos)  # no raise


class TestAttachKvCacheBindings:
    # attn_metadata is a real object (SimpleNamespace), not a mock.
    def test_uses_bases_and_view_infos_when_both_present(self):
        # Compile/export path: carry the deduplicated view infos, drop the
        # per-layer cache list.
        md = types.SimpleNamespace()
        infos = [KVCacheViewInfo(base_index=0)]
        attach_kv_cache_bindings(
            md,
            kv_caches=[torch.zeros(1)],
            kv_cache_bases=[torch.zeros(1)],
            kv_cache_view_infos=infos,
            kv_cache_positions={_layer(0): 0},
        )
        assert md.kv_caches is None
        assert md.kv_cache_view_infos is infos

    def test_falls_back_to_kv_caches_when_bases_absent(self):
        # Eager/fallback path: no bases -> carry the per-layer caches.
        md = types.SimpleNamespace()
        caches = [torch.zeros(1)]
        attach_kv_cache_bindings(
            md,
            kv_caches=caches,
            kv_cache_bases=None,
            kv_cache_view_infos=None,
            kv_cache_positions={_layer(0): 0},
        )
        assert md.kv_caches is caches
        assert md.kv_cache_view_infos is None

    def test_falls_back_when_view_infos_missing(self):
        # Both bases AND view infos are required for the deduplicated path;
        # having only one falls back.
        md = types.SimpleNamespace()
        caches = [torch.zeros(1)]
        attach_kv_cache_bindings(
            md,
            kv_caches=caches,
            kv_cache_bases=[torch.zeros(1)],
            kv_cache_view_infos=None,
            kv_cache_positions={_layer(0): 0},
        )
        assert md.kv_caches is caches
        assert md.kv_cache_view_infos is None


class TestResolveKvCache:
    @staticmethod
    def _resolve(monkeypatch, metadata, bases=None):
        kwargs = {} if bases is None else {"kv_cache_bases": bases}
        monkeypatch.setattr(
            kv_cache_bindings,
            "get_forward_context",
            lambda: SimpleNamespace(additional_kwargs=kwargs),
        )
        return kv_cache_bindings.resolve_kv_cache(metadata, _layer(1))

    def test_a_layer_reads_its_own_cache(self, monkeypatch):
        caches = [torch.zeros(2), torch.ones(2)]
        md = SimpleNamespace(
            kv_cache_positions={_layer(0): 0, _layer(1): 1},
            kv_caches=caches,
            kv_cache_view_infos=None,
        )
        assert self._resolve(monkeypatch, md) is caches[1]

    def test_a_layer_reads_its_own_view_of_the_bases(self, monkeypatch):
        infos = [
            KVCacheViewInfo(base_index=0, view_shape=(2, 4), select_index=i)
            for i in (0, 1)
        ]
        md = SimpleNamespace(
            kv_cache_positions={_layer(0): 0, _layer(1): 1},
            kv_caches=None,
            kv_cache_view_infos=infos,
        )
        view = self._resolve(monkeypatch, md, (torch.arange(8.0),))
        assert view.tolist() == [4.0, 5.0, 6.0, 7.0]


class TestBuildForwardContextKwargs:
    @pytest.mark.parametrize("bases", [None, []])
    def test_empty_returns_empty_dict(self, bases):
        # No bases -> nothing injected into the forward context.
        assert build_kv_cache_forward_context_kwargs(bases) == {}

    def test_wraps_bases_as_tuple(self):
        # Bases reach the compiled forward as a tuple under 'kv_cache_bases'.
        t0, t1 = torch.zeros(1), torch.zeros(1)
        out = build_kv_cache_forward_context_kwargs([t0, t1])
        assert set(out) == {"kv_cache_bases"}
        value = out["kv_cache_bases"]
        assert isinstance(value, tuple)
        assert value[0] is t0 and value[1] is t1


@pytest.mark.parametrize(
    ("per_block", "num_tokens"),
    [(1, 44), (1, 128), (4, 44), (4, 128), (4, 300), (4, 512)],
)
def test_sub_block_copy_pairs_move_only_the_prefix_rows(per_block, num_tokens):
    # [kernel blocks, kv, heads, 1, rows, head_dim]; manager blocks 1 -> 2.
    kv = torch.arange(4 * per_block * 2 * 2 * 128 * 4, dtype=torch.float32).view(
        4 * per_block, 2, 2, 1, 128, 4
    )
    expected = kv.clone()
    for t in range(num_tokens):
        block, row = divmod(t, 128)
        expected[2 * per_block + block, ..., row, :] = kv[
            per_block + block, ..., row, :
        ]

    for dst, src in sub_block_copy_pairs(kv, 0, 1, 2, num_tokens, per_block):
        dst.copy_(src)

    torch.testing.assert_close(kv, expected)


def test_kv_view_layouts_match_ports_by_view_and_dynamic_dim(monkeypatch):
    monkeypatch.setattr(
        torch.rbln,
        "ViewLayout",
        namedtuple("ViewLayout", "id dtype shape placements"),
        raising=False,
    )
    s = ("symbol", "s0")
    dynamic = SimpleNamespace(shape=(s, 2, 64))

    def port(shape, placement=None):
        return SimpleNamespace(
            dtype=torch.bfloat16, shape=shape, physical_placement=placement
        )

    specs = [port((1,)), port((4, 2, 64), dynamic), port((128, 2, 2))]
    program = SimpleNamespace(
        input_specs=specs, input_view_layout=lambda i: 10 + i if i > 0 else None
    )
    full, window, other = (
        (torch.bfloat16, (9, 2, 64)),
        (torch.bfloat16, (128, 2, 2)),
        (torch.bfloat16, (9, 2, 32)),
    )
    layouts = kv_view_layouts_from_programs([program], {full, window, other})
    assert {view: layout.id for view, layout in layouts.items()} == {
        full: 11,
        window: 12,
    }
