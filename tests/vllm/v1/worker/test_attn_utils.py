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

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from tests.vllm.v1.worker.utils import (
    BLOCK_SIZE,
    make_kv_cache_config,
    make_runner_config,
)


class TestGatedDeltaNetOnTheAttentionPool:
    """GatedDeltaNet states on the pool of a full-attention cache, with their
    conv rings beside them, as `init_kv_cache` lays them out."""

    @staticmethod
    def _init(
        groups, block_size=BLOCK_SIZE, rings=(), padded=False, kernel_block_size=None
    ):
        """Allocate `groups` (layer names a group, a full-attention group first,
        GatedDeltaNet groups after) with a conv ring a name in `rings`."""
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform

        from vllm_rbln.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            RBLNGDNBlockAuxCache,
        )
        from vllm_rbln.v1.attention.backends.flash_attention import (
            RBLNFlashAttentionBackend,
        )
        from vllm_rbln.v1.attention.backends.gdn_attn import RBLNGDNAttentionBackend
        from vllm_rbln.v1.worker.attn_utils import init_kv_cache

        config = make_runner_config()
        num_kv_heads = config.model_config.get_num_kv_heads(config.parallel_config)
        head_size = config.model_config.get_head_size()
        dtype = config.model_config.dtype
        full = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        )
        # A padded state declares its block as the attention page, in a block
        # of the whole context, as the Qwen3.5 state does.
        state = MambaSpec(
            shapes=((2, num_kv_heads, 1, block_size, head_size),),
            dtypes=(dtype,),
            block_size=config.model_config.max_model_len if padded else block_size,
            page_size_padded=full.page_size_bytes if padded else None,
        )
        assert state.page_size_bytes == full.page_size_bytes
        specs = [full] + [state] * (len(groups) - 1)
        kv_cache_config = make_kv_cache_config(groups=groups, specs=specs)
        context = config.compilation_config.static_forward_context
        with set_current_vllm_config(config):
            for group in groups:
                for name in group:
                    context[name] = SimpleNamespace(bind_kv_cache=lambda cache: None)
            for owner, ring in rings:
                RBLNGDNBlockAuxCache(ring, owner, (3, 8), torch.float32)
        attn_groups = [
            [
                SimpleNamespace(
                    kv_cache_spec=spec,
                    backend=RBLNFlashAttentionBackend
                    if gid == 0
                    else RBLNGDNAttentionBackend,
                    kv_cache_group_id=gid,
                    layer_names=kv_cache_config.kv_cache_groups[gid].layer_names,
                )
            ]
            for gid, spec in enumerate(specs)
        ]
        with set_current_vllm_config(config):
            kv = init_kv_cache(
                config,
                kv_cache_config,
                attn_groups,
                [kernel_block_size or block_size] + [block_size] * (len(groups) - 1),
                torch.device(current_platform.device_type),
                {},
            )
        return kv, kv_cache_config, state

    @pytest.mark.parametrize("block_size", [256, 384, 1024])
    def test_a_padded_state_keeps_the_shared_kv_view(self, block_size):
        kv, kv_cache_config, state = self._init(
            [("layer.0",), ("layer.1",)], block_size=block_size, padded=True
        )

        caches = dict(zip(kv.names, kv.caches, strict=True))
        view = caches["layer.1"]
        assert tuple(view.shape) == (kv_cache_config.num_blocks, *state.shapes[0])
        assert view.data_ptr() == caches["layer.0"].data_ptr()
        assert view.stride(0) * view.element_size() == state.page_size_bytes

    def test_owners_on_distinct_extents_do_not_share(self):
        # Two states in one group hold a block each at once, so each owner's
        # ring needs its own rows.
        kv, _, _ = self._init(
            [("full.0",), ("gdn.1", "gdn.2")],
            rings=[("gdn.1", "gdn.1.conv"), ("gdn.2", "gdn.2.conv")],
        )

        caches = dict(zip(kv.names, kv.caches, strict=True))
        assert caches["gdn.1.conv"] is not caches["gdn.2.conv"]

    def test_owners_viewing_one_extent_differently_do_not_share(self):
        # The attention layer views the extent in kernel blocks, the state in
        # cache blocks.
        kv, _, _ = self._init(
            [("full.0",), ("gdn.1",)],
            rings=[("full.0", "full.0.conv"), ("gdn.1", "gdn.1.conv")],
            kernel_block_size=BLOCK_SIZE // 2,
        )

        caches = dict(zip(kv.names, kv.caches, strict=True))
        assert caches["full.0.conv"] is not caches["gdn.1.conv"]

    def test_caches_follow_the_decoder_order(self):
        gdn = "model.layers.0.linear_attn"
        ring = "model.layers.0.linear_attn.conv_ring"
        attn = "model.layers.1.self_attn.attn"
        # The attention group comes first; the decoder runs it second.
        kv, _, _ = self._init([(attn,), (gdn,)], rings=[(gdn, ring)])

        assert kv.names == [gdn, ring, attn]
        assert kv.positions == {gdn: 0, ring: 1, attn: 2}


def test_a_layer_reading_another_s_kv_views_its_cache(monkeypatch):
    # Gemma4 MTP's draft attends over the target's cache and owns none.
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    import vllm_rbln.v1.worker.attn_utils as attn_utils
    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionBackend,
    )

    config = make_runner_config()
    shape = dict(
        num_kv_heads=config.model_config.get_num_kv_heads(config.parallel_config),
        head_size=config.model_config.get_head_size(),
    )
    full = FullAttentionSpec(
        block_size=BLOCK_SIZE, dtype=config.model_config.dtype, **shape
    )
    kv_cache_config = make_kv_cache_config(groups=[("full.0",)], specs=[full])
    context = config.compilation_config.static_forward_context
    for name in ("full.0", "draft.0"):
        context[name] = SimpleNamespace(bind_kv_cache=lambda cache: None)
    monkeypatch.setattr(
        attn_utils, "get_shared_kv_cache_layers", lambda _: {"draft.0": "full.0"}
    )
    # Upstream's init_attn_backend puts the reader in its target's group.
    groups = [
        [
            SimpleNamespace(
                kv_cache_spec=full,
                backend=RBLNFlashAttentionBackend,
                kv_cache_group_id=0,
                layer_names=["full.0", "draft.0"],
            )
        ]
    ]

    with set_current_vllm_config(config):
        kv = attn_utils.init_kv_cache(
            config,
            kv_cache_config,
            groups,
            [BLOCK_SIZE],
            torch.device(current_platform.device_type),
            {},
        )

    caches = dict(zip(kv.names, kv.caches, strict=True))
    assert caches["draft.0"] is caches["full.0"]
    assert kv.block_axes["draft.0"] == kv.block_axes["full.0"]


def test_a_backend_stride_order_permutes_the_allocation_not_the_view(monkeypatch):
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionBackend,
    )
    from vllm_rbln.v1.worker.attn_utils import init_kv_cache

    config = make_runner_config()
    full = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=config.model_config.get_num_kv_heads(config.parallel_config),
        head_size=config.model_config.get_head_size(),
        dtype=config.model_config.dtype,
    )
    kv_cache_config = make_kv_cache_config(groups=[("full.0",)], specs=[full])
    config.compilation_config.static_forward_context["full.0"] = SimpleNamespace(
        bind_kv_cache=lambda cache: None
    )
    groups = [
        [
            SimpleNamespace(
                kv_cache_spec=full,
                backend=RBLNFlashAttentionBackend,
                kv_cache_group_id=0,
                layer_names=["full.0"],
            )
        ]
    ]

    def allocate():
        with set_current_vllm_config(config):
            kv = init_kv_cache(
                config,
                kv_cache_config,
                groups,
                [BLOCK_SIZE],
                torch.device(current_platform.device_type),
                {},
            )
        return kv.caches[0], kv.block_axes["full.0"]

    semantic, semantic_axis = allocate()
    order = (1, 0, *range(2, semantic.dim()))
    monkeypatch.setattr(
        RBLNFlashAttentionBackend,
        "get_kv_cache_stride_order",
        staticmethod(lambda *args, **kwargs: order),
        raising=False,
    )

    cache, block_axis = allocate()

    assert cache.shape == semantic.shape and block_axis == semantic_axis
    assert not cache.is_contiguous()
    assert cache.permute(*order).is_contiguous()
