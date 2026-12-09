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

"""The GatedDeltaNet metadata builder describes a step the way the RBLN kernels
read it: the state blocks a request loads and stores come from the group's
block table, and the conv ring is read and stored by the same blocks as the
state."""

from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.v1.kv_cache_interface import MambaSpec

from tests.vllm.v1.attention.utils import build_metadata
from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.v1.attention.backends.gdn_attn import (
    RBLNGDNAttentionMetadataBuilder,
    grouped_qkv_rows,
)

LAYER = "model.layers.1.linear_attn"
MAX_LEN = 8192


def test_grouped_qkv_rows_interleaves_each_key_heads_q_k_and_values():
    # 2 key heads, 2 value heads each, 1-wide heads: [q0 q1 | k0 k1 | v0 v1 v2 v3]
    assert grouped_qkv_rows(2, 2, 1).tolist() == [0, 2, 4, 5, 1, 3, 6, 7]
    # 2-wide heads: each head's rows stay adjacent
    assert grouped_qkv_rows(1, 1, 2).tolist() == [0, 1, 2, 3, 4, 5]
    assert grouped_qkv_rows(2, 1, 2).tolist() == [0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11]


def _builder(
    prefill_chunk_size=(128,),
    block_size: int = MAX_LEN,
    mamba_cache_mode: str = "none",
    *,
    device="cpu",
    num_drafts: int = 0,
):
    vllm_config = make_vllm_config(
        max_model_len=MAX_LEN,
        max_num_batched_tokens=max(prefill_chunk_size),
        max_num_seqs=4,
        additional_config={"prefill_chunk_size": list(prefill_chunk_size)},
    )
    vllm_config.cache_config.mamba_cache_mode = mamba_cache_mode
    if num_drafts:
        vllm_config.speculative_config = SimpleNamespace(
            num_speculative_tokens=num_drafts
        )
    spec = MambaSpec(
        block_size=block_size,
        shapes=((4, 128, 128),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode=mamba_cache_mode,
    )
    # The flash builder it extends reads the config it is built under.
    with set_current_vllm_config(vllm_config):
        return RBLNGDNAttentionMetadataBuilder(
            spec, [LAYER], vllm_config, torch.device(device)
        )


@pytest.fixture
def builder():
    return _builder()


@pytest.fixture
def aligned():
    """Prefix caching: a state a 256-token block ("align")."""
    return _builder(block_size=256, mamba_cache_mode="align")


def _common(
    query_lens: list[int], seq_lens: list[int], block_table: list[list[int]]
) -> SimpleNamespace:
    starts = [0]
    for n in query_lens:
        starts.append(starts[-1] + n)
    return SimpleNamespace(
        num_reqs=len(query_lens),
        num_actual_tokens=starts[-1],
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        block_table_tensor=torch.tensor(block_table, dtype=torch.int32),
    )


def _assert_conv_rows(
    md, blocks, start_positions, query_lens, has_initial_state, store_blocks=None
):
    """kda_conv's per-row operands: the ring is read and stored where the state is."""
    want = {
        "conv_load_blocks": blocks,
        "conv_start_positions": start_positions,
        "conv_query_lens": query_lens,
        "has_initial_state": has_initial_state,
        "conv_store_blocks": blocks if store_blocks is None else store_blocks,
    }
    for name, values in want.items():
        got = getattr(md, name)
        assert got.dtype == torch.int32 and got.tolist() == values, name


class TestBuilder:
    @pytest.mark.use_device
    @pytest.mark.parametrize("is_prefill", [False, True])
    @pytest.mark.parametrize("defer_staging", [False, True])
    @pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
    def test_staging_preserves_values_and_host_state_indices(
        self, monkeypatch, is_prefill, defer_staging, mamba_cache_mode
    ):
        from vllm.platforms import current_platform

        builder = _builder(
            block_size=256 if mamba_cache_mode == "align" else MAX_LEN,
            mamba_cache_mode=mamba_cache_mode,
            device=current_platform.device_type,
        )
        copy_tensor = Mock(wraps=builder._stage)
        monkeypatch.setattr(builder, "_stage", copy_tensor)
        query_len = 2 if is_prefill else 1
        metadata = build_metadata(
            builder,
            _common([query_len], [256 + query_len], [[7, 8]]),
            torch.arange(256, 256 + query_len),
            batch_pad=1 if is_prefill else 4,
            is_prefill=is_prefill,
            num_accepted=None if is_prefill else torch.tensor([1], dtype=torch.int32),
            **({"defer_staging": True} if defer_staging else {}),
        )
        if defer_staging:
            copy_tensor.assert_not_called()
        padding = [] if is_prefill else [0, 0, 0]
        assert metadata.load_blocks.tolist() == [7, *padding]
        store = 8 if mamba_cache_mode == "align" else 7
        assert metadata.store_blocks.tolist() == [store, *padding]
        originals = {
            field.name: value
            for field in fields(metadata)
            if isinstance(value := getattr(metadata, field.name), torch.Tensor)
        }
        expected = {name: tensor.cpu().clone() for name, tensor in originals.items()}

        builder.stage(metadata)
        for name, tensor in originals.items():
            staged = getattr(metadata, name)
            if tensor.dtype == torch.int16:
                assert staged is tensor, name
                assert staged.device.type == "cpu", name
            else:
                assert staged.device.type == current_platform.device_type, name
                if defer_staging:
                    assert staged is not tensor, name
                    tensor.zero_()
            assert torch.equal(staged.cpu(), expected[name]), name

    def test_first_prefill_chunk(self, builder):
        positions = torch.arange(128)
        md = build_metadata(builder, _common([70], [70], [[7]]), positions, 1, True)
        assert (md.num_prefills, md.num_prefill_tokens, md.num_decodes) == (1, 70, 0)
        assert md.is_prefill
        assert md.num_actual_tokens == 70
        assert md.batch_size == 1
        # A fresh request names its block for both, and the kernel reads none.
        assert md.load_blocks.dtype == md.store_blocks.dtype == torch.int16
        assert md.load_blocks.tolist() == md.store_blocks.tolist() == [7]
        _assert_conv_rows(md, [7], [0], [70], [0])
        assert md.valid_mask.shape == (1, 1, 128)
        assert md.valid_mask.sum() == 70 and md.valid_mask[..., :70].all()

    def test_the_valid_mask_spans_the_largest_prefill_chunk(self):
        md = build_metadata(
            _builder([128, 256]), _common([70], [70], [[7]]), torch.arange(128), 1, True
        )
        assert md.valid_mask.shape == (1, 1, 256)
        assert md.valid_mask.sum() == 70 and md.valid_mask[..., :70].all()

    def test_later_prefill_chunk_carries_state(self, builder):
        positions = torch.arange(70, 70 + 58)
        md = build_metadata(builder, _common([58], [128], [[7]]), positions, 1, True)
        assert md.num_prefill_tokens == 58
        assert md.load_blocks.tolist() == [7]
        _assert_conv_rows(md, [7], [70], [58], [1])

    def test_group_shared_staging_shares_only_the_group_independent_rows(self):
        group_shared: dict = {}
        positions = torch.tensor([128, 5])
        builders = [_builder(), _builder()]
        for builder in builders:
            builder.set_group_shared_staging(group_shared)
        mds = [
            build_metadata(
                builder, _common([1, 1], [129, 6], table), positions, 4, False
            )
            for builder, table in zip(builders, ([[7], [3]], [[8], [2]]))
        ]
        for name in (
            "conv_start_positions",
            "conv_query_lens",
            "has_initial_state",
        ):
            assert getattr(mds[0], name) is getattr(mds[1], name), name
        for name in ("conv_load_blocks", "conv_store_blocks"):
            assert getattr(mds[0], name) is not getattr(mds[1], name), name
        _assert_conv_rows(
            mds[0], [7, 3, 0, 0], [128, 5, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]
        )
        _assert_conv_rows(
            mds[1], [8, 2, 0, 0], [128, 5, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0]
        )

    def test_decode_pads_the_batch_onto_the_null_block(self, builder):
        positions = torch.tensor([128, 5])
        md = build_metadata(
            builder, _common([1, 1], [129, 6], [[7], [3]]), positions, 4, False
        )
        assert (md.num_prefills, md.num_decodes, md.num_decode_tokens) == (0, 2, 2)
        assert not md.is_prefill
        assert md.batch_size == 4
        assert md.load_blocks.tolist() == [7, 3, 0, 0]
        assert md.store_blocks.tolist() == [7, 3, 0, 0]
        _assert_conv_rows(md, [7, 3, 0, 0], [128, 5, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0])
        assert md.valid_mask is None

    @pytest.mark.parametrize(("num_drafts", "query_len"), [(0, 2), (2, 1)])
    def test_a_decode_step_of_another_length_is_refused(self, num_drafts, query_len):
        # One token a request, plus the drafts under MTP: the decode kernel
        # takes the first and the verify kernel the second, nothing else.
        positions = torch.arange(128, 128 + query_len)
        common = _common([query_len], [128 + query_len], [[7]])
        with pytest.raises(AssertionError, match=f"takes {1 + num_drafts} tokens"):
            build_metadata(_builder(num_drafts=num_drafts), common, positions, 4, False)

    def test_verify_window_is_padded_at_the_back(self):
        # Two drafts a step. Row 0 carries its token and both drafts (positions
        # 128 .. 130); row 1 only its token (5), padded to the window at the back.
        positions = torch.tensor([128, 129, 130, 5, 6, 7])
        md = build_metadata(
            _builder(num_drafts=2),
            _common([3, 3], [131, 6], [[7], [3]]),
            positions,
            4,
            False,
            back_pad=torch.tensor([0, 2]),
            num_accepted=torch.tensor([2, 0], dtype=torch.int32),
            state_load_pos=torch.tensor([127, 4], dtype=torch.int32),
        )
        assert md.batch_size == 4
        assert md.load_blocks.tolist() == [7, 3, 0, 0]
        assert md.store_blocks.tolist() == [7, 3, 0, 0]
        # The ring takes a row's valid tokens only.
        _assert_conv_rows(md, [7, 3, 0, 0], [128, 5, 0, 0], [3, 1, 0, 0], [1, 1, 0, 0])
        assert md.num_accepted.dtype == torch.int32
        assert md.num_accepted.tolist() == [2, 0, 0, 0]

    @pytest.mark.parametrize(
        ("computed", "query_len", "load", "store"),
        [
            (0, 128, 10, 10),  # fresh: nothing read, written in block 0
            (128, 128, 10, 10),  # ends on the boundary: block 0 updated in place
            (256, 128, 10, 11),  # enters block 1 from block 0's finished state
            (512, 100, 11, 12),  # after a two-block hit: block 1 is only read
        ],
    )
    def test_aligned_prefill_reads_the_computed_block_and_writes_the_last_tokens(
        self, aligned, computed, query_len, load, store
    ):
        positions = torch.arange(computed, computed + 128)
        common = _common([query_len], [computed + query_len], [[10, 11, 12, 13]])
        md = build_metadata(aligned, common, positions, 1, True)
        assert md.load_blocks.tolist() == [load]
        assert md.store_blocks.tolist() == [store]
        _assert_conv_rows(
            md, [load], [computed], [query_len], [int(computed > 0)], [store]
        )

    def test_aligned_decode_enters_a_new_block_from_the_finished_one(self, aligned):
        # Token 255 ends block 0 in place; token 256 starts block 1 from block 0.
        positions = torch.tensor([255, 256])
        common = _common([1, 1], [256, 257], [[10, 11], [20, 21]])
        md = build_metadata(aligned, common, positions, 4, False)
        assert md.load_blocks.tolist() == [10, 20, 0, 0]
        assert md.store_blocks.tolist() == [10, 21, 0, 0]
        _assert_conv_rows(
            md,
            [10, 20, 0, 0],
            [255, 256, 0, 0],
            [1, 1, 0, 0],
            [1, 1, 0, 0],
            [10, 21, 0, 0],
        )

    @pytest.mark.parametrize(("accepted", "first"), [(0, 255), (2, 257)])
    def test_aligned_verify_loads_the_block_the_step_before_stored_to(
        self, accepted, first
    ):
        # Two drafts a step. The step before took tokens 254 .. 256 and stored
        # the state in block 1, which token 256 entered. With both drafts
        # rejected this step starts at 255, back in block 0; with both accepted
        # it starts at 257, in block 1 too.
        aligned = _builder(block_size=256, mamba_cache_mode="align", num_drafts=2)
        md = build_metadata(
            aligned,
            _common([3], [first + 3], [[10, 11]]),
            torch.arange(first, first + 3),
            4,
            False,
            back_pad=torch.tensor([0]),
            num_accepted=torch.tensor([accepted], dtype=torch.int32),
            state_load_pos=torch.tensor([256], dtype=torch.int32),
        )
        assert md.load_blocks.tolist() == [11, 0, 0, 0]
        assert md.store_blocks.tolist() == [11, 0, 0, 0]
        _assert_conv_rows(
            md, [11, 0, 0, 0], [first, 0, 0, 0], [3, 0, 0, 0], [1, 0, 0, 0]
        )
        assert md.num_accepted.tolist() == [accepted, 0, 0, 0]
