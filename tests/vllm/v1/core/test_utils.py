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

# Pure-function helpers in v1/core/utils shared by the RBLN scheduler and runner:
# decode_batch_size, the step phase, and the spec-decode + PP token bookkeeping.
# The decode-batch admission budget classes are exercised in
# test_rbln_scheduler.py, as is is_prefill against real requests.

from types import SimpleNamespace

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec

from tests.vllm.v1.core.utils import full_attention_spec, make_kv_cache_config
from vllm_rbln.v1.core import utils as core_utils
from vllm_rbln.v1.core.utils import (
    decode_batch_size,
    encoder_cache_capacity,
    is_strict_kv_producer,
    mm_prefill_lookahead,
    num_base_tokens,
    resolve_propagated_token_write,
    should_defer_spec_step,
    step_is_prefill,
    sub_block_size_in_use,
)


def _sched_out(num_scheduled_tokens, spec=None, new=(), cached=()):
    """`new` / `cached`: the num_computed_tokens of the new and the cached
    (running or resumed) requests."""
    return SimpleNamespace(
        num_scheduled_tokens=num_scheduled_tokens,
        scheduled_spec_decode_tokens=spec or {},
        scheduled_new_reqs=[SimpleNamespace(num_computed_tokens=n) for n in new],
        scheduled_cached_reqs=SimpleNamespace(num_computed_tokens=list(cached)),
    )


def _phase(num_scheduled_tokens, spec=None, *, producer=False, new=(), cached=()):
    return step_is_prefill(
        _sched_out(num_scheduled_tokens, spec, new, cached),
        strict_kv_producer=producer,
    )


class TestStepIsPrefill:
    # The phase the runner selects its compiled graph with: more than one
    # non-draft token for some request.

    def test_decode_step(self):
        assert _phase({"a": 1, "b": 1}) is False

    def test_prefill_chunk(self):
        assert _phase({"a": 512}) is True

    def test_single_token_step_is_decode(self):
        # Where a chunked prefill's last token and a full remote-KV or
        # prefix-cache match land -- is_prefill() reports decode for each, so
        # this has to as well.
        assert _phase({"a": 1}, cached=[7]) is False
        assert _phase({"a": 1}, new=[7]) is False

    @pytest.mark.parametrize(
        "where", [{"new": [0]}, {"cached": [0]}], ids=["new", "resumed"]
    )
    def test_a_first_chunk_is_prefill_whatever_its_length(self, where):
        # A 1-token prompt, or a first chunk cut to one token, starts a recurrent
        # state from zero, which only the prefill kernels do.
        assert _phase({"a": 1}, **where) is True

    def test_drafts_do_not_inflate_the_phase(self):
        # 1 base + 4 drafts is a decode step; only the base counts.
        assert _phase({"a": 5}, spec={"a": [1, 2, 3, 4]}) is False

    def test_empty_step(self):
        assert _phase({}) is False

    def test_a_mixed_step_reads_prefill(self):
        # Unreachable (the scheduler never mixes) and asserted against there.
        # Pinned because any() picks the safe side: a prefill graph can still
        # take a single-token query, a decode graph cannot take a chunk.
        assert _phase({"a": 1, "b": 512}) is True


class TestStepIsPrefillOnAStrictProducer:
    # A producer compiles no decode graph, so the 1-token cases have to read
    # prefill instead.

    def test_single_token_step_is_prefill(self):
        assert _phase({"a": 1}, producer=True) is True

    @pytest.mark.parametrize("producer", [False, True])
    def test_a_chunk_is_prefill_either_way(self, producer):
        assert _phase({"a": 512}, producer=producer) is True

    def test_drafts_alone_do_not_make_it_prefill(self):
        # The widened threshold counts base tokens, not scheduled ones: a
        # draft-only step stays out of the phase on both sides.
        assert _phase({"a": 4}, spec={"a": [1, 2, 3, 4]}, producer=True) is False

    def test_empty_step(self):
        assert _phase({}, producer=True) is False


class TestIsStrictKvProducer:
    # kv_both is a producer to upstream and decodes here, so the two must not
    # be read through KVTransferConfig.is_kv_producer.

    @pytest.mark.parametrize(
        "kv_role, expected",
        [("kv_producer", True), ("kv_both", False), ("kv_consumer", False)],
    )
    def test_only_the_strict_role_qualifies(self, kv_role, expected):
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="RblnNixlConnector", kv_role=kv_role
            )
        )
        assert is_strict_kv_producer(config) is expected

    def test_a_role_without_a_connector_is_not_one(self):
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector=None, kv_role="kv_producer")
        )
        assert is_strict_kv_producer(config) is False

    def test_no_transfer_config(self):
        assert is_strict_kv_producer(SimpleNamespace(kv_transfer_config=None)) is False


@pytest.mark.parametrize(
    ("max_num_seqs", "pp_size", "expected"),
    [
        (16, 1, 16),  # non-PP: unchanged
        (16, 2, 8),
        (16, 4, 4),
        (2, 2, 1),  # small batch splits down to 1 per stage
        (4, 2, 2),
    ],
)
def test_decode_batch_size_divides_by_pp(max_num_seqs, pp_size, expected):
    assert decode_batch_size(max_num_seqs, pp_size) == expected


def test_decode_batch_size_pp1_is_identity():
    # pp_size == 1 (non-PP) returns max_num_seqs unchanged.
    for n in (1, 2, 8, 37, 256):
        assert decode_batch_size(n, 1) == n


class TestSpecDecodePropagationHelpers:
    # Pure helpers extracted from the scheduler + runner non-last-rank token
    # propagation: num_base_tokens and resolve_propagated_token_write.

    def test_num_base_tokens(self):
        num_sched = {"A": 4, "B": 1}
        drafts = {"A": [1, 2, 3]}  # B carries no drafts this step
        assert num_base_tokens(num_sched, drafts, "A") == 1  # 4 - 3 drafts
        assert num_base_tokens(num_sched, drafts, "B") == 1  # 1 - 0
        assert num_base_tokens(num_sched, drafts, "missing") == 0

    def test_write_normal_decode_writes_newest_token(self):
        # base=1, cursor caught up (== num_computed). Payload is extended
        # backward by num_spec (positions 97..100); write only the newest.
        payload = [10, 11, 12, 13]
        assert resolve_propagated_token_write(
            cursor=100, num_computed_tokens=100, base=1, new_token_ids=payload
        ) == (101, [13])

    def test_write_multi_accept_lag_fills_gap(self):
        # After a verify accepted 3 drafts the cursor lags num_computed by 3;
        # the extended payload lets PP0 fill positions 97..100 by absolute pos.
        payload = [10, 11, 12, 13]
        assert resolve_propagated_token_write(
            cursor=97, num_computed_tokens=100, base=1, new_token_ids=payload
        ) == (101, [10, 11, 12, 13])

    def test_write_nothing_when_cursor_at_tip(self):
        assert (
            resolve_propagated_token_write(
                cursor=101, num_computed_tokens=100, base=1, new_token_ids=[10, 11]
            )
            is None
        )

    def test_write_out_of_window_asserts_broken_invariant(self):
        # A payload too short to cover [cursor, committed_tip) means the
        # token-propagation invariant is broken; assert instead of returning a
        # short slice. committed_tip=101, span=4, payload len=1 -> lo=-3.
        with pytest.raises(AssertionError, match="invariant is broken"):
            resolve_propagated_token_write(
                cursor=97, num_computed_tokens=100, base=1, new_token_ids=[13]
            )


class TestShouldDeferSpecStep:
    # Pure predicate for the spec+PP running-loop deferral.

    def test_disabled_when_spec_off(self):
        # num_spec_tokens == 0: never defers, even for a negative num_new.
        assert should_defer_spec_step(0, [], -3) is False
        assert should_defer_spec_step(0, [], 0) is False

    def test_drafts_held_defers_on_base_le_zero(self):
        # base = num_new - len(drafts). drafts=[1,2,3].
        assert should_defer_spec_step(3, [1, 2, 3], 3) is True  # base 0
        assert should_defer_spec_step(3, [1, 2, 3], 0) is True  # base -3
        assert should_defer_spec_step(3, [1, 2, 3], 4) is False  # base 1

    def test_no_drafts_defers_only_on_negative(self):
        # base == num_new. Only the post-verify overshoot (negative) defers;
        # the mundane == 0 and any positive are left to the caller.
        assert should_defer_spec_step(3, [], -3) is True
        assert should_defer_spec_step(3, [], 0) is False
        assert should_defer_spec_step(3, [], 1) is False


class TestSubBlockSizeInUse:
    """The one place the sub-block configuration is decided: the scheduler's
    manager choice, the worker's copy-stream reserve, and every rule."""

    @pytest.fixture
    def eligible(self, monkeypatch):
        from vllm_rbln.v1.core.rbln_kv_cache_manager import RBLNKVCacheManager

        def _set(value):
            monkeypatch.setattr(
                RBLNKVCacheManager,
                "can_use_sub_block_caching",
                staticmethod(lambda cfg, size: value),
            )

        return _set

    @pytest.fixture(autouse=True)
    def _not_cr13(self, monkeypatch):
        # The runner's own card would otherwise decide the decoupled cases.
        from vllm_rbln import platform

        monkeypatch.setattr(
            platform.rebel, "get_npu_name", lambda *a, **kw: "RBLN-CR03"
        )

    def _call(self, **kw):
        args = dict(
            enable_prefix_caching=True,
            sub_block_cache=True,
            block_size=1024,
            prefill_chunk_sizes=[512],
            kv_cache_config=object(),
            model_config=SimpleNamespace(),
            cache_dtype="auto",
        )
        args.update(kw)
        return sub_block_size_in_use(**args)

    def test_defaults_to_the_prefill_chunk(self, eligible):
        eligible(True)
        assert self._call() == 512

    def test_defaults_to_the_longest_chunk_the_kv_cache_holds(self, cr13):
        # 768 does not divide the 1024 block; 256 and 512 do.
        kv = make_kv_cache_config([full_attention_spec(1024)])
        sizes = [256, 512, 768]
        assert self._call(prefill_chunk_sizes=sizes, kv_cache_config=kv) == 512

    def test_a_default_below_the_longest_chunk_needs_cr13(self):
        kv = make_kv_cache_config([full_attention_spec(1024)])
        sizes = [256, 512, 768]
        assert self._call(prefill_chunk_sizes=sizes, kv_cache_config=kv) is None

    def test_none_without_prefix_caching(self, eligible):
        eligible(True)
        assert self._call(enable_prefix_caching=False) is None

    def test_none_when_the_flag_is_off(self, eligible):
        eligible(True)
        assert self._call(sub_block_cache=False) is None

    def test_none_when_the_config_is_ineligible(self, eligible):
        eligible(False)
        assert self._call() is None

    @pytest.mark.parametrize(
        ("off", "named"),
        [
            ({"sub_block_cache": False}, "enable_sub_block_cache"),
            ({"enable_prefix_caching": False}, "enable_prefix_caching"),
        ],
    )
    def test_a_size_that_something_turns_off_is_rejected(self, eligible, off, named):
        # Without this the size is dropped and the run quietly has no sub-block
        # caching at all.
        eligible(True)
        with pytest.raises(ValueError, match=named):
            self._call(sub_block_size=128, **off)

    @pytest.mark.parametrize(("block_size", "chunk"), [(256, 512), (1024, 256)])
    def test_a_size_above_the_block_or_the_chunk_is_rejected(
        self, eligible, block_size, chunk
    ):
        eligible(True)
        with pytest.raises(ValueError, match="at most block_size"):
            self._call(
                block_size=block_size, prefill_chunk_sizes=[chunk], sub_block_size=512
            )

    def test_a_chunk_longer_than_the_block_keeps_its_sub_blocks(self, cr13):
        # An image of 1120 tokens runs in one chunk over 1024-token blocks.
        kv = make_kv_cache_config([full_attention_spec(1024)])
        sizes = [256, 1120]
        assert self._call(prefill_chunk_sizes=sizes, kv_cache_config=kv) == 256

    def test_a_size_the_kv_cache_cannot_hold_is_rejected(self, eligible):
        # A size that is not a divisor of block_size, or a spec with no token
        # axis to slice: without this the size is dropped and the run quietly
        # has no sub-block caching at all.
        eligible(False)
        with pytest.raises(ValueError, match="not one this KV cache can hold"):
            self._call(sub_block_size=128)

    def test_the_derived_default_bows_out_where_it_does_not_fit(self, eligible):
        # Nobody asked for sub-blocks here, so a chunk wider than the block
        # steps aside rather than refusing to start.
        eligible(True)
        assert self._call(block_size=256, prefill_chunk_sizes=[512]) is None

    def test_a_size_below_the_chunk_needs_cr13(self, eligible, monkeypatch):
        # The multi-block store the decoupled size needs is CR13-only.
        from vllm_rbln import platform

        eligible(True)
        with pytest.raises(ValueError, match="REBEL CR13"):
            self._call(sub_block_size=128)
        monkeypatch.setattr(
            platform.rebel, "get_npu_name", lambda *a, **kw: "RBLN-CR13"
        )
        assert self._call(sub_block_size=128) == 128

    @pytest.mark.parametrize("model_type", ["deepseek_v32", "axk2", "axk3"])
    @pytest.mark.parametrize("cache_dtype", ["auto", "fp8", "fp8_e4m3"])
    @pytest.mark.parametrize(
        "chunks, sub_block_size, crosses_blocks, expected_size",
        [
            ([128], None, False, 128),
            ([128], 128, False, 128),
            ([128], 64, True, 64),
            ([64, 128], None, False, 128),
            ([64, 128], 128, False, 128),
            ([64, 128], 64, True, 64),
            ([32, 64], None, False, 64),
            ([32, 64], 64, False, 64),
            ([32, 64], 32, True, 32),
            ([64, 96], None, True, 64),
            ([64, 96], 64, True, 64),
        ],
    )
    def test_fp8_dsa_sub_blocks_keep_a_prefill_in_one_block(
        self,
        model_type,
        cache_dtype,
        chunks,
        sub_block_size,
        crosses_blocks,
        expected_size,
        cr13,
    ):
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type, index_topk=2048),
            hf_config=SimpleNamespace(),
        )
        args = dict(
            model_config=model_config,
            cache_dtype=cache_dtype,
            kv_cache_config=make_kv_cache_config([full_attention_spec(1024)]),
            prefill_chunk_sizes=chunks,
            sub_block_size=sub_block_size,
        )
        if cache_dtype.startswith("fp8") and crosses_blocks:
            with pytest.raises(ValueError, match="FP8 DSA indexer scale cache"):
                self._call(**args)
        else:
            assert self._call(**args) == expected_size

    @pytest.mark.parametrize(
        "model_type, has_indexer, prefix_caching, sub_block_cache",
        [
            ("minimax_m3", False, True, True),
            ("axk3", False, True, True),
            ("axk3", True, False, True),
            ("axk3", True, True, False),
        ],
    )
    def test_fp8_scale_limit_only_applies_to_active_dsa_sub_blocks(
        self, model_type, has_indexer, prefix_caching, sub_block_cache, cr13
    ):
        text_config = SimpleNamespace(model_type=model_type)
        if has_indexer:
            text_config.index_topk = 2048
        result = self._call(
            enable_prefix_caching=prefix_caching,
            sub_block_cache=sub_block_cache,
            model_config=SimpleNamespace(
                hf_text_config=text_config, hf_config=SimpleNamespace()
            ),
            cache_dtype="fp8",
            kv_cache_config=make_kv_cache_config([full_attention_spec(1024)]),
            prefill_chunk_sizes=[64, 96],
        )
        assert result == (64 if prefix_caching and sub_block_cache else None)

    def test_fp8_dsa_with_mamba_cache_is_not_enabled(self):
        config = make_kv_cache_config(
            [
                full_attention_spec(1024),
                MambaSpec(
                    block_size=1024,
                    shapes=((1024, 512),),
                    dtypes=(torch.uint8,),
                    mamba_cache_mode="align",
                ),
            ]
        )
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="glm5_next_text", index_topk=2048
            ),
            hf_config=SimpleNamespace(),
        )
        assert (
            self._call(
                model_config=model_config,
                cache_dtype="fp8",
                kv_cache_config=config,
                prefill_chunk_sizes=[64, 96],
            )
            is None
        )

    def test_fp8_dsa_indexer_on_outer_config(self, cr13):
        with pytest.raises(ValueError, match="FP8 DSA indexer scale cache"):
            self._call(
                model_config=SimpleNamespace(
                    hf_text_config=SimpleNamespace(),
                    hf_config=SimpleNamespace(index_topk=2048),
                ),
                cache_dtype="fp8",
                kv_cache_config=make_kv_cache_config([full_attention_spec(1024)]),
                sub_block_size=256,
            )


class TestMmPrefillLookahead:
    """The scheduler and the runner size the encoder cache from one answer."""

    @staticmethod
    def _config(lookahead, *, multimodal=True):
        return SimpleNamespace(
            num_prefill_lookahead_tokens=lookahead,
            model_config=SimpleNamespace(supports_multimodal_inputs=multimodal),
            speculative_config=SimpleNamespace(draft_model_config=object()),
        )

    @staticmethod
    def _draft(monkeypatch, opted_in):
        class Draft:
            supports_multimodal_embeddings = True
            supports_rbln_multimodal_embeddings = opted_in

        monkeypatch.setattr(core_utils, "get_model_architecture", lambda c: (Draft, ""))

    def test_no_lookahead_or_no_multimodal_input_is_zero(self, monkeypatch):
        self._draft(monkeypatch, True)
        assert mm_prefill_lookahead(self._config(0)) == 0
        assert mm_prefill_lookahead(self._config(1, multimodal=False)) == 0

    def test_a_drafter_that_takes_no_rbln_embeddings_is_zero(self, monkeypatch):
        self._draft(monkeypatch, False)
        assert mm_prefill_lookahead(self._config(1)) == 0

    def test_one_token_reaches_a_multimodal_drafter(self, monkeypatch):
        self._draft(monkeypatch, True)
        assert mm_prefill_lookahead(self._config(1)) == 1

    def test_more_than_one_token_is_refused(self, monkeypatch):
        self._draft(monkeypatch, True)
        with pytest.raises(NotImplementedError, match="num_prefill_lookahead_tokens=1"):
            mm_prefill_lookahead(self._config(3))


@pytest.mark.parametrize("lookahead, expected", [(0, 4096), (1, 8192)])
def test_encoder_cache_capacity_doubles_for_the_lookahead(lookahead, expected):
    assert encoder_cache_capacity(4096, mm_prefill_lookahead=lookahead) == expected
