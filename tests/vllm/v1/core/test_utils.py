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

from vllm_rbln.v1.core.utils import (
    decode_batch_size,
    is_strict_kv_producer,
    num_base_tokens,
    should_defer_spec_step,
    step_is_prefill,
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
    # num_base_tokens: a step's scheduled tokens minus its drafts, which
    # step_is_prefill reads.

    def test_num_base_tokens(self):
        num_sched = {"A": 4, "B": 1}
        drafts = {"A": [1, 2, 3]}  # B carries no drafts this step
        assert num_base_tokens(num_sched, drafts, "A") == 1  # 4 - 3 drafts
        assert num_base_tokens(num_sched, drafts, "B") == 1  # 1 - 0
        assert num_base_tokens(num_sched, drafts, "missing") == 0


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
