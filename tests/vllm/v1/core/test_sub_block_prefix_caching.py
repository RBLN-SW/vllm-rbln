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

# RBLNScheduler's side of sub-block prefix caching: draining the manager's copy
# ops into RBLNSchedulerOutput and releasing them, plus arbitration against a KV
# connector. Matching itself is in test_rbln_kv_cache_manager.py.

import random

import pytest
from vllm.v1.request import RequestStatus

from tests.vllm.v1.core.utils import (
    Arrival,
    ECConnectorInTransit,
    EngineSim,
    MockKVConfig,
    _drain,
    accept_none,
    create_rbln_scheduler,
    create_sim_scheduler,
    full_attention_spec,
    image_at,
    make_kv_cache_config,
    make_model_runner_output,
    make_request,
    random_prompt,
    sliding_window_spec,
)

BLOCK_SIZE = 16
SUB_BLOCK_SIZE = 4

# Every scheduler here picks a sub_block_size below the prefill chunk, which
# only CR13 can run.
pytestmark = pytest.mark.usefixtures("cr13")


class TestScheduleSubBlockCopyOps:
    # The scheduler's own role: draining the manager's copy ops and releasing
    # them.
    @staticmethod
    def _scheduler_with_indexed_block():
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=128,
            num_blocks=10000,
        )
        # req0 prefills a full block; update runs do_pending_indexing so its
        # sub-blocks become matchable (req0 stays running).
        req0 = make_request("0", list(range(16)), 16, max_tokens=20)
        sched.add_request(req0)
        out0 = sched.schedule()
        sched.update_from_output(out0, make_model_runner_output(out0, 0))
        return sched

    def test_copy_ops_populated_on_match(self):
        # A request sharing req0's first sub-block yields a drained copy op.
        sched = self._scheduler_with_indexed_block()
        req1 = make_request("1", list(range(8)) + [100 + i for i in range(16)], 16)
        sched.add_request(req1)
        out = sched.schedule()
        assert len(out.kv_cache_copy_ops) == 1
        assert out.kv_cache_copy_ops[0].num_tokens == 8
        # The copied tokens are reported as a local prefix cache hit.
        assert req1.prefill_stats.num_local_cached_tokens == 8
        # The step writes up to token 24, past the copy, so it needs two blocks.
        assert req1.num_computed_tokens == 24
        assert len(out.scheduled_new_reqs[0].block_ids[0]) == 2

    def test_update_from_output_releases_copy_ops(self):
        # The next update_from_output releases the copy ops' source refs.
        sched = self._scheduler_with_indexed_block()
        req1 = make_request("1", list(range(8)) + [100 + i for i in range(16)], 16)
        sched.add_request(req1)
        out = sched.schedule()
        src = sched.kv_cache_manager.block_pool.blocks[
            out.kv_cache_copy_ops[0].src_block_id
        ]
        ref_before = src.ref_cnt
        sched.update_from_output(out, make_model_runner_output(out, 0))
        assert src.ref_cnt == ref_before - 1

    def test_no_copy_ops_on_first_request(self):
        # A cold request has nothing to match -> empty copy ops.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=128,
            num_blocks=10000,
        )
        req = make_request("0", list(range(16)), 16)
        sched.add_request(req)
        out = sched.schedule()
        assert out.kv_cache_copy_ops == []


class TestSubBlockVersusKVConnector:
    # Whoever covers more wins, sub-block on ties since a local copy beats an
    # RDMA fetch. None of that code runs without a connector, hence the mock.
    MAX_LEN = BLOCK_SIZE * 100

    def _scheduler(self, matched_tokens: int):
        return create_rbln_scheduler(
            block_size=BLOCK_SIZE,
            num_blocks=100,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=self.MAX_LEN,
            enable_prefix_caching=True,
            sub_block_size=SUB_BLOCK_SIZE,
            use_kv_connector=MockKVConfig(matched_tokens=matched_tokens),
        )

    @staticmethod
    def _cache_one_block(sched, tokens):
        req = make_request("0", tokens, BLOCK_SIZE, max_tokens=1)
        sched.add_request(req)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 0))

    @staticmethod
    def _schedule_query(sched, tokens, *, remote_prefill=False):
        req = make_request("1", tokens, BLOCK_SIZE, max_tokens=1)
        if remote_prefill:
            req.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(req)
        return sched.schedule()

    def test_sub_block_wins_a_tie(self):
        # Equal coverage: the local copy is cheaper than an RDMA fetch, so the
        # sub-block match takes it and the connector's offer is cancelled.
        sched = self._scheduler(matched_tokens=SUB_BLOCK_SIZE)
        self._cache_one_block(sched, [0] * BLOCK_SIZE)

        tokens = [0] * SUB_BLOCK_SIZE + [900 + i for i in range(BLOCK_SIZE)]
        out = self._schedule_query(sched, tokens, remote_prefill=True)

        assert len(out.kv_cache_copy_ops) == 1
        assert out.kv_cache_copy_ops[0].num_tokens == SUB_BLOCK_SIZE
        assert out.num_scheduled_tokens["1"] == len(tokens) - SUB_BLOCK_SIZE

    def test_sub_block_wins_when_it_covers_more(self):
        # 3 sub-blocks (12 tokens) locally vs 4 tokens remotely: the connector's
        # offer is cancelled, so the request computes everything past the copy.
        num_shared = 3 * SUB_BLOCK_SIZE
        sched = self._scheduler(matched_tokens=SUB_BLOCK_SIZE)
        self._cache_one_block(
            sched,
            list(range(num_shared)) + [800 + i for i in range(BLOCK_SIZE - num_shared)],
        )

        tokens = list(range(num_shared)) + [900 + i for i in range(BLOCK_SIZE)]
        out = self._schedule_query(sched, tokens, remote_prefill=True)

        assert len(out.kv_cache_copy_ops) == 1
        assert out.kv_cache_copy_ops[0].num_tokens == num_shared
        assert out.num_scheduled_tokens["1"] == len(tokens) - num_shared

    def test_connector_wins_when_it_covers_more(self):
        # A whole block remotely vs one sub-block locally: the match is released
        # and no copy op is emitted.
        sched = self._scheduler(matched_tokens=BLOCK_SIZE)
        self._cache_one_block(sched, [0] * BLOCK_SIZE)

        tokens = [0] * SUB_BLOCK_SIZE + [900 + i for i in range(BLOCK_SIZE)]
        out = self._schedule_query(sched, tokens, remote_prefill=True)

        assert out.kv_cache_copy_ops == []
        assert out.num_scheduled_tokens["1"] == len(tokens) - BLOCK_SIZE

    def test_connector_is_asked_with_a_block_aligned_count(self):
        # The connector is queried before the sub-block match, with the
        # full-block count only, or it would fetch from the wrong offset.
        sched = self._scheduler(matched_tokens=0)
        seen: list[int] = []
        original = sched.connector.get_num_new_matched_tokens

        def recording(request, num_computed_tokens):
            seen.append(num_computed_tokens)
            return original(request, num_computed_tokens)

        sched.connector.get_num_new_matched_tokens = recording

        self._cache_one_block(sched, [0] * BLOCK_SIZE)
        tokens = [0] * SUB_BLOCK_SIZE + [900 + i for i in range(BLOCK_SIZE)]
        out = self._schedule_query(sched, tokens, remote_prefill=True)

        # The sub-block match did happen, so the count could have been inflated.
        assert len(out.kv_cache_copy_ops) == 1
        assert seen[-1] == 0

    def test_resume_from_preemption_skips_the_sub_block_match(self):
        # The connector is queried once, with the block-aligned local count,
        # and LMCache asserts on resume that the request restarts exactly
        # there. A sub-block match would move the resume point past it, so
        # a resuming request does not take one while a connector is present.
        sched = self._scheduler(matched_tokens=0)
        self._cache_one_block(sched, [0] * BLOCK_SIZE)

        tokens = [0] * SUB_BLOCK_SIZE + [900 + i for i in range(SUB_BLOCK_SIZE)]
        req = make_request("1", tokens, BLOCK_SIZE, max_tokens=4)
        sched.add_request(req)
        out = sched.schedule()
        assert len(out.kv_cache_copy_ops) == 1
        sched.update_from_output(out, make_model_runner_output(out, 0))

        sched.running.remove(req)
        sched._preempt_request(req, 0.0)
        assert req.status == RequestStatus.PREEMPTED

        out = sched.schedule()
        assert out.kv_cache_copy_ops == []
        assert out.num_scheduled_tokens["1"] == req.num_tokens


class TestSubBlockMatchOfADeferredRequest:
    def test_waiting_for_encoder_outputs_releases_the_match(self):
        sched = create_rbln_scheduler(
            block_size=BLOCK_SIZE,
            num_blocks=100,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=BLOCK_SIZE * 4,
            enable_prefix_caching=True,
            sub_block_size=SUB_BLOCK_SIZE,
        )
        seed = make_request("seed", [0] * BLOCK_SIZE, BLOCK_SIZE, max_tokens=1)
        sched.add_request(seed)
        out = sched.schedule()
        seed_block = sched.kv_cache_manager.block_pool.blocks[
            out.scheduled_new_reqs[0].block_ids[0][0]
        ]
        sched.update_from_output(out, make_model_runner_output(out, 0))
        sched.ec_connector = ECConnectorInTransit()

        # Shares the seed's first sub-block; the image comes after it.
        tokens = [0] * SUB_BLOCK_SIZE + [900 + i for i in range(BLOCK_SIZE)]
        image = image_at(SUB_BLOCK_SIZE + 8, 4)
        sched.add_request(make_request("1", tokens, BLOCK_SIZE, mm_features=[image]))
        # Queued behind it, so the same pass moves on to another request.
        other = [500 + i for i in range(BLOCK_SIZE)]
        sched.add_request(make_request("2", other, BLOCK_SIZE))

        assert sched.schedule().num_scheduled_tokens == {"2": BLOCK_SIZE}
        assert seed_block.ref_cnt == 0


class TestSubBlockPrefixHitRun:
    # A full run over the sub-block copy path: req1 shares req0's first sub-block
    # (yielding a copy op), and both requests still generate to completion.
    def test_shared_prefix_second_request_completes(self):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=128,
            num_blocks=10000,
        )
        req0 = make_request("0", list(range(16)), 16, max_tokens=3)
        sched.add_request(req0)
        out0 = sched.schedule()
        sched.update_from_output(out0, make_model_runner_output(out0, 0))

        # req1 shares req0's first 8-token sub-block, then diverges.
        req1_tokens = list(range(8)) + [100 + i for i in range(16)]
        req1 = make_request("1", req1_tokens, 16, max_tokens=3)
        sched.add_request(req1)
        out1 = sched.schedule()
        assert len(out1.kv_cache_copy_ops) == 1, "expected a sub-block copy op"
        sched.update_from_output(out1, make_model_runner_output(out1, 0))

        _drain(sched)
        assert req0.is_finished()
        assert req1.is_finished()


class TestSubBlockIndexingUnderAsyncScheduling:
    # Async scheduling runs schedule(N+1) before update_from_output(N), so a
    # request can be scheduled twice before its pending-indexing note is
    # drained. The second schedule's num_computed_tokens already counts the
    # prompt: were it to replace the note, the drain would scan past the
    # prompt's full blocks and their sub-blocks would never reach the index.
    # The sync arm is the control.
    @staticmethod
    def _sharer_schedule_after_donor_prefill(async_scheduling: bool):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=128,
            num_blocks=10000,
            async_scheduling=async_scheduling,
        )
        donor = make_request("0", list(range(16)), 16, max_tokens=20)
        sched.add_request(donor)
        out_prefill = sched.schedule()
        if async_scheduling:
            # The engine's batch queue schedules the donor's first decode
            # before the prefill's update_from_output arrives.
            out_decode = sched.schedule()
            assert out_decode.num_scheduled_tokens == {"0": 1}
        sched.update_from_output(out_prefill, make_model_runner_output(out_prefill, 0))

        # Shares the donor's first 8-token sub-block, then diverges mid-block:
        # only the sub-block index can serve this prefix.
        sharer = make_request("1", list(range(8)) + [100 + i for i in range(16)], 16)
        sched.add_request(sharer)
        return sched.schedule()

    @pytest.mark.parametrize("async_scheduling", [False, True])
    def test_prompt_sub_blocks_survive_the_prefill_drain(self, async_scheduling):
        out = self._sharer_schedule_after_donor_prefill(async_scheduling)
        assert len(out.kv_cache_copy_ops) == 1
        assert out.kv_cache_copy_ops[0].num_tokens == 8

    def test_a_request_freed_with_a_step_in_flight_keeps_its_tail_cached(self):
        # Without a drafter, an EOS frees "a" while the step scheduled after it
        # is still in flight. a's last partial block has to be marked cached
        # then, or the pool hands it to "x" first and a later reader of a's
        # whole sequence misses the sub-blocks below a's last token.
        base = random_prompt(0, 37)
        short = {}
        for eos_at in range(28):
            donor = Arrival(0, "a", base, max_tokens=40, eos_at=eos_at)
            tail = [donor.token(i) for i in range(eos_at + 1)]
            arrivals = [
                donor,
                Arrival(60, "x", random_prompt(1, 20), max_tokens=4),
                Arrival(100, "d", base + tail + random_prompt(2, 6), max_tokens=4),
            ]
            sim = EngineSim(
                create_sim_scheduler(
                    async_scheduling=True,
                    num_speculative_tokens=None,
                    enable_prefix_caching=True,
                    sub_block_size=SUB_BLOCK_SIZE,
                ),
                accept_none,
                {arrival.req_id: arrival for arrival in arrivals},
            )
            sim.run(arrivals)
            reachable = (len(base) + eos_at) // SUB_BLOCK_SIZE * SUB_BLOCK_SIZE
            if sim.hits["d"] < reachable:
                short[eos_at] = (sim.hits["d"], reachable)
        assert not short, f"eos_at -> (hit, sub-blocks below the last token): {short}"


class TestSubBlockHitUnderTheSchedulerBlock:
    # Gemma4's KV cache groups at a smaller scale: full attention in 16-token
    # blocks, a sliding window as wide as its 8-token blocks, hashed at the gcd
    # and scheduled at the lcm. Upstream's hybrid coordinator only caches and
    # retains blocks a 16-aligned hit can reach, so a request that ends inside
    # its first scheduler block leaves the sub-block index nothing to serve.
    def test_donor_shorter_than_a_scheduler_block_serves_a_hit(self):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            hash_block_size=8,
            sub_block_size=SUB_BLOCK_SIZE,
            max_num_batched_tokens=16,
            max_model_len=128,
            kv_cache_config=make_kv_cache_config(
                [full_attention_spec(16), sliding_window_spec(8, 8)], num_blocks=64
            ),
        )
        donor = make_request("0", list(range(12)), 8, max_tokens=2)
        sched.add_request(donor)
        _drain(sched)
        assert donor.is_finished()

        sharer = make_request("1", list(range(12)) + [100 + i for i in range(9)], 8)
        sched.add_request(sharer)
        out = sched.schedule()
        assert sharer.num_computed_tokens - out.num_scheduled_tokens["1"] == 12
        assert [(op.group_id, op.num_tokens) for op in out.kv_cache_copy_ops] == [
            (0, 12),
            (1, 8),
            (1, 4),
        ]


class TestSubBlockHitUnderPrefillLookahead:
    # Multi-module MTP with three modules may re-prefill the last two tokens of
    # a chunk, so neither the full block nor the sub-block index may serve them.
    @pytest.mark.parametrize("chunk,hit", [(16, 12), (20, 16)])
    def test_a_hit_stops_short_of_re_prefillable_tokens(self, monkeypatch, chunk, hit):
        from vllm.config import VllmConfig

        monkeypatch.setattr(
            VllmConfig, "num_prefill_lookahead_tokens", property(lambda self: 3)
        )
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
            max_num_batched_tokens=chunk,
            max_model_len=64,
            num_speculative_tokens=3,
            speculative_method="mtp",
        )
        donor = make_request("0", list(range(40)), BLOCK_SIZE)
        sched.add_request(donor)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out))
        assert donor.num_computed_tokens == chunk

        sharer = make_request("1", list(range(chunk)) + [100] * 20, BLOCK_SIZE)
        manager = sched.kv_cache_manager
        _, num_full, _ = manager.get_computed_blocks(sharer, sharer.num_tokens - 1)
        match = manager.get_computed_blocks_sub_block(sharer, num_full)
        num_sub = 0
        if match is not None:
            num_sub = match.num_tokens
            manager.release_sub_block_match(match)
        assert num_full + num_sub == hit


class TestSubBlockMatchAgainstFullPool:
    # A match touches its source block before allocation. When no request holds
    # that block, the touch takes it out of the free queue, so the match must
    # not cost a request that needs every free block its admission.
    NUM_BLOCKS = 10

    def _scheduler(self):
        return create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=BLOCK_SIZE * self.NUM_BLOCKS,
            num_blocks=self.NUM_BLOCKS,
        )

    def test_request_needing_every_free_block_is_admitted(self):
        sched = self._scheduler()
        # The donor finishes, so its block is free but still cached and indexed.
        donor = make_request("0", list(range(BLOCK_SIZE)), BLOCK_SIZE, max_tokens=1)
        sched.add_request(donor)
        _drain(sched)

        # Needs every free block; its first two sub-blocks match the donor's.
        num_tokens = sched.kv_cache_manager.block_pool.get_num_free_blocks()
        num_tokens *= BLOCK_SIZE
        tokens = list(range(8)) + [900 + i for i in range(num_tokens - 8)]
        sched.add_request(make_request("1", tokens, BLOCK_SIZE, max_tokens=1))

        assert "1" in sched.schedule().num_scheduled_tokens

    def test_retry_without_the_match_takes_the_connector_hit_back(self):
        # The match won a tie against the connector, so the connector's offer
        # was cancelled; admitted without the match, the request loads it.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=BLOCK_SIZE * self.NUM_BLOCKS,
            num_blocks=self.NUM_BLOCKS,
            use_kv_connector=MockKVConfig(matched_tokens=SUB_BLOCK_SIZE),
        )
        donor = make_request("0", [0] * BLOCK_SIZE, BLOCK_SIZE, max_tokens=1)
        sched.add_request(donor)
        _drain(sched)

        num_tokens = sched.kv_cache_manager.block_pool.get_num_free_blocks()
        num_tokens *= BLOCK_SIZE
        tokens = [0] * SUB_BLOCK_SIZE + [
            900 + i for i in range(num_tokens - SUB_BLOCK_SIZE)
        ]
        request = make_request("1", tokens, BLOCK_SIZE, max_tokens=1)
        request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)
        out = sched.schedule()

        assert "1" in out.num_scheduled_tokens
        assert out.kv_cache_copy_ops == []
        # The step starts past the connector's tokens, which nothing else covers.
        assert (
            request.num_computed_tokens - out.num_scheduled_tokens["1"]
            == SUB_BLOCK_SIZE
        )

    def test_match_on_a_held_source_is_not_retried(self, monkeypatch):
        # Releasing a match whose source a running request holds frees no block,
        # so the request still does not fit and is not looked up again.
        sched = self._scheduler()
        holder = make_request(
            "0", list(range(BLOCK_SIZE)), BLOCK_SIZE, max_tokens=BLOCK_SIZE
        )
        sched.add_request(holder)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 0))

        manager = sched.kv_cache_manager
        num_tokens = (manager.block_pool.get_num_free_blocks() + 1) * BLOCK_SIZE
        tokens = list(range(8)) + [900 + i for i in range(num_tokens - 8)]
        sched.add_request(make_request("1", tokens, BLOCK_SIZE, max_tokens=1))
        matches = []
        match_sub_block = manager.get_computed_blocks_sub_block

        def record_match(*args):
            matches.append(match_sub_block(*args))
            return matches[-1]

        lookups = []
        lookup = manager.get_computed_blocks

        def record_lookup(*args):
            lookups.append(args)
            return lookup(*args)

        monkeypatch.setattr(manager, "get_computed_blocks_sub_block", record_match)
        monkeypatch.setattr(manager, "get_computed_blocks", record_lookup)

        assert "1" not in sched.schedule().num_scheduled_tokens
        assert len(matches) == 1 and matches[0] is not None
        assert len(lookups) == 1


class TestSubBlockSchedulingFuzz:
    # Random workloads whose prompts share prefixes at sub-block granularity,
    # on pools small enough that admissions often need every free block. Every
    # request must finish, and every block must come back to the free queue.
    MAX_STEPS = 4000

    @staticmethod
    def _workload(rng, capacity):
        bases = [[rng.randrange(50) for _ in range(capacity)] for _ in range(3)]
        reqs = []
        for i in range(rng.randrange(4, 14)):
            max_tokens = rng.randrange(1, 12)
            length = rng.randrange(SUB_BLOCK_SIZE + 1, capacity - max_tokens + 1)
            shared = rng.randrange(length // SUB_BLOCK_SIZE + 1) * SUB_BLOCK_SIZE
            tail = [rng.randrange(100, 1000) for _ in range(length - shared)]
            prompt = rng.choice(bases)[:shared] + tail
            reqs.append((rng.randrange(40), str(i), prompt, max_tokens))
        return sorted(reqs)

    @staticmethod
    def _runner_output(sched, out, rng):
        # A partial prefill samples nothing; only a complete prompt does.
        output = make_model_runner_output(out)
        output.sampled_token_ids = [
            [rng.randrange(2000, 2008)]
            if sched.requests[rid].num_computed_tokens >= sched.requests[rid].num_tokens
            else []
            for rid in output.req_ids
        ]
        return output

    @pytest.mark.parametrize("num_speculative_tokens", [None, 3])
    @pytest.mark.parametrize("seed", range(50))
    def test_every_request_finishes_and_frees_its_blocks(
        self, seed, num_speculative_tokens
    ):
        rng = random.Random(seed)
        num_blocks = rng.randrange(5, 14)
        capacity = (num_blocks - 1) * BLOCK_SIZE
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=BLOCK_SIZE,
            sub_block_size=SUB_BLOCK_SIZE,
            max_num_batched_tokens=BLOCK_SIZE,
            max_model_len=capacity,
            num_blocks=num_blocks,
            max_num_seqs=rng.choice([1, 2, 4]),
            num_speculative_tokens=num_speculative_tokens,
        )
        # The pool, not max_model_len, bounds a request here, so leave room for
        # what admission reserves past the prompt: the first decode step's
        # sampled and draft tokens, and the lookahead.
        room = 1 + 2 * num_speculative_tokens if num_speculative_tokens else 0
        pending = self._workload(rng, capacity - room)
        for step in range(self.MAX_STEPS):
            while pending and pending[0][0] <= step:
                _, rid, prompt, max_tokens = pending.pop(0)
                sched.add_request(
                    make_request(rid, prompt, BLOCK_SIZE, max_tokens=max_tokens)
                )
            if not pending and not sched.requests:
                break
            out = sched.schedule()
            sched.update_from_output(out, self._runner_output(sched, out, rng))
        else:
            pytest.fail(
                f"{len(sched.requests)} requests unfinished after {self.MAX_STEPS} "
                f"steps ({len(sched.running)} running)"
            )

        # One more step releases the last copy ops.
        out = sched.schedule()
        sched.update_from_output(out, self._runner_output(sched, out, rng))
        assert sched.kv_cache_manager.block_pool.get_num_free_blocks() == num_blocks - 1
