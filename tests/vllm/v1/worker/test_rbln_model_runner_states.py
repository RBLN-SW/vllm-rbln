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

# _update_states on a real runner: the block table, the CPU token buffers and the
# pipeline-parallel branches, none of which a bare stub can reach.

import zlib
from collections.abc import Iterable
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import GrammarOutput
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput, SamplerOutput
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

import vllm_rbln.v1.worker.rbln_model_runner as mr
from tests.vllm.v1.core.utils import (
    ACCEPTS,
    PREEMPTION_WITH_AN_OUTPUT_IN_FLIGHT,
    PREFILLS_BETWEEN_DECODE_STEPS,
    SIM_BLOCK,
    SIM_NUM_SPEC,
    UP_TO_MAX_MODEL_LEN,
    EngineSim,
    RunnerModel,
    create_sim_scheduler,
    random_workload,
)
from tests.vllm.v1.worker.utils import (
    DEFAULT_PROMPT,
    block_table_matches_state,
    is_in_batch,
    make_kv_cache_config,
    make_scheduler_output,
    make_speculative_config,
    schedule_cached,
    schedule_new,
)
from vllm_rbln.v1.core.utils import step_is_prefill
from vllm_rbln.v1.sample.rbln_rejection_sampler import RBLNRejectionSampler
from vllm_rbln.v1.spec_decode.gemma4 import RBLNGemma4Proposer
from vllm_rbln.v1.worker.async_output import AsyncRBLNModelRunnerOutput

pytestmark = pytest.mark.use_device


def _last_rank(monkeypatch, is_last: bool = True) -> None:
    monkeypatch.setattr(
        mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=is_last)
    )


class TestBlockTableMaintenance:
    def test_appends_new_blocks_to_running_request(
        self, make_model_runner, monkeypatch
    ):
        # A growing running request gets its new blocks appended, and the block
        # table row must still agree with the cached state.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a", block_ids=[([0],)]))
        # block_ids keeps the per-KV-cache-group tuple shape it arrived with.
        assert runner.requests["a"].block_ids == ([0],)

        runner._update_states(
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[3],
                new_block_ids=[([1, 2],)],
            )
        )

        assert runner.requests["a"].block_ids == ([0, 1, 2],)
        assert block_table_matches_state(runner, "a")

    def test_resumed_from_preemption_replaces_block_table(
        self, make_model_runner, monkeypatch
    ):
        # Resuming re-allocates, so block ids are replaced; appending would leave
        # freed blocks in the table and read another request's KV.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a", block_ids=[([0, 1],)]))
        assert runner.requests["a"].block_ids == ([0, 1],)

        # Drop it from the batch first: the resumed path asserts it is not
        # currently batched.
        runner._update_states(make_scheduler_output(num_scheduled_tokens={}))
        assert not is_in_batch(runner, "a")

        runner._update_states(
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[3],
                new_block_ids=[([7, 8, 9],)],
                resumed_req_ids={"a"},
            )
        )

        assert runner.requests["a"].block_ids == ([7, 8, 9],)
        assert is_in_batch(runner, "a")
        assert block_table_matches_state(runner, "a")

    def test_condenses_batch_after_a_gap(self, make_model_runner, monkeypatch):
        # Finishing a middle request leaves a hole; rows must be compacted since
        # the forward pass indexes 0..num_reqs-1.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a", "b", "c"))
        assert runner.input_batch.req_id_to_index == {"a": 0, "b": 1, "c": 2}

        runner._update_states(
            make_scheduler_output(
                num_scheduled_tokens={"a": 1, "c": 1}, finished_req_ids={"b"}
            )
        )

        assert "b" not in runner.requests
        assert set(runner.input_batch.req_id_to_index) == {"a", "c"}
        assert sorted(runner.input_batch.req_id_to_index.values()) == [0, 1]
        for req_id in ("a", "c"):
            assert block_table_matches_state(runner, req_id)


class TestPromptRowReAdd:
    def test_re_add_fills_the_row_from_the_first_prompt_array(
        self, make_model_runner, monkeypatch
    ):
        # A decode evicted by a prefill-only step is re-added from the int32 array
        # made on its first add, and a logits processor still keeps the prompt list.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))
        prompt = runner.requests["a"].prompt_token_ids
        array = runner.prompt_token_arrays["a"]
        assert isinstance(array, np.ndarray) and array.dtype == np.int32
        runner._update_states(make_scheduler_output(num_scheduled_tokens={}))
        assert not is_in_batch(runner, "a")

        handed_in: list[object] = []
        add_request = runner.input_batch.add_request

        def record_handed_in(request):
            handed_in.append(request.prompt_token_ids)
            return add_request(request)

        class KeepsPrompt(AdapterLogitsProcessor):
            # A per-request processor that takes the prompt, the way a user's does.
            # The adapter holds that prompt for as long as the request runs.
            def is_argmax_invariant(self):
                return False

            def new_req_logits_processor(self, params):
                return lambda prompt_ids, output_ids, logits: logits

        logitsproc = KeepsPrompt(runner.vllm_config, torch.device("cpu"), False)
        runner.input_batch.logitsprocs.non_argmax_invariant.append(logitsproc)
        monkeypatch.setattr(runner.input_batch, "add_request", record_handed_in)
        runner._update_states(schedule_cached(req_ids=["a"], num_computed_tokens=[3]))

        assert runner.prompt_token_arrays["a"] is array
        assert len(handed_in) == 1 and handed_in[0] is array
        assert runner.requests["a"].prompt_token_ids is prompt
        req_index = runner.input_batch.req_id_to_index["a"]
        assert logitsproc.req_info[req_index].args[0] is prompt
        assert (
            runner.input_batch.token_ids_cpu[req_index, : len(prompt)].tolist()
            == prompt
        )

    def test_finished_request_drops_its_prompt_array(
        self, make_model_runner, monkeypatch
    ):
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))
        runner._update_states(make_scheduler_output(finished_req_ids={"a"}))
        assert "a" not in runner.prompt_token_arrays

    def test_re_add_leaves_the_array_nowhere_in_the_batch(
        self, make_model_runner, monkeypatch
    ):
        # The array is only lent to add_request. If upstream starts keeping the
        # prompt it is handed, the array would stay behind without any error.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))
        array = runner.prompt_token_arrays["a"]
        runner._update_states(make_scheduler_output(num_scheduled_tokens={}))
        runner._update_states(schedule_cached(req_ids=["a"], num_computed_tokens=[3]))

        seen: set[int] = set()
        pending: list[tuple[object, int]] = [(runner.input_batch, 0)]
        while pending:
            obj, depth = pending.pop()
            assert obj is not array
            if (
                depth == 3
                or id(obj) in seen
                or isinstance(obj, (np.ndarray, torch.Tensor))
            ):
                continue
            seen.add(id(obj))
            children: Iterable[object]
            if isinstance(obj, dict):
                children = obj.values()
            elif isinstance(obj, (list, tuple, set)):
                children = obj
            else:
                children = getattr(obj, "__dict__", {}).values()
            pending.extend((child, depth + 1) for child in children)

    def test_streaming_update_refills_the_row_from_the_grown_prompt(
        self, make_model_runner, monkeypatch
    ):
        # Under the uni executor the scheduler extends this same list in place for
        # a streaming update, so the list identity does not change.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        prompt = [1, 2, 3]
        runner._update_states(schedule_new("a", prompt_token_ids=[prompt]))
        prompt.extend([4, 5])
        runner._update_states(schedule_new("a", prompt_token_ids=[prompt]))

        req_index = runner.input_batch.req_id_to_index["a"]
        assert runner.input_batch.num_prompt_tokens[req_index] == len(prompt)
        assert (
            runner.input_batch.token_ids_cpu[req_index, : len(prompt)].tolist()
            == prompt
        )


class TestAcceptedTokensReAdd:
    def test_evicted_decode_comes_back_with_its_accepted_tokens(
        self, make_model_runner, monkeypatch
    ):
        # A KDA verify step replays the drafts the request's previous step accepted.
        # A prefill-only step evicts the request, and add_request resets its row.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))
        runner.num_accepted_tokens_by_req["a"] = 2
        runner._update_states(make_scheduler_output(num_scheduled_tokens={}))
        assert not is_in_batch(runner, "a")

        runner._update_states(schedule_cached(req_ids=["a"], num_computed_tokens=[3]))

        req_index = runner.input_batch.req_id_to_index["a"]
        assert runner.input_batch.num_accepted_tokens_cpu[req_index] == 2

    def test_resumed_request_starts_with_no_accepted_drafts(
        self, make_model_runner, monkeypatch
    ):
        # Preemption freed the blocks: a resumed request recomputes on new ones, so
        # its first verify step has no drafts to replay.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))
        runner.num_accepted_tokens_by_req["a"] = 2
        runner.state_pos_by_req["a"] = 5
        runner._update_states(make_scheduler_output(num_scheduled_tokens={}))

        runner._update_states(
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[0],
                new_block_ids=[([7],)],
                resumed_req_ids={"a"},
            )
        )

        req_index = runner.input_batch.req_id_to_index["a"]
        assert runner.input_batch.num_accepted_tokens_cpu[req_index] == 1
        assert "a" not in runner.num_accepted_tokens_by_req
        assert "a" not in runner.state_pos_by_req

    def test_finished_request_drops_its_accepted_tokens(
        self, make_model_runner, monkeypatch
    ):
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))
        runner.num_accepted_tokens_by_req["a"] = 2
        runner.state_pos_by_req["a"] = 5
        runner._update_states(make_scheduler_output(finished_req_ids={"a"}))
        assert "a" not in runner.num_accepted_tokens_by_req
        assert "a" not in runner.state_pos_by_req


class TestTokenFeedbackBeforeReAdd:
    def test_custom_processor_receives_completed_token_history(
        self, make_model_runner, monkeypatch
    ):
        from vllm.v1.sample.logits_processor import LogitsProcessor
        from vllm.v1.sample.logits_processor.builtin import process_dict_updates

        from tests.vllm.v1.worker.test_async_output import _async_output

        class CachesLastToken(LogitsProcessor):
            def __init__(self, vllm_config, device, is_pin_memory):
                self.histories = {}
                self.last_tokens = {}

            def is_argmax_invariant(self):
                return False

            def update_state(self, batch_update):
                process_dict_updates(
                    self.histories,
                    batch_update,
                    lambda params, prompt, output: output,
                )
                self.last_tokens = {
                    row: history[-1]
                    for row, history in self.histories.items()
                    if history
                }

            def apply(self, logits):
                for row, token in self.last_tokens.items():
                    logits[row, token] = float("-inf")
                return logits

        _last_rank(monkeypatch)
        runner = make_model_runner(logits_processors=[CachesLastToken])
        runner.use_async_scheduling = True
        runner._update_states(schedule_new("a"))
        state = runner.requests["a"]
        n = state.num_prompt_tokens
        state.output_token_ids.append(-1)
        runner.input_batch.token_ids_cpu[0, n] = -1
        runner.input_batch.num_tokens_no_spec[0] = n + 1
        previous = _async_output(
            torch.tensor([[42]], dtype=torch.int32),
            req_ids=["a"],
            placeholder_pos={"a": n},
        )
        assert previous.get_output().sampled_token_ids == [[42]]
        runner._prev_async_output = previous

        runner._update_states(
            schedule_cached(
                req_ids=["a"], num_computed_tokens=[n], num_output_tokens=[1]
            )
        )
        runner._repair_staged_input_ids()
        processor = next(
            proc
            for proc in runner.input_batch.logitsprocs.all
            if isinstance(proc, CachesLastToken)
        )
        logits = torch.full((1, 128), float("-inf"))
        logits[0, 42] = 10
        logits[0, 43] = 9

        assert processor.apply(logits).argmax(-1).item() == 43
        assert processor.last_tokens == {0: 42}
        assert state.output_token_ids == [42]

    @pytest.mark.parametrize("repair_during_prefill", [False, True])
    def test_evicted_decode_comes_back_with_its_sampled_token(
        self, make_model_runner, monkeypatch, repair_during_prefill
    ):
        from tests.vllm.v1.worker.test_async_output import _async_output

        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner.use_async_scheduling = True
        runner._update_states(schedule_new("a"))
        state = runner.requests["a"]
        n = state.num_prompt_tokens
        state.output_token_ids.append(-1)
        runner._prev_async_output = _async_output(
            torch.tensor([[42]], dtype=torch.int32),
            req_ids=["a"],
            placeholder_pos={"a": n},
        )
        runner._update_states(make_scheduler_output(num_scheduled_tokens={}))
        assert not is_in_batch(runner, "a")

        if repair_during_prefill:
            runner.is_prefill = True
            runner._repair_staged_input_ids(
                SimpleNamespace(input_ids=torch.empty((0, 1), dtype=torch.int32)), []
            )
        runner._update_states(
            schedule_cached(
                req_ids=["a"], num_computed_tokens=[n], num_output_tokens=[1]
            )
        )

        req_index = runner.input_batch.req_id_to_index["a"]
        assert runner.input_batch.token_ids_cpu[req_index, n] == 42
        assert runner.requests["a"].output_token_ids == [42]
        assert runner._prev_async_output is None

    def test_continuing_decode_defers_feedback_until_input_repair(
        self, make_model_runner, monkeypatch
    ):
        from tests.vllm.v1.worker.test_async_output import _async_output

        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner.use_async_scheduling = True
        runner._update_states(schedule_new("a"))
        state = runner.requests["a"]
        n = state.num_prompt_tokens
        state.output_token_ids.append(-1)
        previous = _async_output(
            torch.tensor([[42]], dtype=torch.int32),
            req_ids=["a"],
            placeholder_pos={"a": n},
        )
        runner._prev_async_output = previous
        runner._update_states(
            schedule_cached(
                req_ids=["a"], num_computed_tokens=[n], num_output_tokens=[1]
            )
        )
        assert state.output_token_ids == [-1]
        assert runner._prev_async_output is previous

        runner.is_prefill = False
        staged = SimpleNamespace(input_ids=torch.full((1, 1), -1, dtype=torch.int32))
        runner._repair_staged_input_ids(staged, ["a"])
        assert staged.input_ids.tolist() == [[42]]
        assert state.output_token_ids == [42]

    def test_readding_an_unrelated_request_does_not_wait_for_feedback(
        self, make_model_runner, monkeypatch
    ):
        from tests.vllm.v1.worker.test_async_output import _async_output

        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner.use_async_scheduling = True
        runner._update_states(schedule_new("b"))
        b_prompt_len = runner.requests["b"].num_prompt_tokens
        runner._update_states(schedule_new("a"))
        state = runner.requests["a"]
        state.output_token_ids.append(-1)
        previous = _async_output(
            torch.tensor([[42]], dtype=torch.int32),
            req_ids=["a"],
            placeholder_pos={"a": state.num_prompt_tokens},
        )
        runner._prev_async_output = previous

        runner._update_states(
            schedule_cached(
                req_ids=["b"], num_computed_tokens=[b_prompt_len], num_output_tokens=[0]
            )
        )

        assert runner._prev_async_output is previous
        assert state.output_token_ids == [-1]


class TestSeededRequest:
    def test_seed_is_dropped_with_a_warning(
        self, make_model_runner, monkeypatch, caplog
    ):
        # RBLN cannot seed a draw, so the request samples unseeded.
        _last_rank(monkeypatch)
        runner = make_model_runner()

        with caplog.at_level("WARNING", logger=mr.logger.name):
            runner._update_states(
                schedule_new("seeded", sampling_params=[SamplingParams(seed=0)])
            )

        assert "Request seeded sets `seed`" in caplog.text
        assert runner.requests["seeded"].generator is None
        assert runner.input_batch.generators == {}


class TestEncoderCache:
    def test_only_scheduler_released_images_are_evicted(
        self, make_model_runner, monkeypatch
    ):
        _last_rank(monkeypatch)
        runner = make_model_runner()
        retained = torch.ones(2, 4)
        runner.encoder_cache.update(released=torch.zeros(2, 4), retained=retained)
        step = make_scheduler_output()
        step.free_encoder_mm_hashes = ["released"]

        runner._update_states(step)

        assert list(runner.encoder_cache) == ["retained"]
        assert runner.encoder_cache["retained"] is retained


class TestOutputTokenAlignment:
    def test_discarded_output_tokens_are_truncated(
        self, make_model_runner, monkeypatch
    ):
        # A sync-KV-load failure reports fewer output tokens than the runner
        # cached; the extras must go or the next step samples an unwritten slot.
        _last_rank(monkeypatch)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))

        state = runner.requests["a"]
        req_index = runner.input_batch.req_id_to_index["a"]
        state.output_token_ids.extend([101, 102])
        runner.input_batch.num_tokens_no_spec[req_index] = (
            runner.input_batch.num_prompt_tokens[req_index] + 2
        )

        runner._update_states(
            schedule_cached(
                req_ids=["a"], num_computed_tokens=[3], num_output_tokens=[1]
            )
        )

        assert state.output_token_ids == [101]
        assert (
            runner.input_batch.num_tokens_no_spec[req_index]
            == runner.input_batch.num_prompt_tokens[req_index] + 1
        )


class TestPipelineParallel:
    def test_non_last_rank_folds_in_scheduler_supplied_tokens(
        self, make_model_runner, monkeypatch
    ):
        # A non-last rank never samples, so the scheduler ships the sampled token
        # back; it must land in both the request state and the CPU buffer.
        _last_rank(monkeypatch, is_last=False)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))
        req_index = runner.input_batch.req_id_to_index["a"]

        runner._update_states(
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[3],
                new_token_ids=[[101]],
                num_output_tokens=[1],
            )
        )

        assert runner.requests["a"].output_token_ids == [101]
        assert runner.input_batch.token_ids_cpu[req_index, 3] == 101
        assert runner.input_batch.num_tokens_no_spec[req_index] == 4

    def test_last_rank_keeps_its_own_cached_tokens(
        self, make_model_runner, monkeypatch
    ):
        # The last rank samples itself and gets no token ids back, so it must
        # leave its buffer alone; the non-last path would rewind the cursor.
        _last_rank(monkeypatch, is_last=True)
        runner = make_model_runner()
        runner._update_states(schedule_new("a"))

        req_index = runner.input_batch.req_id_to_index["a"]
        runner.input_batch.token_ids_cpu[req_index, 3] = 101
        runner.input_batch.is_token_ids[req_index, 3] = True
        runner.input_batch.num_tokens_no_spec[req_index] = 4
        runner.requests["a"].output_token_ids.append(101)

        runner._update_states(
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[3],
                new_token_ids=[[]],  # what the scheduler sends the last rank
                num_output_tokens=[1],
            )
        )

        assert runner.input_batch.num_tokens_no_spec[req_index] == 4
        assert runner.input_batch.token_ids_cpu[req_index, 3] == 101
        assert runner.requests["a"].output_token_ids == [101]

    def test_non_last_rank_counts_the_committed_tokens_as_accepted(
        self, make_model_runner, monkeypatch
    ):
        # Only the last rank samples, but every rank's KDA verify step replays the
        # accepted drafts: here they are the committed tokens less the bonus one.
        _last_rank(monkeypatch, is_last=False)
        runner = make_model_runner()
        runner.replays_accepted_drafts = True
        runner._update_states(schedule_new("a"))
        req_index = runner.input_batch.req_id_to_index["a"]

        for num_computed, new_token_ids, accepted in (
            (3, [101], 1),
            (6, [102, 103, 104], 3),
            (7, [105], 1),
        ):
            runner._update_states(
                schedule_cached(
                    req_ids=["a"],
                    num_computed_tokens=[num_computed],
                    new_token_ids=[new_token_ids],
                )
            )
            assert runner.input_batch.num_accepted_tokens_cpu[req_index] == accepted
            assert runner.num_accepted_tokens_by_req["a"] == accepted


class TestSampleTokensWithoutPendingState:
    def test_surfaces_stashed_kv_connector_output(self, make_model_runner):
        # With no pending state sample_tokens must still forward the stashed
        # KV-connector output, else finished send/recv notices are lost.
        runner = make_model_runner()
        runner.execute_model_state = None
        sentinel = object()
        runner.kv_connector_output = sentinel

        output = runner.sample_tokens(grammar_output=None)

        assert output.kv_connector_output is sentinel
        # Consumed, so a second call does not re-report it.
        assert runner.kv_connector_output is None
        assert runner.sample_tokens(grammar_output=None).kv_connector_output is None


class TestSampleTokensOnDrafterOverflow:
    def test_zeroes_the_drafts_instead_of_leaving_them_none(
        self, make_model_runner, monkeypatch
    ):
        # A step whose next speculative token would overrun the drafter's context
        # skips proposal, which leaves _draft_token_ids at the None sample_tokens
        # resets it to. take_draft_token_ids would then ship
        # DraftTokenIds(req_ids, None) and the scheduler zips over that None.
        _last_rank(monkeypatch)
        runner = make_model_runner(
            speculative_config={
                "method": "ngram",
                "num_speculative_tokens": 3,
                "prompt_lookup_max": 4,
            }
        )
        scheduler_output = schedule_new("a")
        runner._update_states(scheduler_output)
        # 10 + 3 > 12, so this step cannot propose.
        monkeypatch.setattr(runner, "effective_drafter_max_model_len", 12)
        runner.execute_model_state = mr.ExecuteModelState(
            scheduler_output=scheduler_output,
            logits=torch.zeros((1, 8)),
            spec_decode_metadata=None,
            spec_decode_common_attn_metadata=SimpleNamespace(max_seq_len=10),
            hidden_states=torch.zeros((1, 4)),
            sample_hidden_states=torch.zeros((1, 4)),
            combined_hidden_states=None,
        )

        def unexpected_propose(*args, **kwargs):
            raise AssertionError("the drafter must not run when the input overflows")

        monkeypatch.setattr(runner, "propose_draft_token_ids", unexpected_propose)
        monkeypatch.setattr(
            runner,
            "_sample",
            lambda logits, spec_decode_metadata: SimpleNamespace(
                sampled_token_ids=torch.tensor([[101]], dtype=torch.int32)
            ),
        )
        monkeypatch.setattr(
            runner,
            "_bookkeeping_sync",
            lambda *args: ({}, None, [[101]], {}, ["a"], {"a": 0}, []),
        )

        runner.sample_tokens(grammar_output=None)

        drafts = runner._draft_token_ids
        assert isinstance(drafts, torch.Tensor)
        assert drafts.shape == (1, 3)  # one request, num_speculative_tokens
        # What the scheduler actually receives. .tolist() is also the only read of
        # the expanded (non-contiguous) view the runner builds.
        assert runner.take_draft_token_ids().draft_token_ids == [[0, 0, 0]]

    @pytest.mark.parametrize("strict_kv_producer", [False, True])
    def test_a_producer_does_not_ask_a_proposer_that_holds_no_kv(
        self, make_model_runner, monkeypatch, strict_kv_producer
    ):
        # ngram writes no KV, so on a producer its drafts would be built and then
        # dropped by take_draft_token_ids. A decoding role still asks for them.
        _last_rank(monkeypatch)
        runner = make_model_runner(
            speculative_config={
                "method": "ngram",
                "num_speculative_tokens": 3,
                "prompt_lookup_max": 4,
            }
        )
        scheduler_output = schedule_new("a")
        runner._update_states(scheduler_output)
        runner.is_strict_kv_producer = strict_kv_producer
        # 10 + 3 <= 64, so the input fits and the role decides the outcome.
        monkeypatch.setattr(runner, "effective_drafter_max_model_len", 64)
        runner.execute_model_state = mr.ExecuteModelState(
            scheduler_output=scheduler_output,
            logits=torch.zeros((1, 8)),
            spec_decode_metadata=None,
            spec_decode_common_attn_metadata=SimpleNamespace(max_seq_len=10),
            hidden_states=torch.zeros((1, 4)),
            sample_hidden_states=torch.zeros((1, 4)),
            combined_hidden_states=None,
        )
        asked: list[str] = []
        monkeypatch.setattr(
            runner, "propose_draft_token_ids", lambda *a, **kw: asked.append("draft")
        )
        monkeypatch.setattr(
            runner,
            "_sample",
            lambda logits, spec_decode_metadata: SimpleNamespace(
                sampled_token_ids=torch.tensor([[101]], dtype=torch.int32)
            ),
        )
        monkeypatch.setattr(
            runner,
            "_bookkeeping_sync",
            lambda *args: ({}, None, [[101]], {}, ["a"], {"a": 0}, []),
        )

        runner.sample_tokens(grammar_output=None)

        assert bool(asked) is not strict_kv_producer

    def test_a_strict_producer_publishes_no_drafts(
        self, make_model_runner, monkeypatch
    ):
        # A producer verifies nothing, so the placeholder above must not reach
        # the scheduler: it drops drafts only for a request still chunking, and
        # the last chunk is not one. Accepted, the next step would schedule
        # 1 + num_spec tokens and look for a graph a producer does not compile.
        _last_rank(monkeypatch)
        runner = make_model_runner(
            speculative_config={
                "method": "ngram",
                "num_speculative_tokens": 3,
                "prompt_lookup_max": 4,
            }
        )
        runner._update_states(schedule_new("a"))
        runner.is_strict_kv_producer = True
        assert runner.take_draft_token_ids() is None


NUM_SPEC_TOKENS = 3


def _async_spec_runner(
    make_model_runner, monkeypatch, num_spec_tokens=NUM_SPEC_TOKENS, **config
):
    """A runner under async scheduling with a draft-model proposer.

    Built on an ngram config for its token count and rejection sampler, then
    switched to a method that drafts off hidden states, as Gemma4 MTP does. The
    flag is set by hand, as the platform keeps async off for ngram.
    """
    _last_rank(monkeypatch)
    runner = make_model_runner(
        speculative_config={
            "method": "ngram",
            "num_speculative_tokens": num_spec_tokens,
            "prompt_lookup_max": 4,
        },
        **config,
    )
    monkeypatch.setattr(runner, "speculative_config", make_speculative_config("mtp"))
    runner.use_async_scheduling = True
    return runner


def _skip_prefill_drafts(runner, monkeypatch) -> None:
    """Give a runner with its KV cache a Gemma4 drafter, which drafts nothing on
    a prefill step."""
    drafter = object.__new__(RBLNGemma4Proposer)
    drafter.kv_cache_gid = 0
    monkeypatch.setattr(runner, "drafter", drafter)


def _sample_step(runner, monkeypatch, scheduler_output, sampled, drafts):
    """Run sample_tokens for a step whose sampler and drafter return these, each
    keyed by request: the batch decides the row order."""
    req_ids = runner.input_batch.req_ids
    width = NUM_SPEC_TOKENS + 1
    sampled = [sampled[r] + [-1] * (width - len(sampled[r])) for r in req_ids]
    drafts = [drafts[r] for r in req_ids]
    num_reqs = len(req_ids)
    runner.execute_model_state = mr.ExecuteModelState(
        scheduler_output=scheduler_output,
        logits=torch.zeros((num_reqs, 8)),
        spec_decode_metadata=None,
        spec_decode_common_attn_metadata=SimpleNamespace(max_seq_len=10),
        hidden_states=torch.zeros((num_reqs, 4)),
        sample_hidden_states=torch.zeros((num_reqs, 4)),
        combined_hidden_states=None,
    )
    monkeypatch.setattr(
        runner,
        "_sample",
        lambda logits, spec_decode_metadata: SamplerOutput(
            sampled_token_ids=torch.tensor(sampled, dtype=torch.int32),
            logprobs_tensors=None,
        ),
    )
    monkeypatch.setattr(
        runner, "propose_draft_token_ids", lambda *a, **kw: torch.tensor(drafts)
    )
    return runner.sample_tokens(grammar_output=None)


def _next_step(runner, scheduler_output) -> None:
    """The next step's state update, after it resolves the last step as
    execute_model() does first."""
    runner._resolve_async_spec_step()
    runner._update_states(scheduler_output)


class TestAsyncSpecDecodeTokens:
    def test_a_step_hands_back_tokens_it_records_before_the_next(
        self, make_model_runner, monkeypatch
    ):
        # sample_tokens() returns before its tokens are read. The engine reads them
        # from the output; the runner records them before the next step runs.
        runner = _async_spec_runner(make_model_runner, monkeypatch)
        scheduler_output = schedule_new("a")
        _next_step(runner, scheduler_output)

        output = _sample_step(
            runner, monkeypatch, scheduler_output, {"a": [7, 8]}, {"a": [11, 12, 13]}
        )

        assert isinstance(output, AsyncRBLNModelRunnerOutput)
        assert runner.requests["a"].output_token_ids == []
        _next_step(
            runner,
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[len(DEFAULT_PROMPT) + 1],
                num_output_tokens=[2],
            ),
        )
        assert runner.requests["a"].output_token_ids == [7, 8]
        req_index = runner.input_batch.req_id_to_index["a"]
        assert runner.input_batch.num_tokens_no_spec[req_index] == (
            len(DEFAULT_PROMPT) + 2
        )
        assert output.get_output().sampled_token_ids == [[7, 8]]

    def test_the_next_step_reads_the_tokens_then_the_drafts_once(
        self, make_model_runner, monkeypatch
    ):
        # Nothing the sampler or the drafter produced is read before the step
        # returns. The drafts are read last, just before they become inputs.
        reads: list[str] = []
        parse = RBLNRejectionSampler.parse_output

        def parse_output(*args, **kwargs):
            reads.append("tokens")
            return parse(*args, **kwargs)

        class Drafts(torch.Tensor):
            def tolist(self):
                reads.append("drafts")
                return super().tolist()

        monkeypatch.setattr(
            RBLNRejectionSampler, "parse_output", staticmethod(parse_output)
        )
        runner = _async_spec_runner(make_model_runner, monkeypatch)
        scheduler_output = schedule_new("a")
        _next_step(runner, scheduler_output)

        output = _sample_step(
            runner, monkeypatch, scheduler_output, {"a": [7, 8]}, {"a": [0, 0, 0]}
        )

        def propose_draft_token_ids(*args):
            reads.append("drafter")
            return torch.tensor([[11, 12, 13]]).as_subclass(Drafts)

        monkeypatch.setattr(runner, "propose_draft_token_ids", propose_draft_token_ids)
        assert runner._draft_token_ids is None, "the step ran the drafter"
        assert reads == []

        _next_step(
            runner,
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[len(DEFAULT_PROMPT) + 1],
                num_output_tokens=[2],
                num_scheduled_tokens={"a": 4},
                spec_decode_tokens={"a": [-1, -1, -1]},
            ),
        )
        output.get_output()
        assert reads == ["tokens", "drafter", "drafts"]

    def test_the_next_step_drafts_for_this_one_before_it_changes_anything(
        self, make_model_runner, monkeypatch
    ):
        # The drafter call returns only once its graph is done, so the step that
        # sampled leaves it to the next. That one runs it first, with the last
        # step's inputs, phase and batch, from the tokens on the host.
        class Drafted(Exception):
            pass

        seen: dict[str, object] = {}

        def propose_draft_token_ids(scheduler_output, sampled_token_ids, *args):
            seen.update(
                scheduler_output=scheduler_output,
                is_prefill=runner.is_prefill,
                req_ids=list(runner.input_batch.req_ids),
                device=sampled_token_ids.device.type,
            )
            raise Drafted

        runner = _async_spec_runner(make_model_runner, monkeypatch)
        decode = schedule_new("a")
        runner._update_states(decode)
        runner.is_prefill = False
        _sample_step(runner, monkeypatch, decode, {"a": [7, 8]}, {"a": [11, 12, 13]})
        monkeypatch.setattr(runner, "propose_draft_token_ids", propose_draft_token_ids)
        monkeypatch.setattr(
            runner,
            "_update_states",
            lambda out: pytest.fail("the next step changed its state before drafting"),
        )

        # The next step is another request's prefill: the decode batch sits out.
        with pytest.raises(Drafted):
            runner.execute_model(schedule_new("b"))
        assert seen == {
            "scheduler_output": decode,
            "is_prefill": False,
            "req_ids": ["a"],
            "device": "cpu",
        }

    def test_a_prefill_step_stashes_the_decode_row_it_evicts_with_the_last_step(
        self, make_model_runner, monkeypatch
    ):
        # The prefill step records the last decode step before it evicts the
        # decode batch, so the row it stashes for the re-add is final.
        runner = TestAsyncSpecDecodePosition._past_the_prompt(
            make_model_runner, monkeypatch, "a"
        )
        decode = schedule_cached(
            req_ids=["a"],
            num_computed_tokens=[3],
            num_output_tokens=[1],
            num_scheduled_tokens={"a": 4},
            spec_decode_tokens={"a": [-1, -1, -1]},
        )
        _next_step(runner, decode)
        _sample_step(runner, monkeypatch, decode, {"a": [61, 62]}, {"a": [31, 32, 33]})
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )

        _next_step(runner, schedule_new("b"))

        assert runner.input_batch.req_ids == ["b"]
        assert runner._evicted_rows["a"].tolist() == [50, 61, 62]


class TestAsyncSpecDecodeDrafts:
    @staticmethod
    def _drafted(make_model_runner, monkeypatch):
        """ "a" and "b" after a step that sampled one token each and drafted."""
        runner = _async_spec_runner(make_model_runner, monkeypatch)
        scheduler_output = schedule_new("a", "b")
        _next_step(runner, scheduler_output)
        _sample_step(
            runner,
            monkeypatch,
            scheduler_output,
            {"a": [7], "b": [9]},
            {"a": [11, 12, 13], "b": [21, 22, 23]},
        )
        return runner

    def test_placeholders_take_each_request_own_drafts(
        self, make_model_runner, monkeypatch
    ):
        # The scheduler has no draft ids under async scheduling and schedules -1s.
        # A prefill step evicts the decode batch, which then comes back in another
        # row order, and a window near max_model_len holds fewer than k drafts.
        runner = self._drafted(make_model_runner, monkeypatch)
        _next_step(runner, make_scheduler_output(num_scheduled_tokens={}))

        _next_step(
            runner,
            schedule_cached(
                req_ids=["b", "a"],
                num_computed_tokens=[3, 3],
                num_output_tokens=[1, 1],
                num_scheduled_tokens={"b": 3, "a": 4},
                spec_decode_tokens={"b": [-1, -1], "a": [-1, -1, -1]},
            ),
        )

        batch = runner.input_batch
        tail = len(DEFAULT_PROMPT) + 1
        for req_id, drafts in (("b", [21, 22]), ("a", [11, 12, 13])):
            row = batch.req_id_to_index[req_id]
            assert batch.spec_token_ids[row] == drafts
            assert (
                batch.token_ids_cpu[row, tail : tail + len(drafts)].tolist() == drafts
            )

    def test_the_engine_is_handed_the_drafts_by_request(
        self, make_model_runner, monkeypatch
    ):
        # Under async scheduling the engine asks only to validate a deferred
        # step's drafts against a grammar, after that step's execute_model.
        runner = self._drafted(make_model_runner, monkeypatch)
        _next_step(runner, make_scheduler_output(num_scheduled_tokens={}))
        _next_step(
            runner,
            schedule_cached(
                req_ids=["b", "a"], num_computed_tokens=[3, 3], num_output_tokens=[1, 1]
            ),
        )

        drafts = runner.take_draft_token_ids()

        assert dict(zip(drafts.req_ids, drafts.draft_token_ids)) == {
            "a": [11, 12, 13],
            "b": [21, 22, 23],
        }
        assert drafts.req_ids == runner.input_batch.req_ids

    def test_a_row_the_drafter_dropped_verifies_zeros(
        self, make_model_runner, monkeypatch
    ):
        # RBLNDFlashProposer answers with lists when it drops a step's drafts, an
        # empty one for the row. The scheduler has given that row's next window
        # its -1s already.
        runner = self._drafted(make_model_runner, monkeypatch)
        dropped = {"a": [], "b": [21, 22, 23]}
        monkeypatch.setattr(
            runner,
            "propose_draft_token_ids",
            lambda *a, **kw: [dropped[r] for r in runner.input_batch.req_ids],
        )

        _next_step(
            runner,
            schedule_cached(
                req_ids=["a", "b"],
                num_computed_tokens=[3, 3],
                num_output_tokens=[1, 1],
                num_scheduled_tokens={"a": 4, "b": 4},
                spec_decode_tokens={"a": [-1, -1, -1], "b": [-1, -1, -1]},
            ),
        )

        batch = runner.input_batch
        assert batch.spec_token_ids[batch.req_id_to_index["a"]] == [0, 0, 0]
        assert batch.spec_token_ids[batch.req_id_to_index["b"]] == [21, 22, 23]

    def test_drafts_its_prefill_step_did_not_draft_are_refused(
        self, make_model_runner, monkeypatch
    ):
        # The scheduler gives the first decode after a prefill step no drafts, as
        # the Gemma4 drafter skips that step; a step that has some disagrees.
        runner = _async_spec_runner(make_model_runner, monkeypatch)
        _skip_prefill_drafts(runner, monkeypatch)
        scheduler_output = schedule_new("a")
        _next_step(runner, scheduler_output)
        runner.is_prefill = True
        _sample_step(
            runner, monkeypatch, scheduler_output, {"a": [7]}, {"a": [11, 12, 13]}
        )
        assert not runner._draft_token_ids_by_req

        with pytest.raises(AssertionError, match="3 drafts scheduled, 0 drafted"):
            _next_step(
                runner,
                schedule_cached(
                    req_ids=["a"],
                    num_computed_tokens=[len(DEFAULT_PROMPT)],
                    num_output_tokens=[1],
                    num_scheduled_tokens={"a": 4},
                    spec_decode_tokens={"a": [-1, -1, -1]},
                ),
            )

    def test_a_finished_request_drops_its_drafts(self, make_model_runner, monkeypatch):
        runner = self._drafted(make_model_runner, monkeypatch)
        _next_step(runner, make_scheduler_output(finished_req_ids={"a"}))
        assert list(runner._draft_token_ids_by_req) == ["b"]

    def test_a_resumed_request_drops_its_drafts(self, make_model_runner, monkeypatch):
        # Its prefill runs again and the last chunk drafts anew.
        runner = self._drafted(make_model_runner, monkeypatch)
        _next_step(runner, make_scheduler_output(num_scheduled_tokens={}))
        _next_step(
            runner,
            schedule_cached(
                req_ids=["a"],
                num_computed_tokens=[0],
                num_output_tokens=[1],
                new_block_ids=[([7],)],
                resumed_req_ids={"a"},
            ),
        )
        assert list(runner._draft_token_ids_by_req) == ["b"]


class TestAsyncSpecDecodePosition:
    @staticmethod
    def _past_the_prompt(
        make_model_runner, monkeypatch, *req_ids, prompts=None, in_prompt=()
    ):
        """Requests whose prefill sampled token 50 and drafted [11, 12, 13];
        those ``in_prompt`` are still in their prompt and sampled nothing."""
        runner = _async_spec_runner(make_model_runner, monkeypatch)
        scheduler_output = schedule_new(*req_ids, prompt_token_ids=prompts)
        _next_step(runner, scheduler_output)
        _sample_step(
            runner,
            monkeypatch,
            scheduler_output,
            {r: [] if r in in_prompt else [50] for r in req_ids},
            dict.fromkeys(req_ids, [11, 12, 13]),
        )
        return runner

    def test_a_decode_request_runs_from_the_tokens_it_holds(
        self, make_model_runner, monkeypatch
    ):
        # The scheduler schedules a step before the previous one returns and counts
        # its drafts as accepted. "a" rejected two of three, "b" none; "c" is a
        # prompt's one-token tail, which joins the decode batch without drafts.
        runner = self._past_the_prompt(
            make_model_runner,
            monkeypatch,
            "a",
            "b",
            "c",
            prompts=[None, None, [1, 2, 3, 4, 5]],
            in_prompt={"c"},
        )
        placeholders = {"a": [-1, -1, -1], "b": [-1, -1, -1]}
        first_decode = schedule_cached(
            req_ids=["a", "b"],
            num_computed_tokens=[3, 3],
            num_output_tokens=[1, 1],
            num_scheduled_tokens={"a": 4, "b": 4},
            spec_decode_tokens=placeholders,
        )
        _next_step(runner, first_decode)
        _sample_step(
            runner,
            monkeypatch,
            first_decode,
            {"a": [61, 62], "b": [71, 72, 73, 74]},
            {"a": [31, 32, 33], "b": [41, 42, 43]},
        )

        scheduler_output = schedule_cached(
            req_ids=["a", "b", "c"],
            num_computed_tokens=[7, 7, 4],
            num_output_tokens=[5, 5, 0],
            num_scheduled_tokens={"a": 4, "b": 4, "c": 1},
            spec_decode_tokens=placeholders,
        )
        _next_step(runner, scheduler_output)
        runner._is_prefill_step = False
        batch = runner.input_batch
        runner._prepare_inputs(
            scheduler_output,
            np.array(
                [scheduler_output.num_scheduled_tokens[r] for r in batch.req_ids],
                dtype=np.int32,
            ),
        )

        window = {}
        for req_id, num_tokens in scheduler_output.num_scheduled_tokens.items():
            start = int(runner.query_start_loc[batch.req_id_to_index[req_id]])
            window[req_id] = (
                runner.positions[start : start + num_tokens].tolist(),
                runner.input_ids[start : start + num_tokens].tolist(),
            )
        assert window == {
            "a": ([5, 6, 7, 8], [62, 31, 32, 33]),
            "b": ([7, 8, 9, 10], [74, 41, 42, 43]),
            "c": ([4], [5]),
        }
        assert runner.requests["a"].num_computed_tokens == 5

    def test_a_count_further_ahead_than_a_step_of_drafts_is_refused(
        self, make_model_runner, monkeypatch
    ):
        runner = self._past_the_prompt(make_model_runner, monkeypatch, "a")
        with pytest.raises(AssertionError, match="0 to 3 ahead"):
            _next_step(
                runner,
                schedule_cached(
                    req_ids=["a"],
                    num_computed_tokens=[len(DEFAULT_PROMPT) + NUM_SPEC_TOKENS + 1],
                    num_output_tokens=[1],
                ),
            )

    def test_drafts_for_a_request_behind_its_tail_are_refused(
        self, make_model_runner, monkeypatch
    ):
        # Drafts follow the last token a request holds; a count short of it is a
        # prefill chunk, which carries none.
        runner = self._past_the_prompt(make_model_runner, monkeypatch, "a")
        with pytest.raises(AssertionError, match="0 to 3 ahead"):
            _next_step(
                runner,
                schedule_cached(
                    req_ids=["a"],
                    num_computed_tokens=[1],
                    num_output_tokens=[1],
                    num_scheduled_tokens={"a": 4},
                    spec_decode_tokens={"a": [-1, -1, -1]},
                ),
            )


class TestDecodeWindowLogits:
    @pytest.mark.parametrize("structured", [False, True])
    def test_a_partial_batch_hands_the_sampler_the_logits_as_written(
        self, make_model_runner, monkeypatch, structured
    ):
        # Three of four requests, "c" without drafts: the rejection sampler's
        # windowed graph takes the model's logits as they are. Under a grammar
        # the bitmask needs one row per sampled token, so they are packed.
        runner = TestAsyncSpecDecodePosition._past_the_prompt(
            make_model_runner,
            monkeypatch,
            "a",
            "b",
            "c",
            prompts=[None, None, [1, 2, 3, 4, 5]],
            in_prompt={"c"},
        )
        placeholders = {"a": [-1, -1, -1], "b": [-1, -1, -1]}
        first_decode = schedule_cached(
            req_ids=["a", "b"],
            num_computed_tokens=[3, 3],
            num_output_tokens=[1, 1],
            num_scheduled_tokens={"a": 4, "b": 4},
            spec_decode_tokens=placeholders,
        )
        _next_step(runner, first_decode)
        _sample_step(
            runner,
            monkeypatch,
            first_decode,
            {"a": [61, 62], "b": [71, 72, 73, 74]},
            {"a": [31, 32, 33], "b": [41, 42, 43]},
        )
        scheduler_output = schedule_cached(
            req_ids=["a", "b", "c"],
            num_computed_tokens=[7, 7, 4],
            num_output_tokens=[5, 5, 0],
            num_scheduled_tokens={"a": 4, "b": 4, "c": 1},
            spec_decode_tokens=placeholders,
        )
        scheduler_output.has_structured_output_requests = structured
        monkeypatch.setattr(
            mr,
            "get_pp_group",
            lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        )
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
        window = NUM_SPEC_TOKENS + 1
        assert runner.bucketing_manager.max_batch_size == 4
        logits = torch.zeros(4 * window, 8)
        monkeypatch.setattr(
            runner,
            "model_executable",
            lambda **kw: (torch.zeros(4, window, 4), logits, None),
            raising=False,
        )
        runner.execute_model(scheduler_output)
        state = runner.execute_model_state
        assert state is not None and state.spec_decode_metadata is not None

        calls: list[tuple[str, torch.Tensor]] = []

        def windowed(*args):
            calls.append(("windowed", args[2]))
            return torch.zeros(4, window)

        def packed(*args, **kwargs):
            calls.append(("packed", args[5]))
            return torch.zeros(4, window)

        impl = runner.rejection_sampler.impl
        monkeypatch.setattr(impl, "rejection_sample_windowed", windowed)
        monkeypatch.setattr(impl, "rejection_sample", packed)
        # The earlier steps stubbed the instance's _sample.
        mr.RBLNModelRunner._sample(runner, state.logits, state.spec_decode_metadata)

        [(path, sampled_logits)] = calls
        if structured:
            assert path == "packed"
            assert state.logits.shape[0] == 2 * window + 1
        else:
            assert path == "windowed"
            assert sampled_logits is logits

    def test_a_grammar_masks_the_rows_the_sampler_reads(
        self, make_model_runner, monkeypatch
    ):
        # "b" verifies one draft and "a" three, so a's rows sit past b's whole
        # window in the model's logits, while the bitmask counts packed rows.
        runner = TestAsyncSpecDecodePosition._past_the_prompt(
            make_model_runner, monkeypatch, "b", "a"
        )
        first_decode = schedule_cached(
            req_ids=["b", "a"],
            num_computed_tokens=[3, 3],
            num_output_tokens=[1, 1],
            num_scheduled_tokens={"b": 4, "a": 4},
            spec_decode_tokens={"b": [-1, -1, -1], "a": [-1, -1, -1]},
        )
        _next_step(runner, first_decode)
        _sample_step(
            runner,
            monkeypatch,
            first_decode,
            {"b": [71, 72, 73, 74], "a": [61, 62]},
            {"b": [41, 42, 43], "a": [31, 32, 33]},
        )
        scheduler_output = schedule_cached(
            req_ids=["b", "a"],
            num_computed_tokens=[7, 7],
            num_output_tokens=[5, 5],
            num_scheduled_tokens={"b": 2, "a": 4},
            spec_decode_tokens={"b": [-1], "a": [-1, -1, -1]},
        )
        scheduler_output.has_structured_output_requests = True
        monkeypatch.setattr(
            mr,
            "get_pp_group",
            lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        )
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
        window = NUM_SPEC_TOKENS + 1
        monkeypatch.setattr(
            runner,
            "model_executable",
            lambda **kw: (torch.zeros(4, window, 4), torch.zeros(4 * window, 8), None),
            raising=False,
        )
        runner.execute_model(scheduler_output)
        assert runner.input_batch.req_ids == ["b", "a"]

        seen: dict = {}

        def sample(logits, md):
            seen.update(logits=logits, md=md)
            return SamplerOutput(
                sampled_token_ids=torch.zeros((2, window), dtype=torch.int32),
                logprobs_tensors=None,
            )

        monkeypatch.setattr(runner, "_sample", sample)
        # Only token 0 is allowed in a's rows.
        bitmask = np.ones((window, 1), dtype=np.int32)
        runner.sample_tokens(GrammarOutput(["a"], bitmask))

        md = seen["md"]
        rows = torch.cat([md.target_logits_indices[1:], md.bonus_logits_indices[1:2]])
        assert len(rows) == window
        assert torch.isinf(seen["logits"][rows, 1:]).all()


class _RunnerBehindTheScheduler(RunnerModel):
    """The simulation's runner model with the real runner's host half beside it.

    The model says where each step lands and what it draws. The real runner
    gathers that step's inputs and resolves those tokens, and the scheduler is
    fed the real runner's output.
    """

    def __init__(
        self, accept, arrivals, runner, monkeypatch, drafts_on_prefill
    ) -> None:
        super().__init__(
            accept, arrivals, late=True, drafts_on_prefill=drafts_on_prefill
        )
        self.real = runner
        self.monkeypatch = monkeypatch
        # What the stand-in drafter last proposed for each request.
        self.drafted: dict[str, list[int]] = {}

    def execute(self, out):
        frame = super().execute(out)
        real = self.real
        real._resolve_async_spec_step()
        real.is_prefill = step_is_prefill(out, strict_kv_producer=False)
        real._update_states(out)
        if not out.total_num_scheduled_tokens:
            return frame

        req_ids = real.input_batch.req_ids
        ran = [frame.ran[req_id] for req_id in req_ids]
        _, spec_decode_metadata, _, num_query_tokens = real._prepare_inputs(
            out, np.array([r.scheduled for r in ran], dtype=np.int32)
        )
        starts = real.query_start_loc_np
        for row, (req_id, step) in enumerate(zip(req_ids, ran)):
            held = self.held[req_id]
            base = step.scheduled - step.drafts
            position = step.kv_after - step.accepted - base
            # A window that would cross max_model_len is shifted back onto
            # computed positions; the scheduled tokens follow those.
            first = (
                int(starts[row + 1])
                - step.scheduled
                - int(real.decode_back_pad_np[row])
            )
            window = slice(first, first + step.scheduled)
            assert real.positions[window].tolist() == list(
                range(position, position + step.scheduled)
            ), f"{req_id}: the step does not run from position {position}"
            assert real.input_ids[window].tolist() == (
                held.tokens[position : position + base]
                + self.drafted.get(req_id, [])[: step.drafts]
            ), f"{req_id}: the step does not read its own tokens and drafts"

        width = 1 if spec_decode_metadata is None else real.num_spec_tokens + 1
        sampled = torch.full((len(req_ids), width), -1, dtype=torch.int32)
        for row, step in enumerate(ran):
            sampled[row, : len(step.sampled)] = torch.tensor(step.sampled)
        drafts = [
            [
                100_000
                + zlib.crc32(f"{req_id}:{len(self.held[req_id].tokens)}:{i}".encode())
                % 10_000
                for i in range(real.num_spec_tokens)
            ]
            for req_id in req_ids
        ]
        self.drafted.update(zip(req_ids, drafts))
        self.monkeypatch.setattr(
            real,
            "_sample",
            lambda logits, spec_decode_metadata: SamplerOutput(
                sampled_token_ids=sampled, logprobs_tensors=None
            ),
        )
        self.monkeypatch.setattr(
            real, "propose_draft_token_ids", lambda *a, **kw: torch.tensor(drafts)
        )
        real.execute_model_state = mr.ExecuteModelState(
            scheduler_output=out,
            logits=torch.zeros((len(req_ids), 8)),
            spec_decode_metadata=spec_decode_metadata,
            spec_decode_common_attn_metadata=SimpleNamespace(max_seq_len=0),
            hidden_states=torch.zeros((num_query_tokens, 4)),
            sample_hidden_states=torch.zeros((num_query_tokens, 4)),
            combined_hidden_states=None,
        )
        recorded = [len(real.requests[r].output_token_ids) for r in req_ids]
        output = real.sample_tokens(grammar_output=None)

        assert isinstance(output, AsyncRBLNModelRunnerOutput)
        assert [len(real.requests[r].output_token_ids) for r in req_ids] == recorded
        frame.runner_output = _CheckedOutput(output, frame)
        return frame


class _CheckedOutput(AsyncModelRunnerOutput):
    """The real runner's output, checked against the model's step when read."""

    def __init__(self, output: AsyncModelRunnerOutput, frame) -> None:
        self.output = output
        self.frame = frame

    def get_output(self) -> ModelRunnerOutput:
        output = self.output.get_output()
        for req_id, step in self.frame.ran.items():
            assert (
                output.sampled_token_ids[output.req_id_to_index[req_id]] == step.sampled
            )
        return output


class TestAsyncSpecDecodeBehindTheScheduler:
    @pytest.mark.usefixtures("cr13")
    @pytest.mark.parametrize(
        ("arrivals", "config"),
        [
            pytest.param(*PREFILLS_BETWEEN_DECODE_STEPS, id="prefills"),
            pytest.param(*UP_TO_MAX_MODEL_LEN, id="max_model_len"),
            pytest.param(*PREEMPTION_WITH_AN_OUTPUT_IN_FLIGHT, id="preemption"),
            # Prompts sharing stems under prefix caching, stopped by max_tokens
            # and by an EOS.
            pytest.param(*random_workload(6), id="prefix_hits6"),
            pytest.param(*random_workload(7), id="prefix_hits7"),
        ],
    )
    @pytest.mark.parametrize("accept", ACCEPTS)
    @pytest.mark.parametrize(
        "drafts_on_prefill", [False, True], ids=["skips_prefill", "drafts_on_prefill"]
    )
    def test_every_step_runs_from_the_request_own_tokens_and_drafts(
        self,
        make_model_runner,
        monkeypatch,
        arrivals,
        config,
        accept,
        drafts_on_prefill,
    ):
        # RBLNAsyncScheduler behind the engine's batch queue: each step is
        # scheduled before the previous one returns, with -1 for its drafts and a
        # position that takes the drafts in flight as accepted.
        sched = create_sim_scheduler(
            async_scheduling=True, drafts_on_prefill=drafts_on_prefill, **config
        )
        runner = _async_spec_runner(
            make_model_runner,
            monkeypatch,
            num_spec_tokens=SIM_NUM_SPEC,
            max_model_len=sched.max_model_len,
            init_kv_cache=False,
        )
        runner.initialize_kv_cache(
            make_kv_cache_config(
                runner,
                num_blocks=sched.kv_cache_config.num_blocks,
                block_size=SIM_BLOCK,
            )
        )
        if not drafts_on_prefill:
            _skip_prefill_drafts(runner, monkeypatch)
        simulation = EngineSim(sched, accept, {a.req_id: a for a in arrivals})
        simulation.runner = _RunnerBehindTheScheduler(
            accept, simulation.runner.arrivals, runner, monkeypatch, drafts_on_prefill
        )

        simulation.run(arrivals)

        for arrival in arrivals:
            assert (
                simulation.emitted[arrival.req_id],
                simulation.finish_reason[arrival.req_id],
            ) == arrival.expected(sched.max_model_len)
        assert not runner._draft_token_ids_by_req
