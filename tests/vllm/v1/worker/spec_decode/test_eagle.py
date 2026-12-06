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

# The drafting loop on the host, the compiled graphs stubbed out: which row each
# request drafts from, where its steps run and what each step is fed.

import contextlib
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

import vllm_rbln.v1.worker.spec_decode.eagle.speculator as eagle_module
import vllm_rbln.v1.worker.spec_decode.speculator as speculator_module
import vllm_rbln.v1.worker.spec_decode.target_dependent_ar.speculator as tdar_module
from vllm_rbln.v1.worker.dp_utils import DPStatus, ShapeConfig
from vllm_rbln.v1.worker.input_stager import InputStager
from vllm_rbln.v1.worker.spec_decode.eagle.speculator import EagleSpeculator
from vllm_rbln.v1.worker.states import RequestState


def _speculator(k: int, max_model_len: int = 64, d2t=None) -> EagleSpeculator:
    speculator = object.__new__(EagleSpeculator)
    speculator.num_speculative_steps = k
    speculator.strict_kv_producer = False
    speculator.max_model_len = max_model_len
    speculator.req_states = RequestState(2, max_model_len, 8, torch.device("cpu"))
    speculator.d2t = d2t
    speculator.dp_size = 1
    speculator.dp_lockstep = False
    return speculator


def _propose(speculator, positions, num_sampled, window_offsets=None):
    """Drafts with a first pass that drafts 10 + row and steps that draft one
    past the token they are fed; returns them and what each step was fed."""
    fed = []

    def first_pass(input_batch, attn_metadata, last_hidden_states, rows):
        return 10 + np.asarray(rows, dtype=np.int32), "h0"

    def step(slots, step_positions, token_ids, hidden_states):
        fed.append((step_positions.tolist(), token_ids.tolist(), hidden_states))
        return token_ids + 1, f"h{len(fed)}"

    speculator._run_first_pass = first_pass
    speculator._run_step = step
    positions = np.array(positions)
    batch = SimpleNamespace(
        num_reqs=len(positions),
        idx_mapping_np=np.arange(len(positions), dtype=np.int32),
        positions=positions,
        num_scheduled_tokens=np.full(len(positions), positions.shape[1]),
        window_offsets_np=None if window_offsets is None else np.array(window_offsets),
    )
    drafts = speculator.propose(batch, {}, torch.zeros(1), np.array(num_sampled))
    return drafts.tolist(), fed


def test_draft_ids_map_into_target_space_by_their_offset():
    d2t = np.array([0, 5, 5, 10])
    speculator = _speculator(1, d2t=d2t)
    draft_logits = torch.tensor([[0.0, 3.0, 1.0, 0.0], [0.0, 0.0, 1.0, 4.0]])

    mapped = speculator._to_target_ids(draft_logits.argmax(-1), 2)

    # Upstream's scatter into the target vocabulary picks the same tokens.
    target = torch.full((2, 16), float("-inf"))
    target[:, torch.arange(4) + torch.from_numpy(d2t)] = draft_logits
    assert mapped.tolist() == target.argmax(-1).tolist() == [6, 13]


def test_each_step_is_fed_the_previous_step_s_draft_and_hidden_states():
    drafts, fed = _propose(_speculator(3), [[5, 6], [7, 8]], [2, 2], [0, 0])

    # Each request drafts from its last verified row, 1.
    assert drafts == [[11, 12, 13], [11, 12, 13]]
    assert fed == [
        ([7, 9], [11, 11], "h0"),
        ([8, 10], [12, 12], "h1"),
    ]


def test_a_request_drafts_from_the_last_row_it_verified():
    # Window offsets 0 and 2: the second request's window shifted back by two.
    drafts, fed = _propose(_speculator(2), [[5, 6, 7, 8], [3, 4, 5, 6]], [1, 2], [0, 2])

    # Rows 0 and 2 + 2 - 1, at positions 5 and 6; the steps run one past.
    assert [d[0] for d in drafts] == [10, 13]
    assert fed[0][0] == [6, 7]


def test_a_prefill_chunk_drafts_from_its_last_scheduled_row():
    # No verification window: rows 0-2 were scheduled, row 2 at position 7.
    drafts, fed = _propose(_speculator(2), [[5, 6, 7]], [1])

    assert drafts == [[12, 13]]
    assert fed[0][0] == [8]


def test_a_step_never_runs_past_the_last_position():
    _, fed = _propose(_speculator(3, max_model_len=8), [[5, 6]], [2], [0])

    assert [positions for positions, _, _ in fed] == [[7], [7]]


def test_a_request_that_sampled_nothing_repeats_its_last_token():
    speculator = _speculator(3)
    speculator.req_states.all_token_ids.np[0, :4] = [1, 2, 3, 42]
    speculator.req_states.total_len.np[0] = 4

    drafts, fed = _propose(speculator, [[0, 1], [5, 6]], [0, 2], [0, 0])

    assert drafts[0] == [42, 42, 42]
    assert drafts[1] == [11, 12, 13]
    assert len(fed) == 2


def test_one_speculative_token_runs_no_step():
    drafts, fed = _propose(_speculator(1), [[5, 6]], [2], [0])

    assert drafts == [[11]]
    assert fed == []


class _FakeDraft:
    """A draft model whose output is its input hidden states, with a feedback
    stream 1000 above them, and whose logits are its hidden states plus one."""

    def __init__(self, d2t: torch.Tensor | None = None) -> None:
        self.lm_head = object()
        self.logits_processor_calls: list[torch.Tensor] = []
        if d2t is not None:
            self.draft_id_to_target_id = d2t

    def __call__(self, *, input_ids, positions, hidden_states):
        return hidden_states, hidden_states + 1000

    def modules(self):
        return iter(())

    def logits_processor(self, lm_head, hidden_states):
        assert lm_head is self.lm_head
        self.logits_processor_calls.append(hidden_states)
        return hidden_states + 1

    def compute_logits(self, hidden_states):
        # Upstream's scatters into a full-vocab -inf row; its index folds into
        # a constant the compiled graph cannot resolve: the warm-up SIGSEGV.
        assert not hasattr(self, "draft_id_to_target_id"), (
            "the draft graph reached the full-vocab scatter"
        )
        return self.logits_processor(self.lm_head, hidden_states)


def _loaded(monkeypatch, draft: _FakeDraft) -> tuple[EagleSpeculator, list]:
    """A speculator whose graphs are the plain functions `load_model` built."""
    monkeypatch.setattr(eagle_module, "load_eagle_model", lambda target, config: draft)
    speculator = _speculator(3)
    speculator.vllm_config = None
    monkeypatch.setattr(speculator_module, "get_layers_from_vllm_config", lambda *a: {})
    compiled = []

    def compile_graph(fn):
        compiled.append(fn)
        return fn

    speculator.load_model(object(), compile_graph)
    return speculator, compiled


def test_load_model_compiles_the_first_pass_and_the_one_token_step(monkeypatch):
    d2t = torch.tensor([0, 2, 3])
    speculator, compiled = _loaded(monkeypatch, _FakeDraft(d2t))

    assert compiled == [speculator.first_pass, speculator.step]
    # Mapped on the host, after the graph's argmax.
    assert isinstance(speculator.d2t, np.ndarray)
    assert speculator.d2t.tolist() == [0, 2, 3]


def test_the_first_pass_keeps_each_request_s_row_and_argmaxes_in_the_graph(
    monkeypatch,
):
    draft = _FakeDraft(torch.tensor([0, 2, 3]))
    speculator, _ = _loaded(monkeypatch, draft)
    # Two requests of three rows; row r of the flattened batch peaks at r.
    hidden = torch.zeros(2, 3, 8)
    hidden.view(6, 8)[torch.arange(6), torch.arange(6)] = 1.0

    feedback, draft_ids = speculator.first_pass(
        torch.zeros(2, 3, dtype=torch.int32),
        torch.zeros(2, 3, dtype=torch.int64),
        hidden,
        torch.tensor([1, 5], dtype=torch.int32),
    )

    # Only the kept rows reach the head, in draft-vocab space.
    (sampled,) = draft.logits_processor_calls
    assert torch.equal(sampled, hidden.view(6, 8)[[1, 5]])
    assert draft_ids.tolist() == [1, 5]
    assert torch.equal(feedback, hidden.view(6, 8)[[1, 5]] + 1000)


def test_a_step_feeds_its_hidden_states_on_and_drafts_from_its_own(monkeypatch):
    draft = _FakeDraft()
    speculator, _ = _loaded(monkeypatch, draft)
    hidden = torch.zeros(2, 1, 8)
    hidden[0, 0, 4], hidden[1, 0, 7] = 1.0, 1.0

    feedback, draft_ids = speculator.step(
        torch.zeros(2, 1, dtype=torch.int32),
        torch.zeros(2, 1, dtype=torch.int64),
        hidden,
    )

    assert draft_ids.tolist() == [4, 7]
    assert torch.equal(feedback, hidden.view(2, 8) + 1000)


class _FakeMTPDraft(_FakeDraft):
    """An MTP draft: its head is its layer's shared head, which only its
    `compute_logits` reaches; its logits are the negated hidden states."""

    def __init__(self) -> None:
        super().__init__()
        del self.lm_head

    def compute_logits(self, hidden_states):
        return -hidden_states


def test_an_mtp_draft_drafts_through_its_own_logits(monkeypatch):
    speculator, _ = _loaded(monkeypatch, _FakeMTPDraft())
    hidden = torch.ones(2, 1, 8)
    hidden[0, 0, 4], hidden[1, 0, 7] = 0.0, 0.0

    _, draft_ids = speculator.step(
        torch.zeros(2, 1, dtype=torch.int32),
        torch.zeros(2, 1, dtype=torch.int64),
        hidden,
    )

    assert draft_ids.tolist() == [4, 7]


def test_a_producer_runs_only_the_first_pass():
    # The first pass writes the draft KV a consumer's drafter reads; the steps
    # would only draft, and nothing verifies a producer's drafts.
    speculator = _speculator(3)
    speculator.strict_kv_producer = True

    drafts, fed = _propose(speculator, [[5, 6]], [1], [0])

    assert drafts == [[0, 0, 0]]
    assert fed == []


def _in_dp_lockstep(speculator: EagleSpeculator) -> EagleSpeculator:
    speculator.dp_size = 2
    speculator.dp_rank = 0
    speculator.draft_has_moe = speculator.dp_lockstep = True
    return speculator


def test_in_dp_lockstep_a_rank_that_sampled_nothing_runs_every_step():
    # A peer's MoE all-gather waits for this rank's pass, one a step.
    speculator = _in_dp_lockstep(_speculator(3))

    _, fed = _propose(speculator, [[5, 6]], [0], [0])

    assert len(fed) == 2


@pytest.mark.parametrize(("k", "decode", "num_steps"), [(3, False, 2), (1, True, 0)])
def test_in_dp_lockstep_the_dummy_runs_the_steps_a_busy_rank_runs(k, decode, num_steps):
    speculator = _in_dp_lockstep(_speculator(k))
    steps = []
    speculator._run_first_pass = lambda *args, **kwargs: (None, "h0")

    def step(*args, dummy):
        steps.append(dummy)
        return None, "h"

    speculator._run_step = step
    batch = SimpleNamespace(
        num_reqs=1, idx_mapping_np=np.zeros(1, np.int32), decode_graph_eligible=decode
    )

    speculator.dummy_run(batch, {}, torch.zeros(1))

    assert steps == [True] * num_steps


@pytest.mark.parametrize(("decode", "num_steps"), [(True, 1), (False, 0)])
def test_the_dummy_warms_the_one_token_step_at_a_decode_shape(decode, num_steps):
    # Outside lockstep each decode bucket's step graph compiles once; a
    # prefill shape reaches none.
    speculator = _speculator(3)
    steps = []
    speculator._run_first_pass = lambda *args, **kwargs: (None, "h0")

    def step(*args, dummy):
        steps.append(dummy)
        return None, "h"

    speculator._run_step = step
    batch = SimpleNamespace(
        num_reqs=1, idx_mapping_np=np.zeros(1, np.int32), decode_graph_eligible=decode
    )

    speculator.dummy_run(batch, {}, torch.zeros(1))

    assert steps == [True] * num_steps


def test_a_producer_in_dp_lockstep_compiles_no_step():
    speculator = _in_dp_lockstep(_speculator(3))
    speculator.strict_kv_producer = True
    passes = []

    def run(name):
        def record(*args, **kwargs):
            passes.append(name)
            return None, "h"

        return record

    speculator._run_first_pass = run("first")
    speculator._run_step = run("step")
    batch = SimpleNamespace(
        num_reqs=1, idx_mapping_np=np.zeros(1, np.int32), decode_graph_eligible=False
    )

    speculator.dummy_run(batch, {}, torch.zeros(1))

    assert passes == ["first"]


def _with_dp_status(speculator: EagleSpeculator, num_reqs: tuple[int, ...]):
    """Rank 0 of a group whose ranks decode `num_reqs` requests; buckets 1, 2
    and 4 with specialized MoE decode."""
    buckets = (1, 2, 4)
    speculator.dp_size, speculator.dp_rank = len(num_reqs), 0
    speculator.dp_status = lambda: DPStatus(
        num_tokens=num_reqs,
        num_reqs=num_reqs,
        is_prefill=(False,) * len(num_reqs),
        is_idle=(False,) * len(num_reqs),
        num_tokens_across_dp=torch.tensor(num_reqs),
    )
    speculator.shape_config = ShapeConfig(
        decode_batch_buckets=buckets,
        find_bucket=lambda n: next(b for b in buckets if b >= n),
        max_num_tokens=64,
        specialized_moe_decode=True,
    )
    return speculator


@pytest.mark.parametrize(("has_moe", "padded"), [(True, 4), (False, 1)])
def test_a_step_pads_to_the_busiest_rank_only_for_a_moe_draft(has_moe, padded):
    speculator = _with_dp_status(_speculator(3), (1, 3))
    speculator.draft_has_moe = has_moe

    num_reqs_padded, kwargs = speculator._step_padding(1)

    assert num_reqs_padded == kwargs["num_padded_tokens"] == padded
    assert kwargs["num_tokens_across_dp"].tolist() == [1, 3]


@pytest.mark.parametrize(("has_moe", "padded"), [(True, 64), (False, 4)])
def test_the_first_pass_of_a_moe_draft_takes_the_target_s_token_dimension(
    has_moe, padded
):
    speculator = _with_dp_status(_speculator(3), (1, 3))
    speculator.draft_has_moe = has_moe
    batch = SimpleNamespace(
        num_reqs_after_padding=4, query_len_after_padding=1, num_tokens_padded=64
    )

    kwargs = speculator._first_pass_dp_kwargs(batch)

    assert kwargs["num_padded_tokens"] == padded


def test_a_d2t_draft_traces_without_reading_its_map(monkeypatch):
    # `d2t` is a host array; read inside the traced graph, Dynamo guards on it
    # as a tensor, which the guard filter the RBLN compile passes cannot take.
    draft = _FakeDraft(torch.tensor([0, 2, 3]))
    monkeypatch.setattr(eagle_module, "load_eagle_model", lambda target, config: draft)
    speculator = _speculator(3)
    speculator.vllm_config = None
    monkeypatch.setattr(speculator_module, "get_layers_from_vllm_config", lambda *a: {})
    speculator.load_model(
        object(),
        lambda fn: torch.compile(
            fn,
            backend="eager",
            fullgraph=True,
            options={"guard_filter_fn": torch.compiler.keep_tensor_guards_unsafe},
        ),
    )
    hidden = torch.zeros(2, 1, 8)
    hidden[0, 0, 4], hidden[1, 0, 7] = 1.0, 1.0

    _, draft_ids = speculator.step(
        torch.zeros(2, 1, dtype=torch.int32),
        torch.zeros(2, 1, dtype=torch.int64),
        hidden,
    )

    assert draft_ids.tolist() == [4, 7]


@pytest.mark.parametrize(
    ("dp_size", "has_moe", "lockstep"),
    [(2, False, False), (2, True, True), (1, True, False)],
)
def test_a_draft_with_fused_moe_runs_in_dp_lockstep(
    monkeypatch, dp_size, has_moe, lockstep
):
    # An MTP draft shares the target checkpoint, so its layer can be a fused
    # MoE -- then its forward joins the DP all-gather and an idle rank has to
    # run it to stay in step. Nothing in a dense draft reads it.
    draft = _FakeDraft()
    moe = mock.Mock(spec=speculator_module.MoERunner)
    modules = (object(), moe) if has_moe else (object(),)
    monkeypatch.setattr(draft, "modules", lambda: iter(modules))
    monkeypatch.setattr(eagle_module, "load_eagle_model", lambda t, c: draft)
    speculator = _speculator(3)
    speculator.vllm_config = None
    monkeypatch.setattr(speculator_module, "get_layers_from_vllm_config", lambda *a: {})
    speculator.dp_size = dp_size

    speculator.load_model(object(), lambda fn: fn)

    assert speculator.draft_has_moe is has_moe
    assert speculator.dp_lockstep is lockstep


@pytest.mark.parametrize("helper", ["first_pass", "step"])
def test_a_dp_pass_without_a_published_status_fails_here(helper):
    # The draft decides from what the step published, so a pass reaching it with
    # nothing published is a caller in the wrong place. Left to the rule it
    # would look like a single rank and quietly size the pass for one.
    speculator = _speculator(3)
    speculator.dp_size = 2
    speculator.dp_status = lambda: None
    with pytest.raises(AssertionError, match="published no status"):
        if helper == "first_pass":
            speculator._first_pass_dp_kwargs(SimpleNamespace())
        else:
            speculator._step_padding(1)


def test_the_detection_rests_on_the_runner_being_a_submodule():
    # The lockstep case above stubs modules() and mocks the runner, so it walks
    # no real module tree. What it cannot see is the structure the detection needs:
    # the runner has to be a module for modules() to reach it, and RBLN's has to
    # be the class the check names. If upstream ever breaks either, a fused-MoE
    # draft reads as dense, an idle rank skips it, and the busy ranks wait on a
    # collective it never joins.
    from vllm_rbln.model_executor.layers.fused_moe.runner.moe_runner import (
        RBLNMoERunner,
    )

    assert issubclass(speculator_module.MoERunner, torch.nn.Module)
    assert issubclass(RBLNMoERunner, speculator_module.MoERunner)


def test_gemma4_drafts_from_each_request_s_last_verified_position():
    # The assistant queries the position a request verified last, with the
    # token after it and the target's hidden state there; a request that
    # sampled nothing drafts nothing.
    from vllm_rbln.v1.worker.spec_decode.gemma4.speculator import Gemma4Speculator

    spec = object.__new__(Gemma4Speculator)
    spec.strict_kv_producer = False
    spec.req_states = RequestState(2, 20, 8, torch.device("cpu"))
    spec.req_states.total_len.np[:] = [12, 7]
    spec.req_states.all_token_ids.np[:] = np.arange(40).reshape(2, 20)
    seen: dict[str, list] = {}

    def run_draft(slots, positions, token_ids, hidden_states):
        seen.update(
            slots=slots.tolist(),
            positions=positions.tolist(),
            token_ids=token_ids.tolist(),
            hidden=hidden_states[:, 0].tolist(),
        )
        return np.array([[5, 6], [7, 8]], dtype=np.int32)

    spec._run_draft = run_draft
    batch = SimpleNamespace(
        num_reqs=2,
        idx_mapping_np=np.array([0, 1]),
        window_offsets_np=np.array([0, 0]),
        num_scheduled_tokens=np.array([3, 3]),
        positions=np.array([[8, 9, 10], [4, 5, 6]]),
        query_len_after_padding=3,
        num_reqs_after_padding=2,
    )
    hidden = torch.arange(6, dtype=torch.float32).view(6, 1)

    drafts = spec.propose(batch, {}, hidden, num_sampled=np.array([2, 0]))

    # Request 0 verified rows 0..1, so drafts from position 9 with token 10.
    assert seen["positions"][0] == 9
    assert seen["token_ids"][0] == 10
    assert seen["hidden"][0] == 1.0
    assert drafts[0].tolist() == [5, 6]
    # Request 1 sampled nothing: its last token, which the scheduler drops.
    assert drafts[1].tolist() == [26, 26]


@pytest.mark.parametrize("lockstep", [False, True])
def test_gemma4_runs_no_draft_on_a_step_that_sampled_nothing(lockstep):
    # The assistant writes no KV, so a mid-prefill chunk has nothing to run
    # for, unless a peer's MoE all-gather waits for this rank's pass.
    from vllm_rbln.v1.worker.spec_decode.gemma4.speculator import Gemma4Speculator

    spec = object.__new__(Gemma4Speculator)
    spec.strict_kv_producer = False
    spec.dp_lockstep = lockstep
    spec.num_speculative_steps = 2
    spec.req_states = RequestState(1, 20, 8, torch.device("cpu"))
    spec.req_states.total_len.np[:] = [7]
    spec.req_states.all_token_ids.np[:] = np.arange(20)
    spec._run_draft = mock.MagicMock(return_value=np.array([[5, 6]], dtype=np.int32))
    batch = SimpleNamespace(
        num_reqs=1,
        idx_mapping_np=np.array([0]),
        window_offsets_np=None,
        num_scheduled_tokens=np.array([3]),
        positions=np.array([[4, 5, 6]]),
        query_len_after_padding=3,
        num_reqs_after_padding=1,
    )

    drafts = spec.propose(batch, {}, torch.zeros(3, 1), num_sampled=np.array([0]))

    assert spec._run_draft.called == lockstep
    assert drafts.tolist() == [[6, 6]]


def test_a_gemma4_producer_runs_no_draft():
    # The assistant writes no KV, so a producer has nothing to hand over.
    from vllm_rbln.v1.worker.spec_decode.gemma4.speculator import Gemma4Speculator

    spec = object.__new__(Gemma4Speculator)
    spec.strict_kv_producer = True
    spec.num_speculative_steps = 2
    spec._run_draft = mock.MagicMock()
    batch = SimpleNamespace(num_reqs=1, idx_mapping_np=np.zeros(1, np.int32))

    drafts = spec.propose(batch, {}, torch.zeros(1, 1), num_sampled=np.array([1]))
    spec.dummy_run(batch, {}, torch.zeros(1, 1))

    assert drafts.tolist() == [[0, 0]]
    spec._run_draft.assert_not_called()


def test_the_one_token_steps_build_only_the_draft_s_groups():
    speculator = _speculator(1)
    draft_layer, target_layer = torch.nn.Linear(1, 1), torch.nn.Linear(1, 1)
    speculator.model = torch.nn.ModuleList([draft_layer])
    speculator.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            static_forward_context={
                "mtp.attn": draft_layer,
                "model.0.attn": target_layer,
            }
        )
    )
    shared = SimpleNamespace(layer_names=["model.0.attn", "mtp.attn"])
    recurrent = SimpleNamespace(layer_names=["model.1.linear_attn"])
    other = SimpleNamespace(layer_names=["model.2.linear_attn"])

    model_state = SimpleNamespace(supports_mm_inputs=False)
    speculator.set_attn(
        [[shared, recurrent], [other]], None, None, None, None, None, model_state
    )

    # A recurrent-state group takes no one-token step; the group lists stay
    # aligned with the block tables.
    assert speculator.attn_groups == [[shared], []]


def _set_attn(speculator, model_state, pp_size=1):
    speculator.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={}),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    speculator.set_attn([], None, None, None, None, None, model_state)


@pytest.mark.parametrize("opted_in", [False, True])
def test_a_draft_taking_the_target_s_embeddings_must_opt_in(opted_in):
    class Draft(torch.nn.Module):
        supports_multimodal_embeddings = True
        supports_rbln_multimodal_embeddings = opted_in

    speculator = _speculator(1)
    speculator.model = Draft()
    model_state = SimpleNamespace(supports_mm_inputs=True)
    if not opted_in:
        with pytest.raises(NotImplementedError, match="supports_rbln_multimodal"):
            _set_attn(speculator, model_state)
        return
    _set_attn(speculator, model_state)
    assert speculator.takes_mm_embeds


def test_a_text_only_draft_drafts_from_the_text_of_a_multimodal_target():
    speculator = _speculator(1)
    speculator.model = torch.nn.Module()
    _set_attn(speculator, SimpleNamespace(supports_mm_inputs=True))
    assert not speculator.takes_mm_embeds


def test_the_draft_takes_the_target_s_m_rope_positions():
    speculator = _speculator(1)
    seen = []

    def get_positions(slots, positions):
        seen.append((slots.tolist(), positions.tolist()))
        return torch.zeros(3, *positions.shape, dtype=torch.int64)

    speculator.model_state = SimpleNamespace(
        rope_state=SimpleNamespace(get_positions=get_positions)
    )
    out = speculator._positions(np.array([1, 0]), np.array([[7], [9]]))

    assert out.shape == (3, 2, 1)
    assert seen == [([1, 0], [[7], [9]])]


def test_multimodal_drafting_is_refused_under_pipeline_parallelism():
    class Draft(torch.nn.Module):
        supports_multimodal_embeddings = True
        supports_rbln_multimodal_embeddings = True

    speculator = _speculator(1)
    speculator.model = Draft()
    with pytest.raises(NotImplementedError, match="pipeline_parallel_size=1"):
        _set_attn(speculator, SimpleNamespace(supports_mm_inputs=True), pp_size=2)


def test_a_multimodal_first_pass_takes_the_target_s_embeddings_where_masked(
    monkeypatch,
):
    class Draft(_FakeDraft):
        def embed_input_ids(self, input_ids):
            return input_ids[..., None].float().expand(-1, -1, 8)

        def __call__(  # type: ignore[override]
            self, *, input_ids, positions, hidden_states, inputs_embeds
        ):
            assert input_ids is None
            self.seen = inputs_embeds
            return hidden_states, hidden_states

    draft = Draft()
    speculator, _ = _loaded(monkeypatch, draft)

    speculator.first_pass(
        torch.tensor([[1, 2, 3]], dtype=torch.int32),
        torch.zeros(1, 3, dtype=torch.int64),
        torch.zeros(1, 3, 8),
        torch.tensor([2], dtype=torch.int32),
        mm_embeds=torch.full((1, 3, 8), 99.0),
        mm_mask=torch.tensor([[[0.0], [1.0], [0.0]]]),
    )

    assert draft.seen[0, :, 0].tolist() == [1.0, 99.0, 3.0]


def _host_passes(monkeypatch, speculator):
    """The passes' host side on the CPU: no forward context, no KV."""
    monkeypatch.setattr(
        tdar_module, "set_forward_context", lambda *a, **k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        tdar_module, "build_kv_cache_forward_context_kwargs", lambda bases: {}
    )
    speculator.input_stager = InputStager(torch.device("cpu"))
    speculator.kv_caches = lambda: SimpleNamespace(bases=None)
    speculator.model_state = SimpleNamespace(rope_state=None)
    speculator.takes_mm_embeds = False
    speculator.vllm_config = None


def test_the_first_pass_feeds_each_position_the_token_after_it(monkeypatch):
    # Request 0's history ends at position 7, request 1's at 4: a position at
    # the end reads the last token. Query length 2 is padded to 3.
    speculator = _speculator(3)
    _host_passes(monkeypatch, speculator)
    states = speculator.req_states
    states.total_len.np[:2] = [8, 5]
    states.all_token_ids.np[0, :8] = np.arange(100, 108)
    states.all_token_ids.np[1, :5] = np.arange(200, 205)
    seen: dict[str, list] = {}

    def first_pass(input_ids, positions, hidden_states, token_indices):
        seen.update(input_ids=input_ids.tolist(), token_indices=token_indices.tolist())
        return "feedback", torch.tensor([4, 5])

    speculator.first_pass = first_pass
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        idx_mapping_np=np.array([0, 1]),
        positions=np.array([[5, 6], [3, 4]]),
        query_len_after_padding=3,
        decode_graph_eligible=True,
    )

    ids, feedback = speculator._run_first_pass(
        batch, {}, torch.zeros(6, 1), np.array([1, 0])
    )

    assert seen["input_ids"] == [[106, 107, 0], [204, 204, 0]]
    # Each request's row in the flattened [2, 3] batch.
    assert seen["token_indices"] == [1, 3]
    assert ids.tolist() == [4, 5] and feedback == "feedback"


@pytest.mark.parametrize("decode", [False, True])
def test_a_multimodal_prefill_first_pass_takes_the_embeddings_one_token_ahead(
    monkeypatch, decode
):
    # Position p of the draft reads token p + 1, so its embeddings are asked
    # one token ahead and staged padded to the layout. A decode step carries
    # no image token and takes none.
    speculator = _speculator(1)
    _host_passes(monkeypatch, speculator)
    speculator.takes_mm_embeds = True
    speculator.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_hidden_size=lambda: 4)
    )
    shifts = []

    def mm_embed_runs(input_batch, shift):
        shifts.append(shift)
        mask = torch.zeros(2, 2, 1)
        mask[1, 0] = 1.0
        return [(1, 0, torch.full((1, 4), 7.0))], mask

    speculator.model_state.mm_embed_runs = mm_embed_runs
    seen: dict[str, torch.Tensor] = {}

    def first_pass(input_ids, positions, hidden_states, token_indices, **mm):
        seen.update(mm)
        return "feedback", torch.tensor([4, 5])

    speculator.first_pass = first_pass
    batch = SimpleNamespace(
        num_reqs=2,
        num_reqs_after_padding=2,
        idx_mapping_np=np.array([0, 1]),
        positions=np.array([[0, 1], [0, 1]]),
        query_len_after_padding=3,
        decode_graph_eligible=decode,
    )

    speculator._run_first_pass(batch, {}, torch.zeros(6, 1), np.array([1, 1]))

    if decode:
        assert shifts == [] and seen == {}
        return
    assert shifts == [1]
    assert seen["mm_mask"][..., 0].tolist() == [[0, 0, 0], [1, 0, 0]]
    assert seen["mm_embeds"][1, 0].tolist() == [7.0] * 4
    assert not seen["mm_embeds"][0].any()


def test_a_step_reads_the_cache_up_to_its_own_position_and_maps_its_drafts(
    monkeypatch,
):
    speculator = _speculator(3, d2t=np.array([0, 5, 5, 10]))
    _host_passes(monkeypatch, speculator)
    seen: dict[str, list] = {}

    def gather(slots, num_reqs, num_computed):
        seen["num_computed"] = num_computed[slots].tolist()

    def build(input_batch, block_tables, attn_groups, kv_caches):
        seen["positions"] = input_batch.positions.tolist()
        return {}

    monkeypatch.setattr(tdar_module, "build_attn_metadata", build)
    monkeypatch.setattr(tdar_module, "stage_attn_metadata", lambda *args: None)
    speculator.block_tables = SimpleNamespace(gather_block_tables=gather)
    speculator.bucketing_manager = SimpleNamespace(find_decode_batch_bucket=lambda n: 4)
    speculator.attn_groups = []

    def step(input_ids, positions, hidden_states):
        seen["input_ids"] = input_ids.view(-1).tolist()
        return "feedback", torch.tensor([1, 3, 0, 0])

    speculator.step = step

    ids, _ = speculator._run_step(
        np.array([1, 0]), np.array([9, 7]), np.array([11, 12]), torch.zeros(2, 4)
    )

    assert seen["num_computed"] == [9, 7]
    assert seen["positions"] == [[9], [7]]
    assert seen["input_ids"] == [11, 12, 0, 0]
    # Mapped before it feeds the next step: 1 + 5, 3 + 10.
    assert ids.tolist() == [6, 13]


def test_gemma4_s_graph_feeds_each_draft_and_hidden_state_to_the_next_step():
    from vllm_rbln.v1.worker.spec_decode.gemma4.speculator import Gemma4Speculator

    seen = []

    class Assistant:
        # Samples its input id + 1; the hidden state it feeds back counts steps.
        def __call__(self, *, input_ids, positions, hidden_states):
            seen.append(hidden_states.view(-1).tolist())
            return input_ids.float().view(-1, 1), hidden_states + 1

        def compute_logits(self, hidden_states):
            ids = hidden_states.view(-1).long() + 1
            return torch.nn.functional.one_hot(ids, 64).float()

    spec = object.__new__(Gemma4Speculator)
    spec.num_speculative_steps = 3
    spec.model = Assistant()
    spec.compile_graphs(lambda fn: fn)

    draft_ids = spec.draft_steps(
        torch.tensor([[30], [31]]),
        torch.zeros(2, 1, dtype=torch.int64),
        torch.zeros(2, 1, 1),
    )

    assert draft_ids.tolist() == [[31, 32, 33], [32, 33, 34]]
    assert seen == [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
