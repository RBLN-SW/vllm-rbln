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

import numpy as np
import pytest
import torch

import vllm_rbln.v1.worker.spec_decode.eagle.speculator as eagle_module
import vllm_rbln.v1.worker.spec_decode.speculator as speculator_module
import vllm_rbln.v1.worker.spec_decode.target_dependent_ar.speculator as tdar_module
from tests.vllm.v1.worker.spec_decode.utils import (
    FakeDraft,
    load_speculator,
    make_speculator,
    with_dp_status,
)
from vllm_rbln.v1.worker.input_stager import InputStager
from vllm_rbln.v1.worker.spec_decode.eagle.speculator import EagleSpeculator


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


def test_each_step_is_fed_the_previous_step_s_draft_and_hidden_states():
    drafts, fed = _propose(make_speculator(3), [[5, 6], [7, 8]], [2, 2], [0, 0])

    # Each request drafts from its last verified row, 1.
    assert drafts == [[11, 12, 13], [11, 12, 13]]
    assert fed == [
        ([7, 9], [11, 11], "h0"),
        ([8, 10], [12, 12], "h1"),
    ]


def test_a_request_drafts_from_the_last_row_it_verified():
    # Window offsets 0 and 2: the second request's window shifted back by two.
    drafts, fed = _propose(
        make_speculator(2), [[5, 6, 7, 8], [3, 4, 5, 6]], [1, 2], [0, 2]
    )

    # Rows 0 and 2 + 2 - 1, at positions 5 and 6; the steps run one past.
    assert [d[0] for d in drafts] == [10, 13]
    assert fed[0][0] == [6, 7]


def test_a_prefill_chunk_drafts_from_its_last_scheduled_row():
    # No verification window: rows 0-2 were scheduled, row 2 at position 7.
    drafts, fed = _propose(make_speculator(2), [[5, 6, 7]], [1])

    assert drafts == [[12, 13]]
    assert fed[0][0] == [8]


def test_a_step_never_runs_past_the_last_position():
    _, fed = _propose(make_speculator(3, max_model_len=8), [[5, 6]], [2], [0])

    assert [positions for positions, _, _ in fed] == [[7], [7]]


def test_a_request_that_sampled_nothing_repeats_its_last_token():
    speculator = make_speculator(3)
    speculator.req_states.all_token_ids.np[0, :4] = [1, 2, 3, 42]
    speculator.req_states.total_len.np[0] = 4

    drafts, fed = _propose(speculator, [[0, 1], [5, 6]], [0, 2], [0, 0])

    assert drafts[0] == [42, 42, 42]
    assert drafts[1] == [11, 12, 13]
    assert len(fed) == 2


def test_one_speculative_token_runs_no_step():
    drafts, fed = _propose(make_speculator(1), [[5, 6]], [2], [0])

    assert drafts == [[11]]
    assert fed == []


def test_load_model_compiles_the_first_pass_and_the_one_token_step(monkeypatch):
    speculator, compiled = load_speculator(monkeypatch, FakeDraft())

    assert compiled == [speculator.first_pass, speculator.step]


def test_the_first_pass_keeps_each_request_s_row_and_argmaxes_in_the_graph(
    monkeypatch,
):
    draft = FakeDraft(torch.tensor([0, 2, 3]))
    speculator, _ = load_speculator(monkeypatch, draft)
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
    draft = FakeDraft()
    speculator, _ = load_speculator(monkeypatch, draft)
    hidden = torch.zeros(2, 1, 8)
    hidden[0, 0, 4], hidden[1, 0, 7] = 1.0, 1.0

    feedback, draft_ids = speculator.step(
        torch.zeros(2, 1, dtype=torch.int32),
        torch.zeros(2, 1, dtype=torch.int64),
        hidden,
    )

    assert draft_ids.tolist() == [4, 7]
    assert torch.equal(feedback, hidden.view(2, 8) + 1000)


class _FakeMTPDraft(FakeDraft):
    """An MTP draft: its head is its layer's shared head, which only its
    `compute_logits` reaches; its logits are the negated hidden states."""

    def __init__(self) -> None:
        super().__init__()
        del self.lm_head

    def compute_logits(self, hidden_states):
        return -hidden_states


def test_an_mtp_draft_drafts_through_its_own_logits(monkeypatch):
    speculator, _ = load_speculator(monkeypatch, _FakeMTPDraft())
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
    speculator = make_speculator(3)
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
    speculator = _in_dp_lockstep(make_speculator(3))

    _, fed = _propose(speculator, [[5, 6]], [0], [0])

    assert len(fed) == 2


@pytest.mark.parametrize(("k", "decode", "num_steps"), [(3, False, 2), (1, True, 0)])
def test_in_dp_lockstep_the_dummy_runs_the_steps_a_busy_rank_runs(k, decode, num_steps):
    speculator = _in_dp_lockstep(make_speculator(k))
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
    speculator = make_speculator(3)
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
    speculator = _in_dp_lockstep(make_speculator(3))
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


@pytest.mark.parametrize(("has_moe", "padded"), [(True, 64), (False, 4)])
def test_the_first_pass_of_a_moe_draft_takes_the_target_s_token_dimension(
    has_moe, padded
):
    speculator = with_dp_status(make_speculator(3), (1, 3))
    speculator.draft_has_moe = has_moe
    batch = SimpleNamespace(
        num_reqs_after_padding=4, query_len_after_padding=1, num_tokens_padded=64
    )

    kwargs = speculator._first_pass_dp_kwargs(batch)

    assert kwargs["num_padded_tokens"] == padded


def test_a_d2t_draft_traces_without_reading_its_map(monkeypatch):
    # `d2t` is a host array; read inside the traced graph, Dynamo guards on it
    # as a tensor, which the guard filter the RBLN compile passes cannot take.
    draft = FakeDraft(torch.tensor([0, 2, 3]))
    monkeypatch.setattr(eagle_module, "load_eagle_model", lambda target, config: draft)
    speculator = make_speculator(3)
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


def test_a_dp_first_pass_without_a_published_status_fails_here():
    speculator = make_speculator(3)
    speculator.dp_size = 2
    speculator.dp_status = lambda: None
    with pytest.raises(AssertionError, match="published no status"):
        speculator._first_pass_dp_kwargs(SimpleNamespace())


def test_the_draft_takes_the_target_s_m_rope_positions():
    speculator = make_speculator(1)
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


def test_a_multimodal_first_pass_takes_the_target_s_embeddings_where_masked(
    monkeypatch,
):
    class Draft(FakeDraft):
        def embed_input_ids(self, input_ids):
            return input_ids[..., None].float().expand(-1, -1, 8)

        def __call__(  # type: ignore[override]
            self, *, input_ids, positions, hidden_states, inputs_embeds
        ):
            assert input_ids is None
            self.seen = inputs_embeds
            return hidden_states, hidden_states

    draft = Draft()
    speculator, _ = load_speculator(monkeypatch, draft)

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
    speculator = make_speculator(3)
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
    speculator = make_speculator(1)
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
    speculator = make_speculator(3, d2t=np.array([0, 5, 5, 10]))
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
