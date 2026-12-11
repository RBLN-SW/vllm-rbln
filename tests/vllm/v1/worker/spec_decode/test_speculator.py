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
from unittest import mock

import numpy as np
import pytest
import torch

import vllm_rbln.v1.worker.spec_decode.eagle.speculator as eagle_module
import vllm_rbln.v1.worker.spec_decode.speculator as speculator_module
from tests.vllm.v1.worker.spec_decode.utils import (
    FakeDraft,
    load_speculator,
    make_speculator,
    with_dp_status,
)


def test_draft_ids_map_into_target_space_by_their_offset():
    d2t = np.array([0, 5, 5, 10])
    speculator = make_speculator(1, d2t=d2t)
    draft_logits = torch.tensor([[0.0, 3.0, 1.0, 0.0], [0.0, 0.0, 1.0, 4.0]])

    mapped = speculator._to_target_ids(draft_logits.argmax(-1), 2)

    # Upstream's scatter into the target vocabulary picks the same tokens.
    target = torch.full((2, 16), float("-inf"))
    target[:, torch.arange(4) + torch.from_numpy(d2t)] = draft_logits
    assert mapped.tolist() == target.argmax(-1).tolist() == [6, 13]


def test_load_model_keeps_the_draft_s_vocab_map_on_the_host(monkeypatch):
    speculator, _ = load_speculator(monkeypatch, FakeDraft(torch.tensor([0, 2, 3])))

    # Mapped on the host, after the graph's argmax.
    assert isinstance(speculator.d2t, np.ndarray)
    assert speculator.d2t.tolist() == [0, 2, 3]


@pytest.mark.parametrize(("has_moe", "padded"), [(True, 4), (False, 1)])
def test_a_step_pads_to_the_busiest_rank_only_for_a_moe_draft(has_moe, padded):
    speculator = with_dp_status(make_speculator(3), (1, 3))
    speculator.draft_has_moe = has_moe

    num_reqs_padded, kwargs = speculator._step_padding(1)

    assert num_reqs_padded == kwargs["num_padded_tokens"] == padded
    assert kwargs["num_tokens_across_dp"].tolist() == [1, 3]


def test_an_unfiltered_dense_draft_still_requires_the_published_request_count():
    speculator = with_dp_status(make_speculator(3), (2, 1))
    speculator.draft_has_moe = False

    with pytest.raises(AssertionError, match="reported 2 requests, running 1"):
        speculator._step_padding(1)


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
    draft = FakeDraft()
    moe = mock.Mock(spec=speculator_module.MoERunner)
    modules = (object(), moe) if has_moe else (object(),)
    monkeypatch.setattr(draft, "modules", lambda: iter(modules))
    monkeypatch.setattr(eagle_module, "load_eagle_model", lambda t, c: draft)
    speculator = make_speculator(3)
    speculator.vllm_config = None
    monkeypatch.setattr(speculator_module, "get_layers_from_vllm_config", lambda *a: {})
    speculator.dp_size = dp_size

    speculator.load_model(object(), lambda fn: fn)

    assert speculator.draft_has_moe is has_moe
    assert speculator.dp_lockstep is lockstep


def test_a_dp_step_without_a_published_status_fails_here():
    # The draft decides from what the step published, so a pass reaching it with
    # nothing published is a caller in the wrong place. Left to the rule it
    # would look like a single rank and quietly size the pass for one.
    speculator = make_speculator(3)
    speculator.dp_size = 2
    speculator.dp_status = lambda: None
    with pytest.raises(AssertionError, match="published no status"):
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


def test_the_one_token_steps_build_only_the_draft_s_groups():
    speculator = make_speculator(1)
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

    speculator = make_speculator(1)
    speculator.model = Draft()
    model_state = SimpleNamespace(supports_mm_inputs=True)
    if not opted_in:
        with pytest.raises(NotImplementedError, match="supports_rbln_multimodal"):
            _set_attn(speculator, model_state)
        return
    _set_attn(speculator, model_state)
    assert speculator.takes_mm_embeds


def test_a_text_only_draft_drafts_from_the_text_of_a_multimodal_target():
    speculator = make_speculator(1)
    speculator.model = torch.nn.Module()
    _set_attn(speculator, SimpleNamespace(supports_mm_inputs=True))
    assert not speculator.takes_mm_embeds


def test_multimodal_drafting_is_refused_under_pipeline_parallelism():
    class Draft(torch.nn.Module):
        supports_multimodal_embeddings = True
        supports_rbln_multimodal_embeddings = True

    speculator = make_speculator(1)
    speculator.model = Draft()
    with pytest.raises(NotImplementedError, match="pipeline_parallel_size=1"):
        _set_attn(speculator, SimpleNamespace(supports_mm_inputs=True), pp_size=2)
