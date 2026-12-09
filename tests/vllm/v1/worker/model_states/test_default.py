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

import numpy as np
import pytest
import torch

from tests.vllm.v1.worker.utils import EncoderGraphModel, MultimodalStub
from vllm_rbln.v1.worker.model_states.default import DefaultModelState


def _mm_prefix_row_ends(monkeypatch, mm_features, batch):
    """The row ends `DefaultModelState.prepare_attn` hands the builders."""
    import vllm_rbln.v1.worker.model_states.default as default
    from vllm_rbln.v1.worker.model_states.default import DefaultModelState

    built: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        default,
        "build_attn_metadata",
        lambda *args: built.setdefault("row_ends", args[4]["mm_prefix_row_ends"]),
    )
    state = object.__new__(DefaultModelState)
    state.supports_mm_inputs = True
    state.model_config = SimpleNamespace(is_mm_prefix_lm=True)
    state.encoder_cache = SimpleNamespace(mm_features={"r": mm_features})
    state.prepare_attn(batch, (), [], None)
    return built["row_ends"]


def _mm_batch(
    num_computed: int, num_scheduled: int, padded: int, req_id: str = "r"
) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=1,
        req_ids=[req_id],
        num_computed_tokens_np=np.array([num_computed]),
        num_scheduled_tokens=np.array([num_scheduled]),
        query_len_after_padding=padded,
        decode_graph_eligible=False,
    )


def test_an_image_s_rows_read_to_the_end_of_its_range(monkeypatch):
    image = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(extract_embeds_range=lambda: [(10, 13)]),
    )

    # The step covers tokens 8..15 of the prompt, the image 10..13.
    row_ends = _mm_prefix_row_ends(monkeypatch, [image], _mm_batch(8, 8, 16))

    assert row_ends.tolist() == [0, 1, 5, 5, 5, 5, 6, 7, *range(8, 16)]


def test_a_warm_up_prefill_reads_each_row_to_itself(monkeypatch):
    row_ends = _mm_prefix_row_ends(
        monkeypatch, [], _mm_batch(0, 8, 8, req_id="_dummy_req_0")
    )

    assert row_ends.tolist() == list(range(8))


def test_a_range_split_across_two_steps_is_refused(monkeypatch):
    image = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(extract_embeds_range=lambda: [(6, 9)]),
    )
    with pytest.raises(AssertionError, match="straddles"):
        _mm_prefix_row_ends(monkeypatch, [image], _mm_batch(0, 8, 8))


def test_an_m_rope_warm_up_batch_compiles_positions_of_every_axis():
    from vllm_rbln.v1.worker.mm.rope import RopeState

    state = object.__new__(DefaultModelState)
    state.rope_state = RopeState(num_dims=3, max_num_reqs=2)

    assert state.prepare_dummy_inputs(2, 8)["positions"].shape == (3, 2, 4)


def test_the_staged_mm_rows_follow_the_gathered_mask():
    state = object.__new__(DefaultModelState)
    state.model_config = SimpleNamespace(dtype=torch.bfloat16)
    first, second = torch.ones(2, 4), torch.full((3, 4), 2.0)
    mask = torch.tensor([0, 1, 1, 0, 0, 1, 1, 1], dtype=torch.bool)
    state.execute_mm_encoder = lambda scheduled: None
    state.gather_mm_embeddings = lambda batch, shift: ([first, second], mask)
    batch = SimpleNamespace(
        num_reqs=1, num_scheduled_tokens=np.array([8]), input_ids=np.zeros((1, 8))
    )

    rows, mm_mask = state.prepare_mm_embeds({}, batch)

    assert [(req, start, run.tolist()) for req, start, run in rows] == [
        (0, 1, first.tolist()),
        (0, 5, second.tolist()),
    ]
    assert mm_mask.dtype == torch.bfloat16
    assert mm_mask.view(-1).tolist() == mask.float().tolist()


def test_a_drafter_lookahead_into_an_unencoded_image_takes_token_embeddings():
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

    def image(identifier, offset):
        return SimpleNamespace(
            identifier=identifier,
            modality="image",
            mm_position=PlaceholderRange(offset=offset, length=64),
        )

    # The chunk ends right before the second image, which the scheduler left
    # unencoded when the encoder budget rolled the drafter's shift back.
    encoder_runner = object.__new__(EncoderRunner)
    encoder_runner.encoder_cache = SimpleNamespace(
        mm_features={"r": [image("img0", 64), image("img1", 128)]},
        encoder_outputs={"img0": torch.zeros(64, 8)},
    )
    encoder_runner.is_realtime = False
    state = object.__new__(DefaultModelState)
    state.encoder_runner = encoder_runner
    batch = SimpleNamespace(
        req_ids=["r"],
        num_scheduled_tokens=np.array([128]),
        prefill_len_np=np.array([256]),
        num_computed_tokens_np=np.array([0]),
    )

    embeds, mask = state.gather_mm_embeddings(batch, 1)

    assert len(embeds) == 1
    assert int(mask.sum()) == 64


@pytest.mark.parametrize(
    "model, first_rank, built",
    [
        (EncoderGraphModel([16, 32]), True, True),
        # A later stage owns no encoder.
        (EncoderGraphModel([16, 32]), False, False),
        # Its image and video limits are 0: no vision tower to run.
        (EncoderGraphModel([]), True, False),
        (MultimodalStub(), True, False),
    ],
)
def test_upstream_s_encoder_runner_takes_the_encoder_graph_manager(
    monkeypatch, model, first_rank, built
):
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    import vllm_rbln.v1.worker.model_states.interface as interface
    from vllm_rbln.v1.worker.model_states.default import DefaultModelState

    monkeypatch.setattr(
        interface, "get_pp_group", lambda: SimpleNamespace(is_first_rank=first_rank)
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_inputs_embeds_size=lambda: 8, uses_mrope=False
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
        is_mm_encoder_only=False,
    )

    state = DefaultModelState(vllm_config, model, EncoderCache(), torch.device("cpu"))

    manager = state.encoder_graph_manager
    assert (manager is not None) == built
    assert state.encoder_runner.cudagraph_manager is manager
    if built:
        assert manager.token_budgets == [16, 32]


@pytest.mark.parametrize("on_host, staged_on", [(True, "cpu"), (False, "meta")])
def test_an_encoder_without_an_npu_stages_its_inputs_on_the_host(
    monkeypatch, on_host, staged_on
):
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    import vllm_rbln.v1.worker.model_states.interface as interface
    from vllm_rbln.v1.worker.model_states.default import DefaultModelState

    monkeypatch.setattr(
        interface, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
    )
    monkeypatch.setattr(interface, "mm_encoder_on_host", lambda config: on_host)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_inputs_embeds_size=lambda: 8, uses_mrope=False
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
    )

    # "meta" stands in for the NPU the instance would otherwise stage on.
    state = DefaultModelState(
        vllm_config, EncoderGraphModel([16]), EncoderCache(), torch.device("meta")
    )

    manager = state.encoder_graph_manager
    assert manager is not None
    assert manager.input_buffers.device == torch.device(staged_on)


def test_a_range_a_prefix_hit_resumed_reads_to_its_end(monkeypatch):
    image = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(extract_embeds_range=lambda: [(5, 14)]),
    )

    # The hit ended at 9, inside the image's 5..14.
    row_ends = _mm_prefix_row_ends(monkeypatch, [image], _mm_batch(9, 8, 16))

    assert row_ends[:8].tolist() == [5] * 6 + [6, 7]
