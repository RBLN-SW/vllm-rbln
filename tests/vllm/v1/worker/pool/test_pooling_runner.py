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

"""The RBLN pooling runner's step over the padded RBLN batch, on the host."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.pooler.seqwise import (
    ClassifierPoolerHead,
    LastPool,
    SequencePooler,
)
from vllm.platforms import current_platform
from vllm.pooling_params import PoolingParams
from vllm.v1.pool.late_interaction_runner import LateInteractionRunner
from vllm.v1.pool.metadata import PoolingStates

from vllm_rbln.v1.worker.pool.pooling_runner import RBLNPoolingRunner
from vllm_rbln.v1.worker.states import RequestState

HIDDEN = 2


def _runner(slots, seen):
    def pooler(hidden_states, pooling_metadata):
        seen.append((hidden_states.clone(), pooling_metadata))
        return torch.zeros(len(slots), HIDDEN)

    runner = object.__new__(RBLNPoolingRunner)
    runner.model = SimpleNamespace(pooler=pooler)
    runner.pooling_params = {s: PoolingParams(task="embed") for s in slots}
    runner.pooling_states = {s: PoolingStates() for s in slots}
    runner.prompt_token_ids = {}
    runner.late_interaction_runner = LateInteractionRunner(enable_flash=True)
    return runner


def _batch(num_reqs_padded, query_len_padded, scheduled, computed, slots):
    return SimpleNamespace(
        req_ids=[f"r{s}" for s in slots],
        num_reqs=len(slots),
        num_reqs_after_padding=num_reqs_padded,
        query_len_after_padding=query_len_padded,
        num_scheduled_tokens=np.array(scheduled, dtype=np.int32),
        num_computed_tokens_np=np.array(computed, dtype=np.int32),
        idx_mapping_np=np.array(slots, dtype=np.int64),
    )


def _rows(num_reqs_padded, query_len_padded):
    # Row value = its flat index, so the rows the pooler saw name themselves.
    n = num_reqs_padded * query_len_padded
    return torch.arange(n, dtype=torch.float32)[:, None].expand(n, HIDDEN)


@pytest.mark.parametrize(
    ("computed", "scheduled", "finished"),
    [
        ([0], [5], [True]),  # a whole prompt in one chunk
        ([0], [3], [False]),  # its first chunk
        ([3], [2], [True]),  # its last chunk
    ],
)
def test_a_prefill_pools_its_chunk_s_rows_and_finishes_at_the_prompt(
    computed, scheduled, finished
):
    seen: list = []
    req_states = RequestState(4, 16, 8, torch.device("cpu"))
    req_states.prompt_len.np[2] = 5
    runner = _runner([2], seen)

    _, finished_mask = runner.pool(
        _rows(1, 8),
        _batch(1, 8, scheduled, computed, [2]),
        req_states,
    )

    hidden_states, metadata = seen[0]
    assert hidden_states[:, 0].tolist() == list(range(scheduled[0]))
    assert metadata.prompt_lens.tolist() == [5]
    assert finished_mask == finished


def test_a_decode_shaped_batch_pools_each_request_s_row_not_the_padding():
    seen: list = []
    req_states = RequestState(4, 16, 8, torch.device("cpu"))
    req_states.prompt_len.np[:] = [1, 1, 0, 0]
    runner = _runner([0, 1], seen)

    _, finished_mask = runner.pool(
        _rows(4, 2),
        _batch(4, 2, [1, 1], [0, 0], [0, 1]),
        req_states,
    )

    hidden_states, _ = seen[0]
    # Each request's row leads its padded row of two.
    assert hidden_states[:, 0].tolist() == [0, 2]
    assert finished_mask == [True, True]


def test_a_pooler_that_reads_token_ids_gets_each_request_s_prompt():
    seen: list = []
    req_states = RequestState(4, 16, 8, torch.device("cpu"))
    req_states.prompt_len.np[:] = [0, 3, 2, 0]
    runner = _runner([1, 2], seen)
    for slot in (1, 2):
        runner.pooling_params[slot] = PoolingParams(
            task="embed", requires_token_ids=True
        )
    runner.prompt_token_ids = {1: torch.tensor([5, 6, 7]), 2: torch.tensor([8, 9])}

    runner.pool(_rows(2, 4), _batch(2, 4, [3, 2], [0, 0], [1, 2]), req_states)

    _, metadata = seen[0]
    assert metadata.prompt_token_ids_cpu.tolist() == [[5, 6, 7], [8, 9, 0]]


class _Classifier(torch.nn.Module):
    """As the sequence classification adapter builds one: the score layer
    sits under the pooler's head."""

    is_pooling_model = True

    def __init__(self, vllm_config=None):
        super().__init__()
        self.score = torch.nn.Linear(HIDDEN, 1, bias=False, dtype=torch.float32)
        head = ClassifierPoolerHead(classifier=self.score, head_dtype=torch.float32)
        self.pooler = DispatchPooler(
            {"classify": SequencePooler(pooling=LastPool(), head=head)}
        )

    def embed_input_ids(self, input_ids):
        raise NotImplementedError

    def forward(self, input_ids, positions):
        raise NotImplementedError


@pytest.mark.use_device
def test_a_classifier_under_the_pooler_scores_a_device_output_on_the_host():
    # float32 ops on an RBLN device tensor run at reduced precision.
    device = current_platform.device_type
    model = _Classifier().to(device)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_pooling_task=lambda tasks: "classify", pooler_config=None
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    runner = RBLNPoolingRunner(model, config)
    runner.add_request("r0", 0, PoolingParams(task="classify"), None)
    req_states = RequestState(4, 16, 8, torch.device("cpu"))
    req_states.prompt_len.np[0] = 3
    rows = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [0.0, 0.0]])

    # The warm-up run takes the graph's rows as a step does.
    runner.dummy_pooler_run(rows.to(device))
    pooler_output, finished_mask = runner.pool(
        rows.to(device), _batch(1, 4, [3], [0], [0]), req_states
    )

    assert finished_mask == [True]
    assert pooler_output[0].device.type == "cpu"
    assert torch.equal(pooler_output[0], model.score(rows[2]))
