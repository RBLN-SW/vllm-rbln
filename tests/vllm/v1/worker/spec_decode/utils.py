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

"""Builders for the draft-model speculator tests: an EAGLE speculator, the
thinnest target-dependent one, with its compiled graphs stubbed out."""

import torch

import vllm_rbln.v1.worker.spec_decode.eagle.speculator as eagle_module
import vllm_rbln.v1.worker.spec_decode.speculator as speculator_module
from vllm_rbln.v1.worker.dp_utils import DPStatus, ShapeConfig
from vllm_rbln.v1.worker.spec_decode.eagle.speculator import EagleSpeculator
from vllm_rbln.v1.worker.states import RequestState


def make_speculator(k: int, max_model_len: int = 64, d2t=None) -> EagleSpeculator:
    speculator = object.__new__(EagleSpeculator)
    speculator.num_speculative_steps = k
    speculator.strict_kv_producer = False
    speculator.max_model_len = max_model_len
    speculator.req_states = RequestState(2, max_model_len, 8, torch.device("cpu"))
    speculator.d2t = d2t
    speculator.dp_size = 1
    speculator.dp_lockstep = False
    return speculator


class FakeDraft:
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


def load_speculator(monkeypatch, draft: FakeDraft) -> tuple[EagleSpeculator, list]:
    """A speculator whose graphs are the plain functions `load_model` built."""
    monkeypatch.setattr(eagle_module, "load_eagle_model", lambda target, config: draft)
    speculator = make_speculator(3)
    speculator.vllm_config = None
    monkeypatch.setattr(speculator_module, "get_layers_from_vllm_config", lambda *a: {})
    compiled = []

    def compile_graph(fn):
        compiled.append(fn)
        return fn

    speculator.load_model(object(), compile_graph)
    return speculator, compiled


def with_dp_status(speculator: EagleSpeculator, num_reqs: tuple[int, ...]):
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
