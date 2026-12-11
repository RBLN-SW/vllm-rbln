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
"""The step output `sample_tokens` hands back before its tokens reach the host:
upstream's `gpu/async_utils.AsyncOutput`, with an event in place of its copy
stream. The executor calls `get_output()`, under asynchronous scheduling once
the next forward is already in flight."""

import numpy as np
import torch
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_rbln.v1.worker.spec_decode.rbln_rejection_sampler import (
    PLACEHOLDER_TOKEN_ID,
)
from vllm_rbln.v1.worker.utils import worker_fail_fast


class AsyncOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampler_output: SamplerOutput,
        # None when the sampler left its output on the device without reading
        # it: the tokens then end at the first placeholder of each row.
        num_sampled_tokens: np.ndarray | None,
        *,
        fail_fast: bool,
        rank: int,
        dp_rank: int,
    ):
        self.model_runner_output = model_runner_output
        # Holds the device tensors until their copies finish.
        self.sampler_output = sampler_output
        self.num_sampled_tokens = num_sampled_tokens
        # Named by worker_fail_fast when get_output() fails on the output thread.
        self.fail_fast = fail_fast
        self.rank = rank
        self.dp_rank = dp_rank

        # Started right behind the sampler: from get_output() it would queue
        # behind the next forward.
        sampled = sampler_output.sampled_token_ids
        self._sampled_cpu = torch.empty(
            sampled.shape, dtype=sampled.dtype, device="cpu", pin_memory=True
        )
        self._sampled_cpu.copy_(sampled, non_blocking=True)
        self._copy_event = torch.Event(device=sampled.device)
        self._copy_event.record()

    def sampled_token_ids(self) -> np.ndarray:
        """[num_reqs, 1] sampled token ids, once they reach the host; with
        drafts verified, [num_reqs, num_speculative_tokens + 1]."""
        self._copy_event.synchronize()
        return self._sampled_cpu.numpy()

    def num_sampled(self) -> np.ndarray:
        """[num_reqs] the tokens each request sampled."""
        if self.num_sampled_tokens is None:
            valid = self.sampled_token_ids() != PLACEHOLDER_TOKEN_ID
            self.num_sampled_tokens = valid.sum(axis=1, dtype=np.int32)
        return self.num_sampled_tokens

    @worker_fail_fast
    def get_output(self) -> ModelRunnerOutput:
        output = self.model_runner_output
        output.sampled_token_ids = [
            tokens[:n]
            for tokens, n in zip(
                self.sampled_token_ids().tolist(),
                self.num_sampled().tolist(),
                strict=True,
            )
        ]
        # The rest copies here, on the executor's thread, off the step's path.
        sampler_output = self.sampler_output
        if sampler_output.logprobs_tensors is not None:
            output.logprobs = sampler_output.logprobs_tensors.tolists()
        if sampler_output.num_nans is not None:
            output.num_nans_in_logits = dict(
                zip(output.req_ids, sampler_output.num_nans.tolist())
            )
        if sampler_output.sampling_mask_tensors is not None:
            output.sampling_masks = sampler_output.sampling_mask_tensors.tolists(
                self.num_sampled()
            )
        return output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.model_runner_output.kv_connector_output
