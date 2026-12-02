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

"""The ModelRunnerOutput async scheduling hands back before its tokens exist.

The runner returns one of these instead of a ModelRunnerOutput. MultiprocExecutor
and its subclasses call get_output() on the worker's async output thread, once
the next forward is already in flight.
"""

import threading

import torch
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
)

from vllm_rbln.v1.sample.rbln_rejection_sampler import RBLNRejectionSampler
from vllm_rbln.v1.worker.utils import worker_fail_fast


class AsyncRBLNModelRunnerOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampled_token_ids: torch.Tensor,
        invalid_req_indices: list[int],
        req_ids: list[str],
        placeholder_pos: dict[str, int],
        logprobs_tensors: LogprobsTensors | None,
        vocab_size: int,
        fail_fast: bool,
        rank: int | None = None,
        dp_rank: int | None = None,
    ):
        self.fail_fast = fail_fast
        # Named in the fatal event when get_output() fails on the output thread.
        self.rank = rank
        self.dp_rank = dp_rank
        self._model_runner_output = model_runner_output
        self._invalid_req_indices = invalid_req_indices
        self.req_ids = req_ids
        self.placeholder_pos = placeholder_pos

        # Keep a reference to the device tensor to avoid it being
        # deallocated until we finish copying it to the host.
        self._sampled_token_ids: torch.Tensor | None = sampled_token_ids
        # Start the D2H right behind the sampler, as AsyncGPUModelRunnerOutput
        # does. From get_output() it would queue behind the next forward.
        self._copy_ready_event: torch.Event | None = None
        if sampled_token_ids.is_cpu:
            self._sampled_token_ids_cpu = sampled_token_ids.clone()
        else:
            self._sampled_token_ids_cpu = torch.empty(
                sampled_token_ids.shape,
                dtype=sampled_token_ids.dtype,
                device="cpu",
                pin_memory=True,
            )
            self._sampled_token_ids_cpu.copy_(sampled_token_ids, non_blocking=True)
            self._copy_ready_event = torch.Event(device=sampled_token_ids.device)
            self._copy_ready_event.record()
        # Logprobs ride the same deferral. Only the dense form is free of the
        # tokens: the topk form indexes by the sampled ids, so building it pulls
        # them to the host mid-step and serialises what async just decoupled.
        self._logprobs_tensors = logprobs_tensors
        self._vocab_size = vocab_size
        # The output thread and the runner thread may both ask; the first reads.
        self._resolve_lock = threading.Lock()
        self._resolved: tuple[list[list[int]], LogprobsLists | None] | None = None

    def get_sampled_token_ids_cpu(self) -> torch.Tensor:
        """Wait for the snapshot shared by output handling and token feedback."""
        if self._copy_ready_event is not None:
            self._copy_ready_event.synchronize()
        # Output handling may retain this object after D2H completes.
        self._sampled_token_ids = None
        return self._sampled_token_ids_cpu

    def resolve(self) -> tuple[list[list[int]], LogprobsLists | None]:
        """Each row's valid tokens and the logprobs, read from the snapshot once.

        A row of a rejection sampler output holds the accepted drafts and one more
        token, then placeholders. The caller must not mutate the lists.
        """
        with self._resolve_lock:
            if self._resolved is None:
                tokens = self.get_sampled_token_ids_cpu()
                if tokens.shape[-1] == 1:
                    valid_sampled_token_ids = tokens.tolist()
                    for i in self._invalid_req_indices:
                        valid_sampled_token_ids[i].clear()
                    # tolists() is where the logprobs D2H actually happens.
                    logprobs = (
                        None
                        if self._logprobs_tensors is None
                        else self._logprobs_tensors.tolists()
                    )
                else:
                    valid_sampled_token_ids, logprobs = (
                        RBLNRejectionSampler.parse_output(
                            tokens,
                            self._vocab_size,
                            self._invalid_req_indices,
                            logprobs_tensors=self._logprobs_tensors,
                        )
                    )
                self._resolved = (valid_sampled_token_ids, logprobs)
            return self._resolved

    @worker_fail_fast
    def get_output(self) -> ModelRunnerOutput:
        """Wait for the sampled tokens on the host and return a ModelRunnerOutput.

        Blocks until the copy finishes; the executor decides which thread calls it.
        """
        valid_sampled_token_ids, logprobs = self.resolve()
        output = self._model_runner_output
        # The scheduler trims a stopped request's list in place.
        output.sampled_token_ids = [list(ids) for ids in valid_sampled_token_ids]
        if logprobs is not None:
            output.logprobs = logprobs
        return output
