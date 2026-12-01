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

import numpy as np
import torch
import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.cpu.input_batch import BatchReqState, InputBatch, InputBuffers
from vllm.v1.worker.cpu.standalone_model_runner import sort_batch_req_ids
from vllm.v1.worker.cpu.states import CPURequestState
from vllm.v1.worker.utils import get_uniform_decode_token_count

from vllm_rbln.v1.worker.optimum_input_batch_v2 import (
    get_logits_indices,
    prepare_decode_inputs,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
)


class RBLNOptimumModelRunnerV2:
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.scheduler_config = vllm_config.scheduler_config

        self.device = device

        self.vocab_size = self.model_config.get_vocab_size()
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.decode_query_len = 1
        self.sort_batch_by_length = False

        self.req_states = CPURequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            vocab_size=self.vocab_size,
            device=self.device,
        )
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=device,
        )

    def _remove_request(self, req_id: str) -> bool:
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:  # noqa: SIM103
            return False
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id

            # A reused request ID needs a fresh state for the new prefill tokens.
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        for req_id, num_computed_tokens in zip(reqs.req_ids, reqs.num_computed_tokens):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens

        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len_np,
            out=self.req_states.num_computed_prefill_tokens,
        )

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple[BatchReqState | None, int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, decode_graph_eligible=True
            )

        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(num_tokens_per_req, self.decode_query_len)
        if self.sort_batch_by_length and num_reqs > 1:
            req_indices = [
                self.req_states.req_id_to_index[req_id] for req_id in req_ids
            ]
            if np.all(
                self.req_states.num_computed_prefill_tokens[req_indices]
                >= self.req_states.prefill_len_np[req_indices]
            ):
                total_len = self.req_states.total_len.numpy()
                req_ids.sort(
                    key=lambda req_id: total_len[
                        self.req_states.req_id_to_index[req_id]
                    ],
                    reverse=True,
                )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len_np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
        max_seq_len_np = None

        prefill_runs_as_decode_np = None
        decode_graph_eligible = not has_prefill
        if has_prefill:
            # One new prompt token over existing context runs as a decode.
            num_new_tokens = num_scheduled_tokens
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
            decode_graph_eligible = bool(
                (prefill_runs_as_decode_np | ~is_prefilling_np).all()
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: BatchReqState,
    ) -> InputBatch:
        num_tokens = batch_req_state.num_tokens
        assert num_tokens > 0
        req_ids = batch_req_state.req_ids
        num_reqs = len(req_ids)
        num_scheduled_tokens = batch_req_state.num_scheduled_tokens
        if batch_req_state.has_prefill and num_reqs != 1:
            raise NotImplementedError("Prefill must be scheduled on its own.")
        if not batch_req_state.has_prefill and np.any(num_scheduled_tokens != 1):
            raise NotImplementedError("Decode supports one token per request.")

        is_padding = self.input_buffers.is_padding[:num_tokens]
        if envs.VLLM_MOE_SKIP_PADDING:
            is_padding.fill_(False)

        idx_mapping_np = batch_req_state.idx_mapping_np
        idx_mapping = torch.from_numpy(idx_mapping_np)
        expanded_idx_mapping = idx_mapping
        expanded_local_pos = torch.zeros(
            num_reqs, dtype=torch.int32, device=self.device
        )

        cu_num_logits = torch.arange(
            num_reqs + 1, dtype=torch.int32, device=self.device
        )
        cu_num_logits_np = cu_num_logits.numpy()

        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        query_start_loc_np = query_start_loc.numpy()
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens, out=query_start_loc_np[1:])

        # The +empty wheel omits upstream's compiled CPU batch builders.
        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        if batch_req_state.has_prefill:
            req_state_idx = int(idx_mapping_np[0])
            num_computed = int(num_computed_tokens_np[0])
            prepare_prefill_inputs(
                self.input_buffers.input_ids[:num_tokens],
                self.req_states.next_prefill_tokens[0, req_state_idx],
                self.req_states.all_token_ids[req_state_idx],
                num_computed,
                num_computed + num_tokens,
                int(batch_req_state.prefill_len_np[0]),
            )

        seq_lens = self.input_buffers.seq_lens[:num_reqs]
        prepare_pos_seq_lens(
            num_computed_tokens_np,
            num_scheduled_tokens,
            self.input_buffers.positions[:num_tokens],
            seq_lens,
        )
        logits_indices = get_logits_indices(query_start_loc)
        if not batch_req_state.has_prefill:
            prepare_decode_inputs(
                self.input_buffers.input_ids[:num_tokens],
                self.req_states.last_sampled_tokens,
                idx_mapping,
            )

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            prompt_lens = self.req_states.prompt_len[idx_mapping]

        return InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=(
                batch_req_state.num_computed_prefill_tokens_np
            ),
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=self.input_buffers.input_ids[:num_tokens],
            positions=self.input_buffers.positions[:num_tokens],
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=(
                scheduler_output.has_structured_output_requests
            ),
            prompt_lens=prompt_lens,
        )
