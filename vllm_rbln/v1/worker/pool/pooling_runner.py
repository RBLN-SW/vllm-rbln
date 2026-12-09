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
from torch import nn
from vllm.config import VllmConfig
from vllm.v1.outputs import PoolerOutput
from vllm.v1.pool.metadata import PoolingMetadata
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner

from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.states import RequestState


class RBLNPoolingRunner(PoolingRunner):
    """Upstream's pooling runner over the RBLN batch: the pooler runs on the
    host, over the request rows of the [num_reqs_padded, query_len_padded]
    output and the step's metadata built there."""

    def __init__(self, model: nn.Module, vllm_config: VllmConfig):
        super().__init__(model, vllm_config)
        # The head is where upstream asks for float32, and a float32 op on an
        # RBLN device tensor runs at reduced precision: a normalized embedding
        # comes out off unit norm. The layers under the pooler go with it;
        # DispatchPooler keeps its poolers in a plain mapping, which
        # nn.Module.to() does not follow.
        pooler = self.model.pooler
        for module in (pooler, *getattr(pooler, "poolers_by_task", {}).values()):
            module.to("cpu")

    def dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        super().dummy_pooler_run(hidden_states.cpu())

    def pool(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> tuple[PoolerOutput, list[bool]]:
        num_reqs = input_batch.num_reqs
        num_scheduled = input_batch.num_scheduled_tokens
        # Each request's rows lead its row of the padded output.
        rows = hidden_states.view(
            input_batch.num_reqs_after_padding,
            input_batch.query_len_after_padding,
            -1,
        )
        hidden_states = torch.cat(
            [rows[i, :n].cpu() for i, n in enumerate(num_scheduled.tolist())]
        )
        slots = input_batch.idx_mapping_np
        pooling_params = [self.pooling_params[i] for i in slots.tolist()]
        prompt_lens = torch.from_numpy(req_states.prompt_len.np[slots].copy())
        prompt_token_ids_cpu = None
        if any(params.requires_token_ids for params in pooling_params):
            prompt_token_ids_cpu = torch.zeros(
                num_reqs, int(prompt_lens.max()), dtype=torch.int64
            )
            for i, slot in enumerate(slots.tolist()):
                if (token_ids := self.prompt_token_ids.get(slot)) is not None:
                    prompt_token_ids_cpu[i, : token_ids.numel()] = token_ids
        pooling_metadata = PoolingMetadata(
            prompt_lens=prompt_lens,
            prompt_token_ids=None,
            prompt_token_ids_cpu=prompt_token_ids_cpu,
            pooling_params=pooling_params,
            pooling_states=[self.pooling_states[i] for i in slots.tolist()],
        )
        seq_lens = input_batch.num_computed_tokens_np + num_scheduled
        pooling_metadata.build_pooling_cursor(
            num_scheduled.astype(np.int32),
            torch.from_numpy(seq_lens.astype(np.int32)),
            device=hidden_states.device,
        )
        pooler_output = self.model.pooler(hidden_states, pooling_metadata)
        finished_mask = pooling_metadata.get_pooling_cursor().get_finished_mask()
        pooler_output = self.late_interaction_runner.postprocess_pooler_output(
            raw_pooler_output=pooler_output,
            pooling_params=pooling_params,
            req_ids=input_batch.req_ids,
            finished_mask=finished_mask,
        )
        return pooler_output, finished_mask
