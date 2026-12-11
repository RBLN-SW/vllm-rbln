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

"""Models upstream serves through its Transformers modeling backend: the HF
module with vLLM's linears, embeddings and attention in place of its own.

Upstream hangs a vLLM `Attention` on each HF attention module; here those are
RBLN's. Upstream's forward takes one flat request and drops the batch axis on
the way out; the runner batches [num_reqs, query_len], so the forward here
keeps it.
"""

import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models import transformers
from vllm.sequence import IntermediateTensors

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class TransformersForCausalLM(transformers.TransformersForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for module in self.model.modules():
            if type(module) is Attention:
                module.__class__ = RBLNAttention
        # The runner marks the decoder layers of the module naming its range.
        self.model.start_layer, self.model.end_layer = self._pp_indices()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        if not self.pp_group.is_first_rank:
            assert intermediate_tensors is not None
            input_ids = None
            inputs_embeds = intermediate_tensors["hidden_states"]
        if input_ids is not None and inputs_embeds is not None:
            input_ids = None
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            position_ids=positions,
            return_dict=False,
            **self._output_aux_hidden_states_kwargs,
            **kwargs,
        )
        hidden_states = outputs[0]
        if not self.pp_group.is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states})
        if self._output_aux_hidden_states_kwargs:
            return hidden_states, [x[0] for x in outputs[1:]]
        return hidden_states
