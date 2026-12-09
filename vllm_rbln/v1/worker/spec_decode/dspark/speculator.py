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
"""The DSpark speculator: the DFlash one, with upstream's Markov head drafting
the block's tokens left to right inside the query pass.

Each predicting row's draft takes the head's bias from the token drafted
before it, starting from the sampled token. With `sample_from_anchor`, the
default, the query is `num_speculative_tokens` long and every row predicts the
next token; otherwise it is DFlash's block. Drafting is greedy.
"""

from collections.abc import Callable
from typing import Any

import torch

from vllm_rbln.v1.worker.spec_decode.dflash.speculator import DFlashSpeculator


class DSparkSpeculator(DFlashSpeculator):
    def load_draft_model(
        self, target_model: torch.nn.Module, target_attn_layer_names: set[str]
    ) -> torch.nn.Module:
        hf_config = self.speculative_config.draft_model_config.hf_config
        if getattr(hf_config, "dspark_draft_topk", None) is not None:
            raise NotImplementedError(
                "dspark_draft_topk is not supported on RBLN: the Markov head "
                "biases the whole draft vocabulary."
            )
        # DFlash's loader: upstream's DSpark one reads the target language
        # model's `.model`, which Muse-Glimmer's does not have. For a Qwen3
        # drafter the two differ otherwise only in DeepSeek-V4 and EPLB setup.
        return super().load_draft_model(target_model, target_attn_layer_names)

    def compile_graphs(self, compile_graph: Callable[[Any], Any]) -> None:
        # The query pass maps the drafts to the target vocabulary: the Markov
        # head embeds each one for the next.
        self.d2t = None
        super().compile_graphs(compile_graph)

    def _query_len(self) -> int:
        hf_config = self.speculative_config.draft_model_config.hf_config
        if getattr(hf_config, "sample_from_anchor", True):
            return self.num_speculative_steps
        return super()._query_len()

    def _draft_tokens(
        self, input_ids: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """The predicting rows' drafts, a request's in order, each argmax over
        the draft logits plus the Markov bias of the draft before it."""
        model = self.model
        num_steps = self.num_speculative_steps
        logits = model.compute_draft_logits(hidden_states)
        logits = logits.view(-1, num_steps, logits.shape[-1])
        prev = input_ids.reshape(logits.shape[0], -1)[:, 0]
        drafts = []
        for step in range(num_steps):
            bias = model.markov_bias(model.markov_embed(prev))
            prev = model.map_draft_to_target(
                torch.ops.rbln.argmax(logits[:, step] + bias)
            )
            drafts.append(prev)
        return torch.stack(drafts, dim=1)
