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

"""DSpark's parallel backbone and sequential greedy Markov head on RBLN."""

import torch
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

from vllm_rbln.v1.worker.spec_decode.dflash.speculator import DFlashSpeculator


class DSparkSpeculator(DFlashSpeculator):
    def load_draft_model(self, target_model, target_attn_layer_names):
        if self.speculative_config.enable_adaptive_verification:
            raise NotImplementedError(
                "DSpark adaptive verification is not supported on RBLN."
            )
        hf_config = self.speculative_config.draft_model_config.hf_config
        if getattr(hf_config, "dspark_draft_topk", None) is not None:
            raise NotImplementedError("DSpark top-k drafting is not supported on RBLN.")
        self.sample_from_anchor = getattr(hf_config, "sample_from_anchor", True)
        if hasattr(target_model, "get_language_model"):
            language_model = target_model.get_language_model()
            if not hasattr(language_model, "model"):
                loader_target = torch.nn.Module()
                loader_target.model = language_model
                loader_target.lm_head = get_target_lm_head(target_model, language_model)
                target_model = loader_target
        # DSpark retains the checkpoint's RoPE; the DFlash loader may share
        # the target's embedding/head, but has different RoPE setup.
        model = load_dspark_model(target_model, self.vllm_config)
        self._validate_draft_model(model)
        return model

    def _draft_token_ids(self, hidden_states, input_ids):
        logits = self.model.compute_draft_logits(hidden_states).view(
            input_ids.shape[0], self.num_speculative_steps, -1
        )
        previous = input_ids[:, 0]
        drafts = []
        for step in range(self.num_speculative_steps):
            bias = self.model.markov_bias(self.model.markov_embed(previous))
            draft_id = torch.ops.rbln.argmax(logits[:, step] + bias)
            drafts.append(draft_id)
            previous = self.model.map_draft_to_target(draft_id)
        # The shared host path maps the returned draft ids once more for the
        # scheduler; Markov conditioning above always uses target ids.
        return torch.stack(drafts, dim=1).reshape(-1)
