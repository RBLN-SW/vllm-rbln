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

from typing import Any

import torch
import torch.nn as nn

from vllm_rbln.v1.worker.model_states.default import DefaultModelState


class Qwen3VLModelState(DefaultModelState):
    """Qwen3-VL: the encoder's rows carry the deepstack levels past the main
    embedding, so the merge splits them off and hands the model the levels
    stacked, a zero row last for the layers past the last level."""

    def mm_embeds_size(self) -> int:
        return self.model.visual_dim + self.model.multiscale_dim

    def merge_mm_embeds(
        self, model: nn.Module, model_inputs: dict[str, Any]
    ) -> dict[str, Any]:
        mm_embeds = model_inputs.pop("mm_embeds", None)
        if mm_embeds is None:
            return model_inputs
        is_mm = model_inputs.pop("mm_mask") > 0.5
        main, *levels = mm_embeds.split(model.visual_dim, dim=-1)
        text_embeds = self.text_embeds(model, model_inputs["input_ids"])
        model_inputs["inputs_embeds"] = torch.where(is_mm, main, text_embeds)
        model_inputs["input_ids"] = None
        if levels:
            # Upstream's levels are zero on text tokens.
            model_inputs["deepstack_input_embeds"] = torch.stack(
                [torch.where(is_mm, level, 0.0) for level in levels]
                + [torch.zeros_like(main)]
            )
        return model_inputs
