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
"""EXAONE-4.5 for the RBLN model runner: upstream's model, which builds on
Qwen2.5-VL, under the RBLN Qwen2.5-VL class.

Its vision attention is grouped-query, which the shared vision block reads off
the fused projection. Its language model (EXAONE-4) comes through the
registry, and takes 1-D positions (llama3 RoPE, no M-RoPE)."""

from collections.abc import Mapping

from transformers import BatchFeature
from vllm.model_executor.models import exaone4_5
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import MultiModalDataItems

from vllm_rbln.models.qwen2_5_vl.model import Qwen2_5_VLForConditionalGeneration
from vllm_rbln.models.qwen2_vl.model import (
    image_frame_tokens,
    refuse_frames_above_budget,
)


class RBLNExaone4_5_MultiModalProcessor(exaone4_5.Exaone4_5_MultiModalProcessor):
    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        refuse_frames_above_budget(self.info, outputs, image_frame_tokens)
        return outputs


@MULTIMODAL_REGISTRY.register_processor(
    RBLNExaone4_5_MultiModalProcessor,
    info=exaone4_5.Exaone4_5_ProcessingInfo,
    dummy_inputs=exaone4_5.Exaone4_5_DummyInputsBuilder,
)
class Exaone4_5_ForConditionalGeneration(
    Qwen2_5_VLForConditionalGeneration, exaone4_5.Exaone4_5_ForConditionalGeneration
):
    """Upstream's model under the RBLN Qwen2.5-VL class, as upstream's builds
    on Qwen2.5-VL's."""
