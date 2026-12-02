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
"""EXAONE-4.5 (Exaone4_5_ForConditionalGeneration) with images and video on the
vllm model path: Qwen2.5-VL's RBLN vision path over the EXAONE-4 language model.

Upstream builds it on Qwen2.5-VL with grouped-query vision attention, which the
shared vision block reads off the fused projection. The language model takes
1-D positions (llama3 RoPE, no M-RoPE)."""

from vllm.model_executor.models.exaone4_5 import (
    Exaone4_5_DummyInputsBuilder,
    Exaone4_5_ForConditionalGeneration,
    Exaone4_5_MultiModalProcessor,
    Exaone4_5_ProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_rbln.model_executor.models.qwen2_5_vl import (
    RBLNQwen2_5_VLForConditionalGeneration,
    RBLNQwenVLProcessorMixin,
    _image_frame_tokens,
)


class RBLNExaone4_5_MultiModalProcessor(
    RBLNQwenVLProcessorMixin, Exaone4_5_MultiModalProcessor
):
    _max_frame_tokens = staticmethod(_image_frame_tokens)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNExaone4_5_MultiModalProcessor,
    info=Exaone4_5_ProcessingInfo,
    dummy_inputs=Exaone4_5_DummyInputsBuilder,
)
class RBLNExaone4_5_ForConditionalGeneration(
    RBLNQwen2_5_VLForConditionalGeneration, Exaone4_5_ForConditionalGeneration
):
    """Upstream's model with the RBLN additions of Qwen2.5-VL: the MRO runs the
    RBLN __init__ and vision path over upstream's EXAONE constructor."""
