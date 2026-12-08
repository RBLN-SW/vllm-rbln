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
"""EXAONE-4.5 for the RBLN model runner: Qwen2.5-VL's RBLN vision path over
upstream's model, whose language model (EXAONE-4) comes through the registry.

Upstream builds EXAONE-4.5 on Qwen2.5-VL with grouped-query vision attention,
which the shared vision block reads off the fused projection. The language
model takes 1-D positions (llama3 RoPE, no M-RoPE)."""

from vllm.model_executor.models import exaone4_5
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.models.qwen2_5_vl.model import (
    Qwen2_5_VLForConditionalGeneration,
    RBLNQwenVLProcessorMixin,
    image_frame_tokens,
)


class RBLNExaone4_5_MultiModalProcessor(
    RBLNQwenVLProcessorMixin, exaone4_5.Exaone4_5_MultiModalProcessor
):
    _max_frame_tokens = staticmethod(image_frame_tokens)


@MULTIMODAL_REGISTRY.register_processor(
    RBLNExaone4_5_MultiModalProcessor,
    info=exaone4_5.Exaone4_5_ProcessingInfo,
    dummy_inputs=exaone4_5.Exaone4_5_DummyInputsBuilder,
)
class Exaone4_5_ForConditionalGeneration(
    Qwen2_5_VLForConditionalGeneration,
    exaone4_5.Exaone4_5_ForConditionalGeneration,
    SupportsRBLNEncoderGraph,
):
    """Upstream's model under the RBLN vision path of Qwen2.5-VL: the MRO runs
    the RBLN __init__ over upstream's EXAONE constructor."""
