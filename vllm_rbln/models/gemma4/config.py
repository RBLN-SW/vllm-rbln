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

"""Gemma4's vLLM config hook on RBLN, registered from `patches/models.py`."""

from vllm.config import VllmConfig
from vllm.model_executor.models.config import Gemma4Config


class RBLNGemma4Config(Gemma4Config):
    """Upstream's hook picks a CUDA attention backend for Gemma4's mixed head
    sizes (256 sliding, 512 full) and falls back to TRITON_ATTN when FA4 is
    missing, which RBLN refuses. RBLN's one backend serves both sizes, and the
    hook runs before any platform hook could undo the choice."""

    @staticmethod
    def verify_and_update_config(vllm_config: VllmConfig) -> None:
        """Leave the attention backend to the RBLN platform."""
