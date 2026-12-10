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
"""The EAGLE, EAGLE3 and MTP speculator: upstream's `gpu/spec_decode/eagle`.
Upstream's MTP speculator adds only top-k index sharing, which RBLN refuses, so
MTP runs here too."""

import torch
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model

from vllm_rbln.v1.worker.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)


class EagleSpeculator(TargetDependentARSpeculator):
    def load_draft_model(
        self, target_model: torch.nn.Module, target_attn_layer_names: set[str]
    ) -> torch.nn.Module:
        return load_eagle_model(target_model, self.vllm_config)
