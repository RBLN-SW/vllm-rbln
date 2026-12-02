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
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.cpu.sampler import CPUSampler

from vllm_rbln.v1.worker.optimum_input_batch_v2 import gumbel_sample


class OptimumCPUSampler(CPUSampler):
    def _sample_random(
        self,
        processed_logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        has_topp_only_rows: bool,
        use_fused_sampler: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not use_fused_sampler
        if not np.any(self.sampling_states.temperature_np[idx_mapping_np]):
            return processed_logits.argmax(dim=-1), processed_logits

        processed_logits = apply_top_k_top_p_pytorch(
            processed_logits.float(), top_k, top_p, allow_cpu_sync=True
        )
        sampled = gumbel_sample(
            processed_logits,
            expanded_idx_mapping,
            self.sampling_states.temperature,
            self.sampling_states.seeds,
            pos,
            use_fp64=self.use_fp64_gumbel,
        )
        return sampled, processed_logits
