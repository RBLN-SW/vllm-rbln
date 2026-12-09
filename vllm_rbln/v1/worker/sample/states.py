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
"""Per-slot sampling parameters: upstream's `gpu/sample/states.SamplingStates`.

Upstream keeps each parameter in a `UvaBackedTensor` that its kernels read on
the device through `idx_mapping`. RBLN eager ops are slow, so the batch's rows
are gathered on the host and uploaded once. The names and the methods are
upstream's.
"""

import numpy as np
import torch
from vllm.sampling_params import SamplingParams

NO_LOGPROBS = -1


class SamplingStates:
    def __init__(
        self,
        max_num_reqs: int,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size
        self.device = device

        self.temperature = np.zeros(max_num_reqs, dtype=np.float32)
        # vocab_size and 1.0 leave a row unfiltered.
        self.top_k = np.full(max_num_reqs, vocab_size, dtype=np.int32)
        self.top_p = np.ones(max_num_reqs, dtype=np.float32)
        self.min_p = np.zeros(max_num_reqs, dtype=np.float32)
        # In place of upstream's seeds: a seeded request's noise is drawn from
        # a host generator, so it does not depend on the device's random stream.
        self.generators: dict[int, torch.Generator] = {}

        # -1 means no logprobs are requested.
        self.num_logprobs = np.full(max_num_reqs, NO_LOGPROBS, dtype=np.int32)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        temperature = sampling_params.temperature
        top_k = sampling_params.top_k
        top_p = sampling_params.top_p
        min_p = sampling_params.min_p

        self.temperature[req_idx] = temperature
        self.top_p[req_idx] = top_p
        if top_k <= 0 or top_k > self.vocab_size:
            top_k = self.vocab_size
        self.top_k[req_idx] = top_k
        self.min_p[req_idx] = min_p

        self.generators.pop(req_idx, None)
        if sampling_params.seed is not None:
            generator = torch.Generator()
            generator.manual_seed(sampling_params.seed)
            self.generators[req_idx] = generator

        num_logprobs = sampling_params.logprobs
        if num_logprobs is None:
            num_logprobs = NO_LOGPROBS
        elif num_logprobs == -1:
            num_logprobs = self.vocab_size
        self.num_logprobs[req_idx] = num_logprobs

        return temperature != 0.0 and (
            temperature != 1.0
            or min_p != 0.0
            or top_k != self.vocab_size
            or top_p != 1.0
        )

    def apply_temperature(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray
    ) -> None:
        temp_np = self.temperature[idx_mapping_np]
        if np.all((temp_np == 0.0) | (temp_np == 1.0)):
            # No request requires temperature.
            return
        # A greedy row keeps its logits, as upstream's kernel leaves it.
        temp_np = np.where(temp_np == 0.0, 1.0, temp_np).astype(np.float32)
        logits.div_(self._to_device(temp_np).unsqueeze(dim=1))

    def apply_min_p(self, logits: torch.Tensor, idx_mapping_np: np.ndarray) -> None:
        min_p = self.min_p[idx_mapping_np]
        if np.all(min_p == 0.0):
            # No request uses min_p.
            return
        # A min_p of 0 is a threshold of -inf, which keeps the whole row.
        with np.errstate(divide="ignore"):
            log_min_p = np.log(min_p)
        threshold = logits.amax(dim=-1) + self._to_device(log_min_p)
        logits.masked_fill_(logits < threshold.unsqueeze(dim=1), float("-inf"))

    def get_top_k_top_p(
        self, idx_mapping_np: np.ndarray, vocab_size: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
        """Returns (top_k, top_p, has_topp_only_rows)."""
        top_k_np = self.top_k[idx_mapping_np]
        top_p_np = self.top_p[idx_mapping_np]
        do_top_k = np.any(top_k_np != self.vocab_size)
        do_top_p = np.any(top_p_np != 1.0)
        top_k = self._to_device(top_k_np) if do_top_k else None
        top_p = self._to_device(top_p_np) if do_top_p else None
        has_topp_only_rows = bool(
            do_top_p and np.any((top_k_np >= vocab_size) & (top_p_np < 1.0))
        )
        return top_k, top_p, has_topp_only_rows

    def max_num_logprobs(self, idx_mapping_np: np.ndarray) -> int:
        return int(np.max(self.num_logprobs[idx_mapping_np]))

    def _to_device(self, host: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(host).to(self.device)
