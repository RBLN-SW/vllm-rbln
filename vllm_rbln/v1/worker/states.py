# Copyright 2025 Rebellions Inc. All rights reserved.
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
"""Per-request state, one fixed slot per request for its whole life.

Upstream's `RequestState` keeps these on the device, with host copies of the
counts. RBLN builds every input on the host, so only the host side is kept,
under upstream's host names. The fields a custom logits processor reads keep
upstream's buffer shape as well, without its `.gpu`.
"""

import numpy as np
import torch


class HostTensor:
    """Upstream's `UvaBackedTensor` without the device side: `.np` is a view of
    `.cpu`. Upstream keeps its buffers in `buffer_utils.py`; this one stays
    with its only user until a second one needs it."""

    def __init__(self, *size: int, dtype: torch.dtype) -> None:
        self.cpu = torch.zeros(*size, dtype=dtype)
        self.np = self.cpu.numpy()


class RequestState:
    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size
        self.device = device
        self.req_id_to_index: dict[str, int] = {}
        self.index_to_req_id: dict[int, str] = {}
        self.free_indices = list(range(max_num_reqs))

        self.all_token_ids = HostTensor(max_num_reqs, max_model_len, dtype=torch.int32)
        # [0, prompt_len) is the prompt. [prompt_len, prefill_len) is output a
        # resumed request had generated before its preemption.
        self.prompt_len = HostTensor(max_num_reqs, dtype=torch.int32)
        self.prefill_len = HostTensor(max_num_reqs, dtype=torch.int32)
        # Tokens known so far: the prefill, then one more per sampled token.
        self.total_len = HostTensor(max_num_reqs, dtype=torch.int32)
        self.num_computed_prefill_tokens = np.zeros(max_num_reqs, dtype=np.int32)
        self.num_computed_tokens_np = np.zeros(max_num_reqs, dtype=np.int32)

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    def add_request(
        self,
        req_id: str,
        prompt_len: int,
        all_token_ids: list[int],
        num_computed_tokens: int,
    ) -> None:
        assert self.free_indices, "No free indices"
        req_idx = self.free_indices.pop()
        self.req_id_to_index[req_id] = req_idx
        self.index_to_req_id[req_idx] = req_id

        prefill_len = len(all_token_ids)
        assert prefill_len >= prompt_len, (
            f"prefill_len {prefill_len} < prompt_len {prompt_len}"
        )
        self.all_token_ids.np[req_idx, :prefill_len] = all_token_ids
        self.prompt_len.np[req_idx] = prompt_len
        self.prefill_len.np[req_idx] = prefill_len
        self.total_len.np[req_idx] = prefill_len
        self.num_computed_prefill_tokens[req_idx] = num_computed_tokens
        self.num_computed_tokens_np[req_idx] = num_computed_tokens

    def remove_request(self, req_id: str) -> int | None:
        req_idx = self.req_id_to_index.pop(req_id, None)
        if req_idx is None:
            return None
        self.index_to_req_id.pop(req_idx, None)
        self.free_indices.append(req_idx)
        return req_idx
