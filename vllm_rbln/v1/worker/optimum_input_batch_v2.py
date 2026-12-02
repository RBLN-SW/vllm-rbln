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

import torch


class GraphInputBuffers:
    def __init__(
        self,
        max_batch_size: int,
        num_blocks: int,
        device: torch.device,
        enable_lora: bool = False,
    ):
        self.input_tokens = torch.empty(
            (max_batch_size, 1), dtype=torch.int64, device=device
        )
        self.input_positions = torch.empty(
            (max_batch_size, 1), dtype=torch.int32, device=device
        )
        self.block_tables = torch.empty(
            (max_batch_size, num_blocks), dtype=torch.int16, device=device
        )
        self.cache_slot_ids = torch.empty(
            (max_batch_size, 1), dtype=torch.int16, device=device
        )
        self.lora_ids = (
            torch.empty(max_batch_size, dtype=torch.int32, device=device)
            if enable_lora
            else None
        )
