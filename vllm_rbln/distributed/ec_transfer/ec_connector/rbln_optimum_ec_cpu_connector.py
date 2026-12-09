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

"""The vllm model path's RblnECCPUConnector on the optimum model path.

An optimum encoder output can be wider than a region block, which holds one
row of the inputs embeds: Qwen3-VL packs its DeepStack features after each
row. Only the save differs; the scheduler sizes the blocks by the measured
width, and a load already reads its blocks back as one byte stream.
"""

from typing import TYPE_CHECKING

import torch
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
)

from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
    RblnECCPUConnector,
    RblnECCPUWorker,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class RblnOptimumECCPUWorker(RblnECCPUWorker):
    """Saves an output of any width as the byte stream a load reads back."""

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        connector_metadata: ECCPUConnectorMetadata,
    ) -> None:
        # The base saves one block per row, so re-row the output at the block
        # width; the last row is zero-padded.
        src = encoder_cache[mm_hash]
        width = self._region.block_size_bytes // src.element_size()
        flat = src.reshape(-1)
        if pad := -flat.numel() % width:
            flat = torch.cat([flat, flat.new_zeros(pad)])
        super().save_caches(
            {mm_hash: flat.view(-1, width)}, mm_hash, connector_metadata
        )


class RblnOptimumECCPUConnector(RblnECCPUConnector):
    """RblnECCPUConnector whose worker saves outputs wider than a block."""

    def _make_worker(self, vllm_config: "VllmConfig") -> RblnOptimumECCPUWorker:
        return RblnOptimumECCPUWorker(vllm_config)
