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

from collections.abc import Collection
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.request import Request

    from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
        RblnECCPUConnector,
    )


def get_ec_cache_requirements(
    request: "Request",
    connector: "RblnECCPUConnector",
    local_cache_hashes: Collection[str] = (),
) -> dict[str, int]:
    # This package is imported before the model path is resolved.
    from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
        get_encoder_output_width,
    )

    delegate = connector.connector_scheduler
    assert delegate is not None
    block_size = delegate._region.block_size_bytes
    required_blocks: dict[str, int] = {}
    for feature in request.mm_features:
        mm_hash = feature.identifier
        if mm_hash in required_blocks or (
            not connector.is_producer and mm_hash in local_cache_hashes
        ):
            continue
        entry = delegate._cache.get(mm_hash)
        if entry is not None:
            required_blocks[mm_hash] = len(entry.block_ids)
        elif connector.is_producer:
            shape = (
                feature.mm_position.get_num_embeds(),
                get_encoder_output_width(delegate._vllm_config, feature.modality),
            )
            required_blocks[mm_hash] = delegate._num_blocks(shape)
        else:
            remote = (request.ec_transfer_params or {}).get(mm_hash)
            if isinstance(remote, dict):
                size = remote.get("size_bytes")
                # Unusable announcements are validated by the connector.
                if isinstance(size, int) and size > 0:
                    required_blocks[mm_hash] = (size + block_size - 1) // block_size
    return required_blocks
