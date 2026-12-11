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

"""A ``MultiConnector`` whose children each get the KV cache view they address.

A sliding window narrower than a block is held as window-sized kernel blocks.
The connectors in ``KERNEL_BLOCK_CONNECTORS`` read those; any other one takes
one tensor row per block id, so it gets them as whole scheduler blocks
(``PagedWindowTransferLayout``). Upstream builds every child from one KV cache
configuration and hands every child one set of caches, which cannot hold both.
"""

from typing import TYPE_CHECKING

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import (
    KERNEL_BLOCK_CONNECTORS,
    iter_kv_connector_names,
)
from vllm_rbln.v1.worker.kv_transfer_layout import PagedWindowTransferLayout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


class RBLNMultiConnector(MultiConnector):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        assert vllm_config.kv_transfer_config is not None
        # Per child: whether it addresses whole blocks.
        self._takes_blocks: list[bool] = []
        for child in vllm_config.kv_transfer_config.kv_connector_extra_config.get(
            "connectors", []
        ):
            names = list(
                iter_kv_connector_names(
                    child["kv_connector"], child.get("kv_connector_extra_config", {})
                )
            )
            native = [name for name in names if name in KERNEL_BLOCK_CONNECTORS]
            if native and len(native) < len(names):
                raise ValueError(
                    f"RBLNMultiConnector child {child['kv_connector']} mixes "
                    f"{', '.join(native)} with connectors that address whole "
                    "blocks; list them as children of their own"
                )
            self._takes_blocks.append(not native)
        # The scheduler side reads only block sizes, which the projection keeps.
        self._layout: PagedWindowTransferLayout | None = None
        if role == KVConnectorRole.WORKER and any(self._takes_blocks):
            layout = PagedWindowTransferLayout(vllm_config, kv_cache_config)
            if layout.projects:
                self._layout = layout
        if self._layout is None:
            super().__init__(vllm_config, role, kv_cache_config)
            return
        paged_config = self._layout.kv_cache_config
        builders = [
            (
                (lambda config, role, _, cls=cls: cls(config, role, paged_config))
                if takes_blocks
                else cls,
                config,
            )
            for (cls, config), takes_blocks in zip(
                MultiConnector._get_connector_classes_and_configs(vllm_config),
                self._takes_blocks,
                strict=True,
            )
        ]
        # Upstream builds each child from this list with `kv_cache_config`; an
        # instance attribute shadows the classmethod for this construction only.
        self._get_connector_classes_and_configs = lambda _: builders
        try:
            super().__init__(vllm_config, role, kv_cache_config)
        finally:
            del self._get_connector_classes_and_configs

    @property
    def paged_window_config(self) -> "KVCacheConfig | None":
        """The configuration the whole-block children hold, which a resize has to
        retarget with the native one; None when every child takes the native."""
        return None if self._layout is None else self._layout.kv_cache_config

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        if self._layout is None:
            super().register_kv_caches(kv_caches)
            return
        blocks = self._layout.register_caches(kv_caches)
        for connector, takes_blocks in zip(
            self._connectors, self._takes_blocks, strict=True
        ):
            connector.register_kv_caches(blocks if takes_blocks else kv_caches)
