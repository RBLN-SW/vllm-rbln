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

from typing import TYPE_CHECKING

from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

if TYPE_CHECKING:
    from vllm.config import ECTransferConfig

_OPTIMUM_CPU_CONNECTOR_NAME = "RblnOptimumECCPUConnector"
_NIXL_CONNECTOR_NAME = "RblnECNixlConnector"


def resolve_nixl_read_grants(
    ec_config: "ECTransferConfig | None", *, enable_by_default: bool = False
) -> bool:
    """Read the NIXL grant flag or initialize it during platform setup."""
    if ec_config is None or ec_config.ec_connector != _NIXL_CONNECTOR_NAME:
        return False
    if enable_by_default:
        ec_config.ec_connector_extra_config.setdefault("read_grants", True)
    return bool(ec_config.get_from_extra_config("read_grants", False))


ECConnectorFactory.register_connector(
    _OPTIMUM_CPU_CONNECTOR_NAME,
    "vllm_rbln.distributed.ec_transfer.ec_connector.rbln_optimum_ec_cpu_connector",
    _OPTIMUM_CPU_CONNECTOR_NAME,
)
ECConnectorFactory.register_connector(
    _NIXL_CONNECTOR_NAME,
    "vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_nixl_connector",
    _NIXL_CONNECTOR_NAME,
)
