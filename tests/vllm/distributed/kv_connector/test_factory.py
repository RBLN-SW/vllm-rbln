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

# What can break here is a stale module path or class name after a rename. NIXL is
# resolved all the way to its class; LMCache only by presence, since its module
# imports `lmcache_rbln` at load time.

# The registrations run at session start, as both apply sites run them in
# production, so the registry is populated by the time this file is collected.
import pytest
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory


def test_vllm_path_registers_every_connector():
    registry = KVConnectorFactory._registry
    assert "RblnNixlPullConnector" in registry
    assert "RblnNixlPushConnector" in registry
    assert "RBLNLMCacheConnectorV1" in registry
    assert "RBLNLMCacheMPConnector" in registry


@pytest.mark.parametrize(
    ("name", "class_name"),
    [
        ("RblnNixlPullConnector", "RblnNixlPullConnector"),
        ("RblnNixlPushConnector", "RblnNixlPushConnector"),
        # The name the read path shipped under is what deployments carry, so it
        # has to keep resolving -- to the class that no longer bears it.
        ("RblnNixlConnector", "RblnNixlPullConnector"),
    ],
)
def test_nixl_connector_resolves_to_class(name, class_name):
    # Calling the stored loader imports the module and pulls the class; a stale
    # module path (ImportError) or class name (AttributeError) would fail here.
    cls = KVConnectorFactory._registry[name]()
    assert cls.__name__ == class_name
