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
"""Upstream's KV connector package, vllm.distributed.kv_transfer.kv_connector:
the RBLN connectors registered with its factory, the RBLN transfer topology in
place of its own, MultiConnector forwarding a child's worker-side KV events, and
the connector half of the on_kv_cache_ready backport (vllm-project/vllm#66574),
whose engine half is in dynamic_kv.py and worker half is
RBLNWorker.notify_kv_cache_ready.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)

from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_transfer_topology import (
    RblnTransferTopology,
)
from vllm_rbln.patches.registry import add_registration, register_patch

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_events import KVConnectorKVEvents


@add_registration(
    reason=(
        "Register the RBLN KV connectors. A registration rather than an import "
        "for its side effect, so that both apply sites cover it: the process "
        "that resolves the model path reaches no other one."
    )
)
def register_rbln_kv_connectors() -> None:
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    KVConnectorFactory.register_connector(
        "RblnNixlPullConnector",
        "vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl",
        "RblnNixlPullConnector",
    )
    # The name the read path shipped under, kept because it is what deployments
    # put in kv_transfer_config.
    KVConnectorFactory.register_connector(
        "RblnNixlConnector",
        "vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl",
        "RblnNixlPullConnector",
    )
    KVConnectorFactory.register_connector(
        "RblnNixlPushConnector",
        "vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_nixl",
        "RblnNixlPushConnector",
    )
    KVConnectorFactory.register_connector(
        "RBLNMultiConnector",
        "vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_multi_connector",
        "RBLNMultiConnector",
    )
    KVConnectorFactory.register_connector(
        "RBLNLMCacheConnectorV1",
        "vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_lmcache_connector",
        "RBLNLMCacheConnectorV1",
    )


register_patch(
    target="vllm.distributed.kv_transfer.kv_connector.utils.TransferTopology",
    reason=(
        "TransferTopology has no per-platform way to say how a block is laid "
        "out, and 0.30 dropped the three members that expressed it. RBLN "
        "needs them: the attention cache is K/V-first on rbln_triton_ops and "
        "blocks-first on rbln_custom_ops, so the two cut into regions "
        "differently. "
        "TODO(vllm-rbln): delete once the triton kernels read the packed "
        "layout too and vllm-rbln allocates only that one."
    ),
)(RblnTransferTopology)


# The model runner collects worker-side KV events only through
# get_kv_connector_kv_cache_events. MultiConnector already hands the aggregated
# output back to every child on the scheduler side and chains their take_events;
# only this worker-side hop is missing upstream.
@register_patch(
    target=(
        "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector."
        "MultiConnector.get_kv_connector_kv_cache_events"
    ),
    reason=(
        "MultiConnector drops in-process LMCache's worker-side RDS events "
        "(vllm-project/vllm#31811 closed unmerged). TODO(vllm-rbln): delete "
        "both patches after LMCache moves to multiprocess (MP) mode and "
        "the router receives RDS events from the LMCache server process "
        "without this worker-side hook."
    ),
    key="vllm_rbln.patches.kv_connector.get_kv_connector_kv_cache_events",
    owner_module="vllm_rbln.patches.kv_connector",
)
def get_kv_connector_kv_cache_events(
    self: MultiConnector,
) -> KVConnectorKVEvents | None:
    # Every child is called each step: a child may drain its worker-side queue
    # in this call even on the workers that report nothing. With events enabled,
    # MultiConnector.__init__ allows at most one child to override this hook.
    events = [child.get_kv_connector_kv_cache_events() for child in self._connectors]
    return next((e for e in events if e is not None), None)


@register_patch(
    target=(
        "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector."
        "MultiConnector.__init__"
    ),
    reason=(
        "Forwarding a child's KV events cannot merge two children's events: "
        "each carries its own cross-worker aggregate() rule. With KV events "
        "enabled, refuse a second reporting child at construction instead of "
        "mid-serving. TODO(vllm-rbln): delete with the forwarding patch."
    ),
    key="vllm_rbln.patches.kv_connector.init",
    owner_module="vllm_rbln.patches.kv_connector",
    build=True,
)
def _build_init():
    original = MultiConnector.__init__
    base = KVConnectorBase_V1.get_kv_connector_kv_cache_events

    @functools.wraps(original)
    def __init__(
        self: MultiConnector, vllm_config: VllmConfig, *args, **kwargs
    ) -> None:
        original(self, vllm_config, *args, **kwargs)
        event_config = vllm_config.kv_events_config
        if event_config is None or not event_config.enable_kv_cache_events:
            return
        reporters = [
            type(child).__name__
            for child in self._connectors
            if type(child).get_kv_connector_kv_cache_events is not base
        ]
        if len(reporters) > 1:
            raise NotImplementedError(
                "MultiConnector cannot merge KV events from more than one child "
                f"connector; {reporters} all report them"
            )

    return __init__


# Upstream notifies before the dynamic-KV resize, whose reallocation a deferring
# connector has not registered yet; an upgrade must keep the notification after
# the resize rather than stack a second call onto upstream's.
if hasattr(KVConnectorBase_V1, "on_kv_cache_ready"):
    raise RuntimeError(
        "vLLM ships KVConnectorBase_V1.on_kv_cache_ready (vllm-project/vllm#66574). "
        "Delete the on_kv_cache_ready patches in vllm_rbln/patches/kv_connector.py, "
        "and make connectors hear it once, after the dynamic-KV resize in "
        "vllm_rbln/patches/dynamic_kv.py."
    )

_KV_CACHE_READY_REASON = (
    "vllm-project/vllm#66574 adds the startup-ready connector hook after vLLM "
    "0.34.0; LMCache's multiprocess connector refuses a worker without it. "
    "TODO(vllm-rbln): delete when the pinned vLLM includes that PR."
)


@register_patch(
    target=(
        "vllm.distributed.kv_transfer.kv_connector.v1.base."
        "KVConnectorBase_V1.on_kv_cache_ready"
    ),
    reason=_KV_CACHE_READY_REASON,
)
def on_kv_cache_ready(self: KVConnectorBase_V1) -> None:
    """Finish deferred registration after final KV sizing.

    Called once on each worker before the first request, after preceding
    device work. Exceptions fail startup. Not called on sleep/wake.
    """
    return


@register_patch(
    target=(
        "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector."
        "MultiConnector.on_kv_cache_ready"
    ),
    reason=_KV_CACHE_READY_REASON,
)
def multi_connector_on_kv_cache_ready(self: MultiConnector) -> None:
    for child in self._connectors:
        child.on_kv_cache_ready()
