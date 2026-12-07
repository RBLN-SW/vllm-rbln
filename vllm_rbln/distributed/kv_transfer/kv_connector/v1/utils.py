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

"""Helpers for driving RBLN connector hooks across (multi-)connectors.

Under ``MultiConnector`` these hooks sit on the nested children, so a hook driven
on the wrapper alone is silently skipped.
"""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)

from vllm_rbln.logger import init_logger
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

logger = init_logger(__name__)


@runtime_checkable
class SupportsKVCacheRegistrationFinalize(Protocol):
    """A connector that finalizes its KV-cache registration after warm-up.

    Implemented by connectors whose registration depends on the compiled
    model's KV cache physical views, which only exist once warm-up has run the
    compiled model.
    """

    def finalize_kv_cache_registration(self) -> None: ...


@runtime_checkable
class SupportsDeferredLoad(Protocol):
    """A connector that holds a KV load until a submission is in flight.

    vllm 0.29 moved an async load behind the forward launch for the same
    reason, but its signal is one boolean for the whole step. Two shapes it
    cannot express are what this carries: a step with no forward of its own
    still fires the load, into a context manager that wraps nothing, and a
    step where any one connector wants a synchronous load drags every
    connector's load in front of the forward.
    """

    def flush_deferred_load(self) -> None: ...


@runtime_checkable
class SupportsBlockAuxKVCaches(Protocol):
    """A connector that moves the block-aux caches with their owners' blocks.

    A block-aux cache (`RBLNBlockAuxSpec`) is outside the KV cache config: its block
    `b` belongs to block `b` of the owner layer's cache, so it moves with the owner
    group's blocks. The runner calls this before the warm-up with the specs to
    transfer. `register_kv_caches` later hands every cache over, `verify_only` ones
    included, so the connector registers only the aux names it was given here.
    """

    def register_block_aux_kv_caches(
        self, specs: dict[str, RBLNBlockAuxSpec]
    ) -> None: ...


@runtime_checkable
class SupportsStepExecuted(Protocol):
    """A connector that rewrites what it serves once a step has run.

    A producer serving another engine's KV format keeps a converted copy of
    its cache, and the step that finishes a prompt is the last point before a
    consumer may read it.
    """

    def on_step_executed(self, scheduler_output: "SchedulerOutput") -> None: ...


def iter_kv_connectors(
    connector: KVConnectorBase_V1,
) -> Iterator[KVConnectorBase_V1]:
    """Yield leaf connectors, expanding ``MultiConnector`` children recursively."""
    if isinstance(connector, MultiConnector):
        for child in connector._connectors:
            yield from iter_kv_connectors(child)
    else:
        yield connector


def finalize_kv_cache_registrations(connector: KVConnectorBase_V1) -> None:
    """Finalize KV-cache registration on every connector that supports it.

    Recurses into ``MultiConnector`` children; connectors that do not implement
    the hook are skipped.
    """
    for child in iter_kv_connectors(connector):
        if isinstance(child, SupportsKVCacheRegistrationFinalize):
            logger.debug(
                "Finalizing KV cache registration for %s", type(child).__name__
            )
            child.finalize_kv_cache_registration()


def notify_step_executed(
    connector: KVConnectorBase_V1, scheduler_output: "SchedulerOutput"
) -> None:
    for child in iter_kv_connectors(connector):
        if isinstance(child, SupportsStepExecuted):
            child.on_step_executed(scheduler_output)


def flush_deferred_loads(connector: KVConnectorBase_V1) -> None:
    """Issue the KV loads every connector that defers them is holding."""
    for child in iter_kv_connectors(connector):
        if isinstance(child, SupportsDeferredLoad):
            child.flush_deferred_load()
