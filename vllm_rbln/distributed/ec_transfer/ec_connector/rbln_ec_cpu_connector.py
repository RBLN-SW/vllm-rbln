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

"""Upstream's ECCPUConnector on both model paths.

Both RBLN runners encode and gather on the host, so the shared region and the
encoder cache are both host memory: a save or a load is a plain copy, done when
the call returns and reported on the same step.
"""

from collections.abc import Collection, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from math import ceil
from time import monotonic
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import (
    XferAck,
    XferReq,
    XferStatus,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.distributed.ec_transfer.ec_connector.cpu.session import (
    _CONSUMER_READ_TIMEOUT_S,
    PRODUCER_PIN_LEASE_S,
    ConsumerSession,
    ConsumerXfer,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.worker import ECCPUWorker
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    get_encoder_output_width,
)
from vllm.logger import init_logger
from vllm.outputs import RequestError

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.multimodal.inputs import MultiModalFeatureSpec
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


logger = init_logger(__name__)


@dataclass
class RblnConsumerXfer(ConsumerXfer):
    grant_expired: bool = field(init=False, default=False)

    def handle_ack(self, ack: XferAck, agent_name: str) -> bool:
        # Registering the remote peer can consume the remaining grant time.
        self.grant_expired = monotonic() >= self.deadline
        return not self.grant_expired and super().handle_ack(ack, agent_name)


class RblnConsumerSession(ConsumerSession):
    """Retry grants whose producer blocks may no longer be pinned."""

    def start_xfer(
        self, mm_hash: str, block_indices: list[int], deadline: float
    ) -> None:
        # The producer pins after the send, so the local send clock gives a
        # conservative lease bound. Leave time for the READ before that bound.
        grant_deadline = monotonic() + PRODUCER_PIN_LEASE_S - _CONSUMER_READ_TIMEOUT_S
        attempt_id = uuid4().hex
        xfer = RblnConsumerXfer(
            mm_hash=mm_hash,
            block_indices=block_indices,
            addr=self._addr,
            deadline=min(deadline, grant_deadline),
            data=self._data,
            consumer_session_id=attempt_id,
        )
        self._zmq.send(
            self._encoder.encode(
                XferReq(
                    mm_hash=mm_hash,
                    compatibility_hash=self._compat_hash,
                    session_id=attempt_id,
                )
            )
        )
        self._xfers[mm_hash] = xfer
        logger.debug(
            "EC Connector: XferReq sent mm_hash=%s to %s:%d",
            mm_hash,
            self._addr[0],
            self._addr[1],
        )

    def _dispatch_ack(self, ack: XferAck) -> None:
        xfer = self._xfers.get(ack.mm_hash)
        if (
            ack.status == XferStatus.OK
            and xfer is not None
            and xfer.transfer_handle is None
            and (
                ack.session_id != xfer.consumer_session_id
                or monotonic() >= xfer.deadline
            )
        ):
            # Leave an expired attempt for upstream's timeout and retry path.
            return
        super()._dispatch_ack(ack)
        if isinstance(xfer, RblnConsumerXfer) and xfer.grant_expired:
            # Upstream marks a refused READ as terminal. An expired grant can
            # be requested again because no READ was posted.
            self._tombstoned.remove(ack.mm_hash)
            self._retryable.add(ack.mm_hash)


class RblnECCPUScheduler(ECCPUScheduler):
    """Admits reusable runner outputs without requiring a remote transfer."""

    def __init__(self, vllm_config: "VllmConfig") -> None:
        self._local_cache_hashes: Collection[str] = ()
        super().__init__(vllm_config)

    def ensure_cache_available(
        self,
        request: "Request",
        num_computed_tokens: int,
        local_cache_hashes: Collection[str] | None = None,
    ) -> bool:
        self._local_cache_hashes = local_cache_hashes or ()
        try:
            return super().ensure_cache_available(request, num_computed_tokens)
        finally:
            self._local_cache_hashes = ()

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> ECCPUConnectorMetadata:
        # Poll even when the batch is full to avoid leaving ACKs queued
        # until the producer's pin expires and its blocks can be reused.
        # TODO: Remove when the pinned vLLM includes vllm-project/vllm#72683.
        if (
            self._is_consumer
            and self._nixl_enabled
            and self._first_in_batch
            and self._transport is not None
        ):
            self._poll_step()
        return super().build_connector_meta(scheduler_output)

    def _start_xfer(
        self,
        mm_hash: str,
        info: "dict[str, Any]",
        size_bytes: int,
        shape: tuple[int, int],
    ) -> bool:
        n_blocks = max(1, ceil(size_bytes / self._region.block_size_bytes))
        entry = self._cache.alloc(mm_hash, n_blocks, shape)
        if entry is None:
            logger.debug(
                "EC consumer: cache full for mm_hash=%s (%d blocks); deferring",
                mm_hash,
                n_blocks,
            )
            return False

        addr = (info["peer_host"], int(info["peer_port"]))
        started = False
        try:
            if addr not in self._sessions:
                assert self._compat_hash is not None
                self._sessions[addr] = RblnConsumerSession(
                    addr=addr,
                    zmq_conn=self._transport.connect(addr),
                    transport=self._transport,
                    data=self._data,
                    compat_hash=self._compat_hash,
                )
            self._sessions[addr].start_xfer(
                mm_hash, list(entry.block_ids), monotonic() + self._ack_timeout_s
            )
            started = True
        finally:
            if not started:
                self._cache.discard(mm_hash)
        logger.debug(
            "EC consumer: starting NIXL xfer mm_hash=%s from %s:%d blocks=%d",
            mm_hash,
            addr[0],
            addr[1],
            n_blocks,
        )
        return True

    def _admit_item(
        self,
        request: "Request",
        feature: "MultiModalFeatureSpec",
        num_computed_tokens: int,
        now: float,
    ) -> bool:
        # NOTE(RBLN): skip transfers for inputs already in the runner cache.
        # Keep the connector's existing transfer polling and timeout handling.
        if feature.identifier in self._local_cache_hashes:
            self._deferred_since.pop((request.request_id, feature.identifier), None)
            return True
        return super()._admit_item(request, feature, num_computed_tokens, now)

    def _get_required_cache_blocks(
        self, request: "Request", worker_cache_hashes: Collection[str] = ()
    ) -> dict[str, int]:
        """Return EC block counts by item hash, excluding consumer worker hits."""
        block_size = self._region.block_size_bytes
        transfer_params = request.ec_transfer_params or {}
        required_blocks: dict[str, int] = {}
        for feature in request.mm_features:
            mm_hash = feature.identifier
            if mm_hash in required_blocks:
                continue
            if not self._is_producer and mm_hash in worker_cache_hashes:
                continue

            entry = self._cache.get(mm_hash)
            if entry is not None:
                required_blocks[mm_hash] = len(entry.block_ids)
                continue

            if self._is_producer:
                shape = (
                    feature.mm_position.get_num_embeds(),
                    get_encoder_output_width(self._vllm_config, feature.modality),
                )
                required_blocks[mm_hash] = self._num_blocks(shape)
                continue

            remote = transfer_params.get(mm_hash)
            if not isinstance(remote, dict):
                continue
            size_bytes = remote.get("size_bytes")
            # Unusable announcements are validated by the connector.
            if not isinstance(size_bytes, int) or size_bytes <= 0:
                continue
            required_blocks[mm_hash] = (size_bytes + block_size - 1) // block_size
        return required_blocks

    def get_cache_capacity_error(
        self, request: "Request", worker_cache_hashes: Collection[str] = ()
    ) -> RequestError | None:
        """Return a capacity error with guidance on increasing ec_cpu_bytes."""
        num_required_blocks = sum(
            self._get_required_cache_blocks(request, worker_cache_hashes).values()
        )
        if num_required_blocks <= self._region.num_blocks:
            return None
        block_size = self._region.block_size_bytes
        required_bytes = num_required_blocks * block_size
        capacity = self._region.num_blocks * block_size
        ec_config = self._vllm_config.ec_transfer_config
        assert ec_config is not None
        configured_bytes = ec_config.ec_connector_extra_config["ec_cpu_bytes"]
        message = (
            f"EC cache capacity exceeded for request {request.request_id}: "
            f"requires {required_bytes} bytes, but ec_cpu_bytes={configured_bytes} "
            f"provides {capacity} usable bytes on this "
            f"{ec_config.ec_role} instance. "
            "Increase ec_cpu_bytes in ec_connector_extra_config to "
            f"at least {required_bytes} bytes and restart this instance."
        )
        return RequestError(code="validation_error", message=message)

    def can_allocate_request(self, request: "Request") -> bool:
        """Check if missing outputs fit now without evicting required cache hits."""
        required_blocks = self._get_required_cache_blocks(request)
        missing_blocks = 0
        protected_blocks = 0
        for mm_hash, num_blocks in required_blocks.items():
            entry = self._cache.get(mm_hash)
            if entry is None:
                missing_blocks += num_blocks
            elif entry.evictable:
                # Requested hits must survive the allocations of this prefill.
                protected_blocks += len(entry.block_ids)

        available = (
            len(self._cache._free_blocks)
            + self._cache._evictable_block_count
            - protected_blocks
        )
        return missing_blocks <= available

    @contextmanager
    def protect_cache_entries(self, mm_hashes: Iterable[str]) -> Iterator[None]:
        """Keep producer cache hits resident while allocating other outputs."""
        pinned: list[str] = []
        if self._is_producer:
            for mm_hash in dict.fromkeys(mm_hashes):
                entry = self._cache.pin_if_ready(mm_hash)
                if entry is not None and entry.ready:
                    pinned.append(mm_hash)
        try:
            yield
        finally:
            for mm_hash in pinned:
                self._cache.unpin(mm_hash)

    def update_state_after_cache_hit(self, request: "Request", index: int) -> None:
        """Queue a save for a runner hit missing from shared memory."""
        mm_hash = request.mm_features[index].identifier
        if self._is_producer and self._cache.get(mm_hash) is None:
            self.update_state_after_alloc(request, index)


class RblnECCPUWorker(ECCPUWorker):
    """Copies between the encoder cache and the shared region on the host."""

    def __init__(self, vllm_config: "VllmConfig") -> None:
        super().__init__(vllm_config)
        self._completed_saves: list[str] = []
        self._completed_loads: list[int] = []

    def save_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        mm_hash: str,
        connector_metadata: ECCPUConnectorMetadata,
    ) -> None:
        """Copy encoder output bytes into the assigned shared-memory blocks."""
        if not self._is_save_rank:
            return
        block_ids = connector_metadata.saves.get(mm_hash)
        if block_ids is None:
            return

        src = encoder_cache[mm_hash]
        # A load views the bytes back in the model dtype.
        assert src.dtype == self._dtype, (
            f"EC: encoder output dtype {src.dtype} does not match cache dtype "
            f"{self._dtype} for mm_hash={mm_hash}."
        )
        block_size = self._region.block_size_bytes
        total_bytes = src.numel() * src.element_size()
        num_full_blocks, tail_bytes = divmod(total_bytes, block_size)
        required_blocks = num_full_blocks + bool(tail_bytes)
        allocated_blocks = len(block_ids)
        assert required_blocks == allocated_blocks, (
            f"EC: encoder output block count mismatch for mm_hash={mm_hash}: "
            f"expected {required_blocks}, allocated {allocated_blocks} "
            f"(shape={list(src.shape)}, block size={block_size} bytes)."
        )

        # Store one byte stream; an encoder output row may span blocks.
        src_bytes = src.reshape(-1).view(torch.int8)
        full_bytes = num_full_blocks * block_size

        if num_full_blocks:
            full_blocks = src_bytes[:full_bytes].view(num_full_blocks, block_size)
            self._region.blocks[block_ids[:num_full_blocks]] = full_blocks

        if tail_bytes:
            last_block_id = block_ids[num_full_blocks]
            self._region.blocks[last_block_id, :tail_bytes] = src_bytes[full_bytes:]
        self._completed_saves.append(mm_hash)

    def start_load_caches(
        self,
        encoder_cache: dict[str, torch.Tensor],
        connector_metadata: ECCPUConnectorMetadata,
    ) -> None:
        """Copy shared blocks into encoder outputs, dropping block padding."""
        for mm_hash, load in connector_metadata.loads.items():
            transfer_id, block_ids, shape = load
            copied_blocks = self._region.blocks[block_ids]
            flat_embeddings = copied_blocks.view(self._dtype).view(-1)
            num_elements = shape[0] * shape[1]
            embeddings = flat_embeddings[:num_elements].view(shape)
            encoder_cache[mm_hash] = embeddings
            self._completed_loads.append(transfer_id)

    def build_connector_worker_meta(self) -> ECCPUWorkerMetadata | None:
        if not self._completed_saves and not self._completed_loads:
            return None
        meta = ECCPUWorkerMetadata(
            completed_saves=self._completed_saves,
            completed_loads=self._completed_loads,
        )
        self._completed_saves, self._completed_loads = [], []
        return meta


class RblnECCPUConnector(ECCPUConnector):
    """ECCPUConnector whose worker copies on the host."""

    def _make_worker(self, vllm_config: "VllmConfig") -> RblnECCPUWorker:
        return RblnECCPUWorker(vllm_config)

    def _make_scheduler(self, vllm_config: "VllmConfig") -> RblnECCPUScheduler:
        # NOTE(RBLN): a producer and a consumer reach each other only through
        # NIXL, so it is always on for them. ec_both keeps upstream's default,
        # a CPU tier of its own.
        ec_config = vllm_config.ec_transfer_config
        if ec_config.ec_role != "ec_both":
            ec_config.ec_connector_extra_config["ec_enable_nixl"] = True
        return RblnECCPUScheduler(vllm_config)

    def ensure_cache_available(
        self,
        request: "Request",
        num_computed_tokens: int,
        local_cache_hashes: Collection[str] | None = None,
    ) -> bool:
        scheduler = self.connector_scheduler
        assert isinstance(scheduler, RblnECCPUScheduler)
        return scheduler.ensure_cache_available(
            request, num_computed_tokens, local_cache_hashes
        )

    def start_save_caches(
        self, encoder_cache: dict[str, torch.Tensor] | None = None, **kwargs
    ) -> None:
        # NOTE(RBLN): the runner's EC wrapper calls this before encoding, to
        # save outputs already in the runner cache; it saves the new ones itself
        # once the step has encoded them.
        if encoder_cache is None:
            return
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, ECCPUConnectorMetadata)
        for mm_hash in metadata.saves:
            if mm_hash in encoder_cache:
                self.save_caches(encoder_cache, mm_hash)

    def get_cache_capacity_error(
        self, request: "Request", worker_cache_hashes: Collection[str] = ()
    ) -> RequestError | None:
        """Return a capacity error with guidance on increasing ec_cpu_bytes."""
        scheduler = self.connector_scheduler
        assert isinstance(scheduler, RblnECCPUScheduler)
        return scheduler.get_cache_capacity_error(request, worker_cache_hashes)

    def can_allocate_request(self, request: "Request") -> bool:
        """Check if missing outputs fit now without evicting required cache hits."""
        scheduler = self.connector_scheduler
        assert isinstance(scheduler, RblnECCPUScheduler)
        return scheduler.can_allocate_request(request)

    def protect_cache_entries(
        self, mm_hashes: Iterable[str]
    ) -> AbstractContextManager[None]:
        """Keep producer cache hits resident while allocating other outputs."""
        scheduler = self.connector_scheduler
        assert isinstance(scheduler, RblnECCPUScheduler)
        return scheduler.protect_cache_entries(mm_hashes)

    def update_state_after_cache_hit(self, request: "Request", index: int) -> None:
        """Queue a save for a runner hit missing from shared memory."""
        scheduler = self.connector_scheduler
        assert isinstance(scheduler, RblnECCPUScheduler)
        scheduler.update_state_after_cache_hit(request, index)
