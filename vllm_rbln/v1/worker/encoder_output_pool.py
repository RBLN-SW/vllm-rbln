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


from weakref import WeakValueDictionary

import torch


class EncoderOutputBufferPool:
    """Keep released, same-shape encoder cache buffers available for reuse."""

    def __init__(self, capacity_bytes: int, padding_bytes: int = 0) -> None:
        self._capacity_bytes = capacity_bytes + padding_bytes
        self._padding_bytes = padding_bytes
        self._owned: WeakValueDictionary[int, torch.Tensor] = WeakValueDictionary()
        self._active_padding: dict[int, int] = {}
        self._idle: dict[
            tuple[torch.device, torch.dtype, tuple[int, ...]],
            tuple[torch.Tensor, torch.Event],
        ] = {}

    def acquire(self, source: torch.Tensor, num_rows: int) -> torch.Tensor:
        return self._acquire((num_rows, source.shape[-1]), source.dtype, source.device)

    def acquire_direct(
        self,
        shape: tuple[int, int],
        dtype: torch.dtype,
        device: torch.device,
        valid_rows: int,
    ) -> torch.Tensor | None:
        # The scheduler budgets valid rows. Only the live bucket tails need
        # extra capacity; idle buffers can be evicted by the normal pool limit.
        padding = (shape[0] - valid_rows) * shape[1] * dtype.itemsize
        if sum(self._active_padding.values()) + padding > self._padding_bytes:
            return None
        buffer = self._acquire(shape, dtype, device)
        self._active_padding[id(buffer)] = padding
        return buffer

    def _acquire(
        self, shape: tuple[int, int], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        key = (device, dtype, shape)
        candidate = self._idle.get(key)
        if candidate is not None and candidate[1].query():
            buffer, _ = self._idle.pop(key)
            return buffer
        del candidate

        nbytes = shape[0] * shape[1] * dtype.itemsize
        used_bytes = sum(buffer.nbytes for buffer in self._owned.values())
        # Idle buffers share the scheduler's cache budget with live outputs.
        while self._idle and used_bytes + nbytes > self._capacity_bytes:
            buffer, _ = self._idle.pop(next(iter(self._idle)))
            used_bytes -= buffer.nbytes
            # Dropping this entry follows the normal tensor destruction path.
            del buffer

        buffer = torch.empty(shape, dtype=dtype, device=device)
        torch.rbln.bind_device_memory(buffer)
        self._owned[id(buffer)] = buffer
        return buffer

    def release(self, buffer: torch.Tensor) -> None:
        # Precomputed embeddings and connector imports do not belong to this pool.
        if self._owned.get(id(buffer)) is not buffer:
            return
        self._active_padding.pop(id(buffer), None)
        if buffer.nbytes > self._capacity_bytes:
            return
        key = (buffer.device, buffer.dtype, tuple(buffer.shape))
        # The scheduler's release can precede completion of submitted device reads.
        event = torch.rbln.current_stream(buffer.device).record_event()
        self._idle[key] = (buffer, event)

    def clear(self) -> None:
        self._idle.clear()
        self._owned.clear()
        self._active_padding.clear()
