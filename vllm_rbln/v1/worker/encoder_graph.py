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

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm_rbln.models.interfaces import EncoderInput, SupportsRBLNEncoderGraph

if TYPE_CHECKING:
    from torch_rbln.memory import HostMemoryRegistration


class EncoderInputBuffers:
    """Reuse device input buffers by bucket.

    stage() and warmup_inputs() update tensors returned by earlier calls for
    the same bucket in place. Prefix copies can leave old padding values, so
    callers must refresh the attention mask for each input.
    """

    def __init__(
        self,
        device: torch.device | str,
        dtype: torch.dtype,
        *,
        specs_by_bucket: Mapping[int, Sequence[EncoderInput]],
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        self._specs_by_bucket = dict(specs_by_bucket)
        self._buffers_by_bucket: dict[int, list[torch.Tensor]] = {}
        self._registered_host_buffers: dict[
            tuple[int, str], tuple[torch.Tensor, HostMemoryRegistration] | None
        ] = {}

    def _get_or_create_registered_host_buffer(
        self, bucket_size: int, spec: EncoderInput
    ) -> torch.Tensor | None:
        if self.device.type != "rbln":
            return None
        key = (bucket_size, spec.name)
        if key in self._registered_host_buffers:
            cached = self._registered_host_buffers[key]
            return cached[0] if cached is not None else None

        dtype = spec.dtype or self.dtype
        nbytes = spec.nbytes(self.dtype)
        with torch.inference_mode(False):
            host = torch.rbln.huge_host_empty(nbytes).view(dtype).view(spec.shape)
        registration = torch.rbln.host_register_memory(host, device=self.device)
        if registration.covers(host.data_ptr(), nbytes):
            self._registered_host_buffers[key] = (host, registration)
            return host

        registration.close()
        self._registered_host_buffers[key] = None
        return None

    def _get_or_create_bucket(
        self,
        bucket_size: int,
    ) -> tuple[Sequence[EncoderInput], list[torch.Tensor]]:
        specs = self._specs_by_bucket[bucket_size]
        buffers = self._buffers_by_bucket.get(bucket_size)
        if buffers is None:
            # Plain tensors, not inference tensors: staging writes them in place
            # inside and outside inference mode alike.
            with torch.inference_mode(False):
                buffers = [self._allocate_input(spec) for spec in specs]
            self._buffers_by_bucket[bucket_size] = buffers
        return specs, buffers

    def _allocate_input(self, spec: EncoderInput) -> torch.Tensor:
        dtype = spec.dtype or self.dtype
        buffer = torch.full(spec.shape, spec.pad, dtype=dtype, device=self.device)
        if self.device.type == "rbln" and spec.use_registered_host_buffer:
            # Streamed patches start in flat device memory on node 0, chiplet 0.
            torch.rbln.bind_device_memory(buffer)
        return buffer

    def warmup_inputs(
        self,
        bucket_size: int,
        *,
        fill_overrides: Mapping[str, float],
    ) -> list[torch.Tensor]:
        """Fill the bucket for warmup and prepare its host staging buffers."""
        specs, buffers = self._get_or_create_bucket(bucket_size)
        for spec, buffer in zip(specs, buffers, strict=True):
            if spec.use_registered_host_buffer:
                self._get_or_create_registered_host_buffer(bucket_size, spec)
            buffer.fill_(fill_overrides.get(spec.name, spec.pad))
        return buffers

    def stage(
        self,
        bucket_size: int,
        input_tensors: Sequence[torch.Tensor],
        num_valid: int,
    ) -> list[torch.Tensor]:
        """Copy each tensor over the whole buffer or its valid prefix.

        The shape must match the spec outside its axis. If allow_prefix_copy
        is False, the axis must also match in full.
        """
        specs, buffers = self._get_or_create_bucket(bucket_size)
        # Validate every input before writing any reused buffers.
        for spec, tensor in zip(specs, input_tensors, strict=True):
            axis = spec.axis if spec.axis >= 0 else len(spec.shape) + spec.axis
            if (
                tensor.ndim != len(spec.shape)
                or tensor.shape[:axis] != spec.shape[:axis]
                or tensor.shape[axis + 1 :] != spec.shape[axis + 1 :]
            ):
                raise ValueError(
                    f"Encoder input {spec.name!r} has shape {tuple(tensor.shape)}, "
                    f"expected {spec.shape} with only bucket axis {spec.axis} "
                    "allowed to vary"
                )
            length = tensor.shape[spec.axis]
            if length == spec.shape[spec.axis]:
                continue
            if not spec.allow_prefix_copy:
                raise ValueError(
                    f"Encoder input {spec.name!r} requires a full "
                    f"{spec.shape[spec.axis]}-entry tensor "
                    f"along axis {spec.axis}, got {length} entries"
                )
            assert length == num_valid, (
                f"{spec.name!r} received {length} entries for "
                f"{num_valid} valid entries in a {bucket_size}-entry bucket"
            )
        for buffer, spec, tensor in zip(buffers, specs, input_tensors, strict=True):
            length = tensor.shape[spec.axis]
            full = length == spec.shape[spec.axis]
            dst = buffer if full else buffer.narrow(spec.axis, 0, length)
            if (
                spec.use_registered_host_buffer
                and length
                and tensor.device.type == "cpu"
            ):
                host = self._get_or_create_registered_host_buffer(bucket_size, spec)
                if host is not None:
                    host = host if full else host.narrow(spec.axis, 0, length)
                    host.copy_(tensor)
                    tensor = host
            dst.copy_(tensor)
        return buffers


class RBLNEncoderGraphManager:
    """Upstream's `EncoderCudaGraphManager` for a compiled RBLN encoder, which
    upstream's EncoderRunner calls in its place: one graph per token budget,
    compiled and warmed up rather than captured, each item's runs (an image, a
    video frame or segment, an audio window) one at a time in the smallest
    budget that holds the run, each run's carried outputs fed to the item's
    next. Nothing runs eagerly, so a run larger than every budget is refused.
    Precomputed embeddings carry no encoder inputs and go to the model."""

    def __init__(
        self,
        model: SupportsRBLNEncoderGraph,
        token_budgets: list[int],
        device: torch.device,
    ) -> None:
        assert token_budgets, "a model without a vision encoder has no manager"
        self.model = model
        self.module = model.get_rbln_encoder_module().eval()
        self.token_budgets = sorted(token_budgets)
        specs = {
            budget: model.get_rbln_encoder_input_specs(budget)
            for budget in self.token_budgets
        }
        self.specs = {
            budget: [spec for spec in budget_specs if not spec.carried]
            for budget, budget_specs in specs.items()
        }
        self.carried_specs = {
            budget: [spec for spec in budget_specs if spec.carried]
            for budget, budget_specs in specs.items()
        }
        # A run's carried outputs are read by the item's next run, so the
        # compiled encoder must not reuse their buffers.
        self.carries_state = any(self.carried_specs.values())
        self._initial_states: dict[int, list[torch.Tensor]] = {}
        # The buffers are keyed by their entries along the inputs' axis.
        self.bucket_sizes = {
            budget: specs[0].shape[specs[0].axis]
            for budget, specs in self.specs.items()
        }
        # The inputs a spec gives no dtype take the tower's.
        self.input_buffers = EncoderInputBuffers(
            device,
            next(self.module.parameters()).dtype,
            specs_by_bucket={
                self.bucket_sizes[budget]: specs for budget, specs in self.specs.items()
            },
        )
        self.encoder: Callable[..., torch.Tensor] | None = None

    def compile(self, compile_fn: Callable[[nn.Module], nn.Module]) -> None:
        self.encoder = compile_fn(self.module)

    def _initial_state(self, budget: int) -> list[torch.Tensor]:
        """The carried inputs of an item's first run, filled with their pads."""
        state = self._initial_states.get(budget)
        if state is None:
            buffers = self.input_buffers
            state = [
                torch.full(
                    spec.shape,
                    spec.pad,
                    dtype=spec.dtype or buffers.dtype,
                    device=buffers.device,
                )
                for spec in self.carried_specs[budget]
            ]
            self._initial_states[budget] = state
        return state

    def warmup(self) -> None:
        assert self.encoder is not None
        with torch.inference_mode():
            for budget in sorted(self.token_budgets, reverse=True):
                self.encoder(
                    *self.input_buffers.warmup_inputs(
                        self.bucket_sizes[budget], fill_overrides={}
                    ),
                    *self._initial_state(budget),
                )

    def is_captured(self) -> bool:
        return self.encoder is not None

    def supports_modality(self, modality: str) -> bool:
        # The model's encoder takes every modality it is sent.
        return True

    def execute(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor] | None:
        """Each item's embeddings on the host, its runs' rows joined; None for
        precomputed embeddings, which upstream's EncoderRunner hands to
        `embed_multimodal` instead."""
        if not any(key in mm_kwargs for key in self.model.rbln_encoder_input_keys):
            return None
        encoder = self.encoder
        assert encoder is not None
        axis = self.specs[self.token_budgets[0]][0].axis
        outputs = []
        item_specs = self.model.get_encoder_cudagraph_item_specs(mm_kwargs)
        for index, item_spec in enumerate(item_specs):
            item = self.model.select_encoder_cudagraph_items(mm_kwargs, [index])
            rows_per_token, rest = divmod(item_spec.input_size, item_spec.output_tokens)
            assert not rest, item_spec
            embeds = []
            num_item_rows = 0
            state: list[torch.Tensor] | None = None
            for inputs in self.model.prepare_rbln_encoder_replay_buffers(item):
                num_rows = inputs[0].shape[axis]
                num_item_rows += num_rows
                num_tokens = num_rows // rows_per_token
                budget = next((b for b in self.token_budgets if b >= num_tokens), None)
                if budget is None:
                    raise ValueError(
                        f"An encoder run of {num_tokens} output tokens exceeds "
                        f"the vision encoder's largest token budget, "
                        f"{self.token_budgets[-1]}."
                    )
                bucket_size = self.bucket_sizes[budget]
                # An input staged in full takes the pad past the run's rows; the
                # rest copy the run's rows only, whose leftovers the mask hides.
                padded = []
                for spec, tensor in zip(self.specs[budget], inputs, strict=True):
                    if not spec.allow_prefix_copy:
                        shape = list(tensor.shape)
                        shape[spec.axis] = spec.shape[spec.axis]
                        full = tensor.new_full(shape, spec.pad)
                        full.narrow(spec.axis, 0, tensor.shape[spec.axis]).copy_(tensor)
                        tensor = full
                    padded.append(tensor)
                staged = self.input_buffers.stage(bucket_size, padded, num_rows)
                if state is None:
                    state = self._initial_state(budget)
                embed = encoder(*staged, *state)
                if state:
                    embed, *state = embed
                embeds.append(embed[:num_tokens].cpu())
            assert num_item_rows == item_spec.input_size, (item_spec, num_item_rows)
            outputs.append(torch.cat(embeds))
        return outputs
