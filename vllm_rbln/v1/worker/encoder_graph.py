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

from collections.abc import Callable, Iterable, Mapping, Sequence

import torch

import vllm_rbln.utils as rbln_utils
from vllm_rbln.utils import (
    EncoderInput,
    EncoderInputBuffers,
    VisionEncoderInput,
    VisionEncoderSpec,
)


class EncoderGraphManager:
    """Warm up and execute bucketed vision encoder graphs with reusable buffers."""

    def __init__(
        self,
        encoder: Callable[..., torch.Tensor],
        *,
        specs_by_bucket: Mapping[int, Sequence[EncoderInput]],
        device: torch.device | str,
        dtype: torch.dtype,
        output_dtype: torch.dtype | None = None,
        output_has_batch_dim: bool = False,
        warmup_input: Callable[[int], VisionEncoderInput] | None = None,
    ) -> None:
        self.encoder = encoder
        self._bucket_sizes = tuple(specs_by_bucket)
        self.input_buffers = EncoderInputBuffers(
            device, dtype, specs_by_bucket=specs_by_bucket
        )
        self._output_dtype = output_dtype
        self._output_has_batch_dim = output_has_batch_dim
        self._warmup_input = warmup_input

    @classmethod
    def from_spec(
        cls, spec: VisionEncoderSpec, encoder: Callable[..., torch.Tensor]
    ) -> "EncoderGraphManager":
        return cls(
            encoder,
            specs_by_bucket={
                size: spec.input_specs(size) for size in spec.bucket_sizes
            },
            device=spec.device,
            dtype=spec.dtype,
            output_dtype=spec.output_dtype,
            output_has_batch_dim=spec.output_has_batch_dim,
            warmup_input=spec.warmup_input,
        )

    def _encode(self, *inputs: torch.Tensor) -> torch.Tensor:
        output = self.encoder(*inputs)
        return output[0] if self._output_has_batch_dim else output

    def encode(self, encoder_input: VisionEncoderInput) -> torch.Tensor:
        inputs = self.input_buffers.stage(
            encoder_input.bucket_size, encoder_input.tensors, encoder_input.num_patches
        )
        return rbln_utils.run_mm_encoder(
            self._encode, inputs, encoder_input.num_embeddings, dtype=self._output_dtype
        )

    @torch.inference_mode()
    def execute(
        self, items: Iterable[Iterable[VisionEncoderInput]]
    ) -> list[torch.Tensor]:
        outputs = []
        for item in items:
            segments = [self.encode(encoder_input) for encoder_input in item]
            outputs.append(segments[0] if len(segments) == 1 else torch.cat(segments))
        return outputs

    @torch.inference_mode()
    def warmup(self) -> None:
        for bucket_size in self._bucket_sizes:
            if self._warmup_input is not None:
                self.encode(self._warmup_input(bucket_size))
            else:
                # A full bucket has no masked keys.
                inputs = self.input_buffers.warmup_inputs(
                    bucket_size, fill_overrides={"key_bias": 0.0}
                )
                self.encoder(*inputs)
