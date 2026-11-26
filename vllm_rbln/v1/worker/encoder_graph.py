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

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.utils import EncoderInputBuffers, run_mm_encoder


class RBLNEncoderGraphManager:
    """Upstream's `EncoderCudaGraphManager` for a compiled RBLN encoder, which
    upstream's EncoderRunner calls in its place: one graph per token budget,
    compiled and warmed up rather than captured, each item's runs (an image, a
    video frame or segment) one at a time in the smallest budget that holds
    the run. Nothing runs eagerly, so a run larger than every budget is
    refused. Precomputed embeddings carry no pixels and go to the model."""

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
        self.specs = {
            budget: model.get_rbln_encoder_input_specs(budget)
            for budget in self.token_budgets
        }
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

    def warmup(self) -> None:
        assert self.encoder is not None
        with torch.inference_mode():
            for budget in sorted(self.token_budgets, reverse=True):
                self.encoder(
                    *self.input_buffers.warmup_inputs(
                        self.bucket_sizes[budget], fill_overrides={}
                    )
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
        if "pixel_values" not in mm_kwargs and "pixel_values_videos" not in mm_kwargs:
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
                        shape[spec.axis] = bucket_size
                        full = tensor.new_full(shape, spec.pad)
                        full.narrow(spec.axis, 0, num_rows).copy_(tensor)
                        tensor = full
                    padded.append(tensor)
                staged = self.input_buffers.stage(bucket_size, padded, num_rows)
                embeds.append(run_mm_encoder(encoder, staged, num_tokens))
            assert num_item_rows == item_spec.input_size, (item_spec, num_item_rows)
            outputs.append(torch.cat(embeds))
        return outputs
