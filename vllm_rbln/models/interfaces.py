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

"""Model capabilities the RBLN vLLM path needs beyond upstream's interfaces."""

from math import prod
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NamedTuple,
    Protocol,
    runtime_checkable,
)

import torch
from torch import nn
from vllm.model_executor.models.interfaces import supports_multimodal_embeddings
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class EncoderInput(NamedTuple):
    """Shape and staging policy for one encoder input. An aux cache is state the
    encoder updates in place from one run of an item to the next, as a KV
    cache: allocated once on the device, filled with its pad, and passed to
    every run after the staged inputs. Aux caches come last and are not
    staged."""

    name: str
    shape: tuple[int, ...]
    axis: int
    pad: float
    dtype: torch.dtype | None = None
    allow_prefix_copy: bool = True
    use_registered_host_buffer: bool = False
    aux_cache: bool = False

    def nbytes(self, default_dtype: torch.dtype) -> int:
        return prod(self.shape) * (self.dtype or default_dtype).itemsize


def supports_rbln_multimodal_embeddings(model: object) -> bool:
    # Scheduling needs the same opt-in before the draft is instantiated.
    model_cls = model if isinstance(model, type) else type(model)
    opted_in = getattr(model_cls, "supports_rbln_multimodal_embeddings", False) is True
    return opted_in and supports_multimodal_embeddings(model_cls)


@runtime_checkable
class SupportsRBLNEncoderGraph(Protocol):
    """An encoder that `RBLNEncoderGraphManager` runs: compiled once per token
    budget, one image, video frame or audio window a run, its inputs staged
    into the padded buffers of the smallest budget that holds the run.

    The first two methods are upstream's `SupportsEncoderCudaGraph` ones, so a
    model inherits upstream's. The others stand in for its capture and replay
    methods: a CUDA graph packs several items a replay and falls back to eager,
    neither of which a compiled RBLN encoder can do. The names differ from
    upstream's, so an inherited CUDA method is never taken for an RBLN one.
    """

    supports_rbln_encoder_graph: ClassVar[Literal[True]] = True
    rbln_encoder_input_keys: ClassVar[tuple[str, ...]] = (
        "pixel_values",
        "pixel_values_videos",
    )
    """The `mm_kwargs` keys of the encoder's inputs; kwargs with none of them
    carry precomputed embeddings, which go to `embed_multimodal`."""

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]: ...

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]: ...

    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: "VllmConfig") -> list[int]:
        """The output tokens of one encoder run the encoder compiles a graph
        each for; empty when the model takes no image or video. A function of
        config alone: the frontend bounds an mm prefix LM's ranges by the
        largest."""
        ...

    def get_rbln_encoder_module(self) -> nn.Module:
        """The encoder to compile, taking the input specs' tensors in order."""
        ...

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        """The encoder's inputs at `token_budget`, each padded with its `pad`
        past a run's rows along its `axis`."""
        ...

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """One item's encoder runs, in order: each the tensors of the input
        specs that are not aux caches, the first holding the run's rows along
        its spec's axis."""
        ...


__all__ = [
    "SupportsRBLNEncoderGraph",
    "supports_rbln_multimodal_embeddings",
]
