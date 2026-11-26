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

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, runtime_checkable

import torch
from torch import nn
from typing_extensions import TypeIs
from vllm.model_executor.models.interfaces import supports_multimodal_embeddings
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

from vllm_rbln.utils import EncoderInput

if TYPE_CHECKING:
    from vllm.config import VllmConfig


@runtime_checkable
class SupportsRBLNMultiModal(Protocol):
    """A multimodal model whose ``forward()`` merges image embeddings itself.

    vLLM merges multimodal embeddings outside ``forward()``: the runner calls
    ``embed_input_ids(input_ids, multimodal_embeddings=..., is_multimodal=...)``
    and hands the result in as ``inputs_embeds``. The RBLN compiled graph takes a
    fixed set of inputs, so the runner instead stages the per-token embeddings as
    ``mm_embeds`` ``[B, L, H]`` and a 0/1 ``mm_mask`` ``[B, L, 1]``, and the model
    selects between them and its text embeddings inside the graph. Where the mask
    is 0, ``mm_embeds`` holds finite leftovers rather than zeros: select, not add.

    Only a model declaring this takes the runner's multimodal path. An upstream
    multimodal model accepts the two kwargs through ``**kwargs`` and ignores
    them, which would run the encoder for nothing and answer as if text-only.
    """

    merges_mm_embeds_in_graph: ClassVar[Literal[True]] = True
    mm_encoder_patch_buckets: list[int]
    """Resolved, sorted, unique patch counts used by encoder warmup."""

    def compile_mm_encoder(self, compile_fn: Callable[[nn.Module], nn.Module]) -> None:
        """Compile the multimodal encoder with the runner's compile wrapper. A
        rank that owns no encoder returns without calling ``compile_fn``."""
        ...

    def warmup_mm_encoder(self) -> None:
        """Run every encoder graph once; return if this rank owns no encoder."""
        ...


def supports_rbln_multimodal(model: object) -> TypeIs[SupportsRBLNMultiModal]:
    return getattr(model, "merges_mm_embeds_in_graph", False) is True


def supports_rbln_multimodal_embeddings(model: object) -> bool:
    # Scheduling needs the same opt-in before the draft is instantiated.
    model_cls = model if isinstance(model, type) else type(model)
    opted_in = getattr(model_cls, "supports_rbln_multimodal_embeddings", False) is True
    return opted_in and supports_multimodal_embeddings(model_cls)


@runtime_checkable
class SupportsRBLNMmPrefix(Protocol):
    """An mm prefix LM (upstream's ``is_mm_prefix_lm``) the RBLN vLLM path serves.

    Each multimodal embedding range attends both ways on sliding layers only. A
    prefill chunk never splits a range, and each row reads keys up to its range's
    end.
    """

    @classmethod
    def max_mm_prefix_range_len(cls, vllm_config: "VllmConfig") -> int:
        """The most positions one embeds range can span; the longest prefill chunk
        must hold it. A function of config alone, so the frontend, which has no
        model, refuses a request whose range the compiled graphs cannot run."""
        ...


def supports_rbln_mm_prefix(model: object) -> TypeIs[SupportsRBLNMmPrefix]:
    return isinstance(model, SupportsRBLNMmPrefix)


@runtime_checkable
class SupportsRBLNEncoderGraph(Protocol):
    """A vision encoder that `RBLNEncoderGraphManager` runs: compiled once per
    token budget, one image or video frame a run, its inputs staged into the
    padded buffers of the smallest budget that holds the frame.

    The first two methods are upstream's `SupportsEncoderCudaGraph` ones, so a
    model inherits upstream's. The others stand in for its capture and replay
    methods: a CUDA graph packs several items a replay and falls back to eager,
    neither of which a compiled RBLN encoder can do. The names differ from
    upstream's, so an inherited CUDA method is never taken for an RBLN one.
    """

    supports_rbln_encoder_graph: ClassVar[Literal[True]] = True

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
        past a frame's rows along its `axis`."""
        ...

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """One item's encoder runs, in order: each the input specs' tensors at
        the run's rows, which the first input carries along its spec's axis."""
        ...


__all__ = [
    "SupportsRBLNEncoderGraph",
    "SupportsRBLNMmPrefix",
    "SupportsRBLNMultiModal",
    "supports_rbln_mm_prefix",
    "supports_rbln_multimodal",
    "supports_rbln_multimodal_embeddings",
]
