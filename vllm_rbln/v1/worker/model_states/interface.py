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
"""What the runner leaves to the model: upstream's `gpu/model_states` ModelState.

Upstream's class cannot be reused: its inputs are device tensors built on the
GPU, and it plans CUDA graphs. The names and the call order are upstream's.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
from vllm.v1.worker.gpu.model_states import interface as upstream
from vllm.v1.worker.utils import AttentionGroup

from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.v1.worker.attn_utils import KVCaches
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.mm.rope import RopeState
from vllm_rbln.v1.worker.states import RequestState
from vllm_rbln.v1.worker.utils import mm_encoder_on_host

if TYPE_CHECKING:
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager


class ModelState(ABC):
    # Whether every decode step runs the verification window, drafts or not,
    # as for EAGLE and MTP; else a step without drafts runs one token.
    fixed_decode_window = False
    # M-RoPE positions, for a state whose model takes them.
    rope_state: RopeState | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.model = model
        self.device = device
        self.supports_mm_inputs = encoder_cache is not None
        self.encoder_graph_manager: RBLNEncoderGraphManager | None = None
        if encoder_cache is not None:
            self.encoder_cache = encoder_cache
            # Where `merge_mm_embeds` finds the text embeddings, as an attribute
            # path from the model, so the weight-free compile resolves them.
            language_model = model.get_language_model()  # type: ignore[operator]
            self.language_model_path = next(
                name.split(".") if name else []
                for name, module in model.named_modules()
                if module is language_model
            )
            # As upstream builds its encoder CUDA graph manager here, into the
            # runner's slot for it. Only the first stage owns the encoder; the
            # runner refuses a model without one (check_rbln_multimodal).
            if isinstance(model, SupportsRBLNEncoderGraph) and (
                get_pp_group().is_first_rank
            ):
                budgets = model.get_rbln_encoder_token_budgets(vllm_config)
                if budgets:
                    # NOTE(RBLN): with no NPU the encoder's inputs are staged
                    # on the host, where load_model put its weights.
                    self.encoder_graph_manager = RBLNEncoderGraphManager(
                        model,
                        budgets,
                        torch.device("cpu")
                        if mm_encoder_on_host(vllm_config)
                        else device,
                    )
            # The encoder runs on the host and returns host tensors, which
            # the compiled graph merges with the text embeddings.
            self.encoder_runner = EncoderRunner(
                model=cast(SupportsMultiModal, model),
                max_num_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
                hidden_size=self.mm_embeds_size(),
                encoder_cache=encoder_cache,
                dtype=self.model_config.dtype,
                device=torch.device("cpu"),
                cudagraph_manager=cast(
                    "EncoderCudaGraphManager | None", self.encoder_graph_manager
                ),
            )

    # Upstream's, which reads only the model.
    get_supported_generation_tasks = upstream.ModelState.get_supported_generation_tasks

    def mm_embeds_size(self) -> int:
        """The width of a staged `mm_embeds` row: the language model's input
        embedding, or more where the encoder's rows carry more."""
        return self.model_config.get_inputs_embeds_size()

    def text_embeds(self, model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
        """The language model's text embeddings, inside the forward graph."""
        language_model = model
        for name in self.language_model_path:
            language_model = getattr(language_model, name)
        return language_model.embed_input_ids(input_ids)

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        return None

    def remove_request(self, req_id: str) -> None:
        """Called while the request still holds its slot."""
        return None

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """Hook run after the KV cache tensors are allocated and bound."""
        return None

    def preprocess_state(self, input_batch: InputBatch) -> None:
        """Hook run on real batches before the forward."""
        return None

    def postprocess_state(
        self, idx_mapping: np.ndarray, num_sampled: np.ndarray
    ) -> None:
        """Hook run once a step's tokens are known: `num_sampled` a request,
        0 for a prefill chunk that samples none."""
        return None

    @abstractmethod
    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor]:
        """Model inputs beyond `input_ids` and `positions`, or in place of them:
        device tensors at the batch's padded shape, passed by name to the model,
        except `positions`, which the runner takes on the host and stages.
        """
        raise NotImplementedError

    @abstractmethod
    def prepare_dummy_inputs(
        self, num_reqs: int, num_tokens: int
    ) -> dict[str, torch.Tensor]:
        """`prepare_inputs` for a warm-up batch, so warm-up compiles the graph
        a real step of the same shape runs."""
        raise NotImplementedError

    @abstractmethod
    def prepare_attn(
        self,
        input_batch: InputBatch,
        block_tables: tuple[Any, ...],
        attn_groups: list[list[AttentionGroup]],
        kv_caches: KVCaches,
    ) -> dict[str, Any]:
        """Per-layer attention metadata, which the forward context carries."""
        raise NotImplementedError

    # Upstream's, which reads only the encoder runner and cache.
    execute_mm_encoder = upstream.ModelState.execute_mm_encoder

    def gather_mm_embeddings(
        self, input_batch: InputBatch, shift: int = 0
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Upstream's: the cached embeddings the step's tokens take, and the
        flat mask of those tokens over the step's requests; `shift` tokens
        ahead for a drafter, whose inputs lead the target's by its lookahead."""
        num_scheduled = input_batch.num_scheduled_tokens
        # As upstream's drafter: a lookahead image the scheduler left unencoded
        # takes the token embeddings instead of failing the cache lookup.
        return self.encoder_runner.gather_mm_embeddings(
            input_batch.req_ids,
            int(num_scheduled.sum()),
            num_scheduled,
            np.concatenate(([0], np.cumsum(num_scheduled))),
            input_batch.prefill_len_np,
            input_batch.num_computed_tokens_np,
            draft_lookahead=shift,
        )

    def prepare_mm_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
    ) -> tuple[list[tuple[int, int, torch.Tensor]], torch.Tensor]:
        """Upstream's `prepare_inputs_embeds` short of the merge, which the
        compiled graph runs: the `(request, first row, rows)` runs of the step's
        multimodal embeddings, and the [num_reqs, query_len, 1] mask of the
        rows they replace, in the model dtype."""
        self.execute_mm_encoder(scheduled_encoder_inputs)
        return self.mm_embed_runs(input_batch)

    def mm_embed_runs(
        self, input_batch: InputBatch, shift: int = 0
    ) -> tuple[list[tuple[int, int, torch.Tensor]], torch.Tensor]:
        """`prepare_mm_embeds` from what the encoder cache holds, `shift`
        tokens ahead as `gather_mm_embeddings`."""
        mm_embeds, is_mm_embed = self.gather_mm_embeddings(input_batch, shift)
        embeds = torch.cat(mm_embeds) if mm_embeds else None
        query_len = input_batch.input_ids.shape[1]
        mask = torch.zeros(input_batch.num_reqs, query_len, dtype=torch.bool)
        rows: list[tuple[int, int, torch.Tensor]] = []
        taken = start = 0
        for req, num_tokens in enumerate(input_batch.num_scheduled_tokens.tolist()):
            req_mask = is_mm_embed[start : start + num_tokens]
            start += num_tokens
            mask[req, :num_tokens] = req_mask
            edges = torch.nn.functional.pad(req_mask.to(torch.int8), (1, 1)).diff()
            run_starts = (edges == 1).nonzero().flatten().tolist()
            run_ends = (edges == -1).nonzero().flatten().tolist()
            for run_start, run_end in zip(run_starts, run_ends, strict=True):
                assert embeds is not None
                run = embeds[taken : taken + run_end - run_start]
                rows.append((req, run_start, run.to(self.model_config.dtype)))
                taken += run_end - run_start
        assert embeds is None or taken == embeds.shape[0]
        return rows, mask.to(self.model_config.dtype).unsqueeze(-1)

    def merge_mm_embeds(
        self, model: nn.Module, model_inputs: dict[str, Any]
    ) -> dict[str, Any]:
        """Traced into the forward graph: upstream's merge of the step's
        multimodal embeddings, `prepare_mm_embeds`'s staged `mm_embeds` where
        `mm_mask` is 1 and the language model's text embeddings elsewhere,
        handed to the model as `inputs_embeds`. Other inputs pass unchanged.
        `model` is the graph's own reference to `self.model`: the weight-free
        compile resolves a weight only by its name under that reference."""
        mm_embeds = model_inputs.pop("mm_embeds", None)
        if mm_embeds is None:
            return model_inputs
        text_embeds = self.text_embeds(model, model_inputs["input_ids"])
        model_inputs["inputs_embeds"] = torch.where(
            model_inputs.pop("mm_mask") > 0.5, mm_embeds, text_embeds
        )
        model_inputs["input_ids"] = None
        return model_inputs

    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Traced into the logits graph."""
        return self.model.compute_logits(hidden_states)  # type: ignore[operator]
