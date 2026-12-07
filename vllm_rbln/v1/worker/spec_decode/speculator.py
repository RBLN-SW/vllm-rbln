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
"""The speculator interface: upstream's `gpu/spec_decode/speculator.py`
`BaseSpeculator` and `DraftModelSpeculator`, on the host token history.
Upstream's take device tensors and the GPU input batch; these draft from
`RequestState` on the host, where the RBLN runner keeps it, and return the
drafts there."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np
import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.models.interfaces import supports_multimodal_embeddings

from vllm_rbln.models.interfaces import supports_rbln_multimodal_embeddings
from vllm_rbln.v1.core.utils import is_strict_kv_producer
from vllm_rbln.v1.worker.attn_utils import KVCaches
from vllm_rbln.v1.worker.block_table import BlockTables
from vllm_rbln.v1.worker.bucketing.bucketing_manager import RBLNBucketingManager
from vllm_rbln.v1.worker.dp_utils import (
    DPStatus,
    ShapeConfig,
    determine_draft_batch_execution_and_padding,
)
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.input_stager import InputStager
from vllm_rbln.v1.worker.model_states.interface import ModelState
from vllm_rbln.v1.worker.states import RequestState


class BaseSpeculator(ABC):
    @abstractmethod
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        # [num_tokens, hidden] the target's, or its aux states for EAGLE3
        last_hidden_states: torch.Tensor | None,
        # [num_reqs]
        num_sampled: np.ndarray,
    ) -> np.ndarray:
        """[num_reqs, num_speculative_tokens] drafts, in batch order, from the
        history the step's sampled tokens already joined. No columns on a step
        the speculator skips, after which the scheduler has to schedule no
        drafts (`num_spec_tokens_to_schedule`)."""

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        """Requests finished (not preempted), before their slots are freed so
        their token history is still readable. No-op by default."""
        return

    def num_compiled_graphs(
        self,
        prefill_chunk_sizes: Sequence[int],
        decode_graph_shapes: Sequence[tuple[int, int, int | None]],
    ) -> int:
        """The draft graphs warm-up compiles beside the target's graphs of
        these shapes. A drafter on the host compiles none."""
        return 0


class DraftModelSpeculator(BaseSpeculator):
    """A drafter with a model of its own, compiled beside the target's, which
    drafts from the target's hidden states."""

    def __init__(
        self, vllm_config: VllmConfig, req_states: RequestState, device: torch.device
    ) -> None:
        spec = vllm_config.speculative_config
        assert spec is not None
        if spec.draft_sample_method != "greedy":
            raise NotImplementedError(
                f"draft_sample_method={spec.draft_sample_method!r} is not "
                "implemented yet."
            )
        if spec.index_share_for_mtp_iteration:
            raise NotImplementedError(
                "MTP top-k index sharing (index_share_for_mtp_iteration) is not "
                "supported on RBLN."
            )
        self.vllm_config = vllm_config
        self.speculative_config = spec
        self.req_states = req_states
        self.device = device
        self.num_speculative_steps = spec.num_speculative_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.input_stager = InputStager(device)
        parallel_config = vllm_config.parallel_config
        self.dp_size = parallel_config.data_parallel_size
        self.dp_rank = parallel_config.data_parallel_rank
        # A producer's drafts are verified by nobody: its draft passes only
        # write the KV the consumer's drafter reads, and compile no decode graph.
        self.strict_kv_producer = is_strict_kv_producer(vllm_config)

    @abstractmethod
    def load_draft_model(
        self, target_model: torch.nn.Module, target_attn_layer_names: set[str]
    ) -> torch.nn.Module:
        """Upstream's hook: the draft model, beside `target_model`."""

    @abstractmethod
    def compile_graphs(self, compile_graph: Callable[[Any], Any]) -> None:
        """Compile the draft graphs over `self.model`."""

    @abstractmethod
    def dummy_run(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor,
    ) -> None:
        """The draft graphs a target step of this shape reaches."""

    @abstractmethod
    def num_compiled_graphs(
        self,
        prefill_chunk_sizes: Sequence[int],
        decode_graph_shapes: Sequence[tuple[int, int, int | None]],
    ) -> int: ...

    def load_model(
        self, target_model: torch.nn.Module, compile_graph: Callable[[Any], Any]
    ) -> None:
        target_attn_layer_names = set(
            get_layers_from_vllm_config(
                self.vllm_config,
                AttentionLayerBase,  # type: ignore[type-abstract]
            )
        )
        self.model = self.load_draft_model(target_model, target_attn_layer_names)
        d2t = getattr(self.model, "draft_id_to_target_id", None)
        self.d2t = None if d2t is None else d2t.detach().cpu().numpy()
        # Under DP a draft with fused MoE joins its collective, so every rank
        # runs each of its passes, at a token dimension the ranks share.
        self.draft_has_moe = any(
            isinstance(module, MoERunner) for module in self.model.modules()
        )
        self.dp_lockstep = self.dp_size > 1 and self.draft_has_moe
        self.compile_graphs(compile_graph)

    def set_attn(
        self,
        attn_groups: list,
        block_tables: BlockTables,
        kv_caches: Callable[[], KVCaches | None],
        bucketing_manager: RBLNBucketingManager,
        dp_status: Callable[[], DPStatus | None],
        shape_config: ShapeConfig,
        model_state: ModelState,
    ) -> None:
        """Upstream's `set_attn`: the drafter builds its own passes' metadata
        over the runner's groups and block tables. `kv_caches` reads the
        runner's, which the dynamic KV sizer replaces after warm-up;
        `dp_status`, what the DP ranks reported for the target's step."""
        # As upstream, the draft's passes build the draft's groups only: a
        # target's recurrent-state group takes no draft pass.
        draft_modules = set(self.model.modules())
        draft_layers = {
            name
            for name, module in (
                self.vllm_config.compilation_config.static_forward_context.items()
            )
            if module in draft_modules
        }
        self.attn_groups = [
            [group for group in groups if draft_layers & set(group.layer_names)]
            for groups in attn_groups
        ]
        self.block_tables = block_tables
        self.kv_caches = kv_caches
        self.bucketing_manager = bucketing_manager
        self.dp_status = dp_status
        self.shape_config = shape_config
        self.model_state = model_state
        # As upstream, a draft that takes no multimodal embeddings drafts from
        # the text alone; one that does reads the target's, shifted by one.
        self.takes_mm_embeds = model_state.supports_mm_inputs and (
            supports_multimodal_embeddings(self.model)
        )
        if self.takes_mm_embeds and not supports_rbln_multimodal_embeddings(self.model):
            raise NotImplementedError(
                "The draft model must declare supports_rbln_multimodal_embeddings"
                "=True to use external multimodal embeddings on RBLN."
            )
        if self.takes_mm_embeds and (
            self.vllm_config.parallel_config.pipeline_parallel_size != 1
        ):
            raise NotImplementedError(
                "Multimodal drafting requires pipeline_parallel_size=1."
            )

    def _step_padding(
        self, num_reqs: int, query_len: int = 1
    ) -> tuple[int, dict[str, Any]]:
        """A step's padded batch and DP arguments at `query_len` tokens a
        request, by the draft rule of dp_utils.py; without DP, this rank's own
        decode bucket."""
        if self.dp_size == 1:
            return self.bucketing_manager.find_decode_batch_bucket(num_reqs), {}
        status = self.dp_status()
        assert status is not None, (
            "the step published no status for the draft to decide from"
        )
        batch_desc, num_tokens_across_dp = determine_draft_batch_execution_and_padding(
            cfg=self.shape_config,
            status=status,
            dp_rank=self.dp_rank,
            num_reqs=num_reqs,
            num_tokens=num_reqs * query_len,
            is_prefill=False,
            draft_has_moe=self.draft_has_moe,
            first_pass=False,
        )
        return batch_desc.num_reqs_padded, dict(
            num_tokens_across_dp=num_tokens_across_dp,
            num_padded_tokens=batch_desc.num_tokens_padded,
        )

    def _to_target_ids(self, token_ids: torch.Tensor, num_reqs: int) -> np.ndarray:
        ids = token_ids.view(-1).cpu().numpy()[:num_reqs].astype(np.int64)
        if self.d2t is not None:
            ids = ids + self.d2t[ids]
        return ids.astype(np.int32)
