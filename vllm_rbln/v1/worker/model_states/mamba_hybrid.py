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

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.utils import AttentionGroup

from vllm_rbln.v1.worker.attn_utils import KVCaches, build_attn_metadata
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.model_states.default import DefaultModelState


class RBLNMambaHybridModelState(DefaultModelState):
    """Upstream's `gpu/model_states/mamba_hybrid.py` state for the RBLN verify
    kernels. A recurrent state cannot roll back: a verify step stores it after
    its first token and buffers the drafts, and the next step loads it and
    replays the drafts that were accepted. Each slot keeps its accepted count
    and the last position of its previous step, whose block holds the state."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.num_accepted = np.ones(max_num_reqs, dtype=np.int32)
        self.state_pos = np.zeros(max_num_reqs, dtype=np.int32)
        self.replays_accepted_drafts = False
        self.step_build_kwargs: dict[str, torch.Tensor] | None = None

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        # A new or resumed request recomputes: no drafts of a past step.
        self.num_accepted[req_index] = 1
        self.state_pos[req_index] = new_req_data.num_computed_tokens - 1

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        self.replays_accepted_drafts = (
            self.vllm_config.speculative_config is not None
            and any(
                isinstance(group.kv_cache_spec, MambaSpec)
                for group in kv_cache_config.kv_cache_groups
            )
        )
        # The verify kernel takes the window on every decode step.
        self.fixed_decode_window = self.replays_accepted_drafts

    def preprocess_state(self, input_batch: InputBatch) -> None:
        if not self.replays_accepted_drafts:
            return
        slots = input_batch.idx_mapping_np
        computed = input_batch.num_computed_tokens_np
        if input_batch.decode_graph_eligible:
            front_pad = computed - input_batch.positions[:, 0]
            if front_pad.any():
                raise NotImplementedError(
                    "RBLN speculative decoding with recurrent-state replay does "
                    "not support shifting the fixed decode window at "
                    "max_model_len. num_speculative_tokens="
                    f"{input_batch.input_ids.shape[1] - 1}, max_model_len="
                    f"{self.model_config.max_model_len}, "
                    f"front_pad={front_pad.tolist()}."
                )
            window = input_batch.input_ids.shape[1]
            self.step_build_kwargs = {
                "back_pad": torch.from_numpy(
                    (window - input_batch.num_scheduled_tokens).astype(np.int32)
                ),
                "num_accepted": torch.from_numpy(
                    np.maximum(self.num_accepted[slots] - 1, 0)
                ),
                "state_load_pos": torch.from_numpy(self.state_pos[slots]),
            }
        # TODO(RBLN, #1370): this advances before the forward and is not
        # restored if the step is discarded.
        self.state_pos[slots] = computed + input_batch.num_scheduled_tokens - 1

    def postprocess_state(
        self, idx_mapping: np.ndarray, num_sampled: np.ndarray
    ) -> None:
        # A chunk that samples nothing counts as one, upstream's neutral value.
        self.num_accepted[idx_mapping] = np.maximum(num_sampled, 1)

    def prepare_attn(
        self,
        input_batch: InputBatch,
        block_tables: tuple[np.ndarray, ...],
        attn_groups: list[list[AttentionGroup]],
        kv_caches: KVCaches,
    ) -> dict[str, Any]:
        build_kwargs, self.step_build_kwargs = self.step_build_kwargs, None
        if not (self.replays_accepted_drafts and input_batch.decode_graph_eligible):
            return super().prepare_attn(
                input_batch, block_tables, attn_groups, kv_caches
            )
        if build_kwargs is None:
            # A warm-up or idle-rank batch replays nothing.
            zeros = torch.zeros(input_batch.num_reqs, dtype=torch.int32)
            build_kwargs = {
                "back_pad": zeros,
                "num_accepted": zeros,
                "state_load_pos": zeros,
            }
        return build_attn_metadata(
            input_batch, block_tables, attn_groups, kv_caches, build_kwargs
        )
