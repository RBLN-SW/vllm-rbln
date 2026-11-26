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
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.utils import AttentionGroup

from vllm_rbln.v1.worker.attn_utils import KVCaches, build_attn_metadata
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.mm.rope import RopeState
from vllm_rbln.v1.worker.model_states.interface import ModelState
from vllm_rbln.v1.worker.states import RequestState


class DefaultModelState(ModelState):
    """A decoder whose inputs are token ids and positions: 1D, or as upstream,
    M-RoPE's for a model that takes multimodal inputs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        # Text-only serving keeps 1D positions, which M-RoPE reads as every
        # axis's.
        if self.supports_mm_inputs and self.model_config.uses_mrope:
            self.rope_state = RopeState(
                self.model_config.mrope_num_dims,
                vllm_config.scheduler_config.max_num_seqs,
            )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        if self.rope_state is not None:
            assert new_req_data.prefill_token_ids is not None
            self.rope_state.init_prefill_positions(
                req_index,
                self.model,
                new_req_data.prefill_token_ids,
                new_req_data.mm_features,
            )

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor]:
        if self.rope_state is None:
            return {}
        # On the host, as the runner stages the positions it is handed.
        return {
            "positions": self.rope_state.get_positions(
                input_batch.idx_mapping_np, input_batch.positions
            )
        }

    def prepare_dummy_inputs(
        self, num_reqs: int, num_tokens: int
    ) -> dict[str, torch.Tensor]:
        if self.rope_state is None:
            return {}
        return {
            "positions": torch.zeros(
                self.rope_state.num_dims,
                num_reqs,
                num_tokens // num_reqs,
                dtype=torch.int64,
            )
        }

    def prepare_attn(
        self,
        input_batch: InputBatch,
        block_tables: tuple[np.ndarray, ...],
        attn_groups: list[list[AttentionGroup]],
        kv_caches: KVCaches,
    ) -> dict[str, Any]:
        # As upstream's mm prefix ranges, on the host: a prefill row ends at
        # itself, or at its multimodal range's last step-local row. A warm-up
        # request has no features, so every row ends at itself.
        mm_prefix_row_ends = None
        if (
            self.supports_mm_inputs
            and self.model_config.is_mm_prefix_lm
            and not input_batch.decode_graph_eligible
        ):
            assert input_batch.num_reqs == 1, "a prefill step holds one request"
            first = int(input_batch.num_computed_tokens_np[0])
            n = int(input_batch.num_scheduled_tokens[0])
            mm_prefix_row_ends = torch.arange(input_batch.query_len_after_padding)
            mm_features = self.encoder_cache.mm_features
            for feature in mm_features.get(input_batch.req_ids[0], ()):
                if feature.modality not in ("image", "video"):
                    continue
                for start, end in feature.mm_position.extract_embeds_range():
                    if start < first + n and end >= first:
                        assert end < first + n, "an mm range straddles two steps"
                        mm_prefix_row_ends[max(start - first, 0) : end - first + 1] = (
                            end - first
                        )
        return build_attn_metadata(
            input_batch,
            block_tables,
            attn_groups,
            kv_caches,
            None
            if mm_prefix_row_ends is None
            else {"mm_prefix_row_ends": mm_prefix_row_ends},
        )
