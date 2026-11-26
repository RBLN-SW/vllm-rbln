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
"""The Gemma4 MTP speculator: upstream's `gpu/spec_decode/gemma4`, on one
compiled RBLN graph.

The assistant only queries: its attention reads the target's KV and writes
none, so every draft step queries the request's last verified position through
the same metadata, and the K steps run as one graph that only returns the ids.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from vllm.config import get_layers_from_vllm_config
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.gemma4 import speculator as upstream

from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.spec_decode.eagle.speculator import EagleSpeculator


class Gemma4Speculator(EagleSpeculator):
    _create_draft_vllm_config = upstream.Gemma4Speculator._create_draft_vllm_config
    _setup_gemma4_kv_sharing = upstream.Gemma4Speculator._setup_gemma4_kv_sharing
    _share_embeddings = upstream.Gemma4Speculator._share_embeddings

    def load_model(
        self, target_model: torch.nn.Module, compile_graph: Callable[[Any], Any]
    ) -> None:
        self.speculative_config = self.vllm_config.speculative_config
        target_attn_layer_names = set(
            get_layers_from_vllm_config(
                self.vllm_config,
                AttentionLayerBase,  # type: ignore[type-abstract]
            )
        )
        draft_vllm_config = self._create_draft_vllm_config()
        self.model = get_model(
            vllm_config=draft_vllm_config,
            model_config=self.speculative_config.draft_model_config,
            load_config=get_draft_load_config(draft_vllm_config),
        )
        self._setup_gemma4_kv_sharing(self.model, target_attn_layer_names)
        self._share_embeddings(self.model, target_model)
        self.d2t = None
        self.draft_has_moe = False
        self.dp_lockstep = False
        model = self.model
        num_steps = self.num_speculative_steps

        def draft_steps(input_ids, positions, hidden_states):  # [B, 1], [B, 1, H]
            batch = input_ids.shape[0]
            draft_ids = []
            for _ in range(num_steps):
                sample_hidden_states, hidden_states = model(
                    input_ids=input_ids,
                    positions=positions,
                    hidden_states=hidden_states,
                )
                ids = torch.ops.rbln.argmax(
                    model.compute_logits(sample_hidden_states.reshape(batch, -1))
                )
                draft_ids.append(ids)
                input_ids = ids.view(input_ids.shape)
                hidden_states = hidden_states.view(batch, 1, -1)
            return torch.stack(draft_ids, dim=1)

        self.draft_steps = compile_graph(draft_steps)

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor | None,
        num_sampled: np.ndarray,
    ) -> np.ndarray:
        assert last_hidden_states is not None
        num_reqs = input_batch.num_reqs
        slots = input_batch.idx_mapping_np
        if input_batch.window_offsets_np is not None:
            rows = input_batch.window_offsets_np + num_sampled - 1
        else:
            rows = input_batch.num_scheduled_tokens - 1
        positions = input_batch.positions[np.arange(num_reqs), rows]
        query_len_padded = input_batch.query_len_after_padding
        hidden_states = last_hidden_states.view(
            input_batch.num_reqs_after_padding, query_len_padded, -1
        )[torch.arange(num_reqs), torch.from_numpy(rows)]
        last = self.req_states.total_len[slots] - 1
        token_ids = self.req_states.all_token_ids[
            slots, np.minimum(positions + 1, np.maximum(last, 0))
        ]
        drafts = self._run_draft(slots, positions, token_ids, hidden_states)
        # A row that sampled nothing, a prefill chunk short of its end, drafts
        # nothing: the scheduler drops what it is sent.
        unsampled = num_sampled == 0
        drafts[unsampled] = self.req_states.all_token_ids[
            slots[unsampled], last[unsampled], None
        ]
        return drafts

    def dummy_run(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor,
    ) -> None:
        """The draft graph at the batch a target step of this shape drafts."""
        num_reqs = input_batch.num_reqs
        zeros = np.zeros(num_reqs, dtype=np.int64)
        self._run_draft(
            input_batch.idx_mapping_np,
            zeros,
            zeros.astype(np.int32),
            last_hidden_states[:num_reqs],
            dummy=True,
        )

    def _run_draft(
        self,
        slots: np.ndarray,
        positions: np.ndarray,
        token_ids: np.ndarray,
        hidden_states: torch.Tensor,
        dummy: bool = False,
    ) -> np.ndarray:
        """Every draft of each request, queried at its `positions`."""
        with self._one_token_step(
            slots, positions, token_ids, hidden_states, dummy
        ) as staged:
            draft_ids = self.draft_steps(
                staged.input_ids, staged.positions, staged.hidden_states
            )
        return draft_ids.cpu().numpy()[: len(slots)].astype(np.int32)
