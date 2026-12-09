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
"""Upstream's `gpu/spec_decode/target_dependent_ar` path, the base of the EAGLE,
EAGLE3, MTP and Gemma4 drafters, on compiled RBLN graphs with the inputs built
on the host.

The first pass runs the draft model on the target step's own batch and
attention metadata: each position takes the token after it and the target's
hidden state there. EAGLE3's aux states arrive combined by the draft's `fc`,
which runs in the target's graph. Rejected and padded positions are computed
and ignored; their draft KV is overwritten by the next step's. Each request's
first draft comes from the last position it verified, and K - 1 one-token steps
follow. The first pass and the step are upstream's `_prefill` and `_decode`;
the first pass runs at decode too.

Drafting is greedy, the argmax mapped from the draft vocabulary to the
target's on the host (`d2t`): upstream's in-graph scatter does not compile.
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch

from vllm_rbln.forward_context import set_forward_context
from vllm_rbln.v1.attention.kv_cache_bindings import (
    build_kv_cache_forward_context_kwargs,
)
from vllm_rbln.v1.worker.attn_utils import build_attn_metadata, stage_attn_metadata
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.input_stager import InputLayout, StagedModelInputs
from vllm_rbln.v1.worker.spec_decode.speculator import DraftModelSpeculator


class TargetDependentARSpeculator(DraftModelSpeculator):
    def compile_graphs(self, compile_graph: Callable[[Any], Any]) -> None:
        model = self.model
        # Upstream's compute_logits maps a draft vocabulary in the graph; with
        # `d2t` the host maps it. Decided here: Dynamo cannot guard on `d2t`.
        maps_vocab_on_host = self.d2t is not None

        def draft_argmax(hidden_states):
            logits = (
                model.logits_processor(model.lm_head, hidden_states)
                if maps_vocab_on_host
                else model.compute_logits(hidden_states)
            )
            return torch.ops.rbln.argmax(logits)

        def first_pass(
            input_ids,
            positions,
            hidden_states,
            token_indices,
            mm_embeds=None,
            mm_mask=None,
        ):
            # token_indices: each request's row in the flattened batch. A
            # multimodal prefill merges its embeddings as the target does.
            batch, query_len = input_ids.shape
            embeds = {}
            if mm_embeds is not None:
                embeds["inputs_embeds"] = torch.where(
                    mm_mask > 0.5, mm_embeds, model.embed_input_ids(input_ids)
                )
                input_ids = None
            out = model(
                input_ids=input_ids,
                positions=positions,
                hidden_states=hidden_states,
                **embeds,
            )
            # As upstream: a draft returning one tensor feeds it back as well.
            hidden_states, feedback = out if isinstance(out, tuple) else (out, out)
            hidden_states = hidden_states.reshape(batch * query_len, -1)[token_indices]
            feedback = feedback.reshape(batch * query_len, -1)[token_indices]
            return feedback, draft_argmax(hidden_states)

        def step(input_ids, positions, hidden_states):  # [B, 1], [B, 1], [B, 1, H]
            batch = input_ids.shape[0]
            out = model(
                input_ids=input_ids, positions=positions, hidden_states=hidden_states
            )
            hidden_states, feedback = out if isinstance(out, tuple) else (out, out)
            return feedback.reshape(batch, -1), draft_argmax(
                hidden_states.reshape(batch, -1)
            )

        self.first_pass = compile_graph(first_pass)
        self.step = compile_graph(step)

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor | None,
        num_sampled: np.ndarray,
    ) -> np.ndarray:
        assert last_hidden_states is not None
        k = self.num_speculative_steps
        num_reqs = input_batch.num_reqs
        slots = input_batch.idx_mapping_np
        positions = input_batch.positions
        # The row each request drafts from: the last it verified, or the last
        # it scheduled.
        if input_batch.window_offsets_np is not None:
            rows = input_batch.window_offsets_np + num_sampled - 1
        else:
            rows = input_batch.num_scheduled_tokens - 1
        token_ids, feedback = self._run_first_pass(
            input_batch, attn_metadata, last_hidden_states, rows
        )
        if self.strict_kv_producer:
            return np.zeros((num_reqs, k), dtype=np.int32)
        drafts = np.empty((num_reqs, k), dtype=np.int32)
        drafts[:, 0] = token_ids
        if k > 1 and self._runs_draft_only_passes(num_sampled):
            last_pos = positions[np.arange(num_reqs), rows]
            hidden = feedback
            for s in range(1, k):
                token_ids, hidden = self._run_step(
                    slots,
                    np.minimum(last_pos + s, self.max_model_len - 1),
                    drafts[:, s - 1],
                    hidden,
                )
                drafts[:, s] = token_ids
        # A row that sampled nothing, a prefill chunk short of its end, drafts
        # nothing: the scheduler drops what it is sent.
        last = self.req_states.total_len.np[slots] - 1
        unsampled = num_sampled == 0
        drafts[unsampled] = self.req_states.all_token_ids.np[
            slots[unsampled], last[unsampled], None
        ]
        return drafts

    def num_compiled_graphs(
        self,
        prefill_chunk_sizes: Sequence[int],
        decode_graph_shapes: Sequence[tuple[int, int, int | None]],
    ) -> int:
        """A first pass a prefill chunk size and a decode graph shape, and a
        one-token step a decode bucket. A pinned shape adds a first pass only
        in DP lockstep: any other keys on its own batch. In lockstep one draft
        token runs no step."""
        first_passes = [
            shape
            for shape in decode_graph_shapes
            if self.dp_lockstep or shape[2] is None
        ]
        num_buckets = len({batch for batch, _, _ in decode_graph_shapes})
        lockstep_without_steps = self.dp_lockstep and self.num_speculative_steps == 1
        return (
            len(prefill_chunk_sizes)
            + len(first_passes)
            + (0 if lockstep_without_steps else num_buckets)
        )

    def dummy_run(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor,
    ) -> None:
        """The draft graphs at a target step's shape: its first pass, and a
        decode step's one-token step; in DP lockstep, every pass a busy rank
        runs."""
        num_reqs = input_batch.num_reqs
        zeros = np.zeros(num_reqs, dtype=np.int64)
        _, feedback = self._run_first_pass(
            input_batch, attn_metadata, last_hidden_states, zeros, dummy=True
        )
        if self.strict_kv_producer:
            num_steps = 0
        elif self.dp_lockstep:
            num_steps = self.num_speculative_steps - 1
        else:
            num_steps = int(input_batch.decode_graph_eligible)
        for _ in range(num_steps):
            _, feedback = self._run_step(
                input_batch.idx_mapping_np,
                zeros,
                zeros.astype(np.int32),
                feedback,
                dummy=True,
            )

    def _run_first_pass(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor,
        rows: np.ndarray,
        dummy: bool = False,
    ) -> tuple[np.ndarray, torch.Tensor]:
        num_reqs = input_batch.num_reqs
        positions = input_batch.positions
        query_len = positions.shape[1]
        query_len_padded = input_batch.query_len_after_padding
        states = self.req_states
        slots = input_batch.idx_mapping_np
        # Each position takes the token after it, the history's last past it.
        last = states.total_len.np[slots][:, None] - 1
        input_ids = states.all_token_ids.np[
            slots[:, None], np.minimum(positions + 1, np.maximum(last, 0))
        ]
        layout = InputLayout(
            num_reqs=num_reqs,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            query_len=query_len,
            query_len_padded=query_len_padded,
        )
        staged = self.input_stager.stage(
            input_ids=torch.from_numpy(input_ids),
            positions=self._positions(slots, positions),
            token_indices=torch.from_numpy(
                (np.arange(num_reqs) * query_len_padded + rows).astype(np.int32)
            ),
            hidden_states=last_hidden_states.view(
                input_batch.num_reqs_after_padding, query_len_padded, -1
            )[:num_reqs, :query_len],
            layout=layout,
        )
        mm_inputs = {}
        if self.takes_mm_embeds and not input_batch.decode_graph_eligible:
            # As the target's prefill, its embeddings one token ahead.
            if dummy:
                mm_rows: list[tuple[int, int, torch.Tensor]] = []
                mm_mask = torch.zeros(
                    num_reqs, query_len, 1, dtype=self.vllm_config.model_config.dtype
                )
            else:
                mm_rows, mm_mask = self.model_state.mm_embed_runs(input_batch, 1)
            mm_embeds, mm_mask = self.input_stager.stage_mm_embeds(
                mm_rows,
                mm_mask,
                self.vllm_config.model_config.get_hidden_size(),
                layout,
            )
            mm_inputs = {"mm_embeds": mm_embeds, "mm_mask": mm_mask}
        kv_caches = self.kv_caches()
        assert kv_caches is not None
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_reqs * query_len,
            **self._first_pass_dp_kwargs(input_batch),
            **build_kv_cache_forward_context_kwargs(kv_caches.bases),
        ):
            feedback, token_ids = self.first_pass(
                staged.input_ids,
                staged.positions,
                staged.hidden_states,
                staged.token_indices,
                **mm_inputs,
            )
        return self._to_target_ids(token_ids, num_reqs), feedback

    def _runs_draft_only_passes(self, num_sampled: np.ndarray) -> bool:
        """Whether a step runs its draft-only passes, whose drafts a prefill
        chunk short of its end discards: when some request sampled, or in DP
        lockstep, where every rank runs the passes a busy rank runs."""
        return bool(num_sampled.any()) or self.dp_lockstep

    def _run_step(
        self,
        slots: np.ndarray,
        positions: np.ndarray,
        token_ids: np.ndarray,
        hidden_states: torch.Tensor,
        dummy: bool = False,
    ) -> tuple[np.ndarray, torch.Tensor]:
        """One token a request at `positions`; returns its drafts and the
        hidden states the next step takes."""
        with self._one_token_step(
            slots, positions, token_ids, hidden_states, dummy
        ) as staged:
            feedback, next_ids = self.step(
                staged.input_ids, staged.positions, staged.hidden_states
            )
        return self._to_target_ids(next_ids, len(slots)), feedback

    @contextmanager
    def _one_token_step(
        self,
        slots: np.ndarray,
        positions: np.ndarray,
        token_ids: np.ndarray,
        hidden_states: torch.Tensor,
        dummy: bool,
    ) -> Iterator[StagedModelInputs]:
        """Stage one token a request at `positions` and enter the forward
        context of its attention metadata."""
        num_reqs = len(slots)
        num_reqs_padded, dp_kwargs = self._step_padding(num_reqs)
        ones = np.ones(num_reqs, dtype=np.int32)
        input_batch = InputBatch(
            req_ids=[],
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping_np=slots,
            expanded_idx_mapping_np=None,
            expanded_local_pos_np=None,
            num_scheduled_tokens=ones,
            query_len_after_padding=1,
            num_computed_tokens_np=positions,
            prefill_len_np=ones,
            num_computed_prefill_tokens_np=ones,
            is_prefilling_np=np.zeros(num_reqs, dtype=bool),
            has_prefill=False,
            decode_graph_eligible=True,
            input_ids=token_ids[:, None],
            positions=positions[:, None],
            window_offsets_np=None,
            logits_indices=None,
            cu_num_logits_np=None,
            draft_sampled_np=None,
        )
        if dummy:
            block_tables = self.block_tables.get_dummy_block_tables(num_reqs)
        else:
            num_computed = self.req_states.num_computed_tokens_np.copy()
            num_computed[slots] = positions
            block_tables = self.block_tables.gather_block_tables(
                slots, num_reqs, num_computed
            )
        kv_caches = self.kv_caches()
        assert kv_caches is not None
        attn_metadata = build_attn_metadata(
            input_batch, block_tables, self.attn_groups, kv_caches
        )
        staged = self.input_stager.stage(
            input_ids=torch.from_numpy(token_ids[:, None]),
            positions=self._positions(slots, positions[:, None]),
            hidden_states=hidden_states[:num_reqs, None],
            layout=InputLayout(
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                query_len=1,
                query_len_padded=1,
            ),
        )
        stage_attn_metadata(self.attn_groups, attn_metadata)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_reqs,
            **dp_kwargs,
            **build_kv_cache_forward_context_kwargs(kv_caches.bases),
        ):
            yield staged

    def _positions(self, slots: np.ndarray, positions: np.ndarray) -> torch.Tensor:
        """The positions the target takes at these: M-RoPE's under a model
        state that keeps them, past a request's prefill its text position plus
        the request's delta on every axis."""
        rope_state = self.model_state.rope_state
        if rope_state is None:
            return torch.from_numpy(positions)
        return rope_state.get_positions(slots, positions)

    def _first_pass_dp_kwargs(self, input_batch: InputBatch) -> dict[str, Any]:
        """The DP arguments of the first pass, which runs the target step's
        batch: a draft with fused MoE takes the token dimension the ranks
        settled on for it; one without, which no collective reads, its own
        padded batch, which keys its graph."""
        if self.dp_size == 1:
            return {}
        status = self.dp_status()
        assert status is not None, (
            "the step published no status for the draft to decide from"
        )
        return dict(
            num_tokens_across_dp=status.num_tokens_across_dp,
            num_padded_tokens=input_batch.num_tokens_padded
            if self.draft_has_moe
            else input_batch.num_reqs_after_padding
            * input_batch.query_len_after_padding,
        )
