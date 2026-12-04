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
"""The EAGLE, EAGLE3 and MTP speculator: upstream's `gpu/spec_decode/eagle` path
(`TargetDependentARSpeculator`; upstream's MTP adds only top-k index sharing),
on compiled RBLN graphs with the inputs built on the host.

The first pass runs the draft model on the target step's own batch and
attention metadata: each position takes the token after it and the target's
hidden state there. EAGLE3's aux states arrive combined by the draft's `fc`,
which runs in the target's graph: with `fc` in the draft's first pass, the
one-token step does not compile at decode batch 1 (TODO(rebel-compiler)).
Rejected and padded positions are computed and ignored; their draft KV is
overwritten by the next step's. Each request's first draft comes from the last
position it verified, and K - 1 one-token steps follow.

Drafting is greedy, the argmax mapped from the draft vocabulary to the
target's on the host (`d2t`): upstream's in-graph scatter does not compile.
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.models.interfaces import supports_multimodal_embeddings
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model

from vllm_rbln.forward_context import set_forward_context
from vllm_rbln.models.interfaces import supports_rbln_multimodal_embeddings
from vllm_rbln.v1.attention.kv_cache_bindings import (
    build_kv_cache_forward_context_kwargs,
)
from vllm_rbln.v1.worker.attn_utils import (
    KVCaches,
    build_attn_metadata,
    stage_attn_metadata,
)
from vllm_rbln.v1.worker.block_table import BlockTables
from vllm_rbln.v1.worker.bucketing.bucketing_manager import RBLNBucketingManager
from vllm_rbln.v1.worker.dp_utils import (
    DPStatus,
    ShapeConfig,
    determine_draft_batch_execution_and_padding,
)
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.input_stager import InputLayout, InputStager, StagedModelInputs
from vllm_rbln.v1.worker.model_states.interface import ModelState
from vllm_rbln.v1.worker.spec_decode.speculator import BaseSpeculator
from vllm_rbln.v1.worker.states import RequestState


class EagleSpeculator(BaseSpeculator):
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
        self.req_states = req_states
        self.device = device
        self.num_speculative_steps = spec.num_speculative_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.input_stager = InputStager(device)
        parallel_config = vllm_config.parallel_config
        self.dp_size = parallel_config.data_parallel_size
        self.dp_rank = parallel_config.data_parallel_rank

    def load_model(
        self, target_model: torch.nn.Module, compile_graph: Callable[[Any], Any]
    ) -> None:
        self.model = load_eagle_model(target_model, self.vllm_config)
        d2t = getattr(self.model, "draft_id_to_target_id", None)
        self.d2t = None if d2t is None else d2t.detach().cpu().numpy()
        # Under DP a draft with fused MoE joins its collective, so every rank
        # runs each of its passes, at a token dimension the ranks share.
        self.draft_has_moe = any(
            isinstance(module, MoERunner) for module in self.model.modules()
        )
        self.dp_lockstep = self.dp_size > 1 and self.draft_has_moe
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
        """Upstream's `set_attn`: the drafter builds its one-token steps'
        metadata over the runner's groups and block tables. `kv_caches` reads
        the runner's, which the dynamic KV sizer replaces after warm-up;
        `dp_status`, what the DP ranks reported for the target's step."""
        # As upstream, the one-token steps build the draft's groups only: a
        # target's recurrent-state group takes no one-token step.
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
        drafts = np.empty((num_reqs, k), dtype=np.int32)
        drafts[:, 0] = token_ids
        if k > 1 and (num_sampled.any() or self.dp_lockstep):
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
        last = self.req_states.total_len[slots] - 1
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
        """The draft graphs at a target step's shape: its first pass, and a
        decode step's one-token step; in DP lockstep, every pass a busy rank
        runs."""
        num_reqs = input_batch.num_reqs
        zeros = np.zeros(num_reqs, dtype=np.int64)
        _, feedback = self._run_first_pass(
            input_batch, attn_metadata, last_hidden_states, zeros, dummy=True
        )
        if self.dp_lockstep:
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
        last = states.total_len[slots][:, None] - 1
        input_ids = states.all_token_ids[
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
