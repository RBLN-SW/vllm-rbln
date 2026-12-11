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
"""The DFlash speculator: upstream's `gpu/spec_decode/dflash` path on compiled
RBLN graphs, with the inputs built on the host.

One forward drafts every token: each request's query is its sampled token and
`num_speculative_tokens` mask tokens, each mask predicting one draft. The draft
never runs over the context; each draft layer's context K/V is projected from
the target's combined hidden states (its `fc` runs in the target's graph) and
copied into the draft's KV cache before the query pass. Causal drafts use
causal kernels; non-causal drafts carry the block/window in a host-built mask.
Drafting is greedy.
"""

from collections.abc import Callable, Sequence
from copy import copy
from itertools import chain
from typing import Any

import numpy as np
import torch
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.models.qwen3_dflash import _dflash_layer_causal
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model
from vllm.v1.worker.gpu.spec_decode.utils import get_parallel_drafting_token_id
from vllm.v1.worker.utils import AttentionGroup

import vllm_rbln.utils as rbln_utils
from vllm_rbln.forward_context import set_forward_context
from vllm_rbln.v1.attention.kv_cache_bindings import (
    build_kv_cache_forward_context_kwargs,
)
from vllm_rbln.v1.kv_cache import RBLNSlidingWindowSpec
from vllm_rbln.v1.worker.attn_utils import (
    build_attn_metadata,
    map_to_kernel_block_table,
    stage_attn_metadata,
)
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.input_stager import InputLayout
from vllm_rbln.v1.worker.spec_decode.speculator import DraftModelSpeculator


class DFlashSpeculator(DraftModelSpeculator):
    sample_from_anchor = False

    def load_draft_model(
        self, target_model: torch.nn.Module, target_attn_layer_names: set[str]
    ) -> torch.nn.Module:
        model = load_dflash_model(target_model, self.vllm_config)
        self._validate_draft_model(model)
        target_rope = next(
            module
            for module in target_model.modules()
            if isinstance(module, RotaryEmbedding)
        )
        draft_rope = model.model.layers[0].self_attn.rotary_emb
        if draft_rope.is_neox_style != target_rope.is_neox_style:
            raise ValueError(
                "DFlash drafter and target disagree on RoPE style: the context "
                "K/V is projected from the target's hidden states, so the "
                "rotation has to match."
            )
        return model

    def _validate_draft_model(self, model: torch.nn.Module) -> None:
        hf_config = self.speculative_config.draft_model_config.hf_config
        causalities = {
            _dflash_layer_causal(hf_config, index)
            for index in range(hf_config.num_hidden_layers)
        }
        if len(causalities) != 1:
            raise NotImplementedError(
                "Mixed causal and non-causal draft layers are not supported: "
                "RBLN attention selects causality per model."
            )
        self.causal = causalities.pop()
        if any(isinstance(module, MoERunner) for module in model.modules()):
            raise NotImplementedError(
                "The DFlash drafter cannot carry fused MoE on RBLN: the draft "
                "pass skips DP-idle ranks, so a busy rank's expert collective "
                "would wait for peers that never join it."
            )
        if any(
            layer.self_attn.attention_sink_bias is not None
            for layer in model.model.layers
        ):
            raise NotImplementedError(
                "A DFlash drafter with attention sinks is not supported on RBLN: "
                "the masked draft pass takes no sink logits."
            )
        if any(
            layer.self_attn.attn.kv_cache_dtype.startswith("fp8")
            for layer in model.model.layers
        ):
            raise NotImplementedError(
                "DFlash/DSpark context KV writes require an unquantized draft "
                "cache; set speculative_config.kv_cache_dtype='auto'."
            )

    def set_attn(self, *args, **kwargs) -> None:
        super().set_attn(*args, **kwargs)
        config = copy(self.vllm_config)
        config.attention_config = copy(config.attention_config)
        config.attention_config.use_non_causal = not self.causal
        shared: dict[tuple, torch.Tensor] = {}
        draft_names = set(self.model.get_draft_kv_cache_layer_names())
        self.attn_groups: list[list[AttentionGroup]] = [
            [copy(group) for group in groups] for groups in self.attn_groups
        ]
        for groups in self.attn_groups:
            for group in groups:
                group.layer_names = [n for n in group.layer_names if n in draft_names]
                if isinstance(group.kv_cache_spec, RBLNSlidingWindowSpec):
                    raise NotImplementedError(
                        "Sliding-window DFlash/DSpark requires the REBEL CR13 "
                        "append kernel: context KV uses absolute positions."
                    )
                group.create_metadata_builders(
                    config, self.device, kernel_block_size=group.kernel_block_size
                )
                group.get_metadata_builder().set_group_shared_staging(shared)

    def compile_graphs(self, compile_graph: Callable[[Any], Any]) -> None:
        hf_config = self.speculative_config.draft_model_config.hf_config
        self.num_query_per_req = self.num_speculative_steps + int(
            not self.sample_from_anchor
        )
        self.mask_token_id = get_parallel_drafting_token_id(hf_config)
        self.max_num_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
        # One draft block of one request, or a whole step's context.
        self.proj_buckets = tuple(sorted({self.num_query_per_req, self.max_num_tokens}))
        # Compiled buckets can choose different input views; sharing a sliced
        # backing tensor lets a later graph's binding invalidate the first.
        hidden_size = self.model.config.hidden_size
        weight = self.model.model.layers[0].self_attn.qkv_proj.weight
        self.proj_states = {
            size: torch.zeros(size, hidden_size, dtype=weight.dtype, device=self.device)
            for size in self.proj_buckets
        }
        self.proj_positions = {
            size: torch.zeros(1, size, dtype=torch.int64, device=self.device)
            for size in self.proj_buckets
        }
        model = self.model

        def query_pass(input_ids, positions, token_indices):
            hidden_states = model(input_ids=input_ids, positions=positions)
            hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])[
                token_indices
            ]
            return self._draft_token_ids(hidden_states, input_ids)

        def project_context_kv(states, positions):
            return model.project_context_kv(states, positions)

        self.query_pass = compile_graph(query_pass)
        # Outside the query pass: a compiled store would give the cache its own
        # view configuration, alternating with the query pass's every step.
        self.project_context_kv = compile_graph(project_context_kv)

    def _draft_token_ids(self, hidden_states, input_ids):
        logits = (
            self.model.logits_processor(self.model.lm_head, hidden_states)
            if self.d2t is not None
            else self.model.compute_logits(hidden_states)
        )
        return torch.ops.rbln.argmax(logits)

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
        positions = input_batch.positions
        # The rows each request's target pass committed: a verification
        # window's accepted run, else every scheduled token.
        if input_batch.window_offsets_np is not None:
            first_rows = input_batch.window_offsets_np
            num_context = num_sampled.astype(np.int64)
        else:
            first_rows = np.zeros(num_reqs, dtype=np.int64)
            num_context = input_batch.num_scheduled_tokens.astype(np.int64)
        reqs = np.repeat(np.arange(num_reqs), num_context)
        rows = first_rows[reqs] + (
            np.arange(len(reqs))
            - np.repeat(np.cumsum(num_context) - num_context, num_context)
        )
        self._write_context_kv(
            slots,
            reqs,
            positions[reqs, rows],
            last_hidden_states[
                torch.from_numpy(reqs * input_batch.query_len_after_padding + rows).to(
                    last_hidden_states.device
                )
            ],
        )
        if self.strict_kv_producer:
            return np.zeros((num_reqs, self.num_speculative_steps), dtype=np.int32)
        last = self.req_states.total_len.np[slots] - 1
        sampled = self.req_states.all_token_ids.np[slots, last]
        drafts = np.repeat(sampled[:, None], self.num_speculative_steps, axis=1)
        block_starts = positions[np.arange(num_reqs), first_rows + num_context - 1] + 1
        # Per request: past max_model_len a block has no page to write, so that
        # request's drafts are the scheduler's to trim, as a prefill chunk's are.
        fits = block_starts + self.num_query_per_req <= self.max_model_len
        if not fits.any():
            return drafts
        token_ids = self._run_query_pass(
            slots[fits], block_starts[fits], sampled[fits], dummy=False
        ).reshape(int(fits.sum()), -1)
        drafted = num_sampled[fits] > 0
        drafts[np.flatnonzero(fits)[drafted]] = token_ids[drafted]
        return drafts

    def num_compiled_graphs(
        self,
        prefill_chunk_sizes: Sequence[int],
        decode_graph_shapes: Sequence[tuple[int, int, int | None]],
    ) -> int:
        """The context projection at its two buckets, and a query pass a decode
        bucket whose draft blocks fit the token budget."""
        buckets = {batch for batch, _, _ in decode_graph_shapes}
        return len(self.proj_buckets) + sum(
            bucket * self.num_query_per_req <= self.max_num_tokens for bucket in buckets
        )

    def dummy_run(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor,
    ) -> None:
        """The projection at both buckets, and the query pass at the decode
        bucket of a target step's batch."""
        for bucket in sorted(self.proj_buckets, reverse=True):
            self.project_context_kv(
                self.proj_states[bucket], self.proj_positions[bucket]
            )
        if self.strict_kv_producer:
            return
        num_reqs = input_batch.num_reqs
        num_reqs_padded, _ = self._step_padding(num_reqs, self.num_query_per_req)
        if num_reqs_padded * self.num_query_per_req > self.max_num_tokens:
            return
        zeros = np.zeros(num_reqs, dtype=np.int64)
        self._run_query_pass(
            input_batch.idx_mapping_np, zeros, zeros.astype(np.int32), dummy=True
        )

    def _write_context_kv(
        self,
        slots: np.ndarray,
        reqs: np.ndarray,
        positions: np.ndarray,
        states: torch.Tensor,
    ) -> None:
        """Project the committed tokens' states into every draft layer's KV
        cache at their positions: one compiled projection, then a host-planned
        copy of each contiguous run, a layer and head at a time, as a strided
        copy of all heads stages through host memory and faults."""
        num_context = len(positions)
        if num_context == 0:
            return
        assert num_context <= self.max_num_tokens, (
            f"context of {num_context} tokens exceeds the projection's "
            f"{self.max_num_tokens}-token buffers"
        )
        bucket = next(size for size in self.proj_buckets if size >= num_context)
        self.proj_states[bucket][:num_context].copy_(states)
        self.proj_positions[bucket][0, :num_context].copy_(torch.from_numpy(positions))
        keys, values = self.project_context_kv(
            self.proj_states[bucket], self.proj_positions[bucket]
        )
        kv_caches = self.kv_caches()
        assert kv_caches is not None
        destinations: list[torch.Tensor] = []
        sources: list[torch.Tensor] = []
        for group_id, groups in enumerate(self.attn_groups):
            for attn_group in groups:
                block_size = attn_group.kernel_block_size or (
                    attn_group.kv_cache_spec.block_size
                )
                table = map_to_kernel_block_table(
                    self.block_tables.block_tables[group_id][slots], attn_group
                )
                blocks = table[reqs, positions // block_size]
                offsets = positions % block_size
                # A run is a request's consecutive offsets, so one block's.
                breaks = np.flatnonzero(
                    (reqs[1:] != reqs[:-1]) | (offsets[1:] != offsets[:-1] + 1)
                )
                starts = np.concatenate(([0], breaks + 1))
                ends = np.concatenate((breaks + 1, [num_context]))
                for index, layer in enumerate(self.model.model.layers):
                    name = layer.self_attn.attn.layer_name
                    if name not in attn_group.layer_names:
                        continue
                    cache = kv_caches.caches[kv_caches.positions[name]]
                    axis = kv_caches.block_axes[name]
                    for start, end in zip(starts.tolist(), ends.tolist()):
                        if blocks[start] == NULL_BLOCK_ID:
                            # SWA may already have reclaimed this prefix page.
                            continue
                        span = slice(
                            int(offsets[start]), int(offsets[start]) + end - start
                        )
                        block = cache.select(axis, int(blocks[start]))
                        dst_k = block[0, :, 0, span, :].unbind(0)
                        dst_v = block[1, :, 0, span, :].unbind(0)
                        src_k = keys[index, :, start:end, :].unbind(0)
                        src_v = values[index, :, start:end, :].unbind(0)
                        destinations.extend(chain.from_iterable(zip(dst_k, dst_v)))
                        sources.extend(chain.from_iterable(zip(src_k, src_v)))
        torch._foreach_copy_(destinations, sources)

    def _run_query_pass(
        self,
        slots: np.ndarray,
        block_starts: np.ndarray,
        sampled: np.ndarray,
        dummy: bool,
    ) -> np.ndarray:
        """The drafts of one block a request, which starts at `block_starts`
        with the sampled token and continues with mask tokens."""
        num_reqs = len(slots)
        query_len = self.num_query_per_req
        # Propose can omit requests whose full draft block exceeds max_model_len.
        num_reqs_padded, dp_kwargs = self._step_padding(
            num_reqs, query_len, allow_request_subset=not dummy
        )
        assert num_reqs_padded * query_len <= self.max_num_tokens, (
            f"the {num_reqs_padded}-request decode bucket needs "
            f"{num_reqs_padded * query_len} draft query tokens, more than "
            f"max_num_batched_tokens ({self.max_num_tokens})"
        )
        positions = block_starts[:, None] + np.arange(query_len)
        token_ids = np.full((num_reqs, query_len), self.mask_token_id, dtype=np.int32)
        token_ids[:, 0] = sampled
        num_scheduled = np.full(num_reqs, query_len, dtype=np.int32)
        ones = np.ones(num_reqs, dtype=np.int32)
        input_batch = InputBatch(
            req_ids=[],
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping_np=slots,
            expanded_idx_mapping_np=None,
            expanded_local_pos_np=None,
            num_scheduled_tokens=num_scheduled,
            query_len_after_padding=query_len,
            num_computed_tokens_np=block_starts,
            prefill_len_np=ones,
            num_computed_prefill_tokens_np=ones,
            is_prefilling_np=np.zeros(num_reqs, dtype=bool),
            has_prefill=False,
            decode_graph_eligible=True,
            input_ids=token_ids,
            positions=positions,
            window_offsets_np=None,
            logits_indices=None,
            cu_num_logits_np=None,
            draft_sampled_np=None,
        )
        if dummy:
            block_tables = self.block_tables.get_dummy_block_tables(num_reqs)
        else:
            num_computed = self.req_states.num_computed_tokens_np.copy()
            num_computed[slots] = block_starts
            block_tables = self.block_tables.gather_block_tables(
                slots, num_reqs, num_computed
            )
        kv_caches = self.kv_caches()
        assert kv_caches is not None
        # The builders' own masks are causal; each is replaced by the block's.
        attn_metadata = build_attn_metadata(
            input_batch,
            block_tables,
            self.attn_groups,
            kv_caches,
            {"skip_attn_masks": True},
        )
        for groups in self.attn_groups:
            for attn_group in groups:
                metadata = attn_metadata[attn_group.layer_names[0]]
                builder = attn_group.get_metadata_builder()
                if self.causal:
                    continue
                if builder.swa_appends:
                    window = builder.kv_cache_spec.sliding_window
                    block_size = builder.block_size
                    num_blocks = (window + query_len - 2) // block_size + 2
                    start = torch.from_numpy(block_starts).view(-1, 1, 1)
                    origin = (
                        (start - window + 1).clamp(min=0) // block_size * block_size
                    )
                    keys = origin + torch.arange(num_blocks * block_size)
                    queries = start + torch.arange(query_len).view(1, -1, 1)
                    visible = ((queries - keys).abs() < window) & (
                        keys < start + query_len
                    )
                    metadata.swa_attn_masks = rbln_utils.pad(
                        visible[:, None].to(torch.float32), 0, num_reqs_padded
                    ).contiguous()
                else:
                    metadata.attn_masks = self._block_mask(
                        block_starts, num_reqs_padded
                    )
        # The mask rows, the ones the target verifies.
        mask_rows = (
            np.arange(num_reqs_padded)[:, None] * query_len
            + int(not self.sample_from_anchor)
            + np.arange(self.num_speculative_steps)
        ).reshape(-1)
        staged = self.input_stager.stage(
            input_ids=torch.from_numpy(token_ids),
            positions=torch.from_numpy(positions),
            layout=InputLayout(
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                query_len=query_len,
                query_len_padded=query_len,
            ),
        )
        stage_attn_metadata(self.attn_groups, attn_metadata)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_reqs * query_len,
            **dp_kwargs,
            **build_kv_cache_forward_context_kwargs(kv_caches.bases),
        ):
            token_ids = self.query_pass(
                staged.input_ids,
                staged.positions,
                torch.from_numpy(mask_rows).to(self.device),
            )
        return self._to_target_ids(token_ids, num_reqs * self.num_speculative_steps)

    def _block_mask(
        self,
        block_starts: np.ndarray,
        num_reqs_padded: int,
    ) -> torch.Tensor:
        """[num_reqs_padded, 1, 1, block, max_model_len]: each query of a block
        sees the context and the whole block. A padded row sees nothing."""
        query_pos = torch.from_numpy(block_starts)[:, None] + torch.arange(
            self.num_query_per_req
        )
        key_pos = torch.arange(self.max_model_len)
        valid = key_pos[None, :] <= query_pos[:, -1:]
        mask = valid.view(-1, 1, 1, 1, self.max_model_len).expand(
            -1, 1, 1, self.num_query_per_req, self.max_model_len
        )
        return rbln_utils.pad(mask.to(torch.float32), 0, num_reqs_padded).contiguous()
