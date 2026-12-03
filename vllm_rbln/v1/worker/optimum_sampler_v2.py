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

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.config.model import PROCESSED_LOGPROBS_MODES, LogprobsMode
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.cpu.logits_processors import (
    CPUBadWords,
    CPULogitBiasState,
    CPUPenalties,
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)
from vllm.v1.worker.cpu.sampler import CPUSampler, CPUSamplingStates
from vllm.v1.worker.cpu.states import CPURequestState

from vllm_rbln.utils.optimum.bucket import get_sampler_bucket_sizes, select_bucket_size
from vllm_rbln.v1.sample.ops.fused_penalty import (
    FusedPenaltyPlan,
    FusedPenaltyState,
    supports_vocab,
)
from vllm_rbln.v1.sampler_graphs import (
    FusedGraphKind,
    compile_sampler,
    fused_graph_fn,
    rbln_greedy_sample,
    rbln_min_p_sample,
    rbln_top_k_top_p_sample,
)
from vllm_rbln.v1.worker.optimum_cpu_ops import apply_logit_bias, gumbel_sample

if TYPE_CHECKING:
    from vllm_rbln.config import OptimumRBLNConfig


class _LogitBiasState(CPULogitBiasState):
    # vLLM's +empty build omits apply_logit_bias_cpu.
    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not np.any(self.use_logit_bias[ctx.idx_mapping_np]):
            return logits
        apply_logit_bias(
            logits,
            ctx.expanded_idx_mapping,
            ctx.pos.numpy(),
            self.num_allowed_token_ids_np,
            self.allowed_token_ids,
            self.num_logit_bias_np,
            self.logit_bias_token_ids,
            self.logit_bias,
            self.min_lens_np,
            self.num_stop_token_ids_np,
            self.restore_when_all_masked_np,
            self.stop_token_ids,
        )
        return logits


class _SamplerBase(CPUSampler):
    logits_processors: list[LogitsProcessor]

    def __init__(
        self,
        vllm_config: VllmConfig,
        max_num_reqs: int,
        vocab_size: int,
        device: torch.device,
        req_states: CPURequestState,
        logprobs_mode: LogprobsMode = "raw_logprobs",
        use_fp64_gumbel: bool = False,
    ) -> None:
        super().__init__(
            vllm_config,
            max_num_reqs,
            vocab_size,
            device,
            req_states,
            logprobs_mode=logprobs_mode,
            use_fp64_gumbel=use_fp64_gumbel,
        )
        self._logit_bias_state = _LogitBiasState(
            vllm_config, LogitsProcRequestState.from_request_state(req_states)
        )
        self.logits_processors = [
            self._logit_bias_state if isinstance(proc, CPULogitBiasState) else proc
            for proc in self.logits_processors
        ]


class OptimumCPUSampler(_SamplerBase):
    def _sample_random(
        self,
        processed_logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        has_topp_only_rows: bool,
        use_fused_sampler: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not use_fused_sampler
        if not np.any(self.sampling_states.temperature_np[idx_mapping_np]):
            return processed_logits.argmax(dim=-1), processed_logits

        processed_logits = apply_top_k_top_p_pytorch(
            processed_logits.float(), top_k, top_p, allow_cpu_sync=True
        )
        sampled = gumbel_sample(
            processed_logits,
            expanded_idx_mapping,
            self.sampling_states.temperature,
            self.sampling_states.seeds,
            pos,
            use_fp64=self.use_fp64_gumbel,
        )
        return sampled, processed_logits


class OptimumNPUSampler(_SamplerBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        max_num_reqs: int,
        vocab_size: int,
        device: torch.device,
        req_states: CPURequestState,
        logprobs_mode: LogprobsMode = "raw_logprobs",
        use_fp64_gumbel: bool = False,
    ) -> None:
        if use_fp64_gumbel:
            raise NotImplementedError("RBLN sampling does not support FP64 Gumbel.")
        super().__init__(
            vllm_config,
            max_num_reqs,
            vocab_size,
            device,
            req_states,
            logprobs_mode=logprobs_mode,
        )
        self._compiled_greedy_sample = compile_sampler(rbln_greedy_sample, None)
        self._compiled_top_k_top_p_sample = compile_sampler(
            rbln_top_k_top_p_sample, None
        )
        self._fused_sampler: _FusedSampler | None = None
        self._bad_words_state = next(
            proc for proc in self.logits_processors if isinstance(proc, CPUBadWords)
        )
        rbln_config: OptimumRBLNConfig = vllm_config.additional_config
        if (
            rbln_config.use_fused_sampling
            and logprobs_mode in ("raw_logprobs", "raw_logits")
            and supports_vocab(vocab_size)
        ):
            self.sampling_states = _DeferredMinPSamplingStates(
                max_num_reqs, vocab_size, device
            )
            self._fused_sampler = _FusedSampler()

    def initialize_buckets(
        self,
        dtype: torch.dtype,
        decoder_batch_sizes: tuple[int, ...] | None,
    ) -> None:
        self._logits_dtype = dtype
        req_states = self.req_states
        if decoder_batch_sizes is None:
            self._bucket_sizes = tuple(
                get_sampler_bucket_sizes(req_states.max_num_reqs)
            )
        else:
            self._bucket_sizes = tuple(sorted({1, *decoder_batch_sizes}))
        self._logits_buffers = {
            bucket_size: torch.empty(
                (bucket_size, req_states.vocab_size),
                dtype=dtype,
                device=req_states.device,
            )
            for bucket_size in self._bucket_sizes
            if bucket_size > 1
        }

    @property
    def bucket_sizes(self) -> tuple[int, ...]:
        return self._bucket_sizes

    @property
    def fused_sampling_enabled(self) -> bool:
        return self._fused_sampler is not None

    def forget_requests(self, req_ids: Iterable[str]) -> None:
        if self._fused_sampler is not None:
            self._fused_sampler.forget_requests(req_ids)

    def sample(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        input_ids: torch.Tensor,
        expanded_local_pos: torch.Tensor,
        seq_lens_upper_bound_np: np.ndarray,
        return_logprobs: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if return_logprobs and self.logprobs_mode in PROCESSED_LOGPROBS_MODES:
            processed_logits = self.apply_sampling_params(
                logits,
                expanded_idx_mapping,
                idx_mapping,
                idx_mapping_np,
                pos,
                input_ids,
                expanded_local_pos,
                seq_lens_upper_bound_np,
                skip_top_k_top_p=True,
            )
            top_k, top_p, _ = self.sampling_states.get_top_k_top_p(
                expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
            )
            processed_logits = apply_top_k_top_p_pytorch(
                processed_logits, top_k, top_p, allow_cpu_sync=True
            ).to(dtype=self._logits_dtype)
            return self._sample_random(
                processed_logits,
                expanded_idx_mapping,
                idx_mapping_np,
                pos,
                top_k=None,
                top_p=None,
                has_topp_only_rows=False,
                use_fused_sampler=False,
            )

        penalty = None
        if self._fused_sampler is not None:
            penalty = self._fused_sampler.plan_penalties(
                logits.shape,
                idx_mapping_np,
                self.req_states,
                self.penalties_state,
                self._logit_bias_state,
                self._bucket_sizes,
                seq_lens_upper_bound_np=seq_lens_upper_bound_np,
                bad_words_state=self._bad_words_state,
            )
        if penalty is None:
            return super().sample(
                logits,
                expanded_idx_mapping,
                idx_mapping,
                idx_mapping_np,
                pos,
                input_ids,
                expanded_local_pos,
                seq_lens_upper_bound_np,
                return_logprobs=return_logprobs,
            )

        # The graph applies bias, penalties, and temperature to the raw logits.
        top_k, top_p, has_topp_only_rows = self.sampling_states.get_top_k_top_p(
            expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
        )
        return self._sample_random(
            logits,
            expanded_idx_mapping,
            idx_mapping_np,
            pos,
            top_k,
            top_p,
            has_topp_only_rows,
            use_fused_sampler=False,
            penalty=penalty,
        )

    def _sample_random(
        self,
        processed_logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos: torch.Tensor,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        has_topp_only_rows: bool,
        use_fused_sampler: bool,
        *,
        penalty: FusedPenaltyPlan | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not use_fused_sampler
        num_rows, vocab_size = processed_logits.shape
        padded_logits = self._prepare_logits(processed_logits)
        if not np.any(self.sampling_states.temperature_np[idx_mapping_np]):
            if penalty is None:
                sampled = self._compiled_greedy_sample(padded_logits)
            else:
                assert self._fused_sampler is not None
                sampled = self._fused_sampler.sample_greedy(padded_logits, penalty)
            return sampled[:num_rows], processed_logits

        if self.sampling_states.any_greedy(idx_mapping_np):
            is_greedy = self.sampling_states.temperature[expanded_idx_mapping] == 0.0
            if top_k is None:
                top_k = torch.full_like(
                    expanded_idx_mapping, vocab_size, dtype=torch.int32
                )
            top_k.masked_fill_(is_greedy, 1)

        num_padding = padded_logits.shape[0] - num_rows
        if num_padding:
            padding = (0, num_padding)
            if top_k is not None:
                top_k = F.pad(top_k, padding, value=vocab_size)
            if top_p is not None:
                top_p = F.pad(top_p, padding, value=1.0)

        sampled = None
        if self._fused_sampler is not None:
            sampled = self._fused_sampler.try_sample_random(
                padded_logits,
                expanded_idx_mapping,
                idx_mapping_np,
                top_k,
                top_p,
                penalty,
                sampling_states=self.sampling_states,
                num_padding=num_padding,
            )
        if sampled is None:
            sampled = self._compiled_top_k_top_p_sample(
                padded_logits, None, top_k, top_p
            )
        return sampled[:num_rows], processed_logits

    def _prepare_logits(self, logits: torch.Tensor) -> torch.Tensor:
        num_reqs = logits.shape[0]
        if num_reqs == 1:
            return logits.to(dtype=self._logits_dtype).contiguous()

        bucket_size = select_bucket_size(num_reqs, self._bucket_sizes)
        padded_logits = self._logits_buffers[bucket_size]
        padded_logits[:num_reqs].copy_(logits)
        padded_logits[num_reqs:].zero_()
        return padded_logits


class _DeferredMinPSamplingStates(CPUSamplingStates):
    def apply_min_p(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        # The NPU sampling graph applies min_p after upstream scales logits.
        return


class _FusedSampler:
    def __init__(self) -> None:
        self._penalty_state = FusedPenaltyState()
        self._compiled_min_p_sample = compile_sampler(rbln_min_p_sample, None)
        self._fused_graphs: dict[
            tuple[FusedGraphKind, int, int, int], Callable[..., torch.Tensor]
        ] = {}

    def forget_requests(self, req_ids: Iterable[str]) -> None:
        self._penalty_state.forget(req_ids)

    def sample_greedy(
        self, padded_logits: torch.Tensor, penalty: FusedPenaltyPlan
    ) -> torch.Tensor:
        sample_greedy = self._get_or_compile_fused_graph(
            "greedy",
            rows=penalty.rows,
            row_vocab=penalty.row_vocab,
            k=penalty.k,
        )
        return sample_greedy(padded_logits, penalty.cidx, penalty.lanes)

    def try_sample_random(
        self,
        padded_logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        penalty: FusedPenaltyPlan | None,
        *,
        sampling_states: CPUSamplingStates,
        num_padding: int,
    ) -> torch.Tensor | None:
        has_min_p = np.any(sampling_states.min_p_np[idx_mapping_np])
        if penalty is None and not has_min_p:
            return None

        # With a fused penalty plan the graph applies temperature after penalties.
        temperature = None
        if penalty is not None:
            temperature = sampling_states.temperature[expanded_idx_mapping]
            temperature.masked_fill_(temperature == 0.0, 1.0)
            if num_padding:
                temperature = F.pad(temperature, (0, num_padding), value=1.0)

        bucket_size, vocab_size = padded_logits.shape
        if top_k is None:
            top_k = expanded_idx_mapping.new_full(
                (bucket_size,), vocab_size, dtype=torch.int32
            )
        if top_p is None:
            top_p = padded_logits.new_ones(bucket_size, dtype=torch.float32)

        if has_min_p:
            log_min_p = sampling_states.min_p[expanded_idx_mapping].log()
            if num_padding:
                log_min_p = F.pad(log_min_p, (0, num_padding), value=-float("inf"))
            if penalty is not None:
                apply_penalties = self._get_or_compile_fused_graph(
                    "penalize",
                    rows=penalty.rows,
                    row_vocab=penalty.row_vocab,
                    k=penalty.k,
                )
                padded_logits = apply_penalties(
                    padded_logits, penalty.cidx, penalty.lanes
                )
            return self._compiled_min_p_sample(
                padded_logits, temperature, top_k, top_p, log_min_p
            )

        assert penalty is not None
        sample_top_k_top_p = self._get_or_compile_fused_graph(
            "top_k_top_p",
            rows=penalty.rows,
            row_vocab=penalty.row_vocab,
            k=penalty.k,
        )
        return sample_top_k_top_p(
            padded_logits, penalty.cidx, penalty.lanes, temperature, top_k, top_p
        )

    def plan_penalties(
        self,
        logits_shape: torch.Size,
        idx_mapping_np: np.ndarray,
        req_states: CPURequestState,
        penalties: CPUPenalties,
        bias_state: CPULogitBiasState,
        bucket_sizes: tuple[int, ...],
        seq_lens_upper_bound_np: np.ndarray,
        bad_words_state: CPUBadWords,
    ) -> FusedPenaltyPlan | None:
        rep = penalties.repetition_penalty.numpy()[idx_mapping_np]
        freq = penalties.frequency_penalty.numpy()[idx_mapping_np]
        pres = penalties.presence_penalty.numpy()[idx_mapping_np]
        bias_counts = bias_state.num_logit_bias_np[idx_mapping_np]
        if not np.any((rep != 1.0) | (freq != 0.0) | (pres != 0.0) | (bias_counts > 0)):
            return None

        if np.any(bias_state.num_allowed_token_ids_np[idx_mapping_np]):
            return None

        has_stop_tokens = bias_state.num_stop_token_ids_np[idx_mapping_np] > 0
        below_min_len = seq_lens_upper_bound_np < bias_state.min_lens_np[idx_mapping_np]
        if np.any(has_stop_tokens & below_min_len):
            return None

        req_indices = idx_mapping_np.tolist()
        if any(bad_words_state.bad_words[idx] for idx in req_indices):
            return None

        token_ids = req_states.all_token_ids.numpy()
        prompt_lens = req_states.prompt_len_np
        total_lens = req_states.total_len.numpy()
        bias_ids = bias_state.logit_bias_token_ids.numpy()
        bias_values = bias_state.logit_bias.numpy()
        biases = {
            row: dict(
                zip(
                    bias_ids[req_idx, :count].tolist(),
                    bias_values[req_idx, :count].tolist(),
                    strict=True,
                )
            )
            for row, (req_idx, count) in enumerate(
                zip(req_indices, bias_counts, strict=True)
            )
            if count
        }

        def prompt_tokens(row: int) -> np.ndarray:
            req_idx = req_indices[row]
            return token_ids[req_idx, : prompt_lens[req_idx]]

        num_rows, vocab_size = logits_shape
        step = self._penalty_state.update(
            [req_states.index_to_req_id[req_idx] for req_idx in req_indices],
            prompt_tokens,
            [
                token_ids[req_idx, prompt_lens[req_idx] : total_lens[req_idx]]
                for req_idx in req_indices
            ],
            rep,
            freq,
            pres,
            biases,
            vocab_size,
            select_bucket_size(num_rows, bucket_sizes),
        )
        return FusedPenaltyPlan(*step) if step is not None else None

    def _get_or_compile_fused_graph(
        self, kind: FusedGraphKind, *, rows: int, row_vocab: int, k: int
    ) -> Callable[..., torch.Tensor]:
        key = (kind, rows, row_vocab, k)
        graph = self._fused_graphs.get(key)
        if graph is None:
            graph = self._fused_graphs[key] = compile_sampler(
                fused_graph_fn(*key), None
            )
        return graph
