# Copyright 2025 Rebellions Inc. All rights reserved.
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
"""The sampler.

Upstream's: a request registers its parameters on its slot in
`SamplingStates` and the logits processors, and a call reads the slots of the
batch through `idx_mapping`, processes the logits, samples and computes
logprobs. It takes the logits graph's output as is, on the device and in the
model's dtype, and runs eager torch ops there in place of upstream's Triton
kernels; the compiled RBLN sampling graphs slot in behind the same interface.

Custom logits processors take upstream's interface. Their request state is the
runner's host history, so they read `.np` or `.cpu`; there is no `.gpu`.
"""

from collections.abc import Sequence

import numpy as np
import torch
import vllm.envs as envs
from vllm.config.model import PROCESSED_LOGPROBS_MODES, LogprobsMode
from vllm.config.reasoning import ReasoningConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcessor,
)
from vllm.v1.worker.gpu.sample.output import (
    MAX_COMPACT_SUPPORT,
    SamplerOutput,
    SamplingMaskTensors,
)

from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.sample.bad_words import BadWordsState
from vllm_rbln.v1.worker.sample.logit_bias import LogitBiasState
from vllm_rbln.v1.worker.sample.logprob import (
    LogprobTokenIdsState,
    compute_topk_scores,
)
from vllm_rbln.v1.worker.sample.penalties import PenaltiesState
from vllm_rbln.v1.worker.sample.states import NO_LOGPROBS, SamplingStates
from vllm_rbln.v1.worker.sample.thinking_budget import ThinkingBudgetState
from vllm_rbln.v1.worker.sample.trace_replay import TraceReplayState
from vllm_rbln.v1.worker.states import RequestState


def unsupported_sampling_params(params: SamplingParams) -> list[str]:
    """The parameters of `params` the sampler cannot honor yet.

    TODO(vllm-rbln): shrink as the sampler grows.
    """
    unsupported = {
        "prompt_logprobs": params.prompt_logprobs is not None,
        "prompt_logprob_token_ids": params.prompt_logprob_token_ids is not None,
    }
    return [name for name, hit in unsupported.items() if hit]


class Sampler:
    def __init__(
        self,
        max_num_reqs: int,
        vocab_size: int,
        device: torch.device,
        req_states: RequestState,
        logprobs_mode: LogprobsMode = "raw_logprobs",
        reasoning_config: ReasoningConfig | None = None,
        enable_trace_replay: bool = False,
        return_sampling_mask: bool = False,
        custom_logits_processors: Sequence[LogitsProcessor] = (),
    ) -> None:
        self.logprobs_mode = logprobs_mode
        self.compute_nans = envs.VLLM_COMPUTE_NANS_IN_LOGITS  # False by default.
        self.req_states = req_states
        self.vocab_size = vocab_size
        self.device = device

        self.sampling_states = SamplingStates(max_num_reqs, vocab_size, device)
        # List order is pipeline order: bias adds, penalties scale, so the two
        # do not commute.
        self.logits_processors: list[
            LogitBiasState | PenaltiesState | BadWordsState
        ] = [
            LogitBiasState(req_states, device),
            PenaltiesState(req_states, device),
            BadWordsState(req_states, device),
        ]
        # After the built-in ones, as upstream's.
        self.custom_logits_processors = list(custom_logits_processors)
        self.uses_custom_logits_processors = np.zeros(max_num_reqs, dtype=bool)
        self.logprob_token_ids_state = LogprobTokenIdsState(max_num_reqs)
        self.thinking_budget_state = ThinkingBudgetState(req_states, reasoning_config)
        self.trace_replay_state = (
            TraceReplayState(req_states) if enable_trace_replay else None
        )
        self.needs_logits_processing = np.zeros(max_num_reqs, dtype=bool)
        self.uses_logits_processors = np.zeros(max_num_reqs, dtype=bool)
        self.return_sampling_mask = return_sampling_mask
        # The last batch's logprobs dims and the slots they were read for.
        self._logprobs_dims_key: tuple[str, bytes] | None = None
        self._logprobs_dims: tuple[int, int] | None = None

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        self._logprobs_dims_key = None
        needs_processing = self.sampling_states.add_request(req_idx, sampling_params)
        uses_processors = False
        uses_processors |= self.thinking_budget_state.add_request(
            req_idx, sampling_params
        )
        for processor in self.logits_processors:
            uses_processors |= processor.add_request(req_idx, sampling_params)
        uses_custom = False
        for custom in self.custom_logits_processors:
            uses_custom |= custom.add_request(req_idx, sampling_params)
        self.uses_custom_logits_processors[req_idx] = uses_custom
        uses_processors |= uses_custom
        self.needs_logits_processing[req_idx] = needs_processing or uses_processors
        self.uses_logits_processors[req_idx] = uses_processors
        self.logprob_token_ids_state.add_request(req_idx, sampling_params)
        if self.trace_replay_state is not None:
            self.trace_replay_state.add_request(req_idx, sampling_params)

    def apply_staged_writes(self) -> None:
        """Upstream's hook, on a step that admits requests."""
        for custom in self.custom_logits_processors:
            custom.apply_staged_writes()

    def apply_custom_logits_processors(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> torch.Tensor:
        """The custom processors on fp32 `logits`, a row each of `idx_mapping_np`
        and `pos_np`, a request's rows together. A batch none of them took is
        left as is."""
        if not np.any(self.uses_custom_logits_processors[idx_mapping_np]):
            return logits
        rows = len(idx_mapping_np)
        starts = np.flatnonzero(
            np.concatenate(([True], idx_mapping_np[1:] != idx_mapping_np[:-1]))
        )
        ends = np.append(starts[1:], rows)
        local_pos = np.arange(rows) - np.repeat(starts, ends - starts)
        req_idx_mapping = idx_mapping_np[starts]
        device = logits.device

        def to_device(host: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(host)).to(device)

        ctx = LogitsContext(
            expanded_idx_mapping=to_device(idx_mapping_np),
            idx_mapping=to_device(req_idx_mapping),
            idx_mapping_np=req_idx_mapping,
            expanded_local_pos=to_device(local_pos),
            # The runner writes a step's drafts into the history, so the row's
            # input token is there for a verified row too.
            input_ids=to_device(
                self.req_states.all_token_ids.np[idx_mapping_np, pos_np]
            ),
            pos=to_device(pos_np),
            seq_lens_upper_bound_np=pos_np[ends - 1] + 1,
        )
        for custom in self.custom_logits_processors:
            logits = custom.apply(logits, ctx)
        return logits

    def get_logprobs_dims(self, idx_mapping_np: np.ndarray) -> tuple[int, int] | None:
        """(num_logprobs, max_per_req_token_ids) for the given requests, or
        None when none of them want logprobs. Only a new request changes them,
        so a batch of the same slots reuses the last."""
        key = (idx_mapping_np.dtype.str, idx_mapping_np.tobytes())
        if key == self._logprobs_dims_key:
            return self._logprobs_dims
        max_num_logprobs = self.sampling_states.max_num_logprobs(idx_mapping_np)
        max_token_ids = self.logprob_token_ids_state.max_num_token_ids(idx_mapping_np)
        dims = None
        if max_num_logprobs != NO_LOGPROBS or max_token_ids != 0:
            num_logprobs = max_num_logprobs if max_num_logprobs != NO_LOGPROBS else 0
            dims = (num_logprobs, max_token_ids)
        self._logprobs_dims_key, self._logprobs_dims = key, dims
        return dims

    def __call__(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        """[rows, vocab] logits in batch order, on the device and in the model's
        dtype, as the logits graph returns them: `rows` is the compiled batch
        size, the requests first and padding after."""
        num_reqs = input_batch.num_reqs
        idx_mapping_np = input_batch.idx_mapping_np
        # The position of the token each row samples from.
        pos_np = (
            input_batch.num_computed_tokens_np + input_batch.num_scheduled_tokens - 1
        )

        # Counted before sampling, so before penalties and temperature.
        num_nans = (
            torch.isnan(logits[:num_reqs]).sum(dim=-1, dtype=torch.int32)
            if self.compute_nans
            else None
        )

        logprobs_dims = self.get_logprobs_dims(idx_mapping_np)
        raw_scores = (
            None
            if logprobs_dims is None
            else self.raw_logprob_scores(logits[:num_reqs])
        )

        sampled, processed_logits = self.sample(logits, idx_mapping_np, pos_np)
        sampled = sampled[:num_reqs]

        if self.trace_replay_state is not None:
            # Overwrite sampled tokens with the replay trace up-front so that
            # computed logprobs reflect the real distribution of the forced token.
            self.trace_replay_state.apply_trace(sampled, idx_mapping_np, pos_np)

        if logprobs_dims is not None:
            num_logprobs, max_per_req_token_ids = logprobs_dims
            assert raw_scores is not None
            scores, logits_mode = raw_scores
            if self.logprobs_mode in PROCESSED_LOGPROBS_MODES:
                scores = processed_logits[:num_reqs]
                logits_mode = self.logprobs_mode == "processed_logits"
            logprobs_tensors = compute_topk_scores(
                scores,
                num_logprobs,
                sampled,
                idx_mapping_np,
                self.logprob_token_ids_state,
                max_per_req_token_ids=max_per_req_token_ids,
                logits_mode=logits_mode,
            )
        else:
            logprobs_tensors = None

        num_sampled = input_batch.num_sampled_np

        sampling_mask_tensors = None
        if self.return_sampling_mask:
            # Size by the validated top_k batch max; wider supports use the bitmask.
            max_num_kept = int(np.max(self.sampling_states.top_k[idx_mapping_np]))
            sampling_mask_tensors = sampling_mask_from_logits(
                processed_logits[:num_reqs], num_sampled, max_num_kept
            )

        return SamplerOutput(
            sampled_token_ids=sampled.view(-1, 1),
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=torch.from_numpy(num_sampled),
            num_rejected=torch.zeros_like(torch.from_numpy(num_sampled)),
            sampling_mask_tensors=sampling_mask_tensors,
        )

    def raw_logprob_scores(self, logits: torch.Tensor) -> tuple[torch.Tensor, bool]:
        """(what raw logprobs are read from, whether it is read as is), taken
        before sampling. The eager ops process a copy, so it is the logits,
        read as is in raw_logits mode."""
        return logits, self.logprobs_mode == "raw_logits"

    def apply_sampling_params(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> torch.Tensor:
        if not np.any(self.needs_logits_processing[idx_mapping_np]):
            return logits

        # Copy logits to a new FP32 tensor.
        logits = torch.empty_like(logits, dtype=torch.float32).copy_(logits)

        # Apply logits processors.
        for processor in self.logits_processors:
            logits = processor.apply(logits, idx_mapping_np, pos_np)
        logits = self.apply_custom_logits_processors(logits, idx_mapping_np, pos_np)

        # Forcing runs last so no stage can overwrite the forced end marker
        # or weaken it by scaling.
        self.thinking_budget_state.apply(logits, idx_mapping_np, pos_np)

        # Apply temperature in place.
        self.sampling_states.apply_temperature(logits, idx_mapping_np)

        # Apply min_p in place.
        self.sampling_states.apply_min_p(logits, idx_mapping_np)
        return logits

    def sample(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """([num_reqs] sampled token ids, the processed logits), on the device.
        The rows of `logits` past the batch's requests are padding, which the
        eager ops leave out."""
        logits = logits[: len(idx_mapping_np)]
        processed_logits = self.apply_sampling_params(logits, idx_mapping_np, pos_np)
        top_k, top_p, has_topp_only_rows = self.sampling_states.get_top_k_top_p(
            idx_mapping_np, logits.shape[-1]
        )
        return self._sample_random(
            processed_logits, idx_mapping_np, top_k, top_p, has_topp_only_rows
        )

    def _sample_random(
        self,
        processed_logits: torch.Tensor,
        idx_mapping_np: np.ndarray,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        has_topp_only_rows: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Not upstream's `apply_top_k_top_p`: it takes Triton whenever Triton
        # imports, as under Ray, and RBLN cannot run those kernels.
        processed_logits = apply_top_k_top_p_pytorch(processed_logits, top_k, top_p)
        return self.gumbel_sample(processed_logits, idx_mapping_np), processed_logits

    def gumbel_sample(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray
    ) -> torch.Tensor:
        """In place of upstream's `gumbel_sample`, on the temperature-scaled
        logits: a greedy row takes the argmax, a random row the exponential
        race, with a seeded request's noise drawn from its host generator."""
        sampled = logits.argmax(dim=-1)
        states = self.sampling_states
        random_rows = np.flatnonzero(states.temperature[idx_mapping_np] != 0.0)
        if random_rows.size == 0:
            return sampled

        rows = torch.from_numpy(random_rows).to(logits.device)
        probs = logits[rows].float().softmax(dim=-1)
        noise = torch.empty_like(probs).exponential_()
        for row, slot in enumerate(idx_mapping_np[random_rows]):
            if (generator := states.generators.get(int(slot))) is not None:
                seeded = torch.empty(probs.shape[-1]).exponential_(generator=generator)
                noise[row].copy_(seeded)
        sampled[rows] = probs.div(noise).argmax(dim=-1)
        return sampled


def sampling_mask_from_logits(
    logits: torch.Tensor, num_sampled: np.ndarray, max_num_kept: int
) -> SamplingMaskTensors:
    """Upstream's `SamplingMaskTensors.from_logits` on the host: per row, the
    first `max_num_kept` ids of a finite logit, their full count and the
    bitmask; a row that samples nothing keeps no id."""
    num_reqs, vocab_size = logits.shape
    max_num_kept = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
    keep = torch.isfinite(logits).cpu().numpy()
    keep[num_sampled == 0] = False
    token_ids = np.zeros((num_reqs, max_num_kept), dtype=np.int32)
    for row in range(num_reqs):
        kept = np.flatnonzero(keep[row])[:max_num_kept]
        token_ids[row, : kept.size] = kept
    return SamplingMaskTensors(
        token_ids=torch.from_numpy(token_ids),
        packed_mask=torch.from_numpy(np.packbits(keep, axis=-1, bitorder="little")),
        counts=torch.from_numpy(keep.sum(axis=-1, dtype=np.int32)),
        vocab_size=vocab_size,
    )
