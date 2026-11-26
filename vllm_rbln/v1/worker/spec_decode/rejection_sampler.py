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
"""Draft verification: upstream's `gpu/spec_decode/rejection_sampler.py` for
its `standard` method without draft logits, on eager torch ops in place of its
Triton kernels.

The wrapped sampler processes every logit row as the row of its own position,
the drafts before it in the request's history, so every sampling parameter
reads what it would have read had the drafts been sampled one by one. A greedy
row accepts its draft when the draft is the argmax. A random row accepts it
with the draft's target probability, and otherwise samples the target with the
draft taken out, which is standard rejection sampling against a one-hot draft.
The bonus row after an all-accepted run samples the target as is. Upstream's
synthetic method accepts the draft at position i with the given conditional
rate instead, whatever the target says.
"""

import numpy as np
import torch
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.sample.logprob import compute_topk_scores
from vllm_rbln.v1.worker.sample.sampler import Sampler, sampling_mask_from_logits


class RejectionSampler:
    def __init__(
        self,
        sampler: Sampler,
        num_speculative_steps: int,
        # [num_speculative_steps], upstream's for the synthetic method
        synthetic_conditional_rates: np.ndarray | None = None,
    ) -> None:
        self.sampler = sampler
        self.num_speculative_steps = num_speculative_steps
        self.synthetic_conditional_rates = synthetic_conditional_rates

    def _verify(
        self, processed: torch.Tensor, idx_mapping: np.ndarray, drafts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per row, whether it accepts its draft and the token it emits when it
        does not; a bonus row (draft -1) never accepts."""
        states = self.sampler.sampling_states
        replacement = processed.argmax(dim=-1).cpu().numpy()
        accept = (drafts >= 0) & (replacement == drafts)
        random_rows = np.flatnonzero(states.temperature[idx_mapping] != 0.0)
        if random_rows.size == 0:
            return accept, replacement

        device = processed.device
        probs = processed[torch.from_numpy(random_rows).to(device)].float()
        probs = probs.softmax(dim=-1)
        row_drafts = drafts[random_rows]
        has_draft = row_drafts >= 0
        uniform = torch.rand(random_rows.size)
        noise = torch.empty_like(probs).exponential_()
        for i, slot in enumerate(idx_mapping[random_rows]):
            if (generator := states.generators.get(int(slot))) is not None:
                uniform[i] = torch.rand(1, generator=generator)
                noise[i].copy_(
                    torch.empty(probs.shape[-1]).exponential_(generator=generator)
                )
        draft_index = torch.from_numpy(np.where(has_draft, row_drafts, 0)).to(device)
        draft_prob = probs.gather(-1, draft_index.view(-1, 1)).view(-1).cpu()
        random_accept = has_draft & (uniform < draft_prob).numpy()
        # The residual of a one-hot draft is the target without the draft.
        residual = probs.scatter(
            -1, draft_index.view(-1, 1), torch.zeros_like(probs[:, :1])
        )
        residual = torch.where(
            torch.from_numpy(has_draft).to(device).view(-1, 1), residual, probs
        )
        accept[random_rows] = random_accept
        replacement[random_rows] = residual.div(noise).argmax(dim=-1).cpu().numpy()
        return accept, replacement

    def __call__(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        """[num_logits, vocab] logits, one row per logical row of the step, in
        request order."""
        sampler = self.sampler
        cu_num_logits = input_batch.cu_num_logits_np
        idx_mapping = input_batch.expanded_idx_mapping_np
        local_pos = input_batch.expanded_local_pos_np
        drafts = input_batch.draft_sampled_np
        assert cu_num_logits is not None and idx_mapping is not None
        assert local_pos is not None and drafts is not None
        num_reqs = input_batch.num_reqs
        req_of_row = np.repeat(np.arange(num_reqs), np.diff(cu_num_logits))
        pos = input_batch.num_computed_tokens_np[req_of_row] + local_pos

        num_nans = None
        if sampler.compute_nans:
            per_row = torch.isnan(logits).sum(dim=-1, dtype=torch.int32).cpu()
            num_nans = torch.from_numpy(
                np.add.reduceat(per_row.numpy(), cu_num_logits[:-1])
            )
        logprobs_dims = sampler.get_logprobs_dims(input_batch.idx_mapping_np)
        raw_scores = (
            None if logprobs_dims is None else sampler.raw_logprob_scores(logits)
        )

        processed = sampler.apply_sampling_params(logits, idx_mapping, pos)
        top_k, top_p, _ = sampler.sampling_states.get_top_k_top_p(
            idx_mapping, logits.shape[-1]
        )
        processed = apply_top_k_top_p_pytorch(processed, top_k, top_p)
        accept, replacement = self._verify(processed, idx_mapping, drafts)
        if (rates := self.synthetic_conditional_rates) is not None:
            has_draft = drafts >= 0
            rate = rates[np.where(has_draft, local_pos, 0)]
            accept = has_draft & (np.random.random_sample(len(drafts)) < rate)
        if sampler.trace_replay_state is not None:
            forced = sampler.trace_replay_state.forced_tokens(idx_mapping, pos)
            rows = forced >= 0
            accept[rows] = drafts[rows] == forced[rows]
            replacement[rows] = forced[rows]

        width = self.num_speculative_steps + 1
        sampled = np.zeros((num_reqs, width), dtype=np.int64)
        num_sampled = np.zeros(num_reqs, dtype=np.int32)
        num_rejected = np.zeros(num_reqs, dtype=np.int32)
        flat_sampled = np.zeros(len(idx_mapping), dtype=np.int64)
        for req in range(num_reqs):
            lo, hi = int(cu_num_logits[req]), int(cu_num_logits[req + 1])
            num_drafts = hi - lo - 1
            rejected_at = np.flatnonzero(~accept[lo : lo + num_drafts])
            n = int(rejected_at[0]) if rejected_at.size else num_drafts
            sampled[req, :n] = drafts[lo : lo + n]
            sampled[req, n] = replacement[lo + n]
            num_sampled[req] = n + 1
            num_rejected[req] = num_drafts - n
            flat_sampled[lo : lo + n + 1] = sampled[req, : n + 1]

        logprobs_tensors = None
        if logprobs_dims is not None:
            assert raw_scores is not None
            num_logprobs, max_per_req_token_ids = logprobs_dims
            scores, logits_mode = raw_scores
            if sampler.logprobs_mode in PROCESSED_LOGPROBS_MODES:
                scores = processed
                logits_mode = sampler.logprobs_mode == "processed_logits"
            logprobs_tensors = compute_topk_scores(
                scores,
                num_logprobs,
                torch.from_numpy(flat_sampled).to(logits.device),
                idx_mapping,
                sampler.logprob_token_ids_state,
                max_per_req_token_ids=max_per_req_token_ids,
                logits_mode=logits_mode,
            )._replace(cu_num_generated_tokens=cu_num_logits.tolist())

        sampling_mask_tensors = None
        if sampler.return_sampling_mask:
            # Upstream's fixed request-major slots: a request's j-th output
            # token reads the support of its j-th row.
            slot = np.arange(width)[None, :]
            active = slot < num_sampled[:, None]
            rows = np.where(active, cu_num_logits[:-1, None] + slot, 0).reshape(-1)
            max_num_kept = int(np.max(sampler.sampling_states.top_k[idx_mapping]))
            sampling_mask_tensors = sampling_mask_from_logits(
                processed[torch.from_numpy(rows).to(processed.device)],
                active.reshape(-1).astype(np.int32),
                max_num_kept,
            )._replace(rows_per_request=width)

        return SamplerOutput(
            sampled_token_ids=torch.from_numpy(sampled).to(logits.device),
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=torch.from_numpy(num_sampled),
            num_rejected=torch.from_numpy(num_rejected),
            sampling_mask_tensors=sampling_mask_tensors,
        )
