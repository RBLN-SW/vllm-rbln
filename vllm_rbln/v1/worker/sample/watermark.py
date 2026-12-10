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
"""Watermarked sampling: upstream's `v1/watermarking/gpu_sampler`
`GPUWatermarkSampler` on the eager sampler.

Upstream's watermarker runs its PRF as plain torch ops off CUDA; those are
int64 bit operations over the whole vocabulary, so they run on the host. The
contexts and their deduplication come from the host token history.
"""

from functools import partial
from typing import Literal, cast

import numpy as np
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.watermarking.watermarker import RandomSampler, Watermarker
from vllm.v1.worker.gpu.sample.watermark import repeated_context_mask

from vllm_rbln.logger import init_logger
from vllm_rbln.v1.worker.sample.sampler import Sampler

logger = init_logger(__name__)


class WatermarkSampler(Sampler):
    def __init__(
        self,
        watermarker: Watermarker,
        *args,
        deduplicate_contexts: Literal["none", "single_turn", "all"] = "single_turn",
        deduplicate_contexts_max_history: int | None = 8192,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.watermarker = watermarker
        self.deduplicate_contexts = deduplicate_contexts
        self.deduplicate_contexts_max_history = deduplicate_contexts_max_history
        self.watermarking = np.ones(self.sampling_states.max_num_reqs, dtype=bool)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> None:
        super().add_request(req_idx, sampling_params)
        self.watermarking[req_idx] = bool(sampling_params.watermarking)
        if sampling_params.watermarking and sampling_params.temperature == 0:
            logger.warning_once(
                "Watermarking is enabled, but greedy decoding "
                "(temperature=0) cannot be watermarked. This request will use "
                "ordinary greedy sampling."
            )

    def _sample_random(
        self,
        processed_logits: torch.Tensor,
        idx_mapping_np: np.ndarray,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        has_topp_only_rows: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        temperature = self.sampling_states.temperature[idx_mapping_np]
        enabled = self.watermarking[idx_mapping_np] & (temperature != 0)
        if not np.any(enabled):
            return super()._sample_random(
                processed_logits,
                idx_mapping_np,
                top_k,
                top_p,
                has_topp_only_rows,
            )

        processed_logits = apply_top_k_top_p_pytorch(processed_logits, top_k, top_p)
        contexts = self._get_contexts(idx_mapping_np)
        skip_mask = ~enabled | (contexts < 0).any(axis=-1)
        if self.deduplicate_contexts != "none":
            skip_mask |= self._get_repeated_contexts(idx_mapping_np, contexts)

        host_logits = processed_logits.cpu()
        # The rows it skips sample as the eager sampler does.
        random_sampler = partial(self.gumbel_sample, idx_mapping_np=idx_mapping_np)
        output = self.watermarker.sample(
            host_logits,
            torch.from_numpy(contexts),
            cast(RandomSampler, random_sampler),
            skip_mask=torch.from_numpy(skip_mask),
        )
        output_logits = (
            processed_logits
            if output.logits is host_logits
            else output.logits.to(processed_logits.device)
        )
        return output.token_ids.to(processed_logits.device), output_logits

    def _get_contexts(self, idx_mapping_np: np.ndarray) -> np.ndarray:
        """[num_reqs, context_width] last output tokens of each row, -1 before
        the output starts."""
        req_states = self.req_states
        total_lens = req_states.total_len.np[idx_mapping_np].astype(np.int64)
        prompt_lens = req_states.prompt_len.np[idx_mapping_np].astype(np.int64)
        offsets = np.arange(-self.watermarker.context_width, 0, dtype=np.int64)
        positions = total_lens[:, None] + offsets
        tokens = req_states.all_token_ids.np[
            idx_mapping_np[:, None], np.clip(positions, 0, None)
        ]
        return np.where(positions >= prompt_lens[:, None], tokens, -1).astype(np.int64)

    def _get_repeated_contexts(
        self, idx_mapping_np: np.ndarray, contexts: np.ndarray
    ) -> np.ndarray:
        req_states = self.req_states
        repeated = repeated_context_mask(
            req_states.all_token_ids.cpu,
            torch.from_numpy(idx_mapping_np.astype(np.int64)),
            req_states.prompt_len.cpu,
            req_states.total_len.cpu,
            torch.from_numpy(contexts),
            self.deduplicate_contexts_max_history,
            include_prompt=self.deduplicate_contexts == "all",
            skip_partial_context=self.deduplicate_contexts == "all",
        )
        return repeated.numpy()
