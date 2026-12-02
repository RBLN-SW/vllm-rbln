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

import numpy as np
import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch
from vllm.v1.worker.cpu.sampler import CPUSampler
from vllm.v1.worker.cpu.states import CPURequestState

from vllm_rbln.utils.optimum.bucket import get_sampler_bucket_sizes, select_bucket_size
from vllm_rbln.v1.sampler_graphs import (
    compile_sampler,
    rbln_greedy_sample,
    rbln_top_k_top_p_sample,
)
from vllm_rbln.v1.worker.optimum_input_batch_v2 import gumbel_sample


class OptimumCPUSampler(CPUSampler):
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


class RBLNSamplerBuckets:
    def __init__(
        self,
        max_num_seqs: int,
        vocab_size: int,
        dtype: torch.dtype,
        device: torch.device,
        decoder_batch_sizes: tuple[int, ...] | None = None,
    ) -> None:
        self.dtype = dtype
        if decoder_batch_sizes is None:
            self.bucket_sizes = tuple(get_sampler_bucket_sizes(max_num_seqs))
        else:
            self.bucket_sizes = tuple(sorted({1, *decoder_batch_sizes}))
        self.logits_buffers = {
            bucket_size: torch.empty(
                (bucket_size, vocab_size), dtype=dtype, device=device
            )
            for bucket_size in self.bucket_sizes
            if bucket_size > 1
        }

    def prepare_logits(self, logits: torch.Tensor) -> torch.Tensor:
        num_reqs = logits.shape[0]
        if num_reqs == 1:
            return logits.to(dtype=self.dtype).contiguous()

        bucket_size = select_bucket_size(num_reqs, self.bucket_sizes)
        padded_logits = self.logits_buffers[bucket_size]
        padded_logits[:num_reqs].copy_(logits)
        padded_logits[num_reqs:].zero_()
        return padded_logits


class OptimumRBLNSampler(CPUSampler):
    buckets: RBLNSamplerBuckets

    def __init__(
        self,
        vllm_config: VllmConfig,
        max_num_reqs: int,
        vocab_size: int,
        device: torch.device,
        req_states: CPURequestState,
        use_fp64_gumbel: bool = False,
    ) -> None:
        if use_fp64_gumbel:
            raise NotImplementedError("RBLN sampling does not support FP64 Gumbel.")
        super().__init__(vllm_config, max_num_reqs, vocab_size, device, req_states)
        self._compiled_greedy_sample = compile_sampler(rbln_greedy_sample, None)
        self._compiled_top_k_top_p_sample = compile_sampler(
            rbln_top_k_top_p_sample, None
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert not use_fused_sampler
        num_rows, vocab_size = processed_logits.shape
        padded_logits = self.buckets.prepare_logits(processed_logits)
        if not np.any(self.sampling_states.temperature_np[idx_mapping_np]):
            sampled = self._compiled_greedy_sample(padded_logits)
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

        # CPUSampler.sample has already applied temperature.
        sampled = self._compiled_top_k_top_p_sample(padded_logits, None, top_k, top_p)
        return sampled[:num_rows], processed_logits
