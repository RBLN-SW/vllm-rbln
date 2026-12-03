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

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.logits_processor.builtin import MinTokensLogitsProcessor
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops import topk_topp_sampler
from vllm.v1.sample.rejection_sampler import RejectionSampler, generate_uniform_probs
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.worker.gpu_input_batch import InputBatch

from vllm_rbln.logger import init_logger
from vllm_rbln.v1.sample.ops.fused_penalty import (
    FusedPenaltyPlan,
    active_argmax_invariant,
    apply_fused_penalty,
    without_penalties_and_logit_bias,
)
from vllm_rbln.v1.sample.ops.top_k_top_p import (
    GREEDY_TEMPERATURE,
    GREEDY_TOP_K,
    build_op_top_k_top_p,
)
from vllm_rbln.v1.sample.rbln_sampler import RBLNSampler, compile_sampler

if TYPE_CHECKING:
    from rebel import CompileContext
    from vllm.config import SpeculativeConfig


logger = init_logger(__name__)

PLACEHOLDER_TOKEN_ID = -1


class RBLNRejectionSampler(RejectionSampler):
    # mypy cannot pick the type up from the base class, and without it the
    # read-then-reassign in `__init__` below is a `has-type` cycle.
    synthetic_conditional_rates: torch.Tensor | None

    def __init__(
        self,
        sampler: Sampler,
        compile_context: "CompileContext | None" = None,
        spec_config: "SpeculativeConfig | None" = None,
        device: torch.device | None = None,
        *,
        use_rbln_sampler: bool,
    ):
        super().__init__(sampler, spec_config, device)

        # NOTE(RBLN): Config-fixed spec length. The compiled rejection-sample op
        # is dynamic=False, so padding its inputs to the per-step actual
        # `metadata.max_spec_len` (which varies 1..num_spec under variable-length
        # methods like ngram) forces a recompile per distinct value. Padding
        # to this fixed length instead keeps the op shape static.
        num_spec_tokens = (
            spec_config.num_speculative_tokens if spec_config is not None else 0
        )

        if use_rbln_sampler and self.synthetic_conditional_rates is not None:
            # The NPU impl draws the synthetic acceptance on the host.
            assert self.synthetic_conditional_rates.shape[0] == num_spec_tokens
            self.synthetic_conditional_rates = self.synthetic_conditional_rates.cpu()
        self.impl = (
            RBLNRejectionSamplerImpl(compile_context, num_spec_tokens)
            if use_rbln_sampler
            else TorchRejectionSamplerImpl()
        )
        self.penalty_state = (
            sampler._penalty_state
            if use_rbln_sampler and isinstance(sampler, RBLNSampler)
            else None
        )

    def forward(
        self,
        metadata: SpecDecodeMetadata,
        # [num_tokens, vocab_size]
        draft_probs: torch.Tensor | None,
        # [num_tokens + batch_size, vocab_size]
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        input_batch: InputBatch | None = None,
    ) -> SamplerOutput:
        """
        Args:
            metadata:
                Metadata for spec decoding.
            draft_probs (torch.Tensor | None):
                Probability distribution for the draft tokens. Shape is
                [num_tokens, vocab_size]. Can be None if probabilities are
                not provided, which is the case for ngram spec decode.
            logits (torch.Tensor):
                Target model's logits. Shape is
                [num_tokens + batch_size, vocab_size] -- every request's draft
                rows plus one bonus row each, flattened into a single tensor
                because this is the shape of the output logits.
            sampling_metadata (vllm.v1.sample.metadata.SamplingMetadata):
                Additional metadata needed for sampling, such as temperature,
                top-k/top-p parameters, or other relevant information.
            input_batch:
                The step's batch, for penalties in the graph.

        Returns:
            SamplerOutput:
                Contains the final output token IDs and their logprobs if
                requested.
        """
        assert metadata.max_spec_len <= self.impl.max_spec_len

        impl = self.impl
        holder = sampling_metadata.thinking_budget_state_holder
        if (
            isinstance(impl, RBLNRejectionSamplerImpl)
            and input_batch is not None
            and not self.synthetic_mode
            and sampling_metadata.max_num_logprobs is None
            and not sampling_metadata.logprob_token_ids
            # Upstream's processors below would leave the logits as they are.
            and sampling_metadata.no_penalties
            and sampling_metadata.allowed_token_ids_mask is None
            and not sampling_metadata.bad_words_token_ids
            and (holder is None or not holder.has_tracked_requests())
            and all(
                isinstance(p, MinTokensLogitsProcessor) and not p.min_toks
                for p in sampling_metadata.logitsprocs.non_argmax_invariant
            )
            and (
                sampling_metadata.all_greedy
                or not active_argmax_invariant(sampling_metadata)
            )
            # Request r's rows start at r * (K+1), its bonus row after its drafts.
            and logits.shape[0]
            == len(metadata.num_draft_tokens) * (impl.num_spec_tokens + 1)
            and metadata.bonus_logits_indices.tolist()
            == [
                r * (impl.num_spec_tokens + 1) + n
                for r, n in enumerate(metadata.num_draft_tokens)
            ]
        ):
            return SamplerOutput(
                sampled_token_ids=impl.rejection_sample_windowed(
                    metadata.draft_token_ids,
                    metadata.num_draft_tokens,
                    logits,
                    sampling_metadata,
                    input_batch,
                ),
                logprobs_tensors=None,
            )

        bonus_logits_indices = metadata.bonus_logits_indices
        target_logits_indices = metadata.target_logits_indices

        # Indexing with a tensor creates new storage, so both slices below are
        # safe to update in place.
        assert logits is not None
        bonus_logits = torch.index_select(logits, 0, bonus_logits_indices)
        output_logprobs_requested = sampling_metadata.max_num_logprobs is not None
        if (
            isinstance(self.impl, RBLNRejectionSamplerImpl)
            and not output_logprobs_requested
        ):
            raw_target_logits = self.impl.gather_target_logits(
                logits, target_logits_indices, len(metadata.num_draft_tokens)
            )
        else:
            raw_target_logits = torch.index_select(logits, 0, target_logits_indices)

        bonus_token_ids = None

        bonus_in_graph = (
            isinstance(self.impl, RBLNRejectionSamplerImpl)
            and not output_logprobs_requested
            and not sampling_metadata.logprob_token_ids
            and (
                sampling_metadata.all_greedy
                or not active_argmax_invariant(sampling_metadata)
            )
        )
        penalty = None
        if (
            self.penalty_state is not None
            and input_batch is not None
            and bonus_in_graph
        ):
            assert isinstance(self.impl, RBLNRejectionSamplerImpl)
            penalty = self.penalty_state.plan_with_drafts(
                sampling_metadata,
                input_batch,
                metadata.num_draft_tokens,
                self.impl.num_spec_tokens,
                logits.shape[-1],
                logits.device,
            )
        if penalty is not None:
            # The graph applies them, on top of the eager processors' masks.
            sampling_metadata = without_penalties_and_logit_bias(sampling_metadata)
        if bonus_in_graph:
            bonus_logits = self.sampler.apply_logits_processors(
                bonus_logits, sampling_metadata, predict_bonus_token=True
            )
        else:
            bonus_sampler_output = self.sampler(
                logits=bonus_logits,
                sampling_metadata=replace(sampling_metadata, max_num_logprobs=-1)
                if output_logprobs_requested
                else sampling_metadata,
                predict_bonus_token=True,
                logprobs_mode_override=(
                    "processed_logits"
                    if self.is_processed_logprobs_mode
                    else "raw_logits"
                )
                if output_logprobs_requested
                else None,
            )
            bonus_token_ids = bonus_sampler_output.sampled_token_ids
            bonus_logits = None

        # [num_tokens, vocab_size]
        target_logits = self.apply_logits_processors(
            raw_target_logits, sampling_metadata, metadata
        )

        extra = {}
        if isinstance(self.impl, RBLNRejectionSamplerImpl) and input_batch is not None:
            extra["temperature_cpu"] = input_batch.temperature_cpu_tensor
        output_token_ids = self.impl.rejection_sample(
            metadata.draft_token_ids,
            metadata.num_draft_tokens,
            metadata.max_spec_len,
            metadata.cu_num_draft_tokens,
            draft_probs,
            target_logits,
            bonus_token_ids,
            sampling_metadata,
            synthetic_mode=self.synthetic_mode,
            synthetic_conditional_rates=self.synthetic_conditional_rates,
            bonus_logits=bonus_logits,
            penalty=penalty,
            **extra,
        )

        logprobs_tensors = None
        if sampling_metadata.max_num_logprobs is not None:
            logprobs_tensors = self._get_logprobs_tensors(
                sampling_metadata.max_num_logprobs,
                metadata,
                logits,
                target_logits if self.is_processed_logprobs_mode else raw_target_logits,
                bonus_sampler_output.logprobs_tensors.logprobs,
                output_token_ids,
            )

        return SamplerOutput(
            sampled_token_ids=output_token_ids,
            logprobs_tensors=logprobs_tensors,
        )


class RejectionSamplerImpl:
    # Maximum number of speculative draft tokens allowed per request in a single
    # step. This value is chosen to be large enough to handle typical use cases.
    max_spec_len: int

    def rejection_sample(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: list[int],
        max_spec_len: int,
        cu_num_draft_tokens: torch.Tensor,
        draft_probs: torch.Tensor | None,
        target_logits: torch.Tensor,
        bonus_token_ids: torch.Tensor | None,
        sampling_metadata: SamplingMetadata,
        synthetic_mode: bool = False,
        synthetic_conditional_rates: torch.Tensor | None = None,
        bonus_logits: torch.Tensor | None = None,
        penalty: FusedPenaltyPlan | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def apply_sampling_constraints(
        self,
        logits: torch.Tensor,  # [num_tokens, vocab_size]
        cu_num_draft_tokens: torch.Tensor,  # [batch_size]
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        raise NotImplementedError


class TorchRejectionSamplerImpl(RejectionSamplerImpl):
    max_spec_len = 128

    def rejection_sample(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: list[int],
        max_spec_len: int,
        cu_num_draft_tokens: torch.Tensor,
        draft_probs: torch.Tensor | None,
        target_logits: torch.Tensor,
        bonus_token_ids: torch.Tensor | None,
        sampling_metadata: SamplingMetadata,
        synthetic_mode: bool = False,
        synthetic_conditional_rates: torch.Tensor | None = None,
        bonus_logits: torch.Tensor | None = None,
        penalty: FusedPenaltyPlan | None = None,
    ) -> torch.Tensor:
        assert bonus_token_ids is not None and penalty is None
        draft_token_ids = draft_token_ids.to(target_logits.device)
        target_logits = self.apply_sampling_constraints(
            target_logits,
            cu_num_draft_tokens,
            sampling_metadata,
        )
        target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)

        return torch_rejection_sample(
            draft_token_ids,
            num_draft_tokens,
            max_spec_len,
            cu_num_draft_tokens,
            draft_probs,
            target_probs,
            bonus_token_ids,
            sampling_metadata,
            synthetic_mode=synthetic_mode,
            synthetic_conditional_rates=synthetic_conditional_rates,
        )

    # NOTE(RBLN): This function was copied without modification to replace
    # expand_batch_to_tokens it calls with the PyTorch native implementations
    # defined in this file.
    def apply_sampling_constraints(
        self,
        logits: torch.Tensor,  # [num_tokens, vocab_size]
        cu_num_draft_tokens: torch.Tensor,  # [batch_size]
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        """Process logits based on sampling metadata.

        This function applies temperature scaling to the logits,
        as well as top-k and top-p. For greedy decoding, it returns
        the original logits.

        Args:
            logits: Input logits tensor to be processed.
            cu_num_draft_tokens: Cumulative number of draft tokens.
            sampling_metadata: Metadata containing sampling parameters such as
                temperature and whether greedy sampling is used.

        Returns:
            torch.Tensor: Processed logits if non-greedy sampling is used,
            otherwise returns the original logits.
        """
        assert logits.ndim == 2
        assert cu_num_draft_tokens.ndim == 1
        if sampling_metadata.all_greedy:
            return logits

        num_tokens = logits.shape[0]
        temperature = expand_batch_to_tokens(
            sampling_metadata.temperature,
            cu_num_draft_tokens,
            num_tokens,
            replace_from=GREEDY_TEMPERATURE,
            replace_to=1,
        )
        # NOTE(woosuk): Update `logits` in place to avoid allocating a new tensor.
        logits.div_(temperature.unsqueeze(-1))

        # Get expanded top_k and top_p tensors.
        top_k = None
        if sampling_metadata.top_k is not None:
            top_k = expand_batch_to_tokens(
                sampling_metadata.top_k,
                cu_num_draft_tokens,
                num_tokens,
            )
        top_p = None
        if sampling_metadata.top_p is not None:
            top_p = expand_batch_to_tokens(
                sampling_metadata.top_p,
                cu_num_draft_tokens,
                num_tokens,
            )

        return topk_topp_sampler.apply_top_k_top_p(logits, top_k, top_p)


class RBLNRejectionSamplerImpl(RejectionSamplerImpl):
    max_spec_len = 32

    def __init__(
        self,
        compile_context: "CompileContext | None" = None,
        num_spec_tokens: int = 0,
    ):
        super().__init__()
        self.num_spec_tokens = num_spec_tokens or self.max_spec_len

        self._compiled_rejection_sample = compile_sampler(
            rbln_rejection_sample, compile_context
        )
        self._compiled_rejection_sample_windowed = compile_sampler(
            rbln_rejection_sample_windowed, compile_context
        )
        self._windowed_params_key: list | None = None
        self._windowed_params: list[torch.Tensor | None] = []
        # The graph's small inputs, one set per shape. The same tensors every
        # step keep the runtime's bindings; a fresh address is re-bound.
        self._graph_input_buffers: dict[tuple, dict[str, torch.Tensor]] = {}

    def _buffers(
        self, batch_size: int, vocab_size: int, dtype: torch.dtype, device: torch.device
    ) -> dict[str, torch.Tensor]:
        key = (batch_size, vocab_size, dtype, device)
        if (bufs := self._graph_input_buffers.get(key)) is None:
            buf_len = batch_size * self.num_spec_tokens
            bufs = self._graph_input_buffers[key] = {
                "draft_token_ids": torch.zeros(
                    buf_len, dtype=torch.int32, device=device
                ),
                "draft_per_batch": torch.full(
                    (batch_size, self.num_spec_tokens),
                    PLACEHOLDER_TOKEN_ID,
                    dtype=torch.int32,
                    device=device,
                ),
                "temperature": torch.ones(buf_len, dtype=dtype, device=device),
                "ones": torch.ones(buf_len, dtype=dtype, device=device),
                "greedy_top_k": torch.full(
                    (batch_size,), GREEDY_TOP_K, dtype=torch.int32, device=device
                ),
                "cu_num_draft_tokens": torch.zeros(
                    batch_size, dtype=torch.int32, device=device
                ),
                "counts": torch.zeros(batch_size, dtype=torch.int32, device=device),
                "bonus_temperature": torch.ones(batch_size, dtype=dtype, device=device),
                "top_k": torch.zeros(batch_size, dtype=torch.int32, device=device),
                "top_p": torch.ones(batch_size, dtype=torch.float32, device=device),
                "synthetic_num_accepted": torch.zeros(
                    batch_size, dtype=torch.int32, device=device
                ),
            }
        return bufs

    def gather_target_logits(
        self, logits: torch.Tensor, target_logits_indices: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """The op's target logits, gathered straight into the graph's [B*K, V] input.

        A step with fewer than B*K drafts otherwise gathers into fresh storage and
        copies it into the input once more. Rows past the gathered ones keep an
        earlier step's values: the op reads them only into slots its acceptance
        count clips."""
        num_tokens = target_logits_indices.shape[0]
        bufs = self._buffers(batch_size, logits.shape[-1], logits.dtype, logits.device)
        if (buf := bufs.get("target_logits")) is None:
            buf = bufs["target_logits"] = torch.zeros(
                batch_size * self.num_spec_tokens,
                logits.shape[-1],
                dtype=logits.dtype,
                device=logits.device,
            )
        out = buf[:num_tokens]
        torch.index_select(logits, 0, target_logits_indices.to(logits.device), out=out)
        return out

    def rejection_sample(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: list[int],
        max_spec_len: int,
        cu_num_draft_tokens: torch.Tensor,
        draft_probs: torch.Tensor | None,
        target_logits: torch.Tensor,
        bonus_token_ids: torch.Tensor | None,
        sampling_metadata: SamplingMetadata,
        synthetic_mode: bool = False,
        synthetic_conditional_rates: torch.Tensor | None = None,
        bonus_logits: torch.Tensor | None = None,
        penalty: FusedPenaltyPlan | None = None,
        temperature_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """`temperature_cpu` is the host copy of the per-request temperature
        (`InputBatch.temperature_cpu_tensor`). With it, a step with fewer than
        B*K drafts expands the per-token temperature on the host and fills the
        graph's input with one copy; without it, eager device ops do that."""
        target_logits = self.apply_sampling_constraints(
            target_logits,
            cu_num_draft_tokens,
            sampling_metadata,
        )

        assert draft_token_ids.ndim == 1
        assert draft_probs is None or draft_probs.ndim == 2
        assert cu_num_draft_tokens.ndim == 1
        assert target_logits.ndim == 2

        # NOTE(RBLN): Ignore the per-step actual `max_spec_len` and pad the op
        # inputs to the config-fixed length.
        assert max_spec_len <= self.num_spec_tokens
        max_spec_len = self.num_spec_tokens

        batch_size = len(num_draft_tokens)
        num_tokens = draft_token_ids.shape[0]
        vocab_size = target_logits.shape[-1]
        # NOTE(RBLN): The NPU `rbln::rejection_sample` primitive does not
        # handle the -1 placeholder draft id (used for grammar-invalid spec
        # tokens when structured output is combined with speculative decoding;
        # see vllm PR #46533). It would either emit -1 as a real token or read
        # out of bounds. Fail fast here instead; the CPU rejection sampler
        # handles this case. TODO(RBLN): handle -1 in the primitive.
        assert bool((draft_token_ids >= 0).all()), (
            "RBLNRejectionSampler received placeholder (-1) draft token ids, "
            "which the NPU rejection_sample primitive does not support. This "
            "happens when structured output is used together with speculative "
            "decoding. Use the CPU rejection sampler for this combination."
        )
        assert draft_token_ids.is_contiguous()
        assert draft_probs is None or draft_probs.is_contiguous()
        assert target_logits.is_contiguous()
        assert (bonus_token_ids is None) != (bonus_logits is None)
        assert bonus_token_ids is None or bonus_token_ids.is_contiguous()
        assert bonus_logits is None or bonus_logits.is_contiguous()
        assert target_logits.shape == (num_tokens, vocab_size)

        device = target_logits.device
        dtype = target_logits.dtype
        bufs = self._buffers(batch_size, vocab_size, dtype, device)

        # Pad the packed inputs to the fixed [B*K] length the op wants. Rows past
        # N keep an earlier step's values: the op reads them only into slots
        # its acceptance count clips.
        N = num_tokens  # = sum(num_draft_tokens)
        padded_len = batch_size * max_spec_len
        counts_np = np.asarray(num_draft_tokens, dtype=np.int32)
        counts = torch.from_numpy(counts_np)
        reshaped_draft_token_ids = bufs["draft_token_ids"]
        draft_per_batch = bufs["draft_per_batch"]
        if padded_len == N:
            # A copy, not a view: two graph inputs must not alias one buffer.
            reshaped_draft_token_ids.copy_(draft_token_ids)
            reshaped_target_logits = target_logits
            draft_per_batch.copy_(draft_token_ids.view(batch_size, max_spec_len))
        else:
            if (reshaped_target_logits := bufs.get("target_logits")) is None:
                reshaped_target_logits = bufs["target_logits"] = torch.zeros(
                    padded_len, vocab_size, dtype=dtype, device=device
                )
            reshaped_draft_token_ids[:N] = draft_token_ids
            if (
                target_logits.untyped_storage().data_ptr()
                != reshaped_target_logits.untyped_storage().data_ptr()
            ):
                reshaped_target_logits[:N] = target_logits

            # One host-side scatter and one copy, not a device write per request.
            # Laid out from the counts alone, so the ids and the cumulative
            # counts may live on either device.
            ids = draft_token_ids
            if ids.device.type != "cpu":
                ids = ids.cpu()
            per_batch = np.full(
                (batch_size, max_spec_len), PLACEHOLDER_TOKEN_ID, dtype=np.int32
            )
            rows = np.repeat(np.arange(batch_size), counts_np)
            cols = np.arange(N) - np.repeat(np.cumsum(counts_np) - counts_np, counts_np)
            per_batch[rows, cols] = ids.numpy()
            draft_per_batch.copy_(torch.from_numpy(per_batch))

        if sampling_metadata.all_greedy:
            top_k, top_p = bufs["greedy_top_k"], None
        else:
            top_k, top_p = build_op_top_k_top_p(
                sampling_metadata,
                batch_size,
                vocab_size,
                device,
            )

            if top_k is not None:
                top_k = bufs["top_k"].copy_(top_k)
            if top_p is not None:
                top_p = bufs["top_p"].copy_(top_p)
            if penalty is not None:
                # Keep-everything: one graph for every filter combination.
                top_k = bufs["top_k"].fill_(vocab_size) if top_k is None else top_k
                top_p = bufs["top_p"].fill_(1.0) if top_p is None else top_p

        # NOTE(RBLN): Per-row temperature for the divide inside the graph. Padding
        # and greedy rows must carry 1.0 -- a 0 would divide by zero.
        reshaped_temperature = bufs["ones"]
        bonus_temperature = None
        temperature = sampling_metadata.temperature
        if not sampling_metadata.all_greedy and temperature is not None:
            reshaped_temperature = bufs["temperature"]
            if bonus_logits is not None:
                bonus_temperature = bufs["bonus_temperature"]
            if temperature_cpu is not None and temperature_cpu.shape[0] >= batch_size:
                # Expand on the host and fill each graph input with one copy.
                per_req = temperature_cpu[:batch_size].numpy().astype(
                    np.float32, copy=True
                )
                per_req[per_req == GREEDY_TEMPERATURE] = 1.0
                per_token = np.ones(padded_len, dtype=np.float32)
                per_token[:N] = np.repeat(per_req, counts_np)
                reshaped_temperature.copy_(torch.from_numpy(per_token).to(dtype))
                if bonus_temperature is not None:
                    bonus_temperature.copy_(torch.from_numpy(per_req).to(dtype))
            elif padded_len == N:
                if not sampling_metadata.all_random:
                    temperature = torch.where(
                        temperature == GREEDY_TEMPERATURE,
                        temperature.new_ones(()),
                        temperature,
                    )
                if bonus_temperature is not None:
                    bonus_temperature.copy_(temperature)
                # Full K drafts everywhere, so request r's draft c sits at
                # r * K + c. The input must stay directly allocated: an
                # `expand(...).reshape(-1)` view is rejected in `prepare_inputs`.
                reshaped_temperature.view(batch_size, max_spec_len).copy_(
                    temperature.unsqueeze(1)
                )
            else:
                if not sampling_metadata.all_random:
                    temperature = torch.where(
                        temperature == GREEDY_TEMPERATURE,
                        temperature.new_ones(()),
                        temperature,
                    )
                if bonus_temperature is not None:
                    bonus_temperature.copy_(temperature)
                reshaped_temperature.fill_(1)
                reshaped_temperature[:N] = expand_batch_to_tokens(
                    temperature, cu_num_draft_tokens, num_tokens
                )

        cu_num_draft_tokens_t = bufs["cu_num_draft_tokens"]
        cu_num_draft_tokens_t.copy_(cu_num_draft_tokens)
        num_draft_tokens_t = bufs["counts"]
        num_draft_tokens_t.copy_(counts)

        synthetic_num_accepted = None
        if synthetic_mode:
            assert synthetic_conditional_rates is not None
            # `cumprod` stops the count at the first rejection.
            width = synthetic_conditional_rates.shape[0]
            accepted = torch.rand(batch_size, width) < synthetic_conditional_rates
            drawn = accepted.to(torch.int32).cumprod(dim=1).sum(dim=1)
            synthetic_num_accepted = bufs["synthetic_num_accepted"]
            synthetic_num_accepted.copy_(torch.minimum(drawn, counts))

        return self._compiled_rejection_sample(
            reshaped_draft_token_ids,
            reshaped_target_logits,
            cu_num_draft_tokens_t,
            top_k,
            top_p,
            reshaped_temperature,
            draft_per_batch,
            bonus_token_ids,
            num_draft_tokens_t,
            bonus_logits,
            bonus_temperature,
            synthetic_num_accepted,
            *((penalty.cidx, penalty.lanes) if penalty is not None else ()),
        )

    def rejection_sample_windowed(
        self,
        draft_token_ids: torch.Tensor,
        num_draft_tokens: list[int],
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        input_batch: InputBatch,
    ) -> torch.Tensor:
        """`rbln_rejection_sample_windowed` on inputs built from host state.

        The drafts stay a host buffer of the graph and the logits are on the
        device already, so the call does not wait for the device. The sampling
        parameters are device tensors kept while their values repeat; new values
        are copied over at the call, which waits for the device work in flight.

        Args:
            draft_token_ids: Packed, on the host.
            logits: Row r * (K+1) + j is request r's draft position j, and row
                r * (K+1) + num_draft_tokens[r] its bonus row.
            input_batch: The host copy of the sampling parameters.

        Returns:
            The [B, K+1] output, int32 on the device.
        """
        batch_size = len(num_draft_tokens)
        width = self.num_spec_tokens + 1
        device = logits.device
        drafts = torch.full((batch_size, width - 1), PLACEHOLDER_TOKEN_ID)
        drafts[
            torch.arange(width - 1) < torch.tensor(num_draft_tokens).unsqueeze(1)
        ] = draft_token_ids.to(drafts.dtype)
        args = [drafts.to(device), logits]
        if not sampling_metadata.all_greedy:
            # Rows past the live requests repeat the last one, as the padded
            # sampling metadata does.
            req = torch.arange(batch_size).clamp(max=input_batch.num_reqs - 1)
            temperature = input_batch.temperature_cpu_tensor[req]
            top_k, top_p = build_op_top_k_top_p(
                replace(
                    sampling_metadata,
                    temperature=temperature,
                    top_k=None
                    if sampling_metadata.top_k is None
                    else input_batch.top_k_cpu_tensor[req],
                    top_p=None
                    if sampling_metadata.top_p is None
                    else input_batch.top_p_cpu_tensor[req],
                ),
                batch_size,
                logits.shape[-1],
                temperature.device,
            )
            temperature = torch.where(
                temperature == GREEDY_TEMPERATURE, temperature.new_ones(()), temperature
            ).to(logits.dtype)
            params = (temperature, top_k, top_p)
            key = [None if t is None else t.tolist() for t in params]
            if key != self._windowed_params_key:
                self._windowed_params_key = key
                self._windowed_params = [
                    None if t is None else t.repeat_interleave(width).to(device)
                    for t in params
                ]
            args += self._windowed_params
        return self._compiled_rejection_sample_windowed(*args)

    def apply_sampling_constraints(
        self,
        logits: torch.Tensor,  # [num_tokens, vocab_size]
        cu_num_draft_tokens: torch.Tensor,  # [batch_size]
        sampling_metadata: SamplingMetadata,
    ) -> torch.Tensor:
        """Return the target logits unchanged.

        Temperature is divided inside the graph, and `rbln::rejection_sample`
        applies `top_k`/`top_p` itself.
        """
        assert logits.ndim == 2
        assert cu_num_draft_tokens.ndim == 1
        return logits


def rbln_rejection_sample(
    draft_token_ids: torch.Tensor,
    target_logits: torch.Tensor,
    cu_num_draft_tokens: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    temperature: torch.Tensor,
    draft_per_batch: torch.Tensor,
    bonus_token_ids: torch.Tensor | None,
    num_draft_tokens: torch.Tensor,
    bonus_logits: torch.Tensor | None = None,
    bonus_temperature: torch.Tensor | None = None,
    synthetic_num_accepted: torch.Tensor | None = None,
    cidx: torch.Tensor | None = None,
    lanes: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample, then build the output token ids.

    Args:
        draft_token_ids: Packed-then-padded. Shape is [B*K], int32.
        target_logits: Raw -- temperature and the softmax are applied here.
            Shape is [B*K, vocab_size].
        cu_num_draft_tokens: Shape is [B].
        top_k: Shape is [B], int32.
        top_p: Shape is [B].
        temperature: Per-row divisor. Padding and greedy rows carry 1.0, since
            a 0 would divide by zero. Shape is [B*K].
        draft_per_batch: Per-request, with `PLACEHOLDER_TOKEN_ID` in the
            padding. Shape is [B, K], int32.
        bonus_token_ids: The token a request that accepts every draft emits.
            Shape is [B, 1]. None when the graph draws it from `bonus_logits`.
        num_draft_tokens: Shape is [B], int32.
        bonus_logits: The bonus rows' raw logits, argmaxed unless
            `bonus_temperature` is given. Shape is [B, vocab_size].
        bonus_temperature: Per-row divisor for a top-k/top-p draw of the bonus
            token under the same `top_k`/`top_p`. Shape is [B].
        synthetic_num_accepted: Simulates an acceptance rate:
            `rbln::rejection_sample` runs unchanged -- that is the cost being
            measured -- and only its count is replaced. The row then ends on
            the draft at that count. Shape is [B], int32.
        cidx, lanes: A `FusedPenaltyPlan` over target then bonus rows.

    Returns:
        The sampled token ids, `PLACEHOLDER_TOKEN_ID` in unfilled slots. Shape
        is [B, K+1], int32.
    """
    if cidx is not None:
        assert lanes is not None and bonus_logits is not None
        # Joined, so a single request still has more than one row.
        logits = torch.cat([target_logits, bonus_logits])
        rows, vocab_size = logits.shape
        logits = apply_fused_penalty(
            logits, cidx, lanes, rows, vocab_size, cidx.shape[1]
        )
        num_targets = target_logits.shape[0]
        target_logits, bonus_logits = logits[:num_targets], logits[num_targets:]
    target_logits = target_logits * (1.0 / temperature).unsqueeze(-1)
    target_probs = target_logits.softmax(dim=-1)

    # ------------------------------------------------------------------
    # rbln::rejection_sample Returns:
    #   recovered_token_ids : [B, K] int32 — per-request padded recovered tokens.
    #   num_accepted        : [B]    int32 — per-request number of accepted draft
    #                                       tokens (in [0, num_draft_tokens[r]]).
    # ------------------------------------------------------------------
    recovered_token_ids, num_accepted = torch.ops.rbln.rejection_sample(
        draft_token_ids,
        target_probs,
        cu_num_draft_tokens,
        top_k,
        top_p,
    )

    # ---- Build the [B, K+1] output ----
    # Column j of row r takes, whichever case applies:
    #   j <  num_accepted[r]                   -> draft_per_batch[r, j]
    #   j == num_accepted[r], some rejected    -> recovered_token_ids[r, j]
    #   j == num_draft_tokens[r], all accepted -> bonus_token_ids[r]
    #   otherwise                              -> PLACEHOLDER_TOKEN_ID
    # Fixed shapes only: every index is an `arange` compared against a tensor,
    # never a computed index that gets gathered -- that fails to compile at B=1.
    batch_size, max_spec_len = draft_per_batch.shape
    num_accepted = num_accepted.reshape(batch_size)

    if bonus_logits is not None and bonus_temperature is not None:
        bonus_probs = torch.softmax(
            bonus_logits * (1.0 / bonus_temperature).unsqueeze(1), dim=-1
        )
        bonus = torch.ops.rbln.top_k_top_p(bonus_probs, top_k, top_p).reshape(-1, 1)
    elif bonus_logits is not None:
        # `rbln::argmax` returns [B]; `bonus_token_ids` already comes as [B, 1].
        bonus = torch.ops.rbln.argmax(bonus_logits).unsqueeze(1)
    else:
        assert bonus_token_ids is not None
        bonus = bonus_token_ids

    if synthetic_num_accepted is not None:
        # `recovered_token_ids` is a zero except at `num_accepted`, where it stopped.
        drawn_token = recovered_token_ids.gather(
            1, num_accepted.clamp(max=max_spec_len - 1).to(torch.int64).unsqueeze(1)
        )
        valid = (draft_per_batch >= 0) & (draft_per_batch < target_logits.shape[-1])
        # The token of `rbln::rejection_sample` is only valid where it stopped.
        # Reading it keeps `rbln::rejection_sample` in the graph.
        recovered_token_ids = torch.where(valid, draft_per_batch, drawn_token)
        still_valid = torch.ones_like(valid[:, 0])
        leading_valid = torch.zeros_like(synthetic_num_accepted.reshape(batch_size))
        for position in range(max_spec_len):
            still_valid = still_valid & valid[:, position]
            leading_valid = leading_valid + still_valid.to(leading_valid.dtype)
        num_accepted = torch.minimum(
            synthetic_num_accepted.reshape(batch_size),
            torch.where(
                leading_valid < num_draft_tokens,
                (leading_valid - 1).clamp(min=0),
                leading_valid,
            ),
        )
    # `all_accepted` is True for inactive rows too (0 == 0), which is what the
    # bonus placement wants; recovery needs `num_draft_tokens > 0` to exclude them.
    all_accepted = num_accepted == num_draft_tokens
    partially_accepted = (num_draft_tokens > 0) & (num_accepted != num_draft_tokens)

    positions_k1 = torch.arange(
        max_spec_len + 1,
        dtype=num_accepted.dtype,
        device=num_accepted.device,
    ).unsqueeze(0)
    positions = positions_k1[:, :max_spec_len]

    out = draft_per_batch.new_full((batch_size, max_spec_len + 1), PLACEHOLDER_TOKEN_ID)
    head = torch.where(
        positions < num_accepted.unsqueeze(1), draft_per_batch, out[:, :max_spec_len]
    )
    head = torch.where(
        (positions == num_accepted.unsqueeze(1)) & partially_accepted.unsqueeze(1),
        recovered_token_ids,
        head,
    )
    out = torch.cat([head, out[:, max_spec_len:]], dim=1)

    bonus_mask = all_accepted.unsqueeze(1) & (
        positions_k1 == num_draft_tokens.unsqueeze(1)
    )
    return torch.where(bonus_mask, bonus.to(dtype=out.dtype), out)


def rbln_rejection_sample_windowed(
    draft_token_ids: torch.Tensor,
    logits: torch.Tensor,
    temperature: torch.Tensor | None = None,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw a token from every row of the decode windows, then accept each
    request's drafts up to the first draw that differs.

    That is `rbln::rejection_sample`'s rule, a draft is accepted when the
    target's own draw equals it, applied here rather than read from the kernel,
    whose count and filler slots need host ops. The draw at the first miss is
    the recovered token; with no miss, the bonus row's draw is the bonus token.
    A draft outside [0, vocab_size) never equals a draw, so
    `PLACEHOLDER_TOKEN_ID` in a request's unused slots ends its drafts there.

    Args:
        draft_token_ids: Shape is [B, K], int64.
        logits: Raw, in decode windows. Shape is [B*(K+1), vocab_size].
        temperature: Per-row divisor, 1.0 at greedy rows. None for an
            all-greedy step, which takes the argmax instead.
        top_k, top_p: Per row, as `rbln::top_k_top_p` takes them.

    Returns:
        The sampled token ids, `PLACEHOLDER_TOKEN_ID` after the accepted drafts
        and the one token that follows them, shape [B, K+1], int32.
    """
    batch_size, num_spec_tokens = draft_token_ids.shape
    width = num_spec_tokens + 1
    if temperature is None:
        drawn = torch.ops.rbln.argmax(logits)
    else:
        probs = (logits * (1.0 / temperature).unsqueeze(-1)).softmax(dim=-1)
        drawn = torch.ops.rbln.top_k_top_p(probs, top_k, top_p)
    drawn = drawn.reshape(batch_size, width)

    # The drafts come in as int64, which has no device kernel: this pad runs on
    # the host at the head of the graph and they stay a host buffer. As int32
    # they would be a device input, copied over at the call after the device
    # work in flight.
    lanes = 64
    drafts = torch.nn.functional.pad(
        draft_token_ids, (0, lanes - num_spec_tokens), value=PLACEHOLDER_TOKEN_ID
    ).to(torch.int32)
    miss = torch.nn.functional.pad(drawn, (0, lanes - width)) != drafts
    # The count is the first miss, at column K at the latest. Scored so the
    # earliest is highest, an argmax over 64 lanes returns it as int32 on the
    # device; an int32 reduction or an int<->float cast would run on the host.
    rank = (lanes - torch.arange(lanes, device=logits.device)).to(torch.bfloat16)
    num_accepted = torch.ops.rbln.argmax(
        miss.to(torch.bfloat16) * rank.reshape(1, lanes)
    )

    column = torch.arange(width, dtype=torch.int32, device=logits.device)
    keep = torch.clamp(
        num_accepted.reshape(batch_size, 1) - column.reshape(1, width) + 1, 0, 1
    )
    return (drawn + 1) * keep - 1


def torch_rejection_sample(
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [batch_size]
    num_draft_tokens: list[int],
    max_spec_len: int,
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens, vocab_size]
    draft_probs: torch.Tensor | None,
    # [num_tokens, vocab_size]
    target_probs: torch.Tensor,
    # [batch_size, 1]
    bonus_token_ids: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    synthetic_mode: bool = False,
    synthetic_conditional_rates: torch.Tensor | None = None,
) -> torch.Tensor:
    assert draft_token_ids.ndim == 1
    assert draft_probs is None or draft_probs.ndim == 2
    assert cu_num_draft_tokens.ndim == 1
    assert target_probs.ndim == 2

    batch_size = len(num_draft_tokens)
    num_tokens = draft_token_ids.shape[0]
    vocab_size = target_probs.shape[-1]
    device = target_probs.device
    assert draft_token_ids.is_contiguous()
    assert draft_probs is None or draft_probs.is_contiguous()
    assert target_probs.is_contiguous()
    assert bonus_token_ids.is_contiguous()
    assert target_probs.shape == (num_tokens, vocab_size)

    # Create output buffer.
    output_token_ids = torch.full(
        (batch_size, max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,  # Consistent with SamplerOutput.sampled_token_ids.
        device=device,
    )

    if sampling_metadata.all_greedy:
        is_greedy = None
    else:
        is_greedy = sampling_metadata.temperature == GREEDY_TEMPERATURE

    # NOTE(RBLN): Generate uniform probs up front. Synthetic-acceptance mode
    # (ported from vllm 0.22) needs them in the greedy kernel too; otherwise
    # only the random path needs them. Skip when all-greedy and synthetic off.
    uniform_probs = None
    if synthetic_mode or not sampling_metadata.all_greedy:
        uniform_probs = generate_uniform_probs(
            num_tokens,
            num_draft_tokens,
            sampling_metadata.generators,
            device,
        )

    if not sampling_metadata.all_random:
        # Rejection sampling for greedy sampling requests.
        target_argmax = target_probs.argmax(dim=-1)

        # NOTE(RBLN): Call torch_rejection_greedy_sample_kernel instead of
        # rejection_greedy_sample_kernel
        torch_rejection_greedy_sample_kernel(
            output_token_ids,
            cu_num_draft_tokens,
            draft_token_ids,
            target_argmax,
            bonus_token_ids,
            is_greedy,
            batch_size,
            device,
            target_probs.shape[-1],
            uniform_probs=uniform_probs,
            synthetic_conditional_rates=synthetic_conditional_rates,
            synthetic_mode=synthetic_mode,
        )
        if sampling_metadata.all_greedy:
            return output_token_ids

    # Sample recovered tokens for each position.
    # [num_tokens]
    recovered_token_ids = sample_recovered_tokens(
        max_spec_len,
        num_draft_tokens,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        sampling_metadata,
        device,
    )

    # NOTE(RBLN): Call torch_rejection_random_sample_kernel instead of
    # rejection_random_sample_kernel
    assert uniform_probs is not None
    torch_rejection_random_sample_kernel(
        output_token_ids,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        bonus_token_ids,
        recovered_token_ids,
        uniform_probs,
        is_greedy,
        batch_size,
        device,
        synthetic_conditional_rates=synthetic_conditional_rates,
        synthetic_mode=synthetic_mode,
    )

    return output_token_ids


def expand_batch_to_tokens(
    x: torch.Tensor,  # [batch_size]
    cu_num_tokens: torch.Tensor,  # [batch_size]
    num_tokens: int,
    replace_from: int = 0,
    replace_to: int | float = 0,
) -> torch.Tensor:
    """Expand [batch_size] tensor to [num_tokens] tensor based on the number of
    tokens per batch in cu_num_tokens.

    For example, if x = [a, b, c] and cu_num_tokens = [2, 5, 6], then
    num_tokens = 6, and expanded_x = [a, a, b, b, b, c].

    Args:
        x: [batch_size] tensor to expand.
        cu_num_tokens: [batch_size] tensor containing the cumulative number of
            tokens per batch. Each element represents the total number of
            tokens up to and including that batch.
        num_tokens: Total number of tokens.
        replace_from: int = 0
            Value to be replaced if it is found in x.
        replace_to: int | float = 0
            Value to replace with when replace_from is found.
    Returns:
        expanded_x: [num_tokens] tensor.
    """
    batch_size = x.shape[0]
    assert cu_num_tokens.shape[0] == batch_size
    # NOTE(RBLN): Call torch_expand_kernel instead of expand_kernel
    expanded_x = torch_expand_kernel(
        x, cu_num_tokens, num_tokens, replace_from, replace_to
    )
    return expanded_x


# NOTE(RBLN): Note that max_spec_len is not used, but kept to match with the
# upstream code and prevent confusions.
def sample_recovered_tokens(
    max_spec_len: int,
    num_draft_tokens: list[int],
    # [batch_size]
    cu_num_draft_tokens: torch.Tensor,
    # [num_tokens]
    draft_token_ids: torch.Tensor,
    # [num_tokens, vocab_size]
    draft_probs: torch.Tensor | None,
    # [num_tokens, vocab_size]
    target_probs: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    device: torch.device,
) -> torch.Tensor:
    # NOTE(woosuk): Create only one distribution for each request.
    batch_size = len(num_draft_tokens)
    vocab_size = target_probs.shape[-1]
    q = torch.empty(
        (batch_size, vocab_size),
        dtype=torch.float32,
        device=device,
    )
    q.exponential_()
    for i, generator in sampling_metadata.generators.items():
        # Do not generate random numbers for requests with no draft tokens.
        # This can be important for reproducibility.
        if num_draft_tokens[i] > 0:
            q[i].exponential_(generator=generator)

    # NOTE(RBLN): Call torch_sample_recovered_tokens_kernel instead of
    # sample_recovered_tokens_kernel
    recovered_token_ids = torch_sample_recovered_tokens_kernel(
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        q,
        batch_size,
        device,
    )
    return recovered_token_ids


# NOTE(RBLN): PyTorch native replacement of rejection_greedy_sample_kernel
def torch_rejection_greedy_sample_kernel(
    output_token_ids: torch.Tensor,
    cu_num_draft_tokens: torch.Tensor,
    draft_token_ids: torch.Tensor,
    target_argmax: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    is_greedy: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
    vocab_size: int,
    uniform_probs: torch.Tensor | None = None,
    synthetic_conditional_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
) -> None:
    if is_greedy is None:
        is_greedy_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    else:
        is_greedy_mask = is_greedy.to(device=device, dtype=torch.bool)

    cu = cu_num_draft_tokens.to(device=device, dtype=torch.int64)
    start = torch.zeros_like(cu)
    start[1:] = cu[:-1]
    end = cu
    lens = (end - start).to(torch.int64)

    for req_idx in range(batch_size):
        if not bool(is_greedy_mask[req_idx]):
            continue

        n = int(lens[req_idx].item())

        if n == 0:
            output_token_ids[req_idx, 0] = bonus_token_ids[req_idx].to(torch.int32)
            continue

        s = int(start[req_idx].item())
        e = s + n

        d = draft_token_ids[s:e]
        t = target_argmax[s:e]

        if synthetic_mode:
            assert uniform_probs is not None
            assert synthetic_conditional_rates is not None
            u = uniform_probs[s:e]
            rate = synthetic_conditional_rates[:n].to(device=u.device, dtype=u.dtype)
            # NOTE(RBLN): reject draft ids that are not real tokens before
            # the synthetic rate can accept them. This branch emits `d`
            # verbatim below, so an id outside [0, vocab) would leave the
            # sampler as an output token -- -1 padding (vllm PR #46533) at the
            # bottom, and at the top an EAGLE3 id that `d2t` failed to map.
            # The non-synthetic branch below needs no such check: it only ever
            # emits `target_argmax`, which is in range by construction.
            accepted = (u < rate) & (d >= 0) & (d < vocab_size)
            rej = ~accepted
            if rej.any():
                k = int(rej.to(torch.int64).argmax().item())
                if k > 0:
                    output_token_ids[req_idx, :k] = d[:k].to(torch.int32)
                output_token_ids[req_idx, k] = t[k].to(torch.int32)
            else:
                output_token_ids[req_idx, :n] = d.to(torch.int32)
                output_token_ids[req_idx, n] = bonus_token_ids[req_idx].to(torch.int32)
            continue

        mismatch = d != t
        if mismatch.any():
            k = int(mismatch.to(torch.int64).argmax().item())
            out_len = k + 1
            output_token_ids[req_idx, :out_len] = t[:out_len].to(torch.int32)
        else:
            output_token_ids[req_idx, :n] = t.to(torch.int32)
            output_token_ids[req_idx, n] = bonus_token_ids[req_idx].to(torch.int32)


# NOTE(RBLN): PyTorch native replacement of rejection_random_sample_kernel
def torch_rejection_random_sample_kernel(
    output_token_ids: torch.Tensor,
    cu_num_draft_tokens: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_probs: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    recovered_token_ids: torch.Tensor,
    uniform_probs: torch.Tensor,
    is_greedy: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
    synthetic_conditional_rates: torch.Tensor | None = None,
    synthetic_mode: bool = False,
) -> None:
    if is_greedy is None:
        is_greedy_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
    else:
        is_greedy_mask = is_greedy.to(device=device, dtype=torch.bool)

    cu = cu_num_draft_tokens.to(device=device, dtype=torch.int64)
    start = torch.zeros_like(cu)
    start[1:] = cu[:-1]
    end = cu
    lens = (end - start).to(torch.int64)

    for req_idx in range(batch_size):
        if bool(is_greedy_mask[req_idx]):
            continue

        n = int(lens[req_idx].item())

        if n == 0:
            output_token_ids[req_idx, 0] = bonus_token_ids[req_idx].to(torch.int32)
            continue

        s = int(start[req_idx].item())
        e = s + n

        d_ids = draft_token_ids[s:e].to(torch.int64)
        u = uniform_probs[s:e].to(torch.float64)

        # NOTE(RBLN): draft ids that must be rejected outright. Two sources:
        #   -1        padding for absent drafts (vllm PR #46533)
        #   >= vocab  an EAGLE3 drafter samples over `draft_vocab_size` and maps
        #             back through `d2t`; a stale or unmapped entry lands at or
        #             past the target vocab.
        # Both bounds have to be in the REJECT mask, not just clamped for the
        # gather: clamping alone lets an out-of-range id ride the clamped
        # token's probability through acceptance and then get emitted verbatim
        # below, because the output is written from `draft_token_ids`, not from
        # the clamped copy.
        invalid_mask = (d_ids < 0) | (d_ids >= target_probs.shape[-1])

        if synthetic_mode:
            assert synthetic_conditional_rates is not None
            rate = synthetic_conditional_rates[:n].to(device=u.device, dtype=u.dtype)
            accept = u < rate
        else:
            # Clamp only so the gather stays in bounds -- on this backend an
            # out-of-range index reads past the row and segfaults in the host
            # kernel rather than raising (rebellions-sw/fsw-inference#430).
            # Rejection of those positions is `invalid_mask`'s job, above.
            safe_ids = d_ids.clamp(0, target_probs.shape[-1] - 1)
            t_prob = (
                target_probs[s:e]
                .gather(1, safe_ids.unsqueeze(1))
                .squeeze(1)
                .to(torch.float64)
            )

            if draft_probs is None:
                accept = t_prob >= u
            else:
                d_prob = (
                    draft_probs[s:e]
                    .gather(1, safe_ids.unsqueeze(1))
                    .squeeze(1)
                    .to(torch.float64)
                )
                accept = (d_prob > 0) & ((t_prob / d_prob) >= u)

        accept = accept & ~invalid_mask

        if (~accept).any():
            k = int((~accept).to(torch.int64).argmax().item())
            if k > 0:
                output_token_ids[req_idx, :k] = draft_token_ids[s : s + k].to(
                    torch.int32
                )
            output_token_ids[req_idx, k] = recovered_token_ids[s + k].to(torch.int32)
        else:
            output_token_ids[req_idx, :n] = draft_token_ids[s:e].to(torch.int32)
            output_token_ids[req_idx, n] = bonus_token_ids[req_idx].to(torch.int32)


# NOTE(RBLN): PyTorch native replacement of expand_kernel
def torch_expand_kernel(
    input: torch.Tensor,
    cu_num_tokens: torch.Tensor,
    num_tokens: int,
    replace_from: int = 0,
    replace_to: int | float = 0,
) -> torch.Tensor:
    prev = torch.zeros_like(cu_num_tokens)
    prev[1:] = cu_num_tokens[:-1]
    counts = (cu_num_tokens - prev).to(torch.int64)

    expanded_x = input.repeat_interleave(counts)

    if replace_from != replace_to:
        expanded_x = torch.where(
            expanded_x == replace_from,
            expanded_x.new_tensor(replace_to),
            expanded_x,
        )

    if expanded_x.numel() != num_tokens:
        if expanded_x.numel() > num_tokens:
            expanded_x = expanded_x[:num_tokens]
        else:
            pad = expanded_x.new_full((num_tokens - expanded_x.numel(),), replace_to)
            expanded_x = torch.cat([expanded_x, pad], dim=0)

    return expanded_x


# NOTE(RBLN): PyTorch native replacement of sample_recovered_tokens_kernel
def torch_sample_recovered_tokens_kernel(
    cu_num_draft_tokens: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_probs: torch.Tensor,
    q: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    recovered_token_ids = torch.empty_like(draft_token_ids)

    cu = cu_num_draft_tokens.to(device=device, dtype=torch.int64)
    start = torch.zeros_like(cu)
    start[1:] = cu[:-1]
    end = cu
    lens = (end - start).to(torch.int64)

    for req_idx in range(batch_size):
        n = int(lens[req_idx].item())
        if n <= 0:
            continue
        s = int(start[req_idx].item())
        e = s + n

        q_req = q[req_idx].to(torch.float32)

        if draft_probs is None:
            prob = target_probs[s:e].to(torch.float32)
            d_ids = draft_token_ids[s:e].to(torch.int64)
            prob = prob.clone()
            # NOTE(RBLN): zero the drafted token's probability so recovery
            # cannot resample it -- but only where the draft id is a real
            # token. Clamping an invalid id into range instead would zero some
            # innocent token (id 0, or the last one) and distort the recovery
            # distribution; those positions have no drafted token to exclude,
            # so recovery samples from the target distribution unchanged
            # (vllm PR #46533).
            # Stays in-place and touches one element per row: writing the
            # gathered value back for invalid rows makes them a no-op. Selecting
            # rows instead (`prob[valid_rows] = ...`) would copy a
            # (rows, vocab) block -- megabytes per request per step.
            safe = d_ids.clamp(0, prob.shape[-1] - 1).unsqueeze(1)
            keep = ((d_ids < 0) | (d_ids >= prob.shape[-1])).unsqueeze(1)
            prob.scatter_(1, safe, torch.where(keep, prob.gather(1, safe), 0.0))
        else:
            prob = torch.maximum(
                target_probs[s:e].to(torch.float32)
                - draft_probs[s:e].to(torch.float32),
                torch.zeros((), device=device, dtype=torch.float32),
            )

        scores = prob / q_req.unsqueeze(0)
        recovered_token_ids[s:e] = scores.argmax(dim=-1).to(recovered_token_ids.dtype)

    return recovered_token_ids
