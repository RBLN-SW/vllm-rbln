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
"""Draft verification in one compiled graph, `rbln::rejection_sample`, with
the fused penalties of `--rbln-use-fused-sampling` in the same graph. Like the
RBLN sampler, it ignores per-request seeds.

The graph runs at the decode batch bound and the configured number of
speculative tokens, so one shape serves every step. The synthetic method
draws each request's accepted count on the host. A step with logprobs or a
random row's min_p samples the bonus row on the RBLN sampler and feeds it in,
and min_p leaves the draft rows alone. A step it cannot express
-- a sampling mask, trace replay, a placeholder draft -- takes the eager
verification it wraps.
"""

import numpy as np
import torch
from vllm.sampling_params import _SAMPLING_EPS
from vllm.v1.worker.gpu.sample.output import SamplerOutput

from vllm_rbln.logger import init_logger
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.sample.fused_penalty import (
    FusedPenaltyPlan,
    apply_fused_penalty,
)
from vllm_rbln.v1.worker.sample.logprob import compute_topk_scores
from vllm_rbln.v1.worker.sample.rbln_sampler import RBLNSampler, _compile
from vllm_rbln.v1.worker.spec_decode.rejection_sampler import RejectionSampler

logger = init_logger(__name__)

PLACEHOLDER_TOKEN_ID = -1
GREEDY_TOP_K = 1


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
        # One plan covers the target rows, then the bonus rows.
        logits = torch.cat([target_logits, bonus_logits])
        logits = apply_fused_penalty(logits, cidx, lanes)
        num_targets = target_logits.shape[0]
        target_logits, bonus_logits = logits[:num_targets], logits[num_targets:]
    target_logits = target_logits / temperature.unsqueeze(-1)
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
            bonus_logits / bonus_temperature.unsqueeze(1), dim=-1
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
        probs = (logits / temperature.unsqueeze(-1)).softmax(dim=-1)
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


class RBLNRejectionSampler(RejectionSampler):
    def __init__(
        self,
        sampler: RBLNSampler,
        num_speculative_steps: int,
        max_num_reqs: int,
        synthetic_conditional_rates: np.ndarray | None = None,
        defers_read: bool = False,
    ) -> None:
        super().__init__(sampler, num_speculative_steps, synthetic_conditional_rates)
        self.sampler: RBLNSampler = sampler
        self.max_num_reqs = max_num_reqs
        # The graph's output is returned on the device, unread: its reader
        # counts each row's tokens up to the first placeholder.
        self.defers_read = defers_read
        self._graph = _compile(rbln_rejection_sample)
        self._windowed = _compile(rbln_rejection_sample_windowed)
        # The graph inputs in the logits' dtype, by the upload they came from.
        self._cast: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def __call__(self, logits: torch.Tensor, input_batch: InputBatch) -> SamplerOutput:
        sampler = self.sampler
        cu_num_logits = input_batch.cu_num_logits_np
        idx_mapping = input_batch.expanded_idx_mapping_np
        drafts = input_batch.draft_sampled_np
        assert cu_num_logits is not None and idx_mapping is not None
        assert drafts is not None
        num_reqs = input_batch.num_reqs
        slots = input_batch.idx_mapping_np
        num_drafts = np.diff(cu_num_logits) - 1
        is_bonus = np.zeros(len(idx_mapping), dtype=bool)
        is_bonus[cu_num_logits[1:] - 1] = True
        states = sampler.sampling_states
        is_random = states.temperature[slots] >= _SAMPLING_EPS
        if (
            sampler._eager
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or np.any(drafts[~is_bonus] < 0)
            or num_reqs > self.max_num_reqs
            or np.any(num_drafts > self.num_speculative_steps)
        ):
            return super().__call__(logits, input_batch)
        if any(int(s) in states.generators for s in slots[is_random]):
            logger.warning_once(
                "The RBLN sampling ops ignore per-request seeds; pass "
                "--no-rbln-use-custom-sampler for seeded sampling."
            )
        local_pos = input_batch.expanded_local_pos_np
        assert local_pos is not None
        req_of_row = np.repeat(np.arange(num_reqs), np.diff(cu_num_logits))
        pos = input_batch.num_computed_tokens_np[req_of_row] + local_pos

        num_nans = None
        if sampler.compute_nans:
            per_row = torch.isnan(logits).sum(dim=-1, dtype=torch.int32).cpu()
            num_nans = torch.from_numpy(
                np.add.reduceat(per_row.numpy(), cu_num_logits[:-1])
            )

        logprobs_dims = sampler.get_logprobs_dims(slots)
        raw_scores = (
            None if logprobs_dims is None else sampler.raw_logprob_scores(logits)
        )
        target_rows = np.flatnonzero(~is_bonus)
        bonus_token_ids = None
        plan = None
        if logprobs_dims is not None or np.any(states.min_p[slots][is_random] != 0.0):
            # Before the draft rows are processed in place.
            bonus_index = np.zeros(self.max_num_reqs, dtype=np.int64)
            bonus_index[:num_reqs] = cu_num_logits[1:] - 1
            bonus_logits = logits.index_select(
                0, self._upload("rejection_bonus_index", bonus_index)
            )
            sampled, _ = sampler.sample(bonus_logits, slots, pos[is_bonus])
            bonus_token_ids = sampled.to(torch.int32).view(-1, 1)
        else:
            plan = self._fused_plan(
                slots,
                input_batch.num_computed_tokens_np[:num_reqs],
                [drafts[lo : lo + n] for lo, n in zip(cu_num_logits[:-1], num_drafts)],
                num_drafts,
                logits.shape[-1],
                logits.device,
            )
        sampler._process(logits, idx_mapping, pos, fused=plan is not None)
        out = self._verify_on_graph(
            logits,
            target_rows,
            cu_num_logits,
            num_drafts,
            drafts,
            slots,
            plan,
            bonus_token_ids,
        )

        if self.defers_read and logprobs_dims is None:
            # Upstream's counts are device tensors read with the tokens; here
            # `AsyncOutput.num_sampled` counts them on the host.
            return SamplerOutput(
                sampled_token_ids=out[:num_reqs],
                logprobs_tensors=None,
                num_nans=num_nans,
                num_sampled=None,  # type: ignore[arg-type]
                num_rejected=None,  # type: ignore[arg-type]
            )
        sampled_np = out.cpu().numpy().astype(np.int64)[:num_reqs]
        num_sampled = (sampled_np != PLACEHOLDER_TOKEN_ID).sum(axis=1).astype(np.int32)
        sampled_np[sampled_np == PLACEHOLDER_TOKEN_ID] = 0
        logprobs_tensors = None
        if logprobs_dims is not None:
            assert raw_scores is not None
            num_logprobs, max_per_req_token_ids = logprobs_dims
            scores, logits_mode = raw_scores
            flat_sampled = np.zeros(len(idx_mapping), dtype=np.int64)
            for req, (lo, n) in enumerate(zip(cu_num_logits[:-1], num_sampled)):
                flat_sampled[lo : lo + n] = sampled_np[req, :n]
            logprobs_tensors = compute_topk_scores(
                scores,
                num_logprobs,
                torch.from_numpy(flat_sampled).to(logits.device),
                idx_mapping,
                sampler.logprob_token_ids_state,
                max_per_req_token_ids=max_per_req_token_ids,
                logits_mode=logits_mode,
            )._replace(cu_num_generated_tokens=cu_num_logits.tolist())
        return SamplerOutput(
            sampled_token_ids=torch.from_numpy(sampled_np).to(logits.device),
            logprobs_tensors=logprobs_tensors,
            num_nans=num_nans,
            num_sampled=torch.from_numpy(num_sampled),
            num_rejected=torch.from_numpy(
                (num_drafts + 1 - num_sampled).astype(np.int32)
            ),
            sampling_mask_tensors=None,
        )

    def verify_windows(
        self, logits: torch.Tensor, input_batch: InputBatch
    ) -> SamplerOutput | None:
        """Verify on the logits as the model wrote them, a window of
        num_speculative_steps + 1 rows a request with its drafts' rows first.
        Nothing here waits for the device, where `__call__` gathers the rows
        and stages the drafts behind the work in flight. None for a step the
        windowed graph does not express, which `__call__` takes."""
        sampler = self.sampler
        slots = input_batch.idx_mapping_np
        batch, k = self.max_num_reqs, self.num_speculative_steps
        states = sampler.sampling_states
        is_random = states.temperature[slots] >= _SAMPLING_EPS
        if (
            not self.defers_read
            or sampler._eager
            or sampler.return_sampling_mask
            or sampler.trace_replay_state is not None
            or sampler.compute_nans
            or self.synthetic_conditional_rates is not None
            or logits.shape[0] != batch * (k + 1)
            or np.any(input_batch.window_offsets_np)
            or np.any(sampler.uses_logits_processors[slots])
            or np.any(states.min_p[slots][is_random] != 0.0)
            or any(int(s) in states.generators for s in slots[is_random])
            or sampler.get_logprobs_dims(slots) is not None
        ):
            return None
        num_reqs = input_batch.num_reqs
        cu_num_logits = input_batch.cu_num_logits_np
        assert cu_num_logits is not None and input_batch.draft_sampled_np is not None
        drafts = np.full((batch, k), PLACEHOLDER_TOKEN_ID, dtype=np.int64)
        for req, (lo, hi) in enumerate(zip(cu_num_logits[:-1], cu_num_logits[1:])):
            drafts[req, : hi - lo - 1] = input_batch.draft_sampled_np[lo : hi - 1]
        args: list[torch.Tensor | None] = [
            torch.from_numpy(drafts).to(logits.device),
            logits,
        ]
        if is_random.any():
            vocab_size = logits.shape[-1]
            # A greedy row is a top-k of one; a padding window's draw is dropped.
            temperature = np.ones(batch, dtype=np.float32)
            temperature[:num_reqs] = np.where(is_random, states.temperature[slots], 1.0)
            top_k = np.full(batch, vocab_size, dtype=np.int32)
            top_k[:num_reqs] = np.where(is_random, states.top_k[slots], GREEDY_TOP_K)
            top_p = np.ones(batch, dtype=np.float32)
            top_p[:num_reqs] = states.top_p[slots]
            upload = self._upload
            args += [
                upload("windowed_temperature", temperature.repeat(k + 1), logits.dtype),
                upload("windowed_top_k", top_k.repeat(k + 1))
                if np.any(top_k < vocab_size)
                else None,
                upload("windowed_top_p", top_p.repeat(k + 1))
                if np.any(top_p < 1.0)
                else None,
            ]
        return SamplerOutput(
            sampled_token_ids=self._windowed(*args)[:num_reqs],
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=None,  # type: ignore[arg-type]
            num_rejected=None,  # type: ignore[arg-type]
        )

    def _fused_plan(
        self,
        slots: np.ndarray,
        pos: np.ndarray,
        drafts: list[np.ndarray],
        num_drafts: np.ndarray,
        vocab_size: int,
        device: torch.device,
    ) -> FusedPenaltyPlan | None:
        """As the RBLN sampler's: none under a thinking budget or a custom
        processor, which come after the penalties."""
        sampler = self.sampler
        if (
            sampler._fused is None
            or np.any(sampler.thinking_budget_state.use_thinking_budget[slots])
            or np.any(sampler.uses_custom_logits_processors[slots])
        ):
            return None
        padded = np.zeros(self.max_num_reqs, dtype=np.int64)
        padded[: len(num_drafts)] = num_drafts
        return sampler._fused.plan_with_drafts(
            slots,
            pos,
            [d.tolist() for d in drafts],
            padded.tolist(),
            self.num_speculative_steps,
            sampler.req_states,
            sampler._penalties,
            vocab_size,
            device,
        )

    def _verify_on_graph(
        self,
        logits: torch.Tensor,
        target_rows: np.ndarray,
        cu_num_logits: np.ndarray,
        num_drafts: np.ndarray,
        drafts: np.ndarray,
        slots: np.ndarray,
        plan: FusedPenaltyPlan | None,
        bonus_token_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        """[max_num_reqs, k + 1] tokens, `PLACEHOLDER_TOKEN_ID` past each
        request's last. The graph takes the targets packed then padded to
        max_num_reqs * k rows, and one bonus row a request unless
        `bonus_token_ids` brings the bonus tokens."""
        upload = self._upload
        batch, k = self.max_num_reqs, self.num_speculative_steps
        num_reqs, vocab_size = len(num_drafts), logits.shape[-1]
        num_targets = len(target_rows)

        target_index = np.zeros(batch * k, dtype=np.int64)
        target_index[:num_targets] = target_rows
        bonus_index = np.zeros(batch, dtype=np.int64)
        bonus_index[:num_reqs] = cu_num_logits[1:] - 1
        target_logits = logits.index_select(
            0, upload("rejection_target_index", target_index)
        )
        bonus_logits = (
            logits.index_select(0, upload("rejection_bonus_index", bonus_index))
            if bonus_token_ids is None
            else None
        )

        draft_token_ids = np.zeros(batch * k, dtype=np.int32)
        draft_token_ids[:num_targets] = drafts[target_rows]
        draft_per_batch = np.full((batch, k), PLACEHOLDER_TOKEN_ID, dtype=np.int32)
        for req, (lo, n) in enumerate(zip(cu_num_logits[:-1], num_drafts)):
            draft_per_batch[req, :n] = drafts[lo : lo + n]
        counts = np.zeros(batch, dtype=np.int32)
        counts[:num_reqs] = num_drafts
        cu_num_draft_tokens = np.cumsum(counts, dtype=np.int32)

        states = self.sampler.sampling_states
        temperature = states.temperature[slots]
        is_random = temperature >= _SAMPLING_EPS
        dtype = logits.dtype
        if not is_random.any():
            greedy_top_k = np.full(batch, GREEDY_TOP_K, dtype=np.int32)
            top_k = upload("rejection_greedy_top_k", greedy_top_k)
            top_p = None
            target_temperature = np.ones(batch * k, dtype=np.float32)
            bonus_temperature = None
        else:
            row_temperature = np.ones(batch, dtype=np.float32)
            row_temperature[:num_reqs] = np.where(is_random, temperature, 1.0)
            target_temperature = np.ones(batch * k, dtype=np.float32)
            target_temperature[:num_targets] = np.repeat(
                row_temperature[:num_reqs], num_drafts
            )
            bonus_temperature = (
                upload("rejection_bonus_temperature", row_temperature, dtype)
                if bonus_token_ids is None
                else None
            )
            top_k_np = np.full(batch, vocab_size, dtype=np.int32)
            top_k_np[:num_reqs] = states.top_k[slots]
            top_p_np = np.ones(batch, dtype=np.float32)
            top_p_np[:num_reqs] = states.top_p[slots]
            all_random = bool(is_random.all()) and num_reqs == batch
            if not all_random:
                # A greedy or padding row is a top-k of one.
                greedy = np.ones(batch, dtype=bool)
                greedy[:num_reqs] = ~is_random
                top_k_np[greedy] = GREEDY_TOP_K
            use_k = not all_random or bool(np.any(top_k_np < vocab_size))
            use_p = plan is not None or bool(np.any(top_p_np < 1.0))
            use_k = use_k or plan is not None
            top_k = upload("rejection_top_k", top_k_np) if use_k else None
            top_p = upload("rejection_top_p", top_p_np) if use_p else None
        return self._graph(
            upload("rejection_draft_token_ids", draft_token_ids),
            target_logits,
            upload("rejection_cu_num_draft_tokens", cu_num_draft_tokens),
            top_k,
            top_p,
            upload("rejection_temperature", target_temperature, dtype),
            upload("rejection_draft_per_batch", draft_per_batch),
            bonus_token_ids,
            upload("rejection_num_draft_tokens", counts),
            bonus_logits,
            bonus_temperature,
            self._synthetic_num_accepted(counts),
            *((plan.cidx, plan.lanes) if plan is not None else ()),
        )

    def _synthetic_num_accepted(self, counts: np.ndarray) -> torch.Tensor | None:
        """Per request, the drafts the synthetic method accepts: a run of
        draws under the conditional rates, cut at the first miss."""
        rates = self.synthetic_conditional_rates
        if rates is None:
            return None
        draws = np.random.random_sample((len(counts), len(rates))) < rates
        drawn = np.cumprod(draws, axis=1).sum(axis=1)
        num_accepted = np.minimum(drawn, counts).astype(np.int32)
        return self._upload("rejection_synthetic_num_accepted", num_accepted)

    def _upload(
        self, name: str, host: np.ndarray, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """The RBLN sampler's cached graph input, cast to `dtype` once a copy."""
        device = self.sampler._graph_input(name, host)
        if dtype is None or device.dtype == dtype:
            return device
        cached = self._cast.get(name)
        if cached is None or cached[0] is not device:
            cached = self._cast[name] = (device, device.to(dtype))
        return cached[1]

    def warm_up(self, vocab_size: int, dtype: torch.dtype) -> None:
        """Compile every graph a verification step can reach, largest first."""
        sampler = self.sampler
        device = sampler.device
        batch, k = self.max_num_reqs, self.num_speculative_steps
        target_logits = torch.zeros(batch * k, vocab_size, dtype=dtype, device=device)
        bonus_logits = torch.zeros(batch, vocab_size, dtype=dtype, device=device)
        draft_token_ids = torch.zeros(batch * k, dtype=torch.int32, device=device)
        draft_per_batch = torch.zeros(batch, k, dtype=torch.int32, device=device)
        counts = torch.full((batch,), k, dtype=torch.int32, device=device)
        cu_num_draft_tokens = torch.cumsum(counts, 0, dtype=torch.int32)
        temperature = torch.ones(batch * k, dtype=dtype, device=device)
        bonus_temperature = torch.ones(batch, dtype=dtype, device=device)
        top_k = torch.full((batch,), vocab_size, dtype=torch.int32, device=device)
        top_p = torch.ones(batch, dtype=torch.float32, device=device)
        greedy_top_k = torch.full(
            (batch,), GREEDY_TOP_K, dtype=torch.int32, device=device
        )

        bonus_token_ids = torch.zeros(batch, 1, dtype=torch.int32, device=device)
        # The synthetic method feeds one more input on every call.
        synthetic = (
            None
            if self.synthetic_conditional_rates is None
            else torch.zeros(batch, dtype=torch.int32, device=device)
        )

        def run(k_, p_, bonus_t, plan=None, sampled_bonus=False):
            self._graph(
                draft_token_ids,
                target_logits.clone(),
                cu_num_draft_tokens,
                k_,
                p_,
                temperature,
                draft_per_batch,
                bonus_token_ids if sampled_bonus else None,
                counts,
                None if sampled_bonus else bonus_logits.clone(),
                bonus_t,
                synthetic,
                *((plan.cidx, plan.lanes) if plan is not None else ()),
            )

        # Random bonus sampling needs the largest workspace: first.
        fused = sampler._fused
        if fused is not None:
            for chunks in reversed(fused.k_buckets(vocab_size)):
                plan = fused.identity_plan(batch * (k + 1), device, chunks)
                run(top_k, top_p, bonus_temperature, plan)
                run(greedy_top_k, None, None, plan)
        filters = ((None, None), (None, top_p), (top_k, None), (top_k, top_p))
        for k_, p_ in filters:
            run(k_, p_, bonus_temperature)
        run(greedy_top_k, None, None)
        # A bonus row sampled on the sampler: its graphs at this batch, and the
        # verification fed its tokens.
        sampler.warm_up(bonus_logits.clone())
        for k_, p_ in filters:
            run(k_, p_, None, sampled_bonus=True)
        if self.defers_read and self.synthetic_conditional_rates is None:
            rows = batch * (k + 1)
            logits = torch.zeros(rows, vocab_size, dtype=dtype, device=device)
            drafts = torch.zeros(batch, k, dtype=torch.int64).to(device)
            row_temperature = torch.ones(rows, dtype=dtype, device=device)
            row_k = torch.full((rows,), vocab_size, dtype=torch.int32, device=device)
            row_p = torch.ones(rows, dtype=torch.float32, device=device)
            self._windowed(drafts, logits)
            for k_, p_ in ((None, None), (None, row_p), (row_k, None), (row_k, row_p)):
                self._windowed(drafts, logits, row_temperature, k_, p_)
