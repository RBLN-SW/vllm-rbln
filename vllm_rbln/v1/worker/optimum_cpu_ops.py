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

"""Fallbacks for CPU ops omitted from vLLM's +empty build."""

import numpy as np
import torch


def prepare_prefill_inputs(
    input_ids: torch.Tensor,
    next_prefill_token: torch.Tensor,
    request_tokens: torch.Tensor,
    num_computed: int,
    seq_len: int,
    prefill_len: int,
) -> None:
    assert seq_len <= prefill_len
    input_ids.copy_(request_tokens[num_computed:seq_len])
    if seq_len < prefill_len:
        next_prefill_token.copy_(request_tokens[seq_len])
    else:
        next_prefill_token.zero_()


def prepare_pos_seq_lens(
    num_computed_tokens: np.ndarray,
    num_scheduled_tokens: np.ndarray,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    seq_lens_np = seq_lens.numpy()
    np.add(num_computed_tokens, num_scheduled_tokens, out=seq_lens_np)
    if len(num_computed_tokens) == 1:
        torch.arange(int(num_computed_tokens[0]), int(seq_lens_np[0]), out=positions)
    else:
        # Batched decode schedules one token per request.
        positions.numpy()[:] = num_computed_tokens


def prepare_decode_inputs(
    input_ids: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
) -> None:
    input_ids.copy_(last_sampled_tokens[idx_mapping, 0])


def get_logits_indices(query_start_loc: torch.Tensor) -> torch.Tensor:
    return query_start_loc[1:].to(torch.int64) - 1


def apply_logit_bias(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    positions: np.ndarray,
    num_allowed_token_ids: np.ndarray,
    allowed_token_ids: torch.Tensor,
    num_logit_bias: np.ndarray,
    logit_bias_token_ids: torch.Tensor,
    logit_bias: torch.Tensor,
    min_lens: np.ndarray,
    num_stop_token_ids: np.ndarray,
    restore_when_all_masked: np.ndarray,
    stop_token_ids: torch.Tensor,
) -> None:
    for row, req_idx in enumerate(expanded_idx_mapping.tolist()):
        if req_idx >= 0:
            num_allowed = num_allowed_token_ids[req_idx]
            if num_allowed:
                token_ids = allowed_token_ids[req_idx, :num_allowed].long()
                allowed_logits = logits[row, token_ids]
                logits[row].fill_(-torch.inf)
                logits[row, token_ids] = allowed_logits
            count = num_logit_bias[req_idx]
            token_ids = logit_bias_token_ids[req_idx, :count].long()
            logits[row, token_ids] += logit_bias[req_idx, :count]
            num_stop = num_stop_token_ids[req_idx]
            if num_stop and positions[row] + 1 < min_lens[req_idx]:
                token_ids = stop_token_ids[req_idx, :num_stop].long()
                stop_logits = (
                    logits[row, token_ids] if restore_when_all_masked[req_idx] else None
                )
                logits[row, token_ids] = -torch.inf
                if stop_logits is not None and torch.all(logits[row] == -torch.inf):
                    logits[row, token_ids] = stop_logits.masked_fill(
                        ~stop_logits.isfinite(), -torch.inf
                    )


def _murmur3_mix(hash_value: np.ndarray, key: np.ndarray) -> np.ndarray:
    key = key * np.uint32(0xCC9E2D51)
    key = ((key << 15) | (key >> 17)) * np.uint32(0x1B873593)
    hash_value = hash_value ^ key
    hash_value = (hash_value << 13) | (hash_value >> 19)
    return hash_value * np.uint32(5) + np.uint32(0xE6546B64)


def _murmur3_hash32(
    token_ids: np.ndarray, seed: int, position: int, domain: int = 0
) -> np.ndarray:
    hash_value = np.array([domain], dtype=np.uint32)
    for key in (seed, seed >> 32, position):
        hash_value = _murmur3_mix(
            hash_value, np.array([key & 0xFFFFFFFF], dtype=np.uint32)
        )
    hash_value = _murmur3_mix(hash_value, token_ids) ^ np.uint32(16)
    hash_value ^= hash_value >> 16
    hash_value *= np.uint32(0x85EBCA6B)
    hash_value ^= hash_value >> 13
    hash_value *= np.uint32(0xC2B2AE35)
    return hash_value ^ (hash_value >> 16)


def gumbel_sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Sample prescaled CPU logits using upstream's Murmur3 noise stream."""
    sampled_tokens = logits.argmax(dim=-1)
    logits_np = logits.numpy()
    sampled_tokens_np = sampled_tokens.numpy()
    temperatures = temperature.numpy()
    seeds = seed.numpy()
    token_ids = np.arange(logits.shape[1], dtype=np.uint32)
    for row, (req_idx, position) in enumerate(
        zip(expanded_idx_mapping.tolist(), pos.tolist(), strict=True)
    ):
        if req_idx < 0 or temperatures[req_idx] == 0.0:
            continue

        req_seed = int(seeds[req_idx])
        random = _murmur3_hash32(token_ids, req_seed, position)
        if use_fp64:
            high = _murmur3_hash32(token_ids, req_seed, position, domain=0x9E3779B9)
            random53 = ((high.astype(np.uint64) << 32) | random) >> 11
            uniform = (random53.astype(np.float64) + 0.5) * 2.0**-53
            np.minimum(uniform, 1.0 - 2.0**-53, out=uniform)
            noise = -np.log(-np.log(uniform))
        else:
            high = (random >> 16).astype(np.float32)
            low = (random & 0xFFFF).astype(np.float32)
            uniform = high * 2.0**-16 + (low + 0.5) * 2.0**-32
            np.minimum(uniform, np.float32(1.0 - 2.0**-24), out=uniform)
            noise = -np.log(-np.log1p(-uniform))
        scores = logits_np[row] + noise
        np.fmax(scores, -np.inf, out=scores)
        sampled_tokens_np[row] = scores.argmax()
    return sampled_tokens


def post_update(
    idx_mapping: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    output_bin_counts: torch.Tensor | None,
    sampled_tokens: torch.Tensor,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    query_start_loc: torch.Tensor | None,
    all_token_ids: torch.Tensor,
    total_len: torch.Tensor,
) -> None:
    """Apply upstream post_update_cpu semantics without the native CPU op."""
    num_computed_tokens_np = num_computed_tokens.numpy()
    last_sampled_tokens_np = last_sampled_tokens.numpy()
    all_token_ids_np = all_token_ids.numpy()
    total_len_np = total_len.numpy()
    sampled_tokens_np = sampled_tokens.numpy()
    output_bin_counts_np = (
        output_bin_counts.numpy() if output_bin_counts is not None else None
    )
    query_lens = np.diff(query_start_loc.numpy()) if query_start_loc is not None else 0
    computed_deltas = query_lens - num_rejected.numpy()

    for row, (req_idx, count) in enumerate(
        zip(idx_mapping.tolist(), num_sampled.tolist(), strict=True)
    ):
        if req_idx < 0:
            continue
        if count > 0:
            start = total_len_np[req_idx]
            tokens = sampled_tokens_np[row, :count]
            last_sampled_tokens_np[req_idx] = tokens[-1]
            total_len_np[req_idx] = start + count
            all_token_ids_np[req_idx, start : start + count] = tokens
            if output_bin_counts_np is not None:
                np.add.at(output_bin_counts_np[req_idx], tokens, 1)
        num_computed_tokens_np[req_idx] += computed_deltas[row]
