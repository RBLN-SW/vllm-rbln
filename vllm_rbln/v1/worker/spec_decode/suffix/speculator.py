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
"""The suffix decoding speculator: upstream's `gpu/spec_decode/suffix/
speculator.py`, on the host token history in place of its Triton kernels. The
drafts are integer arithmetic, so they match upstream's token for token.

A row drafts what followed the longest earlier occurrence of its history's
suffix, in its own history or in a corpus of finished responses, whichever
matches longer (ties: its own). Every row returns `num_speculative_tokens`
drafts; a slot with nothing to draft holds the last sampled token.
"""

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger

from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.spec_decode.speculator import BaseSpeculator
from vllm_rbln.v1.worker.states import RequestState

logger = init_logger(__name__)

_HASH_MUL = np.uint64(0x9E3779B97F4A7C15)
# Corpus slots kept per hash bucket: the newest occurrence in each document
# residue class, packed as (document sequence number << 32 | corpus position).
_BUCKET_SLOTS = 8
# Prompt tokens stored ahead of each response (longest hash key length - 1).
_PROMPT_CONTEXT = 3


def _bucket(hv: np.ndarray, num_buckets: int) -> np.ndarray:
    return ((hv >> np.uint64(29)) ^ hv) & np.uint64(num_buckets - 1)


def _hashes(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[n] each: the hashes of the 2 and the 4 tokens before each position,
    newest first; a token before the start reads 0."""
    hv = np.zeros(tokens.size, dtype=np.uint64)
    padded = np.concatenate([np.zeros(4, dtype=np.uint64), tokens.astype(np.uint64)])
    key2 = hv
    for d in range(4):
        # padded[j + 3 - d] is token j - 1 - d.
        hv = (hv ^ padded[3 - d : 3 - d + tokens.size]) * _HASH_MUL
        if d == 1:
            key2 = hv
    return key2, hv


class SuffixSpeculator(BaseSpeculator):
    def __init__(self, vllm_config: VllmConfig, req_states: RequestState) -> None:
        spec = vllm_config.speculative_config
        assert spec is not None
        self.req_states = req_states
        self.num_speculative_steps = spec.num_speculative_tokens
        self.max_depth = spec.suffix_decoding_max_tree_depth
        # Packs (match length, position) so one max takes the longer match,
        # then the later position.
        self.lp1 = vllm_config.model_config.max_model_len + 1
        self.corpus_len = (
            spec.suffix_decoding_corpus_tokens
            if spec.suffix_decoding_max_cached_requests != 0
            else 0
        )
        if self.corpus_len > 0 and self.max_depth < 2:
            logger.warning(
                "suffix_decoding_max_tree_depth=%d is too short for "
                "cross-request matching (needs >= 2); drafting from each "
                "request's own history only.",
                self.max_depth,
            )
            self.corpus_len = 0
        self.num_buckets = 1 << (max(16, self.corpus_len // 4) - 1).bit_length()
        self.corpus = np.full(max(self.corpus_len, 1), -1, dtype=np.int32)
        # [4-token keys, 2-token keys] x buckets x slots
        self.table = np.full(
            (2, self.num_buckets if self.corpus_len else 1, _BUCKET_SLOTS),
            -1,
            dtype=np.int64,
        )
        self.corpus_head = 0
        self.doc_seq = 0
        self.num_docs = 0

    def on_requests_finished(self, finished_req_ids: Iterable[str]) -> None:
        """Append the finished responses to the corpus ring, in request id
        order, and index each position under the 2 and 4 tokens before it.
        A document that does not fit before the end wraps to offset 0; older
        documents are overwritten, and their stale index entries fail the
        verification at lookup."""
        if not self.corpus_len:
            return
        req_states = self.req_states
        slots = [
            req_states.req_id_to_index[req_id]
            for req_id in sorted(finished_req_ids)
            if req_id in req_states.req_id_to_index
        ]
        if not slots:
            return
        if self.num_docs + len(slots) >= 1 << 31:
            self.table.fill(-1)
            self.doc_seq = 0
            self.num_docs = 0
        self.num_docs += len(slots)
        cap = self.corpus_len
        for slot in slots:
            end = int(req_states.total_len.np[slot])
            start = max(int(req_states.prompt_len.np[slot]) - _PROMPT_CONTEXT, 0)
            # Keep the newest cap - 1 tokens of an over-long response.
            start = max(start, end - (cap - 1))
            n = max(end - start, 0)
            if self.corpus_head + n + 1 > cap:
                self.corpus_head = 0
            head = self.corpus_head
            doc = req_states.all_token_ids.np[slot, start : start + n]
            self.corpus[head : head + n] = doc
            self.corpus[head + n] = -1

            key2, key4 = _hashes(doc)
            pos = np.arange(n, dtype=np.int64)
            val = (self.doc_seq << 32) | (head + pos)
            column = self.doc_seq % _BUCKET_SLOTS
            for plane, key, min_pos in ((0, key4, 4), (1, key2, 2)):
                rows = pos >= min_pos
                buckets = _bucket(key[rows], self.num_buckets).astype(np.int64)
                np.maximum.at(self.table[plane, :, column], buckets, val[rows])
            self.corpus_head = head + n + 1
            self.doc_seq += 1

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        last_hidden_states: torch.Tensor | None,
        num_sampled: np.ndarray,
    ) -> np.ndarray:
        k = self.num_speculative_steps
        drafts = np.empty((input_batch.num_reqs, k), dtype=np.int32)
        for row, slot in enumerate(input_batch.idx_mapping_np):
            seq_len = int(self.req_states.total_len.np[slot])
            tokens = self.req_states.all_token_ids.np[slot, :seq_len]
            drafts[row] = tokens[seq_len - 1]
            if num_sampled[row] == 0:
                continue
            match_len, start = self._local_match(tokens)
            draft = tokens[start : start + k] if match_len else tokens[:0]
            if self.corpus_len:
                corpus_len, corpus_draft = self._corpus_draft(tokens)
                if corpus_len > match_len:
                    draft = corpus_draft
            drafts[row, : draft.size] = draft
        return drafts

    def _local_match(self, tokens: np.ndarray) -> tuple[int, int]:
        """(match length, end) of the best earlier occurrence of the suffix in
        the request's own history, as `_suffix_local_scan_kernel`: the longest
        match, then the latest end; (0, 0) when no token matches."""
        seq_len = tokens.size
        ends = np.arange(1, seq_len)
        active = np.ones(ends.size, dtype=bool)
        match_len = np.zeros(ends.size, dtype=np.int64)
        for t in range(min(self.max_depth, seq_len)):
            src = ends - 1 - t
            active &= src >= 0
            active &= tokens[np.maximum(src, 0)] == tokens[seq_len - 1 - t]
            if not active.any():
                break
            match_len += active
        score = np.where(match_len > 0, match_len * self.lp1 + ends, 0)
        best = int(score.max(initial=0))
        return best // self.lp1, best % self.lp1

    def _corpus_draft(self, tokens: np.ndarray) -> tuple[int, np.ndarray]:
        """(match length, draft) from the corpus, as `_corpus_draft`: the
        candidates are the slots of the suffix's 4-token and 2-token buckets,
        each verified and extended backwards; for each distinct match length L,
        the candidates matching at least L tokens vote token by token (ties:
        the newest), and the chain with the highest vote sum over its starting
        candidates wins (ties: the longer L)."""
        k, corpus, cap = self.num_speculative_steps, self.corpus, self.corpus_len
        seq_len = tokens.size
        depth = np.arange(self.max_depth)
        tail_pos = seq_len - 1 - depth
        tail = np.where(tail_pos >= 0, tokens[np.maximum(tail_pos, 0)], -2)
        key2, key4 = _hashes(np.append(tokens[-4:], 0))
        vals = np.concatenate(
            [
                self.table[0, int(_bucket(key4[-1:], self.num_buckets)[0])],
                self.table[1, int(_bucket(key2[-1:], self.num_buckets)[0])],
            ]
        )
        key_len = np.repeat([4, 2], _BUCKET_SLOTS)
        cpos = vals & 0xFFFFFFFF
        valid = vals >= 0

        src_pos = cpos[:, None] - 1 - depth[None, :]
        src = np.where(
            valid[:, None] & (src_pos >= 0), corpus[np.clip(src_pos, 0, cap - 1)], -1
        )
        c_len = np.cumprod(src == tail[None, :], axis=1).sum(axis=1)
        nxt = np.where(valid & (cpos < cap), corpus[np.minimum(cpos, cap - 1)], -1)
        ok = valid & (nxt >= 0) & (c_len >= key_len) & (seq_len >= key_len)
        # Both buckets often hold the same position; count it once.
        earlier = np.tri(ok.size, k=-1, dtype=bool).T
        ok &= ~((cpos[:, None] == cpos[None, :]) & ok[:, None] & earlier).any(axis=0)

        # Continuations, cut at the first document separator.
        cont_pos = cpos[:, None] + np.arange(k)[None, :]
        cont = np.where(
            ok[:, None] & (cont_pos < cap), corpus[np.minimum(cont_pos, cap - 1)], -1
        ).astype(np.int64)
        cont = np.where(np.cumsum(cont < 0, axis=1) == 0, cont, -1)

        # Candidates sharing a match length draft identical chains.
        first = ok & ~((c_len[:, None] == c_len[None, :]) & ok[:, None] & earlier).any(
            axis=0
        )
        best = (-1, 1, 0, np.empty(0, dtype=np.int64))  # num, den, length, chain
        for i in np.flatnonzero(first):
            length = int(c_len[i])
            alive = ok & (c_len >= length)
            den = max(int(alive.sum()), 1)
            num = 0
            chain: list[int] = []
            for d in range(k):
                col = cont[:, d]
                has = alive & (col >= 0)
                cnt = np.where(has, ((col[:, None] == col[None, :]) & has).sum(1), 0)
                cmax = int(cnt.max())
                if cmax == 0:
                    break
                newest = vals[has & (cnt == cmax)].max()
                next_tok = int(col[has & (vals == newest)][0])
                num += cmax
                chain.append(next_tok)
                alive &= has & (col == next_tok)
            lhs, rhs = num * best[1], best[0] * den
            if lhs > rhs or (lhs == rhs and best[2] < length):
                best = (num, den, length, np.array(chain, dtype=np.int64))
        return best[2], best[3]
