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

"""Nemotron-3.5-Transcribe's audio tower as one compiled window.

Upstream runs the tower eagerly, one window of `window_frames` encoder frames
after another, packing each window's valid frames for variable-length
attention. Here one compiled run is one window at fixed shapes; the speaker
cache, FIFO and cache predictions leave each run as outputs the manager feeds
to the clip's next run.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn
from vllm.model_executor.models.nemotron3_5_transcribe_audio import (
    Nemotron3_5TranscribeAudioTower,
    SortformerModules,
    SortformerSpeakerEncoder,
    TransformerBlock,
    TransformerEncoder,
    downsample_preds,
)

# A silence frame's score, upstream's.
_SIL_SCORE = float("inf")


def window_layout(tower: Nemotron3_5TranscribeAudioTower) -> tuple[int, ...]:
    """Left context, window, right context, speaker cache and FIFO lengths, in
    encoder frames."""
    encoder = tower.encoder
    factor = encoder.subsampling_factor
    modules = encoder.diarization_model.sortformer_modules
    return (
        encoder.left_ctx_feat_len // factor,
        encoder.window_feat_len // factor,
        encoder.right_ctx_feat_len // factor,
        modules.spkcache_len,
        modules.fifo_len,
    )


class _RBLNTransformerBlock(nn.Module):
    """Upstream's TransformerBlock over one window, its padding hidden by a key
    bias: upstream packs the valid frames of a batch for variable-length
    attention, which takes shapes that change every window."""

    def __init__(self, block: TransformerBlock):
        super().__init__()
        self.block = block

    @torch.compiler.nested_compile_region
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        block = self.block
        attn = block.attn
        num_frames = x.shape[0]
        qkv = attn.w_qkv(block.norm1(x)).view(
            num_frames, 3, attn.n_heads, attn.head_dim
        )
        q, k, v = qkv.unbind(1)
        if attn.qk_norm:
            q = attn.q_norm(q).to(v.dtype)
            k = attn.k_norm(k).to(v.dtype)
        q = attn.rope.apply(q, cos, sin).transpose(0, 1)
        k = attn.rope.apply(k, cos, sin).transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * attn.attn.scale + key_bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v.transpose(0, 1))
        x = x + attn.out_proj(out.transpose(0, 1).reshape(num_frames, attn.d_model))
        return x + block.ffn.net(block.norm2(x))


class _RBLNTransformerEncoder(nn.Module):
    """Upstream's TransformerEncoder over one window, after its pre-encode: the
    padding stays in place, hidden by a key bias, rather than packed out."""

    def __init__(self, encoder: TransformerEncoder):
        super().__init__()
        self.encoder = encoder
        self.layers = nn.ModuleList(
            _RBLNTransformerBlock(layer) for layer in encoder.layers
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: [frames, d_model] pre-encoded frames
            cos, sin: [frames, rot_dim] rotary rows
            key_valid: [1, 1, frames] 1.0 for a valid frame, 0.0 for padding

        Returns:
            [frames, d_model] states, where upstream's are (B, d_model, T').
        """
        encoder = self.encoder
        if encoder.xscale:
            x = x * encoder.xscale
        x = encoder.embed_norm(x)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        key_bias = (1.0 - key_valid) * torch.finfo(x.dtype).min
        for layer in self.layers:
            x = layer(x, cos, sin, key_bias)
        return encoder.final_norm(x)


# TODO(rebel_compiler#16562): update, _compress_spkcache, _boost_topk_scores
# and the table, spread and index buffers they read become one
# rbln_custom_ops.sortformer_cache_update call once the compiler keeps an op
# that only updates its inputs in place.
class _RBLNSortformerModules(nn.Module):
    """Upstream's SortformerModules for one clip at fixed shapes: every frame's
    place, score and pick is computed for all frames, and the new state is
    gathered by one-hot matmuls.

    Scores are the exponent of upstream's, so the speaker product is a
    product, not a log. A table row index stays below 1024, which dlf16
    holds exactly; the flat picks over all speakers reach n_spk * table_rows
    and are ranked and reduced to rows as integers.
    """

    def __init__(self, modules: SortformerModules, window: int):
        super().__init__()
        self.encoder_proj = modules.encoder_proj
        self.subpixel_upsample = modules.subpixel_upsample
        self.first_hidden_to_hidden = modules.first_hidden_to_hidden
        self.single_hidden_to_spks = modules.single_hidden_to_spks
        self.learnable_sil_emb = modules.learnable_sil_emb
        self.upsample_factor = modules.upsample_factor
        spkcache_len, fifo_len = modules.spkcache_len, modules.fifo_len
        n_spk, sil_frames = modules.n_spk, modules.sil_frames_per_spk
        # Upstream's concatenated cache, FIFO and core.
        num_frames = spkcache_len + fifo_len + window
        # The table the new state is gathered from: those frames, each
        # speaker's silence, zeros, then the disabled picks' silence.
        # A multiple of 64 rows keeps the [n_spk, 1] broadcasts on the device.
        table_rows = -(-(num_frames + sil_frames + 1 + spkcache_len) // 64) * 64
        assert table_rows <= 1024, table_rows
        # The speaker product halves the speakers until one is left.
        assert n_spk & (n_spk - 1) == 0, n_spk
        self.spkcache_len, self.fifo_len, self.n_spk = spkcache_len, fifo_len, n_spk
        self.sil_frames_per_spk = sil_frames
        self.num_frames, self.table_rows = num_frames, table_rows
        self.zero_row = num_frames + sil_frames
        self.pred_score_threshold = float(modules.pred_score_threshold)
        latest = modules.scores_boost_latest
        self.latest_scale = math.exp(latest) if latest > 0 else 1.0
        per_spk = spkcache_len // n_spk - sil_frames
        self.strong_boost, self.weak_boost, self.min_pos_scores = (
            math.floor(per_spk * rate)
            for rate in (
                modules.strong_boost_rate,
                modules.weak_boost_rate,
                modules.min_pos_scores_rate,
            )
        )

        # Each table row's place within its region, and the region it is in.
        place_in_region = torch.zeros(table_rows)
        regions = torch.zeros(3, table_rows)
        bounds = (
            (0, spkcache_len),
            (spkcache_len, fifo_len),
            (spkcache_len + fifo_len, window),
        )
        for i, (start, size) in enumerate(bounds):
            place_in_region[start : start + size] = torch.arange(size)
            regions[i, start : start + size] = 1
        self.register_buffer("place_in_region", place_in_region[None], persistent=False)
        in_cache, in_fifo, in_core = regions

        # Each length the update reads, spread over the rows it meets by one
        # matmul, lengths [1, 5] @ spread: a [1, 1] broadcast runs on the host.
        cache_len, fifo_frames, compressed, core_len, pop_len = range(5)
        segments = [
            (
                "place_offset",
                table_rows,
                {cache_len: in_fifo + in_core, fifo_frames: in_core},
            ),
            (
                "region_len",
                table_rows,
                {cache_len: in_cache, fifo_frames: in_fifo, core_len: in_core},
            ),
            ("cache_end", table_rows, {cache_len: 1.0, pop_len: 1.0}),
            ("use_cache_preds", table_rows, {compressed: in_cache}),
            ("cache_len", spkcache_len, {cache_len: 1.0}),
            ("fifo_frames", spkcache_len, {fifo_frames: 1.0}),
            ("cache_end_slots", spkcache_len, {cache_len: 1.0, pop_len: 1.0}),
            ("compressed", spkcache_len, {compressed: 1.0}),
            ("pop_len", fifo_len, {pop_len: 1.0}),
            ("fifo_frames_fifo", fifo_len, {fifo_frames: 1.0}),
            ("fifo_core_end", fifo_len, {fifo_frames: 1.0, core_len: 1.0}),
        ]
        spread = torch.zeros(5, sum(n for _, n, _ in segments))
        self.segments = []
        at = 0
        for name, n, terms in segments:
            for length, value in terms.items():
                spread[length, at : at + n] = value
            self.segments.append((name, at, n))
            at += n
        self.register_buffer("spread", spread, persistent=False)

        # The silence frames, and the disabled picks' rows in the last speaker
        # lifted from -1 to 0, above every frame upstream scores -inf.
        tail = torch.zeros(n_spk, table_rows)
        tail[:, num_frames : num_frames + sil_frames] = _SIL_SCORE
        tail[n_spk - 1, table_rows - spkcache_len :] = 1.0
        self.register_buffer("tail", tail, persistent=False)
        self.register_buffer(
            "cache_slots",
            torch.arange(spkcache_len, dtype=torch.float32)[None],
            persistent=False,
        )
        self.register_buffer(
            "fifo_slots",
            torch.arange(fifo_len, dtype=torch.float32)[None],
            persistent=False,
        )
        self.register_buffer(
            "table_index",
            torch.arange(table_rows, dtype=torch.float32)[:, None],
            persistent=False,
        )
        self.register_buffer(
            "rank_slots",
            torch.arange(spkcache_len, dtype=torch.float32)[:, None],
            persistent=False,
        )

    def speaker_probs(self, hidden: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Upstream's speaker_probs over one window, `valid` a [1, frames] row
        in place of its lengths. A padding frame's upsampled rows are not
        masked: `step` masks the pooled frames, each the mean of its own rows.
        """
        # A column broadcast along lanes runs on the host; a row's does not.
        hidden = hidden * valid.expand(hidden.shape[-1], -1).T
        upsampled = self.subpixel_upsample(hidden.T.unsqueeze(0))[0].T
        upsampled = upsampled.reshape(-1, hidden.shape[-1])
        logits = self.single_hidden_to_spks(
            F.relu(self.first_hidden_to_hidden(F.relu(upsampled)))
        )
        return torch.sigmoid(logits)

    def update(
        self,
        chunk: torch.Tensor,
        preds: torch.Tensor,
        spkcache: torch.Tensor,
        fifo: torch.Tensor,
        spkcache_preds: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            chunk: [window, D] the window's core frames after the pre-encode
            preds: [S + F + window, K] the speaker probabilities of the cache,
                the FIFO and the core, each region at full length
            spkcache, fifo, spkcache_preds: the clip's state, valid frames
                first; spkcache_preds [S, K]
            lengths: [5] float32, as `cache_lengths` of the window encoder

        Returns:
            The new spkcache, fifo and spkcache_preds, zeros past their frames.
        """
        spkcache_len, fifo_len = self.spkcache_len, self.fifo_len
        rows = lengths.reshape(1, 5) @ self.spread
        spread = {name: rows[:, at : at + n] for name, at, n in self.segments}
        slots = self.cache_slots

        # The cache rows: the kept rows when the cache overflows, else the
        # cache grown by the FIFO's pop, the FIFO's frames then the core's.
        cache_len, fifo_frames = spread["cache_len"], spread["fifo_frames"]
        cache_end = spread["cache_end_slots"]
        popped = torch.clamp(slots - cache_len, min=0.0)
        popped_row = (
            popped
            + spkcache_len
            + (popped >= fifo_frames).float() * (fifo_len - fifo_frames)
        )
        popped_row = torch.where(slots < cache_end, popped_row, float(self.zero_row))
        grown = torch.where(slots < cache_len, slots, popped_row)
        kept = self._compress_spkcache(preds, spkcache_preds, spread)
        cache_rows = torch.where(cache_end > spkcache_len, kept, grown)
        # A row kept from the compressed cache takes its old predictions.
        from_cache_preds = (cache_rows < spkcache_len).float() * spread["compressed"]

        # The FIFO rows: what is left after the pop, FIFO frames then core's.
        fifo_place = self.fifo_slots + spread["pop_len"]
        fifo_frames = spread["fifo_frames_fifo"]
        fifo_rows = (
            fifo_place
            + spkcache_len
            + (fifo_place >= fifo_frames).float() * (fifo_len - fifo_frames)
        )
        fifo_rows = torch.where(
            fifo_place < spread["fifo_core_end"], fifo_rows, float(self.zero_row)
        )

        dim = chunk.shape[1]
        sil_row = self.learnable_sil_emb.reshape(1, dim).to(spkcache.dtype)
        table = torch.cat(
            [
                spkcache,
                fifo,
                chunk,
                sil_row.expand(self.sil_frames_per_spk, dim),
                spkcache.new_zeros(self.table_rows - spkcache_len - self.zero_row, dim),
                sil_row.expand(spkcache_len, dim),
            ]
        )
        select = (self.table_index == cache_rows).to(table.dtype)
        new_spkcache = select.T @ table
        preds_table = F.pad(preds, (0, 0, 0, self.table_rows - self.num_frames))
        keep = from_cache_preds.to(table.dtype)
        new_preds = (select * (1 - keep)).T @ preds_table
        new_preds = new_preds + (select[:spkcache_len] * keep).T @ spkcache_preds
        new_fifo = (self.table_index == fifo_rows).to(table.dtype).T @ table
        return (
            new_spkcache[:spkcache_len],
            new_fifo[:fifo_len],
            new_preds[:spkcache_len],
        )

    def _compress_spkcache(
        self,
        preds: torch.Tensor,
        spkcache_preds: torch.Tensor,
        spread: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """The rows of `update`'s table upstream's _compress_spkcache keeps, in
        its order, as a [1, S] row: `update` gathers them, so
        the overflowing and the growing cache share one gather."""
        spkcache_len, n_spk = self.spkcache_len, self.n_spk
        table_rows = self.table_rows
        # A frame's place in upstream's concatenated cache, and its validity.
        place = self.place_in_region + spread["place_offset"]
        valid = (self.place_in_region < spread["region_len"]).float()
        valid = valid * (place < spread["cache_end"]).float()
        late = place >= spkcache_len
        use_cache_preds = spread["use_cache_preds"] > 0

        # exp of upstream's score: 2 q1_k prod_{j != k} q0_j, for speech only.
        preds_t = F.pad(preds.T, (0, table_rows - self.num_frames))
        cache_preds_t = F.pad(spkcache_preds.T, (0, table_rows - spkcache_len))
        p = torch.where(use_cache_preds, cache_preds_t, preds_t).float()
        q1 = torch.clamp(p, min=self.pred_score_threshold)
        q0 = torch.clamp(1.0 - p, min=self.pred_score_threshold)
        prod = q0
        while prod.shape[0] > 1:
            half = prod.shape[0] // 2
            prod = prod[:half] * prod[half:]
        scores = 2.0 * q1 * (prod / q0) * (p > 0.5).float()
        above = (scores > 1.0).float()
        enough = (above * valid).sum(1, keepdim=True) >= self.min_pos_scores
        scores = scores * (1.0 - (1.0 - above) * enough.float())
        scores = torch.where(late, scores * self.latest_scale, scores)
        scores = scores * valid
        scores = self._boost_topk_scores(scores, self.strong_boost, scale_factor=2)
        scores = self._boost_topk_scores(scores, self.weak_boost, scale_factor=1)
        scores = scores - (scores <= 0).float() + self.tail

        # Upstream's top S of the flat scores, then sorted, by a rank one-hot.
        picks = torch.topk(
            scores.reshape(1, n_spk * table_rows), spkcache_len, dim=1, sorted=False
        ).indices
        across = picks.expand(spkcache_len, spkcache_len)
        rank = (across > across.T).float().sum(0, keepdim=True)
        order = (self.rank_slots == rank).float()
        # An int32 to float cast runs on the host; an int16 one does not.
        return torch.remainder(picks, table_rows).to(torch.int16).float() @ order.T

    @staticmethod
    def _boost_topk_scores(
        scores: torch.Tensor, n_boost_per_spk: int, scale_factor: int
    ) -> torch.Tensor:
        """Upstream's _boost_topk_scores on the exponent of its scores: each
        speaker's top `n_boost_per_spk` frames times 2**scale_factor."""
        picks = torch.topk(scores, n_boost_per_spk, dim=1, sorted=False).indices
        frames = torch.arange(scores.shape[1], dtype=torch.int32, device=scores.device)
        hits = frames.view(1, 1, -1) == picks.to(torch.int32).unsqueeze(-1)
        boosted = hits.to(scores.dtype).amax(dim=1)
        return scores * (1.0 + (2.0**scale_factor - 1.0) * boosted)


class _RBLNSortformerSpeakerEncoder(nn.Module):
    """Upstream's SortformerSpeakerEncoder over one window."""

    def __init__(self, speaker: SortformerSpeakerEncoder, left: int, window: int):
        super().__init__()
        self.pre_encode = speaker.encoder.pre_encode
        self.encoder = _RBLNTransformerEncoder(speaker.encoder)
        self.sortformer_modules = _RBLNSortformerModules(
            speaker.sortformer_modules, window
        )
        self.n_spk = speaker.n_spk
        self.left, self.window = left, window

    def step(
        self,
        features: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        valid: torch.Tensor,
        lengths: torch.Tensor,
        spkcache: torch.Tensor,
        fifo: torch.Tensor,
        spkcache_preds: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        """Upstream's step, its state the three tensors and `lengths`.

        Args:
            features: [left + window + right, factor * n_mels] stacked mel
            cos, sin: [S + F + left + window + right, rot_dim] rotary rows
            valid: [1, frames] the speaker sequence's frames
            lengths, spkcache, fifo, spkcache_preds: as `update` takes them

        Returns:
            The new state, and the core frames' speaker probabilities
            [1, window, K].
        """
        modules = self.sortformer_modules
        left, window = self.left, self.window
        context = modules.spkcache_len + modules.fifo_len
        chunk_embs = self.pre_encode.proj(features)
        embs = torch.cat([spkcache, fifo, chunk_embs])
        states = self.encoder(embs, cos, sin, valid.unsqueeze(0))
        hidden = modules.encoder_proj(states)
        high_res_preds = modules.speaker_probs(hidden, valid)
        preds = downsample_preds(high_res_preds.unsqueeze(0), modules.upsample_factor)
        preds = preds * valid.expand(self.n_spk, -1).T
        core = slice(context + left, context + left + window)
        state = modules.update(
            chunk_embs[left : left + window],
            torch.cat([preds[0, :context], preds[0, core]]),
            spkcache,
            fifo,
            spkcache_preds,
            lengths,
        )
        return state, preds[:, core]


class RBLNAudioWindowEncoder(nn.Module):
    """One window of upstream's ParallelExpertEncoder.forward, then the tower's
    projection, on the window's core frames.

    The ASR encoder takes `[left | core | right]` and the speaker encoder
    `[spkcache | fifo | left | core | right]`, each region at full length with
    its valid frames first (the left context's last). A cache or FIFO left
    partly full would put missing frames between valid ones, which the speaker
    head's convolution reads as neighbours, so layouts that leave them so after
    the first window are refused at startup. An empty cache and FIFO and the
    last window's short core leave frames missing only at an end: they are
    masked out of attention and zeroed before the convolution, as upstream pads,
    and the rotary rows number the valid frames alone.
    """

    def __init__(self, tower: Nemotron3_5TranscribeAudioTower):
        super().__init__()
        self.encoder = tower.encoder
        self.proj = tower.proj
        self.left, self.window, *_ = window_layout(tower)
        self.asr_encoder = _RBLNTransformerEncoder(self.encoder.asr_encoder)
        self.diarization_model = _RBLNSortformerSpeakerEncoder(
            self.encoder.diarization_model, self.left, self.window
        )

    def forward(
        self,
        asr_core: torch.Tensor,
        asr_context: torch.Tensor,
        speaker_core: torch.Tensor,
        speaker_context: torch.Tensor,
        asr_cos: torch.Tensor,
        asr_sin: torch.Tensor,
        asr_valid: torch.Tensor,
        speaker_cos: torch.Tensor,
        speaker_sin: torch.Tensor,
        speaker_valid: torch.Tensor,
        cache_lengths: torch.Tensor,
        spkcache: torch.Tensor,
        fifo: torch.Tensor,
        spkcache_preds: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            asr_core, speaker_core: [window, factor * n_mels] the core frames'
                stacked mel features, normalized for the ASR encoder
            asr_context, speaker_context: [left + right, factor * n_mels] the
                left context, right-aligned, then the right context
            asr_cos, asr_sin: [left + window + right, rot_dim] rotary rows
            asr_valid: [1, 1, left + window + right] the window's frames, 1.0
                for a valid frame and 0.0 for padding
            speaker_cos, speaker_sin, speaker_valid: the same over the
                speaker sequence, `speaker_valid` as a [1, frames] row
            cache_lengths: [5] float32, the clip's valid speaker-cache and
                FIFO frames, whether the cache has been compressed, the
                window's core frames and the frames its FIFO pops into the
                cache
            spkcache, fifo, spkcache_preds: the clip's speaker state

        Returns:
            The core frames' embeddings, then the speaker state after the window.
        """
        left, window = self.left, self.window
        # Upstream's FeatureStacking reshape runs on the host; its projection here.
        x = torch.cat([asr_context[:left], asr_core, asr_context[left:]])
        encoded = self.asr_encoder(
            self.encoder.asr_encoder.pre_encode.proj(x), asr_cos, asr_sin, asr_valid
        )
        asr_encoded = encoded[left : left + window]

        state, window_preds = self.diarization_model.step(
            torch.cat([speaker_context[:left], speaker_core, speaker_context[left:]]),
            speaker_cos,
            speaker_sin,
            speaker_valid,
            cache_lengths,
            spkcache,
            fifo,
            spkcache_preds,
        )
        fused = self.encoder._fuse(asr_encoded.T.unsqueeze(0), window_preds)
        embeddings = self.proj(fused.transpose(1, 2))[0]
        return embeddings, *state
