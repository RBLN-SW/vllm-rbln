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
    TransformerBlock,
    TransformerEncoder,
    downsample_preds,
)

# The radix top-k takes k a multiple of 64 along rows of a multiple of 64.
_LANES = 64
# A dummy pick that outranks every score, and a silence frame's score.
_BIG = 1.0e6
_SIL_SCORE = 1000.0


def round_lanes(n: int) -> int:
    return -(-n // _LANES) * _LANES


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


class _RBLNSortformerModules(nn.Module):
    """Upstream's SortformerModules.update for one clip, compression included,
    at fixed shapes: every frame's place, score and pick is computed for all
    frames, and the new state is gathered by one-hot matmuls.

    Scores are the exponent of upstream's, so the speaker product is a
    product, not a log. Indices stay below 1024, which dlf16 holds exactly.
    """

    def __init__(self, modules: SortformerModules, window: int):
        super().__init__()
        S, F_, K = modules.spkcache_len, modules.fifo_len, modules.n_spk
        sil = modules.sil_frames_per_spk
        L = S + F_ + window
        # The table rows: cache, FIFO, core, K's silence, zeros, S silence.
        R = 1 << max(6, math.ceil(math.log2(L + sil + S + 1)))
        assert R <= 1024, R
        # The speaker product halves the speakers until one is left.
        assert K & (K - 1) == 0 and K <= _LANES, K
        self.S, self.F, self.K, self.L, self.R, self.sil = S, F_, K, L, R, sil
        self.zero_row = L + sil
        self.threshold = float(modules.pred_score_threshold)
        latest = modules.scores_boost_latest
        self.latest = math.exp(latest) if latest > 0 else 1.0
        per_spk = S // K - sil
        strong, weak, self.min_pos = (
            math.floor(per_spk * rate)
            for rate in (
                modules.strong_boost_rate,
                modules.weak_boost_rate,
                modules.min_pos_scores_rate,
            )
        )
        f32 = torch.float32

        local = torch.zeros(R)
        region = torch.zeros(3, R)
        for i, (start, size) in enumerate(((0, S), (S, F_), (S + F_, window))):
            local[start : start + size] = torch.arange(size, dtype=f32)
            region[i, start : start + size] = 1
        m_cache, m_fifo, m_core = region
        self.register_buffer("local", local[None], persistent=False)

        # Each segment is a sum of the lengths: lengths [1, 64] @ spread.
        s_len, f_len, comp, c_len, pop = range(5)
        Sp, Fp = round_lanes(S), round_lanes(F_)
        segments = [
            ("t", R, {s_len: m_fifo + m_core, f_len: m_core}),
            ("lim", R, {s_len: m_cache, f_len: m_fifo, c_len: m_core}),
            ("s_end", R, {s_len: 1.0, pop: 1.0}),
            ("use_sp", R, {comp: m_cache}),
            ("s_len_s", Sp, {s_len: 1.0}),
            ("f_len_s", Sp, {f_len: 1.0}),
            ("s_end_s", Sp, {s_len: 1.0, pop: 1.0}),
            ("comp_s", Sp, {comp: 1.0}),
            ("pop_f", Fp, {pop: 1.0}),
            ("f_len_f", Fp, {f_len: 1.0}),
            ("fc_len_f", Fp, {f_len: 1.0, c_len: 1.0}),
        ]
        spread = torch.zeros(_LANES, sum(round_lanes(n) for _, n, _ in segments))
        self.segments = []
        at = 0
        for name, n, terms in segments:
            for row, value in terms.items():
                spread[row, at : at + n] = value
            self.segments.append((name, at, n))
            at += round_lanes(n)
        self.register_buffer("spread", spread, persistent=False)

        # The silence frames, and the disabled picks' rows in the last speaker.
        tail = torch.zeros(K, R)
        tail[:, L : L + sil] = _SIL_SCORE
        threshold = self.threshold
        tail[K - 1, R - S :] = 2.0 * max(0.5, threshold) * threshold ** (K - 1) / 64.0
        self.register_buffer("tail", tail, persistent=False)
        self.register_buffer("j", torch.arange(Sp, dtype=f32)[None], persistent=False)
        self.register_buffer("jf", torch.arange(Fp, dtype=f32)[None], persistent=False)
        self.register_buffer(
            "cols_r", torch.arange(R, dtype=f32)[:, None], persistent=False
        )
        self.register_buffer(
            "slot", torch.arange(Sp, dtype=f32)[:, None], persistent=False
        )
        # Dummies pad each top-k up to a multiple of 64: picked first, ranked last.
        self.num_picks = Sp
        flat_pad = torch.full((1, _LANES), -1.0)
        flat_pad[0, : Sp - S] = _BIG
        self.register_buffer("flat_pad", flat_pad, persistent=False)
        # The silence frames outscore every frame, so each top k grows by them.
        self.boosts = []
        for name, k, step in (("strong_pad", strong, 3.0), ("weak_pad", weak, 1.0)):
            k += sil
            pad = torch.full((K, _LANES), -1.0)
            pad[:, : round_lanes(k) - k] = _BIG
            self.register_buffer(name, pad, persistent=False)
            self.boosts.append((name, round_lanes(k), step))

    def update(
        self,
        chunk: torch.Tensor,
        preds: torch.Tensor,
        spkcache: torch.Tensor,
        fifo: torch.Tensor,
        spkcache_preds: torch.Tensor,
        sil_emb: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            chunk: [window, D] the window's core frames after the pre-encode
            preds: [S + F + window, K] the speaker probabilities of the cache,
                the FIFO and the core, each region at full length
            spkcache, fifo, spkcache_preds: the clip's state, valid frames
                first; spkcache_preds [S, 64], its K speakers first
            sil_emb: [D] the silence embedding of a disabled cache slot
            lengths: [64] float32, as `cache_lengths` of the window encoder

        Returns:
            The new spkcache, fifo and spkcache_preds, zeros past their frames.
        """
        S, F_, K, L, R = self.S, self.F, self.K, self.L, self.R
        spread = lengths.reshape(1, _LANES) @ self.spread
        v = {name: spread[:, at : at + n] for name, at, n in self.segments}

        # The cache rows: the kept rows when the cache overflows, else the
        # cache grown by the FIFO's pop.
        u = torch.clamp(self.j - v["s_len_s"], min=0.0)
        u_row = u + S + (u >= v["f_len_s"]).float() * (F_ - v["f_len_s"])
        pop_row = torch.where(self.j < v["s_end_s"], u_row, float(self.zero_row))
        grown = torch.where(self.j < v["s_len_s"], self.j, pop_row)
        kept = self._compress_spkcache(preds, spkcache_preds, v)
        cache_rows = torch.where(v["s_end_s"] > S, kept, grown)
        own = (cache_rows < S).float() * v["comp_s"]

        jf = self.jf + v["pop_f"]
        jf_row = jf + S + (jf >= v["f_len_f"]).float() * (F_ - v["f_len_f"])
        fifo_rows = torch.where(jf < v["fc_len_f"], jf_row, float(self.zero_row))

        dim = chunk.shape[1]
        sil_row = sil_emb.reshape(1, dim).to(spkcache.dtype)
        table = torch.cat(
            [
                spkcache,
                fifo,
                chunk,
                sil_row.expand(self.sil, dim),
                spkcache.new_zeros(R - S - self.zero_row, dim),
                sil_row.expand(S, dim),
            ]
        )
        select = (self.cols_r == cache_rows).to(table.dtype)
        new_spkcache = select.T @ table
        preds_table = F.pad(preds, (0, _LANES - K, 0, R - L))
        keep = own.to(table.dtype)
        new_preds = (select * (1 - keep)).T @ preds_table
        new_preds = new_preds + (select[:S] * keep).T @ spkcache_preds
        new_fifo = (self.cols_r == fifo_rows).to(table.dtype).T @ table
        return new_spkcache[:S], new_fifo[:F_], new_preds[:S]

    def _compress_spkcache(
        self,
        preds: torch.Tensor,
        spkcache_preds: torch.Tensor,
        v: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """The rows of `update`'s table upstream's _compress_spkcache keeps, in
        its order, as a [1, S rounded up to 64] row: `update` gathers them, so
        the overflowing and the growing cache share one gather."""
        S, K, L, R = self.S, self.K, self.L, self.R
        # A frame's place in upstream's concatenated cache, and its validity.
        t = self.local + v["t"]
        valid = (self.local < v["lim"]).float() * (t < v["s_end"]).float()
        late = t >= S
        use_sp = v["use_sp"] > 0

        # exp of upstream's score: 2 q1_k prod_{j != k} q0_j, for speech only.
        preds_t = F.pad(preds.T, (0, R - L))
        sp_t = F.pad(spkcache_preds[:, :K].T, (0, R - S))
        p = torch.where(use_sp, sp_t, preds_t).float()
        q1 = torch.clamp(p, min=self.threshold)
        q0 = torch.clamp(1.0 - p, min=self.threshold)
        prod = q0
        while prod.shape[0] > 1:
            half = prod.shape[0] // 2
            prod = prod[:half] * prod[half:]
        scores = 2.0 * q1 * (prod / q0) * (p > 0.5).float()
        above = (scores > 1.0).float()
        enough = ((above * valid).sum(1, keepdim=True) >= self.min_pos).float()
        scores = scores * (1.0 - (1.0 - above) * enough)
        scores = torch.where(late, scores * self.latest, scores)
        scores = scores * valid + self.tail
        for name, k, step in self.boosts:
            padded = torch.cat([scores, getattr(self, name)], 1)
            kth = torch.topk(padded, k, dim=1, sorted=False).values.amin(
                1, keepdim=True
            )
            scores = scores * (1.0 + step * (scores >= kth).float())

        # Upstream's top S of the flat scores, then sorted, by a rank one-hot.
        flat = torch.cat([scores.reshape(1, K * R), self.flat_pad], 1)
        picks = torch.topk(flat, self.num_picks, dim=1, sorted=False).indices
        across = picks.expand(self.num_picks, self.num_picks)
        rank = (across > across.T).float().sum(0, keepdim=True)
        order = (self.slot == rank).float()
        return torch.remainder(picks, R).to(torch.int16).float() @ order.T


class RBLNAudioWindowEncoder(nn.Module):
    """One window of upstream's ParallelExpertEncoder.forward, then the tower's
    projection, on the window's core frames.

    The ASR encoder takes `[left | core | right]` and the speaker encoder
    `[spkcache | fifo | left | core | right]`, each region at full length with
    its valid frames first (the left context's last). A cache or FIFO not yet
    full and the last window's short core leave frames missing: they are masked
    out of attention and zeroed before the speaker head's convolution, the only
    two places a frame reads another, and the rotary rows number the valid
    frames alone, so the valid frames come out as upstream's packed sequence.
    """

    def __init__(self, tower: Nemotron3_5TranscribeAudioTower):
        super().__init__()
        self.encoder = tower.encoder
        self.proj = tower.proj
        self.asr_blocks = nn.ModuleList(
            _RBLNTransformerBlock(layer) for layer in self.encoder.asr_encoder.layers
        )
        self.speaker_blocks = nn.ModuleList(
            _RBLNTransformerBlock(layer)
            for layer in self.encoder.diarization_model.encoder.layers
        )
        self.left, self.window, self.right, self.spkcache_len, self.fifo_len = (
            window_layout(tower)
        )
        self.sortformer_modules = _RBLNSortformerModules(
            self.encoder.diarization_model.sortformer_modules, self.window
        )

    def _encode(
        self,
        encoder: TransformerEncoder,
        blocks: nn.ModuleList,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Upstream TransformerEncoder.forward after its pre-encode."""
        if encoder.xscale:
            x = x * encoder.xscale
        x = encoder.embed_norm(x)
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        key_bias = (1.0 - key_valid) * torch.finfo(x.dtype).min
        for block in blocks:
            x = block(x, cos, sin, key_bias)
        return encoder.final_norm(x)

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
                for a valid frame and 0.0 for padding, then zeros to a
                multiple of 64
            speaker_cos, speaker_sin, speaker_valid: the same over the
                speaker sequence, `speaker_valid` as a [1, frames] row
            cache_lengths: [64] float32, the clip's valid speaker-cache and
                FIFO frames, whether the cache has been compressed, the
                window's core frames and the frames its FIFO pops into the
                cache, then zeros
            spkcache, fifo, spkcache_preds: the clip's speaker state,
                spkcache_preds [S, 64] with its speakers first

        Returns:
            The core frames' embeddings, then the speaker state after the window.
        """
        encoder = self.encoder
        left, window = self.left, self.window
        context = self.spkcache_len + self.fifo_len

        # Upstream's FeatureStacking reshape runs on the host; its projection here.
        # A mask's last dimension is a multiple of 64: a graph input whose
        # last dimension is not is padded on the host.
        asr = encoder.asr_encoder
        x = torch.cat([asr_context[:left], asr_core, asr_context[left:]])
        asr_valid = asr_valid[..., : x.shape[0]]
        states = self._encode(
            asr, self.asr_blocks, asr.pre_encode.proj(x), asr_cos, asr_sin, asr_valid
        )
        asr_encoded = states[left : left + window]

        speaker = encoder.diarization_model
        modules = speaker.sortformer_modules
        x = torch.cat([speaker_context[:left], speaker_core, speaker_context[left:]])
        chunk = speaker.encoder.pre_encode.proj(x).unsqueeze(0)
        embs = torch.cat([spkcache, fifo, chunk[0]])
        speaker_valid = speaker_valid[:, : embs.shape[0]]
        states = self._encode(
            speaker.encoder,
            self.speaker_blocks,
            embs,
            speaker_cos,
            speaker_sin,
            speaker_valid.unsqueeze(0),
        )
        # Upstream's SortformerModules.speaker_probs, masking `speaker_valid`
        # where upstream masks a prefix of each row's length. A column
        # broadcast along lanes runs on the host; a row's, transposed, does not.
        hidden = modules.encoder_proj(states)
        hidden = hidden * speaker_valid.expand(hidden.shape[-1], -1).T
        upsampled = modules.subpixel_upsample(hidden.T.unsqueeze(0))[0].T
        upsampled = upsampled.reshape(-1, hidden.shape[-1])
        logits = modules.single_hidden_to_spks(
            F.relu(modules.first_hidden_to_hidden(F.relu(upsampled)))
        )
        # The pooling averages each frame's own upsampled rows, so masking the
        # pooled frames masks the upsampled ones.
        preds = downsample_preds(
            torch.sigmoid(logits).unsqueeze(0), modules.upsample_factor
        )
        preds = preds * speaker_valid.expand(modules.n_spk, -1).T

        fused = encoder._fuse(
            asr_encoded.T.unsqueeze(0),
            preds[:, context + left : context + left + window],
        )
        embeddings = self.proj(fused.transpose(1, 2))[0]
        state = self.sortformer_modules.update(
            chunk[0, left : left + window],
            torch.cat(
                [preds[0, :context], preds[0, context + left : context + left + window]]
            ),
            spkcache,
            fifo,
            spkcache_preds,
            modules.learnable_sil_emb,
            cache_lengths,
        )
        return embeddings, *state
