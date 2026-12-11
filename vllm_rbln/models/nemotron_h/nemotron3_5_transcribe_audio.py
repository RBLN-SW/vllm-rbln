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


def _topk_mask(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Where upstream's per-speaker `topk(scores, k)` over frames lands, as a
    0/1 mask over speaker-major `scores`: the RBLN compiler takes neither
    upstream's `index_put` nor a scatter there."""
    _, indices = torch.topk(scores, k, dim=2, sorted=False)
    frames = torch.arange(scores.shape[2], dtype=torch.int32, device=scores.device)
    hits = frames.view(1, 1, 1, -1) == indices.to(torch.int32).unsqueeze(-1)
    return hits.to(scores.dtype).amax(dim=2)


def compress_spkcache(
    modules: SortformerModules, emb_seq: torch.Tensor, preds_t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream SortformerModules._compress_spkcache in ops the RBLN compiler
    runs on the device, picking the same frames.

    The device `where` needs a last axis that is a multiple of 64 and the
    compiler lowers neither int64 arithmetic nor bool logic, so the scores are
    speaker-major with their frames padded to that multiple, indices are
    int32, masks are 0/1 in the scores' dtype, and the boosts, the sort and the
    gather are masks and 0/1 matmuls rather than upstream's indexed ops.
    `preds_t` is upstream's `preds` transposed, `[batch, speakers, frames]`, as
    are the predictions returned.
    """
    batch_size, n_spk, num_frames = preds_t.shape
    cache_len, sil_frames = modules.spkcache_len, modules.sil_frames_per_spk
    per_spk = cache_len // n_spk - sil_frames
    strong_boost = math.floor(per_spk * modules.strong_boost_rate)
    weak_boost = math.floor(per_spk * modules.weak_boost_rate)
    min_pos_scores = math.floor(per_spk * modules.min_pos_scores_rate)
    row = -(-(num_frames + sil_frames) // 64) * 64
    dtype = preds_t.dtype

    # [frames | silence | padding], each speaker a row; a zero prediction
    # scores -inf, as upstream scores a frame that is not speech.
    padded = F.pad(preds_t, (0, row - num_frames))
    threshold = modules.pred_score_threshold
    log_probs = torch.log(torch.clamp(padded, min=threshold))
    log_1_probs = torch.log(torch.clamp(1.0 - padded, min=threshold))
    log_1_probs_sum = log_1_probs.sum(dim=1, keepdim=True)
    scores = log_probs - log_1_probs + log_1_probs_sum - math.log(0.5)

    is_speech = (padded > 0.5).to(dtype)
    scores = torch.where(is_speech > 0, scores, float("-inf"))
    is_pos = (scores > 0).to(dtype)
    num_pos = is_pos.sum(dim=2, keepdim=True)
    replace = (1.0 - is_pos) * is_speech * (num_pos >= min_pos_scores).to(dtype)
    scores = torch.where(replace > 0, float("-inf"), scores)

    frames = torch.arange(row, dtype=torch.int32, device=preds_t.device)
    if modules.scores_boost_latest > 0:
        latest = ((frames >= cache_len) & (frames < num_frames)).to(dtype)
        scores = scores + latest * modules.scores_boost_latest
    for boost, scale in ((strong_boost, 2), (weak_boost, 1)):
        scores = scores - _topk_mask(scores, boost) * (scale * math.log(0.5))
    if sil_frames > 0:
        is_sil = ((frames >= num_frames) & (frames < num_frames + sil_frames)).to(dtype)
        scores = torch.where(is_sil > 0, float("inf"), scores)

    topk_values, topk_indices = torch.topk(
        scores.reshape(batch_size, -1), cache_len, dim=1, sorted=False
    )
    keys = topk_indices.to(torch.int32)
    # Upstream moves -inf picks to max_index, sorts, and gathers the picked
    # frames. Past max_index those picks still sort last; and as the device has
    # neither a sort nor a gather by runtime indices, the sort is each key's
    # rank and both are 0/1 matmuls, as the MoE routes by dense masks.
    unpicked = (topk_values == float("-inf")).to(torch.int32)
    keys = keys + unpicked * modules.max_index
    # Explicit expands: the compiler fails the repeat it makes of an implicit
    # broadcast along the last axis here.
    key_rows = keys.unsqueeze(2).expand(-1, -1, cache_len)
    rank = (keys.unsqueeze(1) < key_rows).to(dtype).sum(dim=2)
    slots = torch.arange(cache_len, device=preds_t.device).to(dtype)
    slot_rows = slots.view(1, -1, 1).expand(batch_size, -1, cache_len)
    order = (rank.unsqueeze(1) == slot_rows).to(dtype)
    frame = torch.remainder(keys, row)
    frame_rows = frame.unsqueeze(2).expand(-1, -1, num_frames)
    one_hot = (frame_rows == frames[:num_frames]).to(dtype)
    # A disabled pick selects no frame: silence for the cache, zero predictions.
    # A silence or padding pick has no one-hot frame, and an unpicked one is
    # dropped; both in arithmetic, as the device fails a short bool cast here.
    keep = (1 - unpicked).to(dtype) * one_hot.sum(dim=2)
    select = torch.matmul(order * keep.unsqueeze(1), one_hot)
    keep = torch.matmul(order, keep.unsqueeze(2))

    emb_gathered = torch.matmul(select.to(emb_seq.dtype), emb_seq)
    sil_emb = modules.learnable_sil_emb.to(dtype=emb_seq.dtype)
    keep_emb = keep.to(emb_seq.dtype)
    emb_gathered = emb_gathered * keep_emb + sil_emb * (1.0 - keep_emb)
    preds_gathered = torch.matmul(preds_t, select.transpose(1, 2))
    return emb_gathered, preds_gathered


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


class RBLNAudioWindowEncoder(nn.Module):
    """One window of upstream's ParallelExpertEncoder.forward, then the tower's
    projection, on the window's core frames.

    The ASR encoder takes `[left | core | right]` and the speaker encoder
    `[spkcache | fifo | left | core | right]`, both at full length, their valid
    frames contiguous. The first window holds an empty cache and FIFO and the
    last a short core: their missing frames are masked out of attention and
    zeroed before the speaker head's convolution, the only two places a frame
    reads another, so the valid frames come out as upstream's.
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

    def _update_speaker_state(
        self,
        spkcache: torch.Tensor,
        fifo: torch.Tensor,
        spkcache_preds: torch.Tensor,
        chunk: torch.Tensor,
        preds: torch.Tensor,
        first_window: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Upstream SortformerModules.update for a window that is not the
        clip's last, at the lengths the start-up check fixes: the FIFO pops
        `window` frames into the cache, which is compressed every window."""
        left, window = self.left, self.window
        context = self.spkcache_len + self.fifo_len
        fifo = torch.cat([fifo, chunk[:, left : left + window]], dim=1)
        # Speaker-major: the device concatenates along a last axis of 8
        # speakers only through a primitive that fails.
        preds_t = preds.transpose(1, 2)
        fifo_preds = torch.cat(
            [
                preds_t[..., self.spkcache_len : context],
                preds_t[..., context + left : context + left + window],
            ],
            dim=2,
        )
        spkcache = torch.cat([spkcache, fifo[:, :window]], dim=1)
        spkcache_preds = torch.cat([spkcache_preds, fifo_preds[..., :window]], dim=2)
        # Upstream's first cache holds the window's pops alone, and the boost of
        # the latest frames starts spkcache_len into it: the empty cache and
        # FIFO go behind the pops, scored -inf for their zero predictions.
        # A 0/1 blend rather than a `where`, which the device takes only on a
        # last axis that is a multiple of 64.
        rotated = torch.cat([spkcache[:, context:], spkcache[:, :context]], dim=1)
        spkcache = rotated * first_window + spkcache * (1.0 - first_window)
        rotated = torch.cat(
            [spkcache_preds[..., context:], spkcache_preds[..., :context]], dim=2
        )
        spkcache_preds = rotated * first_window + spkcache_preds * (1.0 - first_window)
        modules = self.encoder.diarization_model.sortformer_modules
        spkcache, spkcache_preds = compress_spkcache(modules, spkcache, spkcache_preds)
        return spkcache, fifo[:, window:], spkcache_preds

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
        first_window: torch.Tensor,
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
            asr_valid: [1, 1, left + window + right] 1.0 at the window's
                frames, 0.0 elsewhere
            speaker_cos, speaker_sin, speaker_valid: the same over the
                speaker sequence
            first_window: [1, 1, 1] 1.0 if the window is the clip's first
            spkcache, fifo, spkcache_preds: the previous window's state,
                `spkcache_preds` speaker-major ([1, speakers, spkcache_len])

        Returns:
            The core frames' embeddings and the speaker state for the next window.
        """
        encoder = self.encoder
        left, window = self.left, self.window
        context = self.spkcache_len + self.fifo_len

        # Upstream's FeatureStacking reshape runs on the host; its projection here.
        asr = encoder.asr_encoder
        x = torch.cat([asr_context[:left], asr_core, asr_context[left:]])
        states = self._encode(
            asr, self.asr_blocks, asr.pre_encode.proj(x), asr_cos, asr_sin, asr_valid
        )
        asr_encoded = states[left : left + window]

        speaker = encoder.diarization_model
        modules = speaker.sortformer_modules
        x = torch.cat([speaker_context[:left], speaker_core, speaker_context[left:]])
        chunk = speaker.encoder.pre_encode.proj(x).unsqueeze(0)
        embs = torch.cat([spkcache, fifo, chunk], dim=1)
        states = self._encode(
            speaker.encoder,
            self.speaker_blocks,
            embs[0],
            speaker_cos,
            speaker_sin,
            speaker_valid,
        )
        # Upstream's SortformerModules.speaker_probs, masking `speaker_valid`
        # where upstream masks a prefix of each row's length.
        # Frame-major masks would broadcast along the last axis, which the device
        # does not take, so they apply channel-major. Upstream also masks the
        # upsampled frames; each pools only its own frame's, so the final mask
        # suffices.
        hidden = modules.encoder_proj(states)
        width = hidden.shape[-1]
        upsampled = modules.subpixel_upsample(hidden.T.unsqueeze(0) * speaker_valid)
        upsampled = upsampled[0].T.reshape(-1, width)
        logits = modules.single_hidden_to_spks(
            F.relu(modules.first_hidden_to_hidden(F.relu(upsampled)))
        )
        preds = downsample_preds(
            torch.sigmoid(logits).unsqueeze(0), modules.upsample_factor
        )
        preds = (preds.transpose(1, 2) * speaker_valid).transpose(1, 2)

        fused = encoder._fuse(
            asr_encoded.T.unsqueeze(0),
            preds[:, context + left : context + left + window],
        )
        embeddings = self.proj(fused.transpose(1, 2))[0]
        return embeddings, *self._update_speaker_state(
            spkcache, fifo, spkcache_preds, chunk, preds, first_window
        )
