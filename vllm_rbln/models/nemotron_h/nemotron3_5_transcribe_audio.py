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
    """Where upstream's per-speaker `topk(scores, k, dim=1)` lands, as a mask.
    The RBLN compiler takes neither its `index_put` nor a scatter there, and
    its topk leaves the device along the frame axis, so it runs on the last."""
    _, indices = torch.topk(scores.transpose(1, 2), k, dim=2, sorted=False)
    frames = torch.arange(scores.shape[1], device=scores.device)
    hits = frames.view(1, 1, 1, -1) == indices.unsqueeze(-1)
    return hits.any(dim=2).transpose(1, 2)


def compress_spkcache(
    modules: SortformerModules, emb_seq: torch.Tensor, preds: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Upstream SortformerModules._compress_spkcache without its in-place and
    indexed writes, which the RBLN compiler rejects: the bool count is taken in
    the scores' dtype, the boosts are masks, and the disabled picks are
    `where`s. It picks the same frames as upstream."""
    batch_size, num_frames, n_spk = preds.shape
    cache_len, sil_frames = modules.spkcache_len, modules.sil_frames_per_spk
    per_spk = cache_len // n_spk - sil_frames
    strong_boost = math.floor(per_spk * modules.strong_boost_rate)
    weak_boost = math.floor(per_spk * modules.weak_boost_rate)
    min_pos_scores = math.floor(per_spk * modules.min_pos_scores_rate)

    threshold = modules.pred_score_threshold
    log_probs = torch.log(torch.clamp(preds, min=threshold))
    log_1_probs = torch.log(torch.clamp(1.0 - preds, min=threshold))
    log_1_probs_sum = log_1_probs.sum(dim=2, keepdim=True)
    scores = log_probs - log_1_probs + log_1_probs_sum - math.log(0.5)

    is_speech = preds > 0.5
    scores = torch.where(is_speech, scores, float("-inf"))
    is_pos = scores > 0
    num_pos = is_pos.to(scores.dtype).sum(dim=1, keepdim=True)
    replace = ~is_pos & is_speech & (num_pos >= min_pos_scores)
    scores = torch.where(replace, float("-inf"), scores)

    if modules.scores_boost_latest > 0:
        latest = torch.arange(num_frames, device=scores.device) >= cache_len
        scores = scores + latest.view(1, -1, 1) * modules.scores_boost_latest
    for boost, scale in ((strong_boost, 2), (weak_boost, 1)):
        scores = scores - _topk_mask(scores, boost) * (scale * math.log(0.5))
    if sil_frames > 0:
        pad = scores.new_full((batch_size, sil_frames, n_spk), float("inf"))
        scores = torch.cat([scores, pad], dim=1)

    num_frames = scores.shape[1]
    flat = scores.permute(0, 2, 1).reshape(batch_size, -1)
    topk_values, topk_indices = torch.topk(flat, cache_len, dim=1, sorted=False)
    topk_indices = torch.where(
        topk_values != float("-inf"), topk_indices, modules.max_index
    )
    topk_indices, _ = torch.sort(topk_indices, dim=1)
    is_disabled = topk_indices == modules.max_index
    topk_indices = torch.remainder(topk_indices, num_frames)
    is_disabled = is_disabled | (topk_indices >= num_frames - sil_frames)
    topk_indices = torch.where(is_disabled, 0, topk_indices)

    emb_gathered = torch.gather(
        emb_seq, 1, topk_indices.unsqueeze(-1).expand(-1, -1, emb_seq.shape[2])
    )
    sil_emb = modules.learnable_sil_emb.to(dtype=emb_seq.dtype)
    emb_gathered = torch.where(is_disabled.unsqueeze(-1), sil_emb, emb_gathered)
    preds_gathered = torch.gather(
        preds, 1, topk_indices.unsqueeze(-1).expand(-1, -1, n_spk)
    )
    preds_gathered = torch.where(is_disabled.unsqueeze(-1), 0.0, preds_gathered)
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
        key_bias = (~key_valid).to(x.dtype) * torch.finfo(x.dtype).min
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
        fifo_preds = torch.cat(
            [
                preds[:, self.spkcache_len : context],
                preds[:, context + left : context + left + window],
            ],
            dim=1,
        )
        spkcache = torch.cat([spkcache, fifo[:, :window]], dim=1)
        spkcache_preds = torch.cat([spkcache_preds, fifo_preds[:, :window]], dim=1)
        # Upstream's first cache holds the window's pops alone, and the boost of
        # the latest frames starts spkcache_len into it: the empty cache and
        # FIFO go behind the pops, scored -inf for their zero predictions.
        spkcache = torch.where(
            first_window,
            torch.cat([spkcache[:, context:], spkcache[:, :context]], dim=1),
            spkcache,
        )
        spkcache_preds = torch.where(
            first_window,
            torch.cat([spkcache_preds[:, context:], spkcache_preds[:, :context]], 1),
            spkcache_preds,
        )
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
            asr_valid: [1, 1, left + window + right] the window's frames
            speaker_cos, speaker_sin, speaker_valid: the same over the
                speaker sequence, `speaker_valid` as a [frames, 1] column
            first_window: [1, 1, 1] whether the window is the clip's first
            spkcache, fifo, spkcache_preds: the previous window's state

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
            speaker_valid.view(1, 1, -1),
        )
        # Upstream's SortformerModules.speaker_probs, masking `speaker_valid`
        # where upstream masks a prefix of each row's length.
        hidden = modules.encoder_proj(states).masked_fill(~speaker_valid, 0.0)
        upsampled = modules.subpixel_upsample(hidden.T.unsqueeze(0))[0].T
        upsampled = upsampled.reshape(-1, hidden.shape[-1])
        logits = modules.single_hidden_to_spks(
            F.relu(modules.first_hidden_to_hidden(F.relu(upsampled)))
        )
        output_valid = speaker_valid.repeat_interleave(modules.upsample_factor, 0)
        high_res_preds = torch.sigmoid(logits) * output_valid
        preds = downsample_preds(high_res_preds.unsqueeze(0), modules.upsample_factor)
        preds = torch.where(speaker_valid, preds, 0.0)

        fused = encoder._fuse(
            asr_encoded.T.unsqueeze(0),
            preds[:, context + left : context + left + window],
        )
        embeddings = self.proj(fused.transpose(1, 2))[0]
        return embeddings, *self._update_speaker_state(
            spkcache, fifo, spkcache_preds, chunk, preds, first_window
        )
