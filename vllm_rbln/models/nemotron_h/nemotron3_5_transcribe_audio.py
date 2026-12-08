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

import torch
import torch.nn.functional as F
from rebel.ops.torch_custom_ops.sortformer import sortformer_boost_counts
from torch import nn
from vllm.model_executor.models.nemotron3_5_transcribe_audio import (
    Nemotron3_5TranscribeAudioTower,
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
        modules = self.encoder.diarization_model.sortformer_modules
        self.boost_counts = sortformer_boost_counts(
            modules.spkcache_len,
            modules.n_spk,
            modules.sil_frames_per_spk,
            modules.strong_boost_rate,
            modules.weak_boost_rate,
            modules.min_pos_scores_rate,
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
    ) -> torch.Tensor:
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
            cache_lengths: [5] int32, the clip's valid speaker-cache and FIFO
                frames, whether the cache has been compressed, the window's core
                frames and the frames its FIFO pops into the cache
            spkcache, fifo, spkcache_preds: the clip's speaker state, the aux
                caches `sortformer_cache_update` moves the window into in place

        Returns:
            The core frames' embeddings.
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
        embs = torch.cat([spkcache, fifo, chunk[0]])
        states = self._encode(
            speaker.encoder,
            self.speaker_blocks,
            embs,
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
        # Upstream's SortformerModules.update, compression included, in place.
        torch.ops.rbln_custom_ops.sortformer_cache_update(
            chunk[0, left : left + window],
            torch.cat(
                [preds[0, :context], preds[0, context + left : context + left + window]]
            ),
            spkcache,
            fifo,
            spkcache_preds,
            modules.learnable_sil_emb,
            cache_lengths,
            modules.sil_frames_per_spk,
            modules.pred_score_threshold,
            modules.scores_boost_latest,
            *self.boost_counts,
        )
        return embeddings
