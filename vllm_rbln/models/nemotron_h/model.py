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
"""Nemotron-H for the RBLN model runner: upstream's, with RBLN forwards.

Upstream builds the decoder layers' attention, MoE block and model forward with
no hook to swap them, so once upstream's model is built they are made the RBLN
classes, which replace `forward` only. The Mamba-2 mixer is the out-of-tree
layer the plugin registers.
"""

import math
from collections.abc import Sequence
from itertools import islice
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.models import (
    nemotron3_5_transcribe,
    nemotron_h,
    nemotron_h_mtp,
)
from vllm.model_executor.models.nemotron3_5_transcribe_audio import (
    normalize_per_feature,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.sequence import IntermediateTensors
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.kv_cache_interface import KVCacheGroupSpec, KVCacheSpec
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

from vllm_rbln.model_executor.layers.attention import RBLNAttention
from vllm_rbln.models.interfaces import EncoderInput, SupportsRBLNEncoderGraph
from vllm_rbln.models.nemotron_h.nemotron3_5_transcribe_audio import (
    RBLNAudioWindowEncoder,
    window_layout,
)


class NemotronHMoE(nemotron_h.NemotronHMoE):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The RBLN MoE runner takes a router callable and runs neither the routed
        # input/output transforms, the routed scaling nor the shared experts that
        # upstream's MoE runner applies; the latent MoE does all four around it.
        assert not self.is_sequence_parallel, "sequence-parallel MoE is not used"
        routed = hidden_states
        if self.fc1_latent_proj is not None:
            routed = self.fc1_latent_proj(hidden_states)[0]
        output = self.experts(
            hidden_states=routed, router=lambda _: self.gate(hidden_states)[0]
        )
        output = output * self.routed_scaling_factor
        if self.fc2_latent_proj is not None:
            output = self.fc2_latent_proj(output)[0]
        if self.shared_experts is not None:
            output = output + self.shared_experts(hidden_states)
        if self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(output)
        return output


class NemotronHModel(nemotron_h.NemotronHModel):
    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        # Upstream's, but for a zero first residual: a Nemotron-H layer holds one
        # mixer and one norm, so the first would return its input as the
        # residual, an input-output alias a nested compile region refuses. The
        # first norm's fused add builds it instead (h + 0 == h).
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = torch.zeros_like(hidden_states)
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer)
        ):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, idx + 1, hidden_states, residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm_f(hidden_states, residual)

        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


def use_rbln_layers(layer: torch.nn.Module) -> None:
    """Make one decoder layer's attention and MoE block the RBLN classes."""
    attn = getattr(layer.mixer, "attn", None)
    if attn is not None:
        attn.__class__ = RBLNAttention
    if isinstance(layer.mixer, nemotron_h.NemotronHMoE):
        layer.mixer.__class__ = NemotronHMoE


class NemotronHForCausalLM(nemotron_h.NemotronHForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        model.__class__ = NemotronHModel
        for layer in model.layers[model.start_layer : model.end_layer]:
            use_rbln_layers(layer)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype]:
        # The conv rings are block-aux caches, so the state is the SSM state
        # alone, kept in a full-attention KV block in the activation dtype.
        return (vllm_config.model_config.dtype,)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...]]:
        hf_config = vllm_config.model_config.hf_config
        return (
            (
                hf_config.mamba_num_heads
                // vllm_config.parallel_config.tensor_parallel_size,
                hf_config.ssm_state_size,
                hf_config.mamba_head_dim,
            ),
        )


class NemotronHMTP(nemotron_h_mtp.NemotronHMTP):
    """Upstream's drafter with its layers numbered past the target's (the runner
    orders the KV caches by the number in a layer's name, one layer a number),
    built as the target's layers."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        layers = vllm_config.compilation_config.static_forward_context
        start = self.model.mtp_start_layer_idx
        for idx, layer in self.model.layers.items():
            use_rbln_layers(layer)
            attn = getattr(layer.mixer, "attn", None)
            if attn is None:
                continue
            del layers[attn.layer_name]
            attn.layer_name = attn.layer_name.replace(
                f".layers.{idx}.", f".layers.{start + int(idx)}."
            )
            layers[attn.layer_name] = attn

    @staticmethod
    def _find_quant_config(*args, **kwargs):
        # Dynamo builds a module proxy with a bare `__new__(cls)`, which
        # upstream's version asserts against; that copy needs no quant config.
        if kwargs.get("vllm_config") is None:
            return None
        return nemotron_h_mtp.NemotronHMTP._find_quant_config(*args, **kwargs)


def mask_unused_vocab(logits: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """-inf past the trained vocabulary, as upstream's compute_logits, out of
    place: the RBLN frontend rejects upstream's slice assignment at this vocab."""
    vocab = torch.arange(logits.shape[-1], device=logits.device)
    return logits.masked_fill(vocab >= vocab_size, -torch.inf)


class Nemotron3_5TranscribeForConditionalGeneration(
    nemotron3_5_transcribe.Nemotron3_5TranscribeForConditionalGeneration,
    SupportsRBLNEncoderGraph,
):
    """Nemotron-3.5-Transcribe on RBLN, its audio tower compiled one window a
    run. Upstream sizes the Mamba state with upstream's Nemotron-H class, so it
    is sized with the RBLN one here."""

    rbln_encoder_input_keys: ClassVar[tuple[str, ...]] = ("audio_signal",)

    @classmethod
    def get_kv_cache_groups(
        cls, vllm_config: VllmConfig, kv_cache_spec: dict[str, KVCacheSpec]
    ) -> list[KVCacheGroupSpec]:
        """Upstream's groups, rearranged so the longest repeat of the layer
        pattern rolls into a compiler loop: iteration k of the repeat takes slot
        k of every group, and no layer outside the repeat shares those slots. The
        slot count and each cache type's group count stay upstream's."""
        groups = get_kv_cache_groups(vllm_config, kv_cache_spec)
        # A KV connector keeps upstream's layout, as GLM-5.3's grouping does.
        if not groups or vllm_config.kv_transfer_config is not None:
            return groups
        kinds = vllm_config.model_config.hf_text_config.layers_block_type
        slots = max(len(group.layer_names) for group in groups)
        by_type: dict[type, list[KVCacheGroupSpec]] = {}
        for group in groups:
            by_type.setdefault(type(group.kv_cache_spec), []).append(group)
        layers = {
            spec_type: sorted(
                (n for g in type_groups for n in g.layer_names), key=extract_layer_index
            )
            for spec_type, type_groups in by_type.items()
        }

        def layout(start: int, period: int, iters: int):
            end = start + period * iters
            planned = []
            for spec_type, names in layers.items():
                inside = [n for n in names if start <= extract_layer_index(n) < end]
                outside = [n for n in names if n not in inside]
                phases = sorted(
                    {(extract_layer_index(n) - start) % period for n in inside}
                )
                room = slots - iters
                if not phases or len(phases) > len(by_type[spec_type]):
                    return None
                if len(outside) > len(phases) * room:
                    return None
                for i, phase in enumerate(phases):
                    loop = [
                        n
                        for n in inside
                        if (extract_layer_index(n) - start) % period == phase
                    ]
                    planned.append(
                        KVCacheGroupSpec(
                            loop + outside[i * room : (i + 1) * room],
                            by_type[spec_type][0].kv_cache_spec,
                        )
                    )
            return planned

        # Longest first; of equal length, the latest start.
        candidates = [
            (period * count, start, period, count)
            for period in range(1, len(kinds) // 2 + 1)
            for count in range(2, min(slots, len(kinds) // period) + 1)
            for start in range(len(kinds) - period * count + 1)
            if kinds[start : start + period * count]
            == kinds[start : start + period] * count
        ]
        for _, start, period, count in sorted(candidates, reverse=True):
            if planned := layout(start, period, count):
                return planned
        return groups

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig):
        text_config = vllm_config.model_config.hf_config.text_config
        return NemotronHForCausalLM.get_mamba_state_shape_from_config(
            vllm_config.with_hf_config(text_config)
        )

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config: VllmConfig):
        text_config = vllm_config.model_config.hf_config.text_config
        return NemotronHForCausalLM.get_mamba_state_dtype_from_config(
            vllm_config.with_hf_config(text_config)
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.language_model.compute_logits(hidden_states)
        return mask_unused_vocab(logits, self.config.output_vocab_size)

    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """One budget, a window's core frames: a clip runs window by window."""
        model_config = vllm_config.model_config
        if model_config.get_multimodal_config().get_limit_per_prompt("audio") == 0:
            return []
        online = model_config.hf_config.audio_config["online"]
        window = online["window_frames"]
        # The first window's pop must fill the cache and leave the FIFO full.
        popped = window - online["fifo_len"]
        if (
            popped <= online["spkcache_len"]
            or online["spkcache_update_period"] > popped
        ):
            raise ValueError(
                "The RBLN Nemotron-3.5-Transcribe audio encoder needs "
                "window_frames - fifo_len > spkcache_len and "
                "spkcache_update_period <= window_frames - fifo_len; got "
                f"{online}."
            )
        budgets = vllm_config.additional_config.encoder_token_budgets
        if budgets and budgets != [window]:
            raise ValueError(
                f"encoder_token_budgets {budgets}: Nemotron-3.5-Transcribe compiles "
                f"one window of {window} encoder frames. Leave it unset."
            )
        return [window]

    def get_encoder_cudagraph_item_specs(
        self, mm_kwargs: dict[str, Any]
    ) -> list[EncoderItemSpec]:
        """A clip's rows are its embeddings, one run each window's core."""
        tower = self.audio_tower
        factor = tower.subsampling_factor
        mel_lengths = tower.preprocessor.featurizer.get_seq_len(
            mm_kwargs["audio_signal_length"].cpu()
        )
        return [
            EncoderItemSpec(input_size=n, output_tokens=n)
            for n in ((mel_lengths + factor - 1) // factor).tolist()
        ]

    def select_encoder_cudagraph_items(
        self, mm_kwargs: dict[str, Any], indices: list[int]
    ) -> dict[str, Any]:
        signals = mm_kwargs["audio_signal"]
        return {
            "audio_signal": [signals[i] for i in indices],
            "audio_signal_length": mm_kwargs["audio_signal_length"][indices],
        }

    def get_rbln_encoder_module(self) -> nn.Module:
        # Built after loading: its constant buffers follow the tower's device.
        device = next(self.audio_tower.parameters()).device
        return RBLNAudioWindowEncoder(self.audio_tower).to(device)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        tower = self.audio_tower
        asr = tower.encoder.asr_encoder
        speaker = tower.encoder.diarization_model
        left, window, right, spkcache_len, fifo_len = window_layout(tower)
        assert token_budget == window, (token_budget, window)
        features = asr.pre_encode.proj.input_size
        asr_frames = left + window + right
        speaker_frames = spkcache_len + fifo_len + asr_frames
        width = speaker.fc_d_model
        return [
            EncoderInput(
                "asr_core", (window, features), 0, 0.0, allow_prefix_copy=False
            ),
            EncoderInput("asr_context", (left + right, features), 0, 0.0),
            EncoderInput(
                "speaker_core", (window, features), 0, 0.0, allow_prefix_copy=False
            ),
            EncoderInput("speaker_context", (left + right, features), 0, 0.0),
            EncoderInput("asr_cos", (asr_frames, asr.rope.rot_dim), 0, 1.0),
            EncoderInput("asr_sin", (asr_frames, asr.rope.rot_dim), 0, 0.0),
            EncoderInput("asr_valid", (1, 1, asr_frames), 2, 1.0),
            EncoderInput(
                "speaker_cos", (speaker_frames, speaker.encoder.rope.rot_dim), 0, 1.0
            ),
            EncoderInput(
                "speaker_sin", (speaker_frames, speaker.encoder.rope.rot_dim), 0, 0.0
            ),
            EncoderInput("speaker_valid", (1, speaker_frames), 1, 1.0),
            EncoderInput("cache_lengths", (5,), 0, 0.0, dtype=torch.float32),
            # One clip's state: a request's audio items encode one at a time.
            EncoderInput("spkcache", (spkcache_len, width), 0, 0.0, carried=True),
            EncoderInput("fifo", (fifo_len, width), 0, 0.0, carried=True),
            EncoderInput(
                "spkcache_preds",
                (spkcache_len, speaker.n_spk),
                0,
                0.0,
                carried=True,
            ),
        ]

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """The clip's windows as upstream's ParallelExpertEncoder.forward cuts
        them, from upstream's features: the log-mel in float32, cast to the
        model dtype, and normalized over the whole clip for the ASR encoder."""
        tower = self.audio_tower
        encoder = tower.encoder
        factor = encoder.subsampling_factor
        left, window, right, spkcache_len, fifo_len = window_layout(tower)
        (signal,) = mm_kwargs["audio_signal"]
        num_samples = mm_kwargs["audio_signal_length"].cpu().view(1)
        audio = signal.flatten()[: int(num_samples)].cpu().float().unsqueeze(0)
        # Upstream's featurizer, on the host with the checkpoint's filterbank
        # and window copied from the device.
        featurizer = tower.preprocessor.featurizer
        mel, mel_lengths = torch.func.functional_call(
            featurizer,
            {name: buffer.cpu() for name, buffer in featurizer.named_buffers()},
            (audio, num_samples),
        )
        mel = mel.to(encoder.dtype)
        total = min(int(mel_lengths), mel.shape[-1])
        frames = []
        asr_features = normalize_per_feature(mel, mel_lengths).to(encoder.dtype)
        for features in (asr_features, mel):
            x = F.pad(features[0, :, :total].T, (0, 0, 0, -total % factor))
            frames.append(x.reshape(-1, factor * x.shape[1]))
        host = torch.device("cpu")
        asr_table = encoder.asr_encoder.rope.cos_sin(
            left + window + right, encoder.dtype, host
        )
        speaker_table = encoder.diarization_model.encoder.rope.cos_sin(
            spkcache_len + fifo_len + left + window + right, encoder.dtype, host
        )

        def rotary(table: Sequence[torch.Tensor], valid: torch.Tensor):
            positions = (valid.cumsum(0) - 1).clamp(min=0)
            return [rows[positions] for rows in table]

        # The speaker state's lengths, which the window layout alone decides.
        period = encoder.diarization_model.sortformer_modules.spkcache_update_period
        cache, fifo, compressed = 0, 0, False
        runs = []
        for index in range(max(1, math.ceil(total / encoder.window_feat_len))):
            start = index * encoder.window_feat_len
            end = min(start + encoder.window_feat_len, total)
            context_start = max(start - encoder.left_ctx_feat_len, 0)
            context_end = min(end + encoder.right_ctx_feat_len, total)
            first, core_end = start // factor, -(-end // factor)
            num_left = first - context_start // factor
            num_right = -(-context_end // factor) - core_end
            asr_valid = torch.zeros(left + window + right, dtype=torch.bool)
            asr_valid[left - num_left : left + core_end - first + num_right] = True
            speaker_valid = torch.cat(
                [
                    torch.arange(spkcache_len) < cache,
                    torch.arange(fifo_len) < fifo,
                    asr_valid,
                ]
            )
            core = core_end - first
            # Upstream's SortformerModules.update, on the lengths alone.
            pop = 0
            if fifo + core > fifo_len:
                pop = min(max(period, fifo + core - fifo_len), fifo + core)
            lengths = torch.tensor(
                [cache, fifo, compressed, core, pop], dtype=torch.float32
            )
            run = []
            for x in frames:
                context = x.new_zeros(left + right, x.shape[1])
                context[left - num_left : left] = x[first - num_left : first]
                context[left : left + num_right] = x[core_end : core_end + num_right]
                run += [x[first:core_end], context]
            runs.append(
                [
                    *run,
                    *rotary(asr_table, asr_valid),
                    asr_valid.to(encoder.dtype).view(1, 1, -1),
                    *rotary(speaker_table, speaker_valid),
                    speaker_valid.to(encoder.dtype).view(1, -1),
                    lengths,
                ]
            )
            fifo += core - pop
            cache += pop
            if cache > spkcache_len:
                cache, compressed = spkcache_len, True
        return runs


class Nemotron3_5TranscribeMTP(
    NemotronHMTP, nemotron3_5_transcribe.Nemotron3_5TranscribeMTP
):
    """Nemotron-3.5-Transcribe's drafter, numbered past the target's layers."""

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = nemotron_h_mtp.NemotronHMTP.compute_logits(self, hidden_states)
        return mask_unused_vocab(logits, self.config.speechlm_output_vocab_size)
