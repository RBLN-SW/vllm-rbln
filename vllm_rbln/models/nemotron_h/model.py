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

from itertools import islice

import torch
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.models import (
    nemotron3_5_transcribe,
    nemotron_h,
    nemotron_h_mtp,
)
from vllm.sequence import IntermediateTensors

from vllm_rbln.model_executor.layers.attention import RBLNAttention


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
    nemotron3_5_transcribe.Nemotron3_5TranscribeForConditionalGeneration
):
    """Nemotron-3.5-Transcribe's language model on RBLN; the audio tower has no
    RBLN implementation. Upstream sizes the Mamba state with upstream's
    Nemotron-H class, so it is sized with the RBLN one here."""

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


class Nemotron3_5TranscribeMTP(
    NemotronHMTP, nemotron3_5_transcribe.Nemotron3_5TranscribeMTP
):
    """Nemotron-3.5-Transcribe's drafter, numbered past the target's layers."""

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = nemotron_h_mtp.NemotronHMTP.compute_logits(self, hidden_states)
        return mask_unused_vocab(logits, self.config.speechlm_output_vocab_size)
