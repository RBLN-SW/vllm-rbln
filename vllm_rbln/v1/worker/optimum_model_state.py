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

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from vllm.model_executor.models.interfaces import supports_transcription
from vllm.model_executor.models.interfaces_base import is_text_generation_model
from vllm.multimodal.utils import get_mm_features_in_window, group_and_batch_mm_kwargs
from vllm.v1.worker.cpu.encoder_runner import EncoderRunner
from vllm.v1.worker.cpu.rope import get_rope_state

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.models.interfaces import SupportsMultiModal
    from vllm.tasks import GenerationTask
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.cpu.encoder_cache import EncoderCache
    from vllm.v1.worker.cpu.rope import RopeState

    from vllm_rbln.model_executor.models.optimum.gemma3 import (
        MultimodalHybridAttentionStateManager,
    )
    from vllm_rbln.model_executor.models.optimum.model_base import (
        RBLNOptimumMultimodalMixin,
    )
    from vllm_rbln.model_executor.models.optimum.model_input import ModelInputForRBLN
    from vllm_rbln.v1.worker.optimum_input_batch import InputBatch


class OptimumModelState:
    def __init__(
        self,
        vllm_config: "VllmConfig",
        model: "torch.nn.Module",
        encoder_cache: "EncoderCache | None",
        device: "torch.device",
    ) -> None:
        from vllm_rbln.model_executor.models.optimum.gemma3 import (
            RBLNOptimumGemma3ForConditionalGeneration,
        )

        self.model = model
        self.encoder_cache = encoder_cache
        self.is_encoder_decoder = vllm_config.model_config.is_encoder_decoder
        self.encoder_runner: EncoderRunner | None = None
        self.rope_state: RopeState | None = None
        self.attention_manager: MultimodalHybridAttentionStateManager | None = (
            model.attention_manager
            if not vllm_config.is_mm_encoder_only
            and isinstance(model, RBLNOptimumGemma3ForConditionalGeneration)
            else None
        )
        if encoder_cache is None or self.is_encoder_decoder:
            return

        model_config = vllm_config.model_config
        scheduler_config = vllm_config.scheduler_config
        # Positions feed only the language model, which an encoder-only
        # instance does not load.
        if not vllm_config.is_mm_encoder_only:
            self.rope_state = get_rope_state(
                model_config,
                model,
                max_num_reqs=scheduler_config.max_num_seqs,
                max_num_tokens=scheduler_config.max_num_batched_tokens,
                max_model_len=model_config.max_model_len,
                device=device,
            )
        self.encoder_runner = EncoderRunner(
            model=cast("SupportsMultiModal", model),
            max_num_tokens=scheduler_config.max_num_batched_tokens,
            hidden_size=model_config.get_hidden_size(),
            encoder_cache=encoder_cache,
            dtype=model_config.dtype,
            device=device,
        )

    def get_supported_generation_tasks(self) -> tuple["GenerationTask", ...]:
        supported_tasks: list[GenerationTask] = []
        if is_text_generation_model(self.model):
            supported_tasks.append("generate")
        if supports_transcription(self.model):
            if self.model.supports_transcription_only:
                return ("transcription",)
            supported_tasks.append("transcription")
        return tuple(supported_tasks)

    def add_request(self, req_index: int, new_req_data: "NewRequestData") -> None:
        if self.rope_state is not None:
            self.rope_state.init_prefill_positions(
                req_index,
                self.model,
                new_req_data.prefill_token_ids,
                mm_features=new_req_data.mm_features,
            )

    def remove_request(self, req_id: str) -> None:
        if self.attention_manager is not None:
            self.attention_manager.pop(req_id)

    def execute_mm_encoder(
        self, scheduled_encoder_inputs: dict[str, list[int]]
    ) -> None:
        assert self.encoder_runner is not None and self.encoder_cache is not None
        mm_hashes, mm_kwargs = self.encoder_runner.prepare_mm_inputs(
            scheduled_encoder_inputs
        )
        if mm_kwargs:
            encoder_outputs = self.encoder_runner.execute_mm_encoder(mm_kwargs)
            self.encoder_cache.encoder_outputs.update(
                zip(mm_hashes, encoder_outputs, strict=True)
            )

    def gather_mm_embeddings(
        self, input_batch: "InputBatch"
    ) -> tuple[list["torch.Tensor"], "torch.Tensor"]:
        assert self.encoder_runner is not None
        return self.encoder_runner.gather_mm_embeddings(
            input_batch.req_ids,
            input_batch.num_tokens,
            input_batch.num_scheduled_tokens,
            input_batch.query_start_loc_np,
            input_batch.prefill_len_np,
            input_batch.num_computed_tokens_np,
        )

    def prepare_inputs(
        self,
        input_batch: "InputBatch",
        model_input: "ModelInputForRBLN",
    ) -> "ModelInputForRBLN":
        """Prepare the model-specific inputs in compiled graph row order."""
        if self.encoder_cache is None:
            return model_input

        if self.is_encoder_decoder:
            if not model_input.is_prompt:
                return model_input
            audio = self.encoder_cache.mm_features[input_batch.req_ids[0]]
            if len(audio) != 1 or audio[0].data is None:
                raise ValueError("Whisper requires one audio input per request.")
            # Audio positions belong to the encoder, independently of the
            # decoder prompt's token positions.
            _, _, audio_kwargs = next(
                group_and_batch_mm_kwargs(
                    [("audio", audio[0].data)], device=model_input.input_tokens.device
                )
            )
            return replace(model_input, multi_modal_kwargs=audio_kwargs)

        multimodal_model = cast("RBLNOptimumMultimodalMixin", self.model)
        if not model_input.is_prompt:
            if self.rope_state is not None:
                rows = model_input.batch_rows
                delta = self.rope_state.prefill_delta[input_batch.idx_mapping]
                mrope_positions = model_input.input_positions.new_zeros(
                    (self.rope_state.num_dims, *model_input.input_positions.shape),
                    dtype=torch.int64,
                )
                positions = model_input.input_positions[rows].to(torch.int64)
                mrope_positions[:, rows] = positions + delta.unsqueeze(1)
                model_input = replace(model_input, mrope_positions=mrope_positions)
            return multimodal_model.build_decode_forward_inputs(model_input)

        req_id = input_batch.req_ids[0]
        mm_features = self.encoder_cache.mm_features[req_id]
        start = int(model_input.input_positions[0, 0])
        end = start + input_batch.num_tokens
        if mm_features:
            # Encode only media overlapping the tokens forwarded to the graph.
            lo, hi = get_mm_features_in_window(mm_features, start, end)
            self.execute_mm_encoder({req_id: list(range(lo, hi))})
            mm_embeds, is_mm_embed = self.gather_mm_embeddings(input_batch)
            model_input = replace(
                model_input, mm_embeds=mm_embeds, is_mm_embed=is_mm_embed.unsqueeze(0)
            )

        if self.rope_state is not None:
            req_index = int(input_batch.idx_mapping_np[0])
            positions = self.rope_state.read_prefill_positions(req_index, end)
            model_input = replace(
                model_input,
                mrope_positions=positions[:, start:end].unsqueeze(1).to(torch.int64),
            )

        return multimodal_model.build_prefill_forward_inputs(model_input)
