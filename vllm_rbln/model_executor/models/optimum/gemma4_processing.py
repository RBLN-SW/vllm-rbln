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

"""Gemma4 image and video placeholder metadata for the optimum model path."""

from typing import Any

import torch
from vllm.model_executor.models.gemma4_mm import (
    Gemma4MultiModalProcessor,
    Gemma4ProcessingInfo,
)
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import DictEmbeddingItems, MultiModalDataParser
from vllm.multimodal.processing import PromptReplacement, PromptUpdateDetails


class RBLNGemma4MultiModalDataParser(MultiModalDataParser):
    """Parse image and video placeholder metadata on EC consumers."""

    embedding_fields = {
        "image": {"image_num_tokens": "metadata"},
        "video": {
            "video_num_soft_tokens": "metadata",
            "video_timestamps": "metadata",
        },
    }

    def _parse_image_data(self, data):
        if not isinstance(data, dict):
            return super()._parse_image_data(data)
        if not self.allow_missing_mm_embeddings:
            raise ValueError("Gemma4 image metadata requires an EC consumer.")
        counts = data.get("image_num_tokens")
        if (
            not isinstance(counts, torch.Tensor)
            or counts.ndim != 2
            or counts.shape[1] != 1
            or counts.dtype not in (torch.int32, torch.int64)
            or (counts <= 0).any()
        ):
            raise ValueError(
                "image_num_tokens must contain positive integer counts "
                "with shape [N, 1]."
            )
        return DictEmbeddingItems(
            data,
            modality="image",
            required_fields=self.placeholder_metadata_fields("image"),
            fields_factory=lambda _: {
                "image_num_tokens": MultiModalFieldConfig.batched(
                    "image", keep_on_cpu=True
                )
            },
        )

    def _parse_video_data(self, data):
        if not isinstance(data, dict):
            return super()._parse_video_data(data)
        if not self.allow_missing_mm_embeddings:
            raise ValueError("Gemma4 video metadata requires an EC consumer.")
        fields = self.placeholder_metadata_fields("video")
        items = DictEmbeddingItems(
            data,
            modality="video",
            required_fields=fields,
            fields_factory=lambda _: {
                key: MultiModalFieldConfig.batched("video", keep_on_cpu=True)
                for key in fields
            },
        )
        for item in items:
            counts = torch.as_tensor(item["video_num_soft_tokens"])
            timestamps = torch.as_tensor(item["video_timestamps"])
            if (
                counts.ndim != 1
                or counts.numel() == 0
                or counts.dtype not in (torch.int32, torch.int64)
                or (counts <= 0).any()
                or timestamps.shape != counts.shape
                or timestamps.dtype == torch.bool
                or timestamps.is_complex()
                or not torch.isfinite(timestamps).all()
                or (timestamps < 0).any()
            ):
                raise ValueError(
                    "video_num_soft_tokens and video_timestamps must contain "
                    "matching nonempty frame vectors of positive integer counts "
                    "and finite nonnegative timestamps."
                )
        return items


class RBLNGemma4ProcessingInfo(Gemma4ProcessingInfo):
    """Expose image and video placeholder fields to the EC metadata resolver."""

    def get_data_parser(self) -> MultiModalDataParser:
        kwargs: dict[str, Any] = {
            "video_needs_metadata": True,
            "allow_missing_mm_embeddings": self.allow_missing_mm_embeddings,
        }
        if self.get_hf_config().audio_config is not None:
            kwargs["target_sr"] = (
                self.get_hf_processor().feature_extractor.sampling_rate
            )
        return RBLNGemma4MultiModalDataParser(**kwargs)


class RBLNGemma4MultiModalProcessor(Gemma4MultiModalProcessor):
    """Publish image and video metadata and consume it without processing pixels."""

    def _apply_hf_processor_main(self, mm_items, hf_kwargs):
        processed = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        if "pixel_position_ids" in processed:
            positions = processed["pixel_position_ids"]
            pool = self.info.get_hf_config().vision_config.pooling_kernel_size
            # Chat API metadata arrays keep a one-element axis per image.
            processed["image_num_tokens"] = (
                (positions != -1).any(dim=-1).sum(dim=-1) // (pool * pool)
            ).unsqueeze(-1)
        return processed

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        fields = dict(super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs))
        if "image_num_tokens" in hf_inputs:
            fields["image_num_tokens"] = MultiModalFieldConfig.batched(
                "image", keep_on_cpu=True
            )
        for key in RBLNGemma4MultiModalDataParser.placeholder_metadata_fields("video"):
            if key in hf_inputs:
                fields[key] = MultiModalFieldConfig.batched("video", keep_on_cpu=True)
        return fields

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        updates = super()._get_prompt_updates(
            mm_items, hf_processor_mm_kwargs, out_mm_kwargs
        )
        if not isinstance(mm_items.get("image"), DictEmbeddingItems):
            return updates

        config = self.info.get_hf_config()
        image_token_id = self.info.get_hf_processor().image_token_id

        def get_replacement(item_idx):
            count = int(
                out_mm_kwargs["image"][item_idx]["image_num_tokens"].data.item()
            )
            tokens = (
                [config.boi_token_id] + [image_token_id] * count + [config.eoi_token_id]
            )
            return PromptUpdateDetails.select_token_id(tokens, image_token_id)

        return [
            PromptReplacement(
                modality="image", target=[image_token_id], replacement=get_replacement
            )
            if update.modality == "image"
            else update
            for update in updates
        ]
