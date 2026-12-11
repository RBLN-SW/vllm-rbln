# Copyright 2025 Rebellions Inc. All rights reserved.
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
import torch
import torch.nn.functional as F
from vllm.model_executor.models import ModelRegistry
from vllm.model_executor.models.gemma4_mm import (
    Gemma4DummyInputsBuilder,
    Gemma4ForConditionalGeneration,
    Gemma4ImageInputs,
    Gemma4ImagePixelInputs,
    Gemma4VideoInputs,
)
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.multimodal import MULTIMODAL_REGISTRY

from .gemma3 import RBLNOptimumGemma3ForConditionalGeneration
from .gemma4_processing import RBLNGemma4MultiModalProcessor, RBLNGemma4ProcessingInfo


@MULTIMODAL_REGISTRY.register_processor(
    RBLNGemma4MultiModalProcessor,
    info=RBLNGemma4ProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)
class RBLNOptimumGemma4ForConditionalGeneration(
    RBLNOptimumGemma3ForConditionalGeneration
):
    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality in ("image_embeds", "video_embeds"):
            modality = modality.removesuffix("_embeds")
        return Gemma4ForConditionalGeneration.get_placeholder_str(modality, i)

    def _image_token_id(self) -> int:
        # Gemma4Config names the image placeholder `image_token_id`
        # (Gemma3Config uses `image_token_index`, the base-class default).
        return self.model.config.image_token_id

    def _multimodal_token_type_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        # The base implementation already marks image tokens as type 1.
        token_type_ids = super()._multimodal_token_type_ids(input_ids)
        video_token_id = self.model.config.video_token_id
        token_type_ids[input_ids == video_token_id] = 2
        return token_type_ids

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if is_multimodal is None:
            is_multimodal = self._multimodal_token_type_ids(input_ids) != 0
        return super().embed_input_ids(
            input_ids, multimodal_embeddings, is_multimodal=is_multimodal
        )

    def _vision_token_counts(self, pixel_position_ids: torch.Tensor) -> torch.Tensor:
        # The pooler averages each k**2 patch block into one soft token.
        k2 = self.model.config.vision_config.pooling_kernel_size**2
        valid_patches = (pixel_position_ids != -1).any(dim=-1).sum(dim=-1)
        return valid_patches // k2

    def _process_image_input(
        self, image_input: Gemma4ImageInputs
    ) -> list[torch.Tensor]:
        assert image_input["type"] == "pixel_values"
        pixel_values = image_input["pixel_values"]
        pixel_position_ids = image_input["pixel_position_ids"]
        image_embeds = self.model.get_image_features(
            pixel_values=pixel_values, pixel_position_ids=pixel_position_ids
        )
        return list(
            image_embeds.split(self._vision_token_counts(pixel_position_ids).tolist())
        )

    def _process_video_input(
        self, video_input: Gemma4VideoInputs
    ) -> list[torch.Tensor]:
        pixel_values = video_input["pixel_values_videos"]
        pixel_position_ids = video_input["pixel_position_ids_videos"]
        frame_counts = video_input["video_frame_counts"].tolist()
        frame_token_counts = self._vision_token_counts(pixel_position_ids)
        video_token_counts = [
            int(counts.sum()) for counts in frame_token_counts.split(frame_counts)
        ]

        patch_buckets = self.model.rbln_config.vision_tower.get_max_patches()
        num_patches = pixel_values.shape[1]
        bucket = min(
            (size for size in patch_buckets if size >= num_patches),
            default=None,
        )
        if bucket is None:
            raise ValueError(
                f"Video frames require {num_patches} patches, but the largest "
                f"compiled vision bucket only holds {max(patch_buckets)}."
            )
        # Image-only artifacts can encode frames using a larger vision bucket.
        if pad := bucket - num_patches:
            pixel_values = F.pad(pixel_values, (0, 0, 0, pad))
            pixel_position_ids = F.pad(pixel_position_ids, (0, 0, 0, pad), value=-1)
        video_embeds = self.model.get_image_features(
            pixel_values=pixel_values, pixel_position_ids=pixel_position_ids
        )
        return list(video_embeds.split(video_token_counts))

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        embeddings: list[torch.Tensor] = []
        for input_key, value in kwargs.items():
            if input_key == "pixel_values" and image_input is not None:
                embeddings.extend(self._process_image_input(image_input))
            elif input_key == "pixel_values_videos" and value is not None:
                if self.model.config.video_token_id is None:
                    raise ValueError(
                        "Gemma4 video inputs require a configured video_token_id."
                    )
                video_input = Gemma4VideoInputs(
                    pixel_values_videos=value,
                    pixel_position_ids_videos=kwargs.get("pixel_position_ids_videos"),
                    video_frame_counts=kwargs.get("video_frame_counts"),
                )
                embeddings.extend(self._process_video_input(video_input))
        return embeddings

    def _parse_and_validate_image_input(
        self, **kwargs: object
    ) -> Gemma4ImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        pixel_position_ids = kwargs.pop("pixel_position_ids", None)
        image_embeds = kwargs.pop("image_embeds", None)
        assert image_embeds is None, "Gemma4 does not support image_embeds."
        if pixel_values is None:
            return None
        return Gemma4ImagePixelInputs(
            pixel_values=pixel_values,
            pixel_position_ids=pixel_position_ids,
        )


def register_gemma4_model() -> None:
    """Use the optimum Gemma4 model for frontend processing and execution."""
    ModelRegistry.register_model(
        "Gemma4ForConditionalGeneration", RBLNOptimumGemma4ForConditionalGeneration
    )
