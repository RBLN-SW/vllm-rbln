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

"""Gemma4 image and video metadata processing on the optimum model path."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    Gemma4AudioFeatureExtractor,
    Gemma4Config,
    Gemma4ImageProcessor,
    Gemma4Processor,
    Gemma4VideoProcessor,
    Gemma4VisionConfig,
    PreTrainedTokenizerFast,
)
from vllm.config import MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.utils import collect_ec_item_metadata
from vllm.entrypoints.chat_utils import MultiModalItemTracker
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.processing import InputProcessingContext
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs

from vllm_rbln.model_executor.models.optimum.gemma4 import (
    RBLNOptimumGemma4ForConditionalGeneration,
)


@pytest.fixture
def processor_context(monkeypatch):
    tokens = [
        "[UNK]",
        "<pad>",
        "<|image|>",
        "<boi>",
        "<eoi>",
        "<|video|>",
        "<|audio|>",
        "<boa>",
        "<eoa>",
        "00:00",
        "00:01",
        "01:02",
        "01:03",
    ]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(dict(zip(tokens, range(len(tokens)))), unk_token="[UNK]")
        ),
        unk_token="[UNK]",
        pad_token="<pad>",
        extra_special_tokens={
            "image_token": "<|image|>",
            "boi_token": "<boi>",
            "eoi_token": "<eoi>",
            "audio_token": "<|audio|>",
            "boa_token": "<boa>",
            "eoa_token": "<eoa>",
            "video_token": "<|video|>",
        },
    )
    tokenizer.backend_tokenizer.pre_tokenizer = WhitespaceSplit()
    hf_processor = Gemma4Processor(
        feature_extractor=Gemma4AudioFeatureExtractor(),
        image_processor=Gemma4ImageProcessor(),
        tokenizer=tokenizer,
        video_processor=Gemma4VideoProcessor(),
    )
    config = Gemma4Config(
        vision_config=Gemma4VisionConfig(),
        audio_config=None,
        image_token_id=2,
        boi_token_id=3,
        eoi_token_id=4,
        video_token_id=5,
    )
    mm_config = MultiModalConfig(limit_per_prompt={"image": 4, "video": 2})
    model_config = SimpleNamespace(
        model="gemma4-test",
        is_multimodal_model=True,
        hf_config=config,
        dtype=torch.float32,
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
        get_inputs_embeds_size=lambda: 16,
    )
    monkeypatch.setattr(
        InputProcessingContext, "get_hf_processor", lambda *a, **kw: hf_processor
    )
    return InputProcessingContext(model_config, tokenizer)


@pytest.mark.parametrize("budget", [70, 140, 280, 560, 1120])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "media, frame_counts",
    [("image", (0, 0)), ("video", (1, 1)), ("video", (2, 3)), ("mixed", (2, 3))],
    ids=["image", "video-equal", "video-ragged", "mixed"],
)
def test_ec_metadata_preserves_prompt_without_media_processing(
    processor_context, monkeypatch, budget, nested, media, frame_counts
):
    ctx = processor_context
    factory = RBLNOptimumGemma4ForConditionalGeneration._processor_factory
    info = factory.info(ctx)
    producer = factory.processor(info, factory.dummy_inputs(info))
    mm_data = {}
    if media in ("image", "mixed"):
        mm_data["image"] = [Image.new("RGB", (640, 384)), Image.new("RGB", (144, 720))]
    if media in ("video", "mixed"):
        mm_data["video"] = [
            (
                np.zeros((frame_counts[0], 144, 720, 3), dtype=np.uint8),
                {"fps": 2, "frames_indices": [0, 124][: frame_counts[0]]},
            ),
            (
                np.zeros((frame_counts[1], 384, 640, 3), dtype=np.uint8),
                {"fps": 2, "frames_indices": [0, 3, 126][: frame_counts[1]]},
            ),
        ]
    kwargs = {"max_soft_tokens": budget}
    if nested:
        kwargs = {"images_kwargs": kwargs}
    uuids = {modality: [f"{modality}-a", f"{modality}-b"] for modality in mm_data}
    prompt = {
        "image": [0, 2, 0, 2, 0],
        "video": [0, 5, 0, 5, 0],
        "mixed": [0, 2, 5, 0, 2, 5, 0],
    }[media]
    cache = MultiModalProcessorOnlyCache(ctx.model_config)
    encoded = producer.apply(
        ProcessorInputs(
            prompt, info.parse_mm_data(mm_data), uuids, kwargs, cache=cache
        ),
        TimingContext(enabled=False),
    )
    with patch.object(
        InputProcessingContext,
        "call_hf_processor",
        side_effect=AssertionError("Cache hit must not process media"),
    ):
        cached = producer.apply(
            ProcessorInputs(
                prompt, info.parse_mm_data(mm_data), uuids, kwargs, cache=cache
            ),
            TimingContext(enabled=False),
        )
    assert cached["prompt_token_ids"] == encoded["prompt_token_ids"]
    assert cached["mm_placeholders"] == encoded["mm_placeholders"]
    if "image" in mm_data:
        counts = [
            item["image_num_tokens"].data.item()
            for item in encoded["mm_kwargs"]["image"]
        ]
        assert counts == [
            p.get_num_embeds() for p in encoded["mm_placeholders"]["image"]
        ]
    features = [
        MultiModalFeatureSpec(
            data=item, modality=modality, identifier=mm_hash, mm_position=position
        )
        for modality in mm_data
        for item, mm_hash, position in zip(
            cached["mm_kwargs"][modality],
            encoded["mm_hashes"][modality],
            encoded["mm_placeholders"][modality],
        )
    ]
    ec_items = collect_ec_item_metadata(
        features,
        SimpleNamespace(fields_for=producer.data_parser.placeholder_metadata_fields),
    )

    ctx.model_config.multimodal_config.allow_missing_mm_embeddings = True
    ctx.model_config.multimodal_config.enable_mm_embeds = True
    consumer_info = factory.info(ctx)
    consumer = factory.processor(consumer_info, factory.dummy_inputs(consumer_info))
    call_hf = Mock(side_effect=AssertionError("Consumer must not process media"))
    monkeypatch.setattr(InputProcessingContext, "call_hf_processor", call_hf)
    tracker = MultiModalItemTracker(ctx.model_config)
    tracker.model_cls = RBLNOptimumGemma4ForConditionalGeneration
    tracker.mm_processor = consumer
    parser = tracker.create_parser()
    for feature in features:
        metadata = ec_items[feature.identifier]["metadata"]
        item_index = encoded["mm_hashes"][feature.modality].index(feature.identifier)
        parse_embeds = (
            parser.parse_image_embeds
            if feature.modality == "image"
            else parser.parse_video_embeds
        )
        parse_embeds(metadata, uuids[feature.modality][item_index])
    media_data, media_uuids = tracker.resolve_items()
    assert media_uuids == uuids
    decoded = consumer.apply(
        ProcessorInputs(
            prompt,
            consumer_info.parse_mm_data(media_data),
            uuids,
            kwargs,
        ),
        TimingContext(enabled=False),
    )

    assert decoded["prompt_token_ids"] == encoded["prompt_token_ids"]
    assert decoded["mm_placeholders"] == encoded["mm_placeholders"]
    assert decoded["mm_hashes"] == encoded["mm_hashes"]
    for items in decoded["mm_kwargs"].values():
        assert all(
            "pixel_values" not in item and "pixel_values_videos" not in item
            for item in items
        )
    call_hf.assert_not_called()


@pytest.mark.parametrize(
    "modality, metadata",
    [
        ("image", {"image_num_tokens": torch.tensor([[70]])}),
        (
            "video",
            {
                "video_num_soft_tokens": torch.tensor([[70]]),
                "video_timestamps": torch.tensor([[0.0]]),
            },
        ),
    ],
)
def test_metadata_requires_an_ec_consumer(processor_context, modality, metadata):
    info = RBLNOptimumGemma4ForConditionalGeneration._processor_factory.info(
        processor_context
    )
    with pytest.raises(ValueError, match="requires an EC consumer"):
        info.get_data_parser().parse_mm_data({modality: metadata})


@pytest.mark.parametrize("counts", [None, 70, [[0]], [[-1]], [[1.5]], [70], [[70, 63]]])
def test_invalid_image_metadata_is_rejected(processor_context, counts):
    mm_config = processor_context.model_config.multimodal_config
    mm_config.allow_missing_mm_embeddings = True
    info = RBLNOptimumGemma4ForConditionalGeneration._processor_factory.info(
        processor_context
    )
    data = {} if counts is None else {"image_num_tokens": torch.tensor(counts)}
    with pytest.raises(ValueError, match="positive integer counts"):
        info.get_data_parser().parse_mm_data({"image": data})


@pytest.mark.parametrize(
    "counts, timestamps",
    [
        ([0], [0.0]),
        ([-1], [0.0]),
        ([1.5], [0.0]),
        ([True], [0.0]),
        ([], []),
        ([70, 63], [0.0]),
        ([[70]], [[0.0]]),
        ([70], [-1.0]),
        ([70], [float("nan")]),
        ([70], [float("inf")]),
        ([70], [False]),
    ],
)
def test_invalid_video_metadata_is_rejected(processor_context, counts, timestamps):
    processor_context.model_config.multimodal_config.allow_missing_mm_embeddings = True
    info = RBLNOptimumGemma4ForConditionalGeneration._processor_factory.info(
        processor_context
    )
    with pytest.raises(ValueError, match="matching nonempty frame vectors"):
        info.parse_mm_data(
            {
                "video": {
                    "video_num_soft_tokens": torch.tensor([counts]),
                    "video_timestamps": torch.tensor([timestamps]),
                }
            }
        )


@pytest.mark.parametrize("missing", ["video_num_soft_tokens", "video_timestamps"])
def test_incomplete_video_metadata_is_rejected(processor_context, missing):
    processor_context.model_config.multimodal_config.allow_missing_mm_embeddings = True
    info = RBLNOptimumGemma4ForConditionalGeneration._processor_factory.info(
        processor_context
    )
    metadata = {
        "video_num_soft_tokens": torch.tensor([[70]]),
        "video_timestamps": torch.tensor([[0.0]]),
    }
    del metadata[missing]
    with pytest.raises(ValueError, match="should contain the fields"):
        info.parse_mm_data({"video": metadata})
