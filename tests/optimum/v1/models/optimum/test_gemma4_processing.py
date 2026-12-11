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

"""Gemma4 image metadata processing on the optimum model path."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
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
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.processing import InputProcessingContext
from vllm.multimodal.processing.context import TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs

from vllm_rbln.model_executor.models.optimum.gemma4 import (
    RBLNOptimumGemma4ForConditionalGeneration,
)


@pytest.fixture
def image_processor_context(monkeypatch):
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
        },
    )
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
    )
    mm_config = MultiModalConfig(limit_per_prompt={"image": 4})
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
def test_ec_image_metadata_preserves_prompt_without_image_processing(
    image_processor_context, monkeypatch, budget, nested
):
    ctx = image_processor_context
    factory = RBLNOptimumGemma4ForConditionalGeneration._processor_factory
    info = factory.info(ctx)
    producer = factory.processor(info, factory.dummy_inputs(info))
    images = [Image.new("RGB", (640, 384)), Image.new("RGB", (144, 720))]
    kwargs = {"max_soft_tokens": budget}
    if nested:
        kwargs = {"images_kwargs": kwargs}
    uuids = {"image": ["image-a", "image-b"]}
    prompt = [0, 2, 0, 2, 0]
    encoded = producer.apply(
        ProcessorInputs(prompt, info.parse_mm_data({"image": images}), uuids, kwargs),
        TimingContext(enabled=False),
    )
    counts = [
        item["image_num_tokens"].data.item() for item in encoded["mm_kwargs"]["image"]
    ]
    assert counts == [p.get_num_embeds() for p in encoded["mm_placeholders"]["image"]]
    features = [
        MultiModalFeatureSpec(
            data=item, modality="image", identifier=mm_hash, mm_position=position
        )
        for item, mm_hash, position in zip(
            encoded["mm_kwargs"]["image"],
            encoded["mm_hashes"]["image"],
            encoded["mm_placeholders"]["image"],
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
    call_hf = Mock(side_effect=AssertionError("Consumer must not process images"))
    monkeypatch.setattr(InputProcessingContext, "call_hf_processor", call_hf)
    tracker = MultiModalItemTracker(ctx.model_config)
    tracker.model_cls = RBLNOptimumGemma4ForConditionalGeneration
    tracker.mm_processor = consumer
    parser = tracker.create_parser()
    for feature, image_uuid in zip(features, uuids["image"]):
        parser.parse_image_embeds(ec_items[feature.identifier]["metadata"], image_uuid)
    image_data, image_uuids = tracker.resolve_items()
    assert image_uuids == uuids
    decoded = consumer.apply(
        ProcessorInputs(
            prompt,
            consumer_info.parse_mm_data(image_data),
            uuids,
            kwargs,
        ),
        TimingContext(enabled=False),
    )

    assert decoded["prompt_token_ids"] == encoded["prompt_token_ids"]
    assert decoded["mm_placeholders"] == encoded["mm_placeholders"]
    assert decoded["mm_hashes"] == encoded["mm_hashes"]
    assert all("pixel_values" not in item for item in decoded["mm_kwargs"]["image"])
    call_hf.assert_not_called()


def test_image_metadata_requires_an_ec_consumer(image_processor_context):
    info = RBLNOptimumGemma4ForConditionalGeneration._processor_factory.info(
        image_processor_context
    )
    with pytest.raises(ValueError, match="requires an EC consumer"):
        info.get_data_parser().parse_mm_data(
            {"image": {"image_num_tokens": torch.tensor([70])}}
        )


@pytest.mark.parametrize("counts", [None, 70, [[0]], [[-1]], [[1.5]], [70], [[70, 63]]])
def test_invalid_image_metadata_is_rejected(image_processor_context, counts):
    mm_config = image_processor_context.model_config.multimodal_config
    mm_config.allow_missing_mm_embeddings = True
    info = RBLNOptimumGemma4ForConditionalGeneration._processor_factory.info(
        image_processor_context
    )
    data = {} if counts is None else {"image_num_tokens": torch.tensor(counts)}
    with pytest.raises(ValueError, match="positive integer counts"):
        info.get_data_parser().parse_mm_data({"image": data})
