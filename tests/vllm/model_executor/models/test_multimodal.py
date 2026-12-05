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

import pytest
import torch
from torch import nn

from vllm_rbln.model_executor.models import glm5_next, minimax_m3, muse_glimmer, qwen3_5
from vllm_rbln.model_executor.models.multimodal import compile_vision_encoder


@pytest.mark.parametrize(
    "model_cls",
    [
        qwen3_5.RBLNQwen3_5ForConditionalGeneration,
        glm5_next.RBLNGlm5NextForConditionalGeneration,
        minimax_m3.RBLNMiniMaxM3SparseForConditionalGeneration,
        muse_glimmer.RBLNMuseGlimmerForConditionalGeneration,
    ],
)
def test_prefill_merges_cache_rows_in_model_forward(monkeypatch, model_cls):
    class TextModel(nn.Module):
        def embed_input_ids(self, ids):
            return ids.unsqueeze(-1).float().expand(-1, -1, 2)

        def forward(self, input_ids, positions, intermediate_tensors, inputs_embeds):
            assert input_ids is None
            return inputs_embeds

    class FirstRank:
        is_first_rank = True

    monkeypatch.setattr(minimax_m3, "get_pp_group", FirstRank)
    monkeypatch.setattr(muse_glimmer, "get_pp_group", FirstRank)
    monkeypatch.setattr(
        qwen3_5.Qwen3_5ForConditionalGeneration, "forward", TextModel.forward
    )
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    text = TextModel()
    if model_cls in (
        qwen3_5.RBLNQwen3_5ForConditionalGeneration,
        minimax_m3.RBLNMiniMaxM3SparseForConditionalGeneration,
    ):
        model.language_model = text
    else:
        model.model = text
    if model_cls is glm5_next.RBLNGlm5NextForConditionalGeneration:
        model.embed_input_ids = text.embed_input_ids

    embeds = model(
        torch.tensor([[1, 2, 3]]),
        None,
        mm_embeds=torch.tensor([[8.0, 9.0], [6.0, 7.0]]),
        mm_cache_rows=torch.tensor([[1, -1, 0]], dtype=torch.int32),
    )
    torch.testing.assert_close(
        embeds, torch.tensor([[[6.0, 7.0], [2.0, 2.0], [8.0, 9.0]]])
    )


def test_image_padding_preserves_the_video_encoder_output_shape():
    encoder = compile_vision_encoder(
        nn.Identity(),
        lambda module: module,
        specs_by_bucket={},
        device="cpu",
        dtype=torch.float32,
        image_output_rows=4,
        has_video=True,
    )
    frame = torch.ones((2, 3))
    torch.testing.assert_close(encoder.encoder(frame), frame)
    torch.testing.assert_close(
        encoder.image_encoder(frame), torch.cat((frame, torch.zeros_like(frame)))
    )
