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
"""Unit tests for Gemma3's hybrid-attention per-request state wiring.

Gemma3's slot in the sliding-window cache comes from the scheduler as
``ModelInputForRBLN.cache_slot_ids``, like the other local-cache models. What
stays model-side is the state the prefill graph produces: the padded cache
length and the attention mask, recorded at prefill and replayed (with the new
token position enabled) on every decode step. No hardware needed.
"""

import types

import torch
from optimum.rbln import RBLNGemma4VisionModelConfig

from vllm_rbln.model_executor.models.optimum.model_input import ModelInputForRBLN
from vllm_rbln.model_executor.models.optimum.gemma3 import (
    MultimodalHybridAttentionStateManager,
)
from vllm_rbln.model_executor.models.optimum.gemma3 import (
    RBLNOptimumGemma3ForConditionalGeneration as Gemma3,
)
from vllm_rbln.model_executor.models.optimum.gemma4 import (
    RBLNOptimumGemma4ForConditionalGeneration as Gemma4,
)


def _bare_gemma3(max_batch_size: int) -> Gemma3:
    # Uninitialised instance: we only drive forward(), which needs a few plain
    # attributes (no nn.Module / hardware init).
    obj = Gemma3.__new__(Gemma3)
    obj.decoder_batch_size = max_batch_size
    obj.use_multiple_decoder = False
    obj.attention_manager = MultimodalHybridAttentionStateManager()
    obj._image_token_id = lambda: 999
    return obj


def test_forward_prefill_passes_slot_and_records_graph_state():
    # Prefill forwards the scheduler-assigned slot to the graph unchanged and
    # records the graph's outputs (padded cache length, attention mask) for
    # this request's decode steps.
    obj = _bare_gemma3(max_batch_size=2)

    passed = {}
    graph_mask = torch.tensor([[1, 1, 1, 0, 0]])

    def fake_prefill(**kw):
        passed.update(kw)
        return types.SimpleNamespace(
            logits=torch.zeros(1, 1),
            attention_mask=graph_mask,
            padded_cache_lengths=2,
        )

    obj.model = types.SimpleNamespace(
        language_model=types.SimpleNamespace(prefill_decoder=fake_prefill)
    )

    model_input = types.SimpleNamespace(
        is_prompt=True,
        running_requests_ids=["A"],
        input_tokens=torch.tensor([[11, 12, 13]]),
        input_positions=torch.tensor([[0, 1, 2]], dtype=torch.int32),
        block_tables=torch.tensor([10], dtype=torch.int16),
        inputs_embeds=torch.zeros(1, 3, 4),
        cache_slot_ids=torch.tensor([1], dtype=torch.int16),
    )
    obj.forward(model_input)

    assert torch.equal(
        passed["local_block_tables"], torch.tensor([1], dtype=torch.int16)
    )
    # No PAD tokens in the prompt -> all-ones prompt mask.
    assert torch.equal(passed["attention_mask"], torch.ones(3, dtype=torch.int64))
    entry = obj.attention_manager.table["A"]
    assert entry.pad_len == 2
    assert torch.equal(entry.attention_mask, graph_mask)


def test_forward_decode_wires_state_by_running_order():
    # Decode looks the recorded state up in running order, offsets each
    # cache_position by the request's pad_len, enables the new token position
    # in its mask row, and writes the updated mask back for the next step.
    obj = _bare_gemma3(max_batch_size=2)
    obj.attention_manager.add(
        "A", pad_len=2, attention_mask=torch.tensor([[1, 1, 0, 0, 0, 0]])
    )
    obj.attention_manager.add(
        "B", pad_len=0, attention_mask=torch.tensor([[1, 1, 1, 0, 0, 0]])
    )

    recorded = {}

    def fake_decoder(**kw):
        recorded.update(kw)
        return types.SimpleNamespace(logits=torch.zeros(2, 1))

    obj.model = types.SimpleNamespace(
        language_model=types.SimpleNamespace(decoders={2: fake_decoder})
    )

    model_input = types.SimpleNamespace(
        is_prompt=False,
        running_requests_ids=["B", "A"],  # reversed vs slot order
        padded_batch_size=2,
        input_tokens=torch.tensor([[201], [200]]),
        input_positions=torch.tensor([[3], [2]], dtype=torch.int32),
        block_tables=torch.tensor([[10], [11]], dtype=torch.int16),
        cache_slot_ids=torch.tensor([[1], [0]], dtype=torch.int16),
    )
    obj.forward(model_input)

    # The runner-padded slot ids reach the graph unchanged.
    assert torch.equal(
        recorded["local_block_tables"], torch.tensor([[1], [0]], dtype=torch.int16)
    )
    # position_ids are the raw positions; cache_position adds each pad_len
    # (B: 3+0, A: 2+2).
    assert torch.equal(
        recorded["position_ids"], torch.tensor([[3], [2]], dtype=torch.int32)
    )
    assert torch.equal(
        recorded["cache_position"], torch.tensor([[3], [4]], dtype=torch.int32)
    )
    # Each mask row gets its new token position enabled...
    assert torch.equal(
        recorded["attention_mask"],
        torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 0]]),
    )
    # ...and is written back for the next step.
    table = obj.attention_manager.table
    assert torch.equal(table["B"].attention_mask, torch.tensor([[1, 1, 1, 1, 0, 0]]))
    assert torch.equal(table["A"].attention_mask, torch.tensor([[1, 1, 0, 0, 1, 0]]))


def test_gemma4_video_frames_and_image_reach_prefill_in_prompt_order():
    obj = Gemma4.__new__(Gemma4)
    obj.attention_manager = MultimodalHybridAttentionStateManager()
    passed = {}

    def encode(pixel_values, pixel_position_ids):
        assert pixel_values.shape[1] == 4
        valid = (pixel_position_ids != -1).any(dim=-1)
        return pixel_values[valid]

    def prefill(**kwargs):
        passed.update(kwargs)
        return types.SimpleNamespace(
            logits=None, padded_cache_lengths=0, attention_mask=None
        )

    obj.model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            image_token_id=6,
            video_token_id=8,
            vision_config=types.SimpleNamespace(pooling_kernel_size=1),
        ),
        rbln_config=types.SimpleNamespace(
            vision_tower=RBLNGemma4VisionModelConfig(
                max_soft_tokens=[8, 4], pooling_kernel_size=1
            )
        ),
        vocab_size=8,
        get_input_embeddings=lambda: torch.nn.Embedding.from_pretrained(
            torch.arange(8, dtype=torch.float32).unsqueeze(1)
        ),
        get_image_features=encode,
        language_model=types.SimpleNamespace(prefill_decoder=prefill),
    )
    items = obj.embed_multimodal(
        pixel_values_videos=torch.tensor(
            [[[10.0], [11.0]], [[12.0], [99.0]], [[13.0], [14.0]]]
        ),
        pixel_position_ids_videos=torch.tensor(
            [[[0, 0], [1, 0]], [[0, 0], [-1, -1]], [[0, 0], [1, 0]]]
        ),
        video_frame_counts=torch.tensor([2, 1]),
        pixel_values=torch.tensor([[[15.0], [99.0], [99.0], [99.0]]]),
        pixel_position_ids=torch.tensor([[[0, 0], [-1, -1], [-1, -1], [-1, -1]]]),
    )
    assert [item.squeeze(-1).tolist() for item in items] == [
        [10, 11, 12],
        [13, 14],
        [15],
    ]

    tokens = torch.tensor([[1, 8, 8, 2, 8, 3, 8, 8, 4, 6, 5]])
    model_input = ModelInputForRBLN(
        input_tokens=tokens,
        input_positions=torch.arange(tokens.shape[1], dtype=torch.int32).unsqueeze(0),
        block_tables=torch.tensor([0], dtype=torch.int16),
        running_requests_ids=["A"],
        padded_batch_size=1,
        batch_rows=slice(0, 1),
        is_prompt=True,
        mm_embeds=items,
        is_mm_embed=(tokens == 8) | (tokens == 6),
        cache_slot_ids=torch.tensor([0], dtype=torch.int16),
    )
    obj.forward(obj.build_prefill_forward_inputs(model_input))
    assert passed["token_type_ids"].tolist() == [[0, 2, 2, 0, 2, 0, 2, 2, 0, 1, 0]]
    assert passed["inputs_embeds"].squeeze(-1).tolist() == [
        [1, 10, 11, 2, 12, 3, 13, 14, 4, 15, 5]
    ]
