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

from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_rbln.model_executor.models.optimum.model_input import ModelInputForRBLN
from vllm_rbln.model_executor.models.optimum.paligemma import (
    RBLNOptimumPaliGemmaForConditionalGeneration as PaliGemma,
)


def test_decode_attention_mask_uses_compiled_decoder_dtype():
    decoder = Mock(return_value=SimpleNamespace(logits=torch.zeros(1, 1, 4)))
    model = PaliGemma.__new__(PaliGemma)
    model.model = SimpleNamespace(
        language_model=SimpleNamespace(decoders={1: decoder}),
        rbln_config=SimpleNamespace(
            dtype=torch.float16,
            language_model=SimpleNamespace(dtype=torch.bfloat16, max_seq_len=4),
        ),
    )
    model_input = ModelInputForRBLN(
        input_tokens=torch.tensor([[1]]),
        input_positions=torch.tensor([[1]], dtype=torch.int32),
        block_tables=torch.tensor([[0]], dtype=torch.int16),
        running_requests_ids=["request"],
        padded_batch_size=1,
        batch_rows=slice(0, 1),
    )

    model.forward(model_input)

    decoder.assert_called_once()
    torch.testing.assert_close(
        decoder.call_args.kwargs["attention_mask"],
        torch.tensor([[1, 1, 0, 0]], dtype=torch.bfloat16),
    )
