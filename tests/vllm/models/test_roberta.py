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

"""The RBLN XLM-RoBERTa encoders."""

from types import SimpleNamespace

import pytest
from torch import nn

from vllm_rbln.model_executor.layers.attention import RBLNEncoderOnlyAttention
from vllm_rbln.models.roberta import model as rbln


@pytest.mark.parametrize(
    ("model_cls", "encoder_attr"),
    [
        (rbln.RobertaEmbeddingModel, "model"),
        (rbln.RobertaForSequenceClassification, "roberta"),
    ],
)
def test_every_encoder_layer_takes_the_rbln_attention(
    monkeypatch, model_cls, encoder_attr
):
    def module(**attrs):
        built = nn.Module()
        for key, value in attrs.items():
            setattr(built, key, value)
        return built

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        layers = [
            module(attention=SimpleNamespace(self=SimpleNamespace(attn=module())))
            for _ in range(2)
        ]
        setattr(self, encoder_attr, module(encoder=SimpleNamespace(layer=layers)))

    monkeypatch.setattr(model_cls.__mro__[1], "__init__", upstream_init)
    layers = getattr(model_cls(vllm_config=None), encoder_attr).encoder.layer

    assert all(
        type(layer.attention.self.attn) is RBLNEncoderOnlyAttention for layer in layers
    )
