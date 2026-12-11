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
"""E2E check that encoder models end up with the right sequence pooling.

For each real encoder architecture supported by the RBLN optimum path a real
`VllmConfig` is built, so vLLM's own `ModelConfig` resolves `pooler_config`
exactly as it would in production. The model is built through `load_model`;
only the optimum-rbln model compilation/loading (`init_model`) is faked,
since that requires an NPU.

Every model keeps the pooling vLLM resolved for it: the sentence-transformers
config the repository ships where there is one (MEAN for E5 and MiniLM, CLS for
BGE), and the upstream class default otherwise. Decoder-based pooling models
(Qwen3 embedding) come out as LAST.

We assert that:
  * the pooling type comes out as expected per architecture, and
  * the right pooler is selected per task — `DispatchPooler` (embed) for the
    plain encoders and `RBLNClassifierPooler` for the classification ones.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import (
    CacheConfig,
    ModelConfig,
    PoolerConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.pooler.seqwise import SequencePooler

from vllm_rbln.model_executor.models.optimum import load_model
from vllm_rbln.model_executor.models.optimum.model_input import ModelInputForRBLN
from vllm_rbln.model_executor.models.optimum.encoder import (
    RBLNClassifierPooler,
    RBLNOptimumForEncoderModel,
)
from vllm_rbln.model_executor.models.optimum.model_base import RBLNOptimumModelBase
from vllm_rbln.model_executor.models.optimum.qwen3_vl import RBLNOptimumQwen3VLModel
from vllm_rbln.utils.optimum.predicates import is_qwen3_embedding

# (model id, expected seq_pooling_type, expected pooler) per architecture.
# The *ForSequenceClassification ones use the passthrough classifier pooler.
ENCODER_MODELS = [
    # arch: BertModel, sentence-transformers config says mean
    ("sentence-transformers/all-MiniLM-L6-v2", "MEAN", DispatchPooler),
    # arch: BertModel, sentence-transformers config says cls
    ("BAAI/bge-small-en-v1.5", "CLS", DispatchPooler),
    # arch: XLMRobertaModel, sentence-transformers config says mean
    ("intfloat/multilingual-e5-base", "MEAN", DispatchPooler),
    # arch: ModernBertModel
    ("Alibaba-NLP/gte-modernbert-base", "CLS", DispatchPooler),
    # arch: RobertaForMaskedLM
    ("ehsanaghaei/SecureBERT", "CLS", DispatchPooler),
    # arch: RobertaModel
    ("princeton-nlp/sup-simcse-roberta-base", "CLS", DispatchPooler),
    # arch: RobertaForSequenceClassification
    ("cross-encoder/stsb-roberta-base", "CLS", RBLNClassifierPooler),
    # arch: XLMRobertaForSequenceClassification
    ("BAAI/bge-reranker-base", "CLS", RBLNClassifierPooler),
    # arch: Qwen3ForCausalLM remapped to Qwen3Model (decoder-based embedder)
    ("Qwen/Qwen3-Embedding-0.6B", "LAST", DispatchPooler),
]


def _build_encoder(model_id: str, pooler_config: PoolerConfig | None = None):
    model_config = ModelConfig(
        model=model_id, dtype=torch.float32, seed=42, pooler_config=pooler_config
    )
    # Mirror the platform's architecture remap before model loading.
    if is_qwen3_embedding(model_config):
        model_config.hf_config.__dict__["architectures"] = ["Qwen3Model"]
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=16, cache_dtype="auto", enable_prefix_caching=False
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=2,
            max_num_batched_tokens=128,
            max_model_len=128,
            is_encoder_decoder=False,
        ),
    )

    # Fake ONLY the optimum-rbln compile/load step (the only part that needs an
    # NPU); everything else runs the real model __init__ / pooler setup.
    def fake_init_model(self):
        self.model = MagicMock()
        self.model.get_kvcache_num_blocks.return_value = 1
        self.rbln_model_config = SimpleNamespace()

    with (
        set_current_vllm_config(vllm_config),
        patch.object(RBLNOptimumModelBase, "init_model", fake_init_model),
    ):
        return load_model(vllm_config)


@pytest.mark.parametrize("model_id, expected_seq_pool, expected_pooler", ENCODER_MODELS)
def test_encoder_pooling(model_id, expected_seq_pool, expected_pooler):
    model = _build_encoder(model_id)

    pooler_config = model.vllm_config.model_config.pooler_config
    assert pooler_config.seq_pooling_type == expected_seq_pool
    assert isinstance(model.pooler, expected_pooler)


def test_bert_masked_lm_builds_a_token_classify_pooler():
    model = _build_encoder("google-bert/bert-base-uncased")

    assert model.pooler.get_supported_tasks() == {"token_classify"}


def test_encoder_keeps_a_user_pooler_config():
    # bge-small ships a CLS sentence-transformers config; the user's choice wins.
    model = _build_encoder(
        "BAAI/bge-small-en-v1.5", PoolerConfig(seq_pooling_type="MEAN")
    )

    assert model.vllm_config.model_config.pooler_config.seq_pooling_type == "MEAN"


@pytest.mark.parametrize("classification", [False, True])
def test_encoder_forward_removes_padded_requests(classification):
    model = RBLNOptimumForEncoderModel.__new__(RBLNOptimumForEncoderModel)
    torch.nn.Module.__init__(model)
    model.batch_size = 4
    model.rbln_model_config = SimpleNamespace(max_seq_len=5)
    architecture = "BertForSequenceClassification" if classification else "BertModel"
    model.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture])
    )
    hidden_states = (
        torch.arange(4, dtype=torch.float32).reshape(4, 1)
        if classification
        else torch.arange(40, dtype=torch.float32).reshape(4, 5, 2)
    )
    model.model = MagicMock()
    model.model.forward.return_value = (hidden_states,)
    model_input = SimpleNamespace(
        input_tokens=torch.tensor([[1, 2, 3]]),
        input_positions=torch.tensor([[0, 1, 2]]),
    )

    output = model(model_input)

    expected = hidden_states[:1].squeeze(-1) if classification else hidden_states[0, :3]
    torch.testing.assert_close(output, expected)


VL_EMBEDDING_ID = "Qwen/Qwen3-VL-Embedding-2B"


def _build_qwen3_vl_embedding():
    model_config = ModelConfig(
        model=VL_EMBEDDING_ID,
        dtype=torch.float32,
        seed=42,
        runner="pooling",
        max_model_len=128,
    )
    # Mirror the remap in platform/optimum_impl.check_and_update.
    assert is_qwen3_embedding(model_config)
    model_config.hf_config.__dict__["architectures"] = ["Qwen3VLModel"]
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=16, cache_dtype="auto", enable_prefix_caching=False
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=1,
            max_num_batched_tokens=128,
            max_model_len=128,
            is_encoder_decoder=False,
        ),
    )

    def fake_init_model(self):
        self.model = MagicMock()
        self.model.get_kvcache_num_blocks.return_value = 1
        self.model.rbln_config = SimpleNamespace(
            dtype=torch.float32, use_multiple_decoder=False, decoder_batch_sizes=None
        )
        self.rbln_model_config = self.model.rbln_config
        self.attn_impl = None

    with (
        set_current_vllm_config(vllm_config),
        patch.object(RBLNOptimumModelBase, "init_model", fake_init_model),
    ):
        return RBLNOptimumQwen3VLModel(vllm_config=vllm_config)


def test_qwen3_vl_embedding_builds_an_embed_pooler():
    model = _build_qwen3_vl_embedding()

    assert isinstance(model.pooler, SequencePooler)
    assert model.pooler.get_supported_tasks() == {"embed"}


def test_qwen3_vl_embedding_forward_returns_every_position():
    """The pooling cursor indexes a flat [num_tokens, hidden] tensor."""
    model = _build_qwen3_vl_embedding()
    hidden_states = torch.randn(1, 5, 8)
    model.model.prefill_decoder = MagicMock(
        return_value=SimpleNamespace(logits=hidden_states)
    )
    model_input = ModelInputForRBLN(
        input_tokens=torch.zeros(1, 5, dtype=torch.long),
        input_positions=torch.arange(5, dtype=torch.int32).unsqueeze(0),
        block_tables=torch.zeros(8, dtype=torch.int16),
        running_requests_ids=["r0"],
        padded_batch_size=1,
        batch_rows=slice(0, 1),
        is_prompt=True,
    )

    torch.testing.assert_close(model(model_input), hidden_states[0])
