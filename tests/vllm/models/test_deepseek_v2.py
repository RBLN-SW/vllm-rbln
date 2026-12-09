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

"""The RBLN DeepSeek-V3/V3.2 parts that run on the host, without a checkpoint:
what construction makes of upstream's layers, the MoE block's sum, and the MTP
draft's."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import AttentionConfig, CompilationConfig, set_current_vllm_config
from vllm.model_executor.models import deepseek_mtp as upstream_mtp
from vllm.model_executor.models import deepseek_v2 as upstream

from vllm_rbln.models.deepseek_mtp.model import (
    DeepSeekMTP,
    DeepSeekMultiTokenPredictorLayer,
)
from vllm_rbln.models.deepseek_v2.model import (
    DeepseekV2MoE,
    DeepseekV3ForCausalLM,
    DeepseekV32IndexerCache,
    DeepseekV32IndexerScaleCache,
    Indexer,
)
from vllm_rbln.v1.attention.backends.mla.indexer import (
    RBLNDeepseekV32IndexerBackend,
    RBLNDeepseekV32IndexerScaleBackend,
)

PREFIX = "model.layers.0.self_attn.indexer.k_cache"


def _vllm_config(
    cache_dtype: str, model_dtype=torch.bfloat16, use_mla=True, indexer_kv_dtype="auto"
):
    return SimpleNamespace(
        model_config=SimpleNamespace(use_mla=use_mla, dtype=model_dtype),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        attention_config=AttentionConfig(indexer_kv_dtype=indexer_kv_dtype),
        compilation_config=CompilationConfig(),
    )


def _module(cls: type[nn.Module], **attrs) -> nn.Module:
    module = object.__new__(cls)
    nn.Module.__init__(module)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _indexer(vllm_config, prefix: str = PREFIX) -> nn.Module:
    return _module(
        upstream.Indexer,
        head_dim=128,
        # Upstream's key cache: 128 fp8 bytes and an fp32 scale, as uint8.
        k_cache=upstream.DeepseekV32IndexerCache(
            head_dim=132,
            dtype=torch.uint8,
            prefix=prefix,
            cache_config=vllm_config.cache_config,
        ),
    )


def _build(monkeypatch, vllm_config) -> DeepseekV3ForCausalLM:
    """Construct the RBLN model over upstream's layers as upstream builds them
    for V3.2 under TP with EP: a dense layer that owns an indexer, then an MoE
    layer that upstream makes sequence-parallel."""

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        indexer = _indexer(vllm_config)
        layers = [
            _module(
                nn.Module,
                mlp=nn.Identity(),
                self_attn=SimpleNamespace(indexer=indexer),
                use_sequence_parallel_moe=False,
            ),
            _module(
                nn.Module,
                mlp=_module(upstream.DeepseekV2MoE),
                self_attn=SimpleNamespace(
                    indexer=None, o_proj=SimpleNamespace(reduce_results=False)
                ),
                use_sequence_parallel_moe=True,
            ),
        ]
        self.model = _module(nn.Module, layers=layers, start_layer=0, end_layer=2)

    monkeypatch.setattr(upstream.DeepseekV3ForCausalLM, "__init__", upstream_init)
    with set_current_vllm_config(vllm_config):
        return DeepseekV3ForCausalLM(vllm_config=vllm_config)


@pytest.mark.parametrize("model_dtype", [torch.bfloat16, torch.float16])
def test_an_fp8_indexer_keeps_its_scales_in_a_cache_of_the_model_dtype(
    monkeypatch, model_dtype
):
    vllm_config = _vllm_config("fp8", model_dtype)
    indexer = _build(monkeypatch, vllm_config).model.layers[0].self_attn.indexer
    k_cache = indexer.k_cache

    assert type(indexer) is Indexer
    assert type(k_cache) is DeepseekV32IndexerCache
    assert (k_cache.head_dim, k_cache.dtype) == (128, torch.float8_e4m3fn)
    assert k_cache.get_attn_backend() is RBLNDeepseekV32IndexerBackend
    scale_cache = k_cache.scale_cache
    assert type(scale_cache) is DeepseekV32IndexerScaleCache
    assert (scale_cache.head_dim, scale_cache.dtype) == (1, model_dtype)
    assert scale_cache.get_attn_backend() is RBLNDeepseekV32IndexerScaleBackend
    context = vllm_config.compilation_config.static_forward_context
    assert context[PREFIX] is k_cache
    assert context[f"{PREFIX}.scale_cache"] is scale_cache


def test_a_bf16_indexer_has_no_scale_cache(monkeypatch):
    vllm_config = _vllm_config("auto")
    k_cache = _build(monkeypatch, vllm_config).model.layers[0].self_attn.indexer.k_cache

    assert (k_cache.head_dim, k_cache.dtype) == (128, torch.bfloat16)
    assert k_cache.scale_cache is None
    assert list(vllm_config.compilation_config.static_forward_context) == [PREFIX]


def test_indexer_kv_dtype_fp8_under_a_bf16_kv_cache(monkeypatch):
    # The MLA latent cache stays bf16; only the indexer keys go fp8.
    vllm_config = _vllm_config("auto", indexer_kv_dtype="fp8")
    k_cache = _build(monkeypatch, vllm_config).model.layers[0].self_attn.indexer.k_cache

    assert k_cache.dtype == torch.float8_e4m3fn
    assert k_cache.scale_cache.dtype == torch.bfloat16


def test_indexer_kv_dtype_bf16_under_an_fp8_kv_cache(monkeypatch):
    vllm_config = _vllm_config("fp8", indexer_kv_dtype="bf16")
    k_cache = _build(monkeypatch, vllm_config).model.layers[0].self_attn.indexer.k_cache

    assert k_cache.dtype == torch.bfloat16
    assert k_cache.scale_cache is None


@pytest.mark.parametrize("indexer_kv_dtype", ["mxfp4", "nvfp4"])
def test_an_indexer_kv_dtype_without_a_kernel_is_refused(monkeypatch, indexer_kv_dtype):
    with pytest.raises(ValueError, match="not supported on RBLN"):
        _build(monkeypatch, _vllm_config("auto", indexer_kv_dtype=indexer_kv_dtype))


def test_a_model_dtype_without_an_indexer_kernel_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="float16 or bfloat16"):
        _build(monkeypatch, _vllm_config("fp8", torch.float32))


def test_only_the_moe_blocks_take_the_rbln_forward(monkeypatch):
    layers = _build(monkeypatch, _vllm_config("auto")).model.layers

    assert type(layers[0].mlp) is nn.Identity
    assert type(layers[1].mlp) is DeepseekV2MoE


def test_a_sequence_parallel_moe_layer_runs_unsplit(monkeypatch):
    layer = _build(monkeypatch, _vllm_config("auto")).model.layers[1]

    assert layer.use_sequence_parallel_moe is False
    assert layer.self_attn.o_proj.reduce_results is True


def test_attention_without_mla_is_refused(monkeypatch):
    with pytest.raises(NotImplementedError, match="MLA"):
        _build(monkeypatch, _vllm_config("auto", use_mla=False))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_moe_block_scales_the_routed_experts_and_adds_the_shared(shared, dtype):
    routed = []

    def experts(hidden_states, router):
        routed.append(router(hidden_states))
        return hidden_states.clone()

    moe = _module(
        DeepseekV2MoE,
        routed_scaling_factor=2.5,
        tp_size=1,
        gate=lambda x: (x + 1, None),
        experts=experts,
        shared_experts=(lambda x: 2 * x) if shared else None,
    )
    hidden_states = torch.ones(2, 3, 4, dtype=dtype)

    out = moe(hidden_states)

    assert torch.equal(routed[0], hidden_states + 1)
    # Under fp16 the residual stream is the true one over the routed scale.
    scale = 2.5 if dtype != torch.float16 else 1.0
    shared_output = 2 * hidden_states * scale / 2.5 if shared else 0
    expected = hidden_states * scale + shared_output
    assert out.shape == (2, 3, 4)
    torch.testing.assert_close(out, expected)


def test_each_mtp_block_is_built_as_the_target_s_layers(monkeypatch):
    vllm_config = _vllm_config("fp8")
    cache_prefix = "model.layers.61.mtp_block.self_attn.indexer.k_cache"

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        block = _module(
            nn.Module,
            mlp=_module(upstream.DeepseekV2MoE),
            self_attn=SimpleNamespace(indexer=_indexer(vllm_config, cache_prefix)),
            use_sequence_parallel_moe=False,
        )
        layer = _module(upstream_mtp.DeepSeekMultiTokenPredictorLayer, mtp_block=block)
        self.model = _module(nn.Module, layers=nn.ModuleDict({"61": layer}))

    monkeypatch.setattr(upstream_mtp.DeepSeekMTP, "__init__", upstream_init)
    with set_current_vllm_config(vllm_config):
        layer = DeepSeekMTP(vllm_config=vllm_config).model.layers["61"]

    assert type(layer) is DeepSeekMultiTokenPredictorLayer
    assert type(layer.mtp_block.mlp) is DeepseekV2MoE
    indexer = layer.mtp_block.self_attn.indexer
    assert type(indexer) is Indexer
    assert type(indexer.k_cache.scale_cache) is DeepseekV32IndexerScaleCache


def test_the_mtp_layer_keeps_the_embedding_at_position_zero():
    hidden = 4
    layer = _module(
        DeepSeekMultiTokenPredictorLayer,
        enorm=nn.Identity(),
        hnorm=nn.Identity(),
        # Keeps the embedding half of [embedding, previous hidden states].
        eh_proj=lambda x: x[..., :hidden],
        mtp_block=_module(
            nn.Module,
            use_sequence_parallel_moe=False,
            forward=lambda positions, hidden_states, residual: (
                torch.zeros_like(hidden_states),
                hidden_states,
            ),
        ),
        shared_head=nn.Identity(),
    )
    embeds = torch.arange(1.0, 7.0).repeat_interleave(hidden).view(2, 3, hidden)

    out, feedback = layer(
        torch.zeros(2, 3, dtype=torch.int64),
        torch.tensor([[0, 1, 2], [0, 0, 5]]),
        torch.zeros(2, 3, hidden),
        inputs_embeds=embeds,
    )

    assert torch.equal(out, embeds)
    assert torch.equal(feedback, embeds)


def test_the_indexer_ropes_the_leading_channels_and_scales_the_head_weights(
    monkeypatch,
):
    import vllm_rbln.models.deepseek_v2.model as model_module

    n_head, head_dim, rope_dim = 2, 8, 4
    seen: dict[str, torch.Tensor] = {}

    def indexer_topk(indexer, q, k, weights):
        seen.update(q=q, k=k, weights=weights)
        return "topk"

    monkeypatch.setattr(model_module, "indexer_topk", indexer_topk)
    indexer = _module(
        Indexer,
        n_head=n_head,
        head_dim=head_dim,
        rope_dim=rope_dim,
        wq_b=lambda qr: (qr, None),
        wk_weights_proj=lambda h: (h, None),
        k_norm=lambda k: 2 * k,
    )

    def rotary_emb(positions, q_pe, k_pe):
        # Marks the channels the rotary embedding was handed.
        return q_pe + 100, k_pe + 200

    hidden = torch.randn(2, 3, head_dim + n_head)
    qr = torch.randn(2, 3, n_head * head_dim)

    assert indexer(hidden, qr, torch.zeros(2, 3), rotary_emb) == "topk"

    q = qr.view(2, 3, n_head, head_dim)
    torch.testing.assert_close(seen["q"][..., :rope_dim], q[..., :rope_dim] + 100)
    torch.testing.assert_close(seen["q"][..., rope_dim:], q[..., rope_dim:])
    k = 2 * hidden[..., :head_dim]
    torch.testing.assert_close(seen["k"][..., :rope_dim], k[..., :rope_dim] + 200)
    torch.testing.assert_close(seen["k"][..., rope_dim:], k[..., rope_dim:])
    torch.testing.assert_close(seen["weights"], hidden[..., head_dim:] * n_head**-0.5)
