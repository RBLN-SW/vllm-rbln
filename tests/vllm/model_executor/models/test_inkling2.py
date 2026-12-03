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
from unittest.mock import patch

import pytest
import torch
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_rbln.model_executor.layers.quantization import inkling2 as quant
from vllm_rbln.model_executor.layers.quantization.inkling2 import (
    RBLNInkling2QuantConfig,
)
from vllm_rbln.model_executor.models.inkling2 import (
    RBLNInkling2Attention,
    RBLNInkling2ForConditionalGeneration,
    RBLNInkling2MoE,
)

EXPERTS, HIDDEN, INTER = 2, 64, 64


def _moe(mxfp8: bool) -> RBLNInkling2MoE:
    config = SimpleNamespace(
        n_shared_experts=0,
        n_routed_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        num_experts_per_tok=1,
        route_scale=8.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
    )
    with set_default_torch_dtype(torch.bfloat16):
        return RBLNInkling2MoE(config, mxfp8)


def test_mxfp8_rows_deinterleave_and_stay_quantized():
    moe = _moe(mxfp8=True)
    rows = torch.arange(2 * INTER)
    # Row ids as raw bytes: fp8 cannot hold them as values.
    weight_rows = rows[None, :, None].expand_as(moe.w13_weight).to(torch.uint8)
    moe.w13_weight.data = weight_rows.view(torch.float8_e4m3fn)
    scale_rows = rows[None, :, None].expand_as(moe.w13_weight_scale)
    moe.w13_weight_scale.data = scale_rows.to(torch.uint8)

    moe.process_weights_after_loading()

    order = torch.cat([rows[0::2], rows[1::2]])
    assert moe.w13_weight.dtype == torch.float8_e4m3fn
    assert torch.equal(moe.w13_weight[0, :, 0].view(torch.uint8).long(), order)
    assert moe.w13_weight_scale.dtype == torch.uint8
    assert torch.equal(moe.w13_weight_scale[0, :, 0].long(), order)


def test_mxfp8_experts_reach_custom_moe_with_their_e8m0_scales():
    moe = _moe(mxfp8=True)
    moe.gate_weight.data.normal_()
    moe.gate_bias.data.zero_()
    tokens = torch.randn(4, HIDDEN, dtype=torch.bfloat16)
    with patch.object(torch.ops.rbln_custom_ops, "custom_moe") as custom_moe:
        custom_moe.return_value = torch.zeros_like(tokens)
        moe(tokens)
    args, kwargs = custom_moe.call_args
    assert {arg.dtype for arg in args[1:4]} == {torch.float8_e4m3fn}
    for name in ("gate_proj_scale", "up_proj_scale", "down_proj_scale"):
        assert kwargs[name].dtype == torch.uint8
    assert kwargs["group_size"] == 32
    assert "weight_dtype" not in kwargs
    assert not any(name.endswith("_scale_2") for name in kwargs)


def test_nvfp4_rows_deinterleave_and_amax_becomes_the_second_scale():
    moe = _moe(mxfp8=False)
    generator = torch.Generator().manual_seed(0)
    rows = torch.arange(2 * INTER)
    moe.w13_weight.data = rows[None, :, None].expand_as(moe.w13_weight).to(torch.uint8)
    # Row ids as raw bytes: fp8 cannot hold them as values.
    scale_rows = rows[None, :, None].expand_as(moe.w13_weight_scale)
    moe.w13_weight_scale.data = scale_rows.to(torch.uint8).view(torch.float8_e4m3fn)
    amax = {}
    for name in ("w13", "w2"):
        getattr(moe, f"{name}_weight_amax").data = torch.rand(
            EXPERTS, generator=generator
        )
        getattr(moe, f"{name}_weight_outer_scale_denominator").data.fill_(4.0)
        amax[name] = getattr(moe, f"{name}_weight_amax").data.clone()

    moe.process_weights_after_loading()

    order = torch.cat([rows[0::2], rows[1::2]])
    assert torch.equal(moe.w13_weight[0, :, 0].long(), order)
    assert torch.equal(moe.w13_weight_scale[0, :, 0].view(torch.uint8).long(), order)
    for name in ("w13", "w2"):
        assert torch.equal(getattr(moe, f"{name}_weight_amax"), amax[name] / 4.0)


def test_quant_config_reads_the_mxfp8_layers_from_hf_quant_config():
    mxfp8 = "model.llm.layers.20.mlp.experts.w13_weight"
    file = {
        "model": {
            "parameter_groups": [
                {"compute_dtype": "bfloat16", "tensors": ["model.llm.embed"]},
                {"compute_dtype": "mxfp8", "tensors": [mxfp8]},
                {
                    "compute_dtype": "nvfp4",
                    "tensors": ["model.llm.layers.3.mlp.experts.w13_weight"],
                },
            ]
        }
    }
    # vLLM before 0.35 hands over config.json's ModelOpt stub instead.
    config = RBLNInkling2QuantConfig({"quant_method": "modelopt"})
    with patch.object(quant, "get_hf_file_to_dict", return_value=file) as read:
        config.maybe_update_config("thinkingmachines/Inkling-2-Mini")
    read.assert_called_once()
    assert config.is_mxfp8_layer(20)
    assert not config.is_mxfp8_layer(3)

    loop = SimpleNamespace(architectures=["Inkling2LoopForConditionalGeneration"])
    other = SimpleNamespace(architectures=["InklingForCausalLM"])
    assert RBLNInkling2QuantConfig.override_quantization_method({}, None, loop)
    assert RBLNInkling2QuantConfig.override_quantization_method({}, None, other) is None


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"world_size_across_dp": 2}, "one device"),
        ({"cache_dtype": "fp8_e5m2"}, "unit-scale fp8 e4m3"),
        ({"enable_prefix_caching": True}, "prefix hit"),
        ({"speculative_config": SimpleNamespace(method="ngram")}, "speculative"),
        ({"loop_share_cache": True}, "one KV cache per pass"),
    ],
)
def test_unsupported_serving_configs_are_refused(change, match):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                loop_config={"gate_rank": 64},
                loop_share_cache=change.get("loop_share_cache", False),
            )
        ),
        parallel_config=SimpleNamespace(
            world_size_across_dp=change.get("world_size_across_dp", 1)
        ),
        cache_config=SimpleNamespace(
            cache_dtype=change.get("cache_dtype", "auto"),
            enable_prefix_caching=change.get("enable_prefix_caching", False),
        ),
        speculative_config=change.get("speculative_config"),
    )
    with pytest.raises(NotImplementedError, match=match):
        RBLNInkling2ForConditionalGeneration(vllm_config=vllm_config)


@pytest.mark.parametrize(
    ("kv_cache_dtype", "container", "cache_dtype"),
    [("auto", torch.bfloat16, None), ("fp8", torch.uint8, torch.float8_e4m3fn)],
)
@pytest.mark.parametrize("is_local", [True, False])
def test_kv_cache_dtype_reaches_the_attention_kernel(
    monkeypatch, kv_cache_dtype, container, cache_dtype, is_local
):
    import vllm.distributed.parallel_state as parallel_state
    from vllm.config import set_current_vllm_config

    from tests.vllm.vllm_config import make_vllm_config

    batch, tokens, heads, kv_heads, dim = 1, 4, 4, 2, 64
    config = SimpleNamespace(
        hidden_size=128,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=dim,
        swa_num_attention_heads=heads,
        swa_num_key_value_heads=kv_heads,
        swa_head_dim=dim,
        sconv_kernel_size=4,
        sliding_window_size=64,
        rel_extent=128,
        d_rel=16,
        qk_l2_clip_threshold=1.0,
        rel_l2_clip_threshold=1.0,
        rms_norm_eps=1e-6,
        log_scaling_alpha=0.1,
        log_scaling_n_floor=128,
    )
    monkeypatch.setattr(
        parallel_state, "_TP", SimpleNamespace(world_size=1, rank_in_group=0)
    )
    vllm_config = make_vllm_config(block_size=128, kv_cache_dtype=kv_cache_dtype)
    with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16):
        attn = RBLNInkling2Attention(config, 0, is_local, ["owner"], "attn")
    for param in attn.parameters():
        param.data.normal_()
    cache = attn.kv_caches[0]
    assert cache.get_kv_cache_spec(vllm_config).dtype == container

    x = torch.randn(batch, tokens, config.hidden_size, dtype=torch.bfloat16)
    kv = torch.randn(batch, tokens, kv_heads * dim, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        block_tables=torch.zeros(batch, 1, dtype=torch.int32),
        seq_lens=torch.zeros(batch, 1, dtype=torch.int32),
        is_prompt_sorted=False,
    )
    kernel = "sliding_window_attention_v1" if is_local else "gqa"
    with (
        patch.object(attn, "_short_convs", return_value=(kv, kv)),
        patch.object(cache, "inputs", return_value=(torch.empty(0), metadata)),
        patch.object(torch.ops.rbln_custom_ops, kernel) as op,
    ):
        op.return_value = torch.zeros(batch, kv_heads, heads // kv_heads, tokens, dim)
        attn(torch.arange(tokens)[None], x, x, x, 0)
    assert op.call_args.kwargs["cache_dtype"] == cache_dtype
