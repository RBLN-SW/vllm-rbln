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

# Whole-model compile-and-run smoke on a real NPU: each model compiles and
# generates tokens.

import os
from typing import TYPE_CHECKING

import pytest

from tests.vllm.compile.models import MODELS
from tests.vllm.model_specs import CompileModelSpec, apply_spec_envs, spec_params
from tests.vllm.runners import DPRequest
from tests.vllm.utils import devices_needed, rbln_device_count

if TYPE_CHECKING:
    from vllm_rbln.v1.worker.model_runner import RBLNModelRunner

PROMPT = "The quick brown fox jumps over the lazy dog."
MAX_TOKENS = 8

# Compiling a whole model outlasts any default timeout; thread method because
# SIGALRM cannot fire while the compiler is down in C.
_TIMEOUT_S = int(os.environ.get("VLLM_RBLN_TEST_COMPILE_TIMEOUT_S", 3600))


def _generate(spec: CompileModelSpec, vllm_runner, async_vllm_runner) -> list:
    """One output per DP rank, or one output for a non-DP spec. DP has to go
    through AsyncLLM: the sync LLM rejects data_parallel_size > 1."""
    dp = spec.engine_kwargs.get("data_parallel_size", 1)
    if dp == 1:
        with vllm_runner(spec.model, **spec.engine_kwargs) as model:
            return model.generate_greedy([PROMPT], MAX_TOKENS)
    with async_vllm_runner(spec.model, **spec.engine_kwargs) as model:
        return model.generate_greedy(
            [DPRequest(PROMPT, MAX_TOKENS, dp_rank=rank) for rank in range(dp)]
        )


@pytest.mark.model_compile
@pytest.mark.timeout(_TIMEOUT_S, method="thread")
@pytest.mark.parametrize("spec", spec_params(MODELS))
def test_compile_and_generate(
    vllm_runner, async_vllm_runner, spec: CompileModelSpec, monkeypatch
) -> None:
    needed = devices_needed(spec.engine_kwargs)
    available = rbln_device_count()
    if available < needed:
        pytest.skip(f"{spec.test_id} needs {needed} NPUs, host has {available}")

    apply_spec_envs(spec, monkeypatch)
    outputs = _generate(spec, vllm_runner, async_vllm_runner)

    assert len(outputs) == spec.engine_kwargs.get("data_parallel_size", 1)
    for rank, (token_ids, _text) in enumerate(outputs):
        assert token_ids, f"{spec.test_id} rank{rank} compiled but generated no tokens"


@pytest.mark.model_compile(npu_count=1)
@pytest.mark.timeout(_TIMEOUT_S, method="thread")
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "fp8"])
def test_minimax_m3_small_config_compiles_and_generates(
    vllm_runner, tmp_path, kv_cache_dtype
):
    from transformers import MiniMaxM3VLTextConfig
    from vllm import SamplingParams

    config = MiniMaxM3VLTextConfig(
        architectures=["MiniMaxM3SparseForCausalLM"],
        vocab_size=256,
        hidden_size=512,
        intermediate_size=256,
        dense_intermediate_size=512,
        shared_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=1,
        num_local_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=4096,
        num_mtp_modules=0,
        # Read from the checkpoint's own fields; this config class has no default.
        scoring_func="sigmoid",
        use_routing_bias=True,
        n_shared_experts=1,
        moe_layer_freq=[0, 1],
        sparse_attention_config={
            "sparse_num_index_heads": 1,
            "sparse_attention_freq": [0, 1],
            "sparse_disable_index_value": [0, 1],
        },
        quantization_config={
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.1.block_sparse_moe.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
            },
        },
    )
    config.save_pretrained(tmp_path)

    # SwiGLU-OAI is supported by the compiler's packed NVFP4 MoE kernel,
    # not its unquantized MoE kernel. Dense/attention weights stay in BF16.
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=4096,
        max_num_batched_tokens=128,
        max_num_seqs=2,
        block_size=1024,
        num_gpu_blocks_override=5,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=True,
        additional_config={"prefill_chunk_size": [64, 128], "sub_block_size": 64},
    ) as model:
        prompts = [{"prompt_token_ids": [1] * 100}, {"prompt_token_ids": [2] * 270}]
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS, ignore_eos=True)
        outputs = model.llm.generate(prompts, params)
        cached = model.llm.generate(prompts, params)
        assert [output.num_cached_tokens for output in cached] == [64, 256]
        assert [o.outputs[0].token_ids for o in cached] == [
            o.outputs[0].token_ids for o in outputs
        ]

        prefix = [3] * (2 * 1024 - 64)
        donor = {"prompt_token_ids": prefix + [4] * 32}
        query = {"prompt_token_ids": prefix + [5] * 192}
        assert model.llm.reset_prefix_cache()
        baseline = model.llm.generate([query], params)[0]
        assert baseline.num_cached_tokens == 0
        assert model.llm.reset_prefix_cache()
        donor_output = model.llm.generate([donor], params)[0]
        assert donor_output.num_cached_tokens == 0
        reused = model.llm.generate([query], params)[0]
        # A 128-token prefill resumes 64 tokens before the second block ends.
        assert reused.num_cached_tokens == 1984
        assert reused.outputs[0].token_ids == baseline.outputs[0].token_ids

    assert len(outputs) == 2
    assert all(len(output.outputs[0].token_ids) == MAX_TOKENS for output in outputs)


class SamplerDtypeProbe:
    model_runner: "RBLNModelRunner"

    def collect_logits_dtypes(self):
        from unittest.mock import patch

        runner = self.model_runner
        model_executable = runner.model_executable
        sampler_warmup = runner.sampler.warm_up
        rejection_sampler = runner.rejection_sampler.impl
        rejection_sample = rejection_sampler.rejection_sample
        compiled_regular_dtypes = set()
        compiled_spec_dtypes = set()
        sampler_warmup_dtypes = set()
        target_warmup_dtypes = set()
        bonus_warmup_dtypes = set()

        def record_output(**kwargs):
            output = model_executable(**kwargs)
            dtype = str(output[1].dtype)
            query_len = kwargs["input_ids"].size(1)
            if runner.is_prefill or query_len == 1:
                compiled_regular_dtypes.add(dtype)
            elif query_len == runner.num_spec_tokens + 1:
                compiled_spec_dtypes.add(dtype)
            return output

        def record_sampler_inputs(logits, sampling_metadata):
            sampler_warmup_dtypes.add(str(logits.dtype))
            return sampler_warmup(logits, sampling_metadata)

        def record_rejection_inputs(*args, **kwargs):
            target_warmup_dtypes.add(str(args[5].dtype))
            if (bonus_logits := kwargs["bonus_logits"]) is not None:
                bonus_warmup_dtypes.add(str(bonus_logits.dtype))
            return rejection_sample(*args, **kwargs)

        with (
            patch.object(runner, "model_executable", record_output),
            patch.object(runner.sampler, "warm_up", record_sampler_inputs),
            patch.object(
                rejection_sampler, "rejection_sample", record_rejection_inputs
            ),
        ):
            runner.warmup_model()

        return (
            sorted(compiled_regular_dtypes),
            sorted(compiled_spec_dtypes),
            sorted(sampler_warmup_dtypes),
            sorted(target_warmup_dtypes),
            sorted(bonus_warmup_dtypes),
        )


@pytest.mark.model_compile(npu_count=1)
@pytest.mark.timeout(_TIMEOUT_S, method="thread")
@pytest.mark.parametrize(
    ("model_type", "architecture"),
    [
        ("llama", "LlamaForCausalLM"),
        ("qwen3", "Qwen3ForCausalLM"),
        ("qwen3_5", "Qwen3_5ForConditionalGeneration"),
    ],
)
@pytest.mark.parametrize("head_dtype", [None, "float32"], ids=["default", "fp32-head"])
def test_sampler_warmups_match_compiled_logits(
    vllm_runner, tmp_path, monkeypatch, model_type, architecture, head_dtype
):
    from transformers import AutoConfig

    text_config = dict(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=1024,
    )
    multimodal = model_type == "qwen3_5"
    if multimodal:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import (
            PreTrainedTokenizerFast,
            Qwen2VLImageProcessor,
            Qwen3VLProcessor,
            Qwen3VLVideoProcessor,
        )

        model_config = AutoConfig.for_model(
            model_type,
            architectures=[architecture],
            text_config=text_config
            | {
                "layer_types": ["full_attention"],
                "mtp_num_hidden_layers": 1,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_interleaved": True,
                    "mrope_section": [3, 3, 2],
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_heads": 4,
                "num_position_embeddings": 64,
                "out_hidden_size": text_config["hidden_size"],
            },
            image_token_id=1,
            video_token_id=2,
            vision_start_token_id=3,
            vision_end_token_id=4,
        )
        vocab = {
            token: i
            for i, token in enumerate(
                [
                    "<unk>",
                    "<|image_pad|>",
                    "<|video_pad|>",
                    "<|vision_start|>",
                    "<|vision_end|>",
                ]
            )
        }
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
            unk_token="<unk>",
        )
        Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessor(
                patch_size=16, size={"shortest_edge": 1024, "longest_edge": 1024}
            ),
            tokenizer=tokenizer,
            video_processor=Qwen3VLVideoProcessor(),
        ).save_pretrained(tmp_path)
    else:
        model_config = AutoConfig.for_model(
            model_type, architectures=[architecture], **text_config
        )
    model_config.save_pretrained(tmp_path)

    prefill_chunk_size = 128 if multimodal else 64
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with vllm_runner(
        str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=not multimodal,
        dtype="bfloat16",
        hf_overrides={"head_dtype": head_dtype} if head_dtype else {},
        max_model_len=1024,
        max_num_batched_tokens=prefill_chunk_size,
        max_num_seqs=1,
        block_size=1024,
        num_gpu_blocks_override=2,
        additional_config={
            "prefill_chunk_size": [prefill_chunk_size],
            "use_custom_sampler": True,
        },
        speculative_config={
            "method": "mtp" if multimodal else "ngram",
            "num_speculative_tokens": 2,
        },
        worker_extension_cls=f"{__name__}.SamplerDtypeProbe",
        **({"limit_mm_per_prompt": {"image": 1, "video": 0}} if multimodal else {}),
    ) as model:
        (dtypes,) = model.llm.collective_rpc("collect_logits_dtypes")

    regular_dtypes, spec_dtypes, sampler_dtypes, target_dtypes, bonus_dtypes = dtypes
    expected_dtypes = ["torch.float32" if head_dtype else "torch.bfloat16"]
    assert regular_dtypes == expected_dtypes
    assert spec_dtypes == expected_dtypes
    assert sampler_dtypes == regular_dtypes
    assert target_dtypes == spec_dtypes
    assert bonus_dtypes == spec_dtypes
