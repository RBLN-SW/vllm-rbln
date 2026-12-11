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

"""Models the compile-and-run smoke exercises (spec type in model_specs)."""

from __future__ import annotations

from tests.vllm.model_specs import REBEL, CompileModelSpec

_MINIMAX_BASE = CompileModelSpec(
    "MiniMaxAI/MiniMax-M2.7",
    {
        "max_num_seqs": 1,
        "max_model_len": 51200,
        "block_size": 1024,
        "max_num_batched_tokens": 512,
        "enable_expert_parallel": True,
    },
    chips=REBEL,
)

MODELS: list[CompileModelSpec] = [
    # SmolLM3 has a NoPE layer every fourth, Gemma scales its embeddings and
    # offsets its norm weights, Phi runs attention and MLP in parallel over
    # LayerNorm, StarCoder2 is GQA over LayerNorm with biases, OLMo 2 is
    # post-norm with q/k norms over the whole projection. Phi-1.5 rather than
    # Phi-2: the compiler pads a head size of 80 in the KV cache's physical
    # view, which a dynamic input cannot carry.
    CompileModelSpec(
        "HuggingFaceTB/SmolLM3-3B",
        {"max_num_seqs": 1, "block_size": 1024},
        chips=REBEL,
    ),
    CompileModelSpec(
        "google/gemma-7b-it",
        {"max_num_seqs": 1, "block_size": 1024},
        chips=REBEL,
    ),
    CompileModelSpec(
        "microsoft/phi-1_5",
        {"max_num_seqs": 1, "block_size": 1024, "max_model_len": 2048},
        chips=REBEL,
    ),
    CompileModelSpec(
        "bigcode/starcoder2-3b",
        {"max_num_seqs": 1, "block_size": 1024},
        chips=REBEL,
    ),
    CompileModelSpec(
        "allenai/OLMo-2-0425-1B-Instruct",
        {"max_num_seqs": 1, "block_size": 1024, "max_model_len": 4096},
        chips=REBEL,
    ),
    CompileModelSpec(
        "Qwen/Qwen3.5-9B",
        # text-only: Qwen3.5 does not start with video on. The runner's block
        # count does not model a GatedDeltaNet group: under prefix caching a
        # request holds two state blocks, plus the null block.
        {
            "max_num_seqs": 1,
            "language_model_only": True,
            "block_size": 1024,
            "num_gpu_blocks_override": None,
        },
        chips=REBEL,
    ),
    CompileModelSpec(
        "Qwen/Qwen3-30B-A3B",
        {
            "max_num_seqs": 1,
            "max_model_len": 40960,
            "block_size": 8192,
            "tensor_parallel_size": 4,
            "enable_expert_parallel": False,
        },
        chips=REBEL,
    ),
    CompileModelSpec(
        "openai/gpt-oss-120b",
        {
            "max_num_seqs": 1,
            "max_model_len": 131072,
            "block_size": 1024,
            "max_num_batched_tokens": 512,
            "data_parallel_size": 4,
            "enable_expert_parallel": True,
        },
        {
            "VLLM_RBLN_SUB_BLOCK_CACHE": "0",
        },
        chips=REBEL,
        num_hidden_layers=4,
    ),
    _MINIMAX_BASE.variant(data_parallel_size=4),
    _MINIMAX_BASE.variant(tensor_parallel_size=4),
    _MINIMAX_BASE.variant(max_num_seqs=4, pipeline_parallel_size=4),
]
