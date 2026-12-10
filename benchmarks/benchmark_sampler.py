# Copyright 2025 Rebellions Inc. All rights reserved.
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

"""Benchmark RBLNSampler with synthetic logits and fixed token histories."""

import argparse
import time

import numpy as np
import torch
from vllm import SamplingParams

from vllm_rbln.v1.metrics.performance import PerformanceContext, Phase
from vllm_rbln.v1.worker.sample.fused_penalty import supports_vocab
from vllm_rbln.v1.worker.sample.rbln_sampler import RBLNSampler
from vllm_rbln.v1.worker.states import RequestState

MAX_NUM_PROMPT_TOKENS = 64
PENALTIES = {"frequency_penalty": 0.1, "presence_penalty": 0.1}
BENCHMARK_CONFIGS: dict[str, dict[str, int | float]] = {
    "greedy": {"temperature": 0.0},
    "random": {"temperature": 0.5},
    "topp": {"temperature": 0.5, "top_p": 0.9},
    "topk": {"temperature": 0.5, "top_k": 1},
    "topp_topk": {"temperature": 0.5, "top_p": 0.9, "top_k": 1},
    "min_p": {"temperature": 0.5, "min_p": 0.1},
    "repetition_penalty": {"temperature": 0.0, "repetition_penalty": 1.2},
    "penalty_greedy": {"temperature": 0.0, **PENALTIES},
    "penalty_topp": {"temperature": 0.5, "top_p": 0.9, **PENALTIES},
    "penalty_topk": {"temperature": 0.5, "top_k": 1, **PENALTIES},
    "penalty_topp_topk": {
        "temperature": 0.5,
        "top_p": 0.9,
        "top_k": 1,
        **PENALTIES,
    },
}


@torch.inference_mode()
def run_benchmark(
    config_name: str,
    batch_size: int,
    vocab_size: int,
    warmup_iters: int,
    benchmark_iters: int,
    fused_sampling: bool = False,
) -> None:
    reference_logits = torch.randn(
        batch_size, vocab_size, generator=torch.Generator().manual_seed(0), device="cpu"
    )
    logits = reference_logits.clone()
    req_states = RequestState(
        batch_size, MAX_NUM_PROMPT_TOKENS + 1, vocab_size, logits.device
    )
    sampler = RBLNSampler(
        batch_size, vocab_size, logits.device, req_states, fused_sampling=fused_sampling
    )
    sampling_params = SamplingParams(logprobs=0, **BENCHMARK_CONFIGS[config_name])

    rng = np.random.default_rng(0)
    idx_mapping_np = np.empty(batch_size, dtype=np.int32)
    pos_np = np.empty(batch_size, dtype=np.int32)
    num_sampled_np = np.ones(batch_size, dtype=np.int32)
    for row in range(batch_size):
        prompt_len = int(rng.integers(1, MAX_NUM_PROMPT_TOKENS))
        history = rng.integers(vocab_size, size=prompt_len + 1).tolist()
        req_id = str(row)
        req_states.add_request(req_id, prompt_len, history, prompt_len)
        req_idx = req_states.req_id_to_index[req_id]
        sampler.add_request(req_idx, sampling_params)
        idx_mapping_np[row] = req_idx
        pos_np[row] = prompt_len

    for _ in range(warmup_iters):
        sampler.warm_up(reference_logits)

    print(f"Running benchmark: {config_name}")
    print(f"Fused sampling enabled: {fused_sampling}")
    print(f"Batch size: {batch_size}, Vocab size: {vocab_size}")
    print(f"Warmup iterations: {warmup_iters}, Benchmark iterations: {benchmark_iters}")

    metrics = PerformanceContext("SAMPLER")
    for _ in range(benchmark_iters):
        logits.copy_(reference_logits)
        metrics.start_pass()
        metrics.mark_phase(Phase.DECODE)
        start = time.perf_counter()
        output = sampler(
            logits,
            idx_mapping_np=idx_mapping_np,
            pos_np=pos_np,
            num_sampled_np=num_sampled_np,
        )
        # Reading the tokens waits for sampling to finish before stopping the timer.
        output.sampled_token_ids.tolist()
        metrics.add_graph_time(time.perf_counter() - start)
        metrics.end_pass()
    metrics.print_stats()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Request count.")
    parser.add_argument(
        "--vocab-size", type=int, default=151936, help="Vocabulary size."
    )
    parser.add_argument("--warmup-iters", type=int, default=8, help="Warm-up passes.")
    parser.add_argument("--benchmark-iters", type=int, default=8, help="Timed calls.")
    parser.add_argument(
        "--use-fused-sampling",
        action="store_true",
        help="Fuse supported penalties and min_p into sampling graphs.",
    )
    parser.add_argument(
        "--benchmark-config",
        choices=BENCHMARK_CONFIGS,
        default="greedy",
        help="Sampling preset.",
    )
    args = parser.parse_args()

    if min(args.batch_size, args.vocab_size, args.benchmark_iters) < 1:
        parser.error(
            "batch size, vocabulary size, and benchmark iterations must be positive"
        )
    if args.warmup_iters < 0:
        parser.error("warmup iterations must be nonnegative")
    if args.use_fused_sampling and not supports_vocab(args.vocab_size):
        parser.error("--vocab-size is unsupported with --use-fused-sampling")

    run_benchmark(
        args.benchmark_config,
        args.batch_size,
        args.vocab_size,
        args.warmup_iters,
        args.benchmark_iters,
        fused_sampling=args.use_fused_sampling,
    )


if __name__ == "__main__":
    main()
