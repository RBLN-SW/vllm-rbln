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

import json
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import CacheConfig, LoRAConfig, PoolerConfig, set_current_vllm_config
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.pooler.seqwise.methods import LastPool
from vllm.model_executor.layers.pooler.tokwise.methods import AllPool
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.worker.cpu.sampler import CPUSampler

from vllm_rbln.config import OptimumRBLNConfig
from vllm_rbln.model_executor.models.optimum.model_base import (
    RBLNOptimumMultimodalMixin,
)
from vllm_rbln.model_executor.models.optimum.whisper import (
    RBLNOptimumWhisperForConditionalGeneration,
)
from vllm_rbln.model_executor.models.optimum_model_input import KVCacheCopyError
from vllm_rbln.v1.core.optimum_scheduler import RBLNSchedulerOutput
from vllm_rbln.v1.sample.rbln_sampler import RBLNSampler
from vllm_rbln.v1.worker.optimum_cpu_ops import gumbel_sample, post_update
from vllm_rbln.v1.worker.optimum_model_runner_v2 import RBLNOptimumModelRunnerV2
from vllm_rbln.v1.worker.optimum_worker import RBLNOptimumWorker


@pytest.mark.parametrize(
    ("decoder_batch_sizes", "expected_buckets", "bucket_size"),
    [(None, (1, 2, 4, 6), 4), ((6, 5, 2), (1, 2, 5, 6), 5)],
)
def test_npu_sampler_buckets_reuse_logits(
    monkeypatch, decoder_batch_sizes, expected_buckets, bucket_size
):
    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler", lambda graph, _: graph
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16, get_vocab_size=lambda: 4, dtype=torch.float32
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=6, max_num_batched_tokens=16),
        additional_config=OptimumRBLNConfig(use_custom_sampler=True),
    )
    runner = make_runner(config)
    runner.load_model(model=Mock(model=None, decoder_batch_sizes=decoder_batch_sizes))
    sampler = runner.sampler
    assert isinstance(sampler, RBLNSampler)
    assert sampler._bucket_sizes == expected_buckets
    logits = torch.tensor(
        [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]
    )
    single_logits = logits[:1]
    assert sampler._prepare_logits(single_logits) is single_logits

    padded_logits = sampler._prepare_logits(logits)
    assert padded_logits.shape == (bucket_size, 4)
    torch.testing.assert_close(padded_logits[:3], logits)
    assert padded_logits[3:].count_nonzero().item() == 0

    padded_logits[3:].fill_(5.0)
    reordered_logits = logits.flip(0)
    assert sampler._prepare_logits(reordered_logits) is padded_logits
    torch.testing.assert_close(padded_logits[:3], reordered_logits)
    assert padded_logits[3:].count_nonzero().item() == 0


def make_runner(config: SimpleNamespace) -> RBLNOptimumModelRunnerV2:
    config.reasoning_config = None
    config.lora_config = getattr(config, "lora_config", None)
    config.model_config.runner_type = getattr(
        config.model_config, "runner_type", "generate"
    )
    config.model_config.is_encoder_decoder = getattr(
        config.model_config, "is_encoder_decoder", False
    )
    if not hasattr(config, "additional_config"):
        config.additional_config = OptimumRBLNConfig(use_custom_sampler=False)
    config.model_config.use_fp64_gumbel = getattr(
        config.model_config, "use_fp64_gumbel", False
    )
    config.model_config.logprobs_mode = getattr(
        config.model_config, "logprobs_mode", "raw_logprobs"
    )
    return RBLNOptimumModelRunnerV2(config, torch.device("cpu"))


@pytest.mark.parametrize(
    ("sampling_mode", "use_grammar"),
    [
        ("cpu", False),
        ("greedy", False),
        ("random", False),
        ("mixed", False),
        ("cpu", True),
        ("mixed", True),
    ],
)
def test_runner_samples_compact_requests_with_optional_buckets(
    monkeypatch, sampling_mode, use_grammar
):
    use_custom_sampler = sampling_mode != "cpu"
    compiled = {}

    def compile_graph(graph, _):
        compiled[graph.__name__] = Mock(wraps=graph)
        return compiled[graph.__name__]

    greedy_op = Mock(side_effect=lambda logits: logits.argmax(dim=-1))
    random_op = Mock(side_effect=lambda probs, top_k, top_p: probs.argmax(dim=-1))
    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler", compile_graph
    )
    monkeypatch.setattr(torch.ops.rbln, "argmax", greedy_op, raising=False)
    monkeypatch.setattr(torch.ops.rbln, "top_k_top_p", random_op, raising=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16,
            get_vocab_size=lambda: 8,
            rswa_window=None,
            dtype=torch.float32,
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=6, max_num_batched_tokens=16),
        additional_config=OptimumRBLNConfig(use_custom_sampler=use_custom_sampler),
    )
    runner = make_runner(config)
    assert not hasattr(runner, "sampler")
    rows = torch.tensor([3, 0, 1])
    logits = torch.zeros(6, 1, 8)
    logits[rows, 0, torch.tensor([7, 2, 4])] = 10.0
    model = Mock(
        return_value=logits,
        model=SimpleNamespace(rbln_config=SimpleNamespace()),
        decoder_batch_sizes=(2, 5, 6),
        decode_layout=lambda cache_slot_ids, block_tables: (6, rows),
    )
    runner.load_model(model=model)
    bucket_logits = None
    if use_custom_sampler:
        assert isinstance(runner.sampler, RBLNSampler)
        assert runner.sampler._bucket_sizes == (1, 2, 5, 6)
        bucket_logits = runner.sampler._logits_buffers[5]
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=[1],
            mm_features=[],
            sampling_params=SamplingParams(
                temperature=0
                if sampling_mode == "greedy"
                or (sampling_mode == "mixed" and req_id != "b")
                else 0.7,
                top_k=1 if sampling_mode != "mixed" else 0,
                top_p=0.75 if sampling_mode == "mixed" else 1.0,
                seed=None if use_custom_sampler else 42,
                structured_outputs=StructuredOutputsParams(choice=["test"])
                if use_grammar and req_id in ("a", "c")
                else None,
                min_tokens=2 if use_grammar and req_id == "c" else 0,
                stop_token_ids=[5] if use_grammar and req_id == "c" else None,
            ),
            pooling_params=None,
            block_ids=([2 + row],),
            num_computed_tokens=1,
            lora_request=None,
            prefill_token_ids=[1],
        )
        for req_id, row in zip(("a", "b", "c"), rows.tolist(), strict=True)
    ]
    output.cache_slot_id_dict = {"a": 3, "b": 0, "c": 1}
    output.dummy_block = 7
    output.num_scheduled_tokens = {"a": 1, "b": 1, "c": 1}
    output.total_num_scheduled_tokens = 3
    output.has_structured_output_requests = use_grammar
    grammar_output = (
        GrammarOutput(["c", "a"], np.array([[1 << 5], [1 << 6]], dtype=np.int32))
        if use_grammar
        else None
    )

    if sampling_mode == "random":
        seeded_output = replace(
            output,
            scheduled_new_reqs=[
                replace(
                    output.scheduled_new_reqs[0],
                    sampling_params=SamplingParams(temperature=0.7, seed=42),
                )
            ],
        )
        with pytest.raises(NotImplementedError, match="per-request seeds"):
            runner.add_requests(seeded_output)
        assert runner.req_states.num_reqs == 0

    assert runner.execute_model(output) is None
    with (
        patch.object(
            CPUSampler, "sample", autospec=True, side_effect=CPUSampler.sample
        ) as upstream_sample,
        patch(
            "vllm_rbln.v1.sample.rbln_sampler.gumbel_sample", wraps=gumbel_sample
        ) as kernel,
    ):
        sample = runner.sample_tokens(grammar_output)
    upstream_sample.assert_called_once()
    assert sample is not None
    assert sample.req_ids == ["a", "b", "c"]
    assert sample.sampled_token_ids == (
        [[6], [2], [5]] if use_grammar else [[7], [2], [4]]
    )
    if use_custom_sampler:
        kernel.assert_not_called()
        if sampling_mode == "greedy":
            greedy_op.assert_called_once()
            random_op.assert_not_called()
            graph = compiled["rbln_greedy_sample"]
        else:
            random_op.assert_called_once()
            greedy_op.assert_not_called()
            graph = compiled["rbln_top_k_top_p_sample"]
            scaled_logits, temperature, top_k, top_p = graph.call_args.args
            assert temperature is None
            if sampling_mode == "mixed":
                outer_max = 0.0 if use_grammar else 10.0
                assert scaled_logits[:3].amax(dim=-1).tolist() == pytest.approx(
                    [outer_max, 10.0 / 0.7, outer_max]
                )
                assert top_k.tolist() == [1, 8, 1, 8, 8]
                assert top_p.tolist() == [1.0, 0.75, 1.0, 1.0, 1.0]
            else:
                assert scaled_logits[:3].amax(dim=-1).tolist() == pytest.approx(
                    [10.0 / 0.7] * 3
                )
                assert top_k.tolist() == [1, 1, 1, 8, 8]
                assert top_p is None
        kernel_logits = graph.call_args.args[0]
        assert kernel_logits is bucket_logits
        assert kernel_logits[3:].count_nonzero().item() == 0
    else:
        kernel.assert_called_once()
        assert kernel.call_args.args[0].shape == (3, 8)
        assert not compiled


@pytest.mark.parametrize(
    (
        "use_custom_sampler",
        "use_fused_sampling",
        "vocab_size",
        "logprobs_mode",
        "fused",
    ),
    [
        (False, False, 4, "raw_logprobs", False),
        (True, False, 8192, "raw_logprobs", False),
        (True, True, 8192, "raw_logprobs", True),
        (True, True, 8193, "raw_logprobs", False),
        (True, True, 8192, "processed_logits", False),
    ],
)
def test_min_p_filters_only_requests_that_enable_it(
    monkeypatch,
    use_custom_sampler,
    use_fused_sampling,
    vocab_size,
    logprobs_mode,
    fused,
):
    compiled = {}

    def compile_graph(graph, _):
        compiled[graph.__name__] = Mock(wraps=graph)
        return compiled[graph.__name__]

    npu_op = Mock(side_effect=lambda probs, top_k, top_p: probs.argmax(dim=-1))
    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler", compile_graph
    )
    monkeypatch.setattr(torch.ops.rbln, "top_k_top_p", npu_op, raising=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16,
            get_vocab_size=lambda: vocab_size,
            rswa_window=None,
            dtype=torch.float32,
            logprobs_mode=logprobs_mode,
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        additional_config=OptimumRBLNConfig(
            use_custom_sampler=use_custom_sampler,
            use_fused_sampling=use_fused_sampling,
        ),
    )
    runner = make_runner(config)
    runner.load_model(model=torch.nn.Module())
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=[1],
            mm_features=[],
            sampling_params=SamplingParams(temperature=0.5, min_p=min_p),
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=1,
            lora_request=None,
            prefill_token_ids=[1],
        )
        for req_id, min_p in [("unfiltered", 0.0), ("filtered", 0.5), ("other", 0.0)]
    ]
    output.num_scheduled_tokens = {"unfiltered": 1, "filtered": 1, "other": 1}
    output.total_num_scheduled_tokens = 3
    runner.add_requests(output)
    batch_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
    assert batch_state is not None
    input_batch = runner.prepare_inputs(output, batch_state)
    logits = torch.zeros(3, 1, vocab_size)
    logits[:, 0, 1:3] = torch.tensor([2.0, 1.5])

    with patch(
        "vllm_rbln.v1.sample.rbln_sampler.gumbel_sample", wraps=gumbel_sample
    ) as cpu_op:
        sampled, _, _ = runner.sample(logits, input_batch, None)

    assert sampled.sampled_token_ids[1].item() == 1
    assert ("rbln_min_p_sample" in compiled) is fused
    if use_custom_sampler:
        cpu_op.assert_not_called()
        candidates = npu_op.call_args.args[0] > 0.0
    else:
        npu_op.assert_not_called()
        candidates = cpu_op.call_args.args[0].isfinite()
    assert candidates[:3].sum(dim=1).tolist() == [vocab_size, 1, vocab_size]
    if fused:
        graph_logits, temperature, top_k, top_p, log_min_p = compiled[
            "rbln_min_p_sample"
        ].call_args.args
        assert temperature is None
        assert graph_logits[1, 2].item() == 3.0
        assert top_k.tolist() == [vocab_size] * 4
        assert top_p.tolist() == [1.0] * 4
        torch.testing.assert_close(log_min_p, torch.tensor([0.0, 0.5, 0.0, 0.0]).log())


@pytest.mark.parametrize(
    ("custom", "fused", "vocab_size", "temperature", "min_p", "constraint", "graphs"),
    [
        (False, False, 8, 0.0, 0.0, None, []),
        (True, False, 8192, 0.0, 0.0, None, ["rbln_greedy_sample"]),
        (True, True, 8193, 0.0, 0.0, None, ["rbln_greedy_sample"]),
        (True, True, 8192, 0.0, 0.0, None, ["fused_greedy"]),
        (True, True, 8192, 0.5, 0.0, None, ["fused_top_k_top_p"]),
        (True, True, 8192, 0.5, 0.7, None, ["fused_penalize", "rbln_min_p_sample"]),
        (False, False, 8, 0.0, 0.0, "min_tokens", []),
        (True, True, 8192, 0.0, 0.0, "min_tokens", ["rbln_greedy_sample"]),
        (True, True, 8192, 0.0, 0.0, "min_tokens_reached", ["fused_greedy"]),
        (False, False, 8, 0.0, 0.0, "bad_words", []),
        (True, True, 8192, 0.0, 0.0, "bad_words", ["rbln_greedy_sample"]),
    ],
)
def test_sampler_applies_bias_and_penalties_before_sampling(
    monkeypatch, custom, fused, vocab_size, temperature, min_p, constraint, graphs
):
    calls = []

    def compile_graph(graph, _):
        def run(*args):
            calls.append(graph.__name__)
            return graph(*args)

        return run

    greedy_op = Mock(side_effect=lambda logits: logits.argmax(dim=-1))
    random_op = Mock(side_effect=lambda probs, top_k, top_p: probs.argmax(dim=-1))
    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler", compile_graph
    )
    monkeypatch.setattr(torch.ops.rbln, "argmax", greedy_op, raising=False)
    monkeypatch.setattr(torch.ops.rbln, "top_k_top_p", random_op, raising=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16,
            get_vocab_size=lambda: vocab_size,
            rswa_window=None,
            dtype=torch.float32,
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        additional_config=OptimumRBLNConfig(
            use_custom_sampler=custom, use_fused_sampling=fused
        ),
    )
    runner = make_runner(config)
    runner.load_model(model=torch.nn.Module())
    min_tokens = {"min_tokens": 4, "min_tokens_reached": 3}.get(constraint, 0)
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=[1, 2],
            mm_features=[],
            sampling_params=params,
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=4,
            lora_request=None,
            prefill_token_ids=[1, 2, 3, 3],
        )
        for req_id, params in [
            (
                "penalized",
                SamplingParams(
                    temperature=temperature,
                    min_p=min_p,
                    min_tokens=min_tokens,
                    stop_token_ids=[1] if min_tokens else None,
                    bad_words=["test"] if constraint == "bad_words" else None,
                    _bad_words_token_ids=[[3, 1]]
                    if constraint == "bad_words"
                    else None,
                    repetition_penalty=2.0,
                    frequency_penalty=0.75,
                    presence_penalty=0.25,
                    logit_bias={1: 3.0, 4: 1.5},
                ),
            ),
            ("plain", SamplingParams(temperature=0)),
            ("other", SamplingParams(temperature=0)),
        ]
    ]
    output.num_scheduled_tokens = {req.req_id: 1 for req in output.scheduled_new_reqs}
    output.total_num_scheduled_tokens = 3
    runner.add_requests(output)
    batch_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
    assert batch_state is not None
    input_batch = runner.prepare_inputs(output, batch_state)
    logits = torch.zeros(3, 1, vocab_size)
    logits[:, 0, :5] = torch.tensor([0.0, 3.0, -2.0, 5.0, 1.0])

    sampler_output, num_sampled, num_rejected = runner.sample(logits, input_batch, None)

    masks_token = constraint in ("min_tokens", "bad_words")
    assert sampler_output.sampled_token_ids[:, 0].tolist() == [
        4 if masks_token else 1,
        3,
        3,
    ]
    assert [name.split("_4x", 1)[0] for name in calls] == graphs
    expected_logits = logits[:, 0].clone()
    expected_logits[0, :5] = torch.tensor([0.0, 3.0, -4.0, 0.75, 2.5])
    if masks_token:
        expected_logits[0, 1] = -torch.inf
    if temperature:
        expected_logits[0] /= temperature
        if min_p:
            expected_logits[0, torch.arange(vocab_size) != 1] = -torch.inf
        probabilities = random_op.call_args.args[0]
        torch.testing.assert_close(probabilities[:3], expected_logits.softmax(dim=-1))
        assert probabilities[3].count_nonzero().item() == vocab_size
    elif custom:
        torch.testing.assert_close(greedy_op.call_args.args[0][:3], expected_logits)

    if not custom or graphs == ["fused_greedy"]:
        processed = runner.sampler.apply_sampling_params(
            logits[:, 0],
            input_batch.expanded_idx_mapping,
            input_batch.idx_mapping,
            input_batch.idx_mapping_np,
            input_batch.positions[input_batch.logits_indices],
            input_batch.input_ids[input_batch.logits_indices],
            input_batch.expanded_local_pos,
            input_batch.seq_lens_cpu_upper_bound.numpy(),
            skip_top_k_top_p=True,
        )
        torch.testing.assert_close(processed, expected_logits)

    if graphs == ["fused_greedy"]:
        runner.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
        )
        batch_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
        assert batch_state is not None
        input_batch = runner.prepare_inputs(output, batch_state)
        sampler_output, _, _ = runner.sample(logits, input_batch, None)
        # Token 1 now pays output penalties, leaving token 4 as the best candidate.
        assert sampler_output.sampled_token_ids[:, 0].tolist() == [4, 3, 3]


@pytest.mark.parametrize(
    ("use_custom_sampler", "logprobs_mode"),
    [
        (False, "raw_logprobs"),
        (True, "raw_logits"),
        (True, "processed_logprobs"),
        (True, "processed_logits"),
    ],
)
def test_runner_scores_output_tokens(monkeypatch, use_custom_sampler, logprobs_mode):
    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler", lambda graph, _: graph
    )
    random_op = Mock(side_effect=lambda probs, k, p: probs.argmax(dim=-1))
    monkeypatch.setattr(torch.ops.rbln, "top_k_top_p", random_op, raising=False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8,
            get_vocab_size=lambda: 5,
            rswa_window=None,
            dtype=torch.float32,
            logprobs_mode=logprobs_mode,
        ),
        cache_config=CacheConfig(block_size=8, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=8),
        additional_config=OptimumRBLNConfig(use_custom_sampler=use_custom_sampler),
    )
    logits = torch.arange(15, 20, dtype=torch.float32).reshape(1, 1, 5)
    model = Mock(return_value=logits, model=None, decoder_batch_sizes=None)
    runner = make_runner(config)
    runner.load_model(model=model)
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id="prompt",
            prompt_token_ids=[0, 1, 2, 3],
            mm_features=[],
            sampling_params=SamplingParams(
                temperature=0.5,
                top_k=1,
                logprobs=1,
                logprob_token_ids=[0],
            ),
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=[0, 1, 2, 3],
        )
    ]
    output.num_scheduled_tokens = {"prompt": 4}
    output.total_num_scheduled_tokens = 4
    output.cache_slot_id_dict = {"prompt": 0}

    for params in (
        SamplingParams(prompt_logprobs=0),
        SamplingParams(prompt_logprob_token_ids=[[0], [0], [0]]),
    ):
        rejected_output = replace(
            output,
            scheduled_new_reqs=[
                replace(output.scheduled_new_reqs[0], sampling_params=params)
            ],
        )
        with pytest.raises(NotImplementedError, match="prompt_logprobs"):
            runner.add_requests(rejected_output)
        assert runner.req_states.num_reqs == 0

    assert runner.execute_model(output) is None
    result = runner.sample_tokens(None)
    assert result.sampled_token_ids == [[4]]
    assert result.logprobs.logprob_token_ids.tolist() == [[4, 0]]
    if logprobs_mode == "processed_logits":
        assert result.logprobs.logprobs.tolist() == [[38.0, -torch.inf]]
    elif logprobs_mode == "processed_logprobs":
        assert result.logprobs.logprobs.tolist() == [[0.0, -torch.inf]]
    elif logprobs_mode == "raw_logits":
        assert result.logprobs.logprobs.tolist() == [[19.0, 15.0]]
    else:
        torch.testing.assert_close(
            torch.from_numpy(result.logprobs.logprobs),
            logits[0, -1:].log_softmax(dim=-1)[:, [4, 0]],
        )
    if logprobs_mode.startswith("processed"):
        probs, k, p = random_op.call_args.args
        assert probs.tolist() == [[0.0, 0.0, 0.0, 0.0, 1.0]]
        assert k is None and p is None


def test_runner_selects_compiled_loras_in_graph_row_order():
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16, get_vocab_size=lambda: 8, rswa_window=None
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        lora_config=LoRAConfig(max_loras=2),
    )
    first = LoRARequest("first", 1, "/adapters/first")
    second = LoRARequest("second", 2, "/adapters/second")
    adapter_ids = []
    compiled_model = SimpleNamespace(
        rbln_config=SimpleNamespace(
            use_lora=True, lora_config=SimpleNamespace(adapters=[first, second])
        ),
        set_lora_int_ids=lambda ids: adapter_ids.append(ids.tolist()),
    )
    model = Mock(
        model=compiled_model,
        side_effect=lambda model_input: torch.zeros(
            model_input.padded_batch_size, 1, 8
        ),
        decode_layout=lambda cache_slot_ids, block_tables: (
            4,
            cache_slot_ids.to(torch.long),
        ),
    )
    runner = make_runner(config)
    runner.load_model(model=model)
    worker = object.__new__(RBLNOptimumWorker)
    worker.model_runner = runner
    assert worker.list_loras() == {1, 2}
    assert worker.add_lora(second)
    with pytest.raises(ValueError, match="must match an adapter"):
        worker.add_lora(LoRARequest("second", 2, "/adapters/different"))

    for req_id, slot, lora_request in (
        ("a", 3, second),
        ("b", 0, None),
        ("c", 1, first),
    ):
        output = RBLNSchedulerOutput.make_empty()
        output.scheduled_new_reqs = [
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=[1, 2],
                mm_features=[],
                sampling_params=SamplingParams(temperature=0),
                pooling_params=None,
                block_ids=([slot + 2],),
                num_computed_tokens=0,
                lora_request=lora_request,
                prefill_token_ids=[1, 2],
            )
        ]
        output.num_scheduled_tokens = {req_id: 2}
        output.total_num_scheduled_tokens = 2
        output.cache_slot_id_dict = {req_id: slot}
        assert runner.execute_model(output) is None
        runner.sample_tokens(None)
    assert adapter_ids == [[2], [0], [1]]

    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["a", "b", "c"],
        new_token_ids=[],
        new_block_ids=[None, None, None],
        num_computed_tokens=[2, 2, 2],
        num_output_tokens=[1, 1, 1],
    )
    output.num_scheduled_tokens = {"a": 1, "b": 1, "c": 1}
    output.total_num_scheduled_tokens = 3
    output.cache_slot_id_dict = {"a": 3, "b": 0, "c": 1}
    output.dummy_block = 7
    assert runner.execute_model(output) is None
    runner.sample_tokens(None)
    assert adapter_ids[-1] == [0, 1, 0, 2]

    finished = RBLNSchedulerOutput.make_empty()
    finished.finished_req_ids = {"a", "c"}
    runner.finish_requests(finished)
    assert runner.lora_state.lora_requests == {}


def test_load_model_reads_batch_sort_from_language_graph():
    class MultimodalModel(torch.nn.Module, RBLNOptimumMultimodalMixin):
        def get_language_model(self):
            return SimpleNamespace(
                rbln_config=SimpleNamespace(requires_batch_sort=True)
            )

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64,
            get_vocab_size=lambda: 64,
            get_hidden_size=lambda: 2,
            uses_mrope=False,
            dtype=torch.float32,
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    model = MultimodalModel()
    model.model = SimpleNamespace(
        rbln_config=SimpleNamespace(requires_batch_sort=False)
    )

    runner.load_model(model=model)

    assert runner.sort_batch_by_length


@pytest.mark.parametrize(
    ("runner_type", "can_generate", "transcription_only", "expected_tasks"),
    [
        ("generate", True, False, ("generate",)),
        ("generate", False, False, ()),
        ("generate", True, True, ("transcription",)),
        (
            "pooling",
            True,
            False,
            ("classify", "embed", "token_classify", "token_embed"),
        ),
    ],
)
def test_get_model_and_supported_tasks(
    runner_type, can_generate, transcription_only, expected_tasks
):
    class Model(torch.nn.Module):
        def __init__(self, vllm_config):
            super().__init__()
            self.compute_logits = Mock() if can_generate else None
            self.supports_transcription = transcription_only
            self.supports_transcription_only = transcription_only
            self.is_pooling_model = runner_type == "pooling"
            if self.is_pooling_model:
                self.pooler = LastPool()

        def embed_input_ids(self, input_ids):
            return input_ids

        def forward(self, input_ids, positions):
            return input_ids

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64,
            get_vocab_size=lambda: 64,
            runner_type=runner_type,
            get_pooling_task=lambda tasks: "embed",
            pooler_config=PoolerConfig(seq_pooling_type="LAST"),
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    model = Model(config)
    runner.load_model(model=model)

    assert runner.get_model() is model
    assert runner.get_supported_tasks() == expected_tasks


@pytest.mark.parametrize("use_custom_sampler", [False, True])
def test_whisper_prefill_batches_audio_and_constrains_language_tokens(
    monkeypatch, use_custom_sampler
):
    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler", lambda graph, _: graph
    )
    monkeypatch.setattr(
        torch.ops.rbln, "argmax", lambda logits: logits.argmax(dim=-1), raising=False
    )
    vocab_size = 8192
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16,
            get_vocab_size=lambda: vocab_size,
            is_encoder_decoder=True,
            rswa_window=None,
            dtype=torch.float32,
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
        additional_config=OptimumRBLNConfig(
            use_custom_sampler=use_custom_sampler, use_fused_sampling=use_custom_sampler
        ),
    )
    model = RBLNOptimumWhisperForConditionalGeneration.__new__(
        RBLNOptimumWhisperForConditionalGeneration
    )
    torch.nn.Module.__init__(model)
    model.batch_size = model.decoder_batch_size = 2
    model.dec_max_seq_len = 16
    model.dec_lengths = [0, 0]
    logits = torch.zeros(2, 1, vocab_size)
    logits[:, :, 3] = 9
    logits[:, :, 6] = 2
    model.model = SimpleNamespace(
        encoder=Mock(),
        decoder=Mock(return_value=SimpleNamespace(logits=logits)),
        rbln_config=SimpleNamespace(dtype=torch.float32),
    )
    runner = make_runner(config)
    runner.load_model(model=model)
    assert runner.get_supported_tasks() == ("transcription",)
    input_features = torch.ones(80, 16)
    audio = MultiModalFeatureSpec(
        data=MultiModalKwargsItem(
            {
                "input_features": MultiModalFieldElem(
                    data=input_features, field=MultiModalBatchedField()
                )
            }
        ),
        modality="audio",
        identifier="audio",
        mm_position=PlaceholderRange(offset=8, length=16),
    )
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id="audio",
            prompt_token_ids=[1],
            mm_features=[audio],
            sampling_params=SamplingParams(
                temperature=0, allowed_token_ids=[5, 6], logit_bias={5: 4.0}, logprobs=1
            ),
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=[1],
        )
    ]
    output.num_scheduled_tokens = {"audio": 1}
    output.total_num_scheduled_tokens = 1
    output.cache_slot_id_dict = {"audio": 0}
    output.dummy_block = 2

    assert runner.execute_model(output) is None
    runner_output = runner.sample_tokens(None)
    assert runner_output.sampled_token_ids == [[5]]
    assert runner_output.logprobs.logprob_token_ids[0, 0] == 5
    audio_kwargs = model.model.encoder.call_args.kwargs
    torch.testing.assert_close(audio_kwargs["input_features"], input_features[None])
    assert audio_kwargs["block_tables"].tolist() == [1]
    assert model.model.decoder.call_args.kwargs["block_tables"].tolist() == [[2], [1]]

    output.scheduled_new_reqs = []
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["audio"],
        new_token_ids=[],
        new_block_ids=[None],
        num_computed_tokens=[1],
        num_output_tokens=[1],
    )
    assert runner.execute_model(output) is None
    assert runner.sample_tokens(None).sampled_token_ids == [[5]]
    model.model.encoder.assert_called_once()
    assert model.model.decoder.call_args.kwargs["cache_position"].tolist() == [[0], [1]]


@pytest.mark.parametrize(
    ("task", "cached_tokens", "use_cached_tokens", "image_offset"),
    [
        ("embed", 0, False, None),
        ("embed", 4, True, None),
        ("token_embed", 4, False, None),
        ("embed", 4, True, 2),
        ("embed", 4, True, 4),
    ],
)
def test_worker_pools_after_optimum_prefill(
    task, cached_tokens, use_cached_tokens, image_offset, monkeypatch, tmp_path
):
    monkeypatch.setenv("VLLM_RBLN_METRICS", "1")
    monkeypatch.setenv("VLLM_RBLN_METRICS_DIR", str(tmp_path))
    image_embedding = torch.tensor([[42.0]])
    image_mrope = torch.arange(18).view(3, 6)

    class Model(torch.nn.Module, RBLNOptimumMultimodalMixin):
        is_pooling_model = True
        supports_mrope = True

        def __init__(self, vllm_config):
            super().__init__()
            self.pooler = LastPool() if task == "embed" else AllPool()
            self.copy_cached_kv_blocks = Mock()
            self.embed_multimodal = Mock(return_value=[image_embedding])
            self.get_mrope_input_positions = Mock(return_value=(image_mrope, 0))

        def embed_input_ids(self, input_ids):
            return input_ids

        def build_prefill_forward_inputs(self, model_input):
            self.prefill_input = model_input
            return model_input

        def forward(self, model_input, **kwargs):
            return model_input.input_tokens[0, :, None].float()

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16,
            get_vocab_size=lambda: 64,
            get_hidden_size=lambda: 1,
            runner_type="pooling",
            get_pooling_task=lambda tasks: task,
            pooler_config=PoolerConfig(seq_pooling_type="LAST"),
            rswa_window=None,
            uses_mrope=True,
            mrope_num_dims=3,
            dtype=torch.float32,
        ),
        cache_config=CacheConfig(
            block_size=4, enable_prefix_caching=bool(cached_tokens)
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=2,
            max_num_batched_tokens=16,
            enable_chunked_prefill=False,
            async_scheduling=False,
        ),
        additional_config=OptimumRBLNConfig(attn_block_size=8, use_custom_sampler=True),
    )
    runner = make_runner(config)
    with set_current_vllm_config(config):
        model = Model(config)
    runner.load_model(model=model)
    assert not hasattr(runner, "sampler")
    worker = SimpleNamespace(
        model_runner=runner, annotate_profile=lambda _: nullcontext(), profiler=None
    )
    tokens = [1, 2, 3, 4, 5, 6]
    mm_features = []
    if image_offset is not None:
        mm_features = [
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                modality="image",
                identifier="image",
                mm_position=PlaceholderRange(offset=image_offset, length=1),
            )
        ]
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id="r0",
            prompt_token_ids=tokens,
            mm_features=mm_features,
            sampling_params=None,
            pooling_params=PoolingParams(task=task),
            block_ids=([2],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=tokens,
        )
    ]
    output.num_scheduled_tokens = {"r0": len(tokens)}
    output.total_num_scheduled_tokens = len(tokens)
    output.cache_slot_id_dict = {"r0": 0}
    if cached_tokens:
        output.block_table_dict = {"r0": torch.tensor([0, 0], dtype=torch.int16)}
        output.cached_block_table = [3]
        output.cached_length = [cached_tokens]

    result = RBLNOptimumWorker.execute_model(worker, output)

    assert result is not None
    assert result.req_ids == ["r0"]
    expected = (
        torch.tensor([6.0])
        if task == "embed"
        else torch.tensor(tokens).float()[:, None]
    )
    torch.testing.assert_close(result.pooler_output[0], expected)
    assert runner.execute_model_state is None
    assert runner._metrics_ctx is not None and not runner._metrics_ctx.in_pass
    req_index = runner.req_states.req_id_to_index["r0"]
    assert runner.req_states.num_computed_tokens_np[req_index] == len(tokens)
    assert model.copy_cached_kv_blocks.call_count == use_cached_tokens
    if image_offset is not None:
        model.get_mrope_input_positions.assert_called_once_with(tokens, mm_features)
        torch.testing.assert_close(
            model.prefill_input.mrope_positions, image_mrope[:, None, cached_tokens:]
        )
        has_image_in_suffix = image_offset >= cached_tokens
        assert model.embed_multimodal.call_count == has_image_in_suffix
        assert model.prefill_input.is_mm_embed.tolist() == [
            [has_image_in_suffix, False]
        ]
        assert len(model.prefill_input.mm_embeds) == int(has_image_in_suffix)
        if has_image_in_suffix:
            torch.testing.assert_close(
                model.prefill_input.mm_embeds[0], image_embedding
            )

    finished = RBLNSchedulerOutput.make_empty()
    finished.finished_req_ids = {"r0"}
    finished.free_encoder_mm_hashes = ["image"]
    RBLNOptimumWorker.execute_model(worker, finished)
    RBLNOptimumWorker.shutdown(worker)
    sections = json.loads((tmp_path / "metrics.json").read_text())["sections"]
    assert set(sections) == {"MODEL + SAMPLE (PREFILL)", "E2E (PREFILL)"}
    assert all(section["call_count"] == 1 for section in sections.values())
    assert runner.pooling_runner is not None
    assert not runner.pooling_runner.pooling_params
    encoder_cache = runner.encoder_cache
    assert encoder_cache is not None
    assert runner.model_state.encoder_cache is encoder_cache
    encoder_runner = runner.model_state.encoder_runner
    assert encoder_runner is not None
    assert encoder_runner.encoder_cache is encoder_cache
    assert not encoder_cache.mm_features
    assert not encoder_cache.encoder_outputs


@pytest.mark.parametrize("cached_tokens", [0, 4])
@pytest.mark.parametrize("uses_mrope", [False, True])
@pytest.mark.parametrize(
    "modalities", [("image", "image"), ("video", "image"), ("video", "video")]
)
def test_multimodal_generation_prepares_inputs_in_decode_graph_order(
    cached_tokens, modalities, uses_mrope
):
    class Model(torch.nn.Module, RBLNOptimumMultimodalMixin):
        supports_mrope = uses_mrope

        def __init__(self):
            super().__init__()
            self.copy_cached_kv_blocks = Mock()
            self.embed_multimodal = Mock(
                side_effect=lambda **kwargs: list(next(iter(kwargs.values())).unbind())
            )

        def get_language_model(self):
            return SimpleNamespace(rbln_config=SimpleNamespace())

        def get_mrope_input_positions(self, input_tokens, mm_features):
            positions = torch.arange(len(input_tokens)).expand(3, -1)
            return positions, -len(mm_features)

        def build_prefill_forward_inputs(self, model_input):
            self.prefill_inputs = model_input
            return model_input

        def build_decode_forward_inputs(self, model_input):
            self.decode_inputs = model_input
            return model_input

        def decode_layout(self, cache_slot_ids, block_tables):
            return 4, cache_slot_ids.to(torch.long)

        def forward(self, model_input):
            logits = torch.zeros(model_input.padded_batch_size, 1, 8)
            logits[:, :, 3] = 1
            return logits

    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16,
            get_vocab_size=lambda: 8,
            get_hidden_size=lambda: 2,
            uses_mrope=uses_mrope,
            mrope_num_dims=3,
            rswa_window=None,
            dtype=torch.float32,
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=True),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        additional_config=OptimumRBLNConfig(
            attn_block_size=8, use_custom_sampler=False
        ),
    )
    runner = make_runner(config)
    model = Model()
    runner.load_model(model=model)
    media = [
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem(
                {
                    (
                        "pixel_values" if modality == "image" else "pixel_values_videos"
                    ): MultiModalFieldElem(
                        data=torch.full((1, 2), float(offset)),
                        field=MultiModalBatchedField(),
                    )
                }
            ),
            modality=modality,
            identifier=f"{modality}-{offset}",
            mm_position=PlaceholderRange(offset=offset, length=1),
        )
        for offset, modality in zip((1, 4), modalities, strict=True)
    ]
    block_table = torch.tensor([0, 0], dtype=torch.int16)
    for req_id, prompt, slot, features in (
        ("media", [1, 2, 3, 4, 5, 6], 3, media),
        ("text", [1, 2, 3], 1, []),
    ):
        output = RBLNSchedulerOutput.make_empty()
        output.scheduled_new_reqs = [
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt,
                mm_features=features,
                sampling_params=SamplingParams(temperature=0),
                pooling_params=None,
                block_ids=([2],),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=prompt,
            )
        ]
        output.cache_slot_id_dict = {req_id: slot}
        output.block_table_dict = {req_id: block_table}
        output.num_scheduled_tokens = {req_id: len(prompt)}
        output.total_num_scheduled_tokens = len(prompt)
        if features and cached_tokens:
            output.cached_block_table = [3]
            output.cached_length = [cached_tokens]

        assert runner.execute_model(output) is None
        if features:
            assert model.prefill_inputs.input_tokens.tolist() == [
                prompt[cached_tokens:]
            ]
            assert model.prefill_inputs.is_mm_embed.tolist() == [
                [offset in (1, 4) for offset in range(cached_tokens, len(prompt))]
            ]
            assert [tensor.tolist() for tensor in model.prefill_inputs.mm_embeds] == [
                [[float(offset)] * 2] for offset in (1, 4) if offset >= cached_tokens
            ]
            if uses_mrope:
                assert (
                    model.prefill_inputs.mrope_positions.tolist()
                    == [[list(range(cached_tokens, len(prompt)))]] * 3
                )
            else:
                assert model.prefill_inputs.mrope_positions is None
        assert runner.sample_tokens(None).sampled_token_ids == [[3]]
        req_index = runner.req_states.req_id_to_index[req_id]
        assert runner.req_states.num_computed_tokens_np[req_index] == len(prompt)

    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["media", "text"],
        new_token_ids=[],
        new_block_ids=[None, None],
        num_computed_tokens=[6, 3],
        num_output_tokens=[1, 1],
    )
    output.num_scheduled_tokens = {"media": 1, "text": 1}
    output.total_num_scheduled_tokens = 2
    output.cache_slot_id_dict = {"media": 3, "text": 1}
    output.block_table_dict = {"media": block_table, "text": block_table}
    output.dummy_block = 7

    assert runner.execute_model(output) is None
    assert model.decode_inputs.input_positions[:, 0].tolist() == [0, 3, 0, 6]
    if uses_mrope:
        assert (
            model.decode_inputs.mrope_positions[:, :, 0].tolist() == [[0, 3, 0, 4]] * 3
        )
    else:
        assert model.decode_inputs.mrope_positions is None
    assert runner.sample_tokens(None).sampled_token_ids == [[3], [3]]
    expected_calls = 1 if cached_tokens else len(set(modalities))
    assert model.embed_multimodal.call_count == expected_calls


@pytest.mark.parametrize(
    ("cache_dtype", "enable_prefix_caching", "expected_dtype"),
    [("auto", False, torch.bfloat16), ("float16", True, torch.float16)],
)
def test_get_kv_cache_spec(cache_dtype, enable_prefix_caching, expected_dtype):
    model_config = SimpleNamespace(
        max_model_len=64,
        dtype=torch.bfloat16,
        get_vocab_size=lambda: 64,
        get_head_size=lambda: 32,
        get_num_layers=Mock(return_value=2),
        get_num_kv_heads=Mock(return_value=4),
    )
    config = SimpleNamespace(
        model_config=model_config,
        cache_config=CacheConfig(
            block_size=16,
            cache_dtype=cache_dtype,
            enable_prefix_caching=enable_prefix_caching,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
        additional_config=OptimumRBLNConfig(attn_block_size=32),
    )
    runner = make_runner(config)

    specs = runner.get_kv_cache_spec()

    expected_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=4, head_size=32, dtype=expected_dtype
    )
    assert specs == {"0": expected_spec, "1": expected_spec}
    model_config.get_num_layers.assert_called_once_with(config.parallel_config)
    model_config.get_num_kv_heads.assert_called_once_with(config.parallel_config)


@pytest.mark.parametrize(
    (
        "runner_type",
        "use_custom_sampler",
        "use_fused_sampling",
        "has_live_request",
        "expected_buckets",
    ),
    [
        ("generate", True, False, False, [1, 2, 5]),
        ("generate", True, True, False, [1, 2, 5]),
        ("generate", True, True, True, []),
        ("generate", False, False, False, []),
        ("pooling", True, False, False, []),
    ],
)
def test_dummy_sampler_run(
    monkeypatch,
    runner_type,
    use_custom_sampler,
    use_fused_sampling,
    has_live_request,
    expected_buckets,
):
    greedy = Mock(side_effect=lambda logits: logits.argmax(dim=-1))
    top_k_top_p = Mock(side_effect=lambda logits, *_: logits.argmax(dim=-1))
    min_p = Mock(side_effect=lambda logits, *_: logits.argmax(dim=-1))
    fused_greedy = Mock(side_effect=lambda logits, *_: logits.argmax(dim=-1))
    fused_top_k_top_p = Mock(side_effect=lambda logits, *_: logits.argmax(dim=-1))
    fused_penalize = Mock(side_effect=lambda logits, *_: logits)
    graphs = {
        "rbln_greedy_sample": greedy,
        "rbln_top_k_top_p_sample": top_k_top_p,
        "rbln_min_p_sample": min_p,
        "fused_greedy": fused_greedy,
        "fused_top_k_top_p": fused_top_k_top_p,
        "fused_penalize": fused_penalize,
    }

    def compile_graph(graph, _):
        name = graph.__name__
        return graphs[name.rsplit("_", 2)[0] if name.startswith("fused_") else name]

    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler",
        compile_graph,
    )
    vocab_size = 8192 if use_fused_sampling else 8
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16,
            get_vocab_size=lambda: vocab_size,
            dtype=torch.float16,
            runner_type=runner_type,
            get_pooling_task=lambda tasks: "embed",
            pooler_config=PoolerConfig(seq_pooling_type="LAST"),
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        additional_config=OptimumRBLNConfig(
            use_custom_sampler=use_custom_sampler, use_fused_sampling=use_fused_sampling
        ),
    )
    runner = make_runner(config)
    with torch._dynamo.config.patch(recompile_limit=1, accumulated_recompile_limit=1):
        runner.load_model(
            model=Mock(model=None, decoder_batch_sizes=(2, 5, 8), pooler=LastPool())
        )
        if runner.is_pooling_model:
            assert torch._dynamo.config.recompile_limit == 1
            assert torch._dynamo.config.accumulated_recompile_limit == 1
            runner.dummy_sampler_run()
            assert not hasattr(runner, "sampler")
            return
        assert torch._dynamo.config.recompile_limit == (12 if use_custom_sampler else 1)
        assert torch._dynamo.config.accumulated_recompile_limit == (
            12 if use_custom_sampler else 1
        )
    if has_live_request:
        runner.req_states.add_request("live", 1, [3], 1, 4)
        req_idx = runner.req_states.req_id_to_index["live"]
        runner.sampler.add_request(req_idx, SamplingParams(temperature=0.7))
    runner.input_buffers.input_ids.fill_(3)
    free_indices = runner.req_states.free_indices.copy()

    with (
        patch.object(runner.sampler, "sample", wraps=runner.sampler.sample) as sample,
        patch.object(
            runner.req_states, "add_request", wraps=runner.req_states.add_request
        ) as register_request,
    ):
        runner.dummy_sampler_run()

    assert sample.call_count == (9 if use_fused_sampling else 5) * len(expected_buckets)
    expected_registrations = (
        3 * sum(min(bucket, runner.max_num_reqs) for bucket in expected_buckets)
        if use_fused_sampling
        else 0
    )
    assert register_request.call_count == expected_registrations
    assert runner.req_states.free_indices == free_indices
    if has_live_request:
        assert runner.req_states.req_id_to_index == {"live": req_idx}
        assert runner.sampler.sampling_states.temperature[req_idx].item() == (
            pytest.approx(0.7)
        )
    else:
        assert runner.req_states.num_reqs == 0
    assert torch.all(runner.input_buffers.input_ids == 3)
    assert [call.args[0].shape for call in greedy.call_args_list] == [
        (bucket, vocab_size) for bucket in expected_buckets
    ]
    assert top_k_top_p.call_count == 4 * len(expected_buckets)
    for index, call in enumerate(top_k_top_p.call_args_list):
        logits, temperature, top_k, top_p = call.args
        bucket = expected_buckets[index // 4]
        assert logits.shape == (bucket, vocab_size)
        assert logits.dtype == torch.float16
        assert temperature is None
        assert (top_k is not None, top_p is not None) == (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        )[index % 4]
        if top_k is not None:
            assert top_k.shape == (bucket,)
            assert top_k.dtype == torch.int32
        if top_p is not None:
            assert top_p.shape == (bucket,)
            assert top_p.dtype == torch.float32

    fused_buckets = expected_buckets if use_fused_sampling else []
    for graph in (fused_greedy, fused_top_k_top_p, fused_penalize):
        assert [call.args[0].shape[0] for call in graph.call_args_list] == fused_buckets
    assert [call.args[0].shape[0] for call in min_p.call_args_list] == [
        bucket for bucket in fused_buckets for _ in range(2)
    ]
    assert [call.args[1] is None for call in min_p.call_args_list] == [
        is_none for _ in fused_buckets for is_none in (True, False)
    ]


@pytest.mark.parametrize(
    ("sort_batch_by_length", "num_computed_long", "expected_req_ids"),
    [
        (False, 32, ["short", "long"]),
        (True, 32, ["long", "short"]),
        (True, 0, ["short", "long"]),
    ],
)
def test_gather_batch_req_state_orders_decode_by_length_when_required(
    sort_batch_by_length, num_computed_long, expected_req_ids
):
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64, get_vocab_size=lambda: 64),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    runner.sort_batch_by_length = sort_batch_by_length
    runner.req_states.add_request("long", 32, list(range(32)), num_computed_long, 8)
    runner.req_states.add_request("short", 8, list(range(8)), 8, 8)
    req_id_to_index = runner.req_states.req_id_to_index.copy()

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"short": 1, "long": 1}
    scheduler_output.total_num_scheduled_tokens = 2

    batch_state, uniform_decode_token_count = runner.gather_batch_req_state(
        scheduler_output, dummy_run=False
    )

    assert batch_state is not None
    assert batch_state.req_ids == expected_req_ids
    assert batch_state.idx_mapping_np.tolist() == [
        req_id_to_index[req_id] for req_id in expected_req_ids
    ]
    assert batch_state.num_scheduled_tokens.tolist() == [1, 1]
    assert batch_state.prefill_len_np.tolist() == [
        {"short": 8, "long": 32}[req_id] for req_id in expected_req_ids
    ]
    assert batch_state.is_prefilling_np.tolist() == [
        req_id == "long" and num_computed_long == 0 for req_id in expected_req_ids
    ]
    assert uniform_decode_token_count == (1 if num_computed_long else None)
    assert runner.req_states.req_id_to_index == req_id_to_index


@pytest.mark.parametrize(
    ("token_ids", "next_prefill_token"),
    [([9, 8, 7, 6, 5], 5), ([9, 8, 7, 6], 0)],
)
def test_prepare_inputs_for_single_chunked_prefill(token_ids, next_prefill_token):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64, get_vocab_size=lambda: 64, rswa_window=None
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    runner.req_states.add_request("prompt", len(token_ids), token_ids, 2, 8)
    req_index = runner.req_states.req_id_to_index["prompt"]
    runner.req_states.next_prefill_tokens[0, req_index] = 63

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = {"prompt": 2}
    scheduler_output.total_num_scheduled_tokens = 2
    batch_req_state, _ = runner.gather_batch_req_state(
        scheduler_output, dummy_run=False
    )
    assert batch_req_state is not None

    input_batch = runner.prepare_inputs(scheduler_output, batch_req_state)

    assert input_batch.req_ids == ["prompt"]
    assert input_batch.idx_mapping.tolist() == [req_index]
    assert input_batch.input_ids.tolist() == [7, 6]
    assert input_batch.positions.tolist() == [2, 3]
    assert input_batch.query_start_loc.tolist() == [0, 2]
    assert input_batch.seq_lens.tolist() == [4]
    assert input_batch.logits_indices.tolist() == [1]
    assert (
        runner.req_states.next_prefill_tokens[0, req_index].item() == next_prefill_token
    )


@pytest.mark.parametrize("has_query_start_loc", [False, True])
def test_post_update_matches_cpu_op_state_updates(has_query_start_loc):
    num_computed_tokens = torch.tensor([3, 4, 5], dtype=torch.int32)
    last_sampled_tokens = torch.tensor([[1], [2], [4]])
    all_token_ids = torch.zeros((3, 8), dtype=torch.int32)
    total_len = torch.tensor([4, 5, 6], dtype=torch.int32)
    output_bin_counts = torch.zeros((3, 8), dtype=torch.int32)

    post_update(
        torch.tensor([2, -1, 0]),
        num_computed_tokens,
        last_sampled_tokens,
        output_bin_counts,
        torch.tensor([[3, 3], [7, 0], [6, 0]]),
        torch.tensor([2, 1, 0], dtype=torch.int32),
        torch.tensor([1, 0, 0], dtype=torch.int32),
        torch.tensor([0, 3, 4, 6], dtype=torch.int32) if has_query_start_loc else None,
        all_token_ids,
        total_len,
    )

    assert num_computed_tokens.tolist() == (
        [5, 4, 7] if has_query_start_loc else [3, 4, 4]
    )
    assert last_sampled_tokens[:, 0].tolist() == [1, 2, 3]
    assert total_len.tolist() == [4, 5, 8]
    assert all_token_ids.nonzero().tolist() == [[2, 6], [2, 7]]
    assert all_token_ids[2, 6:].tolist() == [3, 3]
    assert output_bin_counts.nonzero().tolist() == [[2, 3]]
    assert output_bin_counts[2, 3].item() == 2


@pytest.mark.parametrize("use_fp64_gumbel", [False, True])
def test_sampling_states_follow_batch_order_and_reset_on_slot_reuse(use_fp64_gumbel):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64,
            get_vocab_size=lambda: 64,
            rswa_window=None,
            use_fp64_gumbel=use_fp64_gumbel,
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    model = torch.nn.Module()
    model.model = SimpleNamespace(rbln_config=SimpleNamespace(requires_batch_sort=True))
    runner.load_model(model=model)
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id=req_id,
            prompt_token_ids=[1] * length,
            mm_features=[],
            sampling_params=params,
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=length,
            lora_request=None,
            prefill_token_ids=[1] * length,
        )
        for req_id, length, params in [
            ("short", 4, SamplingParams(temperature=0.5, top_k=4, top_p=0.5, seed=11)),
            ("long", 8, SamplingParams(temperature=2.0, top_k=8, top_p=0.75, seed=23)),
        ]
    ]
    output.num_scheduled_tokens = {"short": 1, "long": 1}
    output.total_num_scheduled_tokens = 2
    runner.add_requests(output)

    batch_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
    assert batch_state is not None
    input_batch = runner.prepare_inputs(output, batch_state)
    assert input_batch.req_ids == ["long", "short"]
    idx_mapping = input_batch.idx_mapping
    states = runner.sampler.sampling_states
    assert states.temperature[idx_mapping].tolist() == [2.0, 0.5]
    assert states.top_k[idx_mapping].tolist() == [8, 4]
    assert states.top_p[idx_mapping].tolist() == [0.75, 0.5]
    assert states.seeds[idx_mapping].tolist() == [23, 11]
    assert states.any_explicit_seed(input_batch.idx_mapping_np)

    logits = torch.arange(64, dtype=torch.float32).view(1, 1, 64).repeat(2, 1, 1) / 4
    sampled, _, _ = runner.sample(logits, input_batch, None)
    long_token, short_token = sampled.sampled_token_ids[:, 0].tolist()
    assert long_token in range(58, 64)
    assert short_token in (62, 63)

    runner.sort_batch_by_length = False
    batch_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
    assert batch_state is not None
    input_batch = runner.prepare_inputs(output, batch_state)
    assert input_batch.req_ids == ["short", "long"]
    sampled, _, _ = runner.sample(logits, input_batch, None)
    assert sampled.sampled_token_ids[:, 0].tolist() == [short_token, long_token]

    long_slot = runner.req_states.req_id_to_index["long"]
    output.finished_req_ids = {"long"}
    runner.finish_requests(output)
    output.scheduled_new_reqs = [
        replace(
            output.scheduled_new_reqs[1],
            req_id="replacement",
            sampling_params=SamplingParams(temperature=0),
        )
    ]
    runner.add_requests(output)
    assert runner.req_states.req_id_to_index["replacement"] == long_slot
    assert states.temperature[long_slot].item() == 0.0
    assert states.top_k[long_slot].item() == 64
    assert states.top_p[long_slot].item() == 1.0
    assert not states.seeds_set[long_slot]

    output.num_scheduled_tokens = {"short": 1, "replacement": 1}
    batch_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
    assert batch_state is not None
    input_batch = runner.prepare_inputs(output, batch_state)
    sampled, _, _ = runner.sample(logits, input_batch, None)
    assert sampled.sampled_token_ids[:, 0].tolist() == [short_token, 63]


def test_execute_model_rejects_dummy_run_before_updating_requests():
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64, get_vocab_size=lambda: 64),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    runner.req_states.add_request("live", 1, [1], 1, 8)
    output = RBLNSchedulerOutput.make_empty()
    output.finished_req_ids = {"live"}

    with pytest.raises(NotImplementedError, match="does not support dummy runs"):
        runner.execute_model(output, dummy_run=True)

    assert "live" in runner.req_states.req_id_to_index


@pytest.mark.parametrize(
    ("enable_prefix_caching", "copy_error", "start"),
    [(False, None, 0), (True, None, 16), (True, KVCacheCopyError("copy failed"), 0)],
)
def test_execute_model_prepares_prefill_graph_inputs(
    enable_prefix_caching, copy_error, start
):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64, get_vocab_size=lambda: 64, rswa_window=None
        ),
        cache_config=CacheConfig(
            block_size=16, enable_prefix_caching=enable_prefix_caching
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
        additional_config=OptimumRBLNConfig(attn_block_size=32),
    )
    runner = make_runner(config)
    hidden_states = torch.arange(20).view(20, 1)
    runner.model = Mock(return_value=hidden_states)
    runner.model.copy_cached_kv_blocks.side_effect = copy_error
    output = RBLNSchedulerOutput.make_empty()
    tokens = list(range(20))
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id="prompt",
            prompt_token_ids=tokens,
            mm_features=[],
            sampling_params=None,
            pooling_params=None,
            block_ids=([2, 3],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=tokens,
        )
    ]
    output.num_scheduled_tokens = {"prompt": 20}
    output.total_num_scheduled_tokens = 20
    output.cache_slot_id_dict = {"prompt": 1}
    if enable_prefix_caching:
        output.block_table_dict = {"prompt": torch.tensor([5, 0], dtype=torch.int16)}
        output.cached_block_table = [7]
        output.cached_length = [16]

    assert runner.execute_model(output) is None

    model_input = runner.model.call_args.args[0]
    assert model_input.is_prompt
    assert model_input.input_tokens.tolist() == [tokens[start:]]
    assert model_input.input_tokens.dtype == torch.int64
    assert model_input.input_positions.tolist() == [list(range(start, 20))]
    assert model_input.input_positions.dtype == torch.int32
    assert model_input.block_tables.tolist() == (
        [5, 0] if enable_prefix_caching else [1, 2, 0, 0]
    )
    assert model_input.cache_slot_ids.tolist() == [1]
    if enable_prefix_caching:
        copy_call, forward_call = runner.model.mock_calls
        assert copy_call[0] == "copy_cached_kv_blocks"
        assert copy_call.args[:2] == ([7], [16])
        assert copy_call.args[2] is model_input.block_tables
        assert forward_call[0] == ""
    else:
        runner.model.copy_cached_kv_blocks.assert_not_called()

    state = runner.execute_model_state
    assert state is not None
    assert state.hidden_states is hidden_states
    assert state.input_batch.input_ids.tolist() == tokens
    assert state.input_batch.input_ids.dtype == torch.int32


@pytest.mark.parametrize(
    ("compute_nans", "raise_on_nan", "decode_has_nan", "record_metrics"),
    [
        (False, False, False, False),
        (True, False, True, False),
        (False, True, True, False),
        (False, True, False, False),
        (False, False, False, True),
    ],
)
def test_sample_tokens_feeds_prefill_sample_into_decode(
    monkeypatch, tmp_path, compute_nans, raise_on_nan, decode_has_nan, record_metrics
):
    monkeypatch.setenv("VLLM_COMPUTE_NANS_IN_LOGITS", str(int(compute_nans)))
    monkeypatch.setenv("VLLM_RAISE_ON_LOGIT_NANS", str(int(raise_on_nan)))
    monkeypatch.setenv("VLLM_RBLN_METRICS", str(int(record_metrics)))
    monkeypatch.setenv("VLLM_RBLN_METRICS_DIR", str(tmp_path))
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=16, get_vocab_size=lambda: 8, rswa_window=None
        ),
        cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=16),
    )
    runner = make_runner(config)
    prefill_logits = torch.zeros(1, 1, 9)
    prefill_logits[0, 0, 5] = 1
    prefill_logits[0, 0, 8] = float("nan")
    decode_logits = torch.zeros(2, 1, 8)
    decode_logits[0, 0, 7] = float("nan")
    decode_logits[1, 0, 6] = float("nan") if decode_has_nan else 1
    runner.load_model(
        model=Mock(
            side_effect=[prefill_logits, decode_logits],
            model=SimpleNamespace(rbln_config=SimpleNamespace()),
            decode_layout=lambda cache_slot_ids, block_tables: (2, slice(1, 2)),
        )
    )
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id="prompt",
            prompt_token_ids=[1, 2, 3, 4],
            mm_features=[],
            sampling_params=SamplingParams(temperature=0, max_tokens=2),
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=[1, 2, 3, 4],
        )
    ]
    output.num_scheduled_tokens = {"prompt": 4}
    output.total_num_scheduled_tokens = 4
    output.cache_slot_id_dict = {"prompt": 1}
    assert runner.execute_model(output) is None
    if record_metrics:
        assert runner._metrics_ctx is not None and runner._metrics_ctx.in_pass
    sample = runner.sample_tokens(None)
    assert sample is not None
    assert sample.req_ids == ["prompt"]
    assert sample.sampled_token_ids == [[5]]
    assert sample.num_nans_in_logits == (
        {"prompt": 0} if compute_nans or raise_on_nan else None
    )
    req_idx = runner.req_states.req_id_to_index["prompt"]
    assert runner.req_states.num_computed_tokens_np[req_idx] == 4

    output.scheduled_new_reqs = []
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["prompt"],
        new_token_ids=[],
        new_block_ids=[([3],)],
        num_computed_tokens=[4],
        num_output_tokens=[1],
    )
    output.num_scheduled_tokens = {"prompt": 1}
    output.total_num_scheduled_tokens = 1
    output.dummy_block = 7
    assert runner.execute_model(output) is None
    assert runner.model.call_args.args[0].input_tokens.tolist() == [[0], [5]]
    if raise_on_nan and decode_has_nan:
        with pytest.raises(RuntimeError, match="NaNs detected in logits: .*prompt.*1"):
            runner.sample_tokens(None)
        assert runner.req_states.last_sampled_tokens[req_idx, 0].item() == 6
        assert runner.req_states.num_computed_tokens_np[req_idx] == 5
        assert runner.execute_model_state is None
        return

    sample = runner.sample_tokens(None)
    assert sample is not None
    assert sample.sampled_token_ids == [[6]]
    assert sample.num_nans_in_logits == (
        {"prompt": int(decode_has_nan)} if compute_nans or raise_on_nan else None
    )
    assert runner.req_states.num_computed_tokens_np[req_idx] == 5
    assert runner.req_states.last_sampled_tokens[req_idx, 0].item() == 6
    assert runner.req_states.total_len[req_idx].item() == 6
    assert runner.req_states.all_token_ids[req_idx, :6].tolist() == [1, 2, 3, 4, 5, 6]
    assert runner.sample_tokens(None) is None
    worker = SimpleNamespace(model_runner=runner, profiler=None)
    RBLNOptimumWorker.shutdown(worker)
    if not record_metrics:
        assert runner._metrics_ctx is None
        assert list(tmp_path.iterdir()) == []
        return
    assert runner._metrics_ctx is not None and not runner._metrics_ctx.in_pass
    sections = json.loads((tmp_path / "metrics.json").read_text())["sections"]
    assert len(sections) == 4
    for phase in ("PREFILL", "DECODE"):
        graph = sections[f"MODEL + SAMPLE ({phase})"]
        e2e = sections[f"E2E ({phase})"]
        assert graph["call_count"] == e2e["call_count"] == 1
        assert e2e["mean_latency_ms"] >= graph["mean_latency_ms"] > 0


@pytest.mark.parametrize("scheduled_req_ids", [["short"], ["short", "long"]])
def test_prepare_inputs_for_decode_uses_last_sampled_tokens(scheduled_req_ids):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64, get_vocab_size=lambda: 64, rswa_window=None
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    runner.sort_batch_by_length = True
    state = runner.req_states
    state.add_request("short", 8, list(range(8)), 8, 8)
    state.add_request("long", 32, list(range(33)), 33, 8)
    state.last_sampled_tokens[state.req_id_to_index["short"], 0] = 59
    state.last_sampled_tokens[state.req_id_to_index["long"], 0] = 61
    runner.input_buffers.input_ids.fill_(63)

    scheduler_output = SchedulerOutput.make_empty()
    scheduler_output.num_scheduled_tokens = dict.fromkeys(scheduled_req_ids, 1)
    scheduler_output.total_num_scheduled_tokens = len(scheduled_req_ids)
    batch_req_state, _ = runner.gather_batch_req_state(
        scheduler_output, dummy_run=False
    )
    assert batch_req_state is not None

    input_batch = runner.prepare_inputs(scheduler_output, batch_req_state)

    expected_req_ids = scheduled_req_ids[::-1]
    num_reqs = len(expected_req_ids)
    assert not input_batch.has_prefill
    assert input_batch.req_ids == expected_req_ids
    assert input_batch.input_ids.tolist() == [
        {"short": 59, "long": 61}[req_id] for req_id in expected_req_ids
    ]
    assert input_batch.positions.tolist() == [
        {"short": 8, "long": 33}[req_id] for req_id in expected_req_ids
    ]
    assert input_batch.seq_lens.tolist() == [
        {"short": 9, "long": 34}[req_id] for req_id in expected_req_ids
    ]
    assert input_batch.query_start_loc.tolist() == list(range(num_reqs + 1))
    assert input_batch.logits_indices.tolist() == list(range(num_reqs))


def test_prepare_decode_writes_to_reusable_graph_rows():
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=64, get_vocab_size=lambda: 64),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=True),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        additional_config=OptimumRBLNConfig(attn_block_size=32),
    )
    runner = make_runner(config)
    assert runner.block_tables is None
    input_buffers = runner.model_graph_input_buffers
    assert input_buffers is not None
    assert input_buffers.block_tables.shape == (4, 2)
    runner.sort_batch_by_length = True
    runner.model = SimpleNamespace(
        decode_layout=lambda cache_slot_ids, block_tables: (
            4 if len(cache_slot_ids) > 1 else 2,
            cache_slot_ids.to(torch.long),
        )
    )
    state = runner.req_states
    for req_id, length, token in [("a", 8, 11), ("b", 32, 13), ("c", 16, 17)]:
        state.add_request(req_id, length, list(range(length)), length, 8)
        state.last_sampled_tokens[state.req_id_to_index[req_id], 0] = token

    output = RBLNSchedulerOutput.make_empty()
    output.num_scheduled_tokens = {"a": 1, "b": 1, "c": 1}
    output.total_num_scheduled_tokens = 3
    output.cache_slot_id_dict = {"a": 3, "b": 2, "c": 0}
    output.block_table_dict = {
        "a": torch.tensor([10, 11], dtype=torch.int16),
        "b": torch.tensor([20, 21], dtype=torch.int16),
        "c": torch.tensor([30, 31], dtype=torch.int16),
    }
    output.dummy_block = 7
    batch_req_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
    assert batch_req_state is not None

    model_input = runner._prepare_decode_graph_inputs(output, batch_req_state)

    assert model_input.running_requests_ids == ["b", "c", "a"]
    assert model_input.batch_rows.tolist() == [2, 0, 3]
    assert model_input.input_tokens[:, 0].tolist() == [17, 0, 13, 11]
    assert model_input.input_tokens[model_input.batch_rows, 0].tolist() == [13, 17, 11]
    assert model_input.input_positions[:, 0].tolist() == [16, 0, 32, 8]
    assert model_input.block_tables.tolist() == [[30, 31], [7, 7], [20, 21], [10, 11]]
    assert model_input.cache_slot_ids[:, 0].tolist() == [0, 1, 2, 3]

    output.num_scheduled_tokens = {"a": 1}
    output.total_num_scheduled_tokens = 1
    output.cache_slot_id_dict = {"a": 1}
    output.block_table_dict = {"a": torch.tensor([12, 0], dtype=torch.int16)}
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["a"],
        new_token_ids=[],
        new_block_ids=[([1, 2, 3],)],
        num_computed_tokens=[8],
        num_output_tokens=[1],
    )
    output.finished_req_ids = {"b", "c"}
    runner.finish_requests(output)
    runner.update_requests(output)
    batch_req_state, _ = runner.gather_batch_req_state(output, dummy_run=False)
    assert batch_req_state is not None

    next_input = runner._prepare_decode_graph_inputs(output, batch_req_state)

    assert next_input.padded_batch_size == 2
    assert next_input.input_tokens[:, 0].tolist() == [0, 11]
    assert next_input.input_positions[:, 0].tolist() == [0, 8]
    assert next_input.block_tables.tolist() == [[7, 7], [12, 0]]
    assert next_input.cache_slot_ids[:, 0].tolist() == [0, 1]
    for field_name in (
        "input_tokens",
        "input_positions",
        "block_tables",
        "cache_slot_ids",
    ):
        buffer_ptr = getattr(input_buffers, field_name).data_ptr()
        assert getattr(model_input, field_name).data_ptr() == buffer_ptr
        assert getattr(next_input, field_name).data_ptr() == buffer_ptr


def test_prepare_decode_uses_block_updates_without_prefix_caching():
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=64, get_vocab_size=lambda: 64, rswa_window=None
        ),
        cache_config=CacheConfig(block_size=16, enable_prefix_caching=False),
        scheduler_config=SimpleNamespace(max_num_seqs=2, max_num_batched_tokens=64),
    )
    runner = make_runner(config)
    runner.model = Mock(
        return_value=torch.tensor([[[0.0]], [[3.0]]]),
        decode_layout=lambda cache_slot_ids, block_tables: (2, slice(1, 2)),
        kv_block_adapter=SimpleNamespace(_estimated_num_blocks=lambda: 8),
    )
    output = RBLNSchedulerOutput.make_empty()
    output.scheduled_new_reqs = [
        NewRequestData(
            req_id="a",
            prompt_token_ids=[1] * 16,
            mm_features=[],
            sampling_params=None,
            pooling_params=None,
            block_ids=([2],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=[1] * 16,
        )
    ]
    runner.add_requests(output)

    output.scheduled_new_reqs = []
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=["a"],
        new_token_ids=[],
        new_block_ids=[([7],)],
        num_computed_tokens=[16],
        num_output_tokens=[1],
    )
    output.num_scheduled_tokens = {"a": 1}
    output.total_num_scheduled_tokens = 1
    output.cache_slot_id_dict = {"a": 1}

    assert runner.execute_model(output) is None

    model_input = runner.model.call_args.args[0]
    assert model_input.block_tables.tolist() == [[2, 2, 2, 2], [1, 6, 0, 0]]
    assert model_input.cache_slot_ids[:, 0].tolist() == [0, 1]
    execute_model_state = runner.execute_model_state
    assert execute_model_state is not None
    assert execute_model_state.input_batch.req_ids == ["a"]
    assert execute_model_state.input_batch.positions.tolist() == [16]
    assert execute_model_state.hidden_states is not None
    assert execute_model_state.hidden_states.tolist() == [[[3.0]]]
