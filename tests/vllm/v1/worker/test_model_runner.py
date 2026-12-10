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

# The runner's step on the host: request state, the batch it prepares and the
# attention metadata it binds. No model is loaded or compiled.

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import torch.nn as nn
from vllm.config import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

import vllm_rbln.v1.worker.dp_utils as dp_utils
from tests.vllm.v1.worker.utils import (
    BLOCK_SIZE,
    ForceTarget,
    make_kv_cache_config,
    make_runner_config,
    schedule_cached,
    schedule_new,
)
from vllm_rbln.models.interfaces import EncoderInput
from vllm_rbln.v1.attention.backends.mla.indexer import RBLNDeepseekV32IndexerBackend
from vllm_rbln.v1.core.rbln_kv_cache_manager import KVCacheCopyOp
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec
from vllm_rbln.v1.worker.attn_utils import KVCaches
from vllm_rbln.v1.worker.dp_utils import (
    BatchDescriptor,
    BatchRoute,
    DPStatus,
    determine_batch_execution_and_padding,
)
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.model_runner import (
    BatchReqState,
    RBLNModelRunner,
    sort_batch_req_ids,
)
from vllm_rbln.v1.worker.model_states import init_model_state
from vllm_rbln.v1.worker.model_states.default import DefaultModelState
from vllm_rbln.v1.worker.model_states.mamba_hybrid import RBLNMambaHybridModelState
from vllm_rbln.v1.worker.spec_decode import init_speculator
from vllm_rbln.v1.worker.spec_decode.eagle.speculator import EagleSpeculator
from vllm_rbln.v1.worker.spec_decode.ngram.speculator import NgramSpeculator
from vllm_rbln.v1.worker.spec_decode.suffix.speculator import SuffixSpeculator
from vllm_rbln.v1.worker.states import RequestState


def _step(runner, scheduler_output):
    """The host half of execute_model: the batch and its attention metadata."""
    runner.finish_requests(scheduler_output)
    runner.add_requests(scheduler_output)
    runner.update_requests(scheduler_output)
    batch_req_state = runner.gather_batch_req_state(scheduler_output)
    batch_desc, _ = runner._determine_batch_execution_and_padding(
        len(batch_req_state.req_ids),
        batch_req_state.query_len,
        not batch_req_state.decode_graph_eligible,
    )
    input_batch = runner.prepare_inputs(batch_req_state, batch_desc)
    attn_metadata = runner.model_state.prepare_attn(
        input_batch,
        runner.prepare_attn(input_batch),
        runner.attn_groups,
        runner.kv_caches,
    )
    runner.apply_sampled(input_batch)
    return input_batch, attn_metadata


def _sample(runner, req_ids: list[str], tokens: list[int]) -> None:
    """Sample each request's token; it reaches the host on the next step."""
    batch = SimpleNamespace(
        req_ids=req_ids,
        idx_mapping_np=np.array(
            [runner.req_states.req_id_to_index[r] for r in req_ids]
        ),
    )
    output = MagicMock()
    output.sampled_token_ids.return_value = np.array(tokens).reshape(-1, 1)
    runner.postprocess_sampled(batch, output, np.ones(len(req_ids), dtype=np.int32))


def _decode(runner, req_ids: list[str], tokens: list[int]):
    """Sample each request's token, then schedule a decode of them."""
    _sample(runner, req_ids, tokens)
    idx = [runner.req_states.req_id_to_index[r] for r in req_ids]
    computed = [int(runner.req_states.total_len.np[i]) - 1 for i in idx]
    return schedule_cached(req_ids=req_ids, num_computed_tokens=computed)


def test_a_model_names_its_own_state():
    class OwnState(DefaultModelState):
        pass

    class Model(nn.Module):
        def get_model_state_cls(self):
            return OwnState

    config = MagicMock()
    config.model_config.is_hybrid = False
    assert type(init_model_state(config, Model(), None, "cpu")) is OwnState
    assert type(init_model_state(config, nn.Module(), None, "cpu")) is DefaultModelState
    # As upstream, a hybrid model takes the recurrent-state one.
    config.model_config.is_hybrid = True
    config.scheduler_config.max_num_seqs = 4
    assert (
        type(init_model_state(config, nn.Module(), None, "cpu"))
        is RBLNMambaHybridModelState
    )


def test_a_model_naming_upstream_s_gpu_state_is_refused():
    from vllm.v1.worker.gpu.model_states.default import (
        DefaultModelState as GPUModelState,
    )

    class Model(nn.Module):
        def get_model_state_cls(self):
            return GPUModelState

    with pytest.raises(AssertionError, match="not an RBLN state"):
        init_model_state(MagicMock(), Model(), None, "cpu")


def test_qwen3_5_runs_text_only_and_with_its_mtp_drafter():
    make_runner_config(model="Qwen/Qwen3.5-4B", language_model_only=True)
    make_runner_config(
        model="Qwen/Qwen3.5-4B",
        language_model_only=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 1},
    )


def test_a_speculative_method_without_an_rbln_speculator_is_refused(
    make_model_runner, monkeypatch
):
    import vllm_rbln.v1.worker.model_runner as module

    one_stage = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(module, "get_pp_group", lambda: one_stage)
    config = make_runner_config(
        speculative_config={"method": "ngram_gpu", "num_speculative_tokens": 2}
    )
    with pytest.raises(NotImplementedError, match="has no RBLN speculator"):
        make_model_runner(vllm_config=config)


def test_speculative_decoding_with_a_watermark_is_refused_by_the_runner(
    make_model_runner,
):
    from vllm.config.watermarking import WatermarkConfig

    config = make_runner_config(
        speculative_config={"method": "ngram", "num_speculative_tokens": 2}
    )
    config.watermark_config = WatermarkConfig(key=7)
    config.additional_config.use_custom_sampler = False
    with pytest.raises(NotImplementedError, match="with a watermark"):
        make_model_runner(vllm_config=config)


def test_a_sequence_classifier_runs_its_causal_lm_under_the_pooling_adapter():
    make_runner_config(
        model="Qwen/Qwen3-Reranker-0.6B",
        runner="pooling",
        hf_overrides={
            "architectures": ["Qwen3ForSequenceClassification"],
            "classifier_from_token": ["no", "yes"],
            "is_original_qwen3_reranker": True,
        },
    )


@pytest.mark.parametrize(
    ("method", "draft", "decode_query_lens"),
    [
        ("eagle3", "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", [3]),
        ("ngram", None, [1, 3]),
    ],
)
def test_only_a_model_drafter_runs_every_decode_in_the_window(
    monkeypatch, method, draft, decode_query_lens
):
    # A decode step without drafts runs the verification window, not a
    # one-token graph, under EAGLE and MTP; a host drafter keeps both.
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    import vllm_rbln.v1.worker.model_runner as module
    from tests.vllm.vllm_config import local_model_path

    one_stage = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(module, "get_pp_group", lambda: one_stage)
    spec = {"method": method, "num_speculative_tokens": 2}
    if draft is not None:
        spec["model"] = local_model_path(draft)
    config = make_runner_config(
        model="meta-llama/Llama-3.1-8B-Instruct", speculative_config=spec
    )
    with set_current_vllm_config(config):
        runner = RBLNModelRunner(config, torch.device(current_platform.device_type))

    assert runner.decode_query_lens == decode_query_lens


def test_host_drafts_run_with_and_without_pipeline_parallelism():
    ngram = {"method": "ngram", "num_speculative_tokens": 2}
    make_runner_config(speculative_config=ngram)
    suffix = {"method": "suffix", "num_speculative_tokens": 2}
    make_runner_config(speculative_config=suffix)
    make_runner_config(
        speculative_config=ngram, pipeline_parallel_size=2, max_num_seqs=2
    )


@pytest.mark.parametrize(
    ("method", "speculator_cls"),
    [("ngram", NgramSpeculator), ("suffix", SuffixSpeculator)],
)
def test_each_host_method_drafts_with_its_own_speculator(method, speculator_cls):
    # Both draft from the history, so a swap still passes the spec e2e lane.
    config = make_runner_config(
        speculative_config={"method": method, "num_speculative_tokens": 2}
    )
    req_states = RequestState(2, 64, 8, torch.device("cpu"))
    speculator = init_speculator(config, torch.device("cpu"), req_states)
    assert type(speculator) is speculator_cls


@pytest.mark.parametrize(
    ("method", "draft"),
    [
        ("eagle", "yuhuili/EAGLE-LLaMA3.1-Instruct-8B"),
        ("eagle3", "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"),
    ],
)
def test_a_target_dependent_drafter_refuses_what_it_cannot_draft_or_verify(
    method, draft
):
    from tests.vllm.vllm_config import local_model_path

    def config(**spec):
        return make_runner_config(
            model="meta-llama/Llama-3.1-8B-Instruct",
            speculative_config={
                "method": method,
                "model": local_model_path(draft),
                "num_speculative_tokens": 2,
                **spec,
            },
        )

    # The speculator refuses what it cannot draft.
    probabilistic = config(draft_sample_method="probabilistic")
    with pytest.raises(NotImplementedError, match="'probabilistic' is not implemented"):
        EagleSpeculator(probabilistic, MagicMock(), torch.device("cpu"))
    index_sharing = config()
    index_sharing.speculative_config.index_share_for_mtp_iteration = True
    with pytest.raises(NotImplementedError, match="index sharing"):
        EagleSpeculator(index_sharing, MagicMock(), torch.device("cpu"))
    config(rejection_sample_method="synthetic", synthetic_acceptance_length=2)
    with pytest.raises(ValueError, match="got 'block'"):
        config(rejection_sample_method="block")


def test_an_eagle3_head_under_another_upstream_name_runs_as_the_rbln_one(
    monkeypatch,
):
    from tests.vllm.vllm_config import local_model_path
    from vllm_rbln.models import SUPPORTED_MODELS

    # The draft names its head `LlamaForCausalLMEagle3`, an alias upstream
    # serves with the same class.
    def config():
        return make_runner_config(
            model="Qwen/Qwen3-1.7B",
            speculative_config={
                "method": "eagle3",
                "model": local_model_path("AngelSlim/Qwen3-1.7B_eagle3"),
                "num_speculative_tokens": 2,
            },
        )

    config()
    monkeypatch.delitem(SUPPORTED_MODELS, "LlamaForCausalLMEagle3")
    with pytest.raises(ValueError, match="only the draft architectures"):
        config()


def test_custom_logits_processors_reach_the_sampler(make_model_runner):
    config = make_runner_config(
        logits_processors=["tests.vllm.v1.worker.utils:ForceTarget"]
    )
    runner = make_model_runner(vllm_config=config)
    (custom,) = runner.sampler.custom_logits_processors
    assert isinstance(custom, ForceTarget)
    forced = SamplingParams(extra_args={"target_token": 7})
    runner.add_requests(schedule_new("a", "b", sampling_params=[forced, None]))
    assert custom.staged
    slots = [runner.req_states.req_id_to_index[r] for r in ("a", "b")]
    assert custom.targets[slots].tolist() == [7, -1]


def test_fused_sampling_needs_the_rbln_sampler():
    with pytest.raises(ValueError, match="--rbln-use-fused-sampling needs"):
        make_runner_config(
            additional_config={"use_fused_sampling": True, "use_custom_sampler": False}
        )


def test_every_parallelism_runs():
    make_runner_config(tensor_parallel_size=2)
    make_runner_config(pipeline_parallel_size=2, max_num_seqs=2)
    make_runner_config(
        model="Qwen/Qwen3-30B-A3B", tensor_parallel_size=2, enable_expert_parallel=True
    )
    make_runner_config(data_parallel_size=2)
    make_runner_config(data_parallel_size=2, pipeline_parallel_size=2, max_num_seqs=2)


@pytest.mark.parametrize(
    ("num_reqs", "query_len", "decode"),
    [(4, 1, True), (1, 1, True), (4, 4, True), (1, 128, False)],
)
def test_a_dummy_batch_runs_the_graph_it_names(num_reqs, query_len, decode):
    batch = InputBatch.make_dummy(num_reqs, num_reqs * query_len, decode)
    assert batch.decode_graph_eligible is decode
    assert batch.input_ids.shape == (num_reqs, query_len)


def test_a_dummy_prefill_holds_one_request():
    with pytest.raises(AssertionError, match="one request"):
        InputBatch.make_dummy(2, 256, decode=False)


def test_longer_rows_lead_and_ties_keep_the_scheduler_order():
    order = sort_batch_req_ids(["a", "b", "c", "d"], np.array([5, 9, 5, 1]))
    assert order == ["b", "a", "c", "d"]


def _verifying_step(max_model_len: int, computed: list[int], drafts: list[list[int]]):
    """A K=3 runner's verifying step: slot i at `computed[i]`, its token at
    position p being 100 + p, sends `drafts[i]`."""
    runner = object.__new__(RBLNModelRunner)
    runner.num_speculative_steps = 3
    runner.max_model_len = max_model_len
    runner.req_states = RequestState(
        len(computed), max_model_len, 8, torch.device("cpu")
    )
    runner.bucketing_manager = SimpleNamespace(find_decode_batch_bucket=lambda n: n)
    runner.speculator = None
    for slot, c in enumerate(computed):
        runner.req_states.all_token_ids.np[slot, : c + 1] = 100 + np.arange(c + 1)
        runner.req_states.total_len.np[slot] = c + 1
    n = len(computed)
    batch = runner.prepare_inputs(
        BatchReqState(
            req_ids=[str(i) for i in range(n)],
            num_scheduled_tokens=np.array([len(d) + 1 for d in drafts]),
            query_len=4,
            draft_tokens=drafts,
            idx_mapping_np=np.arange(n, dtype=np.int32),
            num_computed_tokens_np=np.array(computed),
            prefill_len_np=np.ones(n, dtype=np.int32),
            num_computed_prefill_tokens_np=np.ones(n, dtype=np.int32),
            is_prefilling_np=np.zeros(n, dtype=bool),
            has_prefill=False,
            prefill_runs_as_decode_np=np.zeros(n, dtype=bool),
            decode_graph_eligible=True,
        ),
        BatchDescriptor(num_reqs_padded=n, query_len=4, num_tokens_padded=None),
    )
    return runner, batch


def test_a_verifying_step_runs_a_fixed_window_with_the_slack_behind_its_tokens():
    _, batch = _verifying_step(64, [10, 10], [[1, 2, 3], [4]])

    assert batch.positions.tolist() == [[10, 11, 12, 13]] * 2
    # The slack repeats the last scheduled token.
    assert batch.input_ids.tolist() == [[110, 1, 2, 3], [110, 4, 4, 4]]
    assert batch.window_offsets_np.tolist() == [0, 0]
    assert batch.cu_num_logits_np.tolist() == [0, 4, 6]
    assert batch.draft_sampled_np.tolist() == [1, 2, 3, -1, 4, -1]
    assert batch.expanded_local_pos_np.tolist() == [0, 1, 2, 3, 0, 1]


def test_only_a_window_past_max_model_len_shifts_back_over_computed_positions():
    _, batch = _verifying_step(16, [14, 5], [[1], [2]])

    assert batch.window_offsets_np.tolist() == [2, 0]
    assert batch.positions.tolist() == [[12, 13, 14, 15], [5, 6, 7, 8]]
    assert batch.input_ids.tolist() == [[112, 113, 114, 1], [105, 2, 2, 2]]


def test_a_verification_reads_each_request_s_own_rows_of_its_window():
    runner, batch = _verifying_step(16, [14, 5], [[1], [2]])
    runner.compute_logits = lambda hidden_states: hidden_states
    verified = []

    def verify(logits, input_batch):
        verified.append(logits.view(-1).tolist())
        return SimpleNamespace(num_sampled=None, num_rejected=None)

    runner.rejection_sampler = verify

    runner.sample(torch.arange(8.0).view(8, 1), batch, None)

    # The shifted window's scheduled rows sit behind its shift.
    assert verified == [[2.0, 3.0, 4.0, 5.0]]


@pytest.mark.parametrize(("prefill_len", "samples"), [(10, False), (4, True)])
def test_a_step_inside_its_prefill_runs_neither_the_logits_nor_the_sampler(
    prefill_len, samples
):
    runner = object.__new__(RBLNModelRunner)
    ran = []

    def compute_logits(hidden_states):
        ran.append("logits")
        return hidden_states

    def sampler(logits, input_batch):
        ran.append("sampler")
        return SimpleNamespace(num_sampled=None, num_rejected=None)

    runner.compute_logits = compute_logits
    runner.sampler = sampler
    runner.speculator = None
    batch = InputBatch.make_dummy(1, 4, decode=False)
    batch.prefill_len_np = np.array([prefill_len], dtype=np.int32)

    output, num_sampled, _ = runner.sample(torch.zeros(1, 8), batch, None)

    if samples:
        assert ran == ["logits", "sampler"]
    else:
        assert ran == []
        assert num_sampled.tolist() == [0]
        assert output.sampled_token_ids.tolist() == [[-1]]


def _copy(
    groups: list[tuple[int, int, list[tuple[str, torch.Tensor, int]]]],
    ops,
    block_copies=None,
    aux: tuple[tuple[str, torch.Tensor], ...] = (),
    shared: dict[str, str] | None = None,
    aux_specs: dict[str, RBLNBlockAuxSpec] | None = None,
):
    """Apply a step's KV copies. Each group is (manager block size or spec,
    kernel block size, its layers as (name, cache, block axis)), `aux` the
    block-aux caches beside them, `aux_specs` the grouped layers' block-aux
    specs, and `shared` the KV-shared layers to their targets; block b of
    every cache holds b in every element before."""
    runner = object.__new__(RBLNModelRunner)
    runner.shared_kv_cache_layers = shared or {}
    runner.aux_kv_cache_specs = aux_specs or {}
    runner.block_tables = object()
    runner.req_states = RequestState(1, 16, 8, torch.device("cpu"))
    runner.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[name for name, _, _ in layers],
                kv_cache_spec=SimpleNamespace(block_size=block_size)
                if isinstance(block_size, int)
                else block_size,
            )
            for block_size, _, layers in groups
        ]
    )
    runner.kernel_block_sizes = [kernel for _, kernel, _ in groups]
    layers = [layer for _, _, group_layers in groups for layer in group_layers]
    layers += [(name, cache, 0) for name, cache in aux]
    for _, cache, axis in layers:
        for block in range(cache.shape[axis]):
            cache.select(axis, block).fill_(block)
    runner.kv_caches = KVCaches(
        names=[name for name, _, _ in layers],
        caches=[cache for _, cache, _ in layers],
        positions={name: i for i, (name, _, _) in enumerate(layers)},
        bases=[],
        view_infos=[],
        block_axes={name: axis for name, _, axis in layers},
    )
    out = schedule_cached(req_ids=[], num_computed_tokens=[])
    out.kv_cache_copy_ops = ops
    out.kv_cache_block_copies = block_copies
    runner.update_requests(out)


def test_a_whole_block_copy_takes_the_block_aux_rows_too():
    # A recurrent state's conv ring is in no group; upstream's partial hit
    # copies the state block, and the ring's row of it must follow.
    state, ring = torch.zeros(4, 2, 8), torch.zeros(4, 3)
    _copy(
        [(8, 8, [("gdn.0", state, 0)])],
        [],
        block_copies=[KVCacheBlockCopy(1, 3)],
        aux=(("gdn.0.conv", ring),),
    )
    assert (state[3] == 1).all() and (ring[3] == 1).all()
    assert (ring[2] == 2).all()


def test_a_sub_block_copy_reads_the_block_axis_of_a_kv_first_layout():
    # [kv, blocks, tokens, head_dim]: the block axis is 1.
    cache = torch.zeros(2, 4, 8, 2)
    _copy([(8, 8, [("l", cache, 1)])], [KVCacheCopyOp(0, 1, 2, num_tokens=3)])
    assert (cache[:, 2, :3] == 1).all() and (cache[:, 2, 3:] == 2).all()


def test_a_group_with_smaller_kernel_blocks_copies_the_whole_manager_block():
    # Manager blocks of 8 tokens over kernel blocks of 4: manager block 1 is
    # kernel blocks 2 and 3; a partial hit cannot be cut out of either.
    cache = torch.zeros(8, 4, 2)
    _copy([(8, 4, [("l", cache, 0)])], [KVCacheCopyOp(0, 1, 2, num_tokens=3)])
    assert cache[4].eq(2).all() and cache[5].eq(3).all()
    assert cache[6].eq(6).all()


def test_a_sub_block_copy_cuts_the_hit_rows_of_a_flat_scale_cache():
    # The DSA indexer's scale cache is [blocks, tokens], beside its key cache.
    keys, scales = torch.zeros(4, 8, 2), torch.zeros(4, 8)
    _copy(
        [(8, 8, [("keys", keys, 0), ("scales", scales, 0)])],
        [KVCacheCopyOp(0, 1, 2, num_tokens=3)],
    )
    assert (keys[2, :3] == 1).all() and (keys[2, 3:] == 2).all()
    assert (scales[2, :3] == 1).all() and (scales[2, 3:] == 2).all()


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("uniform", [False, True])
def test_a_compressed_copy_cuts_states_and_takes_its_aux_rows(ratio, uniform):
    # DeepSeek-V4's compressed cache holds a state per `ratio` tokens, and its
    # scale rows sit in a block-aux cache beside it.
    spec = MLAAttentionSpec(
        block_size=8 * ratio,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float32,
        tokens_per_state=ratio,
    )
    if uniform:
        spec = UniformTypeKVCacheSpecs(
            block_size=8 * ratio, kv_cache_specs={"kv": spec}
        )
    kv, scale, window = torch.zeros(4, 8, 2), torch.zeros(4, 8), torch.zeros(4, 8)
    _copy(
        [(spec, 8 * ratio, [("kv", kv, 0)])],
        [KVCacheCopyOp(0, 1, 2, num_tokens=3 * ratio)],
        aux=(("scale", scale), ("window", window)),
        aux_specs={"scale": RBLNBlockAuxSpec("kv", (8,), torch.float32)},
    )
    for cache in (kv, scale):
        assert (cache[2, :3] == 1).all() and (cache[2, 3:] == 2).all()
    assert (window[2] == 2).all()


def test_a_kv_shared_layer_is_copied_once_through_its_target(monkeypatch):
    # Gemma4 MTP's draft reads its target's cache, and upstream lists it in
    # the target's group: the cache they share is copied once.
    cache = torch.zeros(4, 8, 2)
    copied = []
    foreach_copy = torch._foreach_copy_

    def record(dsts, srcs):
        copied.append(len(dsts))
        foreach_copy(dsts, srcs)

    monkeypatch.setattr(torch, "_foreach_copy_", record)
    _copy(
        [(8, 8, [("full.0", cache, 0), ("draft.0", cache, 0)])],
        [KVCacheCopyOp(0, 1, 2, num_tokens=3)],
        shared={"draft.0": "full.0"},
    )
    assert copied == [1]
    assert (cache[2, :3] == 1).all() and (cache[2, 3:] == 2).all()


@pytest.mark.parametrize("bases", [[], [torch.ones(4, 8)]], ids=["own", "shared"])
def test_blocks_to_zero_are_left_as_they_are(bases):
    # Upstream asks for new blocks zeroed for caches of mixed precisions, as
    # the fp8 DSA latent, key and scale caches, and for the GatedDeltaNet
    # states, which share a storage with the attention layers.
    runner = object.__new__(RBLNModelRunner)
    runner.block_tables = object()
    runner.req_states = RequestState(1, 16, 8, torch.device("cpu"))
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    runner.kv_caches = KVCaches(
        names=[], caches=[], positions={}, bases=bases, view_infos=[], block_axes={}
    )
    out = schedule_cached(req_ids=[], num_computed_tokens=[])
    out.new_block_ids_to_zero = [3]
    runner.update_requests(out)
    assert all(bool((base == 1).all()) for base in bases)


def test_a_recurrent_state_views_its_page_and_its_aux_caches_follow_the_owner():
    # A full-attention layer and two GatedDeltaNet states on one extent, as
    # upstream overlays hybrid groups, each state with a conv ring beside it.
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_rbln.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        RBLNGDNBlockAuxCache,
    )
    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionBackend,
    )
    from vllm_rbln.v1.attention.backends.gdn_attn import RBLNGDNAttentionBackend
    from vllm_rbln.v1.worker.attn_utils import init_kv_cache

    config = make_runner_config()
    shape = dict(
        num_kv_heads=config.model_config.get_num_kv_heads(config.parallel_config),
        head_size=config.model_config.get_head_size(),
    )
    dtype = config.model_config.dtype
    full = FullAttentionSpec(block_size=BLOCK_SIZE, dtype=dtype, **shape)
    state_shape = (2, shape["num_kv_heads"], BLOCK_SIZE, shape["head_size"])
    state = MambaSpec(shapes=(state_shape,), dtypes=(dtype,), block_size=BLOCK_SIZE)
    assert state.page_size_bytes == full.page_size_bytes
    kv_cache_config = make_kv_cache_config(
        groups=[("full.0",), ("gdn.1",), ("gdn.2",)], specs=[full, state, state]
    )
    context = config.compilation_config.static_forward_context
    with set_current_vllm_config(config):
        for name in ("full.0", "gdn.1", "gdn.2"):
            context[name] = SimpleNamespace(bind_kv_cache=lambda cache: None)
        for owner in ("gdn.1", "gdn.2"):
            RBLNGDNBlockAuxCache(f"{owner}.conv", owner, (3, 8), torch.float32)
    groups = [
        [
            SimpleNamespace(
                kv_cache_spec=spec,
                backend=backend,
                kv_cache_group_id=gid,
                layer_names=kv_cache_config.kv_cache_groups[gid].layer_names,
            )
        ]
        for gid, (spec, backend) in enumerate(
            [
                (full, RBLNFlashAttentionBackend),
                (state, RBLNGDNAttentionBackend),
                (state, RBLNGDNAttentionBackend),
            ]
        )
    ]

    with set_current_vllm_config(config):
        kv = init_kv_cache(
            config,
            kv_cache_config,
            groups,
            [BLOCK_SIZE] * 3,
            torch.device(current_platform.device_type),
            {},
        )

    caches = dict(zip(kv.names, kv.caches, strict=True))
    num_blocks = kv_cache_config.num_blocks
    assert caches["gdn.1"].shape == (num_blocks, *state_shape)
    assert caches["gdn.1"].data_ptr() == caches["full.0"].data_ptr()
    assert kv.block_axes["gdn.1"] == 0
    # The owners share an extent, so their rings share a tensor, a row a block.
    assert caches["gdn.1.conv"].shape == (num_blocks, 3, 8)
    assert caches["gdn.1.conv"] is caches["gdn.2.conv"]
    assert caches["gdn.1.conv"].data_ptr() != caches["full.0"].data_ptr()
    assert len(kv.bases) == 2


def test_a_recurrent_state_of_two_tensors_is_refused():
    # The cache is viewed as one state a block, so a second tensor is refused
    # by name instead of failing the view on a size mismatch.
    from vllm.platforms import current_platform
    from vllm.v1.kv_cache_interface import MambaSpec

    from vllm_rbln.v1.attention.backends.gdn_attn import RBLNGDNAttentionBackend
    from vllm_rbln.v1.worker.attn_utils import init_kv_cache

    config = make_runner_config()
    dtype = config.model_config.dtype
    state = MambaSpec(
        shapes=((2, 8), (4, 8)), dtypes=(dtype, dtype), block_size=BLOCK_SIZE
    )
    kv_cache_config = make_kv_cache_config(groups=[("gdn.0",)], specs=[state])
    groups = [
        [
            SimpleNamespace(
                kv_cache_spec=state,
                backend=RBLNGDNAttentionBackend,
                kv_cache_group_id=0,
                layer_names=["gdn.0"],
            )
        ]
    ]

    with pytest.raises(NotImplementedError, match="one state"):
        init_kv_cache(
            config,
            kv_cache_config,
            groups,
            [BLOCK_SIZE],
            torch.device(current_platform.device_type),
            {},
        )


def test_a_copy_touches_only_its_own_group():
    full, window = torch.zeros(4, 8, 2), torch.zeros(4, 8, 2)
    _copy(
        [(8, 8, [("full", full, 0)]), (8, 8, [("window", window, 0)])],
        [KVCacheCopyOp(1, 1, 2, num_tokens=3)],
    )
    assert (window[2, :3] == 1).all()
    assert (full[2] == 2).all()


@pytest.mark.parametrize(
    "cache_dtype, indexer_kv_dtype, chunks, rejected",
    [
        ("fp8", "auto", [96], True),
        ("fp8", "auto", [64, 96], True),
        ("fp8_e4m3", "auto", [96], True),
        ("fp8", "auto", [128], False),
        ("fp8", "auto", [64, 128], False),
        ("auto", "auto", [96], False),
        # The check follows the indexer dtype, not --kv-cache-dtype.
        ("auto", "fp8", [96], True),
        ("fp8", "bf16", [96], False),
    ],
)
def test_an_fp8_dsa_indexer_needs_every_prefill_chunk_to_divide_a_block(
    make_model_runner, monkeypatch, cache_dtype, indexer_kv_dtype, chunks, rejected
):
    runner = make_model_runner(
        kv_cache_dtype=cache_dtype,
        attention_config={"indexer_kv_dtype": indexer_kv_dtype},
        additional_config={"prefill_chunk_size": chunks},
    )
    layer = runner.vllm_config.compilation_config.static_forward_context["layer.0"]
    monkeypatch.setattr(
        layer, "get_attn_backend", lambda: RBLNDeepseekV32IndexerBackend
    )
    spec = MLAAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn if rejected else torch.bfloat16,
    )
    with (
        pytest.raises(ValueError, match="FP8 DSA indexer scale cache")
        if rejected
        else contextlib.nullcontext()
    ):
        runner.initialize_kv_cache(make_kv_cache_config(spec=spec))


class TestStep:
    @pytest.fixture
    def runner(self, make_model_runner):
        return make_model_runner(layers=("layer.0", "layer.1"))

    def test_a_prefill_runs_one_request_padded_to_its_chunk(self, runner):
        batch, _ = _step(runner, schedule_new("a", prompt_token_ids=[[5, 6, 7, 8]]))
        assert batch.has_prefill
        assert batch.input_ids.tolist() == [[5, 6, 7, 8]]
        assert batch.positions.tolist() == [[0, 1, 2, 3]]
        # The logits are taken at the last token of the prompt.
        assert batch.logits_indices.tolist() == [3]

    def test_a_prefill_with_one_token_left_runs_as_a_decode(self, runner):
        # As upstream: still prefilling, yet eligible for the decode graph.
        prompt = [[5, 6, 7, 8]]
        _step(
            runner,
            schedule_new("a", prompt_token_ids=prompt, num_scheduled_tokens=[3]),
        )
        batch, attn = _step(
            runner,
            schedule_cached(
                req_ids=["a"], num_computed_tokens=[3], num_scheduled_tokens={"a": 1}
            ),
        )
        assert batch.has_prefill and batch.is_prefilling_np.tolist() == [True]
        assert batch.decode_graph_eligible
        assert batch.input_ids[:, 0].tolist() == [8]
        assert not attn["layer.0"].is_prefill

    def test_a_decode_feeds_each_request_its_last_sampled_token(self, runner):
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        _step(runner, schedule_new("b", prompt_token_ids=[[4, 5]], block_ids=[([2],)]))
        batch, attn = _step(runner, _decode(runner, ["a", "b"], [10, 20]))

        assert not batch.has_prefill
        rows = dict(zip(batch.req_ids, batch.input_ids[:, 0].tolist(), strict=True))
        assert rows == {"a": 10, "b": 20}
        positions = dict(
            zip(batch.req_ids, batch.positions[:, 0].tolist(), strict=True)
        )
        assert positions == {"a": 3, "b": 2}
        assert batch.num_reqs_after_padding >= 2
        assert batch.num_reqs_after_padding in (
            runner.bucketing_manager.decode_batch_buckets
        )

        metadata = attn["layer.0"]
        assert metadata is attn["layer.1"]
        assert not metadata.is_prefill
        # Each row's query starts at the position it decodes; padding rows sit
        # on the null block.
        seq_idx = metadata.seq_lens.cpu().view(-1).tolist()
        assert seq_idx[:2] == batch.positions[:, 0].tolist()
        tables = metadata.block_tables.cpu()
        expected_first = {"a": 1, "b": 2}
        assert tables[:2, 0].tolist() == [expected_first[r] for r in batch.req_ids]
        assert (tables[2:] == NULL_BLOCK_ID).all()

    def test_the_attention_metadata_reaches_the_device_only_at_the_forward(
        self, runner, monkeypatch
    ):
        # A copy to the device waits for the last step to drain, so every
        # host step has to run before the first one.
        import vllm_rbln.v1.worker.model_runner as module

        one_stage = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        monkeypatch.setattr(module, "get_pp_group", lambda: one_stage)
        runner.model_forward = lambda token_indices, **inputs: None
        batch, attn = _step(runner, schedule_new("a", prompt_token_ids=[[5, 6, 7]]))
        metadata = attn["layer.0"]
        assert metadata.block_tables.device.type == "cpu"

        runner._model_forward(batch, attn, {})

        assert metadata.block_tables.device.type == runner.device.type

    def test_m_rope_positions_are_staged_in_place_of_the_text_ones(
        self, runner, monkeypatch
    ):
        import vllm_rbln.v1.worker.model_runner as module

        one_stage = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        monkeypatch.setattr(module, "get_pp_group", lambda: one_stage)
        seen = {}
        runner.model_forward = lambda token_indices, **inputs: seen.update(inputs)
        batch, attn = _step(runner, schedule_new("a", prompt_token_ids=[[5, 6, 7]]))
        mrope = torch.tensor([[[0, 1, 1]], [[0, 1, 2]], [[0, 2, 2]]])

        runner._model_forward(batch, attn, {"positions": mrope})

        staged = seen["positions"].cpu()
        assert staged.shape == (3, 1, batch.query_len_after_padding)
        assert torch.equal(staged[..., :3], mrope)

    def test_a_pooling_request_reaches_the_pooler_with_every_row(self, runner):
        from vllm.pooling_params import PoolingParams

        runner.is_pooling_model = True
        runner.pooling_runner = MagicMock()
        runner.sampler = MagicMock()
        scheduler_output = schedule_new("a", prompt_token_ids=[[5, 6, 7, 8]])
        new_req = scheduler_output.scheduled_new_reqs[0]
        new_req.sampling_params = None
        new_req.pooling_params = PoolingParams(task="embed")

        batch, _ = _step(runner, scheduler_output)

        runner.pooling_runner.add_request.assert_called_once()
        runner.sampler.add_request.assert_not_called()
        # The graph gathers no row: the pooler reads the whole chunk.
        assert batch.logits_indices is None

    def test_a_pooling_model_warms_its_pooler_and_takes_no_logits(
        self, runner, monkeypatch
    ):
        # A pooling model has no LM head: the adapter drops it.
        import vllm_rbln.v1.worker.model_runner as module

        monkeypatch.setattr(
            module,
            "mega_cache",
            SimpleNamespace(
                config_signature=lambda vllm_config, extra_hash_factors: "sig",
                load=lambda model, sig: None,
                save=lambda model, sig: None,
            ),
        )
        num_graphs = runner.num_compiled_graphs()
        runner.is_pooling_model = True
        runner.pooling_runner = MagicMock()
        rows = [torch.zeros(4, 2), torch.ones(1, 2)]
        runner.run_model_graphs = lambda: rows
        runner._dummy_sampler_run = MagicMock()

        runner.warmup_model()

        runner.pooling_runner.dummy_pooler_run.assert_called_once_with(rows[0])
        runner._dummy_sampler_run.assert_not_called()
        num_logits_graphs = len(runner.bucketing_manager.batch_buckets)
        assert runner.num_compiled_graphs() == num_graphs - num_logits_graphs

    def test_warm_up_compiles_between_loading_and_saving_the_bundle(
        self, runner, monkeypatch
    ):
        import vllm_rbln.v1.worker.model_runner as module

        calls: list[str] = []
        monkeypatch.setattr(
            module,
            "mega_cache",
            SimpleNamespace(
                config_signature=lambda vllm_config, extra_hash_factors: "sig",
                load=lambda model, sig: calls.append(f"load {sig}"),
                save=lambda model, sig: calls.append(f"save {sig}"),
            ),
        )

        def run_model_graphs():
            calls.append("compile")
            return []

        runner.run_model_graphs = run_model_graphs

        runner.warmup_model()

        assert calls == ["load sig", "compile", "save sig"]

    def test_a_failed_warm_up_writes_no_bundle(self, runner, monkeypatch):
        import vllm_rbln.v1.worker.model_runner as module

        calls: list[str] = []
        monkeypatch.setattr(
            module,
            "mega_cache",
            SimpleNamespace(
                config_signature=lambda vllm_config, extra_hash_factors: "sig",
                load=lambda model, sig: calls.append("load"),
                save=lambda model, sig: calls.append("save"),
            ),
        )

        def run_model_graphs():
            raise RuntimeError("compile failed")

        runner.run_model_graphs = run_model_graphs

        with pytest.raises(RuntimeError, match="compile failed"):
            runner.warmup_model()
        assert calls == ["load"]

    def test_warm_up_keys_the_bundle_on_the_encoder_graph_budgets(
        self, runner, monkeypatch
    ):
        import vllm_rbln.v1.worker.model_runner as module

        factors = []
        monkeypatch.setattr(
            module,
            "mega_cache",
            SimpleNamespace(
                config_signature=lambda vllm_config, extra_hash_factors: factors.append(
                    extra_hash_factors
                ),
                load=lambda model, sig: None,
                save=lambda model, sig: None,
            ),
        )
        monkeypatch.setattr(
            module, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )
        warmed = []
        runner.encoder_cache = object()
        runner.model_state.encoder_graph_manager = SimpleNamespace(
            token_budgets=[16, 32], warmup=lambda: warmed.append(True)
        )
        runner.run_model_graphs = lambda: []

        runner.warmup_model()

        assert factors == [{"encoder_token_budgets": [16, 32]}]
        assert warmed == [True]

    def test_the_kv_caches_reach_attention_through_its_metadata(self, runner):
        _, attn = _step(runner, schedule_new("a"))
        metadata = attn["layer.1"]
        position = metadata.kv_cache_positions["layer.1"]
        forward_context = runner.vllm_config.compilation_config.static_forward_context
        # The layer holds the same cache, for whatever reads it there.
        assert metadata.kv_caches[position] is forward_context["layer.1"].kv_cache
        assert runner.kv_caches.bases == []

    def test_a_preempted_request_resumes_with_the_output_it_had(self, runner):
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        _decode(runner, ["a"], [7])
        # Preempted, then sent again in full: its prefill now runs past the
        # prompt through the token it had generated.
        batch, _ = _step(
            runner,
            schedule_new(
                "a",
                prompt_token_ids=[[1, 2, 3]],
                prefill_token_ids=[[1, 2, 3, 7]],
                preempted_req_ids={"a"},
            ),
        )
        idx = runner.req_states.req_id_to_index["a"]
        assert runner.req_states.prompt_len.np[idx] == 3
        assert batch.has_prefill
        assert batch.input_ids.tolist() == [[1, 2, 3, 7]]

    def test_a_stage_before_the_last_takes_its_tokens_from_the_scheduler(self, runner):
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        scheduled = schedule_cached(req_ids=["a"], num_computed_tokens=[3])
        scheduled.scheduled_cached_reqs.new_token_ids = [[7]]
        batch, _ = _step(runner, scheduled)
        assert batch.input_ids.tolist() == [[7]]

    def test_a_stage_before_the_last_counts_what_the_last_committed(self, runner):
        seen = []

        class Recording(DefaultModelState):
            def postprocess_state(self, idx_mapping, num_sampled):
                seen.append((idx_mapping.tolist(), num_sampled.tolist()))

        runner.model_state = Recording(
            runner.vllm_config, nn.Module(), None, runner.device
        )
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        slot = runner.req_states.req_id_to_index["a"]
        # The last stage verified a draft and committed two tokens.
        scheduled = schedule_cached(req_ids=["a"], num_computed_tokens=[3])
        scheduled.scheduled_cached_reqs.new_token_ids = [[7, 8]]
        _step(runner, scheduled)
        assert seen == [([slot], [2])]

    def test_a_fixed_window_runs_a_decode_without_drafts_as_one(self, runner):
        # As a recurrent-state model's under MTP: every decode runs the window,
        # its token first and the slack behind it.
        runner.decode_query_lens = [3]
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        batch, _ = _step(runner, _decode(runner, ["a"], [7]))
        assert batch.positions.tolist() == [[3, 4, 5]]
        assert batch.input_ids[:, 0].tolist() == [7]
        assert batch.window_offsets_np.tolist() == [0]
        assert batch.draft_sampled_np.tolist() == [-1]

    def test_a_sampled_token_holds_its_place_until_the_next_step(self, runner):
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        scheduled = _decode(runner, ["a"], [7])
        idx = runner.req_states.req_id_to_index["a"]
        history = runner.req_states.all_token_ids.np[idx]
        assert history[:4].tolist() == [1, 2, 3, -1]
        batch, _ = _step(runner, scheduled)
        assert batch.input_ids.tolist() == [[7]]
        assert history[:4].tolist() == [1, 2, 3, 7]

    def test_a_request_sent_again_without_its_in_flight_token_drops_it(self, runner):
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        _sample(runner, ["a"], [7])
        batch, _ = _step(
            runner,
            schedule_new("a", prompt_token_ids=[[1, 2, 3]], preempted_req_ids={"a"}),
        )
        idx = runner.req_states.req_id_to_index["a"]
        assert batch.input_ids.tolist() == [[1, 2, 3]]
        assert runner.req_states.total_len.np[idx] == 3

    def test_a_slot_another_request_took_keeps_that_request_s_tokens(self, runner):
        _step(runner, schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        slot = runner.req_states.req_id_to_index["a"]
        _sample(runner, ["a"], [7])
        batch, _ = _step(
            runner,
            schedule_new("b", prompt_token_ids=[[4, 5, 6, 8]], finished_req_ids={"a"}),
        )
        assert runner.req_states.req_id_to_index["b"] == slot
        assert batch.input_ids.tolist() == [[4, 5, 6, 8]]

    def test_the_model_state_sees_a_request_in_and_out_of_its_slot(self, runner):
        seen = []

        class Recording(DefaultModelState):
            def add_request(self, req_index, new_req_data):
                seen.append(("add", new_req_data.req_id, req_index))

            def remove_request(self, req_id):
                slot = runner.req_states.req_id_to_index.get(req_id)
                seen.append(("remove", req_id, slot))

        runner.model_state = Recording(
            runner.vllm_config, nn.Module(), None, runner.device
        )
        _step(runner, schedule_new("a"))
        slot = runner.req_states.req_id_to_index["a"]
        runner.execute_model(
            schedule_cached(req_ids=[], num_computed_tokens=[], finished_req_ids={"a"})
        )
        # As upstream, a new request first clears its id, which holds no slot.
        assert seen == [
            ("remove", "a", None),
            ("add", "a", slot),
            ("remove", "a", slot),
        ]

    def test_a_step_with_nothing_scheduled_frees_finished_requests(self, runner):
        from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT

        _step(runner, schedule_new("a"))
        output = runner.execute_model(
            schedule_cached(req_ids=[], num_computed_tokens=[], finished_req_ids={"a"})
        )
        assert output is EMPTY_MODEL_RUNNER_OUTPUT
        assert "a" not in runner.req_states.req_id_to_index

    def test_each_kv_cache_group_s_layers_read_its_own_block_table(
        self, make_model_runner
    ):
        # A hybrid model: a full-attention group and a sliding-window group.
        config = make_runner_config()
        shape = dict(
            block_size=BLOCK_SIZE,
            num_kv_heads=config.model_config.get_num_kv_heads(config.parallel_config),
            head_size=config.model_config.get_head_size(),
            dtype=config.model_config.dtype,
        )
        runner = make_model_runner(
            vllm_config=config,
            layers=("full.0", "swa.0"),
            kv_cache_config=make_kv_cache_config(
                groups=[("full.0",), ("swa.0",)],
                specs=[
                    FullAttentionSpec(**shape),
                    SlidingWindowSpec(**shape, sliding_window=128),
                ],
            ),
        )
        _, attn = _step(runner, schedule_new("a", block_ids=[([1], [2])]))
        # A prefill's table is the one request's row. The sliding-window
        # kernel takes window-sized blocks, 8 to a manager block.
        assert attn["full.0"].block_tables.cpu()[:2].tolist() == [1, NULL_BLOCK_ID]
        assert attn["swa.0"].block_tables.cpu()[:9].tolist() == [
            *range(16, 24),
            NULL_BLOCK_ID,
        ]

    def test_a_shared_buffer_is_bound_in_the_full_attention_shape(
        self, make_model_runner
    ):
        # A sliding-window layer ahead of a full-attention one on one buffer, its
        # kernel on its window: the two views differ, and the graph input must
        # be the full-attention layer's, the one the static address names.
        config = make_runner_config()
        shape = dict(
            block_size=BLOCK_SIZE,
            num_kv_heads=config.model_config.get_num_kv_heads(config.parallel_config),
            head_size=config.model_config.get_head_size(),
            dtype=config.model_config.dtype,
        )
        runner = make_model_runner(
            vllm_config=config,
            layers=("swa.0", "full.0"),
            kv_cache_config=make_kv_cache_config(
                groups=[("swa.0",), ("full.0",)],
                specs=[
                    SlidingWindowSpec(**shape, sliding_window=BLOCK_SIZE // 4),
                    FullAttentionSpec(**shape),
                ],
            ),
        )
        infos = dict(zip(runner.kv_caches.names, runner.kv_caches.view_infos))
        assert infos["swa.0"].view_shape != infos["full.0"].view_shape
        assert [tuple(b.shape) for b in runner.kv_caches.bases] == [
            infos["full.0"].view_shape
        ]

    def test_a_prefix_hit_s_copies_land_before_the_step(self, runner):
        # Block b holds b in every row. A sub-block hit copies the first rows of
        # block 1 into block 2; upstream's partial hit copies all of block 3.
        kv = runner.kv_caches
        for cache, name in zip(kv.caches, kv.names, strict=True):
            axis = kv.block_axes[name]
            for block in range(cache.shape[axis]):
                cache.select(axis, block).fill_(block)
        out = schedule_cached(req_ids=[], num_computed_tokens=[])
        out.kv_cache_copy_ops = [
            KVCacheCopyOp(group_id=0, src_block_id=1, dst_block_id=2, num_tokens=256)
        ]
        out.kv_cache_block_copies = [KVCacheBlockCopy(3, 4)]
        runner.execute_model(out)

        for cache, name in zip(kv.caches, kv.names, strict=True):
            axis = kv.block_axes[name]
            hit = cache.select(axis, 2).cpu()
            assert (hit[..., :256, :] == 1).all()
            assert (hit[..., 256:, :] == 2).all()
            assert (cache.select(axis, 4).cpu() == 3).all()
            assert (cache.select(axis, 5).cpu() == 5).all()


def _producer() -> KVTransferConfig:
    return KVTransferConfig(kv_connector="RblnNixlConnector", kv_role="kv_producer")


class TestKVConnector:
    """A mock transfer group, driven by `RBLNKVConnector` as the runner hands
    it the steps; `group.mock_calls` keeps their order."""

    @pytest.fixture
    def group(self, monkeypatch):
        import vllm.v1.worker.gpu.kv_connector as upstream

        import vllm_rbln.v1.worker.model_runner as module

        group = MagicMock()
        for owner in (module, upstream):
            monkeypatch.setattr(owner, "has_kv_transfer_group", lambda: True)
            monkeypatch.setattr(owner, "get_kv_transfer_group", lambda: group)
        monkeypatch.setattr(
            module, "flush_deferred_loads", lambda g: g.flush_deferred_loads()
        )
        one_stage = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        monkeypatch.setattr(module, "get_pp_group", lambda: one_stage)
        return group

    @pytest.fixture
    def runner(self, make_model_runner, group):
        runner = make_model_runner(layers=("layer.0", "layer.1"))
        runner.register_kv_caches_with_connector()
        runner._model_forward = lambda *args, **kwargs: group.forward()
        group.reset_mock()
        return runner

    @staticmethod
    def _calls(group) -> list[str]:
        return [name for name, _, _ in group.mock_calls if "." not in name]

    def test_the_connector_takes_every_cache_and_copies_on_its_block_axis(
        self, make_model_runner, group
    ):
        from vllm_rbln.v1.worker.utils import copy_host_device_kv_blocks

        runner = make_model_runner(layers=("layer.0", "layer.1"))
        runner.register_kv_caches_with_connector()

        (caches,) = group.register_kv_caches.call_args.args
        assert list(caches) == runner.kv_caches.names
        # Upstream's own copy op first, then the one that knows the axes.
        (op,) = group.set_host_xfer_buffer_ops.call_args.args
        assert op.func is copy_host_device_kv_blocks
        assert op.keywords == {"block_axes": runner.kv_caches.block_axes}

    def test_a_step_binds_before_the_forward_and_issues_held_loads_after(
        self, runner, group
    ):
        out = schedule_new("a", prompt_token_ids=[[1, 2, 3]])
        out.kv_connector_metadata = MagicMock()

        runner.execute_model(out)

        assert self._calls(group) == [
            "flush_deferred_loads",
            "handle_preemptions",
            "bind_connector_metadata",
            "forward",
            "finish_forward",
            "flush_deferred_loads",
        ]
        group.bind_connector_metadata.assert_called_once_with(out.kv_connector_metadata)

    def test_a_warm_up_forward_leaves_the_connector_alone(self, runner, group):
        runner._dummy_run(1, uniform_decode=True)

        assert self._calls(group) == ["forward"]

    def test_an_idle_dp_rank_issues_held_loads_after_its_dummy_forward(
        self, runner, group
    ):
        # An idle rank sees no step, so its dummy forward is the only point
        # a read held from an earlier step goes out.
        runner._dummy_run(1, uniform_decode=True, dp_idle=True)

        assert self._calls(group) == ["forward", "flush_deferred_loads"]

    def test_a_step_with_nothing_scheduled_still_reports_its_transfers(
        self, runner, group
    ):
        _step(runner, schedule_new("a"))
        out = schedule_cached(
            req_ids=[], num_computed_tokens=[], finished_req_ids={"a"}
        )
        out.kv_connector_metadata = MagicMock()

        output = runner.execute_model(out)

        group.get_transfer_results.assert_called_once_with({"a"})
        assert output.kv_connector_output is not None

    @staticmethod
    def _with_aux(make_model_runner, **overrides):
        """A ring a block beside layer.0, and a region only a verify reads."""
        from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec

        config = make_runner_config(**overrides)
        context = config.compilation_config.static_forward_context
        for name, verify_only in (("layer.0.ring", False), ("layer.0.tail", True)):
            spec = RBLNBlockAuxSpec(
                "layer.0", (4,), torch.float32, verify_only=verify_only
            )
            context[name] = SimpleNamespace(
                get_aux_cache_spec=lambda c, s=spec: s,
                bind_kv_cache=lambda cache: None,
            )
        return make_model_runner(vllm_config=config)

    def test_a_verify_only_cache_is_never_transferred(self, make_model_runner, group):
        group.register_block_aux_kv_caches = MagicMock()
        runner = self._with_aux(make_model_runner)

        assert {"layer.0.ring", "layer.0.tail"} <= set(runner.kv_caches.names)
        (specs,) = group.register_block_aux_kv_caches.call_args.args
        assert list(specs) == ["layer.0.ring"]

    def test_a_producer_does_not_allocate_a_verify_only_cache(
        self, make_model_runner, group
    ):
        group.register_block_aux_kv_caches = MagicMock()
        runner = self._with_aux(make_model_runner, kv_transfer_config=_producer())

        assert "layer.0.ring" in runner.kv_caches.names
        assert "layer.0.tail" not in runner.kv_caches.names
        (specs,) = group.register_block_aux_kv_caches.call_args.args
        assert list(specs) == ["layer.0.ring"]

    def test_a_connector_that_cannot_move_aux_caches_is_refused(
        self, make_model_runner, group
    ):
        # A protocol check reads the class, where a mock defines nothing.
        with pytest.raises(NotImplementedError, match="Block-aux"):
            self._with_aux(make_model_runner)

    def _sample_after(self, runner, monkeypatch, speculator):
        import vllm_rbln.v1.worker.model_runner as module

        monkeypatch.setattr(module, "AsyncOutput", lambda output, *a, **k: output)
        runner.sample = lambda *args: (None, torch.ones(1, dtype=torch.int32), None)
        runner.postprocess_sampled = lambda *args: None
        runner.model_state.postprocess_state = lambda *args: None
        runner.speculator = speculator
        runner.execute_model_state = module.ExecuteModelState(
            SimpleNamespace(req_ids=["a"], idx_mapping_np=np.zeros(1, np.int32)),
            {},
            None,
            None,
            {"a"},
            None,
        )
        return runner.sample_tokens(None)

    def test_with_a_drafter_the_saves_wait_for_the_draft_s_kv(
        self, runner, group, monkeypatch
    ):
        group.propose.return_value = np.zeros((1, 2), np.int32)
        speculator = SimpleNamespace(propose=lambda *args: group.propose())

        output = self._sample_after(runner, monkeypatch, speculator)

        calls = self._calls(group)
        assert calls.index("get_transfer_results") < calls.index("propose")
        # The saves, then the events they complete, in this step's output.
        assert calls[-4:] == [
            "propose",
            "wait_for_save",
            "get_kv_connector_kv_cache_events",
            "clear_connector_metadata",
        ]
        assert calls.count("wait_for_save") == 1
        assert output.kv_connector_output is not None
        assert runner.take_draft_token_ids().draft_token_ids == [[0, 0]]

    @pytest.mark.parametrize("drafts_on_the_device", [True, False])
    def test_a_producer_publishes_no_drafts(
        self, runner, group, monkeypatch, drafts_on_the_device
    ):
        from vllm_rbln.v1.worker.spec_decode.speculator import (
            DraftModelSpeculator,
        )

        # A draft model writes the KV the consumer's drafter reads.
        speculator = (
            MagicMock(spec=DraftModelSpeculator)
            if drafts_on_the_device
            else MagicMock()
        )
        speculator.propose.return_value = np.zeros((1, 2), np.int32)
        runner.strict_kv_producer = True

        self._sample_after(runner, monkeypatch, speculator)

        assert speculator.propose.called == drafts_on_the_device
        assert runner.take_draft_token_ids() is None
        assert self._calls(group)[-3:] == [
            "wait_for_save",
            "get_kv_connector_kv_cache_events",
            "clear_connector_metadata",
        ]


class TestStrictKVProducer:
    """An engine that only prefills, handing every prompt's KV to a peer."""

    @pytest.fixture
    def runner(self, make_model_runner):
        return make_model_runner(kv_transfer_config=_producer())

    def test_it_compiles_no_decode_graph(self, runner):
        assert runner.decode_graph_shapes() == []

    def test_the_last_prompt_token_runs_as_a_prefill(self, runner):
        _step(
            runner,
            schedule_new(
                "a", prompt_token_ids=[[5, 6, 7, 8]], num_scheduled_tokens=[3]
            ),
        )
        batch, attn = _step(
            runner,
            schedule_cached(
                req_ids=["a"], num_computed_tokens=[3], num_scheduled_tokens={"a": 1}
            ),
        )
        assert not batch.decode_graph_eligible
        assert attn["layer.0"].is_prefill


class TestDataParallel:
    """Rank 0 of a DP group whose peers report `peers`; the all-reduce is
    replaced, the rules that decide from it are the real ones."""

    NGRAM = {"method": "ngram", "num_speculative_tokens": 2}

    @pytest.fixture
    def make_runner(self, make_model_runner, monkeypatch):
        import vllm_rbln.v1.worker.model_runner as module

        def make(*peers: tuple[int, int, bool, bool], **overrides):
            def coordinate(*, cfg, num_reqs, num_tokens, is_prefill, **kwargs):
                is_idle = kwargs.get("is_idle", False)
                ranks = [(num_reqs, num_tokens, is_prefill, is_idle), *peers]
                status = DPStatus(
                    num_reqs=tuple(r[0] for r in ranks),
                    num_tokens=tuple(r[1] for r in ranks),
                    is_prefill=tuple(r[2] for r in ranks),
                    is_idle=tuple(r[3] for r in ranks),
                    num_tokens_across_dp=torch.tensor([r[1] for r in ranks]),
                )
                batch_desc, route = determine_batch_execution_and_padding(
                    cfg=cfg,
                    num_reqs=num_reqs,
                    num_tokens=num_tokens,
                    is_prefill=is_prefill,
                    status=status,
                    pinned_num_tokens_padded=kwargs["pinned_num_tokens_padded"],
                )
                return batch_desc, route, status

            monkeypatch.setattr(module, "coordinate_batch_across_dp", coordinate)
            one_stage = SimpleNamespace(is_first_rank=True, is_last_rank=True)
            monkeypatch.setattr(module, "get_pp_group", lambda: one_stage)
            # Decode buckets 1, 2 and 4.
            runner = make_model_runner(
                data_parallel_size=2,
                additional_config={
                    "decode_batch_bucket_limit": 3,
                    **overrides.pop("additional_config", {}),
                },
                **overrides,
            )
            runner.forwards = []

            def forward(input_batch, attn_metadata, model_inputs, *args, **kwargs):
                runner.forwards.append((input_batch, kwargs))
                rows = input_batch.num_reqs_after_padding
                return torch.zeros(rows * input_batch.query_len_after_padding, 8)

            runner._model_forward = forward
            return runner

        return make

    def test_an_idle_rank_runs_the_window_its_peer_verifies(self, make_runner):
        runner = make_runner((2, 6, False, False), speculative_config=self.NGRAM)

        runner._dummy_run(1, uniform_decode=True, dp_idle=True)

        ((batch, kwargs),) = runner.forwards
        bucket = runner.bucketing_manager.find_decode_batch_bucket(2)
        assert batch.input_ids.shape == (1, 3)
        assert batch.num_reqs_after_padding == bucket
        assert batch.num_tokens_padded == bucket * 3
        # The idle rank reported its single token, not the window it runs.
        assert kwargs["num_tokens_across_dp"].tolist() == [1, 6]

    def test_a_group_with_every_rank_idle_runs_nothing(self, make_runner):
        runner = make_runner((1, 1, False, True))

        assert runner._dummy_run(1, uniform_decode=True, dp_idle=True) is None
        assert runner.forwards == [] and runner.execute_model_state is None

    def test_a_decode_beside_a_prefilling_peer_runs_the_top_bucket(self, make_runner):
        runner = make_runner((1, 100, True, False))
        runner.execute_model(schedule_new("a", prompt_token_ids=[[1, 2, 3]]))
        runner.execute_model_state = None

        runner.execute_model(_decode(runner, ["a"], [10]))

        batch, kwargs = runner.forwards[-1]
        assert batch.input_ids.shape == (1, 1)
        top = runner.bucketing_manager.decode_batch_buckets[-1]
        assert batch.num_reqs_after_padding == top
        assert batch.num_tokens_padded == runner.max_num_tokens

    def test_warm_up_compiles_the_shapes_only_asymmetry_reaches(self, make_runner):
        runner = make_runner((1, 1, False, False), speculative_config=self.NGRAM)
        top = runner.bucketing_manager.decode_batch_buckets[-1]
        symmetric = [
            (batch, query_len, None)
            for query_len in (1, 3)
            for batch in runner.bucketing_manager.decode_batch_buckets
        ]

        assert runner.decode_graph_shapes() == [
            *symmetric,
            (top, 1, runner.max_num_tokens),
            (top, 3, runner.max_num_tokens),
            (top, 1, top * 3),
        ]

    @pytest.mark.parametrize("specialized", [True, False])
    def test_the_decode_set_without_drafts(self, make_runner, specialized):
        runner = make_runner(
            (1, 1, False, False),
            additional_config={"specialize_moe_decode": specialized},
        )
        buckets = runner.bucketing_manager.decode_batch_buckets
        pinned = [(buckets[-1], 1, runner.max_num_tokens)] if specialized else []

        assert runner.decode_graph_shapes() == [
            *[(batch, 1, None) for batch in buckets],
            *pinned,
        ]

    def test_warm_up_runs_one_dummy_per_shape_plus_the_prefill(self, make_runner):
        runner = make_runner((1, 1, False, False), speculative_config=self.NGRAM)
        calls = []

        def dummy_run(num_tokens, **kwargs):
            calls.append((num_tokens, kwargs))
            return torch.zeros(1), torch.zeros(1)

        runner._dummy_run = dummy_run
        runner.run_model_graphs()

        num_chunks = len(runner.prefill_chunk_sizes)
        # Largest first: a later graph only reuses the compiler's pooled buffers
        # when an earlier one was at least as large.
        assert calls[:num_chunks] == [
            (chunk, {}) for chunk in sorted(runner.prefill_chunk_sizes, reverse=True)
        ]
        issued = [
            (num_tokens // kw["query_len"], kw["query_len"], kw["num_tokens_padded"])
            for num_tokens, kw in calls[num_chunks:]
        ]
        assert sorted(issued, key=repr) == sorted(
            runner.decode_graph_shapes(), key=repr
        )
        padded = [pinned or batch * query_len for batch, query_len, pinned in issued]
        assert padded == sorted(padded, reverse=True)
        assert len(set(padded)) > 1

    def test_the_graph_count_takes_the_pinned_shapes(self, make_runner):
        def count(specialized):
            return make_runner(
                (1, 1, False, False),
                additional_config={"specialize_moe_decode": specialized},
            ).num_compiled_graphs()

        # One pinned shape: the top bucket beside a prefilling peer.
        assert count(True) - count(False) == 1

    def test_a_draft_compiles_the_pinned_shapes_only_in_lockstep(self, make_runner):
        runner = make_runner((1, 1, False, False), speculative_config=self.NGRAM)
        runner.speculator = object.__new__(EagleSpeculator)
        runner.speculator.num_speculative_steps = runner.num_speculative_steps
        num_pinned = sum(p is not None for _, _, p in runner.decode_graph_shapes())

        runner.speculator.dp_lockstep = False
        dense = runner.num_compiled_graphs()
        runner.speculator.dp_lockstep = True

        assert runner.num_compiled_graphs() - dense == num_pinned

    def test_decode_takes_the_group_bucket(self, make_runner):
        runner = make_runner((2, 2, False, False))

        runner._dummy_run(1, uniform_decode=True)

        ((batch, _),) = runner.forwards
        assert batch.num_reqs == 1
        bucket = runner.bucketing_manager.find_decode_batch_bucket(2)
        assert batch.num_reqs_after_padding == bucket

    def test_without_specialised_decode_no_group_agreement(self, make_runner):
        runner = make_runner(
            (2, 2, False, False), additional_config={"specialize_moe_decode": False}
        )

        runner._dummy_run(1, uniform_decode=True)

        # Each rank keeps its own bucket, so a peer at bucket 2 disagrees.
        ((batch, _),) = runner.forwards
        bucket = runner.bucketing_manager.find_decode_batch_bucket(1)
        assert batch.num_reqs_after_padding == bucket

    def test_a_prefill_keeps_its_one_request(self, make_runner):
        runner = make_runner((2, 2, False, False))

        runner._dummy_run(4)

        ((batch, _),) = runner.forwards
        assert batch.num_reqs_after_padding == 1

    def test_a_warm_up_pin_is_the_token_dimension(self, make_runner):
        # Warm-up dictates the dimension it wants compiled -- the group agreement
        # would give a smaller one -- and the forward context reads it from here.
        runner = make_runner((2, 2, False, False))

        runner._dummy_run(1, uniform_decode=True, num_tokens_padded=64)

        ((batch, _),) = runner.forwards
        assert batch.num_tokens_padded == 64
        # The pin only dictates the token dimension; the batch stays this rank's.
        bucket = runner.bucketing_manager.find_decode_batch_bucket(1)
        assert batch.num_reqs_after_padding == bucket

    @pytest.mark.parametrize("lockstep", [False, True])
    @pytest.mark.parametrize("dp_idle", [False, True])
    def test_an_idle_rank_drafts_only_with_a_draft_in_lockstep(
        self, make_runner, lockstep, dp_idle
    ):
        # A draft without MoE joins no DP collective, so an idle rank skips it.
        runner = make_runner((1, 1, False, False))
        drafted = []
        runner.speculator = object.__new__(EagleSpeculator)
        runner.speculator.dp_lockstep = lockstep
        runner.speculator.dummy_run = lambda *args: drafted.append(args)

        runner._dummy_run(1, uniform_decode=True, dp_idle=dp_idle)

        assert len(drafted) == (1 if lockstep or not dp_idle else 0)


class TestResolveBatchDescriptor:
    # data_parallel_size == 1: no peer to agree with, so the rule alone decides.
    def test_decode_pads_to_bucket(self, make_model_runner):
        runner = make_model_runner()
        batch_desc, _across = runner._determine_batch_execution_and_padding(3, 3, False)
        bucket = runner.bucketing_manager.find_decode_batch_bucket(3)
        assert batch_desc.num_reqs_padded == bucket
        assert batch_desc.query_len == 3

    def test_prefill_uses_unpadded(self, make_model_runner):
        batch_desc, _across = (
            make_model_runner()._determine_batch_execution_and_padding(1, 30, True)
        )
        assert batch_desc.num_reqs_padded == 1

    def test_single_dp_returns_no_token_padding(self, make_model_runner):
        # Nothing to agree with, so the caller pads neither tokens nor the context.
        batch_desc, across = make_model_runner()._determine_batch_execution_and_padding(
            3, 1, False
        )
        assert batch_desc.num_tokens_padded is None
        assert across is None


class TestShapeConfigWiring:
    # ShapeConfig is built once in __init__ and every route reads it. The tests
    # around here hand-build one, which leaves the construction unpinned: a field
    # wired to the wrong source would keep every one of them green.

    @pytest.mark.use_device
    def test_a_real_runners_shapes_reach_the_decision(self, make_model_runner):
        # Drive the rule with this runner's own config and a two-rank status, so
        # every field shows up in the answer: the bucket rule (3 sits between two
        # buckets, so a pass-through would keep 3), the token dimension a padded
        # route uses, and specialization -- off at a single rank, which is why this
        # is the unspecialized answer rather than a peer-driven one.
        runner = make_model_runner()
        desc, route = dp_utils.determine_batch_execution_and_padding(
            cfg=runner.shape_config,
            num_reqs=3,
            num_tokens=3,
            is_prefill=False,
            status=DPStatus(
                num_tokens=(3, 3),
                num_reqs=(3, 3),
                is_prefill=(False, False),
                is_idle=(False, False),
                num_tokens_across_dp=torch.tensor([3, 3], dtype=torch.int32),
            ),
        )
        assert route is BatchRoute.UNSPECIALIZED
        assert (
            desc.num_reqs_padded == runner.bucketing_manager.find_decode_batch_bucket(3)
        )
        assert desc.num_tokens_padded == runner.max_num_tokens

    @pytest.mark.use_device
    def test_the_bucket_list_reaches_the_routes_that_read_it(self, make_model_runner):
        # decode_batch_buckets is read by the two routes that pick an end of it, and
        # both need data parallelism to specialize at all -- so this runner is built
        # with a peer and a ladder of buckets, or the top and the first would be the
        # same entry and the answers indistinguishable.
        runner = make_model_runner(
            data_parallel_size=2,
            max_num_seqs=8,
            additional_config={"decode_batch_bucket_limit": 4},
        )
        buckets = runner.bucketing_manager.decode_batch_buckets
        assert len(buckets) > 1, buckets

        def decide(status):
            return dp_utils.determine_batch_execution_and_padding(
                cfg=runner.shape_config,
                num_reqs=2,
                num_tokens=2,
                is_prefill=False,
                status=status,
            )

        desc, route = decide(
            DPStatus(
                num_tokens=(2, 128),
                num_reqs=(2, 1),
                is_prefill=(False, True),
                is_idle=(False, False),
                num_tokens_across_dp=torch.tensor([2, 128], dtype=torch.int32),
            )
        )
        assert (route, desc.num_reqs_padded) == (BatchRoute.ANY_PREFILL, buckets[-1])

        # The other end is read where the busy ranks disagree on a query length, so
        # this one comes from a status that says so.
        desc, route = decide(
            DPStatus(
                num_tokens=(2, 6),
                num_reqs=(2, 2),
                is_prefill=(False, False),
                is_idle=(False, False),
                num_tokens_across_dp=torch.tensor([2, 6], dtype=torch.int32),
            )
        )
        assert (route, desc.num_reqs_padded) == (BatchRoute.QLEN_ASYM, buckets[-1])


class TestCachePositionsFollowCacheOrder:
    """Lookup uses the rank-local order even with variable cache counts."""

    @staticmethod
    def _bind(make_model_runner, names, **kwargs):
        runner = make_model_runner(layers=names, **kwargs)
        ctx = runner.vllm_config.compilation_config.static_forward_context
        kv_caches = runner.kv_caches
        # Whatever the index, it must reach the layer's own bound cache.
        for name in names:
            assert kv_caches.caches[kv_caches.positions[name]] is ctx[name].kv_cache
        assert kv_caches.names == list(names)
        assert kv_caches.positions == {name: i for i, name in enumerate(names)}

    def test_dsa_fp8_keeps_three_caches_per_layer_in_order(self, make_model_runner):
        # DeepSeek-V3.2 / A.X-K3 under KV8: MLA latent, indexer keys, and the
        # indexer's fp16 scale cache.
        names = tuple(
            f"model.layers.{layer}.self_attn.{module}"
            for layer in (0, 1)
            for module in ("attn", "indexer.k_cache", "indexer.k_cache.scale_cache")
        )
        self._bind(make_model_runner, names)

    def test_minimax_m3_dense_layers_own_no_indexer_cache(self, make_model_runner):
        names = (
            "model.layers.0.self_attn.attn",  # dense: K/V only
            "model.layers.1.self_attn.attn",  # sparse: K/V ...
            "model.layers.1.self_attn.attn.indexer",  # ... and the indexer keys
            "model.layers.2.self_attn.attn",  # dense again
        )
        self._bind(make_model_runner, names)

    @pytest.mark.parametrize("last_stage", [False, True])
    def test_mtp_layer_sits_after_the_target_layers(
        self, make_model_runner, last_stage
    ):
        config = make_runner_config()
        num_layers = config.model_config.get_total_num_hidden_layers()
        start = num_layers - 2 if last_stage else 0
        names = (
            f"model.layers.{start}.self_attn.attn",
            f"model.layers.{start + 1}.self_attn.attn",
            # An MTP / nextn layer is named past the target's layer count.
            f"model.layers.{num_layers}.self_attn.attn",
        )
        self._bind(make_model_runner, names, vllm_config=config)


class TestGatedDeltaNetOnTheAttentionPool:
    """GatedDeltaNet states on the pool of a full-attention cache, with their
    conv rings beside them, as `init_kv_cache` lays them out."""

    @staticmethod
    def _init(
        groups, block_size=BLOCK_SIZE, rings=(), padded=False, kernel_block_size=None
    ):
        """Allocate `groups` (layer names a group, a full-attention group first,
        GatedDeltaNet groups after) with a conv ring a name in `rings`."""
        from vllm.config import set_current_vllm_config
        from vllm.platforms import current_platform
        from vllm.v1.kv_cache_interface import MambaSpec

        from vllm_rbln.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            RBLNGDNBlockAuxCache,
        )
        from vllm_rbln.v1.attention.backends.flash_attention import (
            RBLNFlashAttentionBackend,
        )
        from vllm_rbln.v1.attention.backends.gdn_attn import RBLNGDNAttentionBackend
        from vllm_rbln.v1.worker.attn_utils import init_kv_cache

        config = make_runner_config()
        num_kv_heads = config.model_config.get_num_kv_heads(config.parallel_config)
        head_size = config.model_config.get_head_size()
        dtype = config.model_config.dtype
        full = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        )
        # A padded state declares its block as the attention page, in a block
        # of the whole context, as the Qwen3.5 state does.
        state = MambaSpec(
            shapes=((2, num_kv_heads, 1, block_size, head_size),),
            dtypes=(dtype,),
            block_size=config.model_config.max_model_len if padded else block_size,
            page_size_padded=full.page_size_bytes if padded else None,
        )
        assert state.page_size_bytes == full.page_size_bytes
        specs = [full] + [state] * (len(groups) - 1)
        kv_cache_config = make_kv_cache_config(groups=groups, specs=specs)
        context = config.compilation_config.static_forward_context
        with set_current_vllm_config(config):
            for group in groups:
                for name in group:
                    context[name] = SimpleNamespace(bind_kv_cache=lambda cache: None)
            for owner, ring in rings:
                RBLNGDNBlockAuxCache(ring, owner, (3, 8), torch.float32)
        attn_groups = [
            [
                SimpleNamespace(
                    kv_cache_spec=spec,
                    backend=RBLNFlashAttentionBackend
                    if gid == 0
                    else RBLNGDNAttentionBackend,
                    kv_cache_group_id=gid,
                    layer_names=kv_cache_config.kv_cache_groups[gid].layer_names,
                )
            ]
            for gid, spec in enumerate(specs)
        ]
        with set_current_vllm_config(config):
            kv = init_kv_cache(
                config,
                kv_cache_config,
                attn_groups,
                [kernel_block_size or block_size] + [block_size] * (len(groups) - 1),
                torch.device(current_platform.device_type),
                {},
            )
        return kv, kv_cache_config, state

    @pytest.mark.parametrize("block_size", [256, 384, 1024])
    def test_a_padded_state_keeps_the_shared_kv_view(self, block_size):
        kv, kv_cache_config, state = self._init(
            [("layer.0",), ("layer.1",)], block_size=block_size, padded=True
        )

        caches = dict(zip(kv.names, kv.caches, strict=True))
        view = caches["layer.1"]
        assert tuple(view.shape) == (kv_cache_config.num_blocks, *state.shapes[0])
        assert view.data_ptr() == caches["layer.0"].data_ptr()
        assert view.stride(0) * view.element_size() == state.page_size_bytes

    def test_owners_on_distinct_extents_do_not_share(self):
        # Two states in one group hold a block each at once, so each owner's
        # ring needs its own rows.
        kv, _, _ = self._init(
            [("full.0",), ("gdn.1", "gdn.2")],
            rings=[("gdn.1", "gdn.1.conv"), ("gdn.2", "gdn.2.conv")],
        )

        caches = dict(zip(kv.names, kv.caches, strict=True))
        assert caches["gdn.1.conv"] is not caches["gdn.2.conv"]

    def test_owners_viewing_one_extent_differently_do_not_share(self):
        # The attention layer views the extent in kernel blocks, the state in
        # cache blocks.
        kv, _, _ = self._init(
            [("full.0",), ("gdn.1",)],
            rings=[("full.0", "full.0.conv"), ("gdn.1", "gdn.1.conv")],
            kernel_block_size=BLOCK_SIZE // 2,
        )

        caches = dict(zip(kv.names, kv.caches, strict=True))
        assert caches["full.0.conv"] is not caches["gdn.1.conv"]

    def test_caches_follow_the_decoder_order(self):
        gdn = "model.layers.0.linear_attn"
        ring = "model.layers.0.linear_attn.conv_ring"
        attn = "model.layers.1.self_attn.attn"
        # The attention group comes first; the decoder runs it second.
        kv, _, _ = self._init([(attn,), (gdn,)], rings=[(gdn, ring)])

        assert kv.names == [gdn, ring, attn]
        assert kv.positions == {gdn: 0, ring: 1, attn: 2}

    def test_each_group_builds_from_its_own_block_table(self, make_model_runner):
        from vllm.v1.kv_cache_interface import MambaSpec

        from vllm_rbln.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            RBLNQwenGatedDeltaNetAttention,
        )
        from vllm_rbln.v1.attention.backends.gdn_attn import RBLNGDNAttentionMetadata

        config = make_runner_config()
        num_kv_heads = config.model_config.get_num_kv_heads(config.parallel_config)
        head_size = config.model_config.get_head_size()
        dtype = config.model_config.dtype
        full = FullAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=dtype,
        )
        state = MambaSpec(
            shapes=((2, num_kv_heads, BLOCK_SIZE, head_size),),
            dtypes=(dtype,),
            block_size=BLOCK_SIZE,
        )
        layer = object.__new__(RBLNQwenGatedDeltaNetAttention)
        object.__setattr__(layer, "get_kv_cache_spec", lambda vllm_config: state)
        object.__setattr__(layer, "bind_kv_cache", lambda cache: None)
        config.compilation_config.static_forward_context["gdn.1"] = layer
        runner = make_model_runner(
            vllm_config=config,
            layers=("full.0",),
            kv_cache_config=make_kv_cache_config(
                groups=[("full.0",), ("gdn.1",)], specs=[full, state]
            ),
        )

        # The request's (attention blocks, state blocks).
        _, attn = _step(runner, schedule_new("a", block_ids=[([1], [2])]))

        assert attn["full.0"].block_tables.cpu()[0].tolist() == 1
        assert isinstance(attn["gdn.1"], RBLNGDNAttentionMetadata)
        assert attn["gdn.1"].load_blocks.cpu()[0].tolist() == 2


def test_a_layer_reading_another_s_kv_views_its_cache(monkeypatch):
    # Gemma4 MTP's draft attends over the target's cache and owns none.
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    import vllm_rbln.v1.worker.attn_utils as attn_utils
    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionBackend,
    )

    config = make_runner_config()
    shape = dict(
        num_kv_heads=config.model_config.get_num_kv_heads(config.parallel_config),
        head_size=config.model_config.get_head_size(),
    )
    full = FullAttentionSpec(
        block_size=BLOCK_SIZE, dtype=config.model_config.dtype, **shape
    )
    kv_cache_config = make_kv_cache_config(groups=[("full.0",)], specs=[full])
    context = config.compilation_config.static_forward_context
    for name in ("full.0", "draft.0"):
        context[name] = SimpleNamespace(bind_kv_cache=lambda cache: None)
    monkeypatch.setattr(
        attn_utils, "get_shared_kv_cache_layers", lambda _: {"draft.0": "full.0"}
    )
    # Upstream's init_attn_backend puts the reader in its target's group.
    groups = [
        [
            SimpleNamespace(
                kv_cache_spec=full,
                backend=RBLNFlashAttentionBackend,
                kv_cache_group_id=0,
                layer_names=["full.0", "draft.0"],
            )
        ]
    ]

    with set_current_vllm_config(config):
        kv = attn_utils.init_kv_cache(
            config,
            kv_cache_config,
            groups,
            [BLOCK_SIZE],
            torch.device(current_platform.device_type),
            {},
        )

    caches = dict(zip(kv.names, kv.caches, strict=True))
    assert caches["draft.0"] is caches["full.0"]
    assert kv.block_axes["draft.0"] == kv.block_axes["full.0"]


def _mm_prefix_row_ends(monkeypatch, mm_features, batch):
    """The row ends `DefaultModelState.prepare_attn` hands the builders."""
    import vllm_rbln.v1.worker.model_states.default as default
    from vllm_rbln.v1.worker.model_states.default import DefaultModelState

    built: dict[str, torch.Tensor] = {}
    monkeypatch.setattr(
        default,
        "build_attn_metadata",
        lambda *args: built.setdefault("row_ends", args[4]["mm_prefix_row_ends"]),
    )
    state = object.__new__(DefaultModelState)
    state.supports_mm_inputs = True
    state.model_config = SimpleNamespace(is_mm_prefix_lm=True)
    state.encoder_cache = SimpleNamespace(mm_features={"r": mm_features})
    state.prepare_attn(batch, (), [], None)
    return built["row_ends"]


def _mm_batch(
    num_computed: int, num_scheduled: int, padded: int, req_id: str = "r"
) -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=1,
        req_ids=[req_id],
        num_computed_tokens_np=np.array([num_computed]),
        num_scheduled_tokens=np.array([num_scheduled]),
        query_len_after_padding=padded,
        decode_graph_eligible=False,
    )


def test_an_image_s_rows_read_to_the_end_of_its_range(monkeypatch):
    image = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(extract_embeds_range=lambda: [(10, 13)]),
    )

    # The step covers tokens 8..15 of the prompt, the image 10..13.
    row_ends = _mm_prefix_row_ends(monkeypatch, [image], _mm_batch(8, 8, 16))

    assert row_ends.tolist() == [0, 1, 5, 5, 5, 5, 6, 7, *range(8, 16)]


def test_a_warm_up_prefill_reads_each_row_to_itself(monkeypatch):
    row_ends = _mm_prefix_row_ends(
        monkeypatch, [], _mm_batch(0, 8, 8, req_id="_dummy_req_0")
    )

    assert row_ends.tolist() == list(range(8))


def test_a_range_split_across_two_steps_is_refused(monkeypatch):
    image = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(extract_embeds_range=lambda: [(6, 9)]),
    )
    with pytest.raises(AssertionError, match="straddles"):
        _mm_prefix_row_ends(monkeypatch, [image], _mm_batch(0, 8, 8))


def test_m_rope_positions_are_the_model_s_in_the_prefill_and_shifted_past_it():
    from vllm_rbln.v1.worker.mm.rope import RopeState

    state = RopeState(num_dims=3, max_num_reqs=4)
    prompt = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 2], [0, 1, 2, 1]])
    model = SimpleNamespace(get_mrope_input_positions=lambda ids, mm: (prompt, -2))
    state.init_prefill_positions(2, model, [9, 9, 9, 9], [])

    # The last prompt row, then two decoded past it.
    positions = state.get_positions(np.array([2]), np.array([[3, 4, 5]]))

    assert positions.tolist() == [[[1, 2, 3]], [[2, 2, 3]], [[1, 2, 3]]]


def test_an_m_rope_warm_up_batch_compiles_positions_of_every_axis():
    from vllm_rbln.v1.worker.mm.rope import RopeState

    state = object.__new__(DefaultModelState)
    state.rope_state = RopeState(num_dims=3, max_num_reqs=2)

    assert state.prepare_dummy_inputs(2, 8)["positions"].shape == (3, 2, 4)


def test_the_staged_mm_rows_follow_the_gathered_mask():
    state = object.__new__(DefaultModelState)
    state.model_config = SimpleNamespace(dtype=torch.bfloat16)
    first, second = torch.ones(2, 4), torch.full((3, 4), 2.0)
    mask = torch.tensor([0, 1, 1, 0, 0, 1, 1, 1], dtype=torch.bool)
    state.execute_mm_encoder = lambda scheduled: None
    state.gather_mm_embeddings = lambda batch, shift: ([first, second], mask)
    batch = SimpleNamespace(
        num_reqs=1, num_scheduled_tokens=np.array([8]), input_ids=np.zeros((1, 8))
    )

    rows, mm_mask = state.prepare_mm_embeds({}, batch)

    assert [(req, start, run.tolist()) for req, start, run in rows] == [
        (0, 1, first.tolist()),
        (0, 5, second.tolist()),
    ]
    assert mm_mask.dtype == torch.bfloat16
    assert mm_mask.view(-1).tolist() == mask.float().tolist()


def test_a_drafter_lookahead_into_an_unencoded_image_takes_token_embeddings():
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner

    def image(identifier, offset):
        return SimpleNamespace(
            identifier=identifier,
            modality="image",
            mm_position=PlaceholderRange(offset=offset, length=64),
        )

    # The chunk ends right before the second image, which the scheduler left
    # unencoded when the encoder budget rolled the drafter's shift back.
    encoder_runner = object.__new__(EncoderRunner)
    encoder_runner.encoder_cache = SimpleNamespace(
        mm_features={"r": [image("img0", 64), image("img1", 128)]},
        encoder_outputs={"img0": torch.zeros(64, 8)},
    )
    encoder_runner.is_realtime = False
    state = object.__new__(DefaultModelState)
    state.encoder_runner = encoder_runner
    batch = SimpleNamespace(
        req_ids=["r"],
        num_scheduled_tokens=np.array([128]),
        prefill_len_np=np.array([256]),
        num_computed_tokens_np=np.array([0]),
    )

    embeds, mask = state.gather_mm_embeddings(batch, 1)

    assert len(embeds) == 1
    assert int(mask.sum()) == 64


class _MultimodalStub(torch.nn.Module):
    """A multimodal model that is its own language model."""

    def get_language_model(self):
        return self


class _EncoderGraphModel(_MultimodalStub):
    supports_rbln_encoder_graph = True
    rbln_encoder_input_keys = ("pixel_values",)

    def __init__(self, budgets):
        super().__init__()
        self.budgets = budgets

    def get_rbln_encoder_token_budgets(self, vllm_config):
        return self.budgets

    def get_rbln_encoder_input_specs(self, token_budget):
        return [EncoderInput("pixels", (token_budget, 1), axis=0, pad=0.0)]

    # Not reached when the state is built.
    get_encoder_cudagraph_item_specs = MagicMock()
    select_encoder_cudagraph_items = get_rbln_encoder_module = MagicMock()
    prepare_rbln_encoder_replay_buffers = MagicMock()


@pytest.mark.parametrize(
    "model, first_rank, built",
    [
        (_EncoderGraphModel([16, 32]), True, True),
        # A later stage owns no encoder.
        (_EncoderGraphModel([16, 32]), False, False),
        # Its image and video limits are 0: no vision tower to run.
        (_EncoderGraphModel([]), True, False),
        (_MultimodalStub(), True, False),
    ],
)
def test_upstream_s_encoder_runner_takes_the_encoder_graph_manager(
    monkeypatch, model, first_rank, built
):
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

    import vllm_rbln.v1.worker.model_states.interface as interface
    from vllm_rbln.v1.worker.model_states.default import DefaultModelState

    monkeypatch.setattr(
        interface, "get_pp_group", lambda: SimpleNamespace(is_first_rank=first_rank)
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16, get_inputs_embeds_size=lambda: 8, uses_mrope=False
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
    )

    state = DefaultModelState(vllm_config, model, EncoderCache(), torch.device("cpu"))

    manager = state.encoder_graph_manager
    assert (manager is not None) == built
    assert state.encoder_runner.cudagraph_manager is manager
    if built:
        assert manager.token_budgets == [16, 32]


@pytest.mark.parametrize(
    "encoder_graph, mm_prefix, budgets, caps, error",
    [
        (False, False, [], {}, "SupportsRBLNEncoderGraph"),
        # The longest range is an image at the largest budget.
        (True, True, [256, 600], {}, "cannot hold a multimodal range of 600"),
        (True, True, [256, 512], {}, None),
        (True, False, [256, 600], {}, None),
        # Every cap the scheduler puts on a step has to hold the longest range.
        (
            True,
            True,
            [256, 512],
            {"long_prefill_token_threshold": 256},
            "long_prefill_token_threshold=256 would split",
        ),
        (
            True,
            True,
            [256, 512],
            {"max_num_scheduled_tokens": 300},
            "max_num_scheduled_tokens=300 would split",
        ),
        (True, True, [256, 512], {"long_prefill_token_threshold": 512}, None),
    ],
)
def test_a_multimodal_model_without_a_compiled_encoder_is_refused(
    encoder_graph, mm_prefix, budgets, caps, error
):
    from vllm_rbln.v1.worker.model_runner import check_rbln_multimodal

    model = _EncoderGraphModel(budgets) if encoder_graph else nn.Module()
    config = SimpleNamespace(
        model_config=SimpleNamespace(is_mm_prefix_lm=mm_prefix),
        scheduler_config=SimpleNamespace(
            **{"long_prefill_token_threshold": 0, "max_num_scheduled_tokens": None}
            | caps
        ),
        additional_config=SimpleNamespace(prefill_chunk_size=[128, 512]),
        speculative_config=None,
    )
    if error is None:
        check_rbln_multimodal(config, model)
    else:
        with pytest.raises(ValueError, match=error):
            check_rbln_multimodal(config, model)


class _TextEmbeddings(nn.Module):
    def embed_input_ids(self, input_ids):
        return 10.0 * input_ids[..., None]


class _MultimodalModel(nn.Module):
    """Text embeddings of 10 * the token id; records the forward's inputs."""

    def __init__(self):
        super().__init__()
        self.seen = {}
        self.language_model = _TextEmbeddings()

    def get_language_model(self):
        return self.language_model

    def forward(self, input_ids, positions, inputs_embeds=None):
        self.seen = {"input_ids": input_ids, "inputs_embeds": inputs_embeds}
        return torch.zeros(1, 3, 1)


def test_the_compiled_forward_merges_the_image_embeddings(
    make_model_runner, monkeypatch
):
    import vllm_rbln.v1.worker.model_runner as module

    model = _MultimodalModel()
    monkeypatch.setattr(
        module,
        "get_model_loader",
        lambda load_config: SimpleNamespace(load_model=lambda **kwargs: model),
    )
    monkeypatch.setattr(module, "compile", lambda target, **kwargs: target)
    monkeypatch.setattr(module, "mark_decoder_regions", lambda model: None)
    monkeypatch.setattr(module, "build_process_group_dict", lambda: {})
    monkeypatch.setattr(module, "check_rbln_multimodal", lambda config, model: None)
    monkeypatch.setattr(
        module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    from vllm_rbln.v1.worker.model_states.default import DefaultModelState

    state = object.__new__(DefaultModelState)
    state.model = model
    state.encoder_graph_manager = None
    state.language_model_path = ["language_model"]
    monkeypatch.setattr(module, "init_model_state", lambda *args: state)
    runner = make_model_runner()
    runner.encoder_cache = object()
    runner.load_model()
    input_ids = torch.tensor([[1, 2, 3]])
    positions = torch.arange(3)[None]

    runner.model_forward(
        None,
        input_ids=input_ids,
        positions=positions,
        mm_embeds=torch.full((1, 3, 1), -1.0),
        mm_mask=torch.tensor([[[0.0], [1.0], [0.0]]]),
    )
    merged = model.seen
    runner.model_forward(None, input_ids=input_ids, positions=positions)

    assert merged["input_ids"] is None
    assert merged["inputs_embeds"].view(-1).tolist() == [10.0, -1.0, 30.0]
    assert model.seen["input_ids"] is input_ids
    assert model.seen["inputs_embeds"] is None


@pytest.mark.parametrize("carries_state", [False, True])
def test_an_encoder_that_carries_state_gets_its_own_output_buffers(
    make_model_runner, monkeypatch, carries_state
):
    # A carried output is the next run's input, so a static output buffer the
    # next run writes into would overwrite the input it is reading.
    import vllm_rbln.v1.worker.model_runner as module
    from vllm_rbln.v1.worker.model_states.default import DefaultModelState

    model = _MultimodalModel()
    encoder = nn.Identity()
    static_output = {}

    def compile(target, **kwargs):
        static_output[target] = kwargs["use_static_output"]
        return target

    monkeypatch.setattr(
        module,
        "get_model_loader",
        lambda load_config: SimpleNamespace(load_model=lambda **kwargs: model),
    )
    monkeypatch.setattr(module, "compile", compile)
    monkeypatch.setattr(module, "mark_decoder_regions", lambda model: None)
    monkeypatch.setattr(module, "build_process_group_dict", lambda: {})
    monkeypatch.setattr(module, "check_rbln_multimodal", lambda config, model: None)
    monkeypatch.setattr(
        module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    state = object.__new__(DefaultModelState)
    state.model = model
    state.encoder_graph_manager = SimpleNamespace(
        carries_state=carries_state,
        compile=lambda compile_encoder: compile_encoder(encoder),
    )
    state.language_model_path = ["language_model"]
    monkeypatch.setattr(module, "init_model_state", lambda *args: state)
    runner = make_model_runner()
    runner.encoder_cache = object()

    runner.load_model()

    assert static_output[encoder] is not carries_state


class _FrameModel:
    """Items of `rows` patches a run, two rows a token, whose encoder input is
    the item's rows; precomputed embeddings carry no pixels."""

    rbln_encoder_input_keys = ("pixel_values",)

    def __init__(self, runs):
        self.runs = runs

    def get_encoder_cudagraph_item_specs(self, mm_kwargs):
        return [
            EncoderItemSpec(input_size=sum(runs), output_tokens=sum(runs) // 2)
            for runs in self.runs
        ]

    def select_encoder_cudagraph_items(self, mm_kwargs, indices):
        return {"runs": self.runs[indices[0]]}

    def get_rbln_encoder_module(self):
        return nn.Linear(1, 1)

    def get_rbln_encoder_input_specs(self, token_budget):
        return [EncoderInput("pixels", (2 * token_budget, 1), axis=0, pad=0.0)]

    def prepare_rbln_encoder_replay_buffers(self, mm_kwargs):
        return [[torch.ones(rows, 1)] for rows in mm_kwargs["runs"]]


def test_each_encoder_run_takes_the_smallest_budget_holding_its_rows():
    from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

    # A segment shorter than the others closes the second item.
    manager = RBLNEncoderGraphManager(
        _FrameModel([[8], [16, 16, 4]]), [4, 8], torch.device("cpu")
    )
    budgets = []

    def encoder(pixels):
        budgets.append(pixels.shape[0] // 2)
        return pixels[::2, 0]

    manager.encoder = encoder

    outputs = manager.execute({"pixel_values": None})

    assert budgets == [4, 8, 8, 4]
    assert [output.shape[0] for output in outputs] == [4, 18]


def test_a_carried_input_starts_each_item_at_its_pad_and_takes_the_last_output():
    from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

    class CountingModel(_FrameModel):
        def get_rbln_encoder_input_specs(self, token_budget):
            return [
                *super().get_rbln_encoder_input_specs(token_budget),
                EncoderInput("runs_before", (1,), axis=0, pad=0.0, carried=True),
            ]

    manager = RBLNEncoderGraphManager(
        CountingModel([[8, 8, 4], [8]]), [4], torch.device("cpu")
    )
    seen = []

    def encoder(pixels, runs_before):
        seen.append(int(runs_before))
        return pixels[::2, 0], runs_before + 1

    manager.encoder = encoder

    outputs = manager.execute({"pixel_values": None})

    assert manager.carries_state
    assert seen == [0, 1, 2, 0]
    assert [output.shape[0] for output in outputs] == [10, 4]


def test_precomputed_embeddings_bypass_the_compiled_encoder():
    from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

    manager = RBLNEncoderGraphManager(_FrameModel([[8]]), [4], torch.device("cpu"))
    manager.encoder = MagicMock()

    assert manager.execute({"image_embeds": torch.zeros(4, 8)}) is None
    manager.encoder.assert_not_called()


def _hybrid_state(monkeypatch, *, spec=True):
    """A recurrent-state model's state, its builder calls recorded."""
    import vllm_rbln.v1.worker.model_states.mamba_hybrid as mamba_hybrid

    config = MagicMock()
    config.scheduler_config.max_num_seqs = 4
    config.speculative_config = MagicMock() if spec else None
    state = RBLNMambaHybridModelState(config, nn.Module(), None, "cpu")
    calls: list = []
    monkeypatch.setattr(
        mamba_hybrid, "build_attn_metadata", lambda *args: calls.append(args[4])
    )
    monkeypatch.setattr(
        DefaultModelState,
        "prepare_attn",
        lambda self, *args: calls.append("default"),
    )
    spec = MambaSpec(block_size=16, shapes=((1,),), dtypes=(torch.float32,))
    state.initialize_kv_cache(
        SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)])
    )
    return state, calls


def _hybrid_step(slots, computed, scheduled, *, window=3, decode=True, shift=0):
    computed = np.array(computed)
    return SimpleNamespace(
        num_reqs=len(slots),
        idx_mapping_np=np.array(slots),
        num_computed_tokens_np=computed,
        num_scheduled_tokens=np.array(scheduled),
        positions=(computed - shift)[:, None] + np.arange(window),
        input_ids=np.zeros((len(slots), window), dtype=np.int64),
        decode_graph_eligible=decode,
    )


def _new_req(num_computed):
    return SimpleNamespace(num_computed_tokens=num_computed, prefill_token_ids=None)


def test_a_verify_step_replays_the_drafts_the_last_one_accepted(monkeypatch):
    state, calls = _hybrid_state(monkeypatch)
    state.add_request(2, _new_req(0))
    state.add_request(0, _new_req(4))
    # A prefill chunk of 6 tokens, sampling the first token.
    prefill = _hybrid_step([2], [0], [6], window=8, decode=False)
    state.preprocess_state(prefill)
    state.prepare_attn(prefill, (), [], None)
    state.postprocess_state(np.array([2]), np.array([1]))
    # Slot 2 verifies 1 + 2 drafts, slot 0 carries no drafts (slack 2).
    verify = _hybrid_step([2, 0], [6, 4], [3, 1])
    state.preprocess_state(verify)
    state.prepare_attn(verify, (), [], None)
    state.postprocess_state(np.array([2, 0]), np.array([3, 1]))
    # Slot 2 accepted both drafts last step; slot 0 its one token.
    after = _hybrid_step([2, 0], [9, 5], [3, 3])
    state.preprocess_state(after)
    state.prepare_attn(after, (), [], None)

    assert calls[0] == "default"
    first, second = calls[1], calls[2]
    assert first["num_accepted"].tolist() == [0, 0]
    assert first["state_load_pos"].tolist() == [5, 3]
    assert first["back_pad"].tolist() == [0, 2]
    assert second["num_accepted"].tolist() == [2, 0]
    # The last positions of the previous step, past rejected drafts included.
    assert second["state_load_pos"].tolist() == [8, 4]
    assert second["back_pad"].tolist() == [0, 0]


def test_a_new_request_in_a_reused_slot_replays_nothing(monkeypatch):
    state, calls = _hybrid_state(monkeypatch)
    state.add_request(1, _new_req(0))
    step = _hybrid_step([1], [6], [3])
    state.preprocess_state(step)
    state.postprocess_state(np.array([1]), np.array([3]))
    # Preempted, then resumed from a prefix hit of 4 tokens.
    state.add_request(1, _new_req(4))
    step = _hybrid_step([1], [4], [3])
    state.preprocess_state(step)
    state.prepare_attn(step, (), [], None)

    assert calls[-1]["num_accepted"].tolist() == [0]
    assert calls[-1]["state_load_pos"].tolist() == [3]


def test_a_verify_window_shifted_back_at_max_model_len_is_refused(monkeypatch):
    # Rerunning computed positions would fold their tokens into the recurrent
    # state a second time.
    state, _ = _hybrid_state(monkeypatch)
    state.add_request(0, _new_req(0))

    with pytest.raises(
        NotImplementedError,
        match=r"recurrent-state replay.*max_model_len.*front_pad=\[1\]",
    ):
        state.preprocess_state(_hybrid_step([0], [6], [3], shift=1))


def test_a_warm_up_verify_replays_nothing(monkeypatch):
    state, calls = _hybrid_state(monkeypatch)
    state.prepare_attn(_hybrid_step([0, 0], [0, 0], [3, 3]), (), [], None)

    assert all(t.tolist() == [0, 0] for t in calls[0].values())


def test_without_drafts_a_hybrid_model_builds_as_any_other(monkeypatch):
    state, calls = _hybrid_state(monkeypatch, spec=False)
    state.add_request(0, _new_req(0))
    step = _hybrid_step([0], [6], [1], window=1)
    state.preprocess_state(step)
    state.prepare_attn(step, (), [], None)

    assert calls == ["default"]


def test_a_prefill_pads_to_the_shortest_chunk_size_that_holds_it(make_model_runner):
    runner = make_model_runner(additional_config={"prefill_chunk_size": [64, 128]})
    short, _ = _step(runner, schedule_new("a", prompt_token_ids=[list(range(40))]))
    long, _ = _step(
        runner,
        schedule_new("b", prompt_token_ids=[list(range(100))], block_ids=[([2],)]),
    )
    assert (short.query_len_after_padding, long.query_len_after_padding) == (64, 128)


def test_a_decode_batch_runs_the_longest_history_first(make_model_runner):
    runner = make_model_runner()
    _step(runner, schedule_new("short", prompt_token_ids=[[1, 2]]))
    _step(
        runner,
        schedule_new("long", prompt_token_ids=[[1, 2, 3, 4]], block_ids=[([2],)]),
    )
    # The scheduler lists the shorter request first.
    batch, _ = _step(runner, _decode(runner, ["short", "long"], [7, 8]))
    assert batch.req_ids == ["long", "short"]
    assert batch.input_ids[:, 0].tolist() == [8, 7]


@pytest.mark.parametrize(("backend", "fail_fast"), [("mp", True), ("uni", False)])
def test_the_output_fails_fast_only_under_the_multiprocess_executor(
    make_model_runner, backend, fail_fast
):
    runner = make_model_runner(distributed_executor_backend=backend)
    assert runner.fail_fast is fail_fast


def test_the_dp_token_dimension_reaches_the_forward_context(
    make_model_runner, monkeypatch
):
    import vllm_rbln.v1.worker.model_runner as module

    one_stage = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(module, "get_pp_group", lambda: one_stage)
    seen = {}

    def forward_context(*args, **kwargs):
        seen.update(kwargs)
        return contextlib.nullcontext()

    monkeypatch.setattr(module, "set_forward_context", forward_context)
    runner = make_model_runner()
    runner.model_forward = lambda token_indices, **inputs: None
    batch, attn = _step(runner, schedule_new("a", prompt_token_ids=[[5, 6, 7]]))
    batch.num_tokens_padded = 64

    runner._model_forward(batch, attn, {})

    assert seen["num_padded_tokens"] == 64
    assert seen["num_tokens"] == 3


def test_a_later_stage_s_warm_up_takes_its_input_at_the_padded_batch(
    make_model_runner, monkeypatch
):
    # A peer can pad the decode batch past this rank's requests; the sender's
    # tensors are at that padded batch, and so must the receiving buffers be.
    import vllm_rbln.v1.worker.model_runner as module

    monkeypatch.setattr(
        module,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=False),
    )
    monkeypatch.setattr(module, "stage_attn_metadata", lambda *args: None)
    monkeypatch.setattr(
        module, "set_forward_context", lambda *a, **k: contextlib.nullcontext()
    )
    runner = make_model_runner()
    runner.model = SimpleNamespace(
        make_empty_intermediate_tensors=lambda batch_size, dtype, device: {
            "hidden_states": torch.zeros(batch_size, 4)
        }
    )
    seen = {}
    runner.model_forward = lambda token_indices, **inputs: seen.update(inputs)
    batch = runner._pad(
        InputBatch.make_dummy(1, 1, decode=True),
        BatchDescriptor(num_reqs_padded=4, query_len=1, num_tokens_padded=None),
    )

    runner._model_forward(batch, {}, {})

    hidden = seen["intermediate_tensors"]["hidden_states"]
    assert hidden.shape == (4, 1, 4)
    # One buffer per shape: a graph input keeps its address.
    assert runner._intermediate_buffers(4, 1)["hidden_states"] is hidden


@pytest.mark.parametrize("strict_kv_producer", [False, True])
def test_only_a_verifying_role_warms_the_rejection_sampler(
    make_model_runner, monkeypatch, strict_kv_producer
):
    import vllm_rbln.v1.worker.model_runner as module
    from vllm_rbln.v1.worker.spec_decode.rbln_rejection_sampler import (
        RBLNRejectionSampler,
    )

    monkeypatch.setattr(
        module,
        "mega_cache",
        SimpleNamespace(
            config_signature=lambda vllm_config, extra_hash_factors: "sig",
            load=lambda model, sig: None,
            save=lambda model, sig: None,
        ),
    )
    runner = make_model_runner()
    runner.run_model_graphs = lambda: []
    runner.rejection_sampler = MagicMock(spec=RBLNRejectionSampler)
    runner.strict_kv_producer = strict_kv_producer

    runner.warmup_model()

    assert runner.rejection_sampler.warm_up.called is not strict_kv_producer


def test_a_range_a_prefix_hit_resumed_reads_to_its_end(monkeypatch):
    image = SimpleNamespace(
        modality="image",
        mm_position=SimpleNamespace(extract_embeds_range=lambda: [(5, 14)]),
    )

    # The hit ended at 9, inside the image's 5..14.
    row_ends = _mm_prefix_row_ends(monkeypatch, [image], _mm_batch(9, 8, 16))

    assert row_ends[:8].tolist() == [5] * 6 + [6, 7]


def test_a_backend_stride_order_permutes_the_allocation_not_the_view(monkeypatch):
    from vllm.config import set_current_vllm_config
    from vllm.platforms import current_platform

    from vllm_rbln.v1.attention.backends.flash_attention import (
        RBLNFlashAttentionBackend,
    )
    from vllm_rbln.v1.worker.attn_utils import init_kv_cache

    config = make_runner_config()
    full = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=config.model_config.get_num_kv_heads(config.parallel_config),
        head_size=config.model_config.get_head_size(),
        dtype=config.model_config.dtype,
    )
    kv_cache_config = make_kv_cache_config(groups=[("full.0",)], specs=[full])
    config.compilation_config.static_forward_context["full.0"] = SimpleNamespace(
        bind_kv_cache=lambda cache: None
    )
    groups = [
        [
            SimpleNamespace(
                kv_cache_spec=full,
                backend=RBLNFlashAttentionBackend,
                kv_cache_group_id=0,
                layer_names=["full.0"],
            )
        ]
    ]

    def allocate():
        with set_current_vllm_config(config):
            kv = init_kv_cache(
                config,
                kv_cache_config,
                groups,
                [BLOCK_SIZE],
                torch.device(current_platform.device_type),
                {},
            )
        return kv.caches[0], kv.block_axes["full.0"]

    semantic, semantic_axis = allocate()
    order = (1, 0, *range(2, semantic.dim()))
    monkeypatch.setattr(
        RBLNFlashAttentionBackend,
        "get_kv_cache_stride_order",
        staticmethod(lambda *args, **kwargs: order),
        raising=False,
    )

    cache, block_axis = allocate()

    assert cache.shape == semantic.shape and block_axis == semantic_axis
    assert not cache.is_contiguous()
    assert cache.permute(*order).is_contiguous()
