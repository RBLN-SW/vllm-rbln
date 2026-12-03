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

# RBLNModelRunner's small pure helpers, on a bare object.__new__ stub with only
# what each method reads. Methods that need the real runner's buffers live in
# test_rbln_model_runner_states / _inputs / _kv_cache. The one exception is
# TestShapeConfigWiring: what it checks is produced by __init__, so a stub could
# only repeat itself -- it builds a real runner and carries its own device marker.

import contextlib
import json
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch
import vllm.distributed.ec_transfer.ec_transfer_state as ec_state
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.multimodal.inputs import PlaceholderRange
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheTensor
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    ECConnectorOutput,
    KVConnectorOutput,
    LogprobsTensors,
    SamplerOutput,
)
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.kv_connector_model_runner_mixin import (
    KVConnectorModelRunnerMixin,
)

import vllm_rbln.platform as platform
import vllm_rbln.v1.worker.dp_utils as dp_utils
import vllm_rbln.v1.worker.rbln_model_runner as mr
import vllm_rbln.v1.worker.utils as worker_utils
from tests.vllm.v1.worker.utils import (
    make_runner_config,
    make_speculative_config,
    schedule_new,
)
from vllm_rbln.config import RBLNConfig
from vllm_rbln.v1.core.rbln_kv_cache_manager import KVCacheCopyOp
from vllm_rbln.v1.spec_decode.eagle import RBLNEagleProposer
from vllm_rbln.v1.spec_decode.gemma4 import RBLNGemma4Proposer
from vllm_rbln.v1.spec_decode.utils import eagle_prepare_inputs_padded
from vllm_rbln.v1.worker.bucketing.exponential_bucketing_manager import (
    ExponentialBucketingManager,
)
from vllm_rbln.v1.worker.dp_utils import (
    BatchDescriptor,
    BatchRoute,
    DPStatus,
    ShapeConfig,
)
from vllm_rbln.v1.worker.input_stager import InputStager
from vllm_rbln.v1.worker.rbln_model_runner import (
    ExecuteModelState,
    RBLNModelRunner,
    _compose_sampler_indices,
    _depad_sampler_output,
    _pad_rows,
    _pad_sampling_metadata,
    _pad_spec_decode_metadata,
)


def _resolved_batch(
    *, num_reqs_padded, query_len, num_tokens_padded, route=BatchRoute.AGREED
):
    """What _determine_batch_execution_and_padding returns, for tests that drive
    _dummy_run without a DP group."""
    return (
        BatchDescriptor(
            num_reqs_padded=num_reqs_padded,
            query_len=query_len,
            num_tokens_padded=num_tokens_padded,
        ),
        route,
        torch.tensor([0, 0], dtype=torch.int32),
    )


def _make_runner_stub(**attrs):
    # Text-only runner without __init__; tests supply method-specific state.
    # __init__ always sets dp_status and is_strict_kv_producer, and the step
    # phase and the dummy step read them before anything publishes one.
    runner = object.__new__(RBLNModelRunner)
    runner.dp_status = None
    runner.is_strict_kv_producer = False
    runner.supports_mm_inputs = False
    runner.model_config = SimpleNamespace(is_mm_prefix_lm=False)
    runner.mrope_positions = None
    runner.use_async_scheduling = False
    runner._prev_async_output = None
    runner.kv_cache_whole_block_copy = set()
    runner.kv_cache_head_inner = {}
    for key, value in attrs.items():
        setattr(runner, key, value)
    return runner


@pytest.mark.parametrize("early_store", [False, True])
def test_sample_tokens_collects_deferred_store_in_the_same_output(
    monkeypatch, early_store
):
    from vllm.distributed.kv_events import BlockStored
    from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import (
        LMCacheKVEvents,
    )

    event = BlockStored([7], None, [1, 2], 2, None, "rds", None)
    early = LMCacheKVEvents(num_workers=1)
    early.add_events([event] if early_store else [])
    late = LMCacheKVEvents(num_workers=1)
    late.add_events([event])
    order = []

    def collect_events():
        order.append("events")
        return late

    connector = SimpleNamespace(
        wait_for_save=lambda: order.append("save"),
        get_kv_connector_kv_cache_events=collect_events,
        clear_connector_metadata=lambda: order.append("clear"),
    )
    monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: connector)
    runner = _make_runner_stub(
        execute_model_state=ExecuteModelState(
            SimpleNamespace(total_num_scheduled_tokens=1),
            None,
            None,
            SimpleNamespace(max_seq_len=1),
            None,
            None,
            None,
        ),
        kv_connector_output=KVConnectorOutput(kv_cache_events=early),
        ec_connector_output=None,
        speculative_config=SimpleNamespace(use_eagle=lambda: False),
        use_async_scheduling=False,
        _sample=lambda *a: SamplerOutput(torch.tensor([[7]]), None),
        _bookkeeping_sync=lambda *a: (0, None, [], {}, [], {}, []),
        propose_draft_token_ids=lambda *a: order.append("draft"),
        input_batch=SimpleNamespace(sampling_metadata=None),
        num_spec_tokens=1,
        effective_drafter_max_model_len=100,
    )
    output = runner.sample_tokens(None)

    assert order == ["draft", "save", "events", "clear"]
    events = output.kv_connector_output.kv_cache_events
    assert events.get_number_of_workers() == 1
    assert events.aggregate().get_all_events() == [event]


@pytest.mark.parametrize("use_async_scheduling", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("is_prefill", [True, False])
def test_gemma4_drafts_nothing_on_a_prefill_step(is_prefill, use_async_scheduling):
    drafted = []

    def propose(*args):
        drafted.append(True)
        return torch.tensor([[1, 2, 3, 4]])

    runner = _make_runner_stub(
        execute_model_state=ExecuteModelState(
            SimpleNamespace(total_num_scheduled_tokens=1),
            None,
            None,
            SimpleNamespace(max_seq_len=1),
            None,
            None,
            None,
        ),
        kv_connector_output=None,
        ec_connector_output=None,
        _is_prefill_step=is_prefill,
        use_async_scheduling=use_async_scheduling,
        # Under async scheduling, the drafts of a decode request sitting the step
        # out, which it verifies when it returns.
        _draft_token_ids_by_req={"b": [5, 6, 7, 8]},
        drafter=object.__new__(RBLNGemma4Proposer),
        speculative_config=SimpleNamespace(use_eagle=lambda: True),
        _sample=lambda *a: SamplerOutput(torch.tensor([[7]]), None),
        _bookkeeping_sync=lambda *a: (0, None, [[7]], {}, ["r"], {"r": 0}, []),
        propose_draft_token_ids=propose,
        input_batch=SimpleNamespace(
            sampling_metadata=None, req_ids=["r"], vocab_size=32000
        ),
        num_spec_tokens=4,
        effective_drafter_max_model_len=100,
        # What async scheduling reads to hand the step back and to record it.
        requests={"r": None, "b": None},
        _record_sampled_token_ids=lambda *a: None,
        _pending_draft=None,
        _placeholder_pos={},
        _async_logprobs_tensors=None,
        fail_fast=False,
        parallel_config=SimpleNamespace(rank=0, data_parallel_rank=0),
    )
    runner.sample_tokens(None)
    drafts = runner.take_draft_token_ids()

    # Under async scheduling the step is drafted when it is resolved.
    assert drafted == ([] if is_prefill else [True])
    assert drafts.req_ids == ["r"]
    assert drafts.draft_token_ids == ([[]] if is_prefill else [[1, 2, 3, 4]])
    if use_async_scheduling:
        assert runner._draft_token_ids_by_req == {
            "b": [5, 6, 7, 8],
            **({} if is_prefill else {"r": [1, 2, 3, 4]}),
        }


def _sampling_metadata(
    n, *, no_penalties=True, spec_token_ids=None, allowed_token_ids_mask=None
):
    return SamplingMetadata(
        temperature=torch.ones(n),
        all_greedy=False,
        all_random=True,
        top_p=torch.ones(n),
        top_k=torch.zeros(n, dtype=torch.long),
        generators={},
        max_num_logprobs=None,
        no_penalties=no_penalties,
        prompt_token_ids=None,
        frequency_penalties=torch.zeros(n),
        presence_penalties=torch.zeros(n),
        repetition_penalties=torch.ones(n),
        output_token_ids=[[] for _ in range(n)],
        allowed_token_ids_mask=allowed_token_ids_mask,
        bad_words_token_ids={},
        logitsprocs=None,
        logprob_token_ids=None,
        spec_token_ids=spec_token_ids,
        thinking_budget_state_holder=None,
    )


def _spec_decode_metadata(num_draft_tokens: list[int]) -> SpecDecodeMetadata:
    num_sampled_tokens = [n + 1 for n in num_draft_tokens]
    cu_sampled = torch.tensor(num_sampled_tokens, dtype=torch.int32).cumsum(0)
    cu_draft = torch.tensor(num_draft_tokens, dtype=torch.int32).cumsum(0)
    total_draft = int(cu_draft[-1])
    return SpecDecodeMetadata(
        draft_token_ids=torch.zeros(total_draft, dtype=torch.int32),
        num_draft_tokens=list(num_draft_tokens),
        cu_num_draft_tokens=cu_draft,
        cu_num_sampled_tokens=cu_sampled,
        target_logits_indices=torch.arange(total_draft, dtype=torch.int32),
        bonus_logits_indices=cu_sampled - 1,
        logits_indices=torch.arange(int(cu_sampled[-1]), dtype=torch.int32),
    )


def _input_batch(num_reqs=0):
    ib = InputBatch(
        max_num_reqs=8,
        max_model_len=64,
        max_num_batched_tokens=64,
        device=torch.device("cpu"),
        vocab_size=1000,
        block_sizes=[16],
        kernel_block_sizes=[16],
        max_num_blocks_per_req=[4],
    )
    for i in range(num_reqs):
        ib.add_request(
            _cached_state(f"r{i}", prompt_len=3 + i, block_ids=([i, i + 1],))
        )
    return ib


def _cached_state(req_id, *, prompt_len=3, num_computed=0, block_ids=None):
    return CachedRequestState(
        req_id=req_id,
        prompt_token_ids=list(range(prompt_len)),
        mm_features=None,
        sampling_params=SamplingParams(temperature=1.0),
        pooling_params=None,
        generator=None,
        block_ids=block_ids or ([0, 1],),
        num_computed_tokens=num_computed,
        output_token_ids=[],
    )


class TestGetCumsumAndArange:
    @staticmethod
    def _runner():
        return _make_runner_stub(arange_np=np.arange(64))

    def test_basic_example(self):
        cu, ar = self._runner()._get_cumsum_and_arange(np.array([2, 5, 3]))
        assert cu.tolist() == [2, 7, 10]
        assert ar.tolist() == [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]

    def test_single_element(self):
        cu, ar = self._runner()._get_cumsum_and_arange(np.array([4]))
        assert cu.tolist() == [4]
        assert ar.tolist() == [0, 1, 2, 3]

    def test_two_elements(self):
        cu, ar = self._runner()._get_cumsum_and_arange(np.array([3, 2]))
        assert cu.tolist() == [3, 5]
        assert ar.tolist() == [0, 1, 2, 0, 1]

    def test_all_ones(self):
        cu, ar = self._runner()._get_cumsum_and_arange(np.array([1, 1, 1]))
        assert cu.tolist() == [1, 2, 3]
        assert ar.tolist() == [0, 0, 0]

    def test_cumsum_dtype_respected(self):
        cu, _ = self._runner()._get_cumsum_and_arange(
            np.array([2, 3]), cumsum_dtype=np.int32
        )
        assert cu.dtype == np.int32


class TestPadDepad:
    def test_pad_rows_repeats_last_row(self):
        t = torch.arange(6).reshape(2, 3)
        out = _pad_rows(t, 4)
        assert out.shape == (4, 3)
        assert torch.equal(out[:2], t)
        assert torch.equal(out[2], t[1])
        assert torch.equal(out[3], t[1])

    def test_pad_rows_reuses_storage_when_at_bucket(self):
        # A batch already at the bucket is handed through untouched -- reuse is
        # what keeps the sampler graph's input address fixed across steps.
        t = torch.arange(6).reshape(2, 3)
        out = _pad_rows(t, 2)
        assert torch.equal(out, t)
        assert out is t

    def test_pad_rows_none_passthrough(self):
        assert _pad_rows(None, 4) is None

    def test_pad_sampling_metadata_pads_rows_and_lists(self):
        # With penalties on, penalty rows + prompt/output lists are padded too.
        p = _pad_sampling_metadata(_sampling_metadata(2, no_penalties=False), 4)
        assert p.temperature.shape[0] == 4
        assert p.top_p.shape[0] == 4
        assert p.top_k.shape[0] == 4
        assert p.frequency_penalties.shape[0] == 4
        assert len(p.output_token_ids) == 4
        assert p.output_token_ids[2] == []

    def test_pad_sampling_metadata_pads_allowed_token_ids_mask(self):
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0, 3] = True
        p = _pad_sampling_metadata(
            _sampling_metadata(2, allowed_token_ids_mask=mask), 4
        )
        assert p.allowed_token_ids_mask.shape == (4, 10)
        assert torch.equal(p.allowed_token_ids_mask[:2], mask)

    def test_depad_sampler_output_trims_to_num_reqs(self):
        out = SamplerOutput(
            sampled_token_ids=torch.arange(4).reshape(4, 1), logprobs_tensors=None
        )
        assert _depad_sampler_output(out, 2).sampled_token_ids.shape == (2, 1)

    def test_depad_sampler_output_keeps_every_speculative_logprob_position(self):
        batch_size = 4
        output_width = 3
        out = SamplerOutput(
            sampled_token_ids=torch.zeros(
                (batch_size, output_width), dtype=torch.int32
            ),
            logprobs_tensors=LogprobsTensors(
                torch.zeros((batch_size * output_width, 2), dtype=torch.int32),
                torch.zeros((batch_size * output_width, 2)),
                torch.zeros(batch_size * output_width, dtype=torch.int32),
            ),
        )

        depadded = _depad_sampler_output(out, 2)

        assert depadded.sampled_token_ids.shape == (2, output_width)
        assert depadded.logprobs_tensors is not None
        assert depadded.logprobs_tensors.logprobs.shape[0] == 2 * output_width

    def test_pad_spec_decode_metadata_preserves_packed_token_axes(self):
        original = _spec_decode_metadata([1, 1])

        padded = _pad_spec_decode_metadata(original, 4)

        assert padded.num_draft_tokens == [1, 1, 0, 0]
        assert padded.cu_num_draft_tokens.shape[0] == 4
        assert padded.cu_num_sampled_tokens.shape[0] == 4
        assert padded.bonus_logits_indices.shape[0] == 4
        assert padded.max_spec_len == original.max_spec_len
        assert torch.equal(padded.target_logits_indices, original.target_logits_indices)
        assert torch.equal(padded.logits_indices, original.logits_indices)

    def test_padded_metadata_breaks_the_eagle_reader_it_would_reach(self):
        # Why the pad lives in _sample, not in the producer: this reader
        # differences cu_num_draft_tokens against num_reqs-sized tensors.
        padded = _pad_spec_decode_metadata(_spec_decode_metadata([1, 1]), 4)

        with pytest.raises(RuntimeError):
            eagle_prepare_inputs_padded(
                padded.cu_num_draft_tokens,
                torch.tensor([2, 2], dtype=torch.int32),
                torch.tensor([0, 2, 4], dtype=torch.int32),
            )


class TestSamplePadding:
    def test_custom_sampler_applies_fused_penalties_to_the_live_batch(
        self, monkeypatch
    ):
        import vllm_rbln.v1.sample.rbln_sampler as sampling
        from tests.vllm.v1.sample.utils import build_input_batch

        monkeypatch.setattr(sampling, "compile_sampler", lambda fn, _: fn)
        monkeypatch.setattr(sampling, "rbln_greedy_sample", lambda x: x.argmax(dim=-1))
        batch = build_input_batch(
            [("a", SamplingParams(temperature=0.0, repetition_penalty=1.2))],
            vocab_size=16384,
            output_token_ids=[42],
        )
        sampler = sampling.RBLNSampler(fused_sampling=True)
        runner = _make_runner_stub(
            sampler=sampler, input_batch=batch, _is_prefill_step=False
        )
        logits = torch.zeros(1, 16384)
        logits[0, 42], logits[0, 43] = 6.0, 5.5

        output = runner._sample(logits, None)

        assert output.sampled_token_ids.tolist() == [[43]]
        assert {key[0] for key in sampler._fused_graphs} == {"greedy"}

    @staticmethod
    def _runner(rejection_output: SamplerOutput, *, sampler: bool):
        rejection_sampler = MagicMock(return_value=rejection_output)
        runner = _make_runner_stub(
            rbln_config=RBLNConfig(use_custom_sampler=sampler),
            _is_prefill_step=False,
            use_async_scheduling=False,
            input_batch=SimpleNamespace(
                num_reqs=2,
                sampling_metadata=_sampling_metadata(2, spec_token_ids=[[], []]),
            ),
            bucketing_manager=SimpleNamespace(
                decode_batch_buckets=[2, 4], max_batch_size=4
            ),
            max_num_reqs=8,
            rejection_sampler=rejection_sampler,
        )
        return runner, rejection_sampler

    def test_compiled_rejection_sampler_uses_per_stage_batch_bound(self):
        output = SamplerOutput(
            sampled_token_ids=torch.zeros((4, 3), dtype=torch.int32),
            logprobs_tensors=None,
        )
        runner, rejection_sampler = self._runner(output, sampler=True)

        runner._sample(torch.zeros((4, 10)), _spec_decode_metadata([1, 1]))

        padded_metadata = rejection_sampler.call_args.args[0]
        assert len(padded_metadata.num_draft_tokens) == 4

    def test_torch_rejection_sampler_keeps_live_batch_metadata(self):
        output = SamplerOutput(
            sampled_token_ids=torch.zeros((2, 3), dtype=torch.int32),
            logprobs_tensors=None,
        )
        runner, rejection_sampler = self._runner(output, sampler=False)
        spec_decode_metadata = _spec_decode_metadata([1, 1])
        sampling_metadata = runner.input_batch.sampling_metadata

        runner._sample(torch.zeros((4, 10)), spec_decode_metadata)

        assert rejection_sampler.call_args.args[0] is spec_decode_metadata
        assert rejection_sampler.call_args.args[3] is sampling_metadata


def test_pooling_warmup_runs_without_language_model_head(monkeypatch):
    cache = SimpleNamespace(config_signature=Mock(), load=Mock(), save=Mock())
    monkeypatch.setattr(mr, "mega_cache", cache)
    monkeypatch.setattr(mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    runner = _make_runner_stub(
        vllm_config=SimpleNamespace(is_mm_encoder_only=False),
        model_config=SimpleNamespace(model="pooling", get_hidden_size=lambda: 8),
        is_pooling_model=True,
        run_model_graphs=Mock(),
        offload_context=nullcontext,
        compute_logits=Mock(side_effect=AssertionError("Pooling has no LM head")),
        bucketing_manager=SimpleNamespace(batch_buckets=[1]),
        device=torch.device("cpu"),
        dtype=torch.float32,
        speculative_config=None,
        drafter=None,
    )

    runner.warmup_model()

    runner.run_model_graphs.assert_called_once_with()
    cache.config_signature.assert_called_once_with(
        runner.vllm_config, extra_hash_factors={}
    )
    cache.save.assert_called_once_with("pooling", cache.config_signature.return_value)


class TestEncoderOnly:
    """An EC encoder-only instance runs the multimodal encoder and nothing else:
    its language model is a placeholder, and the scheduler finishes a request
    once its prompt is consumed."""

    def test_the_placeholder_language_model_reports_no_kv_cache(self, monkeypatch):
        attn = SimpleNamespace(get_kv_cache_spec=lambda cfg: "SPEC")
        monkeypatch.setattr(
            mr, "get_layers_from_vllm_config", lambda cfg, t: {"lm.attn": attn}
        )
        runner = _make_runner_stub(vllm_config=SimpleNamespace(is_mm_encoder_only=True))

        assert runner.get_kv_cache_spec() == {}

    def test_execute_model_encodes_and_samples_nothing(self, monkeypatch):
        order: list[str] = []
        monkeypatch.setattr(mr, "step_is_prefill", lambda so, **kw: True)
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
        runner = _make_runner_stub(
            vllm_config=SimpleNamespace(is_mm_encoder_only=True),
            execute_model_state=None,
            use_async_scheduling=False,
            encoder_cache={},
            _update_states=lambda so: order.append("update_states"),
            _execute_mm_encoder=lambda so: order.append("encode"),
            model_executable=Mock(side_effect=AssertionError("no language model")),
        )
        scheduler_output = SimpleNamespace(
            total_num_scheduled_tokens=8, num_scheduled_tokens={"r0": 5, "r1": 3}
        )

        output = runner.execute_model(scheduler_output)

        assert order == ["update_states", "encode"]
        assert output.req_ids == ["r0", "r1"]
        assert output.sampled_token_ids == [[], []]
        assert runner.execute_model_state is None

    def test_each_encoded_item_reaches_the_ec_connector(self, monkeypatch):
        published: list[str] = []
        monkeypatch.setattr(
            ec_state,
            "_EC_CONNECTOR_AGENT",
            SimpleNamespace(
                save_caches=lambda encoder_cache, mm_hash: published.append(mm_hash)
            ),
        )
        monkeypatch.setattr(
            mr,
            "group_and_batch_mm_kwargs",
            lambda mm_kwargs, device: [("image", len(mm_kwargs), {})],
        )
        embeds = (torch.ones(2, 4), torch.zeros(3, 4))
        features = [
            SimpleNamespace(data=object(), identifier=f"h{i}", modality="image")
            for i in range(2)
        ]
        runner = _make_runner_stub(
            requests={"r0": SimpleNamespace(mm_features=features)},
            model=SimpleNamespace(embed_multimodal=lambda **kw: embeds),
            encoder_cache={},
        )

        runner._execute_mm_encoder(
            SimpleNamespace(scheduled_encoder_inputs={"r0": [0, 1]})
        )

        assert published == ["h0", "h1"]
        assert runner.encoder_cache["h1"] is embeds[1]

    @pytest.mark.parametrize("num_scheduled_tokens", [{"r0": 3}, {}])
    def test_the_step_reports_finished_sends(self, monkeypatch, num_scheduled_tokens):
        monkeypatch.setattr(ec_state, "_EC_CONNECTOR_AGENT", _SendingECConnector("h0"))
        monkeypatch.setattr(mr, "step_is_prefill", lambda so, **kw: True)
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
        runner = _make_runner_stub(
            vllm_config=SimpleNamespace(is_mm_encoder_only=True),
            execute_model_state=None,
            use_async_scheduling=False,
            encoder_cache={},
            _update_states=lambda so: None,
            _execute_mm_encoder=lambda so: None,
        )
        scheduler_output = SimpleNamespace(
            total_num_scheduled_tokens=sum(num_scheduled_tokens.values()),
            num_scheduled_tokens=num_scheduled_tokens,
            ec_connector_metadata=ECConnectorMetadata(),
            finished_req_ids=set(),
        )

        output = runner.execute_model(scheduler_output)

        assert output.ec_connector_output.finished_sending == {"h0"}
        assert EMPTY_MODEL_RUNNER_OUTPUT.ec_connector_output is None

    def test_warm_up_builds_only_the_encoder(self, monkeypatch):
        cache = SimpleNamespace(config_signature=Mock(), load=Mock(), save=Mock())
        monkeypatch.setattr(mr, "mega_cache", cache)
        no_language_model = Mock(side_effect=AssertionError("no language model"))
        runner = _make_runner_stub(
            vllm_config=SimpleNamespace(is_mm_encoder_only=True),
            model_config=SimpleNamespace(model="encoder"),
            offload_context=nullcontext,
            run_model_graphs=no_language_model,
            _dummy_sampler_run=no_language_model,
            _warmup_sampler_decode_batches=no_language_model,
            _warmup_mm_encoder=Mock(),
        )

        runner.warmup_model()

        runner._warmup_mm_encoder.assert_called_once_with()
        cache.save.assert_called_once_with(
            "encoder", cache.config_signature.return_value
        )


class _ReceivingECConnector(ECConnectorBase):
    """A consumer-side EC connector whose load lands one encoder output."""

    def __init__(self, mm_hash: str, encoder_output: torch.Tensor):
        super().__init__(
            SimpleNamespace(
                ec_transfer_config=SimpleNamespace(
                    is_ec_producer=False, is_ec_consumer=True
                )
            ),
            ECConnectorRole.WORKER,
        )
        self.mm_hash = mm_hash
        self.encoder_output = encoder_output

    def start_load_caches(self, encoder_cache, **kwargs):
        encoder_cache[self.mm_hash] = self.encoder_output

    def get_finished(self, finished_req_ids):
        return None, {self.mm_hash}

    def save_caches(self, encoder_cache, mm_hash, **kwargs):
        raise AssertionError("a consumer saves nothing")

    def has_cache_item(self, identifier):
        raise AssertionError("scheduler-side only")

    def update_state_after_alloc(self, request, index):
        raise AssertionError("scheduler-side only")

    def build_connector_meta(self, scheduler_output):
        raise AssertionError("scheduler-side only")


class _SendingECConnector(ECConnectorBase):
    """A producer-side EC connector that reports one finished send."""

    def __init__(self, mm_hash: str):
        super().__init__(
            SimpleNamespace(
                ec_transfer_config=SimpleNamespace(
                    is_ec_producer=True, is_ec_consumer=False
                )
            ),
            ECConnectorRole.WORKER,
        )
        self.mm_hash = mm_hash

    def get_finished(self, finished_req_ids):
        return {self.mm_hash}, None

    def start_load_caches(self, encoder_cache, **kwargs):
        raise AssertionError("a producer loads nothing")

    def save_caches(self, encoder_cache, mm_hash, **kwargs):
        pass

    def has_cache_item(self, identifier):
        raise AssertionError("scheduler-side only")

    def update_state_after_alloc(self, request, index):
        raise AssertionError("scheduler-side only")

    def build_connector_meta(self, scheduler_output):
        raise AssertionError("scheduler-side only")


class TestEcConsumer:
    """An EC consumer receives encoder outputs through the connector instead of
    encoding them, and reports what it received back to the scheduler."""

    def test_received_encoder_outputs_reach_the_gather(self, monkeypatch):
        received = torch.ones(4, 2)
        monkeypatch.setattr(
            ec_state, "_EC_CONNECTOR_AGENT", _ReceivingECConnector("h0", received)
        )
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )
        runner = _make_runner_stub(
            supports_mm_inputs=True,
            _is_prefill_step=True,
            is_pooling_model=False,
            max_num_tokens=4,
            prefill_chunk_sizes=[4],
            input_ids=torch.zeros(4, dtype=torch.long),
            positions=torch.zeros(4, dtype=torch.long),
            input_stager=InputStager(torch.device("cpu")),
            model_config=SimpleNamespace(get_hidden_size=lambda: 2),
            encoder_cache={},
            _execute_mm_encoder=lambda so: None,
        )
        runner._gather_mm_embeddings = lambda so, n: (
            [(0, 0, runner.encoder_cache["h0"])],
            torch.ones(n, 1),
        )
        scheduler_output = SimpleNamespace(
            ec_connector_metadata=ECConnectorMetadata(), finished_req_ids=set()
        )

        _, model_kwargs, layout, ec_output = runner._preprocess(
            scheduler_output, 1, 1, 4, torch.tensor([3])
        )

        embeds, _ = runner.input_stager.stage_mm_embeds(
            model_kwargs["mm_embeds"], model_kwargs["mm_mask"], 2, layout
        )
        assert torch.equal(embeds, received.view(1, 4, 2))
        assert ec_output.finished_recving == {"h0"}

    def test_a_stage_that_samples_nothing_still_reports_its_loads(self):
        received = ECConnectorOutput(finished_recving={"h0"})
        runner = _make_runner_stub(
            execute_model_state=None,
            kv_connector_output=None,
            ec_connector_output=received,
        )

        output = runner.sample_tokens(None)

        assert output.ec_connector_output is received
        assert runner.ec_connector_output is None

    @pytest.mark.parametrize(
        ("first_rank", "reported"), [(True, {"h0"}), (False, None)]
    )
    def test_a_step_with_no_tokens_still_runs_the_connector(
        self, monkeypatch, first_rank, reported
    ):
        monkeypatch.setattr(
            ec_state,
            "_EC_CONNECTOR_AGENT",
            _ReceivingECConnector("h0", torch.ones(1, 2)),
        )
        monkeypatch.setattr(mr, "step_is_prefill", lambda so, **kw: False)
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=first_rank)
        )
        runner = _make_runner_stub(
            vllm_config=SimpleNamespace(is_mm_encoder_only=False),
            execute_model_state=None,
            use_async_scheduling=False,
            supports_mm_inputs=True,
            encoder_cache={},
            _update_states=lambda so: None,
        )
        scheduler_output = SimpleNamespace(
            total_num_scheduled_tokens=0,
            kv_cache_copy_ops=None,
            kv_cache_block_copies=None,
            ec_connector_metadata=ECConnectorMetadata(),
            finished_req_ids=set(),
        )

        output = runner.execute_model(scheduler_output)

        assert getattr(output.ec_connector_output, "finished_recving", None) == (
            reported
        )
        assert EMPTY_MODEL_RUNNER_OUTPUT.ec_connector_output is None

    def test_the_sampled_output_reports_the_steps_loads(self, monkeypatch):
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
        received = ECConnectorOutput(finished_recving={"h0"})
        runner = _make_runner_stub(
            execute_model_state=ExecuteModelState(
                SimpleNamespace(total_num_scheduled_tokens=1),
                None,
                None,
                None,
                None,
                None,
                None,
            ),
            kv_connector_output=None,
            ec_connector_output=received,
            speculative_config=None,
            use_async_scheduling=False,
            _sample=lambda *a: SamplerOutput(torch.tensor([[7]]), None),
            _bookkeeping_sync=lambda *a: (0, None, [], {}, [], {}, []),
            input_batch=SimpleNamespace(sampling_metadata=None),
        )

        output = runner.sample_tokens(None)

        assert output.ec_connector_output is received
        assert runner.ec_connector_output is None

    @pytest.mark.parametrize(
        ("ec_role", "compiled"),
        [(None, True), ("ec_consumer", False), ("ec_both", True)],
    )
    def test_the_encoder_is_compiled_only_where_it_runs(
        self, monkeypatch, ec_role, compiled
    ):
        compile_calls = []

        class _Model(torch.nn.Module):
            logits_processor = None

            def compile_mm_encoder(self, compile_fn):
                compile_calls.append(compile_fn)

        model = _Model()
        monkeypatch.setattr(
            mr,
            "get_model_loader",
            lambda load_config: SimpleNamespace(load_model=lambda **kw: model),
        )
        monkeypatch.setattr(mr, "build_process_group_dict", lambda: {})
        monkeypatch.setattr(mr, "compile", lambda fn, **kw: fn)
        ec_config = (
            None
            if ec_role is None
            else ECTransferConfig(ec_connector="RblnECNixlConnector", ec_role=ec_role)
        )
        runner = _make_runner_stub(
            load_config=None,
            vllm_config=SimpleNamespace(ec_transfer_config=ec_config),
            model_config=SimpleNamespace(model="m", uses_mrope=False),
            offload_context=nullcontext,
            _resolve_mm_support=lambda: True,
            drafter=None,
            use_aux_hidden_state_outputs=False,
            _make_weights_contiguous=lambda: None,
            compile_context=None,
            runtime_holder=None,
            rbln_config=SimpleNamespace(compile_dtype=None),
        )

        runner.load_model()

        assert bool(compile_calls) is compiled


@pytest.mark.parametrize(
    "buckets",
    [[1024, 2304, 12288], []],
    ids=["encoder", "no-local-encoder"],
)
def test_multimodal_warmup_keys_the_bundle_on_the_encoder_buckets(monkeypatch, buckets):
    from tests.vllm.vllm_config import make_vllm_config

    vllm_config = make_vllm_config()
    factors = {"mm_encoder_patch_buckets": [1024, 2304, 12288]} if buckets else {}
    expected = mr.mega_cache.config_signature(vllm_config, extra_hash_factors=factors)
    cache = SimpleNamespace(
        config_signature=mr.mega_cache.config_signature, load=Mock(), save=Mock()
    )
    monkeypatch.setattr(mr, "mega_cache", cache)
    monkeypatch.setattr(mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False))
    runner = _make_runner_stub(
        vllm_config=vllm_config,
        model_config=SimpleNamespace(model="m3"),
        model=SimpleNamespace(mm_encoder_patch_buckets=buckets),
        supports_mm_inputs=True,
        run_model_graphs=Mock(),
        offload_context=nullcontext,
        drafter=None,
        _warmup_mm_encoder=Mock(),
    )

    runner.warmup_model()

    cache.load.assert_called_once_with("m3", expected)
    cache.save.assert_called_once_with("m3", expected)
    runner._warmup_mm_encoder.assert_called_once_with()


def test_warmup_compiles_prefill_at_every_prefill_chunk_size():
    calls = []
    runner = _make_runner_stub(
        max_num_tokens=512,
        prefill_chunk_sizes=[128, 256],
        speculative_config=None,
        bucketing_manager=SimpleNamespace(decode_batch_buckets=[1]),
        specialized_moe_decode=False,
        _dummy_run=lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    runner.run_model_graphs()

    assert calls[:2] == [((1, 128, True), {}), ((1, 256, True), {})]


@pytest.mark.parametrize(("query_len", "padded"), [(100, 128), (128, 128), (129, 256)])
def test_a_prefill_pads_to_the_shortest_chunk_size_that_holds_it(
    monkeypatch, query_len, padded
):
    monkeypatch.setattr(mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    runner = _make_runner_stub(
        input_ids=torch.zeros(512, dtype=torch.int32),
        positions=torch.zeros(512, dtype=torch.int64),
        is_prefill=True,
        prefill_chunk_sizes=[128, 256],
        input_stager=Mock(),
        is_pooling_model=True,
        _init_model_kwargs=lambda: {},
    )

    _, _, layout, _ = runner._preprocess(
        Mock(),
        num_reqs=1,
        num_reqs_padded=1,
        num_input_tokens=query_len,
        logits_indices=None,
    )

    assert (layout.query_len, layout.query_len_padded) == (query_len, padded)


@pytest.mark.parametrize(
    ("strict_kv_producer", "sampled", "verifies"),
    [(True, [1], False), (False, [1, 2, 4], True)],
)
def test_a_producer_warms_the_sampler_at_one_request(
    monkeypatch, strict_kv_producer, sampled, verifies
):
    # A producer step carries one request and verifies no drafts; a width or
    # sampler warm-up skips is one serving would compile on first use.
    cache = SimpleNamespace(config_signature=Mock(), load=Mock(), save=Mock())
    monkeypatch.setattr(mr, "mega_cache", cache)
    monkeypatch.setattr(mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    runner = _make_runner_stub(
        is_strict_kv_producer=strict_kv_producer,
        vllm_config=SimpleNamespace(is_mm_encoder_only=False),
        model_config=SimpleNamespace(model="m"),
        is_pooling_model=False,
        run_model_graphs=Mock(),
        offload_context=nullcontext,
        bucketing_manager=SimpleNamespace(batch_buckets=[1, 2, 4]),
        drafter=None,
        _dummy_sampler_run=Mock(),
        _warmup_sampler_decode_batches=Mock(),
    )

    runner.warmup_model()

    assert [c.args[0] for c in runner._dummy_sampler_run.call_args_list] == sampled
    assert runner._warmup_sampler_decode_batches.called is verifies


def _sampler_warmup_runner(sampler, num_reqs):
    return _make_runner_stub(
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        model_config=SimpleNamespace(
            get_vocab_size=lambda: 32, head_dtype=torch.float32
        ),
        sampler=sampler,
        input_batch=SimpleNamespace(
            temperature=torch.ones(num_reqs),
            top_p=torch.ones(num_reqs),
            top_k=torch.ones(num_reqs, dtype=torch.int32),
            frequency_penalties=torch.zeros(num_reqs),
            presence_penalties=torch.zeros(num_reqs),
            repetition_penalties=torch.ones(num_reqs),
        ),
    )


def test_reference_sampler_skips_warmup():
    sampler = MagicMock(spec=mr.Sampler)

    _sampler_warmup_runner(sampler, 2)._dummy_sampler_run(2)

    sampler.assert_not_called()


@pytest.mark.parametrize("num_reqs", [1, 2])
def test_rbln_sampler_warms_up_every_config(num_reqs):
    from vllm_rbln.v1.sample import WARM_UP_CONFIGS

    sampler = MagicMock(spec=mr.RBLNSampler)

    _sampler_warmup_runner(sampler, num_reqs)._dummy_sampler_run(num_reqs)

    assert sampler.warm_up.call_count == len(WARM_UP_CONFIGS)
    for call in sampler.warm_up.call_args_list + sampler.call_args_list:
        assert call.kwargs["logits"].dtype == torch.float32


def test_rejection_sampler_warmup_asks_for_the_synthetic_variant():
    """Synthetic mode feeds the graph one more input and dynamo specializes on
    it, so a warm-up forced to `synthetic_mode=False` would compile a variant the
    real steps never ask for -- and the first of them would recompile."""
    rejection_sample = MagicMock()
    rates = torch.tensor([0.9, 0.8])
    runner = _make_runner_stub(
        rbln_config=RBLNConfig(use_custom_sampler=True),
        speculative_config=object(),
        num_spec_tokens=2,
        is_pooling_model=False,
        model_config=SimpleNamespace(
            get_vocab_size=lambda: 10, head_dtype=torch.bfloat16
        ),
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        bucketing_manager=SimpleNamespace(
            decode_batch_buckets=[2, 4], max_batch_size=4
        ),
        max_num_reqs=8,
        input_batch=SimpleNamespace(
            top_p=torch.ones(8), top_k=torch.ones(8, dtype=torch.int32)
        ),
        rejection_sampler=SimpleNamespace(
            impl=SimpleNamespace(rejection_sample=rejection_sample),
            synthetic_mode=True,
            synthetic_conditional_rates=rates,
            penalty_state=None,
        ),
    )

    runner._warmup_sampler_decode_batches()

    assert rejection_sample.call_args_list
    for call in rejection_sample.call_args_list:
        assert call.kwargs["synthetic_mode"] is True
        assert call.kwargs["synthetic_conditional_rates"] is rates


@pytest.mark.parametrize("head_dtype", [torch.bfloat16, torch.float32])
def test_rejection_sampler_warmup_uses_per_stage_batch_bound(head_dtype):
    rejection_sample = MagicMock()
    runner = _make_runner_stub(
        rbln_config=RBLNConfig(use_custom_sampler=True),
        speculative_config=object(),
        num_spec_tokens=2,
        is_pooling_model=False,
        model_config=SimpleNamespace(get_vocab_size=lambda: 10, head_dtype=head_dtype),
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        bucketing_manager=SimpleNamespace(
            decode_batch_buckets=[2, 4], max_batch_size=4
        ),
        max_num_reqs=8,
        input_batch=SimpleNamespace(
            top_p=torch.ones(8),
            top_k=torch.ones(8, dtype=torch.int32),
            temperature_cpu_tensor=torch.ones(8),
            top_p_cpu_tensor=torch.ones(8),
            top_k_cpu_tensor=torch.ones(8, dtype=torch.int32),
        ),
        rejection_sampler=SimpleNamespace(
            impl=SimpleNamespace(
                rejection_sample=rejection_sample,
                rejection_sample_windowed=MagicMock(),
            ),
            synthetic_mode=False,
            synthetic_conditional_rates=None,
            penalty_state=None,
        ),
    )

    runner._warmup_sampler_decode_batches()

    assert rejection_sample.call_args_list[0].args[7].all_random

    # One call per graph, all at the batch bound; a filtered random pattern
    # twice, once with buffer views and once with torch.cat metadata.
    buffers = {runner.input_batch.top_k.data_ptr(), runner.input_batch.top_p.data_ptr()}
    variants = []
    for call in rejection_sample.call_args_list:
        assert len(call.args[1]) == 4
        assert call.args[5].dtype == head_dtype
        if (bonus_logits := call.kwargs["bonus_logits"]) is not None:
            assert bonus_logits.dtype == head_dtype
        metadata = call.args[7]
        if not metadata.all_greedy:
            assert metadata.temperature is not None
            assert metadata.temperature.dtype == torch.float32
        filters = [t for t in (metadata.top_k, metadata.top_p) if t is not None]
        variants.append(
            (
                call.args[6] is None,
                call.kwargs["bonus_logits"] is None,
                metadata.all_greedy,
                metadata.top_k is None,
                metadata.top_p is None,
                bool(filters) and filters[0].data_ptr() in buffers,
            )
        )
    # (no bonus ids, no bonus logits, all_greedy, no top_k, no top_p, buffer view)
    assert sorted(variants) == sorted(
        [
            (False, True, True, True, True, False),  # bonus ids (logprobs)
            (True, False, True, True, True, False),  # all-greedy argmax in the graph
            (True, False, False, True, True, False),  # random, no filter
            (True, False, False, True, False, True),  # random, top_p, buffer view
            (True, False, False, True, False, False),  # random, top_p, torch.cat
            (True, False, False, False, True, True),  # random, top_k, buffer view
            (True, False, False, False, True, False),  # random, top_k, torch.cat
            (True, False, False, False, False, True),  # random, top_k+top_p, view
            (True, False, False, False, False, False),  # random, top_k+top_p, cat
        ]
    )


@pytest.mark.parametrize("step", ["greedy", "random"])
def test_rejection_sampler_warmup_compiles_the_window_graph_a_step_uses(
    monkeypatch, step
):
    """A step whose logits arrive in decode windows runs one graph; the warm-up
    must have compiled that variant, or the first such step compiles it."""
    from tests.vllm.v1.sample import test_rbln_rejection_sampler as t

    sampler, graph, args, batch, _ = t.window_step(
        monkeypatch, False, getattr(t, f"{step}_window_step")
    )
    monkeypatch.setattr(sampler.impl, "rejection_sample", MagicMock())
    num_reqs = len(args[0].num_draft_tokens)
    max_num_reqs = 8
    runner = _make_runner_stub(
        rbln_config=RBLNConfig(use_custom_sampler=True),
        speculative_config=object(),
        num_spec_tokens=t.NUM_SPEC_TOKENS,
        is_pooling_model=False,
        model_config=SimpleNamespace(
            get_vocab_size=lambda: t.VOCAB_SIZE, head_dtype=args[2].dtype
        ),
        device=t.DEVICE,
        bucketing_manager=SimpleNamespace(max_batch_size=num_reqs),
        input_batch=SimpleNamespace(
            num_reqs=0,
            top_p=torch.ones(max_num_reqs),
            top_k=torch.ones(max_num_reqs, dtype=torch.int32),
            temperature_cpu_tensor=torch.empty(max_num_reqs),
            top_p_cpu_tensor=torch.empty(max_num_reqs),
            top_k_cpu_tensor=torch.empty(max_num_reqs, dtype=torch.int32),
        ),
        rejection_sampler=sampler,
    )

    runner._warmup_sampler_decode_batches()
    warmed = len(graph.call_args_list)
    sampler(*args, input_batch=batch)

    def signature(call):
        return tuple(
            None if a is None else (tuple(a.shape), a.dtype) for a in call.args
        )

    assert len(graph.call_args_list) == warmed + 1
    assert signature(graph.call_args_list[-1]) in {
        signature(call) for call in graph.call_args_list[:warmed]
    }


class TestPredicates:
    def test_is_prefill_is_written_only_through_the_setter(self):
        # The is_prefill setter is the sole write path; the getter -- the
        # single source of truth -- returns it, so all PP ranks agree.
        r = _make_runner_stub()
        r.is_prefill = True
        assert r.is_prefill is True
        r.is_prefill = False
        assert r.is_prefill is False

    def test_is_intermediate_chunked_prefill(self):
        # is_prefill (the step phase) AND discard_request_mask[0].
        r = _make_runner_stub(
            _is_prefill_step=True,
            discard_request_mask=np.array([True]),
        )
        assert r.is_intermediate_chunked_prefill is True
        r.discard_request_mask = np.array([False])
        assert r.is_intermediate_chunked_prefill is False

    def test_use_wrapped_compute_logits_is_not_pooling(self):
        assert _make_runner_stub(is_pooling_model=False).use_wrapped_compute_logits
        assert not _make_runner_stub(is_pooling_model=True).use_wrapped_compute_logits


class TestExecuteModelState:
    def test_field_names(self):
        assert ExecuteModelState._fields == (
            "scheduler_output",
            "logits",
            "spec_decode_metadata",
            "spec_decode_common_attn_metadata",
            "hidden_states",
            "sample_hidden_states",
            "combined_hidden_states",
        )

    def test_is_named_tuple(self):
        s = ExecuteModelState(1, 2, 3, 4, 5, 6, 7)
        assert isinstance(s, tuple)
        assert tuple(s) == (1, 2, 3, 4, 5, 6, 7)


class TestGetNansInLogits:
    @staticmethod
    def _runner():
        return _make_runner_stub(
            input_batch=SimpleNamespace(
                req_ids=["a", "b"], req_id_to_index={"a": 0, "b": 1}
            )
        )

    def test_none_logits_returns_all_zero(self):
        assert self._runner()._get_nans_in_logits(None) == {"a": 0, "b": 0}

    def test_counts_nan_rows_per_request(self):
        logits = torch.zeros(2, 4)
        logits[1, 0] = float("nan")
        assert self._runner()._get_nans_in_logits(logits) == {"a": 0, "b": 1}


class TestSelectCanonicalKvLayersPerPool:
    @staticmethod
    def _full():
        # Only isinstance(spec, FullAttentionSpec) matters; skip the ctor.
        return object.__new__(FullAttentionSpec)

    @staticmethod
    def _group(layer_names, spec):
        return SimpleNamespace(layer_names=layer_names, kv_cache_spec=spec)

    def _runner(self, groups):
        r = _make_runner_stub()
        r._kv_cache_spec_attn_group_iterator = lambda: iter(groups)
        return r

    @staticmethod
    def _cfg(*tensors):
        # One tensor per group, each from byte 0 as upstream lays them out, so
        # the layers at one position across the tensors share a buffer.
        return SimpleNamespace(
            kv_cache_tensors=[
                KVCacheTensor(size=0, layers=list(t), layer_stride=1, block_stride=1)
                for t in tensors
            ]
        )

    def test_prefers_full_attention_layer(self):
        groups = [
            self._group(["sw0"], SimpleNamespace()),
            self._group(["full0"], self._full()),
        ]
        r = self._runner(groups)
        assert r._select_canonical_kv_layers_per_pool(
            self._cfg(["sw0"], ["full0"])
        ) == {"full0"}

    def test_falls_back_to_first_layer(self):
        # No full-attention layer in the pool -> layers[0].
        r = self._runner([self._group(["sw0", "sw1"], SimpleNamespace())])
        assert r._select_canonical_kv_layers_per_pool(self._cfg(["sw0"], ["sw1"])) == {
            "sw0"
        }

    def test_skips_a_pool_with_no_layers(self):
        r = self._runner([self._group(["full0"], self._full())])
        assert r._select_canonical_kv_layers_per_pool(self._cfg([])) == set()

    def test_one_canonical_layer_per_pool(self):
        # One tensor listing two layers is two buffers, not one pool.
        r = self._runner([self._group(["full0", "full1"], self._full())])
        assert r._select_canonical_kv_layers_per_pool(
            self._cfg(["full0", "full1"])
        ) == {"full0", "full1"}


class TestGetSupportedTasks:
    # Tests the runner_type dispatch; the underlying task-detection lives in
    # the (model-dependent) sub-methods, which are stubbed here.
    @staticmethod
    def _runner(runner_type):
        r = _make_runner_stub(model_config=SimpleNamespace(runner_type=runner_type))
        r.get_supported_generation_tasks = lambda: ["generate"]
        r.get_supported_pooling_tasks = lambda: ["encode"]
        return r

    def test_generate_routing(self):
        assert self._runner("generate").get_supported_tasks() == ("generate",)

    def test_pooling_routing(self):
        assert self._runner("pooling").get_supported_tasks() == ("encode",)

    def test_neither_runner_type_is_empty(self):
        # A runner_type matching neither branch (e.g. "draft") -> empty tuple.
        assert self._runner("draft").get_supported_tasks() == ()


class TestResolveBatchDescriptor:
    # data_parallel_size == 1 is the covered path (multi-DP needs RBLNDPMetadata
    # collectives). The phase is driven via _is_prefill_step (is_prefill), not
    # the runner's input_batch.
    @staticmethod
    def _runner(*, is_prefill, bucket=8):
        computed = 0 if is_prefill else 9
        return _make_runner_stub(
            _is_prefill_step=is_prefill,
            shape_config=ShapeConfig(
                decode_batch_buckets=(1, 2, 4, 8),
                find_bucket=lambda n: bucket,
                max_num_tokens=512,
                specialized_moe_decode=False,
            ),
            parallel_config=SimpleNamespace(data_parallel_size=1, data_parallel_rank=0),
            input_batch=SimpleNamespace(
                num_computed_tokens_cpu=np.array([computed]),
                num_tokens_no_spec=np.array([10]),
            ),
        )

    def test_decode_pads_to_bucket(self):
        runner = self._runner(is_prefill=False, bucket=8)
        batch_desc, route, _across = runner._determine_batch_execution_and_padding(
            3, 30
        )
        assert route is BatchRoute.LOCAL
        assert batch_desc.num_reqs_padded == 8
        assert batch_desc.query_len == 10  # 30 tokens over 3 requests

    def test_prefill_uses_unpadded(self):
        batch_desc, _route, _across = self._runner(
            is_prefill=True
        )._determine_batch_execution_and_padding(3, 30)
        assert batch_desc.num_reqs_padded == 3

    def test_single_dp_returns_no_token_padding(self):
        # Nothing to agree with, so the caller pads neither tokens nor the context.
        batch_desc, _route, across = self._runner(
            is_prefill=False
        )._determine_batch_execution_and_padding(3, 30)
        assert batch_desc.num_tokens_padded is None
        assert across is None


@pytest.mark.use_device
@pytest.mark.parametrize(("backend", "should_exit"), [("mp", True), ("uni", False)])
def test_async_output_inherits_runner_fail_fast_policy(
    make_model_runner, monkeypatch, capfd, backend, should_exit
):
    monkeypatch.setattr(mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    config = make_runner_config(distributed_executor_backend=backend)
    config.parallel_config.rank = 2
    # The CPU lane disables async scheduling at platform setup. Exercise the
    # deferred output path with CPU tensors after that setup has completed.
    config.scheduler_config.async_scheduling = True
    runner = make_model_runner(vllm_config=config)
    scheduler_output = schedule_new("a")
    runner._update_states(scheduler_output)
    hidden_states = torch.zeros(1, 1)
    runner.execute_model_state = ExecuteModelState(
        scheduler_output, hidden_states, None, None, hidden_states, hidden_states, None
    )
    monkeypatch.setattr(
        runner,
        "_sample",
        Mock(
            return_value=SamplerOutput(
                sampled_token_ids=torch.tensor([[7]], dtype=torch.int32),
                logprobs_tensors=None,
            )
        ),
    )
    monkeypatch.setattr(
        runner,
        "_bookkeeping_sync",
        Mock(return_value=(0, None, [], {}, ["a"], {"a": 0}, [])),
    )
    output = runner.sample_tokens(None)
    error = RuntimeError("runner output copy failed")
    monkeypatch.setattr(output, "get_sampled_token_ids_cpu", Mock(side_effect=error))
    monkeypatch.setenv("VLLM_RBLN_DISABLE_WORKER_FAIL_FAST", "0")
    exit_process = Mock(side_effect=SystemExit(70))
    monkeypatch.setattr(worker_utils.os, "_exit", exit_process)

    with pytest.raises(SystemExit if should_exit else RuntimeError) as excinfo:
        output.get_output()

    if should_exit:
        exit_process.assert_called_once_with(70)
        assert isinstance(excinfo.value, SystemExit)
        assert excinfo.value.code == 70
        (event,) = [
            json.loads(line)
            for line in capfd.readouterr().err.splitlines()
            if line.startswith('{"event":"rbln.worker.fatal"')
        ]
        assert event["where"] == "AsyncRBLNModelRunnerOutput.get_output"
        assert event["rank"] == 2
        assert event["dp_rank"] == config.parallel_config.data_parallel_rank
    else:
        exit_process.assert_not_called()
        assert excinfo.value is error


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


class TestDummyRunPadding:
    # _dummy_run under DP: the decode layout must carry the group-agreed bucket,
    # not this rank's own count. #894 was the layout keeping num_reqs while the
    # attention metadata already used num_reqs_padded.
    @staticmethod
    def _runner(
        monkeypatch,
        *,
        reqs_across_dp,
        tokens_across_dp=None,
        specialized=True,
        peers_idle=False,
    ):
        captured: dict = {}
        # One token per request unless a case needs the peers on a longer query.
        tokens = list(tokens_across_dp or reqs_across_dp)

        def fake_gather(
            num_tokens, num_reqs, dp_size, dp_rank, is_prefill, is_idle=False
        ):
            # This rank's flags are the ones it passed in -- a fake that hardcodes
            # them cannot tell whether the caller forwarded the phase or the idle
            # bit at all.
            return DPStatus(
                num_tokens=tuple(tokens),
                num_reqs=tuple(reqs_across_dp),
                is_prefill=(is_prefill,) + (False,) * (len(reqs_across_dp) - 1),
                is_idle=(is_idle,) + (peers_idle,) * (len(reqs_across_dp) - 1),
                num_tokens_across_dp=torch.tensor(tokens, dtype=torch.int32),
            )

        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )

        def forward_context(*a, **kw):
            captured["forward"] = kw
            return contextlib.nullcontext()

        monkeypatch.setattr(mr, "set_forward_context", forward_context)
        monkeypatch.setattr(
            mr, "build_kv_cache_forward_context_kwargs", lambda *a, **kw: {}
        )
        monkeypatch.setattr(dp_utils, "_synchronize_dp_ranks", fake_gather)

        def stage(**kwargs):
            captured["layout"] = kwargs["layout"]
            captured["positions"] = kwargs["positions"]
            return SimpleNamespace(as_kwargs=lambda: {})

        # Two buckets, so a padded count can differ from a raw one at all.
        bucketing = ExponentialBucketingManager(
            max_batch_size=2, min_batch_size=1, limit=2, step=2
        )
        runner = _make_runner_stub(
            bucketing_manager=bucketing,
            shape_config=ShapeConfig(
                decode_batch_buckets=bucketing.decode_batch_buckets,
                find_bucket=bucketing.find_decode_batch_bucket,
                max_num_tokens=128,
                specialized_moe_decode=specialized,
            ),
            parallel_config=SimpleNamespace(data_parallel_size=4, data_parallel_rank=0),
            input_batch=SimpleNamespace(
                num_tokens_no_spec=np.zeros(8, dtype=np.int32),
                num_computed_tokens_cpu=np.zeros(8, dtype=np.int32),
            ),
            max_num_tokens=128,
            prefill_chunk_sizes=[64],
            max_num_reqs=8,
            seq_lens_np=np.zeros(8, dtype=np.int32),
            query_start_loc_np=np.zeros(16, dtype=np.int32),
            arange_np=np.arange(128),
            input_ids=torch.zeros(128, dtype=torch.int32),
            positions=torch.zeros(128, dtype=torch.int32),
            # use_wrapped_compute_logits is a property over this.
            is_pooling_model=True,
            speculative_config=None,
            # Read by the batch decision to floor the MoE dispatch pad at the
            # spec width; __init__ always sets it.
            use_aux_hidden_state_outputs=False,
            # Gates the drafter's dummy run; __init__ always sets it.
            drafter=None,
            kv_cache_bases=None,
            vllm_config=None,
            input_stager=SimpleNamespace(stage=stage),
            model_executable=lambda **kwargs: None,
            _build_attention_metadata=lambda **kwargs: (
                captured.setdefault("attn", kwargs),
                None,
            ),
        )
        return runner, captured

    def test_decode_layout_takes_the_group_bucket(self, monkeypatch):
        runner, captured = self._runner(monkeypatch, reqs_across_dp=[2, 1, 1, 1])
        runner._dummy_run(1, 1, is_prefill=False)

        assert captured["layout"].num_reqs == 1
        assert captured["layout"].num_reqs_padded == 2
        # Both halves must agree; they disagreeing is the shape error.
        assert captured["attn"]["num_reqs_padded"] == 2

    def test_prefill_layout_keeps_the_raw_count(self, monkeypatch):
        runner, captured = self._runner(monkeypatch, reqs_across_dp=[2, 1, 1, 1])
        runner._dummy_run(1, 4, is_prefill=True)

        assert captured["layout"].num_reqs_padded == 1

    @pytest.mark.parametrize("is_prefill", [True, False])
    def test_an_mm_prefix_lm_warms_its_prefill_up_masked(self, monkeypatch, is_prefill):
        # The masked graph serving runs: text rows that each end at themselves,
        # one per row of the prefill width the step pads to.
        runner, captured = self._runner(monkeypatch, reqs_across_dp=[1, 1, 1, 1])
        runner.model_config = SimpleNamespace(is_mm_prefix_lm=True)
        runner.prefill_chunk_sizes = [8, 64]
        runner._dummy_run(1, 4, is_prefill=is_prefill)

        row_ends = captured["attn"]["mm_prefix_row_ends"]
        if is_prefill:
            assert torch.equal(row_ends, torch.arange(8))
        else:
            assert row_ends is None

    @pytest.mark.parametrize(("query_len", "padded"), [(1, 32), (32, 32), (33, 64)])
    def test_a_dummy_prefill_pads_to_the_width_warm_up_compiled(
        self, monkeypatch, query_len, padded
    ):
        # A serving dummy must use one of the prefill widths warm-up compiled.
        runner, captured = self._runner(monkeypatch, reqs_across_dp=[1, 1, 1, 1])
        runner.prefill_chunk_sizes = [32, 64]
        runner._dummy_run(1, padded, is_prefill=True)
        warmed = captured["layout"].shape
        assert warmed == (1, padded)

        runner, captured = self._runner(monkeypatch, reqs_across_dp=[1, 1, 1, 1])
        runner.prefill_chunk_sizes = [32, 64]
        monkeypatch.setattr(
            runner,
            "_determine_batch_execution_and_padding",
            lambda *a, **kw: _resolved_batch(
                num_reqs_padded=1, query_len=query_len, num_tokens_padded=128
            ),
        )
        runner._dummy_run(1, 1, is_prefill=True, warmup=False)
        assert captured["layout"].shape == warmed

        # A decode dummy still runs at the length it is given; only prefill pads.
        runner, captured = self._runner(monkeypatch, reqs_across_dp=[1, 1, 1, 1])
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)
        assert captured["layout"].shape != warmed

    def test_an_mrope_model_gets_positions_on_three_axes(self, monkeypatch):
        # The graph an M-RoPE model warms up takes [3, batch, seq] positions.
        runner, captured = self._runner(monkeypatch, reqs_across_dp=[1, 1, 1, 1])
        runner._dummy_run(1, 4, is_prefill=True)
        assert captured["positions"].shape == (1, 4)

        runner.mrope_positions = torch.zeros(3, 128, dtype=torch.int64)
        runner._dummy_run(1, 4, is_prefill=True)
        assert captured["positions"].shape == (3, 1, 4)

    def test_warmup_pin_is_the_token_dimension(self, monkeypatch):
        # Warm-up dictates the dimension it wants compiled -- the group agreement
        # would give a smaller one -- and nothing downstream recomputes it, so the
        # forward context (the only reader of the token dimension) gets the pin.
        runner, captured = self._runner(monkeypatch, reqs_across_dp=[2, 1, 1, 1])
        runner._dummy_run(1, 1, is_prefill=False, num_tokens_padded_override=64)

        assert captured["forward"]["num_padded_tokens"] == 64
        # The pin only dictates the token dimension; the batch stays this rank's.
        assert captured["layout"].num_reqs_padded == 1

    def test_serving_idle_step_is_excluded_from_the_agreement(self, monkeypatch):
        # warmup=False is the serving DP-idle step. This rank reports a minimal
        # (1 req, 1 token) so the peers do not block, but it must be marked idle:
        # counted as busy it disagrees with their query length, and the group falls
        # to the asymmetric graph where this rank stages its own length instead of
        # theirs. Every other case here is warm-up, where nothing is idle.
        runner, captured = self._runner(
            monkeypatch, reqs_across_dp=[1, 2, 2, 2], tokens_across_dp=[1, 8, 8, 8]
        )
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)

        # The busy ranks' shape: bucket for 2 requests, their query length 8/2.
        assert captured["layout"].num_reqs_padded == 2
        assert captured["layout"].query_len == 4

    @pytest.mark.parametrize("specialized", [True, False])
    def test_a_fully_drained_group_runs_nothing(self, monkeypatch, specialized):
        # Every rank read the same status, so they all stop: no peer is waiting on
        # this rank inside a forward, and the output of a step nobody asked for is
        # discarded anyway. The status says so whatever the MoE configuration is,
        # which a shape route could not -- the configurations answer differently.
        runner, captured = self._runner(
            monkeypatch,
            reqs_across_dp=[1, 1, 1, 1],
            peers_idle=True,
            specialized=specialized,
        )
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)

        assert captured == {}

    def test_without_specialised_decode_no_group_agreement(self, monkeypatch):
        runner, captured = self._runner(
            monkeypatch, reqs_across_dp=[2, 1, 1, 1], specialized=False
        )
        runner._dummy_run(1, 1, is_prefill=False)

        # Each rank keeps its own bucket, so a peer at bucket 2 disagrees.
        assert captured["layout"].num_reqs_padded == 1


def _drafter_stub(order):
    """An RBLNEagleProposer the dummy step will call, recording only that it ran.

    A real instance would need a model and a bucketing manager; what the
    ordering here turns on is just that the call happens, and isinstance()
    against the production class is what selects the branch.
    """
    drafter = object.__new__(RBLNEagleProposer)
    drafter.dummy_run = lambda *a, **kw: order.append("draft")
    return drafter


class TestDummyRunFlushesTheDeferredLoad:
    """The dummy step issues a KV read a step with no forward handed over.

    The forward submission returns without waiting for the device, so a read
    issued after it runs while this rank's graph runs and the busy ranks sit in
    their samplers. Reusing TestDummyRunPadding's stub: what changes here is only
    which calls are recorded.
    """

    @staticmethod
    def _runner_with_connector(monkeypatch, **kwargs):
        runner, captured = TestDummyRunPadding._runner(monkeypatch, **kwargs)
        order: list[str] = []
        runner.model_executable = lambda **kw: order.append("submit")
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: "CONNECTOR")
        monkeypatch.setattr(
            mr,
            "flush_deferred_loads",
            lambda connector: order.append(f"flush:{connector}"),
        )
        return runner, captured, order

    def test_flush_comes_after_the_submission(self, monkeypatch):
        # The whole point is that the read runs behind a submission already in
        # flight. Flushing first would delay the submission the MoE collective
        # waits on, so the order is the behaviour, not just the call.
        runner, _, order = self._runner_with_connector(
            monkeypatch, reqs_across_dp=[2, 1, 1, 1]
        )
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)

        assert order == ["submit", "flush:CONNECTOR"]

    def test_warmup_does_not_flush(self, monkeypatch):
        # Warm-up compiles shapes before serving; there is no connector metadata
        # to issue, and asking for the transfer group there is out of place.
        runner, _, order = self._runner_with_connector(
            monkeypatch, reqs_across_dp=[2, 1, 1, 1]
        )
        runner._dummy_run(1, 1, is_prefill=False)

        assert order == ["submit"]

    def test_the_flush_precedes_the_draft(self, monkeypatch):
        # The draft submits several times with each call depending on the last,
        # so it occupies the host rather than leaving it idle. Issuing the read
        # after it would land on a host already spent; the window is the one the
        # main submission opened.
        runner, _, order = self._runner_with_connector(
            monkeypatch, reqs_across_dp=[2, 1, 1, 1]
        )
        runner.drafter = _drafter_stub(order)
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)

        assert order == ["submit", "flush:CONNECTOR", "draft"]

    def test_a_drained_group_flushes_nothing(self, monkeypatch):
        # Every rank stops before the forward here, so this dummy has no
        # submission for the read to run behind either -- issuing it would be the
        # synchronous submission the deferral exists to avoid. The recovery flush
        # on the next execute_model picks it up instead.
        runner, captured, order = self._runner_with_connector(
            monkeypatch, reqs_across_dp=[1, 1, 1, 1], peers_idle=True
        )
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)

        assert captured == {}
        assert order == []


def _copy_groups(*groups):
    # One KV cache group per entry of layer names; the device tensor copy path reads
    # only a group's block_size and layer_names.
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_spec=SimpleNamespace(block_size=8), layer_names=list(names)
            )
            for names in groups
        ]
    )


class TestProcessKvCacheCopyOps:
    def test_head_inner_prefix(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        cache = torch.arange(3 * 2 * 8 * 16 * 2).reshape(3, 2, 8, 16, 2)
        expected = cache.clone()
        expected[2, :, :3] = cache[1, :, :3]
        runner = _make_runner_stub(
            kv_caches=[cache],
            kv_cache_names=["l0"],
            kv_cache_head_inner={"l0": 4},
            kv_cache_block_axes={"l0": 0},
            kv_cache_config=_copy_groups(["l0"]),
            _kernel_block_sizes=[8],
            model_config=SimpleNamespace(use_mla=False),
        )
        runner._process_kv_cache_copy_ops([KVCacheCopyOp(0, 1, 2, 3)])
        assert torch.equal(cache, expected)

    @pytest.mark.parametrize(
        "block_axis, shape",
        [(0, (4, 2, 1, 1, 8, 2)), (1, (2, 4, 1, 1, 8, 2))],
        ids=["blocks_first", "kv_first"],
    )
    def test_device_tensor_copy_non_mla(self, monkeypatch, block_axis, shape):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        # The rbln_custom_ops and rbln_triton_ops layouts, in that order.
        kv = torch.zeros(shape)
        kv.select(block_axis, 1).fill_(5.0)  # source = block 1
        r = _make_runner_stub(
            kv_caches=[kv],
            kv_cache_names=["l0"],
            kv_cache_block_axes={"l0": block_axis},
            kv_cache_config=_copy_groups(["l0"]),
            _kernel_block_sizes=[8],
            model_config=SimpleNamespace(use_mla=False),
            runtime_holder=[None],
        )
        r._process_kv_cache_copy_ops([KVCacheCopyOp(0, 1, 2, 3)])
        # First 3 token slots of dst block 2 now match src; the rest stay 0.
        # Both K and V move: taking the other axis would copy a K/V half.
        dst, src = kv.select(block_axis, 2), kv.select(block_axis, 1)
        assert torch.equal(dst[..., :3, :].cpu(), src[..., :3, :].cpu())
        assert (dst[..., :3, :] == 5.0).all()
        assert (dst[..., 3:, :] == 0.0).all()

    def test_a_window_group_copies_the_whole_manager_block(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        # Kernel blocks of 2, four to a manager block of 8: manager block 1 is
        # kernel blocks 4..7, and five tokens still take all four.
        kv = torch.zeros(16, 2, 1, 1, 2, 2)
        for kb in range(16):
            kv[kb] = float(kb)
        before = kv.clone()
        r = _make_runner_stub(
            kv_caches=[kv],
            kv_cache_names=["sw"],
            kv_cache_block_axes={"sw": 0},
            kv_cache_config=_copy_groups(["sw"]),
            _kernel_block_sizes=[2],
            model_config=SimpleNamespace(use_mla=False),
            runtime_holder=[None],
        )
        r._process_kv_cache_copy_ops([KVCacheCopyOp(0, 1, 2, 5)])
        assert torch.equal(kv[8:12], before[4:8])
        assert torch.equal(kv[:8], before[:8]) and torch.equal(kv[12:], before[12:])

    def test_a_layer_bound_in_another_shape_copies_the_whole_block(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        kv = torch.zeros(4, 2, 1, 1, 8, 2)
        kv[1] = 5.0
        r = _make_runner_stub(
            kv_caches=[kv],
            kv_cache_names=["full"],
            kv_cache_whole_block_copy={"full"},
            kv_cache_block_axes={"full": 0},
            kv_cache_config=_copy_groups(["full"]),
            _kernel_block_sizes=[8],
            model_config=SimpleNamespace(use_mla=False),
            runtime_holder=[None],
        )
        r._process_kv_cache_copy_ops([KVCacheCopyOp(0, 1, 2, 3)])
        # Three tokens hit, yet all eight rows of block 2 take block 1's.
        assert (kv[2] == 5.0).all()
        assert (kv[0] == 0.0).all() and (kv[3] == 0.0).all()

    def test_device_tensor_copy_mla(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        kv = torch.zeros(4, 8, 2)  # (num_blocks, block_tokens, dim)
        kv[1] = 7.0
        r = _make_runner_stub(
            kv_caches=[kv],
            kv_cache_names=["l0"],
            kv_cache_block_axes={"l0": 0},
            kv_cache_config=_copy_groups(["l0"]),
            _kernel_block_sizes=[8],
            model_config=SimpleNamespace(use_mla=True),
            runtime_holder=[None],
        )
        r._process_kv_cache_copy_ops([KVCacheCopyOp(0, 1, 2, 3)])
        assert (kv[2, :3, :] == 7.0).all()
        assert (kv[2, 3:, :] == 0.0).all()

    def test_device_tensor_copy_mla_indexer_scale(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        latent = torch.zeros(4, 8, 768, dtype=torch.uint8)
        indexer = torch.zeros(4, 8, 128, dtype=torch.float8_e4m3fn)
        scale = torch.zeros(4, 8, dtype=torch.bfloat16)
        caches = [latent, indexer, scale]
        for i, cache in enumerate(caches):
            shape = (8,) + (1,) * (cache.ndim - 2)
            cache[1].copy_(torch.arange(8).view(shape) + i + 1)
        r = _make_runner_stub(
            kv_caches=caches,
            kv_cache_names=["latent", "indexer", "scale"],
            kv_cache_block_axes={"latent": 0, "indexer": 0, "scale": 0},
            kv_cache_config=_copy_groups(["latent", "indexer", "scale"]),
            _kernel_block_sizes=[8],
            model_config=SimpleNamespace(use_mla=True),
            runtime_holder=[None],
        )
        r._process_kv_cache_copy_ops([KVCacheCopyOp(0, 1, 2, 3)])
        for cache in caches:
            assert torch.equal(cache[2, :3].float(), cache[1, :3].float())
            assert torch.count_nonzero(cache[2, 3:].float()) == 0

    def test_only_the_op_group_is_copied(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        # Two groups sharing a buffer keep their blocks apart by block id, so a
        # copy for one group must not touch the other group's layer.
        kv = torch.zeros(2, 4, 2, 1, 1, 8, 2)
        kv[0, 1] = 5.0
        kv[1, 1] = 6.0
        r = _make_runner_stub(
            kv_caches=[kv[0], kv[1]],
            kv_cache_names=["a", "b"],
            kv_cache_block_axes={"a": 0, "b": 0},
            kv_cache_config=_copy_groups(["a"], ["b"]),
            _kernel_block_sizes=[8, 8],
            model_config=SimpleNamespace(use_mla=False),
            runtime_holder=[None],
        )
        r._process_kv_cache_copy_ops([KVCacheCopyOp(1, 1, 2, 8)])
        assert (kv[0, 2] == 0.0).all()
        assert (kv[1, 2] == 6.0).all()

    def test_runtime_copy_when_compiled_non_device_tensor(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", False)
        calls = []
        runtime = SimpleNamespace(
            _copy_kv_cache=lambda src, dst, nt: calls.append((src, dst, nt))
        )
        r = _make_runner_stub(
            kv_caches=[],
            kv_cache_names=[],
            kv_cache_block_axes={},
            model_config=SimpleNamespace(use_mla=False),
            runtime_holder=[runtime],
            rbln_config=RBLNConfig(),
        )
        r._process_kv_cache_copy_ops([KVCacheCopyOp(0, 5, 6, 4)])
        assert calls == [(5, 6, 4)]

    def test_a_block_copy_moves_the_whole_page_of_every_cache(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        latent = torch.zeros(4, 8, 2)
        state = torch.zeros(3, 4, 5)  # blocks on axis 1
        latent[1] = 7.0
        state[:, 1] = 3.0
        r = _make_runner_stub(
            kv_caches=[latent, state],
            kv_cache_names=["latent", "state"],
            kv_cache_block_axes={"latent": 0, "state": 1},
            model_config=SimpleNamespace(use_mla=True),
        )
        r._copy_kv_cache_blocks([KVCacheBlockCopy(src_block_id=1, dst_block_id=2)])
        assert (latent[2] == 7.0).all()
        assert (state[:, 2] == 3.0).all()
        assert torch.count_nonzero(latent[[0, 3]]) == 0
        assert torch.count_nonzero(state[:, [0, 3]]) == 0


def _empty_cached():
    return SimpleNamespace(
        resumed_req_ids=set(),
        req_ids=[],
        num_computed_tokens=[],
        new_block_ids=[],
        num_output_tokens=[],
        new_token_ids=[],
    )


def _new_req(req_id, *, prompt_logprobs=None):
    return SimpleNamespace(
        req_id=req_id,
        prompt_token_ids=[1, 2, 3],
        prompt_embeds=None,
        mm_features=None,
        sampling_params=SamplingParams(
            temperature=1.0, prompt_logprobs=prompt_logprobs
        ),
        pooling_params=None,
        block_ids=([0, 1],),
        num_computed_tokens=0,
        lora_request=None,
    )


def _sched(*, new=(), finished=(), scheduled=None, cached=None, spec=None):
    return SimpleNamespace(
        finished_req_ids=list(finished),
        free_encoder_mm_hashes=[],
        num_scheduled_tokens=scheduled if scheduled is not None else {},
        scheduled_new_reqs=list(new),
        scheduled_cached_reqs=cached or _empty_cached(),
        scheduled_spec_decode_tokens=spec or {},
    )


class TestUpdateStates:
    # Request-state bookkeeping on a real InputBatch; scheduler_output is
    # duck-typed since every access is an attribute or index read.
    @staticmethod
    def _runner(monkeypatch, *, input_batch, requests=None):
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        return _make_runner_stub(
            input_batch=input_batch,
            requests=requests if requests is not None else {},
            num_prompt_logprobs={},
            prompt_token_arrays={},
            num_accepted_tokens_by_req={},
            state_pos_by_req={},
            _evicted_rows={},
            use_async_scheduling=False,
            _draft_token_ids_by_req={},
            is_pooling_model=False,
            sort_batch_by_length=False,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[]),
            rbln_config=RBLNConfig(),
            sampler=None,
        )

    def test_a_row_evicted_by_a_prefill_step_is_re_added_from_its_stash(
        self, monkeypatch
    ):
        # r0 decoded two tokens, then sat out a prefill-only step (evicted), then
        # is re-added: the row must come back exactly, the batch must hold the
        # request's own output list (logits processors append to it), and no
        # stash may be left behind.
        ib = _input_batch(1)
        state = _cached_state("r0", num_computed=3)
        state.output_token_ids = [7, 8]
        ib.token_ids_cpu[0, 3:5] = [7, 8]
        ib.num_tokens_no_spec[0] = 5
        r = self._runner(monkeypatch, input_batch=ib, requests={"r0": state})
        r._stash_evicted_row("r0")
        assert r._evicted_rows["r0"].tolist() == [7, 8]
        ib.remove_request("r0")
        ib.condense()
        ib.token_ids_cpu[0, :] = -1

        index = r._add_request_to_batch(state)

        assert ib.token_ids_cpu[index, :5].tolist() == [0, 1, 2, 7, 8]
        assert ib.req_output_token_ids[index] is state.output_token_ids
        assert state.output_token_ids == [7, 8]
        assert isinstance(state.prompt_token_ids, list)
        added = ib.batch_update_builder.added[-1]
        assert added[2] is state.prompt_token_ids
        assert added[3] is state.output_token_ids
        assert r._evicted_rows == {}

    def test_a_stash_that_no_longer_matches_the_request_is_ignored(
        self, monkeypatch
    ):
        ib = _input_batch(1)
        state = _cached_state("r0", num_computed=3)
        state.output_token_ids = [7]
        ib.token_ids_cpu[0, 3] = 7
        r = self._runner(monkeypatch, input_batch=ib, requests={"r0": state})
        r._stash_evicted_row("r0")
        ib.remove_request("r0")
        ib.condense()
        state.output_token_ids.append(9)  # the request moved on; stash is stale

        index = r._add_request_to_batch(state)

        assert ib.token_ids_cpu[index, :5].tolist() == [0, 1, 2, 7, 9]
        assert r._evicted_rows == {}

    def test_new_request_added(self, monkeypatch):
        r = self._runner(monkeypatch, input_batch=_input_batch(0))
        r._update_states(_sched(new=[_new_req("n0")], scheduled={"n0": 3}))
        assert "n0" in r.requests
        assert "n0" in r.input_batch.req_id_to_index

    def test_new_request_prompt_logprobs_recorded(self, monkeypatch):
        r = self._runner(monkeypatch, input_batch=_input_batch(0))
        r._update_states(
            _sched(new=[_new_req("n0", prompt_logprobs=5)], scheduled={"n0": 3})
        )
        assert r.num_prompt_logprobs["n0"] == 5

    def test_finished_request_removed(self, monkeypatch):
        r = self._runner(
            monkeypatch,
            input_batch=_input_batch(1),
            requests={"r0": _cached_state("r0")},
        )
        r._update_states(_sched(finished=["r0"]))
        assert "r0" not in r.input_batch.req_id_to_index
        assert "r0" not in r.requests

    def test_finished_request_forgets_fused_penalty_state(self, monkeypatch):
        # Only finishing drops it: a prefill step leaves decoding requests out.
        sampler = object.__new__(mr.RBLNSampler)
        sampler.forget_requests = MagicMock()
        r = self._runner(
            monkeypatch,
            input_batch=_input_batch(1),
            requests={"r0": _cached_state("r0")},
        )
        r.sampler = sampler
        r._update_states(_sched(finished=["r0"]))
        sampler.forget_requests.assert_called_once_with(["r0"])

    def test_streaming_turn_forgets_fused_sampling_state(self, monkeypatch):
        # A new turn reuses the id with a new prompt and params.
        sampler = object.__new__(mr.RBLNSampler)
        sampler.forget_requests = MagicMock()
        r = self._runner(
            monkeypatch,
            input_batch=_input_batch(1),
            requests={"r0": _cached_state("r0")},
        )
        r.sampler = sampler
        new_data = SimpleNamespace(
            prompt_token_ids=[1, 2, 3],
            mm_features=[],
            prompt_embeds=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
            block_ids=([0],),
            num_computed_tokens=0,
        )
        r._update_streaming_request("r0", new_data)
        sampler.forget_requests.assert_called_once_with(["r0"])

    def test_unscheduled_request_removed(self, monkeypatch):
        # r0 is cached but not scheduled (and not resumed) -> dropped.
        r = self._runner(monkeypatch, input_batch=_input_batch(1))
        r._update_states(_sched(scheduled={}))
        assert "r0" not in r.input_batch.req_id_to_index

    def test_resumed_request_readded(self, monkeypatch):
        # A preempted request: present in requests, absent from the batch, and
        # flagged resumed -> re-admitted to the persistent batch.
        state = _cached_state("p0", num_computed=3)
        r = self._runner(
            monkeypatch, input_batch=_input_batch(0), requests={"p0": state}
        )
        cached = SimpleNamespace(
            resumed_req_ids={"p0"},
            req_ids=["p0"],
            num_computed_tokens=[5],
            new_block_ids=[([0, 1],)],
            num_output_tokens=[0],
            new_token_ids=[[]],
        )
        r._update_states(_sched(scheduled={"p0": 1}, cached=cached))
        assert "p0" in r.input_batch.req_id_to_index

    def test_cached_request_num_computed_tokens_updated(self, monkeypatch):
        r = self._runner(
            monkeypatch,
            input_batch=_input_batch(1),
            requests={"r0": _cached_state("r0")},
        )
        cached = SimpleNamespace(
            resumed_req_ids=set(),
            req_ids=["r0"],
            num_computed_tokens=[7],
            new_block_ids=[None],
            num_output_tokens=[0],
            new_token_ids=[[]],
        )
        r._update_states(_sched(scheduled={"r0": 1}, cached=cached))
        idx = r.input_batch.req_id_to_index["r0"]
        assert r.input_batch.num_computed_tokens_cpu[idx] == 7


class TestCalcSpecDecodeMetadata:
    # Pure index math; input_ids just needs to be indexable by logits_indices.
    @staticmethod
    def _runner():
        return _make_runner_stub(
            arange_np=np.arange(512),
            input_ids=torch.arange(512),
            device=torch.device("cpu"),
        )

    def test_logits_indices_layout(self):
        # The worked example from the source docstring.
        md = self._runner()._calc_spec_decode_metadata(
            np.array([3, 0, 2, 0, 1]), np.array([4, 104, 107, 207, 209])
        )
        logits = [0, 1, 2, 3, 103, 104, 105, 106, 206, 207, 208]
        assert md.logits_indices.tolist() == logits
        assert md.target_logits_indices.tolist() == [0, 1, 2, 5, 6, 9]
        assert md.bonus_logits_indices.tolist() == [3, 4, 7, 8, 10]
        assert md.cu_num_draft_tokens.tolist() == [3, 3, 5, 5, 6]

    def test_composed_indices_select_the_rows_the_gather_would_have(self):
        md = self._runner()._calc_spec_decode_metadata(
            np.array([3, 0, 2, 0, 1]), np.array([4, 104, 107, 207, 209])
        )
        composed = _compose_sampler_indices(md, md.logits_indices)
        assert composed.target_logits_indices.tolist() == [0, 1, 2, 104, 105, 207]
        assert composed.bonus_logits_indices.tolist() == [3, 103, 106, 206, 208]
        assert torch.equal(composed.logits_indices, md.logits_indices)
        logits = torch.arange(512).unsqueeze(1).float()
        gathered = logits[md.logits_indices]
        assert torch.equal(
            logits[composed.target_logits_indices], gathered[md.target_logits_indices]
        )
        assert torch.equal(
            logits[composed.bonus_logits_indices], gathered[md.bonus_logits_indices]
        )
        assert md.cu_num_sampled_tokens.tolist() == [4, 5, 8, 9, 11]
        # With input_ids = arange, draft_token_ids == the docstring's
        # draft_token_indices (extracted at target_logits_indices + 1).
        assert md.draft_token_ids.tolist() == [1, 2, 3, 105, 106, 208]

    def test_no_draft_tokens(self):
        # Decode-only: one sampled (bonus) token per request, no draft targets.
        md = self._runner()._calc_spec_decode_metadata(
            np.array([0, 0]), np.array([1, 2])
        )
        assert md.logits_indices.tolist() == [0, 1]
        assert md.target_logits_indices.tolist() == []
        assert md.bonus_logits_indices.tolist() == [0, 1]


class TestSortBatchByLength:
    @pytest.mark.parametrize("is_cr13", [True, False])
    def test_resolved_from_device(self, monkeypatch, make_model_runner, is_cr13):
        monkeypatch.setattr(current_platform, "is_cr13", lambda: is_cr13)
        runner = make_model_runner(init_kv_cache=False)
        assert runner.sort_batch_by_length is is_cr13


class TestMayReorderBatch:
    # Stable descending sort by num_tokens_no_spec, applied in place. Uses a real
    # InputBatch; scheduler_output is unused by the sort path, so None is passed.
    # sort_batch_by_length is what __init__ resolves from the device.
    @staticmethod
    def _runner(ib, *, sort=True, groups=1):
        return _make_runner_stub(
            input_batch=ib,
            sort_batch_by_length=sort,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[object()] * groups),
        )

    @staticmethod
    def _batch(tokens):
        ib = _input_batch(len(tokens))
        ib.num_tokens_no_spec[: len(tokens)] = tokens
        return ib

    def test_noop_when_sort_disabled(self):
        r = self._runner(self._batch([1, 3, 2, 4]), sort=False)
        r._may_reorder_batch(None)
        assert r.input_batch.req_ids == ["r0", "r1", "r2", "r3"]

    def test_noop_when_no_kv_cache_groups(self):
        r = self._runner(self._batch([1, 3, 2, 4]), groups=0)
        r._may_reorder_batch(None)
        assert r.input_batch.req_ids == ["r0", "r1", "r2", "r3"]

    def test_already_sorted_skips(self):
        r = self._runner(self._batch([4, 3, 2, 1]))
        r._may_reorder_batch(None)
        assert r.input_batch.req_ids == ["r0", "r1", "r2", "r3"]
        assert r.input_batch.batch_update_builder.moved == []

    def test_sorts_descending_by_num_tokens(self):
        r = self._runner(self._batch([1, 3, 2, 4]))
        r._may_reorder_batch(None)
        assert r.input_batch.req_ids == ["r3", "r1", "r2", "r0"]
        assert r.input_batch.num_tokens_no_spec[:4].tolist() == [4, 3, 2, 1]

    def test_emits_swap_records_for_non_pooling(self):
        r = self._runner(self._batch([1, 3, 2, 4]))
        assert not r.input_batch.is_pooling_model
        r._may_reorder_batch(None)
        # Non-pooling models replay pairwise swaps into the logits-proc builder.
        assert r.input_batch.batch_update_builder.moved != []


class TestDummyRunDecodeWindowPadding:
    pytestmark = pytest.mark.use_device

    NUM_REQS = 2
    NUM_SPEC = 3

    @pytest.mark.parametrize(
        "fixed_window,warmup,expected_tokens",
        [
            (True, True, 1 + NUM_SPEC),
            (False, True, 1),
            (True, False, 1),
        ],
    )
    def test_only_a_warm_up_with_a_fixed_window_pads(
        self, make_model_runner, monkeypatch, fixed_window, warmup, expected_tokens
    ):
        runner = make_model_runner()
        monkeypatch.setattr(runner, "num_spec_tokens", self.NUM_SPEC)
        monkeypatch.setattr(type(runner), "uses_fixed_decode_window", fixed_window)
        seen: list = []

        def record(num_reqs, num_tokens, is_idle, **kw):
            seen.append(num_tokens)
            return None, None, None

        monkeypatch.setattr(runner, "_determine_batch_execution_and_padding", record)

        runner._dummy_run(self.NUM_REQS, 1, False, warmup=warmup)

        assert seen == [self.NUM_REQS * expected_tokens]


class TestUsesFixedDecodeWindow:
    @pytest.mark.parametrize(
        "method, expected",
        [
            ("eagle", True),
            ("eagle3", True),
            ("mtp", True),
            ("ngram", False),
            ("suffix", False),
            ("medusa", False),
            ("dflash", False),
        ],
    )
    def test_only_a_model_based_drafter_fixes_the_window(self, method, expected):
        runner = _make_runner_stub(speculative_config=make_speculative_config(method))
        assert runner.uses_fixed_decode_window is expected

    def test_no_speculative_config_has_no_window(self):
        runner = _make_runner_stub(speculative_config=None)
        assert runner.uses_fixed_decode_window is False


class TestAllocateKvCacheTensors:
    # Device selection: self.device if device-tensor, else "meta". The
    # mapping/validation logic is exercised on CPU.
    LAYER_STRIDE = 32

    @classmethod
    def _cfg(cls):
        # Every tensor reports the whole pool, layer `l` sits at
        # `offset + l * layer_stride`, and cache groups overlay from byte 0.
        stride = cls.LAYER_STRIDE
        return SimpleNamespace(
            kv_cache_tensors=[
                SimpleNamespace(
                    size=2 * stride,
                    layers=["l0", "l1"],
                    layer_stride=stride,
                    block_stride=8,
                    offset=0,
                ),
                SimpleNamespace(
                    size=2 * stride,
                    layers=["l2"],
                    layer_stride=stride,
                    block_stride=8,
                    offset=0,
                ),
            ],
            kv_cache_groups=[
                SimpleNamespace(layer_names=["l0", "l1"]),
                SimpleNamespace(layer_names=["l2"]),
            ],
        )

    def _runner(self):
        return _make_runner_stub(
            device=torch.device("cpu"), runner_only_attn_layers=set()
        )

    def test_meta_without_device_tensor(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", False)
        raw = self._runner()._allocate_kv_cache_tensors(self._cfg())
        assert set(raw) == {"l0", "l1", "l2"}
        assert raw["l0"].device.type == "meta"

    def test_each_layer_gets_one_layers_worth(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", False)
        raw = self._runner()._allocate_kv_cache_tensors(self._cfg())
        assert all(t.numel() == self.LAYER_STRIDE for t in raw.values())

    def test_groups_share_the_buffer_at_a_layer_position(self, monkeypatch):
        # A block costs the widest group, not the sum of them. l0 and l2 are
        # the first layer of their group, so they overlay.
        # meta tensors all report data_ptr()==0, so compare identity.
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", False)
        raw = self._runner()._allocate_kv_cache_tensors(self._cfg())
        assert id(raw["l0"].untyped_storage()) == id(raw["l2"].untyped_storage())

    def test_layer_positions_do_not_share(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", False)
        raw = self._runner()._allocate_kv_cache_tensors(self._cfg())
        assert id(raw["l0"].untyped_storage()) != id(raw["l1"].untyped_storage())

    def test_every_layer_starts_at_byte_zero(self, monkeypatch):
        # The compiler refuses a graph input that carries a storage offset.
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", False)
        raw = self._runner()._allocate_kv_cache_tensors(self._cfg())
        assert all(t.storage_offset() == 0 for t in raw.values())

    def test_self_device_with_device_tensor(self, monkeypatch):
        monkeypatch.setattr(platform, "USE_DEVICE_TENSOR", True)
        raw = self._runner()._allocate_kv_cache_tensors(self._cfg())
        assert raw["l0"].device.type == "cpu"  # self.device is cpu here


class TestRepairStagedInputIds:
    @staticmethod
    def _runner(
        *,
        prev_index,
        prev_tokens,
        is_prefill=False,
        req_ids=None,
        invalid_req_indices=(),
        history_required=False,
    ):
        from tests.vllm.v1.worker.test_async_output import _async_output

        req_ids = list(prev_index) if req_ids is None else req_ids
        states = {}
        for req_id in dict.fromkeys([*prev_index, *req_ids]):
            state = _cached_state(req_id)
            if history_required:
                state.sampling_params.repetition_penalty = 1.2
            if req_id in prev_index:
                state.output_token_ids.append(-1)
            states[req_id] = state
        batch = _input_batch()
        for req_id in req_ids:
            batch.add_request(states[req_id])
        batch.refresh_metadata()
        previous = None
        if prev_tokens is not None:
            previous = _async_output(
                torch.tensor(prev_tokens, dtype=torch.int32).unsqueeze(1),
                req_ids=list(prev_index),
                placeholder_pos={
                    r: 3 for r in prev_index if prev_index[r] not in invalid_req_indices
                },
                invalid_req_indices=invalid_req_indices,
            )
        return _make_runner_stub(
            is_prefill=is_prefill,
            _prev_async_output=previous,
            input_batch=batch,
            requests=states,
        )

    @staticmethod
    def _staged(num_rows):
        return SimpleNamespace(
            input_ids=torch.full((num_rows, 1), -1, dtype=torch.int32)
        )

    def test_repairs_every_row_when_the_batch_is_unchanged(self):
        r = self._runner(prev_index={"a": 0, "b": 1}, prev_tokens=[10, 11])
        staged = self._staged(2)
        r._repair_staged_input_ids(staged, ["a", "b"])
        assert staged.input_ids[:, 0].tolist() == [10, 11]
        assert r.requests["a"].output_token_ids == [10]
        assert r.requests["b"].output_token_ids == [11]
        assert r.input_batch.token_ids_cpu[:2, 3].tolist() == [10, 11]
        assert r._prev_async_output is None

    def test_reuses_the_output_snapshot_without_get_output(self):
        r = self._runner(prev_index={"r0": 0}, prev_tokens=[42])
        previous = r._prev_async_output
        r.input_batch.prev_sampled_token_ids = torch.tensor([[99]], dtype=torch.int32)
        r.input_batch.prev_req_id_to_index = {"r0": 0}
        staged = self._staged(1)

        r._repair_staged_input_ids(staged, ["r0"])

        assert staged.input_ids.tolist() == [[42]]
        assert r.requests["r0"].output_token_ids == [42]
        assert r.input_batch.token_ids_cpu[0, 3] == 42
        output = previous.get_output()
        output.sampled_token_ids[0].clear()
        assert r.requests["r0"].output_token_ids == [42]

    def test_follows_the_request_when_rows_are_reordered(self):
        r = self._runner(
            prev_index={"a": 0, "b": 1}, prev_tokens=[10, 11], req_ids=["b", "a"]
        )
        staged = self._staged(2)
        r._repair_staged_input_ids(staged, ["b", "a"])
        assert staged.input_ids[:, 0].tolist() == [11, 10]
        assert r.input_batch.token_ids_cpu[:2, 3].tolist() == [11, 10]

    def test_does_not_shift_rows_up_when_a_request_is_skipped(self):
        r = self._runner(
            prev_index={"a": 0, "b": 1, "c": 2},
            prev_tokens=[10, 11, 12],
            req_ids=["new", "b", "c"],
        )
        staged = self._staged(3)
        r._repair_staged_input_ids(staged, ["new", "b", "c"])
        assert staged.input_ids[:, 0].tolist() == [-1, 11, 12]
        assert r.requests["a"].output_token_ids == [10]

    def test_leaves_a_request_absent_from_the_previous_batch(self):
        r = self._runner(prev_index={"a": 0}, prev_tokens=[10], req_ids=["a", "new"])
        staged = self._staged(2)
        r._repair_staged_input_ids(staged, ["a", "new"])
        assert staged.input_ids[:, 0].tolist() == [10, -1]
        assert r.requests["new"].output_token_ids == []

    def test_repairs_history_when_no_request_carries_over(self):
        r = self._runner(prev_index={"gone": 0}, prev_tokens=[10], req_ids=["new"])
        staged = self._staged(1)
        r._repair_staged_input_ids(staged, ["new"])
        assert staged.input_ids[:, 0].tolist() == [-1]
        assert r.requests["gone"].output_token_ids == [10]

    def test_repairs_history_without_changing_prefill_inputs(self):
        r = self._runner(prev_index={"a": 0}, prev_tokens=[10], is_prefill=True)
        staged = self._staged(1)
        r._repair_staged_input_ids(staged, ["a"])
        assert staged.input_ids[:, 0].tolist() == [-1]
        assert r.requests["a"].output_token_ids == [10]

    def test_does_nothing_before_the_first_sampled_token_exists(self):
        r = self._runner(prev_index={"a": 0}, prev_tokens=None)
        staged = self._staged(1)
        r._repair_staged_input_ids(staged, ["a"])
        assert staged.input_ids[:, 0].tolist() == [-1]

    def test_leaves_a_rolled_back_token_unchanged(self):
        r = self._runner(prev_index={"a": 0}, prev_tokens=[10])
        r.requests["a"].output_token_ids.clear()
        staged = self._staged(1)
        r._repair_staged_input_ids(staged, ["a"])
        assert staged.input_ids.tolist() == [[-1]]
        assert r.requests["a"].output_token_ids == []
        assert r.input_batch.token_ids_cpu[0, 3] == -1

    def test_leaves_a_finished_request_unchanged(self):
        r = self._runner(prev_index={"a": 0}, prev_tokens=[10])
        r.requests.clear()
        staged = self._staged(1)
        r._repair_staged_input_ids(staged, ["a"])
        assert staged.input_ids.tolist() == [[-1]]

    def test_discards_invalid_sample_rows(self):
        r = self._runner(
            prev_index={"a": 0, "b": 1}, prev_tokens=[10, 11], invalid_req_indices=[0]
        )
        staged = self._staged(2)
        r._repair_staged_input_ids(staged, ["a", "b"])
        assert staged.input_ids.tolist() == [[-1], [11]]
        assert r.requests["a"].output_token_ids == [-1]
        assert r.requests["b"].output_token_ids == [11]

    def test_repairs_the_history_read_by_logits_processors(self):
        r = self._runner(prev_index={"a": 0}, prev_tokens=[42], history_required=True)
        metadata = r.input_batch.sampling_metadata
        assert metadata.output_token_ids == [[-1]]
        r._repair_staged_input_ids(self._staged(1), ["a"])
        assert metadata.output_token_ids == [[42]]

    @pytest.mark.use_device
    @pytest.mark.parametrize("batch_size", [1, 4])
    @pytest.mark.parametrize("consume_output", [False, True])
    def test_device_feedback_shares_one_d2h(
        self, monkeypatch, batch_size, consume_output
    ):
        import weakref
        from concurrent.futures import ThreadPoolExecutor

        from tests.vllm.v1.worker.test_async_output import _async_output
        from vllm_rbln.v1.sample.rbln_sampler import compile_sampler, rbln_greedy_sample

        req_ids = [f"r{i}" for i in range(batch_size)]
        expected = [7 + i for i in range(batch_size)]
        logits = torch.zeros(batch_size, 201088, dtype=torch.float32)
        logits[torch.arange(batch_size), expected] = 20
        greedy = compile_sampler(rbln_greedy_sample, None)
        source = greedy(logits.to("rbln")).unsqueeze(-1)
        r = self._runner(
            prev_index={req_id: i for i, req_id in enumerate(req_ids)},
            prev_tokens=expected,
        )
        copies = []
        original_copy = torch.Tensor.copy_

        def copy(dst, src, *args, **kwargs):
            if dst.is_cpu and src.device.type == "rbln":
                copies.append((dst, src))
            return original_copy(dst, src, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "copy_", copy)
        previous = _async_output(source)
        r._prev_async_output = previous
        output_ref = previous if consume_output else None
        previous_ref = weakref.ref(previous)
        del previous
        assert previous_ref() is not None

        staged = self._staged(batch_size)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = (
                pool.submit(output_ref.get_output) if output_ref is not None else None
            )
            r._repair_staged_input_ids(staged, req_ids)
            if future is not None:
                assert future.result(timeout=30).sampled_token_ids == [
                    [t] for t in expected
                ]
        assert staged.input_ids[:, 0].tolist() == expected
        assert r.input_batch.token_ids_cpu[:batch_size, 3].tolist() == expected
        if output_ref is None:
            assert previous_ref() is None
        assert len(copies) == 1


class TestMixinConformance:
    def test_inherits_kv_connector_mixin(self):
        assert issubclass(RBLNModelRunner, KVConnectorModelRunnerMixin)

    def test_expected_public_methods_exist(self):
        for name in (
            "execute_model",
            "sample_tokens",
            "get_kv_cache_spec",
            "load_model",
        ):
            assert callable(getattr(RBLNModelRunner, name, None)), name


class TestDummyRunDraftParticipation:
    # On a serving DP-idle step (warmup=False) the rank still runs the draft dummy,
    # so a draft whose forward joins a DP all-gather keeps this rank in it -- on the
    # length the step decided, which is what the group's dimension was sized for.
    NUM_SPEC = 2

    @classmethod
    def _runner(cls, monkeypatch, *, has_drafter):
        # has_drafter=False simulates a non-last PP rank: the drafter is None
        # there, and the draft leg has to skip cleanly.
        attrs = dict(
            max_num_tokens=64,
            prefill_chunk_sizes=[64],
            max_num_reqs=8,
            speculative_config=make_speculative_config("eagle"),
            num_spec_tokens=cls.NUM_SPEC,
            query_start_loc_np=np.zeros(16, dtype=np.int32),
            input_ids=torch.zeros(64, dtype=torch.int32),
            positions=torch.zeros(64, dtype=torch.int64),
            input_batch=SimpleNamespace(num_tokens_no_spec=np.zeros(8, dtype=np.int32)),
            seq_lens_np=np.zeros(8, dtype=np.int32),
            model_config=SimpleNamespace(dtype=torch.float16, is_mm_prefix_lm=False),
            device=torch.device("cpu"),
            vllm_config=SimpleNamespace(),
            kv_cache_bases=None,
            input_stager=SimpleNamespace(
                stage=lambda **k: SimpleNamespace(as_kwargs=lambda: {})
            ),
            model_executable=lambda **k: None,
        )
        drafter = MagicMock(spec=RBLNEagleProposer) if has_drafter else None
        attrs["drafter"] = drafter
        runner = _make_runner_stub(**attrs)
        # use_wrapped_compute_logits is a property (no setter); override on the
        # class. is_prefill=False here so it only needs to not raise.
        monkeypatch.setattr(RBLNModelRunner, "use_wrapped_compute_logits", False)
        # Stub the model body so _dummy_run reaches the drafter leg with no NPU.
        # The decided shape: bucket 2 at this step's own query length (nothing here
        # is idle-adopted), so 8 padded tokens.
        # The idle case decides query length 1 -- what a rank beside a prefilling
        # peer gets, its own -- which is not the speculative length, so a draft run
        # on anything but the decision is visible here.
        monkeypatch.setattr(
            runner,
            "_determine_batch_execution_and_padding",
            lambda nr, nt, idle, pinned_num_tokens_padded=None: _resolved_batch(
                num_reqs_padded=2, query_len=nt // nr, num_tokens_padded=8
            ),
        )
        monkeypatch.setattr(
            runner,
            "_get_cumsum_and_arange",
            lambda x: (np.cumsum(x, dtype=np.int32), None),
        )
        monkeypatch.setattr(
            runner, "_build_attention_metadata", lambda **k: (object(), None)
        )
        monkeypatch.setattr(mr, "set_forward_context", lambda *a, **k: nullcontext())
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )
        monkeypatch.setattr(mr, "build_kv_cache_forward_context_kwargs", lambda b: {})
        return runner, drafter

    def test_idle_backbone_runs_the_window_the_draft_the_decided_length(
        self, monkeypatch
    ):
        runner, drafter = self._runner(monkeypatch, has_drafter=True)
        staged: list = []

        def record(**kwargs):
            staged.append(kwargs["layout"].query_len)
            return SimpleNamespace(as_kwargs=lambda: {})

        monkeypatch.setattr(runner.input_stager, "stage", record)

        runner._dummy_run(1, 1, is_prefill=False, warmup=False)

        assert staged == [1 + self.NUM_SPEC]
        drafter.dummy_run.assert_called_once_with(1, 1, False)

    def test_a_single_token_draft_runs_the_window_on_an_idle_step(self, monkeypatch):
        runner, drafter = self._runner(monkeypatch, has_drafter=True)
        monkeypatch.setattr(runner, "num_spec_tokens", 1)

        runner._dummy_run(1, 1, is_prefill=False, warmup=False)

        drafter.dummy_run.assert_called_once_with(1, 2, False)

    def test_idle_draft_runs_the_decided_length(self, monkeypatch):
        # Beside a prefilling peer the step decides this rank's own single token,
        # and the group's token dimension is sized for that. Running the draft at
        # the speculative length instead would stage past it.
        runner, drafter = self._runner(monkeypatch, has_drafter=True)
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)
        drafter.dummy_run.assert_called_once_with(1, 1, False)

    def test_an_idle_producer_runs_its_draft_as_a_prefill(self, monkeypatch):
        # A producer's idle rank runs the prefill graph beside prefilling peers,
        # so its draft has to report the same phase to the DP decision.
        runner, drafter = self._runner(monkeypatch, has_drafter=True)
        runner._dummy_run(1, 1, is_prefill=True, warmup=False)
        drafter.dummy_run.assert_called_once_with(1, 1, True)

    @pytest.mark.parametrize("requested", [1, 1 + NUM_SPEC])
    def test_warmup_compiles_the_draft_at_the_window_length(
        self, monkeypatch, requested
    ):
        # The window is the only decode length this config compiles, so a warm-up
        # dummy asking for a shorter decode query reaches the draft padded out to
        # it rather than at a length nothing compiled.
        runner, drafter = self._runner(monkeypatch, has_drafter=True)
        runner._dummy_run(2, requested, is_prefill=False, warmup=True)
        # warmup path keeps the num_padded_tokens kwarg (draft's own pad target).
        drafter.dummy_run.assert_called_once_with(
            2, 1 + self.NUM_SPEC, False, num_padded_tokens=None
        )

    def test_no_drafter_skips_cleanly(self, monkeypatch):
        # A non-last PP rank reaches here with self.drafter None, and the draft leg
        # has to skip rather than treat it as a proposer.
        runner, drafter = self._runner(monkeypatch, has_drafter=False)
        assert drafter is None
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)  # must not raise


class TestDummyRunPPIntermediateTensors:
    # A non-first PP rank builds empty intermediate tensors for the dummy step at
    # the group-bucket batch (num_reqs_padded), since the stager passes them
    # through unpadded -- num_reqs would undersize them when a peer forced the
    # bucket up.
    HIDDEN = 4

    def _runner(self, monkeypatch, *, num_reqs_padded, query_len):
        captured: dict = {}

        def make_empty(batch_size, dtype, device):
            return {"h": torch.zeros(batch_size, self.HIDDEN, dtype=dtype)}

        def stage(**kwargs):
            captured["intermediate_tensors"] = kwargs["intermediate_tensors"]
            captured["layout"] = kwargs["layout"]
            return SimpleNamespace(as_kwargs=lambda: {})

        runner = _make_runner_stub(
            model=SimpleNamespace(make_empty_intermediate_tensors=make_empty),
            model_config=SimpleNamespace(dtype=torch.float16, is_mm_prefix_lm=False),
            device=torch.device("cpu"),
            max_num_tokens=64,
            prefill_chunk_sizes=[32],
            max_num_reqs=8,
            speculative_config=None,
            # Gates the drafter leg; __init__ always sets it.
            drafter=None,
            query_start_loc_np=np.zeros(16, dtype=np.int32),
            input_ids=torch.zeros(64, dtype=torch.int32),
            positions=torch.zeros(64, dtype=torch.int64),
            input_batch=SimpleNamespace(num_tokens_no_spec=np.zeros(8, dtype=np.int32)),
            seq_lens_np=np.zeros(8, dtype=np.int32),
            kv_cache_bases=None,
            vllm_config=SimpleNamespace(),
            input_stager=SimpleNamespace(stage=stage),
            model_executable=lambda **k: None,
            intermediate_tensors_dict={},
        )
        monkeypatch.setattr(RBLNModelRunner, "use_wrapped_compute_logits", False)
        monkeypatch.setattr(
            runner,
            "_determine_batch_execution_and_padding",
            lambda nr, nt, idle, pinned_num_tokens_padded=None: _resolved_batch(
                num_reqs_padded=num_reqs_padded,
                query_len=query_len,
                num_tokens_padded=num_reqs_padded * query_len,
            ),
        )
        monkeypatch.setattr(
            runner,
            "_get_cumsum_and_arange",
            lambda x: (np.cumsum(x, dtype=np.int32), None),
        )
        monkeypatch.setattr(
            runner, "_build_attention_metadata", lambda **k: (object(), None)
        )
        monkeypatch.setattr(mr, "set_forward_context", lambda *a, **k: nullcontext())
        # Non-first PP rank -> the else branch builds intermediate tensors.
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=False)
        )
        monkeypatch.setattr(mr, "build_kv_cache_forward_context_kwargs", lambda b: {})
        return runner, captured

    def test_idle_intermediate_tensors_use_group_bucket(self, monkeypatch):
        # DP-idle (warmup=False): this rank stages num_reqs=1 but a peer forced
        # bucket 8, so the empty intermediate tensors must be (8, qlen, hidden) --
        # num_reqs_padded, not num_reqs=1 -- to match the compiled PP graph.
        runner, captured = self._runner(monkeypatch, num_reqs_padded=8, query_len=1)
        runner._dummy_run(1, 1, is_prefill=False, warmup=False)
        assert captured["intermediate_tensors"]["h"].shape == (8, 1, self.HIDDEN)
        assert captured["layout"].num_reqs == 1
        assert captured["layout"].num_reqs_padded == 8

    def test_prefill_intermediate_tensors_match_the_staged_width(self, monkeypatch):
        # The stager pads a prefill's rows to prefill_chunk_size but passes
        # intermediate tensors through, so the sender built them at that width.
        # Sizing them from the unpadded length instead splits the two apart.
        runner, captured = self._runner(monkeypatch, num_reqs_padded=1, query_len=1)
        runner._dummy_run(1, 1, is_prefill=True, warmup=False)
        _, width = captured["layout"].shape
        assert width == runner.prefill_chunk_sizes[-1]
        assert captured["intermediate_tensors"]["h"].shape == (1, width, self.HIDDEN)


class TestExecuteModelRecoversADeferredLoad:
    """A read the dummy step never issued goes out on the next execute_model.

    The scheduler lists a request in `reqs_to_recv` once and clears the list
    while building the metadata, so a read nobody issues strands its request:
    the consumer waits on KV that no producer was ever asked for. The rounds
    where no dummy step runs -- a drained group, a sleeping executor, a round
    the engine loop skipped -- are covered here rather than by matching the
    conditions that decide whether a dummy step runs at all.
    """

    @staticmethod
    def _runner(monkeypatch):
        order: list[str] = []
        monkeypatch.setattr(mr, "step_is_prefill", lambda so, **kw: False)
        connector = SimpleNamespace(
            handle_preemptions=lambda meta: order.append(f"preemptions:{meta}")
        )
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: connector)
        monkeypatch.setattr(
            mr,
            "flush_deferred_loads",
            lambda c: order.append("flush" if c is connector else "flush:WRONG"),
        )

        def no_forward(scheduler_output, vllm_config):
            order.append("no_forward")
            return "OUTPUT"

        runner = _make_runner_stub(
            execute_model_state=None,
            use_async_scheduling=False,
            _update_states=lambda so: order.append("update_states"),
            kv_connector_no_forward=no_forward,
            vllm_config=SimpleNamespace(is_mm_encoder_only=False),
        )
        return runner, order

    @staticmethod
    def _scheduler_output():
        return SimpleNamespace(
            total_num_scheduled_tokens=0,
            kv_connector_metadata="META",
            kv_cache_copy_ops=None,
            kv_cache_block_copies=None,
        )

    def test_the_held_read_is_issued_before_the_connector_step(self, monkeypatch):
        # Issued on entry, so the request is no longer waiting on a read nobody
        # asked for by the time this step's connector work runs.
        runner, order = self._runner(monkeypatch)

        out = runner.execute_model(self._scheduler_output())

        assert out == "OUTPUT"
        assert order == [
            "preemptions:META",
            "flush",
            "update_states",
            "no_forward",
        ]

    def test_no_transfer_group_asks_no_connector(self, monkeypatch):
        # Without a connector there is nothing to recover, and reaching for the
        # transfer group would raise.
        runner, order = self._runner(monkeypatch)
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)

        assert (
            runner.execute_model(self._scheduler_output())
            is mr.EMPTY_MODEL_RUNNER_OUTPUT
        )
        assert order == ["update_states"]


class TestExecuteModelFlushesAfterTheSubmission:
    """A real step issues its read after the forward submission, not before.

    Upstream calls `start_load_kv` before the submission; the connector holds the
    read instead, and `execute_model` issues it once the submission is in flight.
    Under expert parallelism every peer's collective waits on that submission, so
    the order is the behaviour here, not just the call.
    """

    @staticmethod
    def _runner(monkeypatch):
        order: list[str] = []
        connector = SimpleNamespace(handle_preemptions=lambda meta: None)
        monkeypatch.setattr(mr, "step_is_prefill", lambda so, **kw: False)
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(mr, "get_kv_transfer_group", lambda: connector)
        monkeypatch.setattr(mr, "flush_deferred_loads", lambda c: order.append("flush"))
        monkeypatch.setattr(mr, "set_forward_context", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(
            mr, "build_kv_cache_forward_context_kwargs", lambda *a, **kw: {}
        )
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        monkeypatch.setattr(
            RBLNModelRunner,
            "maybe_get_kv_connector_output",
            staticmethod(lambda *a, **kw: nullcontext("KV_OUT")),
        )

        def executable(**kwargs):
            order.append("submit")
            return ("HIDDEN", "LOGITS", None)

        runner = _make_runner_stub(
            execute_model_state=None,
            use_async_scheduling=False,
            _update_states=lambda so: None,
            _prepare_inputs=lambda so, counts: (
                "LOGITS_IDX",
                None,
                torch.ones(1, dtype=torch.int32),
                1,
            ),
            _determine_batch_execution_and_padding=lambda *a, **kw: _resolved_batch(
                num_reqs_padded=1, query_len=1, num_tokens_padded=1
            ),
            _build_attention_metadata=lambda **kw: ("ATTN", None),
            attn_groups=[],
            _preprocess=lambda *a, **kw: (
                SimpleNamespace(as_kwargs=lambda: {}),
                {},
                mr.InputLayout(1, 1, 1, 1),
                None,
            ),
            input_stager=SimpleNamespace(
                stage=lambda **kw: SimpleNamespace(as_kwargs=lambda: {})
            ),
            _bookkeeping_and_output=lambda *a, **kw: "OUTPUT",
            input_batch=SimpleNamespace(num_reqs=1, req_ids=["r0"]),
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
            speculative_config=None,
            is_pooling_model=False,
            vllm_config=SimpleNamespace(is_mm_encoder_only=False),
            model_executable=executable,
            num_prompt_logprobs=None,
            kv_cache_bases=None,
            decode_back_pad=torch.zeros(1, dtype=torch.int32),
        )
        return runner, order

    def test_the_flush_follows_the_submission(self, monkeypatch):
        runner, order = self._runner(monkeypatch)
        scheduler_output = SimpleNamespace(
            total_num_scheduled_tokens=1,
            num_scheduled_tokens={"r0": 1},
            kv_connector_metadata="META",
            kv_cache_copy_ops=None,
            kv_cache_block_copies=None,
        )

        runner.execute_model(scheduler_output)

        # The entry flush recovers a stale hold, then this step's read goes out
        # only after its own submission.
        assert order == ["flush", "submit", "flush"]


class TestExecuteModelMmPrefixRowEnds:
    """Every prefill of an mm prefix LM hands the builders step-local row ends,
    padded to the step's chunk length: a text or padding row ends at itself, an
    mm row at its range's last position."""

    @staticmethod
    def _row_ends_seen(
        monkeypatch,
        *,
        computed,
        scheduled,
        mm_features,
        chunk_sizes=(128, 256),
        is_mm_prefix_lm=True,
    ):
        monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
        monkeypatch.setattr(mr, "set_forward_context", lambda *a, **kw: nullcontext())
        monkeypatch.setattr(
            mr, "build_kv_cache_forward_context_kwargs", lambda *a, **kw: {}
        )
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        monkeypatch.setattr(
            RBLNModelRunner,
            "maybe_get_kv_connector_output",
            staticmethod(lambda *a, **kw: nullcontext(None)),
        )
        seen = []
        runner = _make_runner_stub(
            execute_model_state=None,
            use_async_scheduling=False,
            _update_states=lambda so: None,
            _prepare_inputs=lambda so, counts: (
                "LOGITS_IDX",
                None,
                torch.tensor([scheduled], dtype=torch.int32),
                scheduled,
            ),
            _determine_batch_execution_and_padding=lambda *a, **kw: _resolved_batch(
                num_reqs_padded=1, query_len=scheduled, num_tokens_padded=None
            ),
            _preprocess=lambda *a, **kw: (
                SimpleNamespace(as_kwargs=lambda: {}),
                {},
                None,
                None,
            ),
            input_stager=Mock(
                stage=Mock(return_value=SimpleNamespace(as_kwargs=lambda: {}))
            ),
            attn_groups=[],
            _bookkeeping_and_output=lambda *a, **kw: "OUTPUT",
            input_batch=SimpleNamespace(
                num_reqs=1,
                req_ids=["r0"],
                num_computed_tokens_cpu=np.array([computed], dtype=np.int32),
            ),
            requests={"r0": SimpleNamespace(mm_features=mm_features)},
            model_config=SimpleNamespace(is_mm_prefix_lm=is_mm_prefix_lm),
            prefill_chunk_sizes=list(chunk_sizes),
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
            speculative_config=None,
            is_pooling_model=False,
            vllm_config=SimpleNamespace(is_mm_encoder_only=False),
            model_executable=lambda **kw: ("HIDDEN", "LOGITS", None),
            num_prompt_logprobs=None,
            kv_cache_bases=None,
            decode_back_pad=torch.zeros(1, dtype=torch.int32),
        )

        def build_attention_metadata(**kwargs):
            seen.append(kwargs["mm_prefix_row_ends"])
            return "ATTN", None

        runner._build_attention_metadata = build_attention_metadata
        runner.execute_model(
            SimpleNamespace(
                total_num_scheduled_tokens=scheduled,
                num_scheduled_tokens={"r0": scheduled},
                scheduled_spec_decode_tokens={},
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["r0"], num_computed_tokens=[computed]
                ),
                kv_cache_copy_ops=None,
                kv_cache_block_copies=None,
            )
        )
        return seen[0]

    @staticmethod
    def _image(offset, num_embeds):
        # <boi>, the soft tokens, <eoi>
        is_embed = [False] + [True] * num_embeds + [False]
        return SimpleNamespace(
            modality="image",
            mm_position=PlaceholderRange(
                offset=offset, length=len(is_embed), is_embed=torch.tensor(is_embed)
            ),
        )

    def test_each_video_frame_ends_at_its_own_range(self, monkeypatch):
        # Two frames, soft tokens at 4..7 and 11..14, in one 20-token step.
        is_embed = ([False, False] + [True] * 4 + [False]) * 2
        video = SimpleNamespace(
            modality="video",
            mm_position=PlaceholderRange(
                offset=2, length=len(is_embed), is_embed=torch.tensor(is_embed)
            ),
        )
        seen = self._row_ends_seen(
            monkeypatch, computed=0, scheduled=20, mm_features=[video]
        )
        expected = torch.arange(128)
        expected[4:8] = 7
        expected[11:15] = 14
        assert torch.equal(seen, expected)

    def test_the_row_ends_take_the_staged_chunk_length(self, monkeypatch):
        # _preprocess pads a 100-token prefill to 256 here, and so must these.
        seen = self._row_ends_seen(
            monkeypatch,
            computed=0,
            scheduled=100,
            mm_features=[self._image(4, 10)],
            chunk_sizes=(64, 256),
        )
        assert seen.numel() == 256

    def test_the_rest_of_a_range_a_prefix_cache_hit_resumed(self, monkeypatch):
        # Soft tokens at 5..14; a hit ended at 9, so rows 0..5 end at 14.
        seen = self._row_ends_seen(
            monkeypatch, computed=9, scheduled=8, mm_features=[self._image(4, 10)]
        )
        assert seen[:8].tolist() == [5] * 6 + [6, 7]

    def test_a_text_chunk_reads_causally(self, monkeypatch):
        seen = self._row_ends_seen(
            monkeypatch, computed=0, scheduled=5, mm_features=[self._image(4, 10)]
        )
        assert torch.equal(seen, torch.arange(128))

    def test_any_other_model_gets_none(self, monkeypatch):
        seen = self._row_ends_seen(
            monkeypatch,
            computed=0,
            scheduled=20,
            mm_features=[self._image(4, 10)],
            is_mm_prefix_lm=False,
        )
        assert seen is None


@pytest.mark.use_device
@pytest.mark.parametrize(
    ("kv_role", "decodes"), [("kv_producer", False), ("kv_both", True)]
)
def test_a_runner_built_for_a_producer_has_no_decode_graph(
    make_model_runner, kv_role, decodes
):
    # The role is read once, when the runner is built.
    from vllm.config import KVTransferConfig

    runner = make_model_runner(
        kv_transfer_config=KVTransferConfig(
            kv_connector="RblnNixlConnector", kv_role=kv_role
        ),
        init_kv_cache=False,
    )
    assert bool(runner.decode_graph_shapes()) is decodes


class TestDecodeGraphShapes:
    # The list warm-up iterates and the KV-cache estimate counts, so what it
    # must hold is that it matches the dummies run_model_graphs issues.
    @staticmethod
    def _runner(*, buckets, specialized, num_spec=None, fixed_window=False):
        spec = None
        if num_spec is not None:
            spec = SimpleNamespace(num_speculative_tokens=num_spec)
        return SimpleNamespace(
            speculative_config=spec,
            uses_fixed_decode_window=fixed_window,
            bucketing_manager=SimpleNamespace(decode_batch_buckets=buckets),
            specialized_moe_decode=specialized,
            max_num_tokens=512,
            prefill_chunk_sizes=[128, 256],
            is_strict_kv_producer=False,
        )

    def _dummies(self, runner):
        calls = []
        runner._dummy_run = lambda *a, **kw: calls.append((a, kw))
        runner.decode_graph_shapes = lambda: mr.RBLNModelRunner.decode_graph_shapes(
            runner
        )
        mr.RBLNModelRunner.run_model_graphs(runner)
        return calls

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"buckets": [1, 2, 4], "specialized": False},
            {"buckets": [1, 2, 4], "specialized": True},
            {"buckets": [1, 2, 4], "specialized": True, "num_spec": 3},
            {
                "buckets": [1, 2, 4],
                "specialized": True,
                "num_spec": 3,
                "fixed_window": True,
            },
        ],
    )
    def test_one_dummy_per_shape_plus_the_prefill(self, kwargs):
        runner = self._runner(**kwargs)
        shapes = mr.RBLNModelRunner.decode_graph_shapes(runner)
        calls = self._dummies(runner)
        assert len(calls) == len(shapes) + 2
        assert [args for args, _ in calls[:2]] == [(1, 128, True), (1, 256, True)]
        for (num_reqs, query_len, override), (args, kw) in zip(shapes, calls[2:]):
            assert args == (num_reqs, query_len, False)
            assert kw == {"num_tokens_padded_override": override}

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"buckets": [1, 2, 4], "specialized": True},
                [(1, 1, None), (2, 1, None), (4, 1, None), (4, 1, 512)],
            ),
            (
                {"buckets": [1, 4], "specialized": True, "num_spec": 3},
                [(1, 1, None), (1, 4, None), (4, 1, None), (4, 4, None)]
                # The last is the top bucket, one token, padded to what a
                # drafting peer would stage.
                + [(4, 1, 512), (4, 4, 512), (4, 1, 16)],
            ),
            (
                {
                    "buckets": [1, 4],
                    "specialized": False,
                    "num_spec": 3,
                    "fixed_window": True,
                },
                [(1, 4, None), (4, 4, None)],
            ),
        ],
    )
    def test_the_decode_set_a_decoding_role_compiles(self, kwargs, expected):
        # Matching the dummies against this list cannot catch a shape the list
        # itself drops.
        runner = self._runner(**kwargs)
        assert mr.RBLNModelRunner.decode_graph_shapes(runner) == expected

    def test_a_strict_producer_compiles_no_decode_graph(self):
        # Every step a producer runs is a prefill step, so the decode set it
        # warms is empty -- which is what the assertion below reads.
        runner = self._runner(buckets=[1, 2, 4], specialized=True, num_spec=3)
        runner.is_strict_kv_producer = True
        assert mr.RBLNModelRunner.decode_graph_shapes(runner) == []
        calls = self._dummies(runner)
        assert [args for args, _ in calls] == [(1, 128, True), (1, 256, True)]


@pytest.mark.parametrize(
    "module",
    ["vllm_rbln.v1.worker.rbln_model_runner", "vllm_rbln.v1.worker.rbln_worker"],
)
def test_worker_module_imports_before_patches(module):
    # The runner is imported outside the platform plugin too (out-of-tree
    # workers subclass it), so it must not depend on `vllm_rbln.patches`,
    # whose `metrics` module imports the runner back.
    out = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert out.returncode == 0, out.stderr[-2000:]
