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

import contextlib
import json
import tempfile
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from vllm.config import (
    CacheConfig,
    ECTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.layers.pooler.special import IdentityPooler
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.platforms import current_platform
from vllm.pooling_params import PoolingParams
from vllm.v1.core.sched.output import CachedRequestData
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ECConnectorOutput
from vllm.v1.sample.metadata import SamplingMetadata

import vllm_rbln.v1.worker.optimum_model_runner as runner_module
from vllm_rbln.model_executor.models.optimum import load_model
from vllm_rbln.model_executor.models.optimum.model_base import (
    RBLNOptimumModelBase,
    RBLNOptimumMultimodalMixin,
)
from vllm_rbln.model_executor.models.optimum.qwen3_vl import (
    RBLNOptimumQwen3_5ForConditionalGeneration,
)
from vllm_rbln.v1.core.optimum_scheduler import RBLNSchedulerOutput
from vllm_rbln.v1.worker.optimum_model_runner import RBLNOptimumModelRunner

from .utils import MockModelWrapper, _schedule_new_request, fake_load_model

BLOCK_SIZE = 16
NUM_BLOCKS = 8
DEVICE = current_platform.device_type


# TODO add tests for both `enable_prefix_caching = True` and `False`
def get_vllm_config(async_scheduling=False, **rbln_options):
    scheduler_config = SchedulerConfig(
        max_num_seqs=10,
        max_num_batched_tokens=128,
        max_model_len=128,
        async_scheduling=async_scheduling,
        is_encoder_decoder=False,
    )
    model_config = ModelConfig(
        model="facebook/opt-125m",
        dtype=torch.float,
        seed=42,
    )
    cache_config = CacheConfig(
        block_size=BLOCK_SIZE,
        cache_dtype="auto",
    )
    vllm_config = VllmConfig(
        cache_config=cache_config,
        model_config=model_config,
        scheduler_config=scheduler_config,
        additional_config={
            "sub_block_size": 4,
            "optimum_overrides": {
                "prefill_chunk_size": 4,
            },
            **rbln_options,
        },
    )
    return vllm_config


@pytest.fixture
def model_runner(request):
    vllm_config = get_vllm_config()
    vllm_config.additional_config.use_custom_sampler = getattr(request, "param", True)
    with set_current_vllm_config(vllm_config, check_compile=False):
        temp_file = tempfile.mkstemp()[1]
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"file://{temp_file}",
            backend="gloo",
        )
        ensure_model_parallel_initialized(
            1,
            1,
        )
    runner = RBLNOptimumModelRunner(vllm_config, DEVICE)
    fake_load_model(runner)
    return runner


@pytest.mark.parametrize("enabled", [False, True])
def test_custom_sampler_follows_fused_sampling_flag(monkeypatch, enabled):
    monkeypatch.setattr(
        "vllm_rbln.v1.sample.rbln_sampler.compile_sampler", lambda fn, ctx: fn
    )
    config = get_vllm_config(use_fused_sampling=enabled)
    runner = RBLNOptimumModelRunner(config, DEVICE)

    assert isinstance(runner.sampler, runner_module.RBLNSampler)
    assert (runner.sampler._penalty_state is not None) is enabled
    assert (runner.sampler._compiled_min_p_sample is not None) is enabled


def test_sample_passes_input_batch_to_fused_sampler(model_runner, monkeypatch):
    sampler = MagicMock(spec=runner_module.RBLNSampler)
    monkeypatch.setattr(model_runner, "sampler", sampler)
    logits = torch.zeros(1, 8)

    model_runner._sample(logits, spec_decode_metadata=None)

    assert sampler.call_args.kwargs["input_batch"] is model_runner.input_batch


def test_finished_request_forgets_fused_penalty_state(model_runner, monkeypatch):
    sampler = MagicMock(spec=runner_module.RBLNSampler)
    monkeypatch.setattr(model_runner, "sampler", sampler)
    finished = RBLNSchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=0,
        finished_req_ids={"r0"},
        free_encoder_mm_hashes=[],
    )

    model_runner._update_states(finished)

    sampler.forget_requests.assert_called_once_with({"r0"})


def _is_req_scheduled(model_runner, req_id: str) -> bool:
    return req_id in model_runner.input_batch.req_id_to_index


def _is_req_added(model_runner, req_id: str) -> bool:
    return req_id in model_runner.requests


def _is_sampling_metadata_changed(
    model_runner, sampling_metadata_before: SamplingMetadata
):
    return model_runner.input_batch.sampling_metadata is not (sampling_metadata_before)


def _is_req_state_block_table_match(model_runner, req_id: str) -> bool:
    req_index = model_runner.input_batch.req_id_to_index[req_id]
    block_table = model_runner.input_batch.block_table[0]
    req_state = model_runner.requests[req_id]

    num_block_of_runner = block_table.num_blocks_per_row[req_index]
    num_block_of_req_state = len(req_state.block_ids[0])
    if num_block_of_runner != num_block_of_req_state:
        return False
    return (
        block_table.block_table.np[req_index, :num_block_of_runner]
        == req_state.block_ids[0]
    ).all()


@pytest.mark.parametrize(
    ("max_model_len", "block_size", "expected_width"),
    [(448, 448, 1), (672, 224, 3)],
)
def test_runner_block_table_has_no_token_alignment_padding(
    max_model_len, block_size, expected_width
):
    vllm_config = get_vllm_config()
    vllm_config.model_config.max_model_len = max_model_len
    vllm_config.cache_config.block_size = block_size
    runner = RBLNOptimumModelRunner(vllm_config, DEVICE)

    block_table = runner.input_batch.block_table.block_tables[0].get_cpu_tensor()
    assert block_table.shape[1] == expected_width


def test_mask_block_table_fills_unused_slots_with_zero():
    # vLLM ids (1-based, 0 is the null block) for a request owning 4 of 8 slots.
    block_ids = torch.tensor([7, 9, 12, 15, 0, 0, 0, 0], dtype=torch.int32)

    out = RBLNOptimumModelRunner.mask_block_table(block_ids, num_blocks=4)

    # Shifted to compiler ids; the unused tail is compiler block 0, a valid
    # block, because the attention kernel reads every slot of a live partition.
    assert out.tolist() == [6, 8, 11, 14, 0, 0, 0, 0]


def test_mask_block_table_leaves_a_full_row_alone():
    block_ids = torch.tensor([7, 9, 12, 15], dtype=torch.int32)

    out = RBLNOptimumModelRunner.mask_block_table(block_ids, num_blocks=4)

    assert out.tolist() == [6, 8, 11, 14]


def test_mask_block_table_rejects_negative_num_blocks():
    block_ids = torch.tensor([7, 9, 12, 15], dtype=torch.int32)

    with pytest.raises(ValueError):
        RBLNOptimumModelRunner.mask_block_table(block_ids, num_blocks=-1)


class _MultimodalModel(RBLNOptimumMultimodalMixin):
    def __init__(self, rbln_config, language_model):
        self.model = SimpleNamespace(rbln_config=rbln_config)
        self._language_model = language_model

    def get_language_model(self):
        return self._language_model


@pytest.mark.parametrize(
    (
        "top_level_requires_sort",
        "language_model_requires_sort",
        "expected",
    ),
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_should_sort_batch_by_length_checks_language_submodule(
    top_level_requires_sort, language_model_requires_sort, expected
):
    model = _MultimodalModel(
        rbln_config=SimpleNamespace(requires_batch_sort=top_level_requires_sort),
        language_model=SimpleNamespace(
            rbln_config=SimpleNamespace(
                requires_batch_sort=language_model_requires_sort
            )
        ),
    )

    assert RBLNOptimumModelRunner._should_sort_batch_by_length(model) is expected


def test_should_sort_batch_by_length_skips_a_model_without_the_multimodal_mixin():
    """Whisper inherits SupportsMultiModal directly, so upstream's
    get_language_model raises. The probe only consults a language model
    through RBLNOptimumMultimodalMixin."""

    class _WhisperLike(torch.nn.Module, SupportsMultiModal):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(rbln_config=SimpleNamespace())

    assert RBLNOptimumModelRunner._should_sort_batch_by_length(_WhisperLike()) is False


@pytest.mark.parametrize(
    ("sort_batch_by_length", "expected_req_ids", "expected_lengths"),
    [
        (False, ["short", "long"], [1, 2]),
        (True, ["long", "short"], [2, 1]),
    ],
)
def test_may_reorder_batch_follows_model_metadata(
    model_runner,
    sort_batch_by_length,
    expected_req_ids,
    expected_lengths,
):
    model_runner.sort_batch_by_length = sort_batch_by_length
    scheduler_output = _schedule_new_request(
        "short",
        "long",
        block_ids=([0],),
        outer_block_ids=[0],
        token_ids_by_req={"short": [1], "long": [1, 2]},
    )

    model_runner._update_states(scheduler_output)

    assert model_runner.input_batch.req_ids == expected_req_ids
    assert model_runner.input_batch.num_tokens_no_spec[:2].tolist() == expected_lengths


def test_load_model_skips_decoder_checks_on_the_ec_producer(model_runner, monkeypatch):
    class EncoderOnlyModel(MockModelWrapper, RBLNOptimumMultimodalMixin):
        def get_language_model(self):
            # Only batch-sort metadata is available without a decoder runtime.
            return SimpleNamespace(
                rbln_config=SimpleNamespace(requires_batch_sort=False)
            )

    model = EncoderOnlyModel(max_num_seqs=model_runner.scheduler_config.max_num_seqs)
    model.kv_block_adapter = None
    model_runner.dtype = torch.bfloat16
    monkeypatch.setattr(runner_module, "get_optimum_model", lambda vllm_config: model)
    model_runner.vllm_config.ec_transfer_config = ECTransferConfig(
        ec_connector="RblnECNixlConnector", ec_role="ec_producer"
    )
    del model_runner.available_blocks

    model_runner.load_model()

    assert model_runner.model is model
    assert not hasattr(model_runner, "available_blocks")


@pytest.fixture
def multimodal_model_runner(model_runner, monkeypatch):
    language_model = SimpleNamespace(rbln_config=SimpleNamespace(dtype=torch.bfloat16))

    class MultimodalModel(MockModelWrapper, RBLNOptimumMultimodalMixin):
        def get_language_model(self):
            return language_model

    model = MultimodalModel(
        max_num_seqs=model_runner.scheduler_config.max_num_seqs, dtype=torch.float32
    )
    model.kv_block_adapter = SimpleNamespace(_estimated_num_blocks=lambda: NUM_BLOCKS)
    monkeypatch.setattr(runner_module, "get_optimum_model", lambda vllm_config: model)
    return model_runner


def test_load_multimodal_model_accepts_matching_decoder_dtype(multimodal_model_runner):
    multimodal_model_runner.dtype = torch.bfloat16

    multimodal_model_runner.load_model()


def test_load_multimodal_model_rejects_mismatched_decoder_dtype(
    multimodal_model_runner,
):
    multimodal_model_runner.dtype = torch.float32

    with pytest.raises(AssertionError, match="Internal dtype mismatch"):
        multimodal_model_runner.load_model()


def test_pool_hands_build_pooling_cursor_the_seq_lens_tensor(model_runner):
    scheduler_output = _schedule_new_request(
        "req_0",
        block_ids=([1],),
        outer_block_ids=[1],
        pooling_params=PoolingParams(task="embed"),
    )
    model_runner._update_states(scheduler_output)
    _, num_scheduled_tokens_np = model_runner._prepare_inputs(scheduler_output)
    model_runner.model.pooler = lambda hidden_states, pooling_metadata: [
        hidden_states[-1]
    ]

    output = model_runner._pool(torch.zeros(3, 8), 3, num_scheduled_tokens_np)

    # The whole prompt was scheduled, so the pooled row is delivered.
    assert len(output.pooler_output) == 1
    assert output.pooler_output[0] is not None


def test_update_states_new_request(model_runner):
    req_id = "req_0"

    # schedule new request
    scheduler_output = _schedule_new_request(
        req_id, block_ids=([0],), outer_block_ids=[0]
    )
    metadata_before = model_runner.input_batch.sampling_metadata
    model_runner._update_states(scheduler_output)
    assert _is_sampling_metadata_changed(model_runner, metadata_before)
    assert _is_req_added(model_runner, req_id)
    assert _is_req_scheduled(model_runner, req_id)
    assert _is_req_state_block_table_match(model_runner, req_id)


def test_update_states_request_finished(model_runner):
    req_id = "req_0"

    # schedule new request
    scheduler_output = _schedule_new_request(
        req_id, block_ids=([0],), outer_block_ids=[0]
    )

    model_runner._update_states(scheduler_output)
    assert _is_req_added(model_runner, req_id)
    assert _is_req_scheduled(model_runner, req_id)

    # finish request
    scheduler_output = RBLNSchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=0,
        finished_req_ids={req_id},
        free_encoder_mm_hashes=[],
    )

    metadata_before = model_runner.input_batch.sampling_metadata
    model_runner._update_states(scheduler_output)
    assert _is_sampling_metadata_changed(model_runner, metadata_before)
    assert not _is_req_added(model_runner, req_id)
    assert not _is_req_scheduled(model_runner, req_id)


def test_update_states_request_resumed(model_runner):
    req_id = "req_0"

    # schedule new request
    scheduler_output = _schedule_new_request(
        req_id, block_ids=([0],), outer_block_ids=[0]
    )

    model_runner._update_states(scheduler_output)
    assert _is_req_added(model_runner, req_id)
    assert _is_req_scheduled(model_runner, req_id)

    # unschedule request
    scheduler_output = RBLNSchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=0,
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    model_runner._update_states(scheduler_output)
    assert _is_req_added(model_runner, req_id)
    assert not _is_req_scheduled(model_runner, req_id)

    # resume request
    cached_req_data = CachedRequestData(
        req_ids=[req_id],
        resumed_req_ids=set(),
        new_token_ids=[],
        all_token_ids={},
        new_block_ids=[([0],)],
        num_computed_tokens=[0],
        num_output_tokens=[0],
    )

    scheduler_output = RBLNSchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_req_data,
        num_scheduled_tokens={req_id: 1},
        total_num_scheduled_tokens=1,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=0,
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    metadata_before = model_runner.input_batch.sampling_metadata
    model_runner._update_states(scheduler_output)
    assert _is_sampling_metadata_changed(model_runner, metadata_before)
    assert _is_req_added(model_runner, req_id)
    assert _is_req_scheduled(model_runner, req_id)
    assert _is_req_state_block_table_match(model_runner, req_id)


def test_update_states_request_unscheduled(model_runner):
    req_id = "req_0"

    # schedule req0
    scheduler_output = _schedule_new_request(
        req_id, block_ids=([0],), outer_block_ids=[0]
    )

    model_runner._update_states(scheduler_output)

    assert _is_req_added(model_runner, req_id)
    assert _is_req_scheduled(model_runner, req_id)

    new_req_id = "req_1"

    # schedule req1
    # scheduling new request(req1)
    # prevent req0 from being scheduled
    scheduler_output = _schedule_new_request(
        new_req_id, block_ids=([1],), outer_block_ids=[1]
    )

    metadata_before = model_runner._update_states(scheduler_output)
    assert _is_sampling_metadata_changed(model_runner, metadata_before)

    assert _is_req_added(model_runner, req_id)
    assert not _is_req_scheduled(model_runner, req_id)

    assert _is_req_added(model_runner, new_req_id)
    assert _is_req_scheduled(model_runner, new_req_id)


def _decode_step(req_ids: list[str], cache_slot_ids: list[int], dummy_block=None):
    # Only the scheduler fields _prepare_decode reads.
    return SimpleNamespace(
        block_table_dict={
            req_id: torch.tensor([index + 1]) for index, req_id in enumerate(req_ids)
        },
        cache_slot_id_dict=dict(zip(req_ids, cache_slot_ids)),
        dummy_block=dummy_block,
    )


def _decode_scheduler_output(req_ids: list[str], cache_slot_ids: list[int]):
    return RBLNSchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData(
            req_ids=req_ids,
            resumed_req_ids=set(),
            new_token_ids=[],
            all_token_ids={},
            new_block_ids=[None] * len(req_ids),
            num_computed_tokens=[3] * len(req_ids),
            num_output_tokens=[0] * len(req_ids),
        ),
        num_scheduled_tokens={req_id: 1 for req_id in req_ids},
        total_num_scheduled_tokens=len(req_ids),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=0,
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        block_table_dict={
            req_id: torch.tensor([index + 1]) for index, req_id in enumerate(req_ids)
        },
        cached_block_table=[],
        cached_length=[],
        dummy_block=None,
        cache_slot_id_dict=dict(zip(req_ids, cache_slot_ids)),
    )


def _stamp_rows_forward(model_runner):
    # Return the padded batch with each row's index in its first logit.
    def forward(model_input, **kwargs):
        vocab_size = model_runner.model_config.get_vocab_size()
        logits = torch.zeros(model_input.padded_batch_size, 1, vocab_size)
        logits[:, 0, 0] = torch.arange(model_input.padded_batch_size)
        return logits

    model_runner.model.forward = forward


def _two_running_requests(model_runner):
    model_runner._update_states(
        _schedule_new_request("r0", "r1", block_ids=([1],), outer_block_ids=[0])
    )
    # Advance r1 so the two rows differ: r1 decodes token 3 at position 2.
    r1 = model_runner.input_batch.req_id_to_index["r1"]
    model_runner.input_batch.num_computed_tokens_cpu[r1] = 2


def test_prepare_decode_pads_running_order_to_the_decoder_batch(model_runner):
    _two_running_requests(model_runner)
    batch = model_runner.model.decoder_batch_size

    model_input = model_runner._prepare_decode(_decode_step(["r0", "r1"], [0, 3]))

    assert model_input.padded_batch_size == batch
    assert model_input.batch_rows == slice(0, 2)
    assert model_input.input_tokens.dtype == torch.int64
    assert model_input.input_tokens[:2, 0].tolist() == [1, 3]
    assert model_input.input_positions.dtype == torch.int32
    assert model_input.input_positions[:2, 0].tolist() == [0, 2]
    assert model_input.block_tables.dtype == torch.int16
    assert model_input.block_tables.shape[0] == batch
    # Padding rows share one block that no running request uses...
    real_blocks = model_input.block_tables[:2]
    pad_blocks = model_input.block_tables[2:]
    assert (pad_blocks == pad_blocks[0, 0]).all()
    assert not torch.isin(pad_blocks, real_blocks).any()
    # ...and a cache slot that no running request owns.
    slots = model_input.cache_slot_ids
    assert slots.shape == (batch, 1) and slots.dtype == torch.int16
    assert slots[:2, 0].tolist() == [0, 3]
    assert not torch.isin(slots[2:], slots[:2]).any()


def test_prepare_decode_pads_with_the_scheduler_scratch_block(model_runner):
    _two_running_requests(model_runner)

    model_input = model_runner._prepare_decode(
        _decode_step(["r0", "r1"], [0, 1], dummy_block=7)
    )

    assert (model_input.block_tables[2:] == 7).all()


def test_prepare_decode_pins_rows_the_model_names(model_runner):
    _two_running_requests(model_runner)
    # A model with per-row on-device state pins each request to its cache slot.
    model_runner.model.decode_layout = lambda slots, block_tables: (
        model_runner.model.decoder_batch_size,
        slots.to(torch.long),
    )

    model_input = model_runner._prepare_decode(_decode_step(["r0", "r1"], [3, 0]))

    assert model_input.batch_rows.tolist() == [3, 0]
    assert model_input.padded_batch_size == model_runner.model.decoder_batch_size
    # r0 lands on row 3 and r1 on row 0; the other rows are padding.
    assert model_input.input_tokens[3, 0] == 1 and model_input.input_tokens[0, 0] == 3
    assert model_input.input_positions[3, 0] == 0
    assert model_input.input_positions[0, 0] == 2
    assert model_input.cache_slot_ids[3, 0] == 3
    assert model_input.cache_slot_ids[0, 0] == 0
    assert model_input.block_tables[3, 0] != model_input.block_tables[1, 0]


# Each request's prompt is one token repeated and it decodes at its own position,
# so a row's input names the request on it.
_TOKENS = {"a": 11, "c": 13, "d": 14}
_POSITIONS = {"a": 4, "c": 5, "d": 3}


def _rows_and_slots(model_input):
    # The request on each row of the padded batch, read off the row's input and
    # checked against the runner's own placement, and each row's cache slot.
    by_token = {token: req_id for req_id, token in _TOKENS.items()}
    rows = [by_token.get(int(t), "pad") for t in model_input.input_tokens[:, 0]]
    positions = [_POSITIONS.get(req_id, 0) for req_id in rows]
    assert model_input.input_positions[:, 0].tolist() == positions
    placed = ["pad"] * model_input.padded_batch_size
    batch_rows = torch.arange(model_input.padded_batch_size)[model_input.batch_rows]
    for req_id, row in zip(
        model_input.running_requests_ids, batch_rows.tolist(), strict=True
    ):
        placed[row] = req_id
    assert placed == rows
    return rows, model_input.cache_slot_ids.view(-1).tolist()


@pytest.mark.parametrize(
    ("requires_batch_sort", "step1", "step2"),
    [
        (
            False,
            (["a", "d", "c", "pad"], [0, 1, 2, 3]),
            (["pad", "d", "c", "pad"], [0, 1, 2, 0]),
        ),
        (
            True,
            (["c", "a", "d", "pad"], [2, 0, 1, 3]),
            (["c", "d", "pad", "pad"], [2, 1, 0, 0]),
        ),
    ],
    ids=["pinned", "sorted"],
)
def test_qwen3_5_decode_rows_and_cache_slots(
    model_runner, requires_batch_sort, step1, step2
):
    """Qwen3.5's decode batch over two steps, four cache slots.

    a, b and c took slots 0, 1 and 2; b finished and d took slot 1. The lengths
    are c > a > d. Step 1 decodes a, d and c; before step 2, a finishes. Each
    request sits on the row of its slot unless the batch must stay sorted by
    length, and the padding rows share the lowest slot the step leaves free.
    """
    qwen3_5 = RBLNOptimumQwen3_5ForConditionalGeneration.__new__(
        RBLNOptimumQwen3_5ForConditionalGeneration
    )
    qwen3_5.decoder_batch_size = 4
    qwen3_5.use_multiple_decoder = False
    qwen3_5.model = SimpleNamespace(
        rbln_config=SimpleNamespace(requires_batch_sort=requires_batch_sort)
    )
    model_runner.model.decode_layout = qwen3_5.decode_layout
    model_runner.sort_batch_by_length = requires_batch_sort
    model_runner._update_states(
        _schedule_new_request(
            "a",
            "c",
            "d",
            block_ids=([1],),
            outer_block_ids=[0],
            token_ids_by_req={
                req_id: [_TOKENS[req_id]] * length
                for req_id, length in (("a", 5), ("c", 6), ("d", 4))
            },
        )
    )
    batch = model_runner.input_batch
    for req_id, position in _POSITIONS.items():
        batch.num_computed_tokens_cpu[batch.req_id_to_index[req_id]] = position

    model_input = model_runner._prepare_decode(_decode_step(["a", "d", "c"], [0, 1, 2]))
    assert _rows_and_slots(model_input) == step1

    scheduler_output = _decode_scheduler_output(["d", "c"], [1, 2])
    scheduler_output.finished_req_ids = {"a"}
    scheduler_output.scheduled_cached_reqs.num_computed_tokens = [
        _POSITIONS["d"],
        _POSITIONS["c"],
    ]
    model_runner._update_states(scheduler_output)
    model_input = model_runner._prepare_decode(scheduler_output)
    assert _rows_and_slots(model_input) == step2


def test_execute_model_keeps_the_running_rows_of_the_padded_decode_batch(
    model_runner,
):
    _two_running_requests(model_runner)
    _stamp_rows_forward(model_runner)

    model_runner.execute_model(_decode_scheduler_output(["r0", "r1"], [0, 3]))

    logits = model_runner.execute_model_state.logits
    assert logits[:, 0].tolist() == [0, 1]


def test_execute_model_gathers_the_rows_the_model_pinned(model_runner):
    _two_running_requests(model_runner)
    _stamp_rows_forward(model_runner)
    model_runner.model.decode_layout = lambda slots, block_tables: (
        model_runner.model.decoder_batch_size,
        slots.to(torch.long),
    )

    model_runner.execute_model(_decode_scheduler_output(["r0", "r1"], [3, 0]))

    logits = model_runner.execute_model_state.logits
    assert logits[:, 0].tolist() == [3, 0]


def _feature(mm_hash, offset, length, is_embed=None):
    if is_embed is not None:
        is_embed = torch.tensor(is_embed, dtype=torch.bool)
    return SimpleNamespace(
        identifier=mm_hash,
        modality="image",
        data=f"pixels:{mm_hash}",
        mm_position=PlaceholderRange(offset=offset, length=length, is_embed=is_embed),
    )


def _mm_runner(mm_features, encoder_cache):
    """The runner's encoder/gather steps on a fake self: they read only the
    encoder cache (and the model, for encoding)."""
    fake = SimpleNamespace(
        mm_features=mm_features, encoder_cache=encoder_cache, device="cpu", saved=[]
    )
    fake.maybe_save_ec_to_connector = lambda cache, mm_hash: fake.saved.append(mm_hash)
    for name in ("_execute_mm_encoder", "_gather_mm_embeddings"):
        setattr(fake, name, MethodType(getattr(RBLNOptimumModelRunner, name), fake))
    return fake


def _rows(n, base):
    return torch.arange(n, dtype=torch.float32).unsqueeze(1) + base


# imgA fills [2, 6), imgB fills [8, 11) of a 12-token prompt.
IMG_A = _feature("imgA", offset=2, length=4)
IMG_B = _feature("imgB", offset=8, length=3)
CACHE = {"imgA": _rows(4, 100), "imgB": _rows(3, 200)}


class TestGatherMmEmbeddings:
    def test_full_prefill_takes_every_item_in_prompt_order(self):
        runner = _mm_runner([IMG_A, IMG_B], CACHE)
        mm_embeds, mask = runner._gather_mm_embeddings(runner.mm_features, 0, 12)
        assert [t[0, 0].item() for t in mm_embeds] == [100, 200]
        assert mask.shape == (1, 12)
        assert mask[0].nonzero().flatten().tolist() == [2, 3, 4, 5, 8, 9, 10]

    def test_prefix_hit_inside_an_item_keeps_only_its_tail(self):
        runner = _mm_runner([IMG_A, IMG_B], CACHE)
        # 4 tokens are cached: the first two rows of imgA are already in KV.
        mm_embeds, mask = runner._gather_mm_embeddings(runner.mm_features, 4, 12)
        assert mm_embeds[0].shape[0] == 2 and mm_embeds[0][0, 0] == 102
        assert mask[0].nonzero().flatten().tolist() == [0, 1, 4, 5, 6]

    def test_fully_cached_item_is_dropped(self):
        runner = _mm_runner([IMG_A, IMG_B], CACHE)
        mm_embeds, mask = runner._gather_mm_embeddings(runner.mm_features, 6, 12)
        assert [t.shape[0] for t in mm_embeds] == [3]
        assert mask.shape == (1, 6)

    def test_is_embed_skips_structural_tokens(self):
        # idefics3-style block: only the T positions get an embedding row.
        block = _feature("blk", offset=1, length=5, is_embed=[0, 1, 1, 0, 1])
        runner = _mm_runner([block], {"blk": _rows(3, 300)})
        mm_embeds, mask = runner._gather_mm_embeddings(runner.mm_features, 0, 6)
        assert mm_embeds[0].shape[0] == 3
        assert mask[0].nonzero().flatten().tolist() == [2, 3, 5]

    def test_cache_miss_is_an_error(self):
        runner = _mm_runner([IMG_A], {})
        with pytest.raises(RuntimeError, match="Encoder cache miss for imgA"):
            runner._gather_mm_embeddings(runner.mm_features, 0, 12)


class TestExecuteMmEncoder:
    @pytest.fixture(autouse=True)
    def one_item_per_batch(self, monkeypatch):
        # Stand in for vLLM's batching: one group per item, kwargs = its data.
        monkeypatch.setattr(
            runner_module,
            "group_and_batch_mm_kwargs",
            lambda mm_kwargs, **_: (
                (modality, 1, {"data": data}) for modality, data in mm_kwargs
            ),
        )

    def _model(self):
        calls = []

        def embed_multimodal(**kwargs):
            calls.append(kwargs["data"])
            return [_rows(1, len(calls))]

        return SimpleNamespace(embed_multimodal=embed_multimodal), calls

    def test_encodes_the_missing_items_and_caches_each_by_hash(self):
        runner = _mm_runner([IMG_A, IMG_B], {"imgA": _rows(4, 100)})
        runner.model, calls = self._model()

        runner._execute_mm_encoder(runner.mm_features, 0, 12)

        assert calls == ["pixels:imgB"]
        assert set(runner.encoder_cache) == {"imgA", "imgB"}
        assert runner.saved == ["imgB"]

    def test_items_inside_the_cached_prefix_are_not_encoded(self):
        runner = _mm_runner([IMG_A, IMG_B], {})
        runner.model, calls = self._model()

        runner._execute_mm_encoder(runner.mm_features, 6, 12)

        assert calls == ["pixels:imgB"]

    def test_nothing_to_encode_does_not_touch_the_model(self):
        runner = _mm_runner([IMG_A], {"imgA": _rows(4, 100)})
        runner.model = SimpleNamespace()  # no embed_multimodal at all

        runner._execute_mm_encoder(runner.mm_features, 0, 12)

        assert runner.saved == []


class TestMropePositions:
    # A 4-token prompt whose positions were computed once; decode continues at
    # the delta.
    STATE = SimpleNamespace(
        mrope_positions=torch.tensor([[0, 1, 1, 2], [0, 1, 1, 2], [0, 1, 2, 2]]),
        mrope_position_delta=-1,
    )

    def test_prefill_window_slices_the_prompt_positions(self):
        out = RBLNOptimumModelRunner._mrope_positions(self.STATE, 1, 4)
        assert out.tolist() == [[1, 1, 2], [1, 1, 2], [1, 2, 2]]

    def test_completion_positions_continue_from_the_delta(self):
        out = RBLNOptimumModelRunner._mrope_positions(self.STATE, 5, 6)
        assert out.tolist() == [[4], [4], [4]]

    def test_a_resumed_prefill_spans_prompt_and_completion(self):
        out = RBLNOptimumModelRunner._mrope_positions(self.STATE, 3, 6)
        assert out.tolist() == [[2, 3, 4], [2, 3, 4], [2, 3, 4]]

    def test_models_without_mrope_get_none(self):
        state = SimpleNamespace(mrope_positions=None, mrope_position_delta=None)
        assert RBLNOptimumModelRunner._mrope_positions(state, 0, 3) is None


def test_execute_model_on_the_ec_producer_returns_the_empty_encoder_output(
    model_runner, monkeypatch
):
    model_runner.vllm_config.ec_transfer_config = ECTransferConfig(
        ec_connector="RblnECNixlConnector", ec_role="ec_producer"
    )
    model_runner.is_ec_producer = True
    encoded = []
    monkeypatch.setattr(
        model_runner,
        "_execute_mm_encoder",
        lambda mm_features, start, end: encoded.append((start, end)),
    )
    scheduler_output = _schedule_new_request(
        "req_0", block_ids=([1],), outer_block_ids=[1]
    )

    output = model_runner.execute_model(scheduler_output)

    # The encoder ran over the whole prompt and no token was synthesized: the
    # scheduler finishes an encoder-only request itself.
    assert encoded == [(0, 3)]
    assert output.req_ids == ["req_0"]
    assert output.sampled_token_ids == [[]]


def test_execute_model_on_the_ec_producer_enters_the_connector_on_an_idle_step(
    model_runner, monkeypatch
):
    model_runner.vllm_config.ec_transfer_config = ECTransferConfig(
        ec_connector="RblnECNixlConnector", ec_role="ec_producer"
    )
    model_runner.is_ec_producer = True
    entered = []

    @contextlib.contextmanager
    def record_entry(scheduler_output, encoder_cache):
        entered.append(scheduler_output)
        yield None

    monkeypatch.setattr(model_runner, "maybe_get_ec_connector_output", record_entry)
    idle_step = _schedule_new_request(block_ids=([1],), outer_block_ids=[1])
    assert idle_step.total_num_scheduled_tokens == 0

    output = model_runner.execute_model(idle_step)

    # The connector polls its transfers inside this context, so a producer
    # must enter it even when nothing new was scheduled.
    assert entered == [idle_step]
    assert output is EMPTY_MODEL_RUNNER_OUTPUT


def test_optimum_nixl_consumer_reports_a_missing_embedding():
    @contextlib.contextmanager
    def connector_output(*args, **kwargs):
        yield ECConnectorOutput()

    runner = _mm_runner([IMG_A], {})
    runner._ec_read_grants = runner._ec_consumer_only = True
    runner.requests = {"image": SimpleNamespace(mm_features=runner.mm_features)}
    runner.maybe_get_ec_connector_output = connector_output
    runner._execute_mm_encoder = Mock(side_effect=AssertionError("no vision runtime"))
    model_input = SimpleNamespace(
        is_prompt=True,
        running_requests_ids=["image"],
        input_positions=torch.tensor([[0]]),
        input_tokens=torch.zeros((1, 8), dtype=torch.long),
    )
    schedule = SimpleNamespace(scheduled_new_reqs=[object()])

    result, output = RBLNOptimumModelRunner._preprocess(runner, model_input, schedule)
    assert result is None
    assert output.ec_connector_worker_meta.request_ids == {"image"}
    runner._execute_mm_encoder.assert_not_called()


def test_update_states_rejects_a_streaming_request(model_runner):
    scheduler_output = _schedule_new_request(
        "req_0", block_ids=([1],), outer_block_ids=[1]
    )
    model_runner._update_states(scheduler_output)

    # A second NewRequestData for a live request is the streaming-input path.
    with pytest.raises(NotImplementedError, match="Streaming input"):
        model_runner._update_states(scheduler_output)


@pytest.mark.parametrize("prompt_logprob_start", [None, 1])
def test_update_states_rejects_prompt_token_logprobs(
    model_runner, prompt_logprob_start
):
    scheduler_output = _schedule_new_request(
        "req_0", block_ids=([1],), outer_block_ids=[1]
    )
    params = scheduler_output.scheduled_new_reqs[0].sampling_params
    params.prompt_logprob_token_ids = [3]
    params.prompt_logprob_start = prompt_logprob_start

    with pytest.raises(NotImplementedError, match="prompt_logprob_token_ids"):
        model_runner._update_states(scheduler_output)

    assert "req_0" not in model_runner.requests
    assert "req_0" not in model_runner.input_batch.req_id_to_index


@pytest.mark.parametrize("prompt_logprobs", [0, 1, -1])
def test_update_states_rejects_prompt_logprobs(model_runner, prompt_logprobs):
    scheduler_output = _schedule_new_request(
        "req_0", block_ids=([1],), outer_block_ids=[1]
    )
    params = scheduler_output.scheduled_new_reqs[0].sampling_params
    params.prompt_logprobs = prompt_logprobs

    with pytest.raises(NotImplementedError, match="prompt_logprobs"):
        model_runner._update_states(scheduler_output)

    assert "req_0" not in model_runner.requests
    assert "req_0" not in model_runner.input_batch.req_id_to_index


def test_init_rejects_nan_counting(monkeypatch):
    monkeypatch.setenv("VLLM_COMPUTE_NANS_IN_LOGITS", "1")

    with pytest.raises(NotImplementedError, match="VLLM_COMPUTE_NANS_IN_LOGITS"):
        RBLNOptimumModelRunner(get_vllm_config(), DEVICE)


@pytest.mark.parametrize("model_runner", [False], indirect=True, ids=["vllm-sampler"])
@pytest.mark.parametrize("metrics_enabled", [True, False])
def test_metrics_follow_prefill_and_decode(
    model_runner, monkeypatch, tmp_path, metrics_enabled
):
    monkeypatch.setenv("VLLM_RBLN_METRICS", str(int(metrics_enabled)))
    monkeypatch.setenv("VLLM_RBLN_METRICS_DIR", str(tmp_path))
    prefill = _schedule_new_request("r0", block_ids=([1],), outer_block_ids=[1])
    decode = _decode_scheduler_output(["r0"], [0])

    for scheduler_output in (prefill, decode):
        assert model_runner.execute_model(scheduler_output) is None
        if metrics_enabled:
            assert model_runner._metrics_ctx is not None
            assert model_runner._metrics_ctx.in_pass
        output = model_runner.sample_tokens(None)
        assert output.req_ids == ["r0"]
        assert len(output.sampled_token_ids[0]) == 1
        if metrics_enabled:
            assert not model_runner._metrics_ctx.in_pass

    if not metrics_enabled:
        assert model_runner._metrics_ctx is None
        assert list(tmp_path.iterdir()) == []
        return
    model_runner._metrics_ctx.print_stats()
    sections = json.loads((tmp_path / "metrics.json").read_text())["sections"]
    assert set(sections) == {
        "MODEL + SAMPLE (PREFILL)",
        "E2E (PREFILL)",
        "MODEL + SAMPLE (DECODE)",
        "E2E (DECODE)",
    }
    for phase in ("PREFILL", "DECODE"):
        graph = sections[f"MODEL + SAMPLE ({phase})"]
        e2e = sections[f"E2E ({phase})"]
        assert graph["call_count"] == e2e["call_count"] == 1
        assert e2e["mean_latency_ms"] >= graph["mean_latency_ms"] > 0


def test_metrics_finish_with_pooling_output(model_runner, monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_RBLN_METRICS", "1")
    monkeypatch.setenv("VLLM_RBLN_METRICS_DIR", str(tmp_path))
    model_runner.is_pooling_model = True
    model_runner.model.pooler = IdentityPooler()
    prefill = _schedule_new_request(
        "r0",
        block_ids=([1],),
        outer_block_ids=[1],
        pooling_params=PoolingParams(task="plugin"),
    )

    output = model_runner.execute_model(prefill)

    assert output.pooler_output[0] is not None
    assert not model_runner._metrics_ctx.in_pass
    model_runner._metrics_ctx.print_stats()
    sections = json.loads((tmp_path / "metrics.json").read_text())["sections"]
    assert set(sections) == {"MODEL + SAMPLE (PREFILL)", "E2E (PREFILL)"}
    assert all(section["call_count"] == 1 for section in sections.values())


@pytest.mark.parametrize(
    ("model_id", "copy_fails"),
    [
        ("Qwen/Qwen3-Embedding-0.6B", False),
        ("Qwen/Qwen3-Embedding-0.6B", True),
        ("Qwen/Qwen3-VL-Embedding-2B", False),
    ],
    ids=["text-hit", "text-copy-failure", "image-hit"],
)
def test_decoder_pooling_with_a_cached_prefix(monkeypatch, model_id, copy_fails):
    monkeypatch.setenv("RBLN_FORCE_NPU_NAME", "RBLN-CA25")
    monkeypatch.setattr(
        runner_module, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
    )
    config = EngineArgs(
        model=model_id,
        model_impl="optimum",
        max_model_len=1024,
        max_num_seqs=1,
        block_size=512,
        enable_prefix_caching=True,
    ).create_engine_config()
    model_runner = RBLNOptimumModelRunner(config, torch.device("cpu"))
    hf_config = config.model_config.hf_config
    is_multimodal = config.model_config.is_multimodal_model

    def prefill(**kwargs):
        return SimpleNamespace(logits=kwargs["cache_position"].float().unsqueeze(-1))

    prefill_decoder = Mock(side_effect=prefill)
    copy_kv_cache = prefill_decoder.runtime._copy_kv_cache
    if copy_fails:
        copy_kv_cache.side_effect = RuntimeError("KV copy failed")

    def init_model(model):
        model.rbln_model_config = SimpleNamespace(
            dtype=torch.float32, use_multiple_decoder=False, decoder_batch_sizes=None
        )
        model.attn_impl = None
        model.model = SimpleNamespace(
            rbln_config=model.rbln_model_config,
            config=hf_config,
            prefill_decoder=prefill_decoder,
            get_kvcache_num_blocks=lambda: 8,
            embed_tokens=lambda token_ids: token_ids.float().unsqueeze(-1),
            _get_position_embeddings=lambda _, positions: positions.transpose(
                0, 1
            ).unsqueeze(0),
        )

    monkeypatch.setattr(RBLNOptimumModelBase, "init_model", init_model)
    with set_current_vllm_config(config):
        model_runner.model = load_model(config)
    token_ids = list(range(129))
    if is_multimodal:
        token_ids[31:37] = [
            hf_config.vision_start_token_id,
            *([hf_config.image_token_id] * 4),
            hf_config.vision_end_token_id,
        ]
    scheduler_output = _schedule_new_request(
        "r0",
        block_ids=([1, 2],),
        outer_block_ids=[1],
        token_ids=token_ids,
        cached_block_table=[0],
        cached_length=[128],
        pooling_params=PoolingParams(task="embed", use_activation=False),
    )
    if is_multimodal:
        grid_size = 2 * hf_config.vision_config.spatial_merge_size
        scheduler_output.scheduled_new_reqs[0].mm_features = [
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem(
                    {
                        "image_grid_thw": MultiModalFieldElem(
                            data=torch.tensor([1, grid_size, grid_size]),
                            field=MultiModalFieldConfig.batched("image").field,
                        ),
                    }
                ),
                modality="image",
                identifier="cached-image",
                mm_position=PlaceholderRange(offset=32, length=4),
            )
        ]

    output = model_runner.execute_model(scheduler_output)

    copy_kv_cache.assert_called_once_with(0, 1, 128)
    prefill_args = prefill_decoder.call_args.kwargs
    assert prefill_args["block_tables"].tolist() == [1]
    expected_positions = list(range(129)) if copy_fails else [128]
    assert prefill_args["cache_position"].tolist() == [expected_positions]
    if is_multimodal:
        assert prefill_args["inputs_embeds"].tolist() == [[[128.0]]]
        assert prefill_args["position_embed"][0, 0, :, 0].tolist() == [126, 126, 126]
        assert "deepstack_embeds" not in prefill_args
    torch.testing.assert_close(output.pooler_output[0], torch.tensor([128.0]))


def test_metrics_do_not_record_an_idle_step(model_runner, monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_RBLN_METRICS", "1")
    monkeypatch.setenv("VLLM_RBLN_METRICS_DIR", str(tmp_path))
    idle = _schedule_new_request(block_ids=([1],), outer_block_ids=[1])

    assert model_runner.execute_model(idle) is EMPTY_MODEL_RUNNER_OUTPUT
    assert not model_runner._metrics_ctx.in_pass
    model_runner._metrics_ctx.print_stats()
    sections = json.loads((tmp_path / "metrics.json").read_text())["sections"]
    assert sections == {}
