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

# RBLNScheduler differences from upstream schedule(): no mixed batching, prefill
# batch of 1, capped decode batch, block-boundary spec, sub-block copy.

import dataclasses
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed.kv_events import BlockStored, KVEventBatch
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.pooling_params import PoolingParams
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from tests.vllm.v1.core.utils import (
    ECConnectorInTransit,
    MockKVConfig,
    _drain,
    advance_to_decode,
    create_rbln_scheduler,
    create_requests,
    full_attention_spec,
    image_at,
    make_kv_cache_config,
    make_model_runner_output,
    make_request,
    prefill_request,
    sliding_window_spec,
)
from vllm_rbln.v1.core import rbln_scheduler
from vllm_rbln.v1.core.rbln_kv_cache_manager import RBLNKVCacheManager
from vllm_rbln.v1.core.rbln_scheduler import (
    RBLNEncoderCacheManager,
    RBLNScheduler,
    RBLNSchedulerOutput,
)
from vllm_rbln.v1.core.utils import is_prefill, step_is_prefill
from vllm_rbln.v1.outputs import RBLNModelRunnerOutput


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("chunk", [10, 15])
@pytest.mark.parametrize("alignment", [16, 64])
@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_window_prefix_hit_shares_pages_without_state_copies(
    draft, chunk, alignment, pipeline_parallel_size
):
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs

    from vllm_rbln.platform import RblnPlatform
    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

    register_all_kvcache_specs(None)
    RblnPlatform.register_custom_kv_cache_specs(None)
    state = RBLNDeepseekV4WindowSpec(
        num_state_slots=33,
        blocks_per_request=4,
        sliding_window=32,
        prefix_match_unit=alignment,
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    specs: list[KVCacheSpec] = [full_attention_spec(16)]
    if alignment > 16:
        specs.append(full_attention_spec(alignment))
    specs.append(state)
    if draft:
        specs.append(state)
    kv_config = make_kv_cache_config(specs, 64)
    kv_config.prefix_cache_retention_interval = 0
    scheduler = create_rbln_scheduler(
        max_num_seqs=2,
        max_num_batched_tokens=chunk,
        max_model_len=4 * alignment,
        block_size=alignment,
        hash_block_size=16,
        enable_prefix_caching=True,
        kv_cache_config=kv_config,
        num_speculative_tokens=1 if draft else None,
        speculative_method="mtp",
        pipeline_parallel_size=pipeline_parallel_size,
    )
    requests = [
        make_request(
            str(i),
            list(range(2 * alignment + 5)),
            16,
            max_tokens=1,
            num_hash_lookahead_tokens=int(draft),
        )
        for i in range(2)
    ]
    traces = []
    for request in requests:
        scheduler.add_request(request)
        steps = []
        while request.request_id in scheduler.requests:
            output = scheduler.schedule()
            assert output.num_scheduled_tokens
            steps.append(output)
            token = (
                0 if request.num_computed_tokens >= request.num_prompt_tokens else None
            )
            scheduler.update_from_output(
                output, make_model_runner_output(output, token)
            )
            assert len(steps) < 40
        traces.append(steps)
    expected_hit = 2 * alignment
    prompt_length = requests[0].num_prompt_tokens
    assert sum(o.total_num_scheduled_tokens for o in traces[0]) == prompt_length
    assert sum(o.total_num_scheduled_tokens for o in traces[1]) == (
        prompt_length - expected_hit
    )
    assert all(o.total_num_scheduled_tokens > 1 for trace in traces for o in trace[:-1])
    first = traces[1][0]
    assert first.scheduled_new_reqs[0].num_computed_tokens == expected_hit
    assert not first.kv_cache_copy_ops
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    pools = [
        m.block_pool
        for m in managers
        if isinstance(m.kv_cache_spec, RBLNDeepseekV4WindowSpec)
    ]
    assert all(pool.get_num_free_blocks() == 32 for pool in pools)
    assert scheduler.kv_cache_manager.reset_prefix_cache()
    assert all(len(pool.cached_block_hash_to_block) == 0 for pool in pools)


@pytest.mark.parametrize("drafts", [0, 1, 3])
@pytest.mark.parametrize("prompt_length", [192, 193])
@pytest.mark.parametrize("pipeline_parallel_size", [1, 2])
def test_window_prefix_hit_inside_compressed_blocks(
    drafts, prompt_length, pipeline_parallel_size
):
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_rbln.platform import RblnPlatform
    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

    register_all_kvcache_specs(None)
    RblnPlatform.register_custom_kv_cache_specs(None)
    specs = [
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.uint8,
            tokens_per_state=ratio,
        )
        for block_size, ratio in [(64, 4), (256, 16)]
    ]
    window = RBLNDeepseekV4WindowSpec(
        num_state_slots=33,
        blocks_per_request=4,
        sliding_window=64,
        prefix_match_unit=32,
        block_size=32,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    specs.append(window)
    if drafts:
        specs.append(window)
    kv = make_kv_cache_config(specs, 64)
    kv.prefix_cache_retention_interval = 0
    scheduler = create_rbln_scheduler(
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_model_len=512,
        block_size=256,
        hash_block_size=32,
        enable_prefix_caching=True,
        kv_cache_config=kv,
        num_speculative_tokens=drafts or None,
        speculative_method="mtp",
        pipeline_parallel_size=pipeline_parallel_size,
    )
    prompt = list(range(prompt_length))
    traces = []
    for name in ("prime", "hit", "repeat"):
        request = make_request(
            name,
            prompt,
            32,
            max_tokens=80 if name == "prime" else 1,
            num_hash_lookahead_tokens=int(bool(drafts)),
        )
        scheduler.add_request(request)
        trace = []
        while request.request_id in scheduler.requests:
            output = scheduler.schedule()
            assert output.total_num_scheduled_tokens
            trace.append(output)
            if pipeline_parallel_size > 1:
                pool = scheduler.kv_cache_manager.block_pool
                for op in output.kv_cache_copy_ops:
                    if op.group_id < 2:
                        assert pool.blocks[op.src_block_id].ref_cnt > 0
                        assert pool.blocks[op.dst_block_id].ref_cnt > 1
            token = 700 if request.num_computed_tokens >= prompt_length else None
            if pipeline_parallel_size > 1 and name == "hit":
                scheduler.finish_requests(
                    request.request_id, RequestStatus.FINISHED_ABORTED
                )
                for op in output.kv_cache_copy_ops:
                    copy_pool = (
                        scheduler.kv_cache_manager.coordinator.single_type_managers[
                            op.group_id
                        ].block_pool
                    )
                    assert copy_pool.blocks[op.src_block_id].ref_cnt > 0
                    assert copy_pool.blocks[op.dst_block_id].ref_cnt > 0
            scheduler.update_from_output(
                output, make_model_runner_output(output, token)
            )
            assert len(trace) < 100
        traces.append(trace)
    for token in (700, 701):
        extension = make_request(
            f"extension-{token}",
            prompt + [token],
            32,
            num_hash_lookahead_tokens=int(bool(drafts)),
        )
        expected_extension = prompt_length // 32 * 32
        if drafts and token != 700 and prompt_length % 32 == 0:
            expected_extension -= 32
        assert (
            scheduler.kv_cache_manager.get_computed_blocks(extension)[1]
            == expected_extension
        )
    expected = (prompt_length - 1) // 32 * 32
    for trace in traces[1:]:
        first = trace[0]
        assert first.scheduled_new_reqs[0].num_computed_tokens == expected
        assert not first.kv_cache_block_copies
        by_group = {op.group_id: op for op in first.kv_cache_copy_ops}
        assert by_group[1].num_tokens == expected % 256
        if expected % 64:
            assert by_group[0].num_tokens == expected % 64
        assert all(gid < 2 for gid in by_group)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 63
    assert scheduler.kv_cache_manager.reset_prefix_cache()


@pytest.mark.parametrize("remote_tokens,scheduled,copies", [(64, 52, 0), (16, 100, 1)])
def test_window_partial_hit_yields_only_to_a_longer_remote_hit(
    remote_tokens, scheduled, copies
):
    # The local hit ends 16 tokens into a 64-token block, and the connector is
    # asked from the block boundary. A longer remote hit replaces the partial
    # block; a shorter one is dropped, so the tail copy and the load never overlap.
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs

    from vllm_rbln.platform import RblnPlatform
    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

    register_all_kvcache_specs(None)
    RblnPlatform.register_custom_kv_cache_specs(None)
    window = RBLNDeepseekV4WindowSpec(
        num_state_slots=33,
        blocks_per_request=4,
        sliding_window=32,
        prefix_match_unit=16,
        block_size=16,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.float32,
    )
    kv = make_kv_cache_config(
        [full_attention_spec(16), full_attention_spec(64), window], 64
    )
    kv.prefix_cache_retention_interval = 0
    sched = create_rbln_scheduler(
        max_num_seqs=2,
        max_num_batched_tokens=256,
        max_model_len=256,
        block_size=64,
        hash_block_size=16,
        enable_prefix_caching=True,
        kv_cache_config=kv,
        use_kv_connector=MockKVConfig(matched_tokens=remote_tokens),
    )
    # Kept running: the mock connector does not support HMA on finish.
    seed = make_request("seed", list(range(80)), 16, max_tokens=5)
    sched.add_request(seed)
    out = sched.schedule()
    sched.update_from_output(out, make_model_runner_output(out, 0))
    request = make_request("1", list(range(80)) + [900 + i for i in range(100)], 16)
    request.kv_transfer_params = {"do_remote_prefill": True}
    sched.add_request(request)
    assert sched.kv_cache_manager.get_computed_blocks(request)[1] == 80

    out = sched.schedule()
    assert out.num_scheduled_tokens == {"1": scheduled}
    assert len(out.kv_cache_copy_ops) == copies


@pytest.mark.parametrize("drafts", [0, 1, 3])
@pytest.mark.parametrize("max_tokens", [1, 2])
def test_single_request_window_pool_retains_both_mtp_replay_boundaries(
    drafts, max_tokens
):
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs

    from vllm_rbln.models.deepseek_v4.model import RBLNDeepseekV4WindowCache
    from vllm_rbln.platform import RblnPlatform

    register_all_kvcache_specs(None)
    RblnPlatform.register_custom_kv_cache_specs(None)
    config = SimpleNamespace(
        max_in_flight_tokens=16,
        speculative_config=SimpleNamespace(num_speculative_tokens=drafts)
        if drafts
        else None,
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            prefix_match_unit=16,
            prefix_cache_retention_interval=0,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=16),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=1)
        ),
    )
    window = RBLNDeepseekV4WindowCache.__new__(RBLNDeepseekV4WindowCache)
    torch.nn.Module.__init__(window)
    window.segment, window.block_size, window.width, window.dtype = (
        8,
        16,
        8,
        torch.float32,
    )
    states = [window.get_kv_cache_spec(config)] * (2 if drafts else 1)
    kv = make_kv_cache_config([full_attention_spec(16), *states], 64)
    kv.prefix_cache_retention_interval = 0
    scheduler = create_rbln_scheduler(
        max_num_seqs=1,
        max_num_batched_tokens=16,
        max_model_len=128,
        block_size=16,
        enable_prefix_caching=True,
        kv_cache_config=kv,
        num_speculative_tokens=drafts or None,
        speculative_method="mtp",
    )
    request = make_request(
        "prime",
        list(range(48)),
        16,
        max_tokens=max_tokens,
        num_hash_lookahead_tokens=int(bool(drafts)),
    )
    scheduler.add_request(request)
    while scheduler.requests:
        output = scheduler.schedule()
        token = 48 if request.num_computed_tokens >= 48 else None
        scheduler.update_from_output(output, make_model_runner_output(output, token))

    same = make_request(
        "same", list(range(48)), 16, num_hash_lookahead_tokens=int(bool(drafts))
    )
    longer = make_request(
        "longer", list(range(49)), 16, num_hash_lookahead_tokens=int(bool(drafts))
    )
    assert scheduler.kv_cache_manager.get_computed_blocks(same)[1] == 32
    assert scheduler.kv_cache_manager.get_computed_blocks(longer)[1] == 48
    different = make_request(
        "different",
        list(range(48)) + [99],
        16,
        num_hash_lookahead_tokens=int(bool(drafts)),
    )
    assert scheduler.kv_cache_manager.get_computed_blocks(different)[1] == (
        32 if drafts else 48
    )


@pytest.mark.parametrize("batch", [1, 16, 32])
@pytest.mark.parametrize("drafts", [0, 3])
@pytest.mark.parametrize("chunk", [512, 2048])
@pytest.mark.parametrize("retention", [0, 512, 2048])
def test_window_pools_admit_full_batches_through_prefill_and_rollback(
    batch, drafts, chunk, retention
):
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_rbln.models.deepseek_v4.model import RBLNDeepseekV4WindowCache
    from vllm_rbln.platform import RblnPlatform
    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowManager

    register_all_kvcache_specs(None)
    RblnPlatform.register_custom_kv_cache_specs(None)
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=18432),
        max_in_flight_tokens=chunk,
        speculative_config=SimpleNamespace(num_speculative_tokens=drafts),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            prefix_match_unit=128,
            prefix_cache_retention_interval=retention,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=batch, max_num_batched_tokens=chunk
        ),
    )
    specs = [
        MLAAttentionSpec(
            block_size=size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.uint8,
            tokens_per_state=ratio,
        )
        for size, ratio in [(2048, 4), (8192, 128)]
    ]
    for segment, size in [(8, 64), (128, 128)]:
        cache = RBLNDeepseekV4WindowCache.__new__(RBLNDeepseekV4WindowCache)
        torch.nn.Module.__init__(cache)
        cache.segment, cache.block_size, cache.width, cache.dtype = (
            segment,
            size,
            8,
            torch.float32,
        )
        specs.append(cache.get_kv_cache_spec(config))
    kv = make_kv_cache_config(specs, batch * 32 + 1)
    kv.prefix_cache_retention_interval = retention
    scheduler = create_rbln_scheduler(
        model="Qwen/Qwen3-0.6B",
        max_num_seqs=batch,
        max_num_batched_tokens=chunk,
        max_model_len=18432,
        block_size=8192,
        hash_block_size=64,
        enable_prefix_caching=True,
        kv_cache_config=kv,
        num_speculative_tokens=drafts or None,
        speculative_method="mtp",
    )
    pools = [
        m.block_pool
        for m in scheduler.kv_cache_manager.coordinator.single_type_managers
        if isinstance(m, RBLNDeepseekV4WindowManager)
    ]
    for round_id in range(2):
        for i in range(batch):
            scheduler.add_request(
                make_request(
                    f"{round_id}-{i}",
                    [i + 1] * 16384,
                    64,
                    max_tokens=1024,
                    num_hash_lookahead_tokens=int(bool(drafts)),
                )
            )
        steps = 0
        while scheduler.requests:
            output = scheduler.schedule()
            assert output.total_num_scheduled_tokens, (
                steps,
                scheduler.max_model_len,
                [
                    (r.num_computed_tokens, r.num_tokens)
                    for r in scheduler.requests.values()
                ],
                [p.get_num_free_blocks() for p in pools],
            )
            result = make_model_runner_output(output)
            for index, req_id in enumerate(result.req_ids):
                request = scheduler.requests[req_id]
                if request.num_computed_tokens >= request.num_prompt_tokens:
                    accepted = min(
                        steps % (drafts + 1),
                        len(output.scheduled_spec_decode_tokens.get(req_id, [])),
                    )
                    result.sampled_token_ids[index] = [700] * (accepted + 1)
            scheduler.update_from_output(output, result)
            for request in scheduler.requests.values():
                if request.num_computed_tokens >= request.num_prompt_tokens:
                    request.spec_token_ids = [700] * drafts
            steps += 1
            assert steps < 3000
        assert all(p.get_num_free_blocks() == len(p.blocks) - 1 for p in pools)
        if retention:
            for i in range(batch):
                boundaries = (
                    range(retention, 17408 - 1, retention)
                    if (batch, drafts, chunk) == (16, 3, 512)
                    else [16384 - retention]
                )
                history = [i + 1] * 16384 + [700] * 1024
                for boundary in boundaries:
                    sibling = make_request(
                        f"interior-{round_id}-{i}",
                        history[: boundary + int(bool(drafts))] + [701] * 129,
                        64,
                        num_hash_lookahead_tokens=int(bool(drafts)),
                    )
                    assert (
                        scheduler.kv_cache_manager.get_computed_blocks(sibling)[1]
                        == boundary
                    )
    assert scheduler.kv_cache_manager.reset_prefix_cache()


@pytest.mark.parametrize("interrupt_scheduling", [False, True])
def test_eviction_snapshot_defers_hits_only_within_its_scope(interrupt_scheduling):
    request = make_request("cached", list(range(8)), 16, mm_features=[image_at(0, 2)])
    replacement = make_request(
        "replacement", list(range(8)), 16, mm_features=[image_at(2, 2)]
    )
    manager = RBLNEncoderCacheManager(cache_size=2)
    manager.allocate(request, 0)
    manager.free(request)

    try:
        with manager.eviction_snapshot(request):
            assert manager.can_allocate(replacement, 0, 16, 0)
            manager.allocate(replacement, 0)
            manager.free(replacement)
            assert not manager.can_allocate(request, 0, 16, 0)
            if interrupt_scheduling:
                raise RuntimeError("scheduling interrupted")
    except RuntimeError as error:
        assert interrupt_scheduling
        assert str(error) == "scheduling interrupted"

    assert manager.can_allocate(request, 0, 16, 0)


class TestSchedulerInit:
    def test_null_block_off_null_block_id_is_refused(self, monkeypatch):
        # The sparse-attention ops write to NULL_BLOCK_ID; a pool that reserves
        # another block must stop the scheduler from starting.
        monkeypatch.setattr(rbln_scheduler, "NULL_BLOCK_ID", NULL_BLOCK_ID + 1)
        with pytest.raises(RuntimeError, match="null block"):
            create_rbln_scheduler()

    def test_a_prefix_replay_group_is_refused(self):
        from vllm.v1.kv_cache_interface import (
            KVCacheConfig,
            KVCacheGroupSpec,
            SlidingWindowMLASpec,
        )

        spec = SlidingWindowMLASpec(
            block_size=16,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float32,
            sliding_window=32,
            bounded_replay=True,
        )
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["swa"], spec)],
        )
        with pytest.raises(NotImplementedError, match="prefix replay"):
            create_rbln_scheduler(block_size=16, kv_cache_config=config)

    def test_deferred_async_loads_are_refused(self):
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

        # A consumer with several batches in flight defers block frees; a
        # HiSparse pool then defers its async loads as well.
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["layer"], full_attention_spec(16))],
            hisparse_host_num_blocks=64,
        )
        with pytest.raises(NotImplementedError, match="HiSparse"):
            create_rbln_scheduler(
                block_size=16,
                pipeline_parallel_size=2,
                use_kv_connector=MockKVConfig(),
                kv_cache_config=config,
            )

    @pytest.mark.usefixtures("cr13")
    def test_sub_block_caching_enabled_uses_rbln_manager(self):
        # prefix caching + eligible config + sub_block_size -> RBLNKVCacheManager.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            max_num_batched_tokens=16,
            max_model_len=8192,
            sub_block_size=8,
        )
        assert isinstance(sched.kv_cache_manager, RBLNKVCacheManager)

    def test_sub_block_size_defaults_to_max_num_batched_tokens(self):
        # enable_sub_block_cache is on by default, so with no explicit
        # sub_block_size the scheduler uses max_num_batched_tokens.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=1024,
            max_num_batched_tokens=128,
            max_model_len=2048,
        )
        assert isinstance(sched.kv_cache_manager, RBLNKVCacheManager)
        assert sched.kv_cache_manager.sub_block_size == 128

    def test_sub_block_size_defaults_to_the_prefill_chunk_below_the_budget(self):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=1024,
            max_num_batched_tokens=128,
            max_model_len=2048,
            additional_config={"prefill_chunk_size": 64},
        )
        assert isinstance(sched.kv_cache_manager, RBLNKVCacheManager)
        assert sched.kv_cache_manager.sub_block_size == 64

    @pytest.mark.usefixtures("cr13")
    def test_additional_config_sets_the_sub_block_size(self):
        # RBLNConfig.sub_block_size decouples the sub-block from the chunk.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=1024,
            max_num_batched_tokens=128,
            max_model_len=2048,
            additional_config={"sub_block_size": 64},
        )
        assert sched.kv_cache_manager.sub_block_size == 64

    def test_additional_config_turns_sub_block_caching_off(self):
        # Eligible otherwise, so the plain manager is the option's doing.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=1024,
            max_num_batched_tokens=128,
            max_model_len=2048,
            additional_config={"enable_sub_block_cache": False},
        )
        assert not isinstance(sched.kv_cache_manager, RBLNKVCacheManager)

    def test_sub_block_manager_hashes_at_the_engine_hash_block_size(self):
        # Mixed group block sizes: the engine hashes requests at the gcd and
        # schedules at the lcm, and the manager must be told the gcd.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=2048,
            hash_block_size=1024,
            max_num_batched_tokens=128,
            max_model_len=4096,
            kv_cache_config=make_kv_cache_config(
                [full_attention_spec(2048), sliding_window_spec(1024, 1024)],
                num_blocks=64,
            ),
        )
        assert isinstance(sched.kv_cache_manager, RBLNKVCacheManager)

    def test_sub_block_manager_admits_what_the_sliding_window_recycles(self):
        # The pool holds the prompt's full-attention blocks plus the few a
        # sliding window keeps, not a second full-length copy of the prompt.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=2048,
            kv_cache_config=make_kv_cache_config(
                [full_attention_spec(16), sliding_window_spec(16, 16)],
                num_blocks=32,
            ),
        )
        assert isinstance(sched.kv_cache_manager, RBLNKVCacheManager)
        sched.add_request(make_request("0", list(range(320)), 16))
        assert sched.schedule().num_scheduled_tokens == {"0": 16}

    def test_disabled_falls_back_to_base_manager(self):
        # prefix caching off -> plain KVCacheManager.
        sched = create_rbln_scheduler(enable_prefix_caching=False)
        assert not isinstance(sched.kv_cache_manager, RBLNKVCacheManager)

    def test_sub_block_size_above_token_budget_is_rejected(self):
        with pytest.raises(ValueError, match="block_size=512, prefill_chunk_size=128"):
            create_rbln_scheduler(
                enable_prefix_caching=True,
                block_size=512,
                max_num_batched_tokens=128,
                max_model_len=128,
                sub_block_size=256,
            )

    def test_equal_block_and_sub_block_size_is_rejected(self):
        # sub_block_size == block_size leaves no sub-block to match, and the
        # size was asked for, so it is refused rather than dropped.
        with pytest.raises(ValueError, match="not one this KV cache can hold"):
            create_rbln_scheduler(
                enable_prefix_caching=True,
                block_size=128,
                max_num_batched_tokens=128,
                max_model_len=128,
                sub_block_size=128,
            )


class TestPendingRunnerBlockDeltas:
    @staticmethod
    def _scheduled_delta(sched, req):
        # A real non-empty KVCacheBlocks for a scheduled request.
        sched.add_request(req)
        sched.schedule()
        return sched.kv_cache_manager.get_blocks(req.request_id)

    def test_add_none_or_empty_is_noop(self):
        # None or an all-empty delta is not stored.
        sched = create_rbln_scheduler()
        sched._add_pending_runner_block_delta("x", None)
        sched._add_pending_runner_block_delta(
            "x", sched.kv_cache_manager.empty_kv_cache_blocks
        )
        assert "x" not in sched._pending_runner_block_deltas

    def test_add_stores_nonempty_delta(self):
        # A non-empty delta is stored under the request id.
        sched = create_rbln_scheduler()
        delta = self._scheduled_delta(sched, create_requests(1, num_tokens=10)[0])
        assert any(len(g) > 0 for g in delta.get_block_ids())
        sched._add_pending_runner_block_delta("k", delta)
        assert "k" in sched._pending_runner_block_deltas

    def test_add_accumulates_existing(self):
        # Adding twice accumulates (prev + new).
        sched = create_rbln_scheduler()
        delta = self._scheduled_delta(sched, create_requests(1, num_tokens=10)[0])
        single = sum(len(g) for g in delta.get_block_ids())
        assert single > 0
        sched._add_pending_runner_block_delta("k", delta)
        sched._add_pending_runner_block_delta("k", delta)
        stored = sched._pending_runner_block_deltas["k"]
        assert sum(len(g) for g in stored.get_block_ids()) == 2 * single

    def test_drain_attaches_to_cached_reqs_and_pops(self):
        # drain prepends the pending delta to req_to_new_blocks and pops it: the
        # runner appends the step's blocks after the ones it never received.
        sched = create_rbln_scheduler(max_num_seqs=4)
        req, other = create_requests(2, num_tokens=10)
        pending = self._scheduled_delta(sched, req)
        new = self._scheduled_delta(sched, other)
        sched._add_pending_runner_block_delta(req.request_id, pending)
        req_to_new_blocks = {req.request_id: new}
        sched._drain_pending_runner_block_deltas([req], req_to_new_blocks)
        assert req.request_id not in sched._pending_runner_block_deltas
        assert req_to_new_blocks[req.request_id].get_block_ids() == tuple(
            p + n for p, n in zip(pending.get_block_ids(), new.get_block_ids())
        )


class TestUpdateFromOutput:
    @pytest.mark.usefixtures("cr13")
    @pytest.mark.parametrize("async_scheduling", [False, True])
    @pytest.mark.parametrize("async_load", [False, True])
    def test_connector_loaded_prefix_events_survive_scheduling_ahead(
        self, monkeypatch, async_scheduling, async_load
    ):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            enable_kv_cache_events=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=128,
            async_scheduling=async_scheduling,
            use_kv_connector=MockKVConfig(matched_tokens=32, is_async=async_load),
        )
        published: list[KVEventBatch] = []
        monkeypatch.setattr(sched.kv_event_publisher, "publish", published.append)
        request = make_request("remote", list(range(40)), 16)
        request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)
        out = sched.schedule()
        if async_load:
            assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            assert out.total_num_scheduled_tokens == 0
            sched.update_from_output(
                out,
                make_model_runner_output(out, finished_recving={request.request_id}),
            )
            out = sched.schedule()
        assert out.num_scheduled_tokens[request.request_id] == 8
        if async_scheduling:
            ahead = sched.schedule()
            assert ahead.num_scheduled_tokens[request.request_id] > 0
        sched.update_from_output(out, make_model_runner_output(out, 1))
        if async_scheduling:
            sched.update_from_output(ahead, make_model_runner_output(ahead, 2))
        events = [e for batch in published for e in batch.events]
        events.extend(sched.kv_cache_manager.take_events())
        stored = [e for e in events if isinstance(e, BlockStored)]
        assert [t for e in stored for t in e.token_ids] == list(range(40))

    @pytest.mark.usefixtures("cr13")
    def test_preempted_remote_request_reannounces_after_cache_reset(self):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            enable_kv_cache_events=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=128,
            use_kv_connector=MockKVConfig(matched_tokens=32),
        )
        request = make_request("remote", list(range(40)), 16)
        request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 1))
        manager = sched.kv_cache_manager
        initial = [e for e in manager.take_events() if isinstance(e, BlockStored)]
        assert [t for e in initial for t in e.token_ids] == list(range(40))

        sched.running.remove(request)
        sched._preempt_request(request, 0.0)
        assert request.status == RequestStatus.PREEMPTED
        assert manager.reset_prefix_cache()
        manager.take_events()

        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 2))

        restored = [e for e in manager.take_events() if isinstance(e, BlockStored)]
        assert [t for e in restored for t in e.token_ids] == list(range(40))
        assert [h for e in restored for h in e.block_hashes] == [
            h for e in initial for h in e.block_hashes
        ]

    def test_asserts_rbln_scheduler_output(self):
        # A non-RBLNSchedulerOutput trips the assert on the first line.
        sched = create_rbln_scheduler()
        with pytest.raises(AssertionError):
            sched.update_from_output(object(), None)

    @pytest.mark.usefixtures("cr13")
    def test_calls_do_pending_indexing_with_rbln_manager(self):
        # With the RBLN manager, update_from_output runs sub-block indexing so
        # the full block's sub-blocks land in the index.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            max_num_batched_tokens=16,
            max_model_len=8192,
            sub_block_size=8,
        )
        req = create_requests(1, num_tokens=16, block_size=16)[0]
        sched.add_request(req)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 1))
        idx = sched.kv_cache_manager._group_infos[0].sub_block_index
        assert len(idx._block_hashes) > 0

    def test_non_rbln_manager_skips_sub_block_steps(self):
        # With a plain manager, update_from_output completes without touching the
        # sub-block machinery.
        sched = create_rbln_scheduler(enable_prefix_caching=False)
        req = create_requests(1, num_tokens=10)[0]
        sched.add_request(req)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 1))
        assert not isinstance(sched.kv_cache_manager, RBLNKVCacheManager)


@pytest.mark.usefixtures("cr13")
class TestSubBlockIndexAfterSpecDecodeStop:
    # A request whose last decode step accepts drafts past its stop. Upstream
    # trims num_computed_tokens to the tokens the stop keeps, so the step ends
    # inside block 1 and free gives that block its synthetic hash, as a step
    # without drafts does.
    _BS = 16
    _SUB = 4
    _PROMPT = list(range(1000, 1024))  # one full block and 8 tokens
    _PROBE = list(range(2000, 2009))  # two sub-blocks and one token
    _FILLER = list(range(4000, 4009))

    def _scheduler(self):
        return create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=self._BS,
            max_num_batched_tokens=self._BS,
            sub_block_size=self._SUB,
            max_model_len=128,
            num_blocks=20,
            num_speculative_tokens=3,
        )

    @staticmethod
    def _step(sched, sampled=None, spec=None):
        for req_id, ids in (spec or {}).items():
            sched.requests[req_id].spec_token_ids = list(ids)
        out = sched.schedule()
        req_ids = list(out.num_scheduled_tokens)
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[list((sampled or {}).get(r, [])) for r in req_ids],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        return out

    def _run_long_request(self, sched, *, last_step_spec):
        # Prefill in two chunks, then one decode step with 3 drafts all accepted
        # (computed 28, 3 sub-blocks of block 1 indexed), then the last step.
        req = make_request("long", self._PROMPT, self._BS, max_tokens=6)
        sched.add_request(req)
        self._step(sched)
        self._step(sched, sampled={"long": [7]})
        self._step(sched, sampled={"long": [7] * 4}, spec={"long": [7] * 3})
        block1 = sched.kv_cache_manager.coordinator.get_blocks("long")[0][1]
        n = len(last_step_spec)
        self._step(
            sched, sampled={"long": [7] * (n + 1)}, spec={"long": last_step_spec}
        )
        assert req.is_finished()
        return req, block1

    def _run_probe(self, sched, req_id, tokens=None):
        tokens = self._PROBE if tokens is None else tokens
        sched.add_request(make_request(req_id, tokens, self._BS, max_tokens=1))
        out = self._step(sched, sampled={req_id: [7]})
        return out.scheduled_new_reqs[0].block_ids[0][0]

    def test_probe_after_the_long_request_matches(self):
        sched = self._scheduler()
        self._run_long_request(sched, last_step_spec=[7] * 3)
        # The block past the boundary went back to the queue head after block 1.
        self._run_probe(sched, "filler", self._FILLER)
        self._run_probe(sched, "probe")
        repeat = make_request("repeat", self._PROBE, self._BS, max_tokens=1)
        match = sched.kv_cache_manager.get_computed_blocks_sub_block(repeat, 0)
        assert match is not None and match.num_tokens == 2 * self._SUB
        sched.kv_cache_manager.release_sub_block_match(match)

    def test_old_prefix_does_not_match_a_block_overwritten_by_the_probe(self):
        sched = self._scheduler()
        self._run_long_request(sched, last_step_spec=[7] * 3)
        self._run_probe(sched, "filler", self._FILLER)
        probe_block = self._run_probe(sched, "probe")
        query = make_request("old", self._PROMPT[: 16 + 12] + [3000] * 4, self._BS)
        m = sched.kv_cache_manager
        _, num_computed, _ = m.get_computed_blocks(query)
        match = m.get_computed_blocks_sub_block(query, num_computed)
        if match is not None:
            src = match.group_matches[0].src_block.block_id
            m.release_sub_block_match(match)
            assert src != probe_block, "matched KV the probe overwrote"

    def test_without_overshoot_the_probe_matches(self):
        # Control: the last step schedules no drafts, so num_computed_tokens stops
        # inside block 1 and free gives it the synthetic hash.
        sched = self._scheduler()
        req, _ = self._run_long_request(sched, last_step_spec=[])
        assert req.num_computed_tokens == req.num_tokens - 1
        self._run_probe(sched, "filler", self._FILLER)
        self._run_probe(sched, "probe")
        repeat = make_request("repeat", self._PROBE, self._BS, max_tokens=1)
        match = sched.kv_cache_manager.get_computed_blocks_sub_block(repeat, 0)
        assert match is not None and match.num_tokens == 2 * self._SUB
        sched.kv_cache_manager.release_sub_block_match(match)


# The `False` row is `disable_eagle_block_drop`; n-gram stands in for EAGLE/MTP.
@pytest.mark.usefixtures("cr13")
@pytest.mark.parametrize(("drops_eagle_block", "hit"), [(True, 16), (False, 32)])
def test_sub_block_manager_drops_the_last_hit_block_only_with_the_eagle_drop(
    monkeypatch, drops_eagle_block, hit
):
    from vllm.config import SpeculativeConfig

    monkeypatch.setattr(SpeculativeConfig, "use_eagle", lambda self: True)
    monkeypatch.setattr(
        SpeculativeConfig, "use_eagle_block_drop", lambda self: drops_eagle_block
    )
    sched = create_rbln_scheduler(
        enable_prefix_caching=True,
        block_size=16,
        max_num_batched_tokens=16,
        sub_block_size=4,
        max_model_len=128,
        num_speculative_tokens=1,
    )
    assert isinstance(sched.kv_cache_manager, RBLNKVCacheManager)
    sched.add_request(make_request("a", list(range(1000, 1040)), 16, max_tokens=1))
    step = TestSubBlockIndexAfterSpecDecodeStop._step
    step(sched)
    step(sched)
    step(sched, sampled={"a": [7]})
    query = make_request("b", list(range(1000, 1032)) + [3000] * 8, 16)
    _, num_computed, _ = sched.kv_cache_manager.get_computed_blocks(query)
    assert num_computed == hit


@pytest.mark.usefixtures("cr13")
class TestTrySubBlockMatch:
    @staticmethod
    def _seeded_scheduler():
        # RBLN manager seeded (via its own prefill flow) with a cached block
        # whose first sub-block a query request will share.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=128,
        )
        m = sched.kv_cache_manager
        seed = make_request("seed", list(range(16)), 16)
        prefill_request(m, seed)
        m.free(seed)
        return sched

    def test_no_rbln_manager_returns_none(self):
        sched = create_rbln_scheduler(enable_prefix_caching=False)
        req = create_requests(1)[0]
        assert sched._try_sub_block_match(req, 0, 0) == (None, 0)

    def test_match_wins_on_ge_connector_tokens(self):
        # match.num_tokens >= external -> match wins (ties favor local copy).
        sched = self._seeded_scheduler()
        query = make_request("q", list(range(8)) + [100] * 16, 16)
        _, local, _ = sched.kv_cache_manager.get_computed_blocks(query)
        match, n = sched._try_sub_block_match(query, local, 8)
        assert match is not None
        assert n == 8
        sched.kv_cache_manager.release_sub_block_match(match)

    def test_connector_better_releases_and_returns_none(self):
        # external > match -> the match is released and (None, 0) returned.
        sched = self._seeded_scheduler()
        query = make_request("q", list(range(8)) + [100] * 16, 16)
        pool = sched.kv_cache_manager.block_pool
        _, local, _ = sched.kv_cache_manager.get_computed_blocks(query)
        num_free = pool.get_num_free_blocks()
        assert sched._try_sub_block_match(query, local, 12) == (None, 0)
        # The match pinned the donor block; releasing it frees the block again.
        assert pool.get_num_free_blocks() == num_free

    def test_no_match_returns_none(self):
        # No sub-block match at all -> (None, 0).
        sched = self._seeded_scheduler()
        query = make_request("q", [500] * 16, 16)
        _, local, _ = sched.kv_cache_manager.get_computed_blocks(query)
        assert sched._try_sub_block_match(query, local, 0) == (None, 0)


class TestIsPrefill:
    def test_is_prefill_boundary(self):
        # num_computed < num_tokens - 1 is prefill; the last-token point is not.
        req = create_requests(1, num_tokens=10)[0]
        req.num_computed_tokens = 5
        assert is_prefill(req, strict_kv_producer=False, pooling=False)
        req.num_computed_tokens = req.num_tokens - 1
        assert not is_prefill(req, strict_kv_producer=False, pooling=False)

    def test_is_prefill_boundary_on_a_strict_producer(self):
        # A producer has no decode graph, so the last-token point is a prefill
        # too; only a fully computed request is left on the decode side.
        req = create_requests(1, num_tokens=10)[0]
        req.num_computed_tokens = req.num_tokens - 1
        assert is_prefill(req, strict_kv_producer=True, pooling=False)
        req.num_computed_tokens = req.num_tokens
        assert not is_prefill(req, strict_kv_producer=True, pooling=False)

    def test_a_one_token_prompt_runs_alone_as_a_prefill(self):
        sched = create_rbln_scheduler(max_num_seqs=4, block_size=16, num_blocks=10000)
        advance_to_decode(sched, make_request("long", list(range(10)), 16))
        sched.add_request(make_request("one", [5], 16))

        out = sched.schedule()

        assert list(out.num_scheduled_tokens) == ["one"]
        assert step_is_prefill(out, strict_kv_producer=False, pooling=False)


class TestScheduleBasic:
    @pytest.mark.parametrize("policy", ["fcfs", "priority"])
    def test_kv_holder_runs_before_blockless_request_under_kv_pressure(self, policy):
        sched = create_rbln_scheduler(
            policy=policy,
            num_blocks=6,
            block_size=64,
            max_num_batched_tokens=64,
            max_model_len=512,
            use_kv_connector=MockKVConfig(matched_tokens=192, is_async=True),
        )
        local = create_requests(
            1,
            req_ids=["local"],
            num_tokens=256,
            block_size=64,
            max_tokens=1,
            priority=0,
        )[0]
        remote = create_requests(
            1,
            req_ids=["remote"],
            num_tokens=192,
            block_size=64,
            max_tokens=1,
            priority=10,
        )[0]
        local.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        remote.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(local)
        sched.add_request(remote)

        output = sched.schedule()
        assert output.total_num_scheduled_tokens == 0
        assert list(sched.waiting) == [local]
        assert list(sched.kv_holding_waiting) == [remote]
        assert sched.deferred_waiting == {local, remote}
        pool = sched.kv_cache_manager.block_pool
        assert pool.get_num_free_blocks() < 4

        local.status = RequestStatus.WAITING
        sched.update_from_output(
            output, make_model_runner_output(output, finished_recving={"remote"})
        )
        output = sched.schedule()
        assert output.num_scheduled_tokens == {"remote": 1}
        assert remote not in sched.deferred_waiting
        sched.update_from_output(output, make_model_runner_output(output, 1))

        output = sched.schedule()
        assert output.num_scheduled_tokens == {"local": 64}
        assert not sched.deferred_waiting
        sched.update_from_output(output, make_model_runner_output(output, 1))
        _drain(sched)
        assert sched.get_num_unfinished_requests() == 0
        assert pool.get_num_free_blocks() == 5

    @pytest.mark.parametrize("receive_complete", [False, True])
    def test_aborting_deferred_remote_load_cleans_up_queues(self, receive_complete):
        sched = create_rbln_scheduler(
            use_kv_connector=MockKVConfig(matched_tokens=16, is_async=True)
        )
        request = create_requests(1, num_tokens=16)[0]
        request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)
        output = sched.schedule()
        assert request in sched.kv_holding_waiting
        assert request in sched.deferred_waiting
        if receive_complete:
            sched.update_from_output(
                output,
                make_model_runner_output(output, finished_recving={request.request_id}),
            )

        sched.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

        assert not sched.kv_holding_waiting
        assert not sched.deferred_waiting
        assert sched.get_request_counts() == (0, 0)
        stats = sched.make_stats()
        assert stats.num_skipped_waiting_reqs == 0

    def test_pending_kv_lookup_stays_in_blockless_waiting_queue(self, monkeypatch):
        sched = create_rbln_scheduler(use_kv_connector=MockKVConfig())
        request = create_requests(1)[0]
        sched.add_request(request)
        monkeypatch.setattr(
            sched.connector, "get_num_new_matched_tokens", lambda *args: (None, False)
        )

        assert sched.schedule().total_num_scheduled_tokens == 0
        assert list(sched.waiting) == [request]
        assert not sched.kv_holding_waiting
        stats = sched.make_stats()
        assert stats.num_waiting_reqs == 0
        assert stats.num_skipped_waiting_reqs == 1

        monkeypatch.setattr(
            sched.connector, "get_num_new_matched_tokens", lambda *args: (0, False)
        )
        assert sched.schedule().num_scheduled_tokens == {request.request_id: 10}
        assert not sched.deferred_waiting

    @pytest.mark.usefixtures("cr13")
    @pytest.mark.parametrize("sub_block", [False, True])
    @pytest.mark.parametrize("preempted", [False, True])
    def test_prefix_cache_stats_recorded_once_at_admission(
        self, monkeypatch, sub_block, preempted
    ):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            max_num_batched_tokens=16,
            max_model_len=128,
            sub_block_size=8 if sub_block else None,
            additional_config={"enable_sub_block_cache": sub_block},
        )
        seed = make_request("seed", list(range(32)), 16, max_tokens=1)
        sched.add_request(seed)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out))
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 1))
        assert seed.is_finished()
        manager = sched.kv_cache_manager
        manager.make_prefix_cache_stats()

        query = make_request("query", list(range(24)) + [100] * 16, 16)
        if preempted:
            query.status = RequestStatus.PREEMPTED
            query.num_preemptions = 1
        sched.add_request(query)
        with monkeypatch.context() as patch:
            patch.setattr(manager, "allocate_slots", lambda *args, **kwargs: None)
            assert not sched.schedule().num_scheduled_tokens
            assert manager.make_prefix_cache_stats() == PrefixCacheStats()

        out = sched.schedule()
        assert query.request_id in out.num_scheduled_tokens
        hits = 24 if sub_block else 16
        if preempted:
            expected = PrefixCacheStats(
                preempted_requests=1,
                preempted_queries=query.num_tokens,
                preempted_hits=hits,
            )
        else:
            expected = PrefixCacheStats(requests=1, queries=query.num_tokens, hits=hits)
        assert manager.make_prefix_cache_stats() == expected

    def test_admits_and_counts_tokens(self):
        # add -> schedule returns RBLNSchedulerOutput scheduling one prefill with
        # the exact prompt length (also smokes the ported schedule() on 0.22.0).
        sched = create_rbln_scheduler()
        reqs = create_requests(3, num_tokens=10)
        for r in reqs:
            sched.add_request(r)
        out = sched.schedule()
        assert isinstance(out, RBLNSchedulerOutput)
        assert len(out.scheduled_new_reqs) == 1
        _, n = next(iter(out.num_scheduled_tokens.items()))
        assert n == 10

    def test_waiting_running_transition(self):
        # The scheduled request moves to running; the rest stay waiting.
        sched = create_rbln_scheduler()
        for r in create_requests(3, num_tokens=10):
            sched.add_request(r)
        sched.schedule()
        assert len(sched.running) == 1
        assert len(sched.waiting) == 2

    def test_chunked_prefill_across_steps(self):
        # A prompt longer than max_num_batched_tokens is chunked across steps.
        sched = create_rbln_scheduler(max_num_batched_tokens=256, block_size=256)
        req = create_requests(1, num_tokens=500)[0]
        sched.add_request(req)
        out = sched.schedule()
        assert out.num_scheduled_tokens[req.request_id] == 256
        sched.update_from_output(out, make_model_runner_output(out))
        out = sched.schedule()
        assert out.num_scheduled_tokens[req.request_id] == 244
        sched.update_from_output(out, make_model_runner_output(out, 0))
        out = sched.schedule()
        assert out.num_scheduled_tokens[req.request_id] == 1


class TestSchedulePrefillBatchLimit:
    def test_only_one_prefill_per_step(self):
        # RBLN difference: at most one prefill scheduled per step.
        sched = create_rbln_scheduler()
        for r in create_requests(5, num_tokens=10):
            sched.add_request(r)
        out = sched.schedule()
        assert len(out.scheduled_new_reqs) == 1
        assert len(out.num_scheduled_tokens) == 1


class TestScheduleNoMixedBatching:
    def test_prefill_evicts_running_decode(self):
        # RBLN difference: a new prefill evicts running decodes (no mixing).
        sched = create_rbln_scheduler(
            max_num_batched_tokens=128, block_size=128, num_blocks=10000
        )
        req_a = create_requests(1, num_tokens=64, req_ids=["A"])[0]
        advance_to_decode(sched, req_a)
        req_b = create_requests(1, num_tokens=64, req_ids=["B"])[0]
        sched.add_request(req_b)
        out = sched.schedule()
        assert len(out.scheduled_new_reqs) == 1
        assert req_a.request_id not in out.num_scheduled_tokens
        assert req_b.request_id in out.num_scheduled_tokens

    def test_a_prefill_waits_behind_a_decode_ready_resume(self):
        # A's prefix hit on resume leaves it one token short, so it rejoins
        # the decodes; the eviction cannot reach it, so B's prefill waits.
        sched = create_rbln_scheduler(
            max_num_seqs=4, block_size=16, num_blocks=100, enable_prefix_caching=True
        )
        req_a = make_request("A", list(range(16)), 16, max_tokens=8)
        advance_to_decode(sched, req_a)
        sched.running.remove(req_a)
        sched._preempt_request(req_a, 0.0)
        sched.add_request(make_request("B", list(range(100, 132)), 16))

        out = sched.schedule()

        assert out.num_scheduled_tokens == {"A": 1}

    def test_an_evicted_decode_keeps_its_drafts(self):
        sched = create_rbln_scheduler(
            max_num_batched_tokens=128,
            block_size=128,
            num_blocks=10000,
            num_speculative_tokens=3,
        )
        req_a = create_requests(1, num_tokens=64, req_ids=["A"])[0]
        advance_to_decode(sched, req_a)
        req_a.spec_token_ids = [1, 2, 3]
        sched.add_request(create_requests(1, num_tokens=64, req_ids=["B"])[0])

        out = sched.schedule()

        assert list(out.num_scheduled_tokens) == ["B"]
        assert req_a.spec_token_ids == [1, 2, 3]


class TestScheduleDecodeBatchLimit:
    def test_decode_batch_capped_by_pipeline_parallel(self):
        # Per-step decode batch is capped at max_num_seqs // pp_size, and the
        # shared budget also gates waiting-loop admissions. With max_num_seqs=4,
        # pp=2 (cap 2), advancing 4 requests one step at a time: the 4th's prefill
        # is held while two decodes saturate the step, so running settles at 3.
        sched = create_rbln_scheduler(
            max_num_seqs=4,
            pipeline_parallel_size=2,
            block_size=16,
            num_blocks=10000,
        )
        for r in create_requests(4, num_tokens=10, req_ids=["A", "B", "C", "D"]):
            advance_to_decode(sched, r)
        assert len(sched.running) == 3
        out = sched.schedule()
        # cap = max_num_seqs // pp = 2.
        assert len(out.num_scheduled_tokens) == 2

    def test_prefill_held_by_cap_is_not_starved(self):
        # A prefill held behind a saturated decode cap still enters within a
        # bounded number of steps: the gate holds it for a step, not forever,
        # because running decodes drain and free slots.
        sched = create_rbln_scheduler(
            max_num_seqs=4,
            pipeline_parallel_size=2,
            block_size=16,
            num_blocks=10000,
        )
        # Saturate the per-step decode cap (max_num_seqs // pp = 2).
        for r in create_requests(2, num_tokens=10, req_ids=["A", "B"]):
            advance_to_decode(sched, r)
        # A fresh prefill arrives while the cap is saturated.
        sched.add_request(create_requests(1, num_tokens=10, req_ids=["C"])[0])

        scheduled = set()

        def check(out):
            # Never mixed and never over the cap.
            assert len(out.num_scheduled_tokens) <= 2
            scheduled.update(out.num_scheduled_tokens)

        _drain(sched, per_step=check)
        # The held prefill was admitted and every request drained to completion.
        assert "C" in scheduled
        assert not sched.requests


class TestSchedulePrefillAllocation:
    def test_prefill_not_scheduled_when_full_prompt_cannot_fit(self):
        # KV is reserved for the whole prompt: 500 tokens need 4 blocks and only
        # 3 are usable, so nothing is scheduled even though one chunk would fit.
        sched = create_rbln_scheduler(
            max_num_batched_tokens=128, block_size=128, num_blocks=4
        )
        req = create_requests(1, num_tokens=500, block_size=128)[0]
        sched.add_request(req)
        out = sched.schedule()
        assert req.request_id not in out.num_scheduled_tokens
        # With ample blocks the same request schedules its first full chunk.
        sched2 = create_rbln_scheduler(
            max_num_batched_tokens=128, block_size=128, num_blocks=10000
        )
        req2 = create_requests(1, num_tokens=500, block_size=128)[0]
        sched2.add_request(req2)
        out2 = sched2.schedule()
        assert out2.num_scheduled_tokens[req2.request_id] == 128

    def test_new_prefill_uses_full_budget_when_decode_running(self):
        # The new prefill evicts the running decode and recovers the full budget,
        # so its first chunk is max_num_batched_tokens, not budget-minus-decode.
        max_num_batched_tokens = 128
        sched = create_rbln_scheduler(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=4,
            block_size=128,
            num_blocks=10000,
        )
        req_a = create_requests(1, num_tokens=64, req_ids=["A"])[0]
        advance_to_decode(sched, req_a)
        req_b = create_requests(1, num_tokens=500, req_ids=["B"])[0]
        sched.add_request(req_b)
        out = sched.schedule()
        assert req_a.request_id not in out.num_scheduled_tokens
        assert out.num_scheduled_tokens[req_b.request_id] == max_num_batched_tokens

    def test_prefill_chunks_are_capped_at_the_prefill_chunk_size(self):
        # The step budget stays 128; the prefill graph is compiled at 64.
        sched = create_rbln_scheduler(
            max_num_batched_tokens=128,
            max_model_len=256,
            block_size=128,
            num_blocks=10000,
            additional_config={"prefill_chunk_size": 64},
        )
        req = create_requests(1, num_tokens=200, block_size=128)[0]
        sched.add_request(req)
        chunks = []
        while req.num_computed_tokens < 200:
            out = sched.schedule()
            chunks.append(out.num_scheduled_tokens[req.request_id])
            sched.update_from_output(out, make_model_runner_output(out))
        assert chunks == [64, 64, 64, 8]

    def test_a_prompt_logprobs_request_computes_what_the_connector_holds(self):
        # Prompt logprobs need every prompt position computed in this engine.
        sched = create_rbln_scheduler(
            max_num_batched_tokens=64,
            max_model_len=64,
            use_kv_connector=MockKVConfig(matched_tokens=32),
        )
        request = make_request("0", list(range(40)), 16, prompt_logprobs=1)
        request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)

        assert sched.schedule().num_scheduled_tokens == {"0": 40}

    @staticmethod
    def _prefill_chunks(sched, request):
        sched.add_request(request)
        chunks = []
        while request.num_computed_tokens < request.num_prompt_tokens:
            out = sched.schedule()
            chunks.append(out.num_scheduled_tokens[request.request_id])
            sched.update_from_output(out, make_model_runner_output(out))
        return chunks

    def test_running_chunks_leave_the_mtp_prefill_lookahead_whole(self):
        # Multi-module MTP reads the next num_prefill_lookahead prompt tokens at
        # a chunk boundary, so the second chunk stops three tokens short.
        sched = create_rbln_scheduler(max_num_batched_tokens=16, max_model_len=64)
        sched.num_prefill_lookahead = 3

        chunks = self._prefill_chunks(sched, make_request("0", list(range(34)), 16))
        assert chunks == [16, 15, 3]

    def test_mamba_chunks_end_on_blocks_under_encoder_caps(self):
        # The encoder budget stops a chunk before the next image; the Mamba
        # split runs after it and pulls the end back to a block boundary.
        sched = create_rbln_scheduler(max_num_batched_tokens=32, max_model_len=128)
        sched.need_mamba_block_aligned_split = True
        sched.max_num_encoder_input_tokens = 8
        sched.encoder_cache_manager = EncoderCacheManager(cache_size=24)
        images = [image_at(4, 8), image_at(20, 8), image_at(40, 8)]
        request = make_request("0", list(range(100)), 16, mm_features=images)

        assert self._prefill_chunks(sched, request) == [16, 16, 32, 32, 4]

    def test_partial_block_is_cached_once_decode_fills_it(self):
        # A prompt that stops mid-block leaves it uncached until decode supplies
        # the missing token.
        sched = create_rbln_scheduler(
            block_size=16,
            max_num_batched_tokens=16,
            max_model_len=64,
            enable_prefix_caching=True,
            num_blocks=100,
        )
        req = make_request("a", list(range(15)), 16, max_tokens=2)
        sched.add_request(req)
        out = sched.schedule()

        block = sched.kv_cache_manager.get_blocks("a").blocks[0][0]
        assert block.block_hash is None

        sched.update_from_output(out, make_model_runner_output(out, 0))
        sched.schedule()

        assert block.block_hash is not None


class TestMmPrefixChunks:
    """Prefill chunks of an mm prefix LM never split an image or video-frame
    embeds range: text and whole ranges share a chunk."""

    @staticmethod
    def _feature(modality: str, offset: int, is_embed: list[bool], name=None):
        return MultiModalFeatureSpec(
            data=None,
            modality=modality,
            identifier=name or f"{modality}-{offset}",
            mm_position=PlaceholderRange(
                offset=offset, length=len(is_embed), is_embed=torch.tensor(is_embed)
            ),
        )

    @staticmethod
    def _scheduler(monkeypatch, *, budget=16, chunk_size=None, **kwargs):
        sched = create_rbln_scheduler(
            max_num_batched_tokens=budget,
            max_model_len=128,
            block_size=budget,
            additional_config={"prefill_chunk_size": chunk_size or budget},
            **kwargs,
        )
        sched._is_mm_prefix_lm = True
        # Encoder budgeting is upstream's, and opt-125m owns no encoder.
        monkeypatch.setattr(
            sched,
            "_try_schedule_encoder_inputs",
            lambda request, computed, new, budget, shift_computed_tokens: (
                [],
                new,
                budget,
                [],
                [],
            ),
        )
        return sched

    @staticmethod
    def _prefill(sched, req):
        sched.add_request(req)
        chunks = []
        while req.num_computed_tokens < req.num_prompt_tokens:
            out = sched.schedule()
            chunks.append(out.num_scheduled_tokens[req.request_id])
            sched.update_from_output(out, make_model_runner_output(out))
        return chunks

    def _chunks(self, monkeypatch, features, *, num_tokens=40, **kwargs):
        sched = self._scheduler(monkeypatch, **kwargs)
        req = make_request("a", list(range(num_tokens)), 16, mm_features=features)
        return self._prefill(sched, req)

    def test_a_range_the_chunk_would_cut_moves_whole_to_the_next_step(
        self, monkeypatch
    ):
        # Soft tokens at 10..19: the first chunk ends before them.
        image = self._feature("image", 9, [False] + [True] * 10 + [False])
        assert self._chunks(monkeypatch, [image]) == [10, 16, 14]

    def test_a_later_chunk_is_cut_before_a_range_too(self, monkeypatch):
        # Soft tokens at 24..35: the second chunk, scheduled from the running
        # queue, ends before them.
        image = self._feature("image", 23, [False] + [True] * 12 + [False])
        assert self._chunks(monkeypatch, [image]) == [16, 8, 16]

    def test_an_image_takes_the_chunk_size_not_the_budget(self, monkeypatch):
        # Soft tokens at 10..15 fit the second 8-token chunk.
        image = self._feature("image", 9, [False] + [True] * 6 + [False])
        chunks = self._chunks(monkeypatch, [image], chunk_size=8)
        assert chunks == [8] * 5

    def test_each_video_frame_is_its_own_range(self, monkeypatch):
        # Two frames of four soft tokens, each between a timestamp, <boi>, <eoi>:
        # soft tokens at 4..7 and 11..14, so only the second frame is cut.
        frame = [False, False] + [True] * 4 + [False]
        video = self._feature("video", 2, frame * 2)
        chunks = self._chunks(monkeypatch, [video], num_tokens=24, chunk_size=13)
        assert chunks == [11, 13]

    def _prefix_hit_inside_a_range(self, monkeypatch, second_image):
        # Soft tokens at 20..40, <eoi> at 41. The second request shares the first
        # 32-token block with the first, so its prefix cache hit ends at 32,
        # inside the range.
        first = self._feature("image", 19, [False] + [True] * 21 + [False], "x")
        sched = self._scheduler(monkeypatch, budget=32, enable_prefix_caching=True)
        self._prefill(
            sched, make_request("a", list(range(64)), 32, mm_features=[first])
        )
        features = [first]
        if second_image:
            # Soft tokens at 46..75, which a step from 32 would cut.
            features.append(
                self._feature("image", 45, [False] + [True] * 30 + [False], "y")
            )
        tokens = list(range(42)) + [100 + t for t in range(38)]
        req = make_request("b", tokens, 32, mm_features=features)
        sched.add_request(req)
        out = sched.schedule()
        return req.num_computed_tokens, out.num_scheduled_tokens["b"]

    def test_a_prefix_hit_inside_a_range_runs_its_rest_with_the_text(self, monkeypatch):
        # The rest 32..40, <eoi> and the text after it, in one multi-token step.
        computed, scheduled = self._prefix_hit_inside_a_range(monkeypatch, False)
        assert (computed - scheduled, scheduled) == (32, 32)

    def test_a_resumed_range_then_one_the_chunk_would_cut(self, monkeypatch):
        # The step stops before the second image's soft tokens at 46.
        computed, scheduled = self._prefix_hit_inside_a_range(monkeypatch, True)
        assert (computed - scheduled, scheduled) == (32, 14)

    def test_decode_steps_skip_the_range_scan(self, monkeypatch):
        image = self._feature("image", 9, [False] + [True] * 6 + [False])
        sched = self._scheduler(monkeypatch)
        req = make_request("a", list(range(20)), 16, mm_features=[image], max_tokens=4)
        sched.add_request(req)
        while req.num_output_tokens == 0:
            out = sched.schedule()
            done = req.num_computed_tokens >= req.num_prompt_tokens
            sched.update_from_output(
                out, make_model_runner_output(out, 0 if done else None)
            )
        calls = []
        split = sched._mm_prefix_split

        def recording_split(*args):
            calls.append(args)
            return split(*args)

        monkeypatch.setattr(sched, "_mm_prefix_split", recording_split)

        out = sched.schedule()

        assert out.num_scheduled_tokens["a"] == 1
        assert calls == []


class TestScheduleSpecDecodeCap:
    _BS = 1024
    _NUM_BLOCKS = 100
    _MAX_NUM_SEQS = 10

    def _scheduler(self, **kwargs):
        return create_rbln_scheduler(
            block_size=self._BS,
            max_num_batched_tokens=self._BS,
            num_blocks=self._NUM_BLOCKS,
            max_num_seqs=self._MAX_NUM_SEQS,
            num_speculative_tokens=4,
            **kwargs,
        )

    def _request(self, num_tokens, req_id):
        return create_requests(
            1,
            num_tokens=num_tokens,
            block_size=self._BS,
            max_tokens=2048,
            req_ids=[req_id],
        )[0]

    def test_spec_at_block_boundary_keeps_full_spec(self):
        # prompt == block_size -> remaining_in_block == block_size; the 4 spec
        # tokens fit so num_scheduled == 1 (decode) + 4 (spec).
        sched = self._scheduler()
        req = self._request(1024, "A")
        advance_to_decode(sched, req)
        req.spec_token_ids = [1] * 4
        out = sched.schedule()
        rid = req.request_id
        assert out.num_scheduled_tokens[rid] == 5
        assert len(out.scheduled_spec_decode_tokens[rid]) == 4

    def test_spec_kept_when_crossing_block_boundary(self):
        sched = self._scheduler()
        req = self._request(1020, "A")
        advance_to_decode(sched, req)
        req.spec_token_ids = [1] * 4
        out = sched.schedule()
        rid = req.request_id
        assert out.num_scheduled_tokens[rid] == 5
        assert len(out.scheduled_spec_decode_tokens[rid]) == 4

    def test_no_spec_tokens_schedules_one_token(self):
        sched = self._scheduler()
        req_a = self._request(1024, "A")
        req_b = self._request(1023, "B")
        advance_to_decode(sched, req_a)
        advance_to_decode(sched, req_b)
        out = sched.schedule()
        assert out.num_scheduled_tokens[req_a.request_id] == 1
        assert out.num_scheduled_tokens[req_b.request_id] == 1
        assert out.scheduled_spec_decode_tokens == {}

    def test_drafts_past_the_max_model_len_are_trimmed(self):
        # Prompt 2044 + 1 sampled under opt-125m's 2048: positions up to 2047
        # remain, so one base token and two of the four drafts are scheduled.
        sched = self._scheduler()
        req = self._request(2044, "A")
        sched.add_request(req)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out))
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out, 1))
        req.spec_token_ids = [1, 2, 3, 4]
        out = sched.schedule()
        assert out.num_scheduled_tokens == {"A": 3}
        assert out.scheduled_spec_decode_tokens == {"A": [1, 2]}
        assert req.spec_token_ids == []


class TestFixedWindowReservation:
    _BS = 16
    _NUM_SPEC = 4

    def test_the_window_fits_the_blocks_the_scheduler_reserved(self):
        sched = create_rbln_scheduler(
            num_speculative_tokens=self._NUM_SPEC,
            block_size=self._BS,
            num_blocks=256,
            max_num_seqs=8,
        )
        assert sched.vllm_config.speculative_config.method == "ngram"
        req = create_requests(
            1, num_tokens=13, block_size=self._BS, max_tokens=64, req_ids=["R"]
        )[0]
        advance_to_decode(sched, req)
        # Fewer drafts than the window, so the runner pads the rest behind them.
        req.spec_token_ids = [1, 2]
        sched.schedule()

        blocks = sched.kv_cache_manager.coordinator.get_blocks(req.request_id)[0]
        last_position = req.num_computed_tokens + self._NUM_SPEC
        assert last_position // self._BS < len(blocks)


class TestBlockBoundaryJoin:
    _BS = 32
    _NUM_SPEC = 4

    def _scheduler(self):
        return create_rbln_scheduler(
            num_speculative_tokens=self._NUM_SPEC,
            block_size=self._BS,
            max_num_batched_tokens=self._BS,
            num_blocks=256,
            max_num_seqs=8,
            enable_prefix_caching=True,
        )

    def _decode_ready_at_boundary(self, sched, seed_id, req_id):
        # prompt = block_size + 1 with the first block prefix-matched, so the
        # request joins decode-ready right at the boundary.
        seed, req = create_requests(
            2,
            num_tokens=self._BS + 1,
            block_size=self._BS,
            max_tokens=64,
            same_prompt=True,
            req_ids=[seed_id, req_id],
        )
        sched.add_request(seed)
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out))
        sched.add_request(req)
        return req

    def test_peer_at_a_block_boundary_keeps_the_batch_on_spec(self):
        sched = self._scheduler()

        # A running decode that, on its own, keeps full spec.
        running = create_requests(
            1, num_tokens=20, block_size=self._BS, max_tokens=64, req_ids=["R"]
        )[0]
        advance_to_decode(sched, running)
        running.spec_token_ids = [1, 2, 3, 4]
        out = sched.schedule()
        assert out.num_scheduled_tokens["R"] == 1 + self._NUM_SPEC
        assert out.scheduled_spec_decode_tokens["R"] == [1, 2, 3, 4]
        sched.update_from_output(out, make_model_runner_output(out, 1))

        self._decode_ready_at_boundary(sched, "seed", "A")
        running.spec_token_ids = [1, 2, 3, 4]
        out = sched.schedule()

        assert out.num_scheduled_tokens["R"] == 1 + self._NUM_SPEC
        assert out.scheduled_spec_decode_tokens["R"] == [1, 2, 3, 4]
        assert out.num_scheduled_tokens["A"] == 1


class TestStrandedBlockDelta:
    # A block allocated exactly on the prefill->decode transition and then evicted
    # by the no-mixed-batching path is stashed and re-emitted on resume.
    @staticmethod
    def _stash_evicted_block():
        block_size = 16
        sched = create_rbln_scheduler(
            max_num_batched_tokens=16,
            max_num_seqs=4,
            block_size=block_size,
            num_blocks=10000,
        )
        req_a = create_requests(
            1, num_tokens=block_size, block_size=block_size, req_ids=["A"]
        )[0]
        sched.add_request(req_a)
        out1 = sched.schedule()
        assert out1.num_scheduled_tokens[req_a.request_id] == block_size
        sched.update_from_output(out1, make_model_runner_output(out1, 1))
        assert req_a.num_computed_tokens == block_size
        req_b = create_requests(
            1, num_tokens=block_size, block_size=block_size, req_ids=["B"]
        )[0]
        sched.add_request(req_b)
        out2 = sched.schedule()
        assert req_a.request_id not in out2.num_scheduled_tokens
        assert req_b.request_id in out2.num_scheduled_tokens
        assert req_a.request_id in sched._pending_runner_block_deltas
        return sched, req_a, out2

    def test_delta_reemitted_when_req_dropped_then_resumed(self):
        sched, req_a, out2 = self._stash_evicted_block()
        stashed = sched._pending_runner_block_deltas[req_a.request_id].get_block_ids()
        assert any(len(g) > 0 for g in stashed)
        sched.update_from_output(out2, make_model_runner_output(out2, 1))
        out3 = sched.schedule()
        assert req_a.request_id in out3.num_scheduled_tokens
        cached = out3.scheduled_cached_reqs
        reemitted = cached.new_block_ids[cached.req_ids.index(req_a.request_id)]
        assert reemitted is not None
        assert any(len(g) > 0 for g in reemitted)
        assert req_a.request_id not in sched._pending_runner_block_deltas
        flat_reemitted = [b for g in reemitted for b in g]
        flat_stashed = [b for g in stashed for b in g]
        assert flat_stashed
        assert all(b in flat_reemitted for b in flat_stashed)

    def test_cleaned_up_on_finish(self):
        # A stashed delta is dropped if the request finishes before rescheduling.
        sched, req_a, _ = self._stash_evicted_block()
        sched.finish_requests(req_a.request_id, RequestStatus.FINISHED_ABORTED)
        assert req_a.request_id not in sched._pending_runner_block_deltas

    def test_cleaned_up_on_preempt(self):
        # A stashed delta is dropped when the request is preempted (its blocks,
        # including the stashed one, are freed).
        sched, req_a, _ = self._stash_evicted_block()
        assert req_a in sched.running
        sched.running.remove(req_a)
        sched._preempt_request(req_a, 0.0)
        assert req_a.status == RequestStatus.PREEMPTED
        assert req_a.request_id not in sched._pending_runner_block_deltas


class TestAsyncMaxTokensSkip:
    """The placeholder-aware max_tokens check in schedule().

    Async counts tokens that have not arrived yet, so the step that reaches
    max_tokens is in flight when the next one is being scheduled. Without the
    check the request gets a step it does not need; with it too eager, the
    request stops one token short. num_output_placeholders is zero under sync
    scheduling, so the whole branch was unreachable before async landed.

    Sync is the control: it decides from tokens it already has, and its step
    count is what async has to match.
    """

    @staticmethod
    def _drain_async(sched, token=7, max_steps=50, per_step=None):
        """One output in flight, the way the engine's batch queue drives async:
        schedule() runs a step ahead of the update_from_output() for the step
        before it. That lag is what leaves num_output_placeholders above zero,
        so the serial _drain never reaches the branch under test."""
        steps = 0
        pending = None
        while True:
            out = sched.schedule()
            scheduled = bool(out.num_scheduled_tokens)
            if scheduled:
                steps += 1
                if per_step is not None:
                    per_step(out)
            if pending is not None:
                sched.update_from_output(*pending)
            pending = (out, make_model_runner_output(out, token)) if scheduled else None
            if pending is None:
                return steps
            assert steps < max_steps, "run did not converge"

    @classmethod
    def _run(cls, async_scheduling, max_tokens):
        sched = create_rbln_scheduler(async_scheduling=async_scheduling)
        req = create_requests(1, num_tokens=8, max_tokens=max_tokens)[0]
        sched.add_request(req)
        if async_scheduling:
            return cls._drain_async(sched), req
        return _drain(sched, token=7), req

    @pytest.mark.parametrize("max_tokens", [1, 2, 3, 4, 5])
    def test_async_takes_the_same_steps_as_sync(self, max_tokens):
        sync_steps, _ = self._run(False, max_tokens)
        async_steps, _ = self._run(True, max_tokens)
        assert async_steps == sync_steps

    @pytest.mark.parametrize("max_tokens", [1, 2, 3, 4, 5])
    def test_async_still_generates_every_token(self, max_tokens):
        _, req = self._run(True, max_tokens)
        assert len(req.output_token_ids) == max_tokens

    @classmethod
    def _run_batch(cls, async_scheduling, plan):
        sched = create_rbln_scheduler(async_scheduling=async_scheduling)
        reqs = []
        for req_id, num_tokens, max_tokens in plan:
            req = create_requests(
                1, num_tokens=num_tokens, max_tokens=max_tokens, req_ids=[req_id]
            )[0]
            sched.add_request(req)
            reqs.append(req)
        if async_scheduling:
            return cls._drain_async(sched), reqs
        return _drain(sched, token=7), reqs

    def test_a_mixed_batch_stops_each_request_at_its_own_max_tokens(self):
        # The skip advances req_index rather than dropping the request, so the
        # ones sitting after it in self.running still have to get their steps.
        plan = [("a", 8, 1), ("b", 9, 3), ("c", 10, 5)]
        sync_steps, sync_reqs = self._run_batch(False, plan)
        async_steps, async_reqs = self._run_batch(True, plan)
        assert async_steps == sync_steps
        assert [len(r.output_token_ids) for r in sync_reqs] == [1, 3, 5]
        assert [len(r.output_token_ids) for r in async_reqs] == [1, 3, 5]

    def test_the_branch_is_actually_reached(self):
        # Without placeholders above zero the two assertions above would pass
        # against a branch that never ran.
        sched = create_rbln_scheduler(async_scheduling=True)
        req = create_requests(1, num_tokens=8, max_tokens=4)[0]
        sched.add_request(req)
        out = sched.schedule()
        sched.schedule()  # the engine schedules ahead before the output lands
        assert req.num_output_placeholders > 0
        sched.update_from_output(out, make_model_runner_output(out, 7))


class TestPreemption:
    @pytest.mark.parametrize("num_prompt_blocks", [1, 5])
    def test_kv_exhaustion_preempts(self, num_prompt_blocks):
        # Under KV pressure a running request is preempted; the preempted
        # request still receives its sampled token from the in-flight step.
        sched = create_rbln_scheduler(
            max_num_batched_tokens=100,
            block_size=100,
            num_blocks=2 * num_prompt_blocks + 1,
            enable_prefix_caching=False,
        )
        reqs = create_requests(2, num_tokens=100 * num_prompt_blocks, block_size=100)
        sched.add_request(reqs[0])
        for _ in range(num_prompt_blocks - 1):
            out = sched.schedule()
            sched.update_from_output(out, make_model_runner_output(out))
        out0 = sched.schedule()
        assert len(sched.kv_cache_manager.get_blocks(reqs[0].request_id).blocks[0]) == (
            num_prompt_blocks
        )
        sched.add_request(reqs[1])
        for _ in range(num_prompt_blocks - 1):
            out = sched.schedule()
            sched.update_from_output(out, make_model_runner_output(out))
        out1 = sched.schedule()
        assert len(sched.kv_cache_manager.get_blocks(reqs[1].request_id).blocks[0]) == (
            num_prompt_blocks
        )
        sched.update_from_output(out0, make_model_runner_output(out0, 0))
        sched.schedule()
        assert len(sched.running) == 1
        assert sched.running[0] == reqs[0]
        assert reqs[1].status == RequestStatus.PREEMPTED
        assert sched.kv_cache_manager.block_pool.get_num_free_blocks() == (
            num_prompt_blocks - 1
        )
        sched.update_from_output(out1, make_model_runner_output(out1, 42))
        assert reqs[1].output_token_ids[0] == 42

    def test_a_resumed_request_is_sent_in_full_as_a_new_one(self):
        # Preemption freed its blocks and the runner dropped its state, so the
        # resume carries the whole token list and block table.
        sched = create_rbln_scheduler(max_num_seqs=4, block_size=16, num_blocks=100)
        req = create_requests(1, num_tokens=20, block_size=16, req_ids=["A"])[0]
        advance_to_decode(sched, req)
        sched.running.remove(req)
        sched._preempt_request(req, 0.0)

        out = sched.schedule()

        (resumed,) = out.scheduled_new_reqs
        assert resumed.req_id == "A"
        assert list(resumed.prefill_token_ids) == list(req.all_token_ids)
        assert resumed.block_ids == sched.kv_cache_manager.get_block_ids("A")
        assert "A" not in out.scheduled_cached_reqs.req_ids

    def test_a_cache_reset_preemption_reaches_the_runner(self):
        # reset_prefix_cache preempts between steps. The runner drops a request's
        # state only for ids in preempted_req_ids, so the next step lists them.
        sched = create_rbln_scheduler()
        reqs = create_requests(2, num_tokens=10, max_tokens=5)
        for r in reqs:
            sched.add_request(r)
        while len(sched.running) < 2 or any(
            is_prefill(r, strict_kv_producer=False) for r in sched.running
        ):
            out = sched.schedule()
            sched.update_from_output(out, make_model_runner_output(out, 0))

        assert sched.reset_prefix_cache(reset_running_requests=True)
        out = sched.schedule()

        assert out.preempted_req_ids == {r.request_id for r in reqs}


class TestPortDriftConformance:
    def test_override_signatures_match_upstream(self):
        # The overrides stay call-compatible with the upstream Scheduler base.
        overrides = [
            name
            for name, value in vars(RBLNScheduler).items()
            if callable(value) and name != "__init__" and hasattr(Scheduler, name)
        ]
        assert "schedule" in overrides
        for name in overrides:
            base = inspect.signature(getattr(Scheduler, name))
            override = inspect.signature(getattr(RBLNScheduler, name))
            assert list(override.parameters) == list(base.parameters), name


# The classes below drive complete generation runs rather than single steps, to
# check the invariants hold at every step.


def _check_phase_agrees(
    sched, out, *, strict_kv_producer: bool = False, pooling: bool = False
) -> bool:
    """The scheduler's phase for a step against the phase the runner derives from
    it, and that the step carries only one of the two. Returns the phase.

    schedule() advances num_computed_tokens by the scheduled chunk before it
    returns, so back the chunk out to reach the state the scheduler classified.
    """
    phases = set()
    for rid, chunk in out.num_scheduled_tokens.items():
        req = sched.requests[rid]
        phases.add(
            is_prefill(
                SimpleNamespace(
                    num_computed_tokens=req.num_computed_tokens - chunk,
                    num_tokens=req.num_tokens,
                ),
                strict_kv_producer=strict_kv_producer,
                pooling=pooling,
            )
        )
    assert len(phases) <= 1, "a step mixed prefill and decode"
    assert step_is_prefill(
        out, strict_kv_producer=strict_kv_producer, pooling=pooling
    ) is (phases == {True}), (
        f"phase {phases} but chunks {out.num_scheduled_tokens} "
        f"(spec {out.scheduled_spec_decode_tokens})"
    )
    return phases == {True}


class TestFullRunInvariants:
    def test_multi_request_full_drain(self):
        # Six requests to completion: every step homogeneous, prefill batch <= 1,
        # decode batch within max_num_seqs // pp.
        sched = create_rbln_scheduler(max_num_seqs=4, block_size=16, num_blocks=10000)
        reqs = create_requests(6, num_tokens=10, max_tokens=4)
        for r in reqs:
            sched.add_request(r)

        def check(out):
            scheduled = list(out.num_scheduled_tokens)
            if _check_phase_agrees(sched, out):
                assert len(scheduled) == 1, "more than one request in a prefill step"
            assert len(scheduled) <= 4, "decode batch exceeded the cap"

        _drain(sched, per_step=check)
        assert all(r.is_finished() for r in reqs)
        assert sched.running == []

    @pytest.mark.parametrize("async_scheduling", [False, True])
    # The input processor refuses max_tokens=4 on a producer; it stays here as
    # the scheduler's invariant for a request that gets past that check.
    @pytest.mark.parametrize("max_tokens", [1, 4])
    # 17 against a 16-token step chunks the prompt and leaves a one-token tail.
    @pytest.mark.parametrize("num_tokens", [10, 17])
    def test_a_producer_reads_prefill_at_every_step_of_a_full_drain(
        self, async_scheduling, max_tokens, num_tokens
    ):
        # The scheduler's and the runner's phase views agree, one request per
        # step, across a whole run. Async schedules each step with the last
        # one's output still in flight.
        sched = create_rbln_scheduler(
            async_scheduling=async_scheduling,
            max_num_seqs=4,
            block_size=16,
            num_blocks=10000,
            max_num_batched_tokens=16,
            max_model_len=64,
            use_kv_connector=MockKVConfig(matched_tokens=0, kv_role="kv_producer"),
        )
        reqs = create_requests(6, num_tokens=num_tokens, max_tokens=max_tokens)
        for r in reqs:
            sched.add_request(r)

        def check(out):
            assert _check_phase_agrees(sched, out, strict_kv_producer=True)
            assert len(list(out.num_scheduled_tokens)) == 1

        if async_scheduling:
            TestAsyncMaxTokensSkip._drain_async(sched, per_step=check)
        else:
            _drain(sched, per_step=check)
        assert all(r.is_finished() for r in reqs)

    def test_a_pooling_engine_prefills_one_request_a_step_through_a_full_drain(self):
        # 17 against a 16-token step leaves every prompt a one-token tail. With
        # no decode graph to batch them on, each tail is a prefill of its own.
        sched = create_rbln_scheduler(
            runner="pooling",
            max_num_seqs=4,
            block_size=16,
            num_blocks=10000,
            max_num_batched_tokens=16,
            max_model_len=64,
        )
        reqs = create_requests(
            6, num_tokens=17, pooling_params=PoolingParams(task="embed")
        )
        for r in reqs:
            sched.add_request(r)

        while sched.requests:
            out = sched.schedule()
            assert _check_phase_agrees(sched, out, pooling=True)
            assert len(out.num_scheduled_tokens) == 1
            # As the runner: a request is pooled on the step that ends its prompt.
            pooled = [
                torch.zeros(1) if req.num_computed_tokens == req.num_tokens else None
                for req in map(sched.requests.get, out.num_scheduled_tokens)
            ]
            sched.update_from_output(
                out, make_model_runner_output(out, pooler_output=pooled)
            )
        assert all(r.is_finished() for r in reqs)

    @pytest.mark.parametrize(
        ("num_tokens", "max_num_batched_tokens"),
        [
            (10, 16),  # prompt in one chunk
            (1, 16),  # single-token prompt: a one-token prefill step
            (33, 16),  # chunked, tail chunk of 1 token
            (32, 16),  # chunked, block-aligned
        ],
    )
    def test_step_phase_matches_the_scheduled_chunks(
        self, num_tokens, max_num_batched_tokens
    ):
        # What the runner derives from a step (step_is_prefill) has to be what the
        # scheduler decided (is_prefill), on every step of a run. The chunk sizes
        # here reach the cases where the two could come apart -- above all a
        # prefill whose last chunk is a single token.
        sched = create_rbln_scheduler(
            max_num_seqs=4,
            block_size=16,
            num_blocks=10000,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        for r in create_requests(3, num_tokens=num_tokens, max_tokens=4):
            sched.add_request(r)

        _drain(sched, per_step=lambda out: _check_phase_agrees(sched, out))

    def test_step_phase_matches_the_scheduled_chunks_under_spec_decode(self):
        # A verify step schedules 1 + num_spec tokens; only the base token counts,
        # so the step still reads as decode.
        sched = create_rbln_scheduler(
            max_num_seqs=4, block_size=16, num_blocks=10000, num_speculative_tokens=3
        )
        for r in create_requests(2, num_tokens=10, max_tokens=6):
            sched.add_request(r)

        _drain(sched, per_step=lambda out: _check_phase_agrees(sched, out))

    def test_scheduled_token_count_matches_output(self):
        # Across a run, every request in num_scheduled_tokens must appear in the
        # model runner output mapping (no orphaned / dropped requests).
        sched = create_rbln_scheduler(max_num_seqs=4, block_size=16, num_blocks=10000)
        for r in create_requests(4, num_tokens=10, max_tokens=3):
            sched.add_request(r)

        def check(out):
            mro = make_model_runner_output(out, 0)
            assert set(out.num_scheduled_tokens) == set(mro.req_ids)

        _drain(sched, per_step=check)


class TestRunningQueueCapacity:
    # Borrowed from upstream test_async_scheduler.test_running_queue: how
    # concurrency is capped over a run. RBLN caps running at max_num_seqs // pp.
    @pytest.mark.parametrize(
        ("active_cap", "paused_streaming"), [(1, False), (2, False), (2, True)]
    )
    def test_capacity_limited_by_max_num_active_seqs(
        self, active_cap, paused_streaming
    ):
        sched = create_rbln_scheduler(max_num_seqs=4, max_num_active_seqs=active_cap)
        if paused_streaming:
            session = create_requests(1, max_tokens=1, req_ids=["paused"])[0]
            session.resumable = True
            advance_to_decode(sched, session)
            assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ

        reqs = create_requests(3, num_tokens=10, max_tokens=6)
        for request in reqs:
            sched.add_request(request)
        peak = 0

        def check(out):
            nonlocal peak
            active = len(sched.running) + sched.num_waiting_for_streaming_input
            assert active <= active_cap
            peak = max(peak, active)

        _drain(sched, per_step=check)
        assert peak == active_cap
        assert all(request.is_finished() for request in reqs)
        assert sched.max_num_running_reqs == 4

    def test_capacity_limited_by_max_num_seqs(self):
        sched = create_rbln_scheduler(max_num_seqs=2, block_size=16, num_blocks=10000)
        reqs = create_requests(5, num_tokens=10, max_tokens=6)
        for r in reqs:
            sched.add_request(r)
        peak = 0

        def check(out):
            nonlocal peak
            peak = max(peak, len(sched.running))

        _drain(sched, per_step=check)
        assert peak <= 2, "running set exceeded max_num_seqs"
        assert all(r.is_finished() for r in reqs)

    def test_capacity_limited_by_blocks(self):
        # With scarce blocks the scheduler cannot run all requests at once, yet
        # it still drains the whole queue (exact counts are allocator-specific).
        sched = create_rbln_scheduler(
            max_num_seqs=8,
            block_size=16,
            num_blocks=6,
            max_num_batched_tokens=16,
        )
        reqs = create_requests(4, num_tokens=30, max_tokens=3, block_size=16)
        for r in reqs:
            sched.add_request(r)
        peak = 0

        def check(out):
            nonlocal peak
            peak = max(peak, len(sched.running))

        _drain(sched, per_step=check)
        assert peak < len(reqs), "blocks did not throttle concurrency"
        assert all(r.is_finished() for r in reqs)


class TestPreemptResumeCompletion:
    # Extends TestPreemption past the preemption event: the victim must resume
    # and finish once KV frees up.
    def test_preempted_request_resumes_and_completes(self):
        # Three prompts growing through decode with only 7 usable blocks forces a
        # genuine preemption.
        sched = create_rbln_scheduler(
            max_num_seqs=4,
            block_size=16,
            num_blocks=8,
            max_num_batched_tokens=16,
            enable_prefix_caching=False,
        )
        reqs = create_requests(
            3, num_tokens=10, max_tokens=30, block_size=16, ignore_eos=True
        )
        for r in reqs:
            sched.add_request(r)
        saw_preemption = False

        def check(out):
            nonlocal saw_preemption
            if any(r.status == RequestStatus.PREEMPTED for r in reqs):
                saw_preemption = True

        _drain(sched, per_step=check)
        assert saw_preemption, "expected a preemption under KV pressure"
        assert all(r.is_finished() for r in reqs)


# Behaviours from upstream tests/v1/core/test_scheduler.py that apply to
# RBLNScheduler.


class TestMemoryFreed:
    def test_all_blocks_freed_after_run(self):
        # After every request finishes, the block pool must return to its initial
        # free count (no block leak) -- upstream test_memory_leak.
        sched = create_rbln_scheduler(num_blocks=100, block_size=16)
        pool = sched.kv_cache_manager.block_pool
        free0 = pool.get_num_free_blocks()
        for r in create_requests(5, num_tokens=10, max_tokens=4):
            sched.add_request(r)
        _drain(sched)
        assert sched.get_num_unfinished_requests() == 0
        assert pool.get_num_free_blocks() == free0


class TestFcfsOrdering:
    def test_admits_in_arrival_order(self):
        # prefill batch = 1 admits requests one per step; under FCFS that must be
        # arrival order regardless of how the waiting queue is drained.
        sched = create_rbln_scheduler(max_num_seqs=4, num_blocks=10000)
        reqs = create_requests(
            4, num_tokens=10, max_tokens=4, req_ids=["A", "B", "C", "D"]
        )
        for r in reqs:
            sched.add_request(r)
        admitted: list[str] = []

        def check(out):
            admitted.extend(nr.req_id for nr in out.scheduled_new_reqs)

        _drain(sched, per_step=check)
        assert admitted == ["A", "B", "C", "D"]


class TestPriorityScheduling:
    # RBLNScheduler.schedule() honors SchedulingPolicy.PRIORITY (lower priority
    # value = higher priority).
    def test_higher_priority_scheduled_first(self):
        sched = create_rbln_scheduler(
            max_num_seqs=1, policy="priority", num_blocks=10000
        )
        low = create_requests(1, req_ids=["low"], priority=10)[0]
        high = create_requests(1, req_ids=["high"], priority=0)[0]
        sched.add_request(low)  # arrives first
        sched.add_request(high)  # arrives second, higher priority
        out = sched.schedule()
        # The higher-priority request wins the single prefill slot despite the
        # later arrival.
        assert [nr.req_id for nr in out.scheduled_new_reqs] == ["high"]

    def test_preemption_victim_is_lowest_priority(self):
        # Under KV pressure only lower-priority requests are preempted; the
        # highest-priority request is never a victim and all complete.
        sched = create_rbln_scheduler(
            max_num_seqs=4,
            policy="priority",
            num_blocks=8,
            max_num_batched_tokens=16,
        )
        high = create_requests(
            1, req_ids=["high"], num_tokens=10, max_tokens=30, priority=0
        )[0]
        lows = create_requests(
            2, req_ids=["low0", "low1"], num_tokens=10, max_tokens=30, priority=10
        )
        reqs = [high, *lows]
        for r in reqs:
            sched.add_request(r)
        victims: set[str] = set()

        def check(out):
            victims.update(
                r.request_id for r in reqs if r.status == RequestStatus.PREEMPTED
            )

        _drain(sched, per_step=check)
        assert "high" not in victims, "the highest-priority request was preempted"
        assert victims, "expected a preemption under KV pressure"
        assert all(r.is_finished() for r in reqs)

    @staticmethod
    def _decoding(sched, specs):
        requests = []
        for i, (name, prompt_len, priority, max_tokens) in enumerate(specs):
            request = make_request(
                name, list(range(50 * i, 50 * i + prompt_len)), 4, max_tokens=max_tokens
            )
            request.priority = priority
            sched.add_request(request)
            out = sched.schedule()
            sched.update_from_output(out, make_model_runner_output(out, 7))
            requests.append(request)
        return requests

    def test_an_unscheduled_victim_ahead_does_not_skip_the_next_request(self):
        # "v" sits out this step, its max_tokens reached by the output in
        # flight. Preempting it for "x" shifts "y" down one index.
        sched = create_rbln_scheduler(
            block_size=4,
            num_blocks=5,
            max_num_batched_tokens=16,
            max_model_len=32,
            async_scheduling=True,
            policy="priority",
        )
        v, _, _ = self._decoding(
            sched, [("v", 2, 1, 3), ("x", 2, 0, 20), ("y", 3, 0, 20)]
        )
        first = sched.schedule()
        sched.schedule()
        sched.update_from_output(first, make_model_runner_output(first, 7))

        out = sched.schedule()
        assert v.status == RequestStatus.PREEMPTED
        assert out.num_scheduled_tokens == {"x": 1, "y": 1}

    def test_a_request_that_preempts_itself_lets_the_next_one_run(self):
        sched = create_rbln_scheduler(
            block_size=4,
            num_blocks=3,
            max_num_batched_tokens=16,
            max_model_len=32,
            policy="priority",
        )
        low, _ = self._decoding(sched, [("low", 2, 1, 20), ("high", 1, 0, 20)])
        for _ in range(2):
            out = sched.schedule()
            assert out.num_scheduled_tokens == {"low": 1, "high": 1}
            sched.update_from_output(out, make_model_runner_output(out, 7))

        out = sched.schedule()
        assert low.status == RequestStatus.PREEMPTED
        assert out.num_scheduled_tokens == {"high": 1}


class TestResumeWithOutputInFlight:
    @staticmethod
    def _preempt_mid_flight(requires_kv_delivery):
        """Preempt "b" with two of its steps in flight, then abort "a" so the
        blocks are free to resume it."""
        sched = create_rbln_scheduler(
            block_size=16,
            num_blocks=4,
            max_num_batched_tokens=32,
            max_model_len=64,
            async_scheduling=True,
        )
        # What a connector that must deliver the KV of every block reports.
        sched.requires_kv_delivery = requires_kv_delivery
        for name, base in (("a", 0), ("b", 100)):
            sched.add_request(
                make_request(name, list(range(base, base + 14)), 16, max_tokens=30)
            )
            out = sched.schedule()
            sched.update_from_output(out, make_model_runner_output(out, 7))
        b = sched.requests["b"]
        in_flight = [sched.schedule(), sched.schedule()]
        done = in_flight.pop(0)
        sched.update_from_output(done, make_model_runner_output(done, 7))
        in_flight.append(sched.schedule())
        assert b.status == RequestStatus.PREEMPTED
        sched.finish_requests("a", RequestStatus.FINISHED_ABORTED)
        return sched, b, in_flight

    def test_resume_waits_for_the_output_in_flight(self):
        sched, b, in_flight = self._preempt_mid_flight(requires_kv_delivery=False)
        out = sched.schedule()
        assert out.num_scheduled_tokens == {}
        for step in [*in_flight, out]:
            sched.update_from_output(step, make_model_runner_output(step, 7))

        assert sched.schedule().num_scheduled_tokens == {"b": b.num_tokens}

    def test_a_kv_delivering_connector_drops_the_output_and_resumes(self):
        sched, b, in_flight = self._preempt_mid_flight(requires_kv_delivery=True)
        assert sched.schedule().num_scheduled_tokens == {"b": 16}
        for step in in_flight:
            sched.update_from_output(step, make_model_runner_output(step, 7))

        assert b.num_tokens == 16


@pytest.mark.usefixtures("cr13")
class TestSpecDecodeReadyJoin:
    @staticmethod
    def _running_decoder_with_spec():
        # req0: a running decode carrying 4 spec tokens, positioned mid-block so
        # it would normally keep the full 1 + 4 spec query.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            num_speculative_tokens=4,
            max_num_batched_tokens=16,
            max_model_len=128,
            num_blocks=10000,
        )
        req0 = make_request("0", list(range(16)), 16, max_tokens=50)
        sched.add_request(req0)
        for _ in range(4):
            out = sched.schedule()
            sched.update_from_output(out, make_model_runner_output(out, 0))
        req0.spec_token_ids = [1] * 4
        return sched, req0

    # 16 lands the join on a block start and 8 mid-block; the removed check
    # treated those as the unsafe and safe sides, and neither costs drafts now.
    @pytest.mark.parametrize("prefix_len", [16, 8])
    def test_a_decode_ready_join_keeps_the_batch_on_spec(self, prefix_len):
        sched, req0 = self._running_decoder_with_spec()
        req1 = make_request("1", list(range(prefix_len)) + [999], 16, max_tokens=50)
        sched.add_request(req1)
        out = sched.schedule()
        assert out.num_scheduled_tokens[req1.request_id] == 1  # decode-ready join
        assert out.num_scheduled_tokens[req0.request_id] == 5
        assert len(out.scheduled_spec_decode_tokens[req0.request_id]) == 4


class TestSpecStepWithoutAnAnchor:
    def test_drafts_without_a_new_base_token_wait_for_the_step_output(self):
        # Sync PP: the decode step is still in flight, so the drafts have no
        # sampled token to verify against yet.
        sched = create_rbln_scheduler(
            max_num_seqs=4,
            pipeline_parallel_size=2,
            num_speculative_tokens=3,
            block_size=16,
            num_blocks=100,
        )
        req = create_requests(1, num_tokens=10, block_size=16, req_ids=["A"])[0]
        advance_to_decode(sched, req)
        out = sched.schedule()
        assert out.num_scheduled_tokens == {"A": 1}

        req.spec_token_ids = [1, 2, 3]
        assert sched.schedule().num_scheduled_tokens == {}

        sched.update_from_output(out, make_model_runner_output(out, 0))
        req.spec_token_ids = [1, 2, 3]
        assert sched.schedule().num_scheduled_tokens == {"A": 4}


class TestNoSpecDuringPrefill:
    def test_prefill_chunk_schedules_no_spec_tokens(self):
        # A still-prefilling request never gets spec tokens: the spec block is
        # gated on `not is_prefill` even when spec_token_ids are set.
        sched = create_rbln_scheduler(
            num_speculative_tokens=4,
            block_size=32,
            max_num_batched_tokens=32,
            max_model_len=2048,
            num_blocks=10000,
        )
        req = create_requests(
            1, num_tokens=100, block_size=32, max_tokens=50, req_ids=["0"]
        )[0]
        sched.add_request(req)
        out = sched.schedule()  # first prefill chunk
        assert is_prefill(req, strict_kv_producer=False, pooling=False)
        sched.update_from_output(out, make_model_runner_output(out, 0))

        req.spec_token_ids = [1] * 4  # spec present, but still prefilling
        out2 = sched.schedule()
        assert is_prefill(req, strict_kv_producer=False, pooling=False)
        assert out2.num_scheduled_tokens[req.request_id] == 32  # a full prefill chunk
        assert req.request_id not in out2.scheduled_spec_decode_tokens


class TestDecodeCapMachinery:
    # Covers the per-step decode-batch admission budget in v1/core/utils
    # (DecodeBatchBudget) and its wiring into schedule().

    def test_decode_budget_for_step_spreads_demand(self):
        # for_step: hard cap = max_num_seqs // pp; soft cap = max(1, ceil(demand/pp)).
        from vllm_rbln.v1.core.utils import DecodeBatchBudget

        # max_num_seqs=16, pp=2 -> hard 8; demand 6 -> soft ceil(6/2)=3.
        b = DecodeBatchBudget.for_step(16, 2, 6)
        b.admit(3)  # count == soft
        assert not b.can_admit()  # budgeted gate closes at the soft cap
        assert b.can_admit(apply_soft_cap=False)  # hard (8) still has room
        b.admit(5)  # count == hard
        assert not b.can_admit(apply_soft_cap=False)

        # No demand -> soft floored at 1 (never 0, which would wedge the budget).
        nb = DecodeBatchBudget.for_step(16, 2, 0)
        nb.admit()
        assert not nb.can_admit()

        # pp == 1 -> soft == demand, a no-op against the max_num_seqs hard cap.
        b1 = DecodeBatchBudget.for_step(16, 1, 5)
        b1.admit(5)
        assert not b1.can_admit()  # soft == demand == 5
        assert b1.can_admit(apply_soft_cap=False)  # hard == 16

    def test_decode_budget_hard_vs_soft_cap(self):
        # can_admit: the hard cap (compiled bucket ceiling) always applies; the
        # soft (spreading) cap only when apply_soft_cap. Demand-unbudgeted joins
        # (full local prefix / resumed-after-eviction) fill to the hard cap.
        from vllm_rbln.v1.core.utils import DecodeBatchBudget

        b = DecodeBatchBudget(hard_cap=8, soft_cap=2)
        b.admit(2)  # count == soft
        assert not b.can_admit()  # budgeted: gated at soft (2)
        assert b.can_admit(apply_soft_cap=False)  # unbudgeted: hard (8) has room
        b.admit(6)  # count == hard
        assert not b.can_admit(apply_soft_cap=False)  # hard cap reached
        assert not b.can_admit()

        # soft == hard: apply_soft_cap makes no difference.
        b2 = DecodeBatchBudget(hard_cap=8, soft_cap=8)
        b2.admit(8)
        assert not b2.can_admit()
        assert not b2.can_admit(apply_soft_cap=False)

    def test_decode_budget_discard(self):
        # discard() un-admits decodes dropped from the step so can_admit() is not
        # stopped early on a stale over-count (still-admitted decodes stay counted).
        from vllm_rbln.v1.core.utils import DecodeBatchBudget

        b = DecodeBatchBudget(hard_cap=2, soft_cap=2)
        b.admit(2)  # batch full at the cap
        assert not b.can_admit()  # gate closed
        b.discard()  # a scheduled decode is preempted -> one slot freed
        assert b.count == 1
        assert b.can_admit()  # gate reopens for another admit
        # reset() would instead zero the whole count (whole-batch eviction).
        b.reset()
        assert b.count == 0

    def test_decode_budget_discard_underflow_asserts(self):
        # A discard() without a matching admit would drive the count negative and
        # silently disable both caps -- the guard asserts instead.
        from vllm_rbln.v1.core.utils import DecodeBatchBudget

        b = DecodeBatchBudget(hard_cap=2, soft_cap=2)
        with pytest.raises(AssertionError, match="without a matching admit"):
            b.discard()  # count 0 -> would underflow
        b.admit()
        b.discard()  # matched -> count back to 0
        with pytest.raises(AssertionError):
            b.discard()  # underflow again

    def test_schedule_spreads_decode_across_microbatch(self):
        # Under PP the per-step decode batch is sized to ~ceil(active/pp),
        # spreading active decodes across microbatches instead of packing them
        # into one (which would idle the other PP stages).
        import math

        n = 6
        # max_num_seqs=16, pp=2 -> hard cap 8; n=6 active -> soft ceil(6/2)=3.
        sched = create_rbln_scheduler(
            max_num_seqs=16,
            pipeline_parallel_size=2,
            block_size=32,
            max_num_batched_tokens=32,
        )
        reqs = create_requests(
            n, num_tokens=32, block_size=32, req_ids=[f"d{i}" for i in range(n)]
        )
        for r in reqs:
            advance_to_decode(sched, r)
        running_decodes = sum(
            1
            for r in sched.running
            if not is_prefill(r, strict_kv_producer=False, pooling=False)
        )
        out = sched.schedule()
        # At most ceil(active / pp) decodes admitted this step, and at least one.
        assert 1 <= len(out.num_scheduled_tokens) <= math.ceil(running_decodes / 2)

    def test_priority_preemption_discards_admitted_decode(self, monkeypatch):
        # When PRIORITY preempts an already-scheduled decode to free KV, the
        # scheduler discard()s it from the per-step budget so can_admit() isn't
        # stopped on a stale count. The victim was scheduled this step, so
        # discard() fires exactly once.
        from vllm_rbln.v1.core.utils import DecodeBatchBudget

        discard_calls = []
        orig_discard = DecodeBatchBudget.discard

        def spy(self, n=1):
            discard_calls.append(n)
            return orig_discard(self, n)

        monkeypatch.setattr(DecodeBatchBudget, "discard", spy)

        # num_blocks=4 -> 3 usable (block 0 is the null block): one block per
        # prefill (2) leaves exactly one free for a decode boundary block, so
        # only one of the two decodes can grow this step.
        sched = create_rbln_scheduler(
            max_num_batched_tokens=16,
            max_num_seqs=4,
            block_size=16,
            num_blocks=4,
            enable_prefix_caching=False,
            policy="priority",
        )
        victim, trigger = create_requests(
            2, num_tokens=16, block_size=16, req_ids=["victim", "trigger"]
        )
        # Higher priority VALUE == lower scheduling importance == preempted first.
        victim.priority = 1
        trigger.priority = 0
        for r in (victim, trigger):
            advance_to_decode(sched, r)

        out = sched.schedule()

        assert victim.status == RequestStatus.PREEMPTED
        assert trigger.request_id in out.num_scheduled_tokens
        assert discard_calls == [1], (
            "discard() must fire exactly once for the preempted already-scheduled "
            f"decode, got {discard_calls}"
        )


class TestDeferredBlockFree:
    # The ``defer_block_free`` fence (``sched_step_seq``): blocks of a request
    # aborted mid-step must not return to the pool until that step's output is
    # processed, because with several batches in flight (PP) a connector load can
    # refill blocks the in-flight step is still writing. On only when >1 batch is
    # in flight AND the instance is a KV consumer. The fence lives in the copied
    # schedule() and had no unit coverage of its own.

    def test_deferred_free_fenced_by_inflight_step(self):
        sched = create_rbln_scheduler(
            pipeline_parallel_size=2, use_kv_connector=MockKVConfig()
        )
        assert sched.defer_block_free

        request = create_requests(1)[0]
        sched.add_request(request)
        output = sched.schedule()
        assert output.total_num_scheduled_tokens > 0
        assert sched.sched_step_seq == 1
        assert request.last_sched_seq == 1

        block_pool = sched.kv_cache_manager.block_pool
        free_before = block_pool.get_num_free_blocks()
        sched.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        # Fenced: blocks stay out of the pool until the in-flight step drains.
        assert sched.deferred_frees, "blocks must be fenced, not freed"
        assert block_pool.get_num_free_blocks() == free_before

        sched.update_from_output(output, make_model_runner_output(output, 0))
        assert sched.processed_step_seq == 1
        assert not sched.deferred_frees
        assert block_pool.get_num_free_blocks() > free_before

    def test_no_deferred_free_without_multiple_inflight_batches(self):
        # A guard rather than a test of the fence itself: with a single batch in
        # flight (no PP) the whole mechanism has to stay inert even though a KV
        # connector is present, so freeing is immediate and neither counter moves.
        sched = create_rbln_scheduler(use_kv_connector=MockKVConfig())
        assert not sched.defer_block_free

        request = create_requests(1)[0]
        sched.add_request(request)
        output = sched.schedule()
        assert sched.sched_step_seq == 0

        block_pool = sched.kv_cache_manager.block_pool
        free_before = block_pool.get_num_free_blocks()
        sched.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        assert not sched.deferred_frees
        assert block_pool.get_num_free_blocks() > free_before

        # Processing the step leaves the fence untouched: nothing to drain, and
        # the release counter stays with the scheduling one at 0.
        sched.update_from_output(output, make_model_runner_output(output, 0))
        assert sched.processed_step_seq == 0
        assert not sched.deferred_frees

    def test_empty_step_does_not_advance_the_fence(self):
        # The other half of the condition. update_from_output only advances
        # processed_step_seq for a step that has tokens, so a scheduling counter
        # that moved on an empty step would run ahead for good -- the fence would
        # stop clearing and deferred blocks would never return to the pool. Empty
        # steps are normal here: a KV consumer parks requests that wait on a
        # remote KV load.
        sched = create_rbln_scheduler(
            pipeline_parallel_size=2, use_kv_connector=MockKVConfig()
        )
        assert sched.defer_block_free

        output = sched.schedule()  # nothing queued

        assert output.total_num_scheduled_tokens == 0
        assert sched.sched_step_seq == 0

    @pytest.mark.usefixtures("cr13")
    def test_deferred_free_settles_sub_block_state(self):
        # The fenced path releases blocks through pop_blocks_for_free(), so the
        # sub-block bookkeeping has to be settled there as free() settles it.
        # Otherwise the request's hashes outlive it, and its partial block never
        # gets the synthetic hash that keeps it in the LRU.
        sched = create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            sub_block_size=8,
            max_num_batched_tokens=16,
            max_model_len=8192,
            pipeline_parallel_size=2,
            use_kv_connector=MockKVConfig(),
        )
        manager = sched.kv_cache_manager
        # 24 tokens over a 16-token block with 8-token sub-blocks, prefilled in
        # two chunks: one full block plus an 8-token partial. Ordinary caching
        # hashes the full block only, so the partial one's hash can come from
        # nothing but this path -- a multiple of the block size would leave no
        # partial block at all and the assert below would hold either way.
        request = create_requests(1, num_tokens=24)[0]
        sched.add_request(request)
        sched.schedule()
        sched.schedule()
        partial_block = manager.coordinator.get_blocks(request.request_id)[0][-1]

        sched.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)

        assert sched.deferred_frees, "blocks must be fenced, not freed"
        assert request.request_id not in manager._req_sub_hashes
        assert request.request_id not in manager._pending_indexing
        assert partial_block.block_hash is not None


class TestDraftingLookahead:
    """A first chunk was allocated with no drafting lookahead at all, so a
    request whose prefill ends in a block's last slots got no page for the draft
    block that follows it. Upstream zeroes the lookahead only to keep the local
    and remote block counts matching under an async P/D load; that is the
    condition here, rather than every request on its first chunk."""

    LOOKAHEAD = 4

    PROMPT = 32

    def _lookahead_seen(self, use_kv_connector=None, remote_prefill=False):
        sched = create_rbln_scheduler(
            num_speculative_tokens=3,
            use_kv_connector=use_kv_connector,
            enable_prefix_caching=True,
        )
        # ngram is what the helper builds without a draft model, so the two
        # attributes a drafting method would set are set here instead -- they
        # are what the branch reads.
        sched.use_eagle = True
        sched.num_lookahead_tokens = self.LOOKAHEAD

        seen: list[int] = []
        allocate_slots = sched.kv_cache_manager.allocate_slots

        def spy(*args, **kwargs):
            seen.append(kwargs["num_lookahead_tokens"])
            return allocate_slots(*args, **kwargs)

        sched.kv_cache_manager.allocate_slots = spy

        num_tokens = self.PROMPT if remote_prefill else 16
        request = create_requests(1, num_tokens=num_tokens)[0]
        if remote_prefill:
            request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)
        sched.schedule()
        if not remote_prefill:
            assert request.num_computed_tokens == request.num_prompt_tokens
        return seen

    def test_a_first_chunk_gets_the_drafting_lookahead(self):
        assert self._lookahead_seen() == [self.LOOKAHEAD]

    def test_a_synchronous_remote_load_keeps_it(self):
        seen = self._lookahead_seen(
            use_kv_connector=MockKVConfig(matched_tokens=16, is_async=False),
            remote_prefill=True,
        )
        assert seen == [self.LOOKAHEAD]

    def test_an_async_remote_load_still_gets_none(self):
        """The case upstream zeroes it for: an extra block here would leave the
        local and remote block counts mismatched."""
        seen = self._lookahead_seen(
            use_kv_connector=MockKVConfig(matched_tokens=16, is_async=True),
            remote_prefill=True,
        )
        assert seen == [0]


class TestAdmissionCoversFirstDecodeStep:
    """An admitted prefill runs alone to completion, so admission has to cover
    its first spec decode step: the lookahead its last chunk allocates and the
    sampled and draft tokens after it. Admitted on the prompt alone while decodes
    held the pool, the request preempted itself there and threw its prefill
    away, and each re-admission evicted the decodes for another prefill."""

    BLOCK = 16
    NUM_SPEC_TOKENS = 3

    def _admit_beside_decodes(self, prompt_len, num_blocks=7, remote=False, **config):
        """Two decodes take two blocks each, leaving two of the six free, then
        a prompt of ``prompt_len`` arrives, with its KV on a remote prefill
        engine if ``remote``. Returns the scheduler and it."""
        sched = create_rbln_scheduler(
            block_size=self.BLOCK,
            max_num_batched_tokens=self.BLOCK,
            max_model_len=4 * self.BLOCK,
            num_blocks=num_blocks,
            max_num_seqs=4,
            num_speculative_tokens=self.NUM_SPEC_TOKENS,
            **config,
        )
        for n in range(2):
            prompt = [100 * (n + 1) + i for i in range(self.BLOCK + 1)]
            sched.add_request(make_request(f"d{n}", prompt, self.BLOCK, max_tokens=8))
        while any(
            r.num_computed_tokens < r.num_prompt_tokens for r in sched.requests.values()
        ):
            self._step(sched)

        request = make_request(
            "v", [900 + i for i in range(prompt_len)], self.BLOCK, max_tokens=4
        )
        if remote:
            request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)
        return sched, request

    def _run(self, sched):
        for _ in range(100):
            if not sched.requests:
                break
            self._step(sched)

    def test_a_prompt_short_of_its_lookahead_does_not_livelock_the_decodes(self):
        # Without prefix caching a resumed prompt restarts from its first chunk,
        # which fits and evicts the decodes; its last chunk then preempts it
        # again. A prefix hit would make the resume start on that last chunk,
        # whose own allocation fails before the decodes are evicted.
        sched, _ = self._admit_beside_decodes(32, enable_prefix_caching=False)
        self._run(sched)

        assert not sched.requests

    @classmethod
    def _step(cls, sched):
        out = sched.schedule()
        output = make_model_runner_output(out)
        # A partial prefill samples nothing; a full prompt or a decode samples
        # one token and is drafted for.
        sampled = [
            sched.requests[rid].num_computed_tokens >= sched.requests[rid].num_tokens
            for rid in output.req_ids
        ]
        output.sampled_token_ids = [[7] if s else [] for s in sampled]
        sched.update_from_output(out, output)
        sched.update_draft_token_ids(
            DraftTokenIds(
                output.req_ids,
                [[7] * cls.NUM_SPEC_TOKENS if s else [] for s in sampled],
            )
        )

    @pytest.mark.usefixtures("cr13")
    # Both prompts take two chunks. 32: the last chunk's lookahead needs a third
    # block. 26: 26 + 3 fits two blocks, but the first decode step needs
    # 26 + 1 + 3 + 3 slots.
    @pytest.mark.parametrize("prompt_len", [32, 26])
    @pytest.mark.parametrize("sub_block_cache", [False, True])
    def test_prompt_finishes_unpreempted_while_decodes_hold_the_pool(
        self, prompt_len, sub_block_cache
    ):
        sched, request = self._admit_beside_decodes(
            prompt_len,
            enable_prefix_caching=True,
            sub_block_size=8 if sub_block_cache else None,
            additional_config={"enable_sub_block_cache": sub_block_cache},
        )
        # The check sits in the scheduler so it covers both managers.
        assert isinstance(sched.kv_cache_manager, RBLNKVCacheManager) == (
            sub_block_cache
        )
        self._run(sched)

        assert not sched.requests
        assert request.num_preemptions == 0

    def test_the_watermark_stays_free_on_top_of_the_first_decode_step(self):
        sched, request = self._admit_beside_decodes(
            26, enable_prefix_caching=True, num_blocks=8
        )
        # The three free blocks hold the prompt through its first decode step,
        # but not with a watermark block kept free on top.
        sched.kv_cache_manager.watermark_blocks = 1
        out = sched.schedule()

        assert set(out.num_scheduled_tokens) == {"d0", "d1"}
        assert request.num_computed_tokens == 0

    def test_an_async_load_waits_for_its_first_decode_step_lookahead(self):
        # An async load allocates no lookahead, so the local and remote block
        # counts match, but its first decode step still needs it: 26 + 1 + 3
        # tokens fit the two free blocks, the lookahead does not.
        sched, request = self._admit_beside_decodes(
            26,
            enable_prefix_caching=True,
            remote=True,
            use_kv_connector=MockKVConfig(
                matched_tokens=25, is_async=True, kv_role="kv_consumer"
            ),
        )
        out = sched.schedule()

        assert set(out.num_scheduled_tokens) == {"d0", "d1"}
        assert request.status == RequestStatus.WAITING
        assert request.num_computed_tokens == 0


class TestAdmissionCoversMambaBoundaryBlock:
    """A chunk crossing an align-mode Mamba block boundary holds the previous
    state block beside the new one until the next chunk. Admitted on the
    full-sequence count alone, a three-block prompt preempted itself on its
    last boundary while decodes held the rest of the pool. Prefix caching is
    off: a resume's prefix hit raises the count and hides the loop."""

    BLOCK = 16

    def _scheduler(self, num_speculative_tokens, num_blocks=11, **config):
        full = full_attention_spec(self.BLOCK)
        state = MambaSpec(
            block_size=self.BLOCK,
            shapes=((full.page_size_bytes,),),
            dtypes=(torch.uint8,),
            mamba_cache_mode="align",
        )
        # By default the decodes leave exactly the prompt's count free: three
        # attention blocks and one state block.
        return create_rbln_scheduler(
            block_size=self.BLOCK,
            max_num_batched_tokens=self.BLOCK,
            max_model_len=5 * self.BLOCK,
            num_blocks=num_blocks,
            max_num_seqs=4,
            num_speculative_tokens=num_speculative_tokens,
            mamba_cache_mode="align",
            kv_cache_config=make_kv_cache_config([full, state], num_blocks),
            **config,
        )

    @staticmethod
    def _step(sched, num_speculative_tokens):
        out = sched.schedule()
        output = make_model_runner_output(out)
        sampled = [
            sched.requests[rid].num_computed_tokens >= sched.requests[rid].num_tokens
            for rid in output.req_ids
        ]
        output.sampled_token_ids = [[7] if s else [] for s in sampled]
        sched.update_from_output(out, output)
        if num_speculative_tokens:
            sched.update_draft_token_ids(
                DraftTokenIds(
                    output.req_ids,
                    [[7] * num_speculative_tokens if s else [] for s in sampled],
                )
            )

    @pytest.mark.parametrize("num_speculative_tokens", [None, 3])
    def test_prompt_waits_for_the_decodes_instead_of_preempting_itself(
        self, num_speculative_tokens
    ):
        sched = self._scheduler(num_speculative_tokens)
        for n in range(2):
            prompt = [100 * (n + 1) + i for i in range(self.BLOCK + 1)]
            sched.add_request(make_request(f"d{n}", prompt, self.BLOCK, max_tokens=8))
        while any(
            r.num_computed_tokens < r.num_prompt_tokens for r in sched.requests.values()
        ):
            self._step(sched, num_speculative_tokens)
        request = make_request(
            "v", [900 + i for i in range(2 * self.BLOCK + 8)], self.BLOCK, max_tokens=4
        )
        sched.add_request(request)

        for _ in range(100):
            if not sched.requests:
                break
            self._step(sched, num_speculative_tokens)

        assert not sched.requests
        assert request.num_preemptions == 0

    def test_resume_from_a_free_hit_block_is_admitted(self):
        # The first chunk reads the hit's state block, which the count already
        # holds as an evictable hit, so it is not the boundary block on top.
        # Seven usable blocks hold the peak: five attention, two state.
        sched = self._scheduler(None, num_blocks=8, enable_prefix_caching=True)
        donor = [100 + i for i in range(3 * self.BLOCK + 1)]
        sched.add_request(make_request("d", donor, self.BLOCK, max_tokens=2))
        for _ in range(100):
            if not sched.requests:
                break
            self._step(sched, None)
        request = make_request(
            "h",
            donor[: 3 * self.BLOCK] + [900 + i for i in range(self.BLOCK + 11)],
            self.BLOCK,
            max_tokens=2,
        )
        sched.add_request(request)

        out = sched.schedule()

        assert request.num_computed_tokens - out.num_scheduled_tokens["h"] == (
            3 * self.BLOCK
        )


class TestSyncKVLoads:
    """The model runner starts a connector's loads after the forward unless the
    step says it holds a synchronous one, so a step that admits a synchronous
    external hit has to say so, or the forward reads blocks not yet loaded."""

    def test_a_synchronous_external_hit_is_flagged(self):
        sched = create_rbln_scheduler(
            use_kv_connector=MockKVConfig(matched_tokens=16, is_async=False)
        )
        request = create_requests(1, num_tokens=32)[0]
        request.kv_transfer_params = {"do_remote_prefill": True}
        sched.add_request(request)

        output = sched.schedule()

        # Only the 16 tokens past the hit are computed this step.
        assert output.num_scheduled_tokens[request.request_id] == 16
        assert output.has_sync_kv_loads


class TestEcTransferPending:
    """A request whose encoder outputs are still in transit is held back,
    waiting or running, and scheduled once they arrive."""

    @staticmethod
    def _scheduler():
        sched = create_rbln_scheduler(
            max_num_seqs=4, max_num_batched_tokens=8, max_model_len=64
        )
        sched.ec_connector = ECConnectorInTransit()
        return sched

    @staticmethod
    def _request():
        # The image sits past the first two chunks, so no chunk here encodes it.
        return make_request("0", list(range(24)), 16, mm_features=[image_at(20, 4)])

    def test_a_waiting_request(self):
        sched = self._scheduler()
        sched.add_request(self._request())

        assert sched.schedule().num_scheduled_tokens == {}
        sched.ec_connector.arrived = True
        assert sched.schedule().num_scheduled_tokens == {"0": 8}

    def test_a_running_request(self):
        sched = self._scheduler()
        sched.ec_connector.arrived = True
        sched.add_request(self._request())
        out = sched.schedule()
        sched.update_from_output(out, make_model_runner_output(out))

        sched.ec_connector.arrived = False
        assert sched.schedule().num_scheduled_tokens == {}
        sched.ec_connector.arrived = True
        assert sched.schedule().num_scheduled_tokens == {"0": 8}


class TestEcConsumerEncodesNothing:
    """An image the connector cannot supply would be encoded locally, which an EC
    consumer has no vision encoder for."""

    @staticmethod
    def _schedule(*, is_producer):
        sched = create_rbln_scheduler(
            max_num_seqs=4, max_num_batched_tokens=8, max_model_len=64
        )
        sched.ec_connector = ECConnectorInTransit(is_producer=is_producer)
        sched.ec_connector.arrived = True
        sched.max_num_encoder_input_tokens = 16
        sched.encoder_cache_manager = EncoderCacheManager(cache_size=16)
        request = make_request("0", list(range(24)), 16, mm_features=[image_at(0, 4)])
        sched.add_request(request)
        return sched, request, sched.schedule()

    def test_the_consumer_fails_the_request(self):
        sched, request, out = self._schedule(is_producer=False)

        assert out.num_scheduled_tokens == {}
        sched.update_from_output(out, make_model_runner_output(out))
        assert request.status == RequestStatus.FINISHED_ERROR

    def test_ec_both_encodes_it(self):
        _, request, out = self._schedule(is_producer=True)

        assert out.scheduled_encoder_inputs == {"0": [0]}
        assert request.status == RequestStatus.RUNNING


class TestPrefixCoveredImage:
    """An image a prefix hit covers needs no encoder run, so its payload is dropped on
    the way to the worker; an M-RoPE model still reads the grid to place the tokens
    after it."""

    @staticmethod
    def _image():
        def elem(data, keep_on_cpu):
            return MultiModalFieldElem(
                data=data, field=MultiModalBatchedField(keep_on_cpu=keep_on_cpu)
            )

        return MultiModalFeatureSpec(
            data=MultiModalKwargsItem(
                {
                    "pixel_values": elem(torch.zeros(4), keep_on_cpu=False),
                    "image_grid_thw": elem(torch.tensor([1, 2, 2]), keep_on_cpu=True),
                }
            ),
            modality="image",
            identifier="image@0",
            mm_position=PlaceholderRange(offset=0, length=4),
        )

    @pytest.mark.parametrize("uses_mrope", [True, False])
    def test_the_worker_gets_what_upstream_sends(self, uses_mrope):
        sched = create_rbln_scheduler(
            enable_prefix_caching=True, max_num_batched_tokens=16, max_model_len=64
        )
        sched.model_uses_mrope = uses_mrope
        sched.max_num_encoder_input_tokens = 16
        sched.encoder_cache_manager = EncoderCacheManager(cache_size=16)
        prompt = list(range(33))
        sched.add_request(make_request("a", prompt, 16, mm_features=[self._image()]))
        _drain(sched)
        sched.add_request(make_request("b", prompt, 16, mm_features=[self._image()]))
        (new_req,) = sched.schedule().scheduled_new_reqs

        assert new_req.num_computed_tokens >= 4
        data = new_req.mm_features[0].data
        if uses_mrope:
            assert data is not None and set(data) == {"image_grid_thw"}
        else:
            assert data is None


class TestMultimodalDraftEncoderLookahead:
    @staticmethod
    def _scheduler(*, encoder_budget=None, cache_size=None, num_mtp_layers=None):
        from vllm.v1.structured_output import StructuredOutputManager

        from tests.vllm.vllm_config import make_vllm_config

        config = make_vllm_config(
            model="Qwen/Qwen3.5-4B",
            max_model_len=8192,
            max_num_seqs=1,
            max_num_batched_tokens=128,
            enable_prefix_caching=False,
            limit_mm_per_prompt={"image": 2, "video": 0},
            mm_processor_kwargs={"min_pixels": 1024, "max_pixels": 262144},
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        )
        if num_mtp_layers is not None:
            hf_config = config.speculative_config.draft_model_config.hf_config
            hf_config.n_predict = num_mtp_layers
        config.cache_config.num_gpu_blocks = 64
        sched = RBLNScheduler(
            vllm_config=config,
            kv_cache_config=make_kv_cache_config([full_attention_spec(1024)], 64),
            block_size=1024,
            log_stats=True,
            structured_output_manager=StructuredOutputManager(config),
        )
        if encoder_budget is not None:
            sched.max_num_encoder_input_tokens = encoder_budget
        if cache_size is not None:
            sched.encoder_cache_manager = EncoderCacheManager(cache_size=cache_size)
        return sched

    @pytest.mark.parametrize("num_mtp_layers", [2, 3])
    @pytest.mark.parametrize("draft_accepts_mm", [False, True])
    def test_multi_module_limit_applies_only_to_multimodal_drafters(
        self, monkeypatch, num_mtp_layers, draft_accepts_mm
    ):
        if not draft_accepts_mm:
            from vllm_rbln.models.glm5_next.model import Glm5NextMTP

            monkeypatch.setattr(
                rbln_scheduler,
                "get_model_architecture",
                lambda config: (Glm5NextMTP, "Glm5NextMTP"),
            )
        if draft_accepts_mm:
            with pytest.raises(
                NotImplementedError, match="num_prefill_lookahead_tokens=1"
            ):
                self._scheduler(num_mtp_layers=num_mtp_layers)
        else:
            sched = self._scheduler(num_mtp_layers=num_mtp_layers)
            assert sched.num_prefill_lookahead == 3
            sched.add_request(
                make_request(
                    "image",
                    list(range(384)),
                    1024,
                    mm_features=[image_at(128, 64)],
                )
            )
            out = sched.schedule()
            assert out.num_scheduled_tokens == {"image": 128}
            assert out.scheduled_encoder_inputs == {}

    def test_external_mm_drafting_doubles_existing_encoder_allowances(
        self, monkeypatch
    ):
        class Draft:
            supports_multimodal_embeddings = False

        monkeypatch.setattr(
            rbln_scheduler, "get_model_architecture", lambda config: (Draft, "Draft")
        )
        baseline = self._scheduler()
        Draft.supports_multimodal_embeddings = True
        sched = self._scheduler()

        assert sched.num_prefill_lookahead == baseline.num_prefill_lookahead == 1
        assert (
            sched.max_num_encoder_input_tokens
            == 2 * baseline.max_num_encoder_input_tokens
        )
        assert (
            sched.encoder_cache_manager.cache_size
            == 2 * baseline.encoder_cache_manager.cache_size
        )

    @pytest.mark.parametrize("running", [False, True])
    @pytest.mark.parametrize("draft_accepts_mm", [False, True])
    @pytest.mark.parametrize("with_text_prefix", [False, True])
    def test_encodes_an_image_starting_just_after_the_target_chunk(
        self,
        monkeypatch,
        running,
        draft_accepts_mm,
        with_text_prefix,
    ):
        class Draft:
            supports_multimodal_embeddings = draft_accepts_mm

        monkeypatch.setattr(
            rbln_scheduler, "get_model_architecture", lambda config: (Draft, "Draft")
        )
        sched = self._scheduler()
        offset = 256 if running else 128
        feature = image_at(offset, 64)
        if with_text_prefix:
            feature.mm_position = PlaceholderRange(
                offset=offset - 8,
                length=72,
                is_embed=torch.tensor([False] * 8 + [True] * 64),
            )
        request = make_request("image", list(range(384)), 1024, mm_features=[feature])
        sched.add_request(request)
        if running:
            out = sched.schedule()
            sched.update_from_output(out, make_model_runner_output(out))

        out = sched.schedule()

        assert out.num_scheduled_tokens == {"image": 128}
        assert out.scheduled_encoder_inputs == (
            {"image": [0]} if draft_accepts_mm else {}
        )

    @pytest.mark.parametrize("draft_accepts_mm", [False, True])
    def test_a_multimodal_drafter_doubles_the_encoder_allowances(
        self, monkeypatch, draft_accepts_mm
    ):
        from vllm_rbln.models.qwen3_5.model import Qwen3_5MTP

        monkeypatch.setattr(
            Qwen3_5MTP, "supports_multimodal_embeddings", draft_accepts_mm
        )
        monkeypatch.setattr(
            Qwen3_5MTP,
            "supports_rbln_multimodal_embeddings",
            draft_accepts_mm,
            raising=False,
        )
        sched = self._scheduler()
        base = Scheduler(
            vllm_config=sched.vllm_config,
            kv_cache_config=sched.kv_cache_config,
            block_size=1024,
            log_stats=True,
            structured_output_manager=sched.structured_output_manager,
        )
        factor = 2 if draft_accepts_mm else 1
        assert sched.max_num_encoder_input_tokens == (
            factor * base.max_num_encoder_input_tokens
        )
        assert sched.encoder_cache_manager.cache_size == (
            factor * base.encoder_cache_manager.cache_size
        )

    def test_encoder_budget_backpressure_leaves_the_lookahead_unencoded(self):
        # Upstream does not shorten the chunk for the drafter's read-ahead into
        # an image the budget leaves out; the drafter takes token embeddings.
        sched = self._scheduler(encoder_budget=64, cache_size=128)
        request = make_request(
            "images",
            list(range(256)),
            1024,
            mm_features=[image_at(64, 64), image_at(128, 64)],
        )
        sched.add_request(request)

        out = sched.schedule()
        assert out.num_scheduled_tokens == {"images": 128}
        assert out.scheduled_encoder_inputs == {"images": [0]}
        sched.update_from_output(out, make_model_runner_output(out))
        out = sched.schedule()
        assert out.num_scheduled_tokens == {"images": 128}
        assert out.scheduled_encoder_inputs == {"images": [1]}

    @pytest.mark.parametrize("draft_accepts_mm", [False, True])
    def test_ec_saves_use_the_effective_encoder_window(
        self, monkeypatch, draft_accepts_mm
    ):
        class Draft:
            supports_multimodal_embeddings = draft_accepts_mm

        monkeypatch.setattr(
            rbln_scheduler, "get_model_architecture", lambda config: (Draft, "Draft")
        )
        sched = self._scheduler()
        request = make_request(
            "image", list(range(384)), 1024, mm_features=[image_at(128, 64)]
        )
        sched.encoder_cache_manager.allocate(request, 0)
        connector = Mock(
            spec=rbln_scheduler.RblnECCPUConnector, is_producer=True, is_consumer=False
        )
        sched.ec_connector = connector

        result = sched._try_schedule_encoder_inputs(
            request,
            0,
            128,
            sched.max_num_encoder_input_tokens,
            shift_computed_tokens=sched.num_prefill_lookahead,
        )

        assert result[0] == []
        assert result[1] == 128
        if draft_accepts_mm:
            connector.update_state_after_cache_hit.assert_called_once_with(request, 0)
        else:
            connector.update_state_after_cache_hit.assert_not_called()

    @pytest.mark.parametrize("offset, first_length", [(0, 1), (64, 256)])
    def test_adjacent_images_make_progress(self, offset, first_length):
        sched = self._scheduler()
        request = make_request(
            "images",
            list(range(640)),
            1024,
            mm_features=[
                image_at(offset, first_length),
                image_at(offset + first_length, 256),
            ],
        )
        sched.add_request(request)

        while request.num_computed_tokens < len(request.prompt_token_ids):
            before = request.num_computed_tokens
            out = sched.schedule()
            assert out.num_scheduled_tokens.get("images", 0) > 0, before
            sched.update_from_output(out, make_model_runner_output(out))


def test_eagle_steps_through_adjacent_images_with_a_one_image_encoder_cache():
    """The drafter's look-ahead shifted the encoder window into the second image
    and deferred freeing the first, so with a cache that holds one image the
    request scheduled zero tokens forever."""
    sched = create_rbln_scheduler(
        max_num_seqs=4, max_num_batched_tokens=8, max_model_len=64
    )
    # ngram is what the helper builds without a draft model; these are what
    # EAGLE sets.
    sched.use_eagle = True
    sched.num_prefill_lookahead = 1
    sched.max_num_encoder_input_tokens = 4
    sched.encoder_cache_manager = EncoderCacheManager(cache_size=4)
    request = make_request(
        "0", list(range(16)), 16, mm_features=[image_at(4, 4), image_at(8, 4)]
    )
    sched.add_request(request)

    for _ in range(2):
        out = sched.schedule()
        assert out.num_scheduled_tokens == {"0": 8}
        sched.update_from_output(out, make_model_runner_output(out))


def test_a_request_the_encoder_cache_cannot_take_yields_its_turn():
    # Another request's image fills the encoder cache, so "image" schedules
    # nothing this step and the text request behind it runs instead.
    sched = create_rbln_scheduler(max_num_batched_tokens=32, max_model_len=64)
    sched.max_num_encoder_input_tokens = 8
    sched.encoder_cache_manager = EncoderCacheManager(cache_size=8)
    holder = make_request("holder", list(range(20)), 16, mm_features=[image_at(2, 8)])
    sched.encoder_cache_manager.allocate(holder, 0)
    images = [image_at(0, 8)]
    sched.add_request(make_request("image", list(range(20)), 16, mm_features=images))
    sched.add_request(make_request("text", list(range(200, 220)), 16))

    assert sched.schedule().num_scheduled_tokens == {"text": 20}


@pytest.mark.parametrize("enable_prefix_caching", [True, False])
def test_short_conv_ring_steps_end_on_every_block_boundary(
    monkeypatch, enable_prefix_caching
):
    # The second image does not fit the one-image encoder cache beside the
    # first, so the first step stops at 6; with prefix caching on, the next one
    # stops at the block end, where a hit resumes the ring it stores.
    monkeypatch.setattr(rbln_scheduler, "has_short_conv_ring", lambda config: True)
    sched = create_rbln_scheduler(
        max_num_seqs=4,
        enable_prefix_caching=enable_prefix_caching,
        block_size=8,
        max_num_batched_tokens=8,
        max_model_len=64,
    )
    sched.max_num_encoder_input_tokens = 4
    sched.encoder_cache_manager = EncoderCacheManager(cache_size=4)
    request = make_request(
        "0", list(range(32)), 8, mm_features=[image_at(2, 4), image_at(6, 4)]
    )
    sched.add_request(request)

    steps = []
    while request.num_computed_tokens < 32:
        out = sched.schedule()
        steps.append(out.num_scheduled_tokens["0"])
        sched.update_from_output(out, make_model_runner_output(out))

    assert steps == ([6, 2, 8, 8, 8] if enable_prefix_caching else [6, 8, 8, 8, 2])


def test_short_conv_ring_admission_ends_on_a_block_boundary(monkeypatch):
    # A prefill chunk twice the block would carry a new request past its first
    # block boundary.
    monkeypatch.setattr(rbln_scheduler, "has_short_conv_ring", lambda config: True)
    sched = create_rbln_scheduler(
        enable_prefix_caching=True,
        block_size=8,
        max_num_batched_tokens=16,
        max_model_len=64,
    )
    request = make_request("0", list(range(32)), 8)
    sched.add_request(request)

    out = sched.schedule()

    assert out.num_scheduled_tokens == {"0": 8}


class TestStateBoundaryAdmission:
    """An align-mode hybrid admits a pulled request whose producer names the
    prompt's last block boundary: block 16, a 40-token prompt, 39 received."""

    @staticmethod
    def _scheduler(
        monkeypatch,
        *,
        sends_state_boundary,
        is_async=False,
        in_multi=False,
        num_speculative_tokens=None,
    ):
        from vllm.v1.core.single_type_kv_cache_manager import (
            register_all_kvcache_specs,
        )
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

        from tests.vllm.v1.core.utils import MockKVConnector
        from vllm_rbln.platform import RblnPlatform
        from vllm_rbln.v1.kv_cache import RBLNMambaSpec

        register_all_kvcache_specs(None)
        RblnPlatform.register_custom_kv_cache_specs(None)
        monkeypatch.setattr(
            MockKVConnector,
            "connector_scheduler",
            SimpleNamespace(sends_state_boundary=sends_state_boundary),
            raising=False,
        )
        full = full_attention_spec(16)
        state = RBLNMambaSpec(
            block_size=16,
            shapes=((full.page_size_bytes,),),
            dtypes=(torch.uint8,),
            mamba_cache_mode="align",
        )
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["attn"], full),
                KVCacheGroupSpec(["state"], state),
            ],
            prefix_cache_retention_interval=0,
        )
        return create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=16,
            max_num_batched_tokens=16,
            max_model_len=128,
            num_blocks=64,
            use_kv_connector=MockKVConfig(
                matched_tokens=39, is_async=is_async, in_multi_connector=in_multi
            ),
            kv_cache_config=config,
            num_speculative_tokens=num_speculative_tokens,
        )

    @pytest.mark.parametrize("in_multi", [False, True])
    @pytest.mark.parametrize("sends_state_boundary", [True, False])
    def test_the_boundary_block_is_allocated_where_the_connector_sends_it(
        self, monkeypatch, sends_state_boundary, in_multi
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
            MultiConnector,
        )

        from vllm_rbln.v1.kv_cache import REMOTE_STATE_BOUNDARY

        # The mock child is not `SupportsHMA`, which a hybrid engine requires.
        monkeypatch.setattr(
            MultiConnector, "all_children_support_hma", classmethod(lambda *_: True)
        )
        sched = self._scheduler(
            monkeypatch,
            sends_state_boundary=sends_state_boundary,
            in_multi=in_multi,
        )
        assert isinstance(sched.connector, MultiConnector) is in_multi
        request = make_request("d", list(range(40)), 16)
        request.kv_transfer_params = {
            "do_remote_prefill": True,
            REMOTE_STATE_BOUNDARY: 32,
        }
        sched.add_request(request)

        out = sched.schedule()

        assert out.num_scheduled_tokens["d"] == 1
        state = sched.kv_cache_manager.coordinator.single_type_managers[1]
        blocks = state.req_to_blocks["d"]
        assert [b.is_null for b in blocks] == [True, not sends_state_boundary, False]

    # n-gram drops no block; the `True` row has the scheduler treat it as an
    # EAGLE/MTP drafter, whose block drop moves the boundary one block back.
    @pytest.mark.parametrize(
        ("drops_eagle_block", "boundary"), [(False, 32), (True, 16)]
    )
    def test_a_speculating_consumer_allocates_the_boundary_block(
        self, monkeypatch, drops_eagle_block, boundary
    ):
        from vllm.config import SpeculativeConfig

        from vllm_rbln.v1.kv_cache import REMOTE_STATE_BOUNDARY

        monkeypatch.setattr(
            SpeculativeConfig, "use_eagle", lambda self: drops_eagle_block
        )
        sched = self._scheduler(
            monkeypatch, sends_state_boundary=True, num_speculative_tokens=1
        )
        request = make_request("d", list(range(40)), 16)
        request.kv_transfer_params = {
            "do_remote_prefill": True,
            REMOTE_STATE_BOUNDARY: boundary,
        }
        sched.add_request(request)

        sched.schedule()

        state = sched.kv_cache_manager.coordinator.single_type_managers[1]
        assert not state.req_to_blocks["d"][boundary // 16 - 1].is_null

    @pytest.mark.parametrize("failure", [None, "fail", "recompute"])
    def test_a_failed_receive_leaves_no_cache_hit(self, monkeypatch, failure):
        from vllm.v1.core.sched import scheduler as upstream_scheduler
        from vllm.v1.outputs import KVConnectorOutput

        from tests.vllm.v1.core.utils import MockKVConnector
        from vllm_rbln.v1.kv_cache import REMOTE_STATE_BOUNDARY

        # The `fail` row finishes the request, and upstream's
        # `_connector_finished` asserts one KV cache group unless the
        # connector is `SupportsHMA`.
        monkeypatch.setattr(upstream_scheduler, "SupportsHMA", MockKVConnector)
        monkeypatch.setattr(
            MockKVConnector,
            "request_finished_all_groups",
            lambda self, request, block_ids: (False, None),
            raising=False,
        )
        sched = self._scheduler(monkeypatch, sends_state_boundary=True, is_async=True)
        if failure is not None:
            sched.recompute_kv_load_failures = failure == "recompute"
        request = make_request("d", list(range(40)), 16)
        request.kv_transfer_params = {
            "do_remote_prefill": True,
            REMOTE_STATE_BOUNDARY: 32,
        }
        sched.add_request(request)
        out = sched.schedule()
        state = sched.kv_cache_manager.coordinator.single_type_managers[1]
        assert not state.req_to_blocks["d"][1].is_null

        output = make_model_runner_output(out)
        output.kv_connector_output = KVConnectorOutput(
            finished_recving={"d"},
            failed_recving={"d"} if failure else set(),
        )
        sched.update_from_output(out, output)
        sched.schedule()

        probe = make_request("probe", list(range(40)), 16)
        _, hit, _ = sched.kv_cache_manager.coordinator.find_longest_cache_hit(
            probe.block_hashes, 39
        )
        assert hit == (32 if failure is None else 0)


class TestFineGrainedPrefixHit:
    """An align-mode hybrid with prefix_match_unit (16) below block_size (64)
    resumes a longer sibling of a prompt at the prompt's last 16-token boundary."""

    @staticmethod
    def _scheduler(num_speculative_tokens=None):
        from vllm.v1.core.single_type_kv_cache_manager import (
            register_all_kvcache_specs,
        )
        from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec

        from vllm_rbln.platform import RblnPlatform
        from vllm_rbln.v1.kv_cache import RBLNMambaSpec

        register_all_kvcache_specs(None)
        RblnPlatform.register_custom_kv_cache_specs(None)
        full = full_attention_spec(64)
        state = RBLNMambaSpec(
            block_size=64,
            shapes=((full.page_size_bytes,),),
            dtypes=(torch.uint8,),
            mamba_cache_mode="align",
        )
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(["attn"], full),
                KVCacheGroupSpec(["state"], state),
            ],
            prefix_cache_retention_interval=0,
        )
        return create_rbln_scheduler(
            enable_prefix_caching=True,
            block_size=64,
            max_num_batched_tokens=16,
            max_model_len=256,
            num_blocks=64,
            kv_cache_config=config,
            hash_block_size=16,
            num_speculative_tokens=num_speculative_tokens,
        )

    @staticmethod
    def _step(sched):
        out = sched.schedule()
        req_ids = list(out.num_scheduled_tokens)
        # A chunk that ends inside the prompt samples nothing; schedule() has
        # already advanced num_computed_tokens.
        done = {
            r
            for r in req_ids
            if sched.requests[r].num_computed_tokens
            >= sched.requests[r].num_prompt_tokens
        }
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=req_ids,
                sampled_token_ids=[[7] if r in done else [] for r in req_ids],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        return out

    def _run(self, sched, req_id, prompt):
        sched.add_request(make_request(req_id, prompt, 16, max_tokens=1))
        copies: list = []
        while req_id in sched.requests:
            out = self._step(sched)
            copies += out.kv_cache_block_copies or []
        return copies

    def test_the_copies_a_mid_block_hit_needs_reach_the_runner(self):
        sched = self._scheduler()
        prompt = list(range(100, 140))
        # The prompt's state at token 32 is copied out of the block the next
        # chunk keeps running in.
        assert self._run(sched, "first", prompt)

        sched.add_request(make_request("sibling", prompt + [1] * 20, 16, max_tokens=1))
        out = self._step(sched)
        assert sched.requests["sibling"].num_computed_tokens == 32 + 16
        assert out.kv_cache_block_copies

    # An EAGLE/MTP drafter resumes one unit below the prompt's last boundary:
    # 84 tokens resume at 64, a block boundary, and 100 at 80, inside block 1.
    @pytest.mark.parametrize(("prompt_len", "hit"), [(84, 64), (100, 80)])
    def test_an_eagle_sibling_resumes_one_unit_below_the_prompt_tail(
        self, monkeypatch, prompt_len, hit
    ):
        from vllm.config import SpeculativeConfig

        monkeypatch.setattr(SpeculativeConfig, "use_eagle", lambda self: True)
        sched = self._scheduler(num_speculative_tokens=1)
        prompt = list(range(100, 100 + prompt_len))
        self._run(sched, "first", prompt)

        sched.add_request(make_request("sibling", prompt + [1] * 20, 16, max_tokens=1))
        self._step(sched)
        assert sched.requests["sibling"].num_computed_tokens == hit + 16


def test_a_step_s_drafts_come_with_its_output():
    sched = create_rbln_scheduler(max_num_batched_tokens=16, num_speculative_tokens=2)
    sched.add_request(make_request("a", list(range(8)), 16, max_tokens=8))
    out = sched.schedule()
    base = make_model_runner_output(out, 7)

    sched.update_from_output(
        out,
        RBLNModelRunnerOutput(
            **{f.name: getattr(base, f.name) for f in dataclasses.fields(base)},
            draft_token_ids=DraftTokenIds(["a"], [[5, 6]]),
        ),
    )

    # The last prompt chunk sampled a token, so the request takes its drafts.
    assert sched.requests["a"].spec_token_ids == [5, 6]
    assert sched.schedule().scheduled_spec_decode_tokens == {"a": [5, 6]}
