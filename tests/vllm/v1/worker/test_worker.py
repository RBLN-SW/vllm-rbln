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

# RBLNWorker: device-id selection, memory sizing, and
# compile/warmup control flow, reachable on CPU once WorkerBase.__init__ is
# patched out. Device execution stays in the e2e tier.

import inspect
import json
import os
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import vllm.platforms.interface as platform_interface
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from torch._dynamo.exc import BackendCompilerFailed
from vllm.config import ProfilerConfig, get_current_vllm_config
from vllm.tracing import otel
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

import vllm_rbln.v1.worker.dynamic_kv_sizer as dks
import vllm_rbln.v1.worker.utils as worker_utils
import vllm_rbln.v1.worker.worker as wm
from vllm_rbln.config import RBLNConfig
from vllm_rbln.platform import RblnPlatform
from vllm_rbln.v1.worker.spec_decode.eagle.speculator import EagleSpeculator
from vllm_rbln.v1.worker.worker import (
    RBLNWorker,
    init_worker_distributed_environment,
)


def _make_vllm_config(
    *,
    world_size=1,
    data_parallel_size=1,
    data_parallel_rank=0,
    data_parallel_rank_local=None,
    world_size_across_dp=1,
    assigned_physical_gpu_ids=None,
    profiler=None,
    additional_config=None,
    backend="uni",
):
    return SimpleNamespace(
        profiler_config=SimpleNamespace(profiler=profiler),
        parallel_config=SimpleNamespace(
            distributed_executor_backend=backend,
            rank=0,
            world_size=world_size,
            tensor_parallel_size=world_size,
            pipeline_parallel_size=1,
            data_parallel_size=data_parallel_size,
            data_parallel_rank=data_parallel_rank,
            data_parallel_rank_local=data_parallel_rank_local,
            world_size_across_dp=world_size_across_dp,
            local_world_size=world_size,
            data_parallel_size_local=data_parallel_size,
            assigned_physical_gpu_ids=assigned_physical_gpu_ids,
            disable_custom_all_reduce=False,
        ),
        model_config=SimpleNamespace(max_model_len=4096, quantization=None),
        cache_config=SimpleNamespace(
            gpu_memory_utilization=0.9,
            num_gpu_blocks=None,
            num_gpu_blocks_override=None,
            block_size=16,
        ),
        speculative_config=None,
        scheduler_config=SimpleNamespace(),
        device_config=SimpleNamespace(device=torch.device("cpu"), device_type="cpu"),
        kv_transfer_config=None,
        is_mm_encoder_only=False,
        additional_config=(
            additional_config if additional_config is not None else RBLNConfig()
        ),
    )


def _fake_super_init(
    self, vllm_config, local_rank, rank, distributed_init_method, is_driver_worker=False
):
    # Stand-in for WorkerBase.__init__ that skips real device setup.
    self.vllm_config = vllm_config
    self.local_rank = local_rank
    self.rank = rank
    self.distributed_init_method = distributed_init_method
    self.is_driver_worker = is_driver_worker
    self.model_config = vllm_config.model_config
    self.parallel_config = vllm_config.parallel_config
    self.parallel_config.rank = rank
    self.cache_config = vllm_config.cache_config
    self.scheduler_config = vllm_config.scheduler_config
    self.device_config = vllm_config.device_config


@pytest.fixture(autouse=True)
def _env_cleanup(monkeypatch):
    # Save/restore the process env vars the worker touches.
    keys = [
        "RBLN_VISIBLE_DEVICES",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "RCCL_PORT_GEN",
        "RBLN_NUM_THREADS",
    ]
    saved = {k: os.environ.pop(k, None) for k in keys}
    yield
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _attach_sizer(worker):
    """`init_device` builds the sizer once the model runner exists; these tests
    construct the worker directly, so they have to do the same."""
    worker.dynamic_kv = dks.DynamicKvSizer(worker.vllm_config, worker.model_runner, 0)
    return worker


@pytest.fixture
def make_worker(monkeypatch):
    def _make(
        *,
        local_rank=0,
        rank=0,
        world_size=1,
        data_parallel_size=1,
        data_parallel_rank=0,
        data_parallel_rank_local=None,
        world_size_across_dp=None,
        assigned_physical_gpu_ids=None,
        executor_published=True,
        vllm_config=None,
    ):
        # vLLM leaves dp_size out of world_size (it sizes one DP replica) and
        # multiplies it back in for world_size_across_dp.
        wsd = (
            world_size * data_parallel_size
            if world_size_across_dp is None
            else world_size_across_dp
        )
        vllm_config = vllm_config or _make_vllm_config(
            world_size=world_size,
            data_parallel_size=data_parallel_size,
            data_parallel_rank=data_parallel_rank,
            data_parallel_rank_local=data_parallel_rank_local,
            world_size_across_dp=wsd,
            assigned_physical_gpu_ids=assigned_physical_gpu_ids,
            additional_config=RBLNConfig(),
        )
        # MultiprocExecutor.worker_main publishes the mapping before the worker
        # is built; UniProcExecutor does not, which executor_published=False
        # stands for. Either way the global starts from a known value.
        monkeypatch.setattr(
            platform_interface,
            "_assigned_physical_gpu_ids",
            assigned_physical_gpu_ids if executor_published else None,
        )
        monkeypatch.setattr(WorkerBase, "__init__", _fake_super_init)
        monkeypatch.setattr(
            wm,
            "current_platform",
            SimpleNamespace(
                device_type="cpu",
                # Not a literal: the resolver below reads it off RblnPlatform,
                # so the two must not drift apart.
                device_control_env_var=RblnPlatform.device_control_env_var,
                dist_backend="gloo",
                # The real resolver: the pool and mapping semantics under test
                # are upstream's.
                device_id_to_physical_device_id=(
                    RblnPlatform.device_id_to_physical_device_id
                ),
            ),
        )
        return RBLNWorker(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method="tcp://localhost:12345",
            is_driver_worker=True,
        )

    return _make


class CustomMultiprocExecutor(MultiprocExecutor):
    pass


class TestWorkerFailFast:
    @pytest.mark.parametrize(
        "phase",
        [
            "init_device",
            "determine_available_memory",
            "initialize_from_config",
            "compile_or_warm_up_model",
            "notify_kv_cache_ready",
        ],
    )
    def test_startup_failure_records_exception_before_exit(
        self, make_worker, monkeypatch, capfd, phase
    ):
        worker = make_worker(vllm_config=_make_vllm_config(backend="mp"), rank=1)
        error = RuntimeError("startup operation failed")
        operation = Mock(side_effect=error)
        worker.model_runner = Mock()
        args: tuple[object, ...] = ()
        if phase == "init_device":
            monkeypatch.setattr(wm, "init_worker_distributed_environment", operation)
        elif phase == "determine_available_memory":
            worker.model_runner.model.parameters = operation
        elif phase == "initialize_from_config":
            worker.vllm_config.additional_config.use_dynamic_kv_cache = False
            _attach_sizer(worker)
            worker.model_runner.initialize_kv_cache = operation
            args = (
                SimpleNamespace(
                    num_blocks=1,
                    kv_cache_layout=None,
                    hash_block_size=16,
                    cache_hit_alignment_tokens=16,
                ),
            )
        elif phase == "notify_kv_cache_ready":
            monkeypatch.setattr(worker, "synchronize_device", Mock())
            kv_cache_config = SimpleNamespace(num_blocks=1, kv_cache_tensors=[])
            worker.connector_kv_cache_config = kv_cache_config
            worker.model_runner.kv_cache_config = kv_cache_config
            monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
            monkeypatch.setattr(
                wm,
                "get_kv_transfer_group",
                lambda: SimpleNamespace(on_kv_cache_ready=operation),
            )
        else:
            assert phase == "compile_or_warm_up_model"
            monkeypatch.setattr(
                worker, "_ensure_rbln_host_threads_before_compile", Mock()
            )
            monkeypatch.setattr(
                worker, "_ensure_rbln_cpu_affinity_after_warmup", Mock()
            )
            monkeypatch.setattr(wm, "compile_and_warmup_skip_reason", lambda: None)
            worker.dynamic_kv = dks.DynamicKvSizer(
                worker.vllm_config, worker.model_runner, 0
            )
            worker.model_runner.warmup_model = operation
        monkeypatch.setenv("VLLM_RBLN_DISABLE_WORKER_FAIL_FAST", "0")
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        monkeypatch.setattr(otel.trace, "get_tracer", provider.get_tracer)

        def exit_after_span(code):
            # Only the instrumented phases open a span to record the error on.
            if phase not in ("determine_available_memory", "notify_kv_cache_ready"):
                (span,) = exporter.get_finished_spans()
                assert span.attributes["code.filepath"] == wm.__file__
                assert span.events[0].attributes["exception.message"] == str(error)
            raise SystemExit(code)

        exit_process = Mock(side_effect=exit_after_span)
        monkeypatch.setattr(worker_utils.os, "_exit", exit_process)

        try:
            with pytest.raises(SystemExit):
                getattr(worker, phase)(*args)
        finally:
            provider.shutdown()

        operation.assert_called_once()
        exit_process.assert_called_once_with(70)
        (event,) = [
            json.loads(line)
            for line in capfd.readouterr().err.splitlines()
            if line.startswith('{"event":"rbln.worker.fatal"')
        ]
        assert event["where"] == f"RBLNWorker.{phase}"
        assert event["rank"] == 1
        assert event["exception_message"] == str(error)

    @pytest.mark.parametrize(
        ("backend", "disabled", "should_exit"),
        [
            pytest.param("mp", "0", True, id="mp"),
            pytest.param("mp", "1", False, id="disabled"),
            pytest.param("uni", "0", False, id="uni"),
            pytest.param("external_launcher", "0", False, id="external"),
            pytest.param(CustomMultiprocExecutor, "0", True, id="custom-class"),
            pytest.param(
                f"{__name__}.CustomMultiprocExecutor",
                "0",
                True,
                id="custom-qualname",
            ),
            pytest.param("ray", "0", True, id="ray-default"),
        ],
    )
    @pytest.mark.parametrize(
        ("method", "runner_method", "args"),
        [
            (
                "execute_model",
                "execute_model",
                (SimpleNamespace(total_num_scheduled_tokens=0),),
            ),
            ("sample_tokens", "sample_tokens", (None,)),
            ("load_model", "load_model", ()),
            ("get_kv_cache_spec", "get_kv_cache_spec", ()),
        ],
    )
    def test_step_failure_uses_executor_policy(
        self,
        make_worker,
        monkeypatch,
        backend,
        disabled,
        should_exit,
        method,
        runner_method,
        args,
    ):
        if backend == "ray":
            # Ray is optional. Substitute its module, keeping Executor.get_class
            # and the worker's classification and exception handling real.
            monkeypatch.setitem(
                sys.modules,
                "vllm.v1.executor.ray_executor_v2",
                SimpleNamespace(RayExecutorV2=CustomMultiprocExecutor),
            )
        worker = make_worker(vllm_config=_make_vllm_config(backend=backend))
        error = RuntimeError("worker step failed")
        step = Mock(side_effect=error)
        worker.model_runner = SimpleNamespace(**{runner_method: step})
        monkeypatch.setattr(wm, "set_current_vllm_config", lambda _: nullcontext())
        monkeypatch.setenv("VLLM_RBLN_DISABLE_WORKER_FAIL_FAST", disabled)
        exit_process = Mock(side_effect=SystemExit(70))
        monkeypatch.setattr(worker_utils.os, "_exit", exit_process)

        with pytest.raises(SystemExit if should_exit else RuntimeError) as excinfo:
            getattr(worker, method)(*args)

        step.assert_called_once()
        if should_exit:
            exit_process.assert_called_once_with(70)
            assert isinstance(excinfo.value, SystemExit)
            assert excinfo.value.code == 70
        else:
            exit_process.assert_not_called()
            assert excinfo.value is error


class TestConformance:
    def test_extends_worker_base(self):
        assert issubclass(RBLNWorker, WorkerBase)

    def test_selective_discard_is_rejected(self, make_worker):
        worker = make_worker()

        with pytest.raises(
            RuntimeError, match="Selective discard is not supported on RBLN"
        ):
            worker.discard(("kv_cache",))

    def test_key_override_signatures_match_base(self):
        # The overrides stay call-compatible with WorkerBase so the engine can
        # drive RBLNWorker like any other.
        for name in (
            "__init__",
            "execute_model",
            "get_kv_cache_spec",
            "compile_or_warm_up_model",
            "load_model",
        ):
            base = inspect.signature(getattr(WorkerBase, name))
            override = inspect.signature(getattr(RBLNWorker, name))
            assert list(override.parameters) == list(base.parameters), name

    def test_every_not_implemented_method_is_overridden(self):
        # The list above cannot see a newly added method, so walk WorkerBase:
        # anything left raising NotImplementedError is implemented or a listed gap.
        expected_gaps = {
            # LoRA is rejected outright in check_and_update_config.
            "add_lora",
            "list_loras",
            "pin_lora",
            "remove_lora",
            # VllmConfig turns the extensible KV cache off on a platform that is
            # not CUDA-alike, so the engine never calls this.
            "extend_kv_cache",
        }
        raising = {
            name
            for name, fn in inspect.getmembers(WorkerBase, inspect.isfunction)
            if not name.startswith("_")
            and "NotImplementedError" in inspect.getsource(fn)
        }
        assert raising, "no NotImplementedError methods found; did WorkerBase move?"

        missing = sorted(
            name
            for name in raising - expected_gaps
            if getattr(RBLNWorker, name) is getattr(WorkerBase, name)
        )
        assert missing == [], f"RBLNWorker does not override: {missing}"


def test_shutdown_waits_for_the_last_async_token_copy():
    from vllm_rbln.v1.worker.model_runner import RBLNModelRunner

    phases = []
    async_output = Mock()
    async_output.sampled_token_ids.side_effect = lambda: phases.append("copy_complete")
    worker = object.__new__(RBLNWorker)
    worker.model_runner = object.__new__(RBLNModelRunner)
    worker.model_runner.pending_sampled = SimpleNamespace(async_output=async_output)
    worker.profiler = None
    worker._release_offload_temp_storage = Mock(
        side_effect=lambda: phases.append("release_storage")
    )

    worker.shutdown()

    assert phases == ["copy_complete", "release_storage"]
    assert worker.model_runner.pending_sampled is None


def test_a_pooling_step_ends_in_the_pooler(make_worker):
    # The engine asks a pooling model for no sampling, so the step's output
    # comes from execute_model.
    worker = make_worker()
    pooled = Mock()
    worker.model_runner = SimpleNamespace(
        is_pooling_model=True,
        execute_model=lambda scheduler_output, intermediate_tensors: None,
        pool=lambda: pooled,
    )

    output = worker.execute_model(SimpleNamespace(total_num_scheduled_tokens=0))

    assert output is pooled


def test_a_late_interaction_query_release_reaches_the_pooling_runner(make_worker):
    from vllm_rbln.v1.worker.model_runner import RBLNModelRunner

    worker = make_worker()
    runner = object.__new__(RBLNModelRunner)
    runner.pooling_runner = Mock()
    worker.model_runner = runner

    worker.release_late_interaction_query_cache(["query-0"])

    runner.pooling_runner.release_late_interaction_query_cache.assert_called_once_with(
        ["query-0"]
    )


class TestInitDeviceEnv:
    """A rank takes one NPU, resolved as upstream does: vLLM's per-DP-rank
    mapping (``assigned_physical_gpu_ids``, which carries ``--device-ids``)
    indexed by the local rank, and without a mapping the env var pool at
    ``data_parallel_rank_local * world_size + local_rank``."""

    def test_unset_pool_is_the_whole_host(self, make_worker):
        make_worker(world_size=1)
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "0"

    @pytest.mark.parametrize("local_rank, expected", [(0, "0"), (1, "1")])
    def test_unset_pool_indexes_by_local_rank(self, make_worker, local_rank, expected):
        make_worker(world_size=4, local_rank=local_rank)
        assert os.environ["RBLN_VISIBLE_DEVICES"] == expected

    def test_pool_indexes_by_local_rank(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = "4,5,6,7"
        make_worker(world_size=4, local_rank=1)
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "5"

    def test_pool_larger_than_needed_is_allowed(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = "0,1,2,3"
        make_worker(world_size=2, local_rank=1)
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "1"

    def test_exported_but_empty_pool_means_no_restriction(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = ""
        make_worker(world_size=2, local_rank=1)
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "1"

    def test_trailing_separator_tolerated(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = "3,"
        make_worker(world_size=1)
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "3"

    def test_pool_too_small_names_the_pool(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = "0,1"
        with pytest.raises(ValueError, match="RBLN_VISIBLE_DEVICES='0,1'"):
            make_worker(world_size=4, local_rank=2)

    def test_non_integer_entry_raises(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = "a,b,c,d"
        with pytest.raises(ValueError):
            make_worker(world_size=4, local_rank=0)

    @pytest.mark.parametrize(
        "dp_rank, local_rank, expected",
        [(0, 0, "0"), (0, 1, "1"), (1, 0, "2"), (1, 1, "3")],
    )
    def test_dp_ranks_do_not_share(self, make_worker, dp_rank, local_rank, expected):
        # In-process DP (InprocClient) reaches the worker with no mapping.
        make_worker(
            world_size=2,
            data_parallel_size=2,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=dp_rank,
            local_rank=local_rank,
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == expected

    def test_dp_without_a_mapping_indexes_the_pool(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = "4,5,6,7"
        make_worker(
            world_size=2,
            data_parallel_size=2,
            data_parallel_rank=1,
            data_parallel_rank_local=1,
            local_rank=1,
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "7"

    def test_device_ids_mapping_decides_over_the_pool(self, make_worker):
        os.environ["RBLN_VISIBLE_DEVICES"] = "0,1,2,3"
        make_worker(world_size=2, assigned_physical_gpu_ids=[2, 3], local_rank=1)
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "3"

    def test_mapping_the_executor_did_not_publish(self, make_worker):
        # UniProcExecutor builds the worker without publishing the mapping, so
        # the worker has to, or a DP=2 TP=1 engine would land on device 0.
        make_worker(
            world_size=1,
            data_parallel_size=2,
            data_parallel_rank=1,
            data_parallel_rank_local=1,
            assigned_physical_gpu_ids=[1],
            executor_published=False,
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "1"

    def test_non_moe_dp_without_a_mapping_offsets_by_the_local_dp_rank(
        self, make_worker
    ):
        # vLLM resets data_parallel_size and data_parallel_rank for an
        # independent non-MoE DP rank; data_parallel_rank_local still tells the
        # replicas apart.
        make_worker(
            world_size=2,
            data_parallel_size=1,
            data_parallel_rank=0,
            data_parallel_rank_local=1,
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "2"

    def test_non_moe_dp_keeps_its_shard(self, make_worker):
        # vLLM reconfigures a non-MoE DP rank as an independent engine (DP fields
        # reset to 1) after it has handed the rank its shard of the host.
        make_worker(
            world_size=2,
            data_parallel_size=1,
            data_parallel_rank=0,
            data_parallel_rank_local=1,
            assigned_physical_gpu_ids=[2, 3],
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == "2"

    @pytest.mark.parametrize("dp_rank", [0, 1, 2, 3])
    def test_multi_port_external_lb_server_takes_its_device(self, make_worker, dp_rank):
        # Each DP server the launcher spawns sees itself as local DP rank 0 and
        # learns its NPU only from --device-ids.
        make_worker(
            world_size=1,
            data_parallel_size=4,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=0,
            assigned_physical_gpu_ids=[dp_rank],
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == str(dp_rank)

    @pytest.mark.parametrize(
        "dp_rank, local_rank, expected",
        [(0, 0, "0"), (0, 1, "1"), (1, 0, "2"), (1, 1, "3")],
    )
    @pytest.mark.parametrize("launch", ["in_process", "multi_port_external_lb"])
    def test_tp2_dp2_ranks_do_not_share(
        self, make_worker, launch, dp_rank, local_rank, expected
    ):
        # In-process DP: the engine hands each DP rank its shard of the host.
        # Multi-port external LB: the launcher hands each server --device-ids,
        # and the server sees itself as local DP rank 0.
        make_worker(
            world_size=2,
            data_parallel_size=2,
            data_parallel_rank=dp_rank,
            data_parallel_rank_local=dp_rank if launch == "in_process" else 0,
            assigned_physical_gpu_ids=[dp_rank * 2, dp_rank * 2 + 1],
            local_rank=local_rank,
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == expected

    @pytest.mark.parametrize("local_rank, expected", [(0, "2"), (1, "3")])
    def test_tp2_dp_server_given_its_own_pool(self, make_worker, local_rank, expected):
        # One server per DP rank started by hand with RBLN_VISIBLE_DEVICES set to
        # its NPUs: vLLM builds the mapping from that pool.
        os.environ["RBLN_VISIBLE_DEVICES"] = "2,3"
        make_worker(
            world_size=2,
            data_parallel_size=2,
            data_parallel_rank=1,
            data_parallel_rank_local=0,
            assigned_physical_gpu_ids=[2, 3],
            local_rank=local_rank,
        )
        assert os.environ["RBLN_VISIBLE_DEVICES"] == expected


def _module(num_bytes: int) -> SimpleNamespace:
    """A model whose parameters take `num_bytes` in bf16."""
    weight = torch.empty(num_bytes // 2, dtype=torch.bfloat16)
    return SimpleNamespace(parameters=lambda: iter([weight]))


def _estimate_kwargs(monkeypatch, speculator) -> dict:
    """What determine_available_memory hands the KV sizer, with each model's
    kernel size taken as its weight bytes."""
    monkeypatch.setattr(
        wm,
        "estimate_model_kernel_size",
        lambda **kwargs: kwargs["n_model_bytes"],
    )
    worker = object.__new__(RBLNWorker)
    worker.fail_fast = False
    worker.model_config = SimpleNamespace(
        get_num_layers=lambda parallel_config: 2, quantization=None
    )
    worker.parallel_config = SimpleNamespace()
    worker.cache_config = SimpleNamespace(gpu_memory_utilization=0.9)
    draft_config = SimpleNamespace(get_total_num_hidden_layers=lambda: 1)
    worker.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=draft_config, draft_parallel_config=None
        )
    )
    worker.model_runner = SimpleNamespace(
        model=_module(1000), speculator=speculator, num_compiled_graphs=lambda: 7
    )
    captured = {}
    worker.dynamic_kv = SimpleNamespace(
        pre_compile_estimate=lambda kwargs: captured.update(kwargs) or 0
    )
    worker.determine_available_memory()
    return captured


def test_the_estimate_counts_the_target_s_weights(monkeypatch):
    kwargs = _estimate_kwargs(monkeypatch, speculator=None)
    assert kwargs["n_model_bytes"] == 1000
    assert "kernel_size" not in kwargs


def test_an_eagle_draft_s_weights_join_the_target_s(monkeypatch):
    speculator = object.__new__(EagleSpeculator)
    speculator.model = _module(200)

    kwargs = _estimate_kwargs(monkeypatch, speculator)

    assert kwargs["kernel_size"] == 1200
    assert "n_model_bytes" not in kwargs
    assert kwargs["num_runtimes"] == 7


class TestInitializeFromConfig:
    @staticmethod
    def _init(make_worker, monkeypatch, kv_cfg, *, dynamic=True):
        worker = make_worker()
        worker.vllm_config.additional_config.use_dynamic_kv_cache = (
            None if dynamic else False
        )
        monkeypatch.setattr(wm, "ensure_kv_transfer_initialized", lambda *a: None)
        init_calls = []
        worker.model_runner = SimpleNamespace(
            initialize_kv_cache=lambda cfg: init_calls.append(cfg),
            register_kv_caches_with_connector=lambda: None,
        )
        _attach_sizer(worker)
        worker.initialize_from_config(kv_cfg)
        return worker, init_calls

    def test_sets_num_gpu_blocks(self, make_worker, monkeypatch):
        kv_cfg = SimpleNamespace(
            num_blocks=123,
            kv_cache_layout=None,
            hash_block_size=16,
            cache_hit_alignment_tokens=16,
        )
        worker, init_calls = self._init(make_worker, monkeypatch, kv_cfg, dynamic=False)
        assert worker.cache_config.num_gpu_blocks == 123
        assert init_calls == [kv_cfg]

    def test_the_scheduler_keeps_the_estimate_while_the_cache_is_shrunk(
        self, make_worker, monkeypatch
    ):
        """The count the scheduler is sized from is the estimate; only the
        tensors the compile runs against shrink, and the resize restores them."""
        kv_cfg = SimpleNamespace(
            num_blocks=123,
            kv_cache_layout=None,
            hash_block_size=16,
            cache_hit_alignment_tokens=16,
            kv_cache_tensors=[
                SimpleNamespace(
                    size=123 * 4096,
                    layers=["layer.0"],
                    layer_stride=123 * 4096,
                    block_stride=4096,
                    offset=0,
                )
            ],
        )
        worker, init_calls = self._init(make_worker, monkeypatch, kv_cfg)
        assert worker.cache_config.num_gpu_blocks == 123
        assert init_calls[0] is not kv_cfg
        assert init_calls[0].num_blocks == dks.COMPILE_KV_CACHE_NUM_BLOCKS
        assert worker.dynamic_kv.kv_blocks_before_shrink == 123
        assert kv_cfg.num_blocks == 123


class TestCompileOrWarmUpModel:
    @staticmethod
    def _worker(
        make_worker,
        monkeypatch,
        *,
        warm_up=True,
        warmup_side_effect=None,
        data_parallel_size=1,
    ):
        vcfg = _make_vllm_config(data_parallel_size=data_parallel_size)
        vcfg.model_config.seed = 0
        worker = make_worker(vllm_config=vcfg)
        monkeypatch.setattr(wm.envs, "VLLM_RBLN_ENABLE_WARM_UP", warm_up)
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: False)
        monkeypatch.setattr(wm, "set_random_seed", lambda s: None)
        monkeypatch.setattr(
            RBLNWorker, "_ensure_rbln_host_threads_before_compile", lambda self: None
        )
        monkeypatch.setattr(
            RBLNWorker, "_ensure_rbln_cpu_affinity_after_warmup", lambda self: None
        )
        calls = []

        def warmup():
            calls.append("warmup")
            if warmup_side_effect is not None:
                raise warmup_side_effect

        monkeypatch.setattr(wm, "get_dp_group", lambda: SimpleNamespace(cpu_group="dp"))
        monkeypatch.setattr(
            wm.dist, "barrier", lambda group: calls.append(f"barrier:{group}")
        )

        worker.model_runner = SimpleNamespace(
            warmup_model=warmup,
            kv_cache_config=SimpleNamespace(num_blocks=10),
        )
        _attach_sizer(worker)
        return worker, calls

    def test_deferred_kv_registration_runs_with_the_vllm_config_set(
        self, make_worker, monkeypatch
    ):
        # Without a scope of its own the connector raises "Current vLLM config
        # is not set" and kills the rank: warm-up runs after the executor's has
        # closed, and registration reads the config to find the block axis.
        worker, _ = self._worker(make_worker, monkeypatch)
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: "group")
        # The default flag puts this worker in the mode that defers; pin the
        # start-up order so this case reads the warm-up site.
        monkeypatch.setattr(dks.DynamicKvSizer, "defers_kv_registration", False)
        seen: list = []
        monkeypatch.setattr(
            wm,
            "finalize_kv_cache_registrations",
            lambda g: seen.append(get_current_vllm_config()),
        )

        worker.compile_or_warm_up_model()

        # Identity, not just "something was set": an outer scope holding a
        # different config would satisfy a bare call.
        assert seen == [worker.vllm_config]

    def test_a_pending_resize_holds_the_finalize(self, make_worker, monkeypatch):
        # The dynamic-KV resize frees this cache and allocates again right
        # after warm-up returns; `apply_dynamic_kv_num_blocks` registers what
        # it allocated instead.
        worker, _ = self._worker(make_worker, monkeypatch)
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: "group")
        monkeypatch.setattr(dks.DynamicKvSizer, "defers_kv_registration", True)
        seen: list = []
        monkeypatch.setattr(wm, "finalize_kv_cache_registrations", seen.append)

        worker.compile_or_warm_up_model()

        assert seen == []

    def test_skips_when_warmup_disabled(self, make_worker, monkeypatch):
        worker, calls = self._worker(make_worker, monkeypatch, warm_up=False)
        worker.compile_or_warm_up_model()
        assert calls == []

    def test_warmup_called_on_normal_path(self, make_worker, monkeypatch):
        worker, calls = self._worker(make_worker, monkeypatch)
        result = worker.compile_or_warm_up_model()
        assert calls == ["warmup"]
        assert isinstance(result, CompilationTimes)

    def test_dp_ranks_rendezvous_after_warmup(self, make_worker, monkeypatch):
        # The ranks must leave this method together: whatever skew survives it
        # lands in the first forward's DP all-reduce, where it reads as the
        # first request's prefill latency.
        worker, calls = self._worker(make_worker, monkeypatch, data_parallel_size=4)
        worker.compile_or_warm_up_model()
        assert calls == ["warmup", "barrier:dp"]

    def test_no_rendezvous_without_dp_peers(self, make_worker, monkeypatch):
        worker, calls = self._worker(make_worker, monkeypatch, data_parallel_size=1)
        worker.compile_or_warm_up_model()
        assert calls == ["warmup"]

    def test_no_rendezvous_when_warmup_skipped(self, make_worker, monkeypatch):
        # Nothing compiled, so there is no skew to absorb -- and every skip
        # reason is global config, so the ranks skip together.
        worker, calls = self._worker(
            make_worker, monkeypatch, warm_up=False, data_parallel_size=4
        )
        worker.compile_or_warm_up_model()
        assert calls == []

    @pytest.mark.parametrize(
        "msg",
        ["SYS_ENOMEM: Out of memory", "SYS_EBUSY: Lack of device memory"],
    )
    def test_oom_remapped_to_runtime_error(self, make_worker, monkeypatch, msg):
        exc = BackendCompilerFailed(lambda: 0, RuntimeError(msg), None)
        worker, _ = self._worker(make_worker, monkeypatch, warmup_side_effect=exc)
        with pytest.raises(RuntimeError, match="Not enough memory"):
            worker.compile_or_warm_up_model()

    def test_non_oom_backend_error_reraised(self, make_worker, monkeypatch):
        exc = BackendCompilerFailed(lambda: 0, RuntimeError("some other error"), None)
        worker, _ = self._worker(make_worker, monkeypatch, warmup_side_effect=exc)
        with pytest.raises(BackendCompilerFailed):
            worker.compile_or_warm_up_model()


class TestEnsureRblnHostThreadsBeforeCompile:
    @pytest.fixture(autouse=True)
    def _restore_torch_threads(self):
        saved = torch.get_num_threads()
        yield
        torch.set_num_threads(saved)

    @staticmethod
    def _prep(monkeypatch, planned):
        captured = []
        monkeypatch.setattr(
            wm, "get_rbln_planned_affinity_cpu_count", lambda r, lr, pc: planned
        )
        monkeypatch.setattr(
            wm, "set_omp_num_threads", lambda r, lr, n: captured.append(n)
        )
        monkeypatch.setattr(
            "vllm_rbln.v1.worker.utils.get_cgroup_cpu_quota", lambda: None
        )
        # Neutralise the numba<->torch thread juggling (global-state side effect).
        monkeypatch.setattr(
            wm,
            "numba",
            SimpleNamespace(set_num_threads=lambda n: None, get_num_threads=lambda: 1),
        )
        return captured

    @pytest.mark.parametrize("planned, expected", [(8, 4), (10, 5), (2, 2), (1, 2)])
    def test_thread_count_is_half_planned_min_2(
        self, make_worker, monkeypatch, planned, expected
    ):
        # num_threads = max(2, planned_cpu_count // 2).
        worker = make_worker()
        captured = self._prep(monkeypatch, planned)
        worker._ensure_rbln_host_threads_before_compile()
        assert captured == [expected]

    def test_quota_split_across_local_ranks(self, make_worker, monkeypatch):
        # 4 local ranks share a 64-CPU quota: min(64, 64 // 4) // 2 = 8.
        worker = make_worker(world_size=4)
        captured = self._prep(monkeypatch, 64)
        monkeypatch.setattr(
            "vllm_rbln.v1.worker.utils.get_cgroup_cpu_quota", lambda: 64.0
        )
        worker._ensure_rbln_host_threads_before_compile()
        assert captured == [8]

    def test_idempotent(self, make_worker, monkeypatch):
        # The ready-flag guard makes a second call a no-op.
        worker = make_worker()
        captured = self._prep(monkeypatch, 8)
        worker._ensure_rbln_host_threads_before_compile()
        worker._ensure_rbln_host_threads_before_compile()
        assert captured == [4]


class TestEnsureRblnCpuAffinityAfterWarmup:
    def test_applies_affinity_once(self, make_worker, monkeypatch):
        # Applies set_cpu_affinity exactly once (idempotent guard).
        worker = make_worker()
        calls = []
        monkeypatch.setattr(
            wm, "set_cpu_affinity", lambda r, lr, pc: calls.append((r, lr))
        )
        worker._ensure_rbln_cpu_affinity_after_warmup()
        worker._ensure_rbln_cpu_affinity_after_warmup()
        assert calls == [(0, 0)]


class TestInitWorkerDistributedEnvironment:
    @staticmethod
    def _run(
        monkeypatch,
        *,
        rank=1,
        world_size=1,
        dp_size=1,
        dp_rank=0,
        world_size_across_dp=1,
        auto_port=False,
    ):
        monkeypatch.setattr(wm, "init_distributed_environment", lambda *a, **k: None)
        monkeypatch.setattr(
            wm, "ensure_model_parallel_initialized", lambda *a, **k: None
        )
        monkeypatch.setattr(wm, "set_custom_all_reduce", lambda *a, **k: None)
        monkeypatch.setattr(wm.envs, "VLLM_RBLN_AUTO_PORT", auto_port)
        vcfg = SimpleNamespace(
            parallel_config=SimpleNamespace(
                world_size=world_size,
                world_size_across_dp=world_size_across_dp,
                data_parallel_size=dp_size,
                data_parallel_rank=dp_rank,
                tensor_parallel_size=world_size,
                pipeline_parallel_size=1,
                disable_custom_all_reduce=False,
            ),
        )
        init_worker_distributed_environment(vcfg, rank=rank, local_rank=rank)
        return (
            os.environ.get("LOCAL_RANK"),
            os.environ.get("WORLD_SIZE"),
            os.environ.get("RCCL_PORT_GEN"),
        )

    def test_single_dp_sets_rank_and_world(self, monkeypatch):
        lr, ws, _ = self._run(monkeypatch, rank=1, world_size=4)
        assert lr == "1"
        assert ws == "4"

    def test_multi_dp_uses_rank_across_dp(self, monkeypatch):
        # dp_rank=1, world_size=2 -> rank_across_dp = 1*2 + rank(1) = 3.
        lr, ws, _ = self._run(
            monkeypatch,
            rank=1,
            world_size=2,
            dp_size=2,
            dp_rank=1,
            world_size_across_dp=4,
        )
        assert lr == "3"
        assert ws == "4"

    def test_auto_port_sets_rccl_env(self, monkeypatch):
        _, _, rccl = self._run(monkeypatch, auto_port=True)
        assert rccl == "1"


class TestDynamicKvBlockCountRpcs:
    def test_both_rpcs_run_with_the_vllm_config_set(self):
        # `get_kv_cache_shape` resolves the KV layout through
        # `get_current_vllm_config()`, and these two land after warm-up has
        # returned -- outside the scope WorkerWrapperBase opens around
        # `initialize_from_config`. Without one of their own, the reallocation
        # raises "Current vLLM config is not set" and kills the worker.
        vllm_config = _make_vllm_config()
        seen: list = []
        worker = SimpleNamespace(
            vllm_config=vllm_config,
            dynamic_kv=SimpleNamespace(
                compute_num_blocks=lambda: seen.append(get_current_vllm_config()),
                apply_num_blocks=lambda n: seen.append(get_current_vllm_config()),
                defers_kv_registration=False,
            ),
        )

        RBLNWorker.compute_dynamic_kv_num_blocks(worker)
        RBLNWorker.apply_dynamic_kv_num_blocks(worker, 4)

        # Identity, not just "something was set": an outer scope holding a
        # different config would satisfy a bare call.
        assert seen == [vllm_config, vllm_config]

    def test_the_registration_it_drives_is_inside_that_scope(self, monkeypatch):
        # Registration probes the attention backend for the KV block axis,
        # which resolves the RBLN config through `get_current_vllm_config()`
        # the same way. Running it after the scope closes kills the rank.
        vllm_config = _make_vllm_config()
        seen: list = []
        worker = SimpleNamespace(
            vllm_config=vllm_config,
            model_runner=SimpleNamespace(
                register_kv_caches_with_connector=(
                    lambda: seen.append(get_current_vllm_config())
                )
            ),
            dynamic_kv=SimpleNamespace(
                apply_num_blocks=lambda n: n,
                defers_kv_registration=True,
            ),
        )
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: "group")
        monkeypatch.setattr(
            wm,
            "finalize_kv_cache_registrations",
            lambda g: seen.append(get_current_vllm_config()),
        )

        RBLNWorker.apply_dynamic_kv_num_blocks(worker, 4)

        assert seen == [vllm_config, vllm_config]


class TestKvRegistrationOrder:
    """When the KV caches reach the connector.

    A connector holds the addresses it was handed. The dynamic-KV resize frees
    them after warm-up and allocates again, so that mode registers once the
    resize is done; every other mode keeps the startup order.
    """

    @staticmethod
    def _worker(calls, *, defers):
        return SimpleNamespace(
            fail_fast=False,
            cache_config=SimpleNamespace(num_gpu_blocks=None, num_cpu_blocks=None),
            vllm_config=_make_vllm_config(),
            model_runner=SimpleNamespace(
                initialize_kv_cache=lambda cfg: calls.append("initialize_kv_cache"),
                register_kv_caches_with_connector=lambda: calls.append("register"),
            ),
            dynamic_kv=SimpleNamespace(
                shrink_for_compile=lambda cfg: cfg,
                apply_num_blocks=lambda n: calls.append("resize"),
                defers_kv_registration=defers,
            ),
        )

    @pytest.fixture
    def _connector(self, monkeypatch):
        monkeypatch.setattr(wm, "ensure_kv_transfer_initialized", lambda *a: None)
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: "group")
        monkeypatch.setattr(wm, "finalize_kv_cache_registrations", lambda g: None)

    def test_the_resize_registers_what_it_allocated(self, _connector):
        calls: list[str] = []
        worker = self._worker(calls, defers=True)

        RBLNWorker.initialize_from_config(
            worker,
            SimpleNamespace(
                num_blocks=123,
                kv_cache_layout=None,
                hash_block_size=16,
                cache_hit_alignment_tokens=16,
            ),
        )
        RBLNWorker.apply_dynamic_kv_num_blocks(worker, 64)

        # Startup allocates a placeholder the resize throws away, so the
        # connector must not see it -- and the resize must come first.
        assert calls == ["initialize_kv_cache", "resize", "register"]

    def test_a_cache_nothing_replaces_registers_at_startup(self, _connector):
        calls: list[str] = []
        worker = self._worker(calls, defers=False)

        RBLNWorker.initialize_from_config(
            worker,
            SimpleNamespace(
                num_blocks=123,
                kv_cache_layout=None,
                hash_block_size=16,
                cache_hit_alignment_tokens=16,
            ),
        )
        RBLNWorker.apply_dynamic_kv_num_blocks(worker, 64)

        assert calls == ["initialize_kv_cache", "register", "resize"]


class TestNotifyKvCacheReady:
    def test_the_connector_hears_after_the_device_drains(self, monkeypatch):
        # A connector that defers registration here (LMCache's multiprocess
        # connector) must see the config `register_kv_caches` used to run under.
        vllm_config = _make_vllm_config()
        calls: list = []
        kv_cache_config = SimpleNamespace(num_blocks=8, kv_cache_tensors=[])
        worker = SimpleNamespace(
            fail_fast=False,
            vllm_config=vllm_config,
            synchronize_device=lambda: calls.append("synchronize"),
            connector_kv_cache_config=kv_cache_config,
            model_runner=SimpleNamespace(kv_cache_config=kv_cache_config),
        )
        connector = SimpleNamespace(
            on_kv_cache_ready=lambda: calls.append(get_current_vllm_config())
        )
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: connector)

        RBLNWorker.notify_kv_cache_ready(worker)

        assert calls == ["synchronize", vllm_config]

    def test_the_connector_sees_the_resized_block_count(self, monkeypatch):
        # The connector keeps the estimate `initialize_from_config` handed it,
        # while the dynamic-KV resize reallocates from a copy.
        page = 4096
        held: list = []
        seen: list = []
        estimate = SimpleNamespace(
            num_blocks=26,
            kv_cache_layout=None,
            hash_block_size=16,
            cache_hit_alignment_tokens=16,
            kv_cache_tensors=[
                SimpleNamespace(size=26 * page, layer_stride=26 * page, offset=0)
            ],
        )
        final = SimpleNamespace(num_blocks=12)
        model_runner = SimpleNamespace(
            initialize_kv_cache=lambda cfg: None,
            register_kv_caches_with_connector=lambda: None,
        )
        worker = SimpleNamespace(
            fail_fast=False,
            cache_config=SimpleNamespace(num_gpu_blocks=None, num_cpu_blocks=None),
            vllm_config=_make_vllm_config(),
            synchronize_device=lambda: None,
            model_runner=model_runner,
            dynamic_kv=SimpleNamespace(
                shrink_for_compile=lambda cfg: cfg,
                apply_num_blocks=lambda n: setattr(
                    model_runner, "kv_cache_config", final
                ),
                defers_kv_registration=True,
            ),
        )
        connector = SimpleNamespace(
            on_kv_cache_ready=lambda: seen.append(
                (held[0].num_blocks, held[0].kv_cache_tensors[0].size)
            )
        )
        monkeypatch.setattr(
            wm, "ensure_kv_transfer_initialized", lambda vc, cfg: held.append(cfg)
        )
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: True)
        monkeypatch.setattr(wm, "get_kv_transfer_group", lambda: connector)
        monkeypatch.setattr(wm, "finalize_kv_cache_registrations", lambda g: None)

        RBLNWorker.initialize_from_config(worker, estimate)
        RBLNWorker.apply_dynamic_kv_num_blocks(worker, 12)
        RBLNWorker.notify_kv_cache_ready(worker)

        assert seen == [(12, 12 * page)]

    def test_a_worker_without_a_connector_does_nothing(self, monkeypatch):
        calls: list = []
        worker = SimpleNamespace(
            fail_fast=False, synchronize_device=lambda: calls.append("sync")
        )
        monkeypatch.setattr(wm, "has_kv_transfer_group", lambda: False)

        RBLNWorker.notify_kv_cache_ready(worker)

        assert calls == []


class TestProfile:
    # With RBLN_PROFILER on, kineto's bridge opens and flushes the RBLN session for
    # the torch profile, so the RBLN wrapper has to stay out of it. The flag is
    # patched on the worker, not exported: a unit test must not switch the device
    # profiler on.
    @pytest.mark.parametrize("rbln_profiler", [False, True])
    @pytest.mark.parametrize(
        ("activities", "expected"),
        [
            (None, ("CPU", "PrivateUse1")),
            (["CPU"], ("CPU",)),
            (["PrivateUse1"], ("PrivateUse1",)),
        ],
    )
    def test_torch_profiler_keeps_the_rbln_session_to_itself(
        self, make_worker, monkeypatch, tmp_path, rbln_profiler, activities, expected
    ):
        monkeypatch.setattr(
            wm, "rbln_flags", SimpleNamespace(RBLN_PROFILER=rbln_profiler)
        )
        calls: list[str] = []
        monkeypatch.setattr(
            worker_utils,
            "rbln_profiler",
            SimpleNamespace(
                start=lambda: calls.append("start"),
                done=lambda: calls.append("done"),
            ),
        )
        vllm_config = _make_vllm_config()
        vllm_config.profiler_config = ProfilerConfig(
            profiler="torch",
            torch_profiler_dir=str(tmp_path),
            torch_profiler_dump_cuda_time_total=False,
            torch_profiler_activities=activities,
        )
        worker = make_worker(vllm_config=vllm_config)

        worker.profile(is_start=True)
        worker.profile(is_start=False)

        assert worker.profiler._profiler_kwargs["activities"] == [
            getattr(torch.profiler.ProfilerActivity, name) for name in expected
        ]
        assert calls == []

    def test_rbln_profiler_starts_and_flushes_at_stop(self, make_worker, monkeypatch):
        calls: list[str] = []
        monkeypatch.setattr(wm, "rbln_flags", SimpleNamespace(RBLN_PROFILER=True))
        monkeypatch.setattr(
            worker_utils,
            "rbln_profiler",
            SimpleNamespace(
                start=lambda: calls.append("start"),
                done=lambda: calls.append("done"),
            ),
        )
        vllm_config = _make_vllm_config()
        vllm_config.profiler_config = ProfilerConfig()
        worker = make_worker(vllm_config=vllm_config)

        worker.profile(is_start=True)
        worker.profile(is_start=False)

        assert calls == ["start", "done"]
        assert isinstance(worker.profiler, worker_utils.RblnProfilerWrapper)


class TestExecuteDummyBatch:
    def test_a_decoding_engine_runs_the_minimal_decode_dummy(self, make_worker):
        # An idle DP rank joins its peers' collectives at the smallest decode
        # graph; the runner adopts the shape the busy ranks agree on.
        worker = make_worker()
        calls = []
        worker.model_runner = SimpleNamespace(
            _dummy_run=lambda *a, **kw: calls.append((a, kw)),
        )
        worker.execute_dummy_batch()
        assert calls == [((1,), {"uniform_decode": True, "dp_idle": True})]


def test_a_quantization_dev_does_not_serve_is_refused_when_sizing_memory():
    worker = object.__new__(RBLNWorker)
    worker.fail_fast = False
    worker.model_config = SimpleNamespace(quantization="awq")

    with pytest.raises(ValueError, match="awq quantization is not supported"):
        worker.determine_available_memory()
