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
"""A RBLN worker class."""

import os
import time
from typing import TYPE_CHECKING, Any

import numba
import torch
import torch.distributed as dist
import torch.nn as nn
from rebel import flags as rbln_flags
from torch._dynamo.exc import BackendCompilerFailed
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import (
    ensure_model_parallel_initialized,
    get_dp_group,
    get_pp_group,
    get_tp_group,
    init_distributed_environment,
    set_custom_all_reduce,
)
from vllm.distributed.ec_transfer import (
    ensure_ec_transfer_initialized,
    ensure_ec_transfer_shutdown,
    get_ec_transfer,
    has_ec_transfer,
)
from vllm.distributed.kv_transfer import (
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorHandshakeMetadata,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.profiler.wrapper import TorchProfilerWrapper
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.tracing import instrument
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import record_kv_cache_layout
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.utils import report_usage_stats
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

import vllm_rbln.envs as envs
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.rbln_multi_connector import (
    RBLNMultiConnector,
)
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import (
    KERNEL_BLOCK_CONNECTORS,
    finalize_kv_cache_registrations,
    iter_kv_connector_names,
)
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.worker.dynamic_kv_sizer import DynamicKvSizer
from vllm_rbln.v1.worker.kv_transfer_layout import PagedWindowTransferLayout
from vllm_rbln.v1.worker.mm_encoder_model_runner import RBLNMMEncoderModelRunner
from vllm_rbln.v1.worker.model_runner import RBLNModelRunner
from vllm_rbln.v1.worker.spec_decode.speculator import DraftModelSpeculator
from vllm_rbln.v1.worker.utils import (
    RblnProfilerWrapper,
    compile_and_warmup_skip_reason,
    dynamic_kv_enabled,
    estimate_model_kernel_size,
    get_default_num_threads,
    get_num_local_ranks,
    get_rbln_planned_affinity_cpu_count,
    read_rbln_card_dram_used_bytes,
    rescale_kv_cache_config,
    set_cpu_affinity,
    set_omp_num_threads,
    worker_fail_fast,
)

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput


class RBLNWorker(WorkerBase):
    """A worker class that executes the model on RBLN NPUs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )
        self.fail_fast = issubclass(Executor.get_class(vllm_config), MultiprocExecutor)

        self._init_device_env()

        self._rbln_host_threads_before_compile_ready = False
        self._rbln_cpu_affinity_applied = False

        self.profiler: Any | None = None
        self.profiler_config = vllm_config.profiler_config

        if self.profiler_config.profiler not in ("torch", None):
            raise ValueError(f"Unknown profiler type: {self.profiler_config.profiler}")

        self.parallel_config.disable_custom_all_reduce = True
        self._pp_send_work: list = []

    def sleep(self, level: int = 1) -> None:
        logger.warning("Sleep mode is not supported on RBLN, ignore it.")

    def wake_up(self, tags: list[str] | None = None) -> None:
        logger.warning("Sleep mode is not supported on RBLN, ignore it.")

    def discard(self, tags: tuple[str, ...]) -> None:
        raise RuntimeError("Selective discard is not supported on RBLN.")

    def _init_device_env(self) -> None:
        env_var = current_platform.device_control_env_var

        # As upstream's GPU worker: vLLM's per-DP-rank mapping, which carries
        # --device-ids, decides the device; without one the pool in env_var does.
        # Published here because UniProcExecutor, unlike worker_main, does not.
        assigned = self.parallel_config.assigned_physical_gpu_ids
        if assigned is not None:
            set_assigned_physical_gpu_ids(assigned)
            device_id = self.local_rank
        else:
            dp_rank = self.parallel_config.data_parallel_rank_local or 0
            device_id = dp_rank * self.parallel_config.world_size + self.local_rank
        try:
            selected = current_platform.device_id_to_physical_device_id(device_id)
        except IndexError as e:
            raise ValueError(
                f"device index {device_id} (local rank {self.local_rank}) has no "
                f"NPU in assigned_physical_gpu_ids={assigned} / "
                f"{env_var}={os.environ.get(env_var, '')!r}."
            ) from e

        os.environ[env_var] = str(selected)
        logger.info(
            "Local rank: %d, Selected devices: %s",
            self.local_rank,
            selected,
        )

    @worker_fail_fast
    @instrument(span_name="Init device")
    def init_device(self) -> None:
        self.device = self.device_config.device
        # Before the CCL backend comes up, so nothing of ours counts as foreign.
        foreign_dram_used_bytes = (
            read_rbln_card_dram_used_bytes()
            if dynamic_kv_enabled(self.vllm_config)
            else 0
        )
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            current_platform.dist_backend,
        )
        set_random_seed(self.model_config.seed)
        runner_cls = (
            RBLNMMEncoderModelRunner
            if self.vllm_config.is_mm_encoder_only
            else RBLNModelRunner
        )
        self.model_runner = runner_cls(self.vllm_config, self.device)
        self.dynamic_kv = DynamicKvSizer(
            self.vllm_config, self.model_runner, foreign_dram_used_bytes
        )
        if self.rank == 0:
            report_usage_stats(self.vllm_config)

    @worker_fail_fast
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        assert not load_dummy_weights, "dummy weights are not supported on RBLN"
        with set_current_vllm_config(self.vllm_config):
            self.model_runner.load_model()
        if has_ec_transfer():
            get_ec_transfer().start_worker_services()

    @torch.inference_mode()
    @worker_fail_fast
    def determine_available_memory(self) -> int:
        """Estimate KV-cache DRAM, discounting the fixed command-stream buffer
        that each compiled runtime reserves."""
        quantization = self.model_config.quantization
        if quantization not in (
            None,
            "mxfp4",
            "gpt_oss_mxfp4",
            "fp8",
            "compressed-tensors",
            "modelopt_mixed",
            "modelopt_fp4",
            "inkling2",
            "deepseek_v4_fp8",
        ):
            raise ValueError(f"{quantization} quantization is not supported on RBLN.")
        n_model_bytes = sum(
            p.numel() * p.element_size() for p in self.model_runner.model.parameters()
        )
        logger.info("n_model_bytes = %.2f GB", n_model_bytes / 1024**3)
        estimate_kwargs: dict[str, Any] = dict(
            model_config=self.model_config,
            parallel_config=self.parallel_config,
            n_model_bytes=n_model_bytes,
            num_runtimes=self.model_runner.num_compiled_graphs(),
            gpu_memory_utilization=self.cache_config.gpu_memory_utilization,
        )
        speculator = self.model_runner.speculator
        if isinstance(speculator, DraftModelSpeculator):
            # The draft's weights sit beside the target's.
            spec = self.vllm_config.speculative_config
            assert spec is not None and spec.draft_model_config is not None
            draft_quantization = getattr(spec.draft_model_config, "quantization", None)
            if (
                draft_quantization is not None
                and (method := getattr(spec, "method", None)) != "mtp"
            ):
                # MTP draft shares the target checkpoint and inherits its
                # quantization (e.g. fp8 for DeepSeek-V3),
                # Eagle/Medusa draft are separately-trained models and
                # quantized variants are not validated on RBLN yet.
                raise ValueError(
                    f"draft model quantization is not supported for "
                    f"{method=}: {draft_quantization}"
                )
            estimate_kwargs["kernel_size"] = estimate_model_kernel_size(
                model_config=self.model_config,
                parallel_config=self.parallel_config,
                num_layers=self.model_config.get_num_layers(self.parallel_config),
                n_model_bytes=n_model_bytes,
            ) + estimate_model_kernel_size(
                model_config=spec.draft_model_config,
                parallel_config=spec.draft_parallel_config or self.parallel_config,
                num_layers=spec.draft_model_config.get_total_num_hidden_layers(),
                n_model_bytes=sum(
                    p.numel() * p.element_size() for p in speculator.model.parameters()
                ),
            )
            del estimate_kwargs["n_model_bytes"]
        available = self.dynamic_kv.pre_compile_estimate(estimate_kwargs)
        logger.info("available_memory_estimate = %.2f GiB", available / 1024**3)
        return available

    @worker_fail_fast
    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return self.model_runner.get_kv_cache_spec()

    @worker_fail_fast
    @instrument(span_name="Allocate KV cache")
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        if kv_cache_config.kv_cache_layout is not None:
            record_kv_cache_layout(self.cache_config, kv_cache_config.kv_cache_layout)
        self.cache_config.hash_block_size = kv_cache_config.hash_block_size
        self.cache_config.cache_hit_alignment_tokens = (
            kv_cache_config.cache_hit_alignment_tokens
        )
        # As upstream, before the runner injects the groups no connector moves.
        connector_config = kv_cache_config
        transfer = self.vllm_config.kv_transfer_config
        self.model_runner.paged_window_layout = None
        # RBLNMultiConnector hands its children their views itself.
        if transfer is not None and transfer.kv_connector != "RBLNMultiConnector":
            leaves = list(
                iter_kv_connector_names(
                    transfer.kv_connector, transfer.kv_connector_extra_config
                )
            )
            native = [name for name in leaves if name in KERNEL_BLOCK_CONNECTORS]
            if len(native) < len(leaves):
                layout = PagedWindowTransferLayout(self.vllm_config, kv_cache_config)
                if layout.projects and native:
                    raise ValueError(
                        "A sliding window narrower than a block reaches "
                        f"{', '.join(n for n in leaves if n not in native)} as "
                        "whole blocks through a KV cache configuration of its "
                        f"own, which cannot be shared with {', '.join(native)} "
                        "in one MultiConnector; use RBLNMultiConnector"
                    )
                if layout.projects:
                    self.model_runner.paged_window_layout = layout
                    connector_config = layout.kv_cache_config
        ensure_kv_transfer_initialized(self.vllm_config, connector_config)
        self.connector_kv_cache_config = connector_config
        # The whole-block configuration a resize retargets before registering.
        self.paged_window_config = connector_config
        if self.model_runner.paged_window_layout is None:
            group = get_kv_transfer_group() if has_kv_transfer_group() else None
            self.paged_window_config = (
                group.paged_window_config
                if isinstance(group, RBLNMultiConnector)
                else None
            )
        self.model_runner.initialize_kv_cache(
            self.dynamic_kv.shrink_for_compile(kv_cache_config)
        )
        if not self.dynamic_kv.defers_kv_registration:
            self.model_runner.register_kv_caches_with_connector()

    def get_kv_connector_handshake_metadata(
        self,
    ) -> dict[tuple[int, int], KVConnectorHandshakeMetadata] | None:
        """Upstream's: this worker's connector metadata, keyed by
        `(pp_rank, tp_rank)`, if its connector exchanges any."""
        if not has_kv_transfer_group():
            return None
        if (metadata := get_kv_transfer_group().get_handshake_metadata()) is None:
            return None
        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tp_group().rank_in_group
        return {(pp_rank, tp_rank): metadata}

    def compute_dynamic_kv_num_blocks(self) -> int | float | None:
        """RPC target of the engine's dynamic-KV patch; see
        `DynamicKvSizer.compute_num_blocks`."""
        with set_current_vllm_config(self.vllm_config, check_compile=False):
            return self.dynamic_kv.compute_num_blocks()

    @torch.inference_mode()
    def apply_dynamic_kv_num_blocks(self, n: int | None) -> int | None:
        """RPC target of the engine's dynamic-KV patch; see
        `DynamicKvSizer.apply_num_blocks`. A KV connector registers here when
        the resize replaces the caches: only then do they exist."""
        # The KV cache shape reads the RBLN config off the global vllm config,
        # which these RPCs arrive outside of: warm-up has already returned.
        with set_current_vllm_config(self.vllm_config, check_compile=False):
            applied = self.dynamic_kv.apply_num_blocks(n)
            if self.dynamic_kv.defers_kv_registration and has_kv_transfer_group():
                if applied is not None and self.paged_window_config is not None:
                    rescale_kv_cache_config(self.paged_window_config, applied)
                self.model_runner.register_kv_caches_with_connector()
                finalize_kv_cache_registrations(get_kv_transfer_group())
            return applied

    @worker_fail_fast
    def notify_kv_cache_ready(self) -> None:
        """RPC target of the engine's KV-cache-ready call; backports
        `WorkerBase.notify_kv_cache_ready` from vllm-project/vllm#66574."""
        if not has_kv_transfer_group():
            return
        self.synchronize_device()
        # The connector holds the config `initialize_from_config` handed it, and
        # the dynamic-KV resize reallocates from a copy of it.
        num_blocks = self.model_runner.kv_cache_config.num_blocks
        rescale_kv_cache_config(self.connector_kv_cache_config, num_blocks)
        paged = self.paged_window_config
        if paged is not None and paged is not self.connector_kv_cache_config:
            rescale_kv_cache_config(paged, num_blocks)
        # As `apply_dynamic_kv_num_blocks`: this RPC arrives outside the scope
        # `initialize_from_config` ran in, and a deferred registration may read
        # the KV layout through `get_current_vllm_config()`.
        with set_current_vllm_config(self.vllm_config, check_compile=False):
            get_kv_transfer_group().on_kv_cache_ready()

    @worker_fail_fast
    @instrument(span_name="Warmup (NPU)")
    def compile_or_warm_up_model(self) -> CompilationTimes:
        # NOTE(RBLN): Manual timing since RBLN does not support @support_torch_compile.
        st = time.perf_counter()

        # NOTE(RBLN): Thread policy + RBLN_NUM_THREADS must be set
        # before compile/warm-up. CPU affinity is applied afterward.
        self._ensure_rbln_host_threads_before_compile()

        try:
            if (skip := compile_and_warmup_skip_reason()) is not None:
                logger.info("Skipping compile_or_warm_up_model (%s).", skip)
            else:
                with self.dynamic_kv.capture_programs() as programs:
                    self.model_runner.warmup_model()
                if programs is not None:
                    self.dynamic_kv.record_programs(programs)
                # A connector that defers registration finalizes it once warm-up
                # has run the compiled model, which is when the cache's physical
                # views exist; under dynamic KV, after the resize instead.
                if has_kv_transfer_group() and not (
                    self.dynamic_kv.defers_kv_registration
                ):
                    with set_current_vllm_config(self.vllm_config, check_compile=False):
                        finalize_kv_cache_registrations(get_kv_transfer_group())
                # The ranks leave warm-up apart, and nothing collective is left
                # before the first request: the skew would land in its first DP
                # all-reduce and be billed to the prefill it runs.
                if self.parallel_config.data_parallel_size > 1:
                    logger.info("Warm-up done; waiting for the other DP ranks.")
                    dist.barrier(group=get_dp_group().cpu_group)
        except BackendCompilerFailed as e:
            if _is_rbln_oom_error(e.inner_exception):
                if self.dynamic_kv.compiled_with_shrunk_cache:
                    # The KV cache did not exhaust the device at this size, so
                    # --num-gpu-blocks-override is the wrong advice here.
                    raise RuntimeError(
                        "Not enough memory to compile against the "
                        f"{self.model_runner.kv_cache_config.num_blocks}-block "
                        "compile-time KV cache. Reduce --max-num-batched-tokens, "
                        "--max-model-len or --max-num-seqs."
                    ) from e
                raise RuntimeError(
                    f"Not enough memory for {self.cache_config.num_gpu_blocks} "
                    "blocks of KV cache. Try reducing the number of blocks by "
                    "setting --num-gpu-blocks-override."
                ) from e
            raise
        finally:
            # NOTE(RBLN): Apply CPU affinity only after compile/warm-up.
            self._ensure_rbln_cpu_affinity_after_warmup()

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)

        return CompilationTimes(language_model=time.perf_counter() - st, encoder=0.0)

    def reset_encoder_cache(self) -> None:
        self.model_runner.reset_encoder_cache()

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_runner.get_supported_tasks()

    @torch.inference_mode()
    @worker_fail_fast
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput:
        return self.model_runner.sample_tokens(grammar_output)

    @torch.inference_mode()
    @worker_fail_fast
    def execute_model(
        self, scheduler_output: "SchedulerOutput"
    ) -> ModelRunnerOutput | None:
        # As upstream's GPU worker. Wait for the previous step's sends so this
        # forward cannot overwrite the buffers they still read.
        for handle in self._pp_send_work:
            handle.wait()
        self._pp_send_work = []

        intermediate_tensors = None
        forward_pass = scheduler_output.total_num_scheduled_tokens > 0
        if forward_pass and not get_pp_group().is_first_rank:
            intermediate_tensors = self.model_runner.recv_intermediate_tensors()
        output = self.model_runner.execute_model(scheduler_output, intermediate_tensors)
        # As upstream, a pooling model's step ends in the pooler: the engine
        # asks for no sampling.
        if self.model_runner.is_pooling_model and output is None:
            return self.model_runner.pool()
        if not isinstance(output, IntermediateTensors):
            return output

        # Sent whole, without upstream's all_gather_group split: the next stage
        # receives straight into its fixed graph-input buffers.
        handles = get_pp_group().isend_tensor_dict(output.tensors)
        self._pp_send_work = handles[1:]
        if self.model_runner.is_pooling_model:
            return self.model_runner.pool()
        return None

    @torch.inference_mode()
    @worker_fail_fast
    def execute_dummy_batch(self) -> None:
        # A DP rank with no work joins the busy ranks' collectives.
        self.model_runner._dummy_run(1, uniform_decode=True, dp_idle=True)

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.model_runner.take_draft_token_ids()

    def profile(self, is_start: bool = True, profile_prefix: str | None = None):
        if self.profiler_config is None or (
            self.profiler_config.profiler is None and not rbln_flags.RBLN_PROFILER
        ):
            raise RuntimeError(
                "Profiling is not enabled. Please set --profiler-config to enable "
                "profiling, or RBLN_PROFILER=1 for the RBLN profiler alone. Example: "
                "'--profiler-config.profiler=torch --profiler-config.torch_profiler_dir"
                "=YOUR_DIR_PATH_TO_DUMP_TRACE'"
            )

        if not is_start:
            if self.profiler is None:
                logger.warning("Profiler was not started, nothing to stop.")
                return
            self.profiler.stop()
            return

        from vllm.distributed.utils import get_worker_rank_suffix

        rank_suffix = get_worker_rank_suffix(global_rank=self.rank)
        trace_name = (
            f"{profile_prefix}_{rank_suffix}" if profile_prefix else rank_suffix
        )
        # Create the profiler wrapper only on the first start call
        if self.profiler is None:
            if self.profiler_config.profiler == "torch":
                self.profiler = TorchProfilerWrapper(
                    self.profiler_config,
                    worker_name=trace_name,
                    local_rank=self.local_rank,
                    activities=(
                        self.profiler_config.torch_profiler_activities
                        if self.profiler_config.torch_profiler_activities is not None
                        else ("CPU", "PrivateUse1")
                    ),
                )
            else:
                self.profiler = RblnProfilerWrapper(self.profiler_config)
        self.profiler.start()

    def check_health(self) -> None:
        # worker will always be healthy as long as it's running.
        return

    def shutdown(self) -> None:
        if (runner := getattr(self, "model_runner", None)) is not None:
            runner.wait_for_pending_sampled()
        self._release_offload_temp_storage()
        # Either can be None during interpreter shutdown.
        if ensure_kv_transfer_shutdown is not None:
            ensure_kv_transfer_shutdown()
        if ensure_ec_transfer_shutdown is not None:
            ensure_ec_transfer_shutdown()
        if self.profiler is not None:
            self.profiler.shutdown()

    def _release_offload_temp_storage(self) -> None:
        # The runtime drops the offload dir on teardown, but that runs last and vLLM
        # SIGKILLs a worker seconds after asking it to stop, so reclaim up front.
        try:
            num_removed = torch.rbln.release_offload_temp_storage()  # type: ignore[attr-defined]
        except Exception:
            logger.exception("Failed to release RBLN offload temp storage")
            return
        if num_removed:
            logger.info("Released %d RBLN offload temp file(s)", num_removed)

    def _ensure_rbln_host_threads_before_compile(self) -> None:
        """Set OpenMP / torch / numba threads before ``warm_up_model()`` without
        CPU affinity.

        Affinity is applied later (after warm-up) so ``torch.compile`` / dummy
        compile sees an unpinned CPU mask while thread counts and
        ``RBLN_NUM_THREADS`` match Dynamo. Default thread count uses the same
        logical CPU count ``set_cpu_affinity`` will pin to (NUMA / DP split),
        not the pre-split ``sched_getaffinity`` mask.
        """
        if self._rbln_host_threads_before_compile_ready:
            return

        allocated_cpus = get_rbln_planned_affinity_cpu_count(
            self.rank,
            self.local_rank,
            self.parallel_config,
        )
        num_threads = get_default_num_threads(
            allocated_cpus, get_num_local_ranks(self.parallel_config)
        )
        set_omp_num_threads(
            self.rank,
            self.local_rank,
            num_threads,
        )

        # NOTE(RBLN): numba is used throughout vllm code base (especially in spec-dec)
        # however accessing numba thread settings somewhat affects torch
        # thread settings and cause global state change leading to recompilation.
        # Thus the only solution for now is to set both thread settings to identical
        # value in correct order like below
        numba.set_num_threads(torch.get_num_threads())
        torch.set_num_threads(numba.get_num_threads())

        self._rbln_host_threads_before_compile_ready = True

    def _ensure_rbln_cpu_affinity_after_warmup(self) -> None:
        """Pin CPU affinity after ``warm_up_model()``; does not change torch
        thread counts."""
        if self._rbln_cpu_affinity_applied:
            return

        set_cpu_affinity(
            self.rank,
            self.local_rank,
            self.parallel_config,
        )
        self._rbln_cpu_affinity_applied = True


def _is_rbln_oom_error(exc: BaseException | None) -> bool:
    if not isinstance(exc, RuntimeError):
        return False
    return any(
        isinstance(arg, str)
        and (
            "SYS_ENOMEM: Out of memory" in arg
            or "SYS_EBUSY: Lack of device memory" in arg
        )
        for arg in exc.args
    )


def init_worker_distributed_environment(
    vllm_config: VllmConfig,
    rank: int,
    distributed_init_method: str | None = None,
    local_rank: int = -1,
    backend: str = "gloo",
) -> None:
    """Initialize the distributed environment."""
    parallel_config = vllm_config.parallel_config
    world_size = parallel_config.world_size

    # Set envs for RCCL
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    set_custom_all_reduce(not parallel_config.disable_custom_all_reduce)

    if parallel_config.data_parallel_size > 1:
        world_size_across_dp = parallel_config.world_size_across_dp
        dp_rank = parallel_config.data_parallel_rank
        rank_across_dp = dp_rank * world_size
        rank_across_dp += rank
        logger.info(
            "world_size_across_dp = %s, rank_across_dp = %s",
            world_size_across_dp,
            rank_across_dp,
        )
        # consider across_dp
        os.environ["LOCAL_RANK"] = str(rank_across_dp)
        os.environ["WORLD_SIZE"] = str(world_size_across_dp)

    new_backend = backend
    if envs.VLLM_RBLN_AUTO_PORT:
        new_backend = "rbln-ccl"
        os.environ["RCCL_PORT_GEN"] = "1"

    init_distributed_environment(
        world_size,
        rank,
        distributed_init_method,
        local_rank,
        backend=new_backend,
    )

    ensure_model_parallel_initialized(
        parallel_config.tensor_parallel_size,
        parallel_config.pipeline_parallel_size,
    )
    ensure_ec_transfer_initialized(vllm_config)
