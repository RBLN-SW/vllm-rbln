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
from types import NoneType
from typing import TYPE_CHECKING, Any

import numba
import torch
import torch.distributed as dist
import torch.nn as nn
from rebel import flags as rbln_flags
from torch._dynamo.exc import BackendCompilerFailed
from vllm.config import (
    VllmConfig,
    set_current_vllm_config,
)
from vllm.distributed import (
    ensure_model_parallel_initialized,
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
from vllm.distributed.parallel_state import get_dp_group, get_pp_group, get_tp_group
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids
from vllm.profiler.wrapper import TorchProfilerWrapper
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.tracing import instrument
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ModelRunnerOutput,
)
from vllm.v1.utils import report_usage_stats
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

import vllm_rbln.envs as envs
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import (
    finalize_kv_cache_registrations,
)
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.worker.dynamic_kv_sizer import DynamicKvSizer
from vllm_rbln.v1.worker.kv_transfer_layout import (
    BlockStateTransferLayout,
    discover_block_aux_specs,
)
from vllm_rbln.v1.worker.rbln_model_runner import RBLNModelRunner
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


def _has_mp_child(extra_config: dict) -> bool:
    """Whether a MultiConnector config holds an LMCacheMPConnector at any depth."""
    for child in extra_config.get("connectors", []):
        if child["kv_connector"] == "LMCacheMPConnector":
            return True
        if child["kv_connector"] == "MultiConnector" and _has_mp_child(
            child.get("kv_connector_extra_config", {})
        ):
            return True
    return False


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

    def sleep(self, level: int = 1) -> None:
        logger.warning("Sleep mode is not supported on RBLN, ignore it.")
        pass

    def wake_up(self, tags: list[str] | None = None) -> None:
        logger.warning("Sleep mode is not supported on RBLN, ignore it.")
        pass

    def discard(self, tags: tuple[str, ...]) -> None:
        raise RuntimeError("Selective discard is not supported on RBLN.")

    def _init_device_env(self) -> None:
        env_var = current_platform.device_control_env_var

        # As upstream's GPU worker: vLLM's per-DP-rank mapping, which carries
        # --device-ids, decides the device; without one the pool in env_var does.
        # Published here because UniProcExecutor, unlike worker_main, does not.
        # In-process DP (InprocClient) gets no mapping, so offset into the pool
        # by the local DP rank, as upstream's GPU worker does.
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

        # Before the CCL backend comes up, so nothing of ours counts as foreign;
        # only the sizer's allocator fallback reads it, so the default path pays
        # nothing.
        foreign_dram_used_bytes = (
            read_rbln_card_dram_used_bytes()
            if dynamic_kv_enabled(self.vllm_config)
            else 0
        )

        # Initialize the distributed environment.
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            current_platform.dist_backend,
        )

        # Set random seed.
        set_random_seed(self.model_config.seed)

        # Construct the model runner
        self.model_runner: RBLNModelRunner = RBLNModelRunner(
            self.vllm_config, self.device
        )
        self.dynamic_kv = DynamicKvSizer(
            self.vllm_config, self.model_runner, foreign_dram_used_bytes
        )

        if self.rank == 0:
            # If usage stat is enabled, collect relevant info.
            report_usage_stats(self.vllm_config)

    @worker_fail_fast
    def load_model(self):
        with set_current_vllm_config(self.vllm_config):
            self.model_runner.load_model()

        if has_ec_transfer():
            get_ec_transfer().start_worker_services()

    @torch.inference_mode()
    @worker_fail_fast
    def determine_available_memory(self) -> int:
        """Estimate KV-cache DRAM, discounting the fixed command-stream buffers
        that warm-up's compiled runtimes reserve.

        One per decode graph and prefill chunk size the runner will compile. A draft
        model, when present, adds one, and a bucket's worth more (plus the
        specialized-MoE fallback) wherever the runner compiles decode graphs --
        or one more on a producer whose drafter still warms its decode pass.
        Counting them keeps the KV-block estimate from over-reserving and OOMing
        at runtime; the draft's share can still fall short of what a drafter
        compiles.
        """
        params_dict = dict(self.model_runner.model.named_parameters())
        device_name = current_platform.get_device_name().lower()
        assert "rbln" in device_name

        has_specialized_moe_decode = self.model_runner.specialized_moe_decode
        decode_batch_buckets_count = (
            self.model_runner.bucketing_manager.decode_batch_buckets_count
        )

        # Read off the runner that compiles them, so this count and
        # run_model_graphs cannot drift apart.
        decode_graph_shapes = self.model_runner.decode_graph_shapes()
        num_runtimes = len(self.model_runner.prefill_chunk_sizes) + len(
            decode_graph_shapes
        )

        ratio: float = 1.0
        if self.model_config.quantization is not None:
            logger.info(
                "model quantization scheme = %s", self.model_config.quantization
            )
            # FIXME(RBLN) - for now, mxfp4/fp8 quantization is only supported
            quantization = self.model_config.quantization
            assert quantization in (
                "mxfp4",
                "gpt_oss_mxfp4",
                "fp8",
                "compressed-tensors",
                "modelopt_mixed",
                "deepseek_v4_fp8",
                "modelopt_fp4",
                "inkling2",
            )

            if quantization == "compressed-tensors":
                qcfg = (
                    getattr(self.model_config.hf_config, "quantization_config", {})
                    or {}
                )
                groups = qcfg.get("config_groups", {})
                num_bits_set: set[int] = set()
                for group_cfg in groups.values():
                    nb = group_cfg.get("weights", {}).get("num_bits")
                    if nb is not None:
                        num_bits_set.add(nb)
                if not num_bits_set:
                    logger.warning(
                        "compressed-tensors quantization_config has no num_bits; "
                        "assuming 8-bit (fp8)."
                    )
                    num_bits = 8
                elif len(num_bits_set) == 1:
                    (num_bits,) = num_bits_set
                else:
                    raise RuntimeError(
                        f"compressed-tensors config has mixed bit-widths "
                        f"{num_bits_set}; not supported."
                    )

                weight_types = {
                    group_cfg.get("weights", {}).get("type")
                    for group_cfg in groups.values()
                }
                if num_bits == 8:
                    quantization = "fp8"
                elif num_bits == 4 and weight_types == {"float"}:
                    # NVFP4: two fp4 values a uint8, like modelopt's.
                    quantization = "nvfp4"
                elif num_bits == 4:
                    quantization = "int4"
                else:
                    raise RuntimeError(
                        f"compressed-tensors {num_bits=} is not supported; "
                        f"only 4-bit (int4) or 8-bit (fp8)."
                    )

            if quantization == "fp8":
                nbits_per_param = 8
                packed_num_elems = 1
            elif quantization in (
                "modelopt_mixed",
                "modelopt_fp4",
                "nvfp4",
                "inkling2",
            ):
                # The fp8 weights and both NVFP4 scales are float dtypes and are
                # counted by element_size() below
                nbits_per_param = 4
                packed_num_elems = 8 // 4
            elif quantization == "deepseek_v4_fp8":
                nbits_per_param = 4
                packed_num_elems = 8 // 4
            elif quantization == "int4":
                nbits_per_param = 4
                packed_num_elems = 1
            elif quantization in ("mxfp4", "gpt_oss_mxfp4"):
                if "ca" in device_name:
                    # ATOM DOES NOT support mxfp4 quantization, handled by bf16
                    nbits_per_param = 16
                    # mlp weight scale is merged into params
                    # FIXME(RBLN) - expert scale merged into expert weight param
                    # ratio scale vs weight = 1 : 16
                    ratio = 16 / 17
                elif "cr" in device_name:
                    # REBEL can support mxfp4 quantization
                    nbits_per_param = 4
                else:
                    raise ValueError(
                        "invalid RBLN architecture, candidates = [ATOM(ca), REBEL(cr)]"
                    )
                # pack 2 mxfp4 elems into single uint8 elem
                packed_num_elems = 8 // 4
            else:
                raise ValueError(
                    "invalid quantization scheme, candidates = [fp8, int4, mxfp4]"
                )

        else:
            nbits_per_param = 16
            packed_num_elems = 1

        n_model_bytes = 0
        for value in params_dict.values():
            if value.is_floating_point():
                n_model_bytes += value.numel() * value.element_size()
            else:
                n_model_bytes += int(
                    value.numel() * packed_num_elems * ratio * nbits_per_param // 8
                )

        logger.info("n_model_bytes = %.2f GB", n_model_bytes / 1024**3)

        estimate_kwargs = dict(
            model_config=self.model_config,
            parallel_config=self.parallel_config,
            num_runtimes=num_runtimes,
            gpu_memory_utilization=self.cache_config.gpu_memory_utilization,
        )

        speculative_config = self.speculative_config
        drafter = getattr(self.model_runner, "drafter", None)
        draft_model = getattr(drafter, "model", None)
        draft_model_config = getattr(speculative_config, "draft_model_config", None)
        draft_parallel_config = getattr(
            speculative_config,
            "draft_parallel_config",
            None,
        )

        if draft_model is not None and draft_model_config is not None:
            # draft_model is read off the drafter, so it cannot be absent here.
            assert drafter is not None
            if draft_parallel_config is None:
                draft_parallel_config = self.parallel_config

            draft_quantization = getattr(draft_model_config, "quantization", None)
            if (
                draft_quantization is not None
                and (method := getattr(speculative_config, "method", None)) != "mtp"
            ):
                # MTP draft shares the target checkpoint and inherits its
                # quantization (e.g. fp8 for DeepSeek-V3),
                # Eagle/Medusa draft are separately-trained models and
                # quantized variants are not validated on RBLN yet.
                raise ValueError(
                    f"draft model quantization is not supported for "
                    f"{method=}: {draft_quantization}"
                )

            model_kernel_size = estimate_model_kernel_size(
                model_config=self.model_config,
                parallel_config=self.parallel_config,
                num_layers=self.model_config.get_num_layers(self.parallel_config),
                n_model_bytes=n_model_bytes,
            )

            # Draft runtimes: one, plus the decode set the drafter warms.
            # TODO(RBLN): an undercount since the draft started compiling both decode
            # query lengths. Reserving for what it actually compiles needs the count
            # split by speculative method, which the medusa path would want too.
            num_draft_runtimes = 1
            if decode_graph_shapes:
                num_draft_runtimes += decode_batch_buckets_count
                if has_specialized_moe_decode:
                    num_draft_runtimes += 1
            elif drafter.warms_up_decode_graphs_on_a_producer:
                # run_model_graphs issues one drafter dummy on a producer, so
                # the decode buckets collapse to the one query length it warms.
                # The shapes a drafter compiles per dummy are the TODO's share.
                num_draft_runtimes += 1
            draft_n_model_bytes = 0

            for value in draft_model.parameters():
                draft_n_model_bytes += value.numel() * value.element_size()

            draft_kernel_size = estimate_model_kernel_size(
                model_config=draft_model_config,
                parallel_config=draft_parallel_config,
                # The drafter builds every layer on the last stage, outside
                # make_layers, so neither VLLM_PP_LAYER_PARTITION nor the layer
                # truncation shapes it.
                num_layers=draft_model_config.get_total_num_hidden_layers(),
                n_model_bytes=draft_n_model_bytes,
            )
            estimate_kwargs["num_runtimes"] = num_runtimes + num_draft_runtimes
            estimate_kwargs["kernel_size"] = model_kernel_size + draft_kernel_size
            logger.info("draft_n_model_bytes = %.2f GB", draft_n_model_bytes / 1024**3)
            logger.info(
                "draft_model_kernel_size = %.2f GB",
                draft_kernel_size / 1024**3,
            )
        else:
            estimate_kwargs["n_model_bytes"] = n_model_bytes

        available_memory_estimate = self.dynamic_kv.pre_compile_estimate(
            estimate_kwargs
        )

        logger.info(
            "available_memory_estimate = %.2f GiB", available_memory_estimate / 1024**3
        )

        return available_memory_estimate

    def get_kv_connector_handshake_metadata(
        self,
    ) -> dict[tuple[int, int], KVConnectorHandshakeMetadata] | None:
        """Get KV connector metadata from this worker if available.

        Returned dict is keyed by ``(pp_rank, tp_rank)``.
        """

        if not has_kv_transfer_group():
            return None

        connector = get_kv_transfer_group()
        # Return None for connectors that don't need to exchange handshake
        # metadata across workers.
        if (metadata := connector.get_handshake_metadata()) is None:
            return None

        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tp_group().rank_in_group
        return {(pp_rank, tp_rank): metadata}

    @worker_fail_fast
    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return self.model_runner.get_kv_cache_spec()

    @worker_fail_fast
    @instrument(span_name="Allocate KV cache")
    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        """Allocate RBLN KV cache with the specified kv_cache_config."""

        # Update local config with adjusted num blocks after profiling,
        # so that it's available to the warmup stage.
        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        self.cache_config.num_cpu_blocks = kv_cache_config.num_blocks

        # Init kv cache connector here, because it requires
        # `kv_cache_config`.
        # NOTE(Kuntai): This need to be done before `initialize_kv_cache`,
        # because `initialize_kv_cache` will inject kv cache groups not
        # related to kv cache connector (e.g. kv cache sharing layers).
        connector_config = kv_cache_config
        transfer = self.vllm_config.kv_transfer_config
        self.model_runner.block_state_transfer_layout = None
        if transfer is not None:
            aux_specs = discover_block_aux_specs(self.vllm_config)
            self.model_runner.block_aux_specs = aux_specs
            shared_mp = transfer.kv_connector == "MultiConnector" and _has_mp_child(
                transfer.kv_connector_extra_config
            )
            shared_mp_error = ValueError(
                "LMCacheMPConnector block-state transfer requires its own "
                "KV cache configuration and cannot share a MultiConnector "
                "with native cache representations"
            )
            if shared_mp and (aux_specs or kv_cache_config.has_mamba_layers):
                raise shared_mp_error
            if shared_mp or transfer.kv_connector == "LMCacheMPConnector":
                layout = BlockStateTransferLayout(
                    self.vllm_config, kv_cache_config, aux_specs
                )
                if layout.projects and shared_mp:
                    raise shared_mp_error
                if layout.projects:
                    self.model_runner.block_state_transfer_layout = layout
                    connector_config = layout.kv_cache_config
        ensure_kv_transfer_initialized(self.vllm_config, connector_config)
        self.connector_kv_cache_config = connector_config

        self.model_runner.initialize_kv_cache(
            self.dynamic_kv.shrink_for_compile(kv_cache_config)
        )
        if not self.dynamic_kv.defers_kv_registration:
            self.model_runner.register_kv_caches_with_connector()

    def compute_dynamic_kv_num_blocks(self) -> int | float | None:
        """RPC target of the engine's dynamic-KV patch; see
        `DynamicKvSizer.compute_num_blocks`."""
        with set_current_vllm_config(self.vllm_config, check_compile=False):
            return self.dynamic_kv.compute_num_blocks()

    def apply_dynamic_kv_num_blocks(self, n: int | None) -> int | None:
        """RPC target of the engine's dynamic-KV patch; see
        `DynamicKvSizer.apply_num_blocks`.

        This is also where a KV connector registers when the resize owns the
        cache: the tensors it must describe exist only once the resize has
        allocated them.
        """
        # The KV cache shape reads the RBLN config off the global vllm config,
        # which these RPCs arrive outside of -- warm-up has already returned.
        with set_current_vllm_config(self.vllm_config, check_compile=False):
            applied = self.dynamic_kv.apply_num_blocks(n)
            if self.dynamic_kv.defers_kv_registration and has_kv_transfer_group():
                if (
                    applied is not None
                    and self.model_runner.block_state_transfer_layout is not None
                ):
                    rescale_kv_cache_config(self.connector_kv_cache_config, applied)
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
        rescale_kv_cache_config(
            self.connector_kv_cache_config,
            self.model_runner.kv_cache_config.num_blocks,
        )
        # Registration deferred to this hook may resolve the KV layout through
        # `get_current_vllm_config()`; this RPC arrives outside the scope that
        # WorkerWrapperBase opens around `initialize_from_config`.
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

                # Connectors that defer KV-cache registration (RBLN NIXL D2D
                # and LMCache) finalize it here: the KV cache physical views
                # only exist once warm-up has run the compiled model. Walk the
                # connector tree (incl. MultiConnector children) so the hook
                # still runs when combined with other connectors. Only on a
                # successful warm-up — not on the skipped or failed path.
                if has_kv_transfer_group() and not (
                    self.dynamic_kv.defers_kv_registration
                ):
                    # Registration probes the backend for the block axis,
                    # which reads the config the way
                    # `apply_dynamic_kv_num_blocks` describes; warm-up is
                    # already past the scope the executor opened.
                    with set_current_vllm_config(self.vllm_config, check_compile=False):
                        finalize_kv_cache_registrations(get_kv_transfer_group())

                # NOTE(RBLN): the sampler warm-up and the deferred KV-cache
                # registration above are per-rank, so ranks reach this point
                # hundreds of ms apart. Nothing left before the first request is
                # collective, so that skew would otherwise land in the first
                # forward's DP all-reduce and be billed to the prefill it runs.
                if self.parallel_config.data_parallel_size > 1:
                    logger.info("Warm-up done; waiting for the other DP ranks.")
                    dist.barrier(group=get_dp_group().cpu_group)
                    logger.info("All DP ranks left warm-up.")

        except BackendCompilerFailed as e:

            def is_rbln_oom_error(exc: BaseException | None) -> bool:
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

            if is_rbln_oom_error(e.inner_exception):
                blocks = self.model_runner.kv_cache_config.num_blocks
                if self.dynamic_kv.compiled_with_shrunk_cache:
                    # The KV cache is not what exhausted the device at this size,
                    # so --num-gpu-blocks-override is the wrong advice here.
                    raise RuntimeError(
                        f"Not enough memory to compile against the {blocks}-block "
                        "compile-time KV cache. Reduce --max-num-batched-tokens, "
                        "--max-model-len or --max-num-seqs, or raise "
                        "--tensor-parallel-size."
                    ) from e
                raise RuntimeError(
                    f"Not enough memory for {blocks} blocks of KV cache. "
                    "Try reducing the number of blocks by setting "
                    "--num-gpu-blocks-override."
                ) from e
            raise
        finally:
            # NOTE(RBLN): Apply CPU affinity only after compile/warm-up.
            self._ensure_rbln_cpu_affinity_after_warmup()

        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(self.model_config.seed)

        return CompilationTimes(language_model=time.perf_counter() - st, encoder=0.0)

    def get_model(self) -> nn.Module:
        return self.model_runner.get_model()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return self.model_runner.get_supported_tasks()

    @torch.inference_mode()
    @worker_fail_fast
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return self.model_runner.sample_tokens(grammar_output)

    def _send_handoff(self, tensors: dict) -> None:
        """Hand this stage's output on; a seam the metrics patch wraps."""
        # NOTE(RBLN): DO NOT all_gather_group for RBLN pp
        get_pp_group().send_tensor_dict(tensors)

    @torch.inference_mode()
    @worker_fail_fast
    def execute_model(
        self,
        scheduler_output: "SchedulerOutput",
    ) -> ModelRunnerOutput | None:
        intermediate_tensors = None

        if (
            scheduler_output.total_num_scheduled_tokens > 0
            and not get_pp_group().is_first_rank
        ):
            intermediate_tensors = self.model_runner.recv_intermediate_tensors()

        output = self.model_runner.execute_model(scheduler_output, intermediate_tensors)
        if isinstance(output, ModelRunnerOutput | NoneType):
            return output

        assert isinstance(output, IntermediateTensors)
        parallel_config = self.vllm_config.parallel_config
        assert (
            parallel_config.distributed_executor_backend != ("external_launcher")
            and not get_pp_group().is_last_rank
        )

        self._send_handoff(output.tensors)

        # Non-last PP rank: the model runner already surfaces this rank's
        # KV-connector output through the two-phase sample_tokens() path
        # (mirroring the upstream model runner). The engine consumes this
        # execute_model result only for error propagation, so return None
        # rather than emitting the same finished send/recv notifications here.
        return None

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.model_runner.take_draft_token_ids()

    def profile(self, is_start: bool = True, profile_prefix: str | None = None):
        # Check if profiling is enabled
        if self.profiler_config is None or (
            self.profiler_config.profiler is None and not rbln_flags.RBLN_PROFILER
        ):
            raise RuntimeError(
                "Profiling is not enabled. Please set --profiler-config to enable "
                "profiling, or RBLN_PROFILER=1 for the RBLN profiler alone. Example: "
                "'--profiler-config.profiler=torch --profiler-config.torch_profiler_dir"
                "=YOUR_DIR_PATH_TO_DUMP_TRACE'"
            )

        if is_start:
            # Generate the trace name by combining prefix with comprehensive rank suffix
            from vllm.distributed.utils import get_worker_rank_suffix

            rank_suffix = get_worker_rank_suffix(global_rank=self.rank)

            # Build the full trace name
            trace_name = (
                f"{profile_prefix}_{rank_suffix}" if profile_prefix else rank_suffix
            )

            # Create the profiler wrapper only on the first start call
            if self.profiler is None:
                profiler_type = self.profiler_config.profiler
                if profiler_type == "torch":
                    self.profiler = TorchProfilerWrapper(
                        self.profiler_config,
                        worker_name=trace_name,
                        local_rank=self.local_rank,
                        activities=(
                            self.profiler_config.torch_profiler_activities
                            if self.profiler_config.torch_profiler_activities
                            is not None
                            else ("CPU", "PrivateUse1")
                        ),
                    )
                    logger.debug(
                        "Starting torch profiler with tarce name: %s", trace_name
                    )
                elif profiler_type is None and rbln_flags.RBLN_PROFILER:
                    self.profiler = RblnProfilerWrapper(self.profiler_config)
                    logger.debug("Starting RBLN profiler on %s", rank_suffix)
                else:
                    raise ValueError(
                        f"Invalid proifler value of {self.profiler_config.profiler}."
                    )

            self.profiler.start()
        else:
            if self.profiler is None:
                logger.warning("Profiler was not started, nothing to stop.")
                return
            self.profiler.stop()

    @worker_fail_fast
    def execute_dummy_batch(self) -> None:
        # A strict producer has no decode graph to adopt, so its idle step asks
        # for the prefill one; _dummy_run pads that to the width warm-up built.
        self.model_runner._dummy_run(
            1, 1, is_prefill=self.model_runner.is_strict_kv_producer, warmup=False
        )

    # def add_lora(self, lora_request: LoRARequest) -> bool:
    #     return self.model_runner.add_lora(lora_request)

    # def remove_lora(self, lora_id: int) -> bool:
    #     return self.model_runner.remove_lora(lora_id)

    # def list_loras(self) -> set[int]:
    #     return self.model_runner.list_loras()

    # def pin_lora(self, lora_id: int) -> bool:
    #     return self.model_runner.pin_lora(lora_id)

    def check_health(self) -> None:
        # worker will always be healthy as long as it's running.
        return

    def shutdown(self) -> None:
        runner = getattr(self, "model_runner", None)
        if runner is not None and runner._prev_async_output is not None:
            runner._prev_async_output.get_sampled_token_ids_cpu()
            runner._prev_async_output = None
        self._release_offload_temp_storage()

        # has_kv_transfer_group can be None during interpreter shutdown.
        if ensure_kv_transfer_shutdown is not None:
            ensure_kv_transfer_shutdown()
        if ensure_ec_transfer_shutdown is not None:
            ensure_ec_transfer_shutdown()
        if self.profiler is not None:
            self.profiler.shutdown()

    def reset_encoder_cache(self) -> None:
        reset_fn = getattr(self.model_runner, "reset_encoder_cache", None)
        if callable(reset_fn):
            reset_fn()

    def _release_offload_temp_storage(self) -> None:
        # The runtime drops the offload dir on teardown, but that runs last and vLLM
        # SIGKILLs a worker seconds after asking it to stop, so reclaim up front.
        try:
            num_removed = torch.rbln.release_offload_temp_storage()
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

        # Code below sets numba num thread to torch num thread and
        # potentially change torch num thread to other value
        numba.set_num_threads(torch.get_num_threads())

        # Code below restores torch num thread to its original value
        # before numba.set_num_threads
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

    # Before any KV cache work: an EC encoder-only instance allocates none.
    ensure_ec_transfer_initialized(vllm_config)
