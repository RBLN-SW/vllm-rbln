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
"""The RBLN model runner, laid out as upstream's Model Runner V2.

`execute_model` runs `finish_requests`, `add_requests`, `update_requests`,
`gather_batch_req_state`, `prepare_inputs`, `prepare_attn` and the forward;
`sample_tokens` runs `sample` and `postprocess_sampled`. Every input is built
on the host and staged to the device just before the forward. A sampled token
reaches the host history only then, so the host work of a step overlaps the
copy of the previous step's tokens. As upstream, the
model state (`model_states/`) holds what depends on the model: its own request
state, its extra inputs, the attention metadata and the logits; the metadata
reaches the model through the forward context.

Two compiled functions serve every step: the forward, whose prefill and decode
graphs the attention metadata tells apart, and `compute_logits`.
"""

from contextlib import nullcontext
from functools import partial
from typing import Any, NamedTuple

import numpy as np
import torch
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.model_executor.model_loader import get_model_loader
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    DraftTokenIds,
    ECConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.watermarking.factory import create_watermarker
from vllm.v1.worker.gpu.attn_utils import (
    get_kv_cache_spec,
    get_shared_kv_cache_layers,
    init_attn_backend,
)
from vllm.v1.worker.gpu.ec_connector import (
    NO_OP_EC_CONNECTOR,
    ECConnector,
    get_ec_connector,
)
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR, KVConnector
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    aux_hidden_state_relay_keys,
    set_eagle3_aux_hidden_state_layers,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    unconditional_to_conditional_rates,
)
from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors
from vllm.v1.worker.utils import AttentionGroup

import vllm_rbln.envs as envs
from vllm_rbln.compilation import compile
from vllm_rbln.compilation.backends import set_compile_stage
from vllm_rbln.compilation.compiler import (
    build_process_group_dict,
    mark_decoder_regions,
)
from vllm_rbln.config import RBLNConfig
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import (
    SupportsBlockAuxKVCaches,
    flush_deferred_loads,
    iter_kv_connectors,
)
from vllm_rbln.forward_context import set_forward_context
from vllm_rbln.logger import init_logger
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.v1.attention.kv_cache_bindings import (
    build_kv_cache_forward_context_kwargs,
)
from vllm_rbln.v1.core.rbln_scheduler import RBLNSchedulerOutput
from vllm_rbln.v1.core.utils import decode_batch_size, is_strict_kv_producer
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec
from vllm_rbln.v1.outputs import RBLNModelRunnerOutput
from vllm_rbln.v1.worker import mega_cache
from vllm_rbln.v1.worker.async_utils import AsyncOutput
from vllm_rbln.v1.worker.attn_utils import (
    KVCaches,
    init_kv_cache,
    stage_attn_metadata,
)
from vllm_rbln.v1.worker.block_table import BlockTables
from vllm_rbln.v1.worker.bucketing import get_bucketing_manager
from vllm_rbln.v1.worker.dp_utils import (
    BatchDescriptor,
    BatchRoute,
    DPStatus,
    ShapeConfig,
    coordinate_batch_across_dp,
    determine_batch_execution_and_padding,
)
from vllm_rbln.v1.worker.input_batch import InputBatch
from vllm_rbln.v1.worker.input_stager import InputLayout, InputStager
from vllm_rbln.v1.worker.kv_connector import RBLNKVConnector
from vllm_rbln.v1.worker.model_states import init_model_state
from vllm_rbln.v1.worker.pool.pooling_runner import RBLNPoolingRunner
from vllm_rbln.v1.worker.sample.rbln_sampler import RBLNSampler
from vllm_rbln.v1.worker.sample.sampler import Sampler
from vllm_rbln.v1.worker.sample.watermark import WatermarkSampler
from vllm_rbln.v1.worker.spec_decode import init_speculator
from vllm_rbln.v1.worker.spec_decode.rbln_rejection_sampler import (
    RBLNRejectionSampler,
)
from vllm_rbln.v1.worker.spec_decode.rejection_sampler import RejectionSampler
from vllm_rbln.v1.worker.spec_decode.speculator import (
    BaseSpeculator,
    DraftModelSpeculator,
)
from vllm_rbln.v1.worker.states import RequestState
from vllm_rbln.v1.worker.structured_outputs import StructuredOutputsWorker
from vllm_rbln.v1.worker.utils import copy_host_device_kv_blocks

logger = init_logger(__name__)

# Holds a sampled token's place in the host history until the token arrives.
PLACEHOLDER_TOKEN_ID = -1


def check_rbln_multimodal(vllm_config: VllmConfig, model: torch.nn.Module) -> None:
    """Refuse a multimodal model the runner would serve wrong. Its encoder has
    to run compiled (SupportsRBLNEncoderGraph); the runner merges the image
    embeddings into the text ones inside the compiled graph. A prefill chunk
    never splits a bidirectional range, so it has to hold the longest one: an
    image at the largest encoder budget."""
    if not isinstance(model, SupportsRBLNEncoderGraph):
        raise ValueError(
            f"{type(model).__name__} takes multimodal inputs, but the RBLN vLLM "
            "path serves them only for models whose vision encoder it compiles "
            "(SupportsRBLNEncoderGraph). Serve it text-only with "
            "--language-model-only, or use the optimum path."
        )
    budgets = model.get_rbln_encoder_token_budgets(vllm_config)
    if not vllm_config.model_config.is_mm_prefix_lm or not budgets:
        return
    longest = max(budgets)
    for flag in ("long_prefill_token_threshold", "max_num_scheduled_tokens"):
        cap = getattr(vllm_config.scheduler_config, flag)
        if cap and cap < longest:
            raise ValueError(
                f"{flag}={cap} would split a multimodal range of up to "
                f"{longest} tokens. Raise it to at least {longest}, or "
                "lower the largest encoder budget with "
                "--rbln-encoder-token-budgets."
            )
    chunks = vllm_config.additional_config.prefill_chunk_size
    if max(chunks) < longest:
        raise ValueError(
            f"--rbln-prefill-chunk-size {chunks} cannot hold a multimodal range "
            f"of {longest} tokens, the largest encoder budget compiled: an image "
            "or video frame runs in one prefill chunk."
        )
    spec = vllm_config.speculative_config
    if spec is not None and not spec.use_gemma4_mtp():
        # The drafter's builders get no row ends, so its sliding layers would
        # run the ranges causally. Gemma4's assistant only queries the last
        # position, which no range runs past.
        raise ValueError(
            "Speculative decoding of an mm prefix LM with multimodal inputs is "
            "not supported on RBLN yet."
        )


class RBLNModelRunner:
    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.scheduler_config = vllm_config.scheduler_config
        self.rbln_config: RBLNConfig = vllm_config.additional_config
        self.device = device
        # As upstream, the cache of the multimodal encoder's outputs.
        self.encoder_cache: EncoderCache | None = None
        if self.model_config.supports_multimodal_inputs:
            self.encoder_cache = EncoderCache()
        # The EC connector comes with the model (`load_model`), the KV connector
        # with the final KV caches (`register_kv_caches_with_connector`).
        self.ec_connector: ECConnector = NO_OP_EC_CONNECTOR
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        assert self.rbln_config.prefill_chunk_size is not None  # set at start-up
        self.prefill_chunk_sizes = sorted(self.rbln_config.prefill_chunk_size)
        self.bucketing_manager = get_bucketing_manager(
            self.rbln_config.decode_batch_bucket_strategy,
            max_batch_size=decode_batch_size(
                self.max_num_reqs, vllm_config.parallel_config.pipeline_parallel_size
            ),
            min_batch_size=self.rbln_config.decode_batch_bucket_min,
            step=self.rbln_config.decode_batch_bucket_step,
            limit=self.rbln_config.decode_batch_bucket_limit,
            manual_buckets=self.rbln_config.decode_batch_bucket_manual_buckets,
        )
        logger.info(
            "Decode batch buckets: %s", self.bucketing_manager.decode_batch_buckets
        )
        parallel_config = vllm_config.parallel_config
        self.dp_size = parallel_config.data_parallel_size
        self.dp_rank = parallel_config.data_parallel_rank
        self.shape_config = ShapeConfig(
            decode_batch_buckets=self.bucketing_manager.decode_batch_buckets,
            find_bucket=self.bucketing_manager.find_decode_batch_bucket,
            max_num_tokens=self.max_num_tokens,
            specialized_moe_decode=(
                self.dp_size > 1 and self.rbln_config.specialize_moe_decode
            ),
        )
        # What the DP ranks reported this step; the drafter reads it rather
        # than reducing again.
        self.dp_status: DPStatus | None = None

        spec = vllm_config.speculative_config
        self.num_speculative_steps = spec.num_speculative_tokens if spec else 0
        # A producer only prefills, its last prompt token included, so it runs
        # no decode step and compiles no decode graph.
        self.strict_kv_producer = is_strict_kv_producer(vllm_config)
        # A decode step runs a token a request, or, verifying drafts, a window
        # of the drafts and the bonus row. EAGLE and MTP run the window on every
        # decode step, drafts or not; DFlash keeps its one-token graph.
        self.decode_query_lens = (
            []
            if self.strict_kv_producer
            else [self.num_speculative_steps + 1]
            if spec is not None and spec.method in ("eagle", "eagle3", "mtp")
            else sorted({1, self.num_speculative_steps + 1})
        )
        assert not set(self.prefill_chunk_sizes) & set(self.decode_query_lens)
        self.req_states = RequestState(
            self.max_num_reqs,
            self.max_model_len,
            self.model_config.get_vocab_size(),
            device,
        )
        sampler_args = (
            self.max_num_reqs,
            self.model_config.get_vocab_size(),
            device,
            self.req_states,
        )
        sampler_kwargs: dict[str, Any] = dict(
            custom_logits_processors=build_custom_logits_processors(
                vllm_config,
                # Read by field name: RBLN's has upstream's, but no `.gpu`.
                self.req_states,  # type: ignore[arg-type]
                self.model_config.runner_type == "pooling",
                self.model_config.logits_processors or (),
            ),
            logprobs_mode=self.model_config.logprobs_mode,
            reasoning_config=vllm_config.reasoning_config,
            enable_trace_replay=self.model_config.enable_trace_replay,
            return_sampling_mask=self.model_config.return_sampling_mask,
        )
        self.sampler: Sampler
        if (wm_config := vllm_config.watermark_config) is None:
            if self.rbln_config.use_custom_sampler:
                self.sampler = RBLNSampler(
                    *sampler_args,
                    fused_sampling=self.rbln_config.use_fused_sampling,
                    **sampler_kwargs,
                )
            else:
                self.sampler = Sampler(*sampler_args, **sampler_kwargs)
        else:
            assert not self.rbln_config.use_custom_sampler  # refused at start-up
            if spec is not None:
                raise NotImplementedError(
                    "Speculative decoding with a watermark is not supported on RBLN."
                )
            self.sampler = WatermarkSampler(
                create_watermarker(wm_config),
                *sampler_args,
                deduplicate_contexts=wm_config.deduplicate_contexts,
                deduplicate_contexts_max_history=(
                    wm_config.deduplicate_contexts_max_history
                ),
                **sampler_kwargs,
            )
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        # Built with the model, on the last stage, as upstream.
        self.pooling_runner: RBLNPoolingRunner | None = None
        self.speculator: BaseSpeculator | None = None
        self.rejection_sampler: RejectionSampler | None = None
        # As upstream, only the last stage drafts and verifies.
        if spec is not None and get_pp_group().is_last_rank:
            self.speculator = init_speculator(vllm_config, device, self.req_states)
            synthetic_rates = None
            if spec.rejection_sample_method == "synthetic":
                assert spec.synthetic_acceptance_rates is not None
                synthetic_rates = np.array(
                    unconditional_to_conditional_rates(spec.synthetic_acceptance_rates),
                    dtype=np.float32,
                )
            self.rejection_sampler = (
                RBLNRejectionSampler(
                    self.sampler,
                    self.num_speculative_steps,
                    self.bucketing_manager.max_batch_size,
                    synthetic_rates,
                    defers_read=self.scheduler_config.async_scheduling,
                )
                if isinstance(self.sampler, RBLNSampler)
                else RejectionSampler(
                    self.sampler, self.num_speculative_steps, synthetic_rates
                )
            )
        self.draft_token_ids: DraftTokenIds | None = None
        # Under async scheduling a step with a drafter returns before its tokens
        # reach the host. They join the history, and the drafter runs, when the
        # next step starts (resolve_spec_step).
        self.defers_spec_step = (
            self.speculator is not None and self.scheduler_config.async_scheduling
        )
        self.pending_spec_step: PendingSpecStep | None = None
        # [max_num_reqs, num_speculative_steps] each slot's drafts of its last
        # step, upstream's `req_states.draft_tokens` on the host. The async
        # scheduler holds none and schedules a -1 for each.
        self.draft_tokens_np = np.zeros(
            (self.max_num_reqs, self.num_speculative_steps), dtype=np.int32
        )
        # A stage between the first and the last passes on the aux states the
        # stages before it captured; set with the model.
        self.aux_relay_keys: tuple[str, ...] = ()
        self.input_stager = InputStager(device)
        self.structured_outputs_worker = StructuredOutputsWorker(
            device, self.num_speculative_steps + 1
        )

        # Set in initialize_kv_cache, as is kv_cache_config.
        self.kv_caches: KVCaches | None = None
        # Fixed-capacity caches, kept across a dynamic-KV resize.
        self.fixed_kv_cache_tensors: dict[str, torch.Tensor] = {}
        self.aux_kv_cache_specs: dict[str, RBLNBlockAuxSpec] = {}
        # Indexed by KV cache group id.
        self.attn_groups: list[list[AttentionGroup]] = []
        self.kernel_block_sizes: list[int] = []
        self.block_tables: BlockTables | None = None

        self.offload_context = (
            nullcontext if envs.VLLM_RBLN_DISABLE_OFFLOAD else torch.rbln.offload  # type: ignore[attr-defined]
        )
        self.execute_model_state: ExecuteModelState | None = None
        self.pending_sampled: PendingSampled | None = None
        self.intermediate_buffers: dict[tuple[int, int], IntermediateTensors] = {}
        self.fail_fast = issubclass(Executor.get_class(vllm_config), MultiprocExecutor)

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # From the model, as the first stage has no pooling runner.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(self) -> None:
        logger.info("Starting to load model %s...", self.model_config.model)
        with self.offload_context():
            self.model = get_model_loader(self.vllm_config.load_config).load_model(
                vllm_config=self.vllm_config, model_config=self.model_config
            )
        if envs.VLLM_RBLN_USE_NESTED_COMPILE_REGION is not False:
            mark_decoder_regions(self.model)
        self.model_state = init_model_state(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )
        # Only the first stage runs the encoder, so only it moves its outputs.
        self.ec_connector = get_ec_connector(
            self.vllm_config,
            self.encoder_cache if get_pp_group().is_first_rank else None,
        )
        if self.is_pooling_model and get_pp_group().is_last_rank:
            self.pooling_runner = RBLNPoolingRunner(self.model, self.vllm_config)
        spec = self.vllm_config.speculative_config
        if spec is not None and spec.uses_aux_hidden_states:
            set_eagle3_aux_hidden_state_layers(
                self.model, spec, use_pp=get_pp_group().world_size > 1
            )
            self.aux_relay_keys = aux_hidden_state_relay_keys(self.model)

        process_group_dict = build_process_group_dict()

        def compile_graph(
            target,
            *,
            use_direct_dispatch: bool = True,
            dtype: str = self.rbln_config.compile_dtype,
        ):
            return compile(
                target,
                dynamic=False,
                fullgraph=True,
                num_devices=1,
                model_trace_method="export",
                process_group_dict=process_group_dict,
                guard_filter_fn=torch.compiler.keep_tensor_guards_unsafe,
                mode="strict" if envs.VLLM_RBLN_COMPILE_STRICT_MODE else "",
                # Each output is consumed within its step, so its buffer is
                # reused across steps.
                use_static_output=True,
                use_direct_dispatch=use_direct_dispatch,
                dtype=dtype,
            )

        models = [self.model]
        combine_hidden_states = None
        if isinstance(self.speculator, DraftModelSpeculator):
            with self.offload_context():
                self.speculator.load_model(self.model, compile_graph)
            models.append(self.speculator.model)
            if spec is not None and spec.uses_aux_hidden_states:
                combine_hidden_states = self.speculator.model.combine_hidden_states

        model = self.model
        model_state = self.model_state

        def model_forward(logits_indices, **model_inputs):
            model_inputs = model_state.merge_mm_embeds(model, model_inputs)
            # [B, L, hidden] -> one row a sampled position. A prefill samples
            # the rows `logits_indices` names; gathering them in the graph keeps
            # the rest of the chunk on the device. A drafter that reads the
            # target's states passes None for every row, and EAGLE3's aux
            # states come out as a second output, combined by the draft's fc.
            hidden_states = model(**model_inputs)
            if isinstance(hidden_states, IntermediateTensors):
                return hidden_states  # a stage before the last
            aux_hidden_states = None
            if isinstance(hidden_states, tuple):
                hidden_states, aux_hidden_states = hidden_states
            if logits_indices is not None:
                hidden_states = hidden_states[:, logits_indices]
            hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
            if aux_hidden_states is None:
                return hidden_states
            assert combine_hidden_states is not None
            # The draft's fc runs in the target's graph: in the draft's first
            # pass, the one-token step does not compile at decode batch 1.
            # TODO(rebel-compiler): move it back once that compiles.
            aux = combine_hidden_states(torch.cat(aux_hidden_states, dim=-1))
            return hidden_states, aux.reshape(-1, aux.shape[-1])

        def compute_logits(hidden_states):
            return model_state.compute_sample_logits(hidden_states)

        self.model_forward = compile_graph(model_forward)
        self.compute_logits = compile_graph(compute_logits)
        if self.encoder_cache is not None:
            check_rbln_multimodal(self.vllm_config, self.model)

            def compile_encoder(encoder: torch.nn.Module) -> torch.nn.Module:
                # The encoder's outputs leave its graph for the encoder cache.
                return compile_graph(encoder, use_direct_dispatch=False, dtype="")

            # Compiled at load, before any request: upstream's EncoderRunner
            # takes the eager path while the manager is not compiled.
            if self.model_state.encoder_graph_manager is not None:
                self.model_state.encoder_graph_manager.compile(compile_encoder)
        # Weight-free compile hard-errors on a non-contiguous host tensor.
        for module in models:
            for tensor in (*module.parameters(), *module.buffers()):
                if not tensor.is_contiguous():
                    tensor.data = tensor.data.contiguous()

    def get_model(self) -> torch.nn.Module:
        return self.model

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        return get_kv_cache_spec(self.vllm_config)

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        self.kv_cache_config = kv_cache_config
        # A backend may split a KV cache block into smaller kernel blocks.
        self.attn_groups, _, self.kernel_block_sizes = init_attn_backend(
            kv_cache_config, self.vllm_config, self.device
        )
        # init_attn_backend adds each to its target's group, on the target's cache.
        self.shared_kv_cache_layers = get_shared_kv_cache_layers(self.vllm_config)
        # As upstream shares one workspace buffer across the builders, every
        # builder stages the inputs that do not depend on its group into one dict.
        group_shared: dict[tuple, torch.Tensor] = {}
        for groups in self.attn_groups:
            for attn_group in groups:
                for builder in attn_group.metadata_builders:
                    if hasattr(builder, "set_group_shared_staging"):
                        builder.set_group_shared_staging(group_shared)
        self.kv_caches = init_kv_cache(
            self.vllm_config,
            kv_cache_config,
            self.attn_groups,
            self.kernel_block_sizes,
            self.device,
            self.fixed_kv_cache_tensors,
        )
        forward_context = self.vllm_config.compilation_config.static_forward_context
        aux_specs: dict[str, RBLNBlockAuxSpec] = {
            name: module.get_aux_cache_spec(self.vllm_config)
            for name, module in forward_context.items()
            if hasattr(module, "get_aux_cache_spec")
        }
        if self.strict_kv_producer:
            aux_specs = {n: s for n, s in aux_specs.items() if not s.verify_only}
        self.aux_kv_cache_specs = aux_specs
        if aux_specs and has_kv_transfer_group():
            connectors = list(iter_kv_connectors(get_kv_transfer_group()))
            if unsupported := [
                type(connector).__name__
                for connector in connectors
                if not isinstance(connector, SupportsBlockAuxKVCaches)
            ]:
                raise NotImplementedError(
                    "Block-aux KV cache transfer is not supported by: "
                    f"{', '.join(unsupported)}. Auxiliary caches must be "
                    "transferred with their owners' blocks."
                )
            for connector in connectors:
                connector.register_block_aux_kv_caches(
                    {n: s for n, s in aux_specs.items() if not s.verify_only}
                )
        self.model_state.initialize_kv_cache(kv_cache_config)
        if self.model_state.fixed_decode_window and not self.strict_kv_producer:
            self.decode_query_lens = [self.num_speculative_steps + 1]
        specs = [group.kv_cache_spec for group in kv_cache_config.kv_cache_groups]
        self.block_tables = BlockTables(
            block_sizes=[spec.block_size for spec in specs],
            max_num_reqs=self.max_num_reqs,
            max_num_blocks_per_group=[
                spec.max_num_blocks_per_req(self.vllm_config, self.max_model_len)
                for spec in specs
            ],
            sliding_window_reach=[
                spec.num_retained_tokens if isinstance(spec, SlidingWindowSpec) else 0
                for spec in specs
            ],
        )
        if isinstance(self.speculator, DraftModelSpeculator):
            self.speculator.set_attn(
                self.attn_groups,
                self.block_tables,
                lambda: self.kv_caches,
                self.bucketing_manager,
                lambda: self.dp_status,
                self.shape_config,
                self.model_state,
            )
        logger.info(
            "KV cache initialized: %d layers on %d buffers, %d blocks.",
            len(self.kv_caches.caches),
            len(self.kv_caches.bases) or len(self.kv_caches.caches),
            kv_cache_config.num_blocks,
        )

    def register_kv_caches_with_connector(self) -> None:
        """Upstream's `get_kv_connector`, building `RBLNKVConnector`; the worker
        calls it once the KV caches are final: after the dynamic-KV resize when
        that replaces them. A connector may get a view of a cache rather than
        the cache, so it must not re-point one with `set_()`."""
        if not has_kv_transfer_group():
            return
        kv_caches = self.kv_caches
        assert kv_caches is not None
        # Every layer in layer-index order. The DSA indexer scale cache stays
        # flat for the kernels; a connector gets [num_blocks, block_size, 1].
        self.kv_connector = RBLNKVConnector(
            self.vllm_config,
            {
                name: cache.unsqueeze(-1) if cache.dim() == 2 else cache
                for name, cache in zip(kv_caches.names, kv_caches.caches, strict=True)
            },
        )
        # Upstream's copy indexes a block on dim 0, which is not every layer's.
        get_kv_transfer_group().set_host_xfer_buffer_ops(
            partial(copy_host_device_kv_blocks, block_axes=kv_caches.block_axes)
        )

    def _dummy_run(
        self,
        num_tokens: int,
        *,
        uniform_decode: bool = False,
        query_len: int = 1,
        num_tokens_padded: int | None = None,
        dp_idle: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The forward at one compiled shape, through execute_model as upstream,
        on inputs that only touch the null block, and the drafter's graphs at
        that shape. As upstream, `uniform_decode` runs `query_len` tokens a
        request; otherwise RBLN runs one request, as a prefill step holds one.
        `num_tokens_padded` pins the DP token dimension; `dp_idle` is a DP
        rank with no work, which runs the busy ranks' graph and drafts only
        with a draft in DP lockstep.
        Returns the hidden states and the rows to sample, or None when every
        DP rank was idle."""
        num_reqs = num_tokens // query_len if uniform_decode else 1
        scheduler_output = SchedulerOutput.make_empty()
        scheduler_output.num_scheduled_tokens = {
            f"_dummy_req_{i}": num_tokens // num_reqs for i in range(num_reqs)
        }
        scheduler_output.total_num_scheduled_tokens = num_tokens
        self.execute_model(
            scheduler_output,
            dummy_run=True,
            dp_idle=dp_idle,
            pinned_num_tokens_padded=num_tokens_padded,
        )
        state = self.execute_model_state
        if state is None:
            assert dp_idle, "only an idle DP group runs nothing"
            return None
        self.execute_model_state = None
        # A draft without MoE joins no DP collective, so an idle rank skips it.
        if isinstance(self.speculator, DraftModelSpeculator) and (
            not dp_idle or self.speculator.dp_lockstep
        ):
            self.speculator.dummy_run(
                state.input_batch,
                state.attn_metadata,
                state.hidden_states
                if state.aux_hidden_states is None
                else state.aux_hidden_states,
            )
        return state.hidden_states, self._sample_hidden_states(
            state.input_batch, state.hidden_states
        )

    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        """The logits graph at the hidden states' shape, and the sampling graphs
        a batch of that shape can reach: the rows of a verification window are
        verified eagerly."""
        logits = self.compute_logits(hidden_states)
        if (
            isinstance(self.sampler, RBLNSampler)
            and logits.shape[0] in self.bucketing_manager.batch_buckets
        ):
            self.sampler.warm_up(logits)

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        if self.pooling_runner is not None:
            self.pooling_runner.clear()

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        if self.pooling_runner is not None:
            self.pooling_runner.release_late_interaction_query_cache(query_keys)

    def decode_graph_shapes(self) -> list[tuple[int, int, int | None]]:
        """(num_reqs, query_len, pinned DP token dimension) of each decode
        graph. With specialized MoE decode the top bucket also runs at the
        dimensions only DP asymmetry asks for, which a symmetric warm-up cannot
        reach: a peer prefilling, and a peer verifying drafts this rank lacks."""
        buckets = self.bucketing_manager.decode_batch_buckets
        shapes: list[tuple[int, int, int | None]] = [
            (batch, query_len, None)
            for query_len in self.decode_query_lens
            for batch in buckets
        ]
        if self.shape_config.specialized_moe_decode:
            top = buckets[-1]
            shapes += [(top, q, self.max_num_tokens) for q in self.decode_query_lens]
            if self.num_speculative_steps and 1 in self.decode_query_lens:
                shapes.append((top, 1, top * (self.num_speculative_steps + 1)))
        return shapes

    def num_compiled_graphs(self) -> int:
        """What warm-up compiles: one prefill graph a chunk size, one decode
        graph a decode graph shape, one logits graph a batch size and one a
        verification window, and the drafter's graphs, which it counts."""
        num_buckets = len(self.bucketing_manager.decode_batch_buckets)
        num_windows = sum(q > 1 for q in self.decode_query_lens)
        # The logits graph a batch size comes from the one-token decode graphs;
        # a pooling model takes no logits.
        num_logits_batches = (
            0
            if self.is_pooling_model
            else len(self.bucketing_manager.batch_buckets)
            if 1 in self.decode_query_lens
            else 1
        )
        decode_graph_shapes = self.decode_graph_shapes()
        num_draft_graphs = (
            0
            if self.speculator is None
            else self.speculator.num_compiled_graphs(
                self.prefill_chunk_sizes, decode_graph_shapes
            )
        )
        return (
            len(self.prefill_chunk_sizes)
            + len(decode_graph_shapes)
            + num_logits_batches
            + num_buckets * num_windows
            + num_draft_graphs
        )

    def run_model_graphs(self) -> list[torch.Tensor]:
        """Every model graph once, at the shapes serving asks for: the rows to
        sample of each."""
        # One request of one token would be the decode graph; see make_dummy.
        assert min(self.prefill_chunk_sizes) > 1
        # Largest first: a later graph only reuses the compiler's pooled buffers
        # when an earlier one was at least as large.
        decode_shapes = sorted(
            self.decode_graph_shapes(),
            key=lambda shape: (shape[2] or shape[0] * shape[1], shape[0]),
            reverse=True,
        )
        outputs = [
            self._dummy_run(chunk)
            for chunk in sorted(self.prefill_chunk_sizes, reverse=True)
        ] + [
            self._dummy_run(
                batch * query_len,
                uniform_decode=True,
                query_len=query_len,
                num_tokens_padded=num_tokens_padded,
            )
            for batch, query_len, num_tokens_padded in decode_shapes
        ]
        rows = []
        for output in outputs:
            assert output is not None  # warm-up runs on every DP rank
            rows.append(output[1])
        return rows

    @torch.inference_mode()
    def warmup_model(self) -> None:
        logger.info("Compiling and warming up the model.")
        extra_hash_factors: dict[str, object] = {}
        if self.fixed_kv_cache_tensors and self.cache_config.enable_prefix_caching:
            # Prefix caching enlarges these static inputs, but vLLM omits the
            # flag from its hash.
            extra_hash_factors["fixed_kv_cache_sizes"] = {
                name: tensor.numel()
                for name, tensor in self.fixed_kv_cache_tensors.items()
            }
        manager = self.model_state.encoder_graph_manager
        if manager is not None:
            extra_hash_factors["encoder_token_budgets"] = manager.token_budgets
        sig = mega_cache.config_signature(
            self.vllm_config, extra_hash_factors=extra_hash_factors
        )
        mega_cache.load(self.model_config.model, sig)
        ec_config = self.vllm_config.ec_transfer_config
        # A consumer-only instance receives encoder outputs and never encodes.
        ec_consumer_only = (
            ec_config is not None
            and ec_config.is_ec_consumer
            and not ec_config.is_ec_producer
        )
        with set_compile_stage("warmup"), self.offload_context():
            if manager is not None and not ec_consumer_only:
                manager.warmup()
            rows = self.run_model_graphs()
            if self.pooling_runner is not None:
                # The pooler runs eagerly, on the first prefill chunk's rows.
                self.pooling_runner.dummy_pooler_run(rows[0])
            for sample_hidden_states in sorted(rows, key=len, reverse=True):
                if not self.is_pooling_model and get_pp_group().is_last_rank:
                    self._dummy_sampler_run(sample_hidden_states)
            # A producer verifies no drafts.
            if isinstance(self.rejection_sampler, RBLNRejectionSampler) and (
                not self.strict_kv_producer
            ):
                self.rejection_sampler.warm_up(
                    self.model_config.get_vocab_size(), self.model_config.head_dtype
                )
        mega_cache.save(self.model_config.model, sig)

    def _remove_request(self, req_id: str) -> bool:
        # The model state first, while the request still holds its slot.
        self.model_state.remove_request(req_id)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is not None and self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        return req_idx is not None

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        # As upstream: a finished request, not a preempted one, reaches the
        # speculator while its slot still holds its history.
        if self.speculator is not None and scheduler_output.finished_req_ids:
            self.speculator.on_requests_finished(scheduler_output.finished_req_ids)
        if self.pooling_runner is not None:
            self.pooling_runner.on_requests_finished(scheduler_output.finished_req_ids)
        # Sorted so every TP rank frees, and so reuses, slots in one order.
        done = scheduler_output.finished_req_ids | (
            scheduler_output.preempted_req_ids or set()
        )
        for req_id in sorted(done):
            self._remove_request(req_id)
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        assert self.block_tables is not None
        for new_req in scheduler_output.scheduled_new_reqs:
            # A streaming input sends the same request again, with more prompt.
            self._remove_request(new_req.req_id)
            self.req_states.add_request(
                new_req.req_id,
                prompt_len=new_req.prompt_len,
                all_token_ids=new_req.prefill_token_ids,
                num_computed_tokens=new_req.num_computed_tokens,
            )
            req_idx = self.req_states.req_id_to_index[new_req.req_id]
            if self.encoder_cache is not None:
                self.encoder_cache.add_request(new_req.req_id, new_req.mm_features)
            self.model_state.add_request(req_idx, new_req)
            self.block_tables.append_block_ids(
                req_idx, new_req.block_ids, overwrite=True
            )
            if self.is_pooling_model:
                assert new_req.pooling_params is not None
                if self.pooling_runner is not None:
                    self.pooling_runner.add_request(
                        new_req.req_id,
                        req_idx,
                        new_req.pooling_params,
                        new_req.prompt_token_ids,
                    )
            else:
                assert new_req.sampling_params is not None
                self.sampler.add_request(req_idx, new_req.sampling_params)
        if scheduler_output.scheduled_new_reqs and not self.is_pooling_model:
            self.sampler.apply_staged_writes()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        assert self.block_tables is not None
        cached = scheduler_output.scheduled_cached_reqs
        for req_id, num_computed, new_block_ids in zip(
            cached.req_ids,
            cached.num_computed_tokens,
            cached.new_block_ids,
            strict=True,
        ):
            req_idx = self.req_states.req_id_to_index[req_id]
            if self.defers_spec_step:
                # NOTE(RBLN): the scheduler counted the drafts of this request's
                # step still in flight as accepted, so a decode sits that many
                # rejections behind its count; the history resolved for this
                # step says where. A prefill chunk's count is behind the tail.
                ahead = num_computed - (int(self.req_states.total_len.np[req_idx]) - 1)
                assert ahead <= self.num_speculative_steps, (
                    f"{req_id}: the scheduler counts {num_computed} computed "
                    f"tokens, {ahead} past the last token the runner holds"
                )
                num_computed -= max(ahead, 0)
            self.req_states.num_computed_tokens_np[req_idx] = num_computed
            if new_block_ids is not None:
                self.block_tables.append_block_ids(
                    req_idx, new_block_ids, overwrite=False
                )
        # Under synchronous PP the scheduler sends the tokens each request
        # computes this step, as a stage before the last samples none itself.
        if cached.new_token_ids:
            total_len = self.req_states.total_len.np
            slots = np.array(
                [self.req_states.req_id_to_index[r] for r in cached.req_ids],
                dtype=np.int64,
            )
            num_new = np.zeros(len(slots), dtype=np.int64)
            for i, (req_idx, num_computed, token_ids) in enumerate(
                zip(
                    slots, cached.num_computed_tokens, cached.new_token_ids, strict=True
                )
            ):
                end = num_computed + len(token_ids)
                self.req_states.all_token_ids.np[req_idx, num_computed:end] = token_ids
                num_new[i] = max(end - total_len[req_idx], 0)
                total_len[req_idx] = max(total_len[req_idx], end)
            # A stage before the last learns here what the last committed; the
            # last stage appended its sampled tokens already, so none is new.
            new = num_new > 0
            if new.any():
                self.model_state.postprocess_state(slots[new], num_new[new])
        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

        # Upstream asks for new blocks zeroed for recurrent states and for caches
        # of mixed precisions, lest a layer read stale bytes. No RBLN kernel
        # reads a block before writing it: the GDN kernels load a state past
        # has_initial_state only, and attention masks the unwritten tokens. The
        # request, `new_block_ids_to_zero`, is left as it is.
        assert isinstance(scheduler_output, RBLNSchedulerOutput)
        # A prefix-cache hit's copies, before the forward reads the blocks: the
        # hit rows of a sub-block hit, the whole block of upstream's partial hit.
        copies = [
            (op.group_id, op.src_block_id, op.dst_block_id, op.num_tokens)
            for op in scheduler_output.kv_cache_copy_ops
        ] + [
            (group_id, copy.src_block_id, copy.dst_block_id, None)
            for copy in scheduler_output.kv_cache_block_copies or ()
            for group_id in range(len(self.kernel_block_sizes))
        ]
        if not copies:
            return
        assert self.kv_caches is not None
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        for group_id, src, dst, num_tokens in copies:
            group = self.kv_cache_config.kv_cache_groups[group_id]
            per_block = (
                group.kv_cache_spec.block_size // self.kernel_block_sizes[group_id]
            )
            for name in group.layer_names:
                if name in self.shared_kv_cache_layers:
                    # Its target copies the one cache they share.
                    continue
                cache = self.kv_caches.caches[self.kv_caches.positions[name]]
                axis = self.kv_caches.block_axes[name]
                if per_block > 1 or num_tokens is None:
                    # A manager block is per_block kernel blocks, and only a
                    # whole one is the same bytes in every kernel's layout.
                    dsts.append(cache.narrow(axis, dst * per_block, per_block))
                    srcs.append(cache.narrow(axis, src * per_block, per_block))
                else:
                    # A block's tokens are its second-to-last axis, or its only
                    # one in the DSA indexer's scale cache.
                    token_axis = max(cache.dim() - 3, 0)
                    rows = self._cache_rows(group, name, num_tokens)
                    dsts.append(cache.select(axis, dst).narrow(token_axis, 0, rows))
                    srcs.append(cache.select(axis, src).narrow(token_axis, 0, rows))
            if num_tokens is None:
                continue
            # A sub-block hit's block-aux rows, which the whole-block copies
            # below take anyway: a row a block, its tokens the first axis.
            for name, aux in self.aux_kv_cache_specs.items():
                if aux.prefix_cacheable and aux.owner in group.layer_names:
                    cache = self.kv_caches.caches[self.kv_caches.positions[name]]
                    rows = self._cache_rows(group, aux.owner, num_tokens)
                    dsts.append(cache[dst].narrow(0, 0, rows))
                    srcs.append(cache[src].narrow(0, 0, rows))
        # A block-aux cache, a row a block, is in no group: a whole-block copy
        # takes its row too, as a recurrent state's conv ring.
        grouped = {
            name
            for group in self.kv_cache_config.kv_cache_groups
            for name in group.layer_names
        }
        for copy in scheduler_output.kv_cache_block_copies or ():
            for name, cache in zip(
                self.kv_caches.names, self.kv_caches.caches, strict=True
            ):
                if name not in grouped:
                    dsts.append(cache[copy.dst_block_id])
                    srcs.append(cache[copy.src_block_id])
        torch._foreach_copy_(dsts, srcs)

    @staticmethod
    def _cache_rows(group, layer_name: str, num_tokens: int) -> int:
        """The rows of `layer_name`'s block that hold `num_tokens` tokens: a
        compressed MLA cache (DeepSeek-V4) holds one a `tokens_per_state`."""
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = spec.kv_cache_specs[layer_name]
        if not isinstance(spec, MLAAttentionSpec):
            return num_tokens
        assert num_tokens % spec.tokens_per_state == 0, (num_tokens, spec)
        return num_tokens // spec.tokens_per_state

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput
    ) -> "BatchReqState":
        req_states = self.req_states
        scheduled = scheduler_output.num_scheduled_tokens
        req_ids = list(scheduled)
        computed = req_states.num_computed_tokens_np[
            [req_states.req_id_to_index[r] for r in req_ids]
        ]
        req_ids = sort_batch_req_ids(req_ids, computed)
        num_scheduled_tokens = np.array([scheduled[r] for r in req_ids], np.int32)
        idx_mapping_np = np.array(
            [req_states.req_id_to_index[r] for r in req_ids], dtype=np.int32
        )
        # As upstream: a prefill with one token left runs as a decode.
        prefill_len_np = req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        prefill_runs_as_decode_np = (
            is_prefilling_np
            & (num_scheduled_tokens == 1)
            & (num_computed_prefill_tokens_np > 0)
            & (not self.strict_kv_producer)
        )
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        draft_tokens = [spec_tokens.get(r, []) for r in req_ids]
        if self.defers_spec_step:
            draft_tokens = [
                self.draft_tokens_np[slot, : len(placeholders)].tolist()
                for slot, placeholders in zip(idx_mapping_np, draft_tokens, strict=True)
            ]
        decode_graph_eligible = bool(
            (prefill_runs_as_decode_np | ~is_prefilling_np).all()
        )
        if not decode_graph_eligible:
            assert len(req_ids) == 1, "a prefill step holds one request"
            assert not any(draft_tokens), "a prefill verifies no drafts"
            query_len = int(num_scheduled_tokens[0])
        elif any(draft_tokens):
            num_drafts = np.array([len(d) for d in draft_tokens])
            assert (num_scheduled_tokens == num_drafts + 1).all(), (
                "a token and its drafts"
            )
            query_len = self.num_speculative_steps + 1
        else:
            assert (num_scheduled_tokens == 1).all(), "a decode step without drafts"
            query_len = self.decode_query_lens[0]
        return BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            query_len=query_len,
            draft_tokens=draft_tokens,
            idx_mapping_np=idx_mapping_np,
            num_computed_tokens_np=req_states.num_computed_tokens_np[idx_mapping_np],
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=bool(is_prefilling_np.any()),
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
        )

    def _determine_batch_execution_and_padding(
        self,
        num_reqs: int,
        query_len: int,
        is_prefill: bool,
        *,
        is_idle: bool = False,
        pinned_num_tokens_padded: int | None = None,
    ) -> tuple[BatchDescriptor | None, torch.Tensor | None, BatchRoute]:
        """This step's padded batch, agreed with the other DP ranks in one CPU
        all-reduce (see dp_utils.py), and the token counts the ranks reported.
        None when every DP rank is idle."""
        num_tokens = num_reqs * query_len
        if self.dp_size == 1:
            batch_desc, route = determine_batch_execution_and_padding(
                cfg=self.shape_config,
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                is_prefill=is_prefill,
                status=None,
                pinned_num_tokens_padded=pinned_num_tokens_padded,
            )
            return batch_desc, None, route
        batch_desc, route, self.dp_status = coordinate_batch_across_dp(
            cfg=self.shape_config,
            dp_size=self.dp_size,
            dp_rank=self.dp_rank,
            num_reqs=num_reqs,
            num_tokens=num_tokens,
            is_prefill=is_prefill,
            is_idle=is_idle,
            pinned_num_tokens_padded=pinned_num_tokens_padded,
        )
        logger.debug_once(
            "RBLN batch: dp_rank=%d route=%s prefill=%d idle=%d in=(%d, %d) -> %s",
            self.dp_rank,
            route.value,
            is_prefill,
            is_idle,
            num_reqs,
            query_len,
            batch_desc,
        )
        return batch_desc, self.dp_status.num_tokens_across_dp, route

    def prepare_inputs(
        self, batch_req_state: "BatchReqState", batch_desc: BatchDescriptor
    ) -> InputBatch:
        num_reqs = len(batch_req_state.req_ids)
        num_scheduled = batch_req_state.num_scheduled_tokens
        query_len = batch_req_state.query_len
        # A decode window verifies drafts, or holds none under a fixed window.
        verifies = batch_req_state.decode_graph_eligible and query_len > 1
        idx_mapping_np = batch_req_state.idx_mapping_np
        computed = batch_req_state.num_computed_tokens_np
        # In the fixed decode window, a request with fewer drafts leaves the
        # slack behind its tokens, and one that would run past max_model_len
        # shifts back over computed positions by the overshoot.
        offsets = np.maximum(computed + query_len - self.max_model_len, 0)
        starts = computed - offsets
        positions = starts[:, None] + np.arange(query_len, dtype=np.int64)
        if verifies:
            # The drafts join the history past its end, for the window to read
            # and for the sampling parameters of the rows after them.
            for slot, start, drafts in zip(
                idx_mapping_np, computed, batch_req_state.draft_tokens, strict=True
            ):
                self.req_states.all_token_ids.np[
                    slot, start + 1 : start + 1 + len(drafts)
                ] = drafts
        last = (computed + num_scheduled - 1)[:, None]
        input_batch = InputBatch(
            req_ids=batch_req_state.req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping_np=None,
            expanded_local_pos_np=None,
            num_scheduled_tokens=num_scheduled,
            query_len_after_padding=query_len,
            num_computed_tokens_np=computed,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=(
                batch_req_state.num_computed_prefill_tokens_np
            ),
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            input_ids=self.req_states.all_token_ids.np[
                idx_mapping_np[:, None], np.minimum(positions, last)
            ],
            positions=positions,
            window_offsets_np=None,
            logits_indices=None,
            cu_num_logits_np=None,
            draft_sampled_np=None,
        )
        if verifies:
            cu_num_logits = np.zeros(num_reqs + 1, dtype=np.int64)
            np.cumsum(num_scheduled, out=cu_num_logits[1:])
            local_pos = np.concatenate([np.arange(n) for n in num_scheduled])
            input_batch.expanded_idx_mapping_np = np.repeat(
                idx_mapping_np, num_scheduled
            )
            input_batch.expanded_local_pos_np = local_pos
            input_batch.window_offsets_np = offsets
            input_batch.cu_num_logits_np = cu_num_logits
            input_batch.draft_sampled_np = np.concatenate(
                [[*drafts, -1] for drafts in batch_req_state.draft_tokens]
            ).astype(np.int64)
        return self._pad(input_batch, batch_desc)

    def _pad(self, input_batch: InputBatch, batch_desc: BatchDescriptor) -> InputBatch:
        """Settle the compiled shape the batch runs at: a prefill chunk size,
        or the decode batch bucket the DP ranks agreed on."""
        if not input_batch.decode_graph_eligible:
            query_len = input_batch.input_ids.shape[1]
            input_batch.query_len_after_padding = min(
                c for c in self.prefill_chunk_sizes if c >= query_len
            )
            # A pooler reads every row of the chunk.
            if not self.is_pooling_model:
                input_batch.logits_indices = np.array([query_len - 1], dtype=np.int32)
        else:
            input_batch.num_reqs_after_padding = batch_desc.num_reqs_padded
        input_batch.num_tokens_padded = batch_desc.num_tokens_padded
        return input_batch

    def prepare_attn(self, input_batch: InputBatch) -> tuple[np.ndarray, ...]:
        """Each KV cache group's block tables for the batch; the model state
        builds the attention metadata from them."""
        assert self.block_tables is not None
        return self.block_tables.gather_block_tables(
            input_batch.idx_mapping_np,
            input_batch.num_reqs,
            self.req_states.num_computed_tokens_np,
        )

    def prepare_dummy_attn(self, input_batch: InputBatch) -> tuple[np.ndarray, ...]:
        assert self.block_tables is not None
        return self.block_tables.get_dummy_block_tables(input_batch.num_reqs)

    def _sample_hidden_states(
        self, input_batch: InputBatch, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """The rows the logits are taken at: the graph gathers a prefill's,
        unless a drafter takes every row, when they are gathered here."""
        if (
            isinstance(self.speculator, DraftModelSpeculator)
            and input_batch.logits_indices is not None
        ):
            index = torch.from_numpy(input_batch.logits_indices)
            return hidden_states[index.to(hidden_states.device)]
        return hidden_states

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor | None, torch.Tensor | None]:
        offsets = input_batch.window_offsets_np
        verifies = offsets is not None
        if not verifies and not input_batch.num_sampled_np.any():
            # A step inside every request's prefill samples nothing, so neither
            # the sampler nor the logits graph runs.
            num_sampled = torch.zeros(input_batch.num_reqs, dtype=torch.int32)
            sampler_output = SamplerOutput(
                sampled_token_ids=torch.full(
                    (input_batch.num_reqs, 1),
                    PLACEHOLDER_TOKEN_ID,
                    dtype=torch.int32,
                    device=hidden_states.device,
                ),
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=torch.zeros_like(num_sampled),
            )
            return sampler_output, num_sampled, sampler_output.num_rejected
        logits = self.compute_logits(
            self._sample_hidden_states(input_batch, hidden_states)
        )
        if offsets is not None:
            # A grammar bitmask is laid out for the gathered rows.
            if grammar_output is None and isinstance(
                self.rejection_sampler, RBLNRejectionSampler
            ):
                sampler_output = self.rejection_sampler.verify_windows(
                    logits, input_batch
                )
                if sampler_output is not None:
                    return sampler_output, None, None
            # Each request's logical rows of its window, in request order.
            window = input_batch.input_ids.shape[1]
            rows = np.concatenate(
                [
                    row * window + offset + np.arange(n)
                    for row, (offset, n) in enumerate(
                        zip(offsets, input_batch.num_scheduled_tokens, strict=True)
                    )
                ]
            )
            logits = logits[torch.from_numpy(rows).to(logits.device)]
        if grammar_output is not None:
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )
        if verifies:
            assert self.rejection_sampler is not None
            sampler_output = self.rejection_sampler(logits, input_batch)
        else:
            sampler_output = self.sampler(
                logits,
                idx_mapping_np=input_batch.idx_mapping_np,
                pos_np=input_batch.logit_positions_np,
                num_sampled_np=input_batch.num_sampled_np,
            )
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def postprocess_sampled(
        self,
        input_batch: InputBatch,
        async_output: AsyncOutput,
        num_sampled: np.ndarray,
    ) -> None:
        """Append each request's sampled tokens to its token history. The
        speculator drafts from them, so with one they are waited for; otherwise
        a placeholder holds each, which `apply_sampled` overwrites."""
        if self.speculator is not None:
            tokens = async_output.sampled_token_ids()
            all_token_ids = self.req_states.all_token_ids.np
            total_len = self.req_states.total_len.np
            for row, n in enumerate(num_sampled):
                slot = input_batch.idx_mapping_np[row]
                start = total_len[slot]
                all_token_ids[slot, start : start + n] = tokens[row, :n]
                total_len[slot] += n
            return
        assert (num_sampled <= 1).all(), "one token a request without drafts"
        rows = np.flatnonzero(num_sampled)
        slots = input_batch.idx_mapping_np[rows]
        positions = self.req_states.total_len.np[slots].copy()
        self.req_states.all_token_ids.np[slots, positions] = PLACEHOLDER_TOKEN_ID
        self.req_states.total_len.np[slots] += 1
        self.pending_sampled = PendingSampled(async_output, rows, slots, positions)

    def apply_sampled(self, input_batch: InputBatch) -> None:
        """Write the previous step's sampled tokens over their placeholders,
        once they reach the host, and read the batch's inputs again. A slot the
        scheduler sent a history for since holds no placeholder there, so it
        keeps what it was sent."""
        pending, self.pending_sampled = self.pending_sampled, None
        if pending is None:
            return
        tokens = pending.async_output.sampled_token_ids()[:, 0]
        req_states = self.req_states
        for row, slot, pos in zip(
            pending.rows, pending.slots, pending.positions, strict=True
        ):
            if (
                pos < req_states.total_len.np[slot]
                and req_states.all_token_ids.np[slot, pos] == PLACEHOLDER_TOKEN_ID
            ):
                req_states.all_token_ids.np[slot, pos] = tokens[row]
        input_batch.input_ids = req_states.all_token_ids.np[
            input_batch.idx_mapping_np[:, None], input_batch.positions
        ]

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        dp_idle: bool = False,
        pinned_num_tokens_padded: int | None = None,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        assert self.execute_model_state is None, "sample_tokens() was not called"
        self.resolve_spec_step()
        ec_connector_output: ECConnectorOutput | None = None
        if not dummy_run:
            if has_kv_transfer_group():
                # A read held for a step whose forward never ran.
                flush_deferred_loads(get_kv_transfer_group())
            self.finish_requests(scheduler_output)
            self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            if self.encoder_cache is not None:
                for req_id, updates in scheduler_output.encoder_input_updates.items():
                    self.encoder_cache.update_encoder_inputs(req_id, updates)
            if scheduler_output.total_num_scheduled_tokens == 0:
                return ModelRunnerOutput.with_ec_conn_output(
                    self.kv_connector.no_forward(scheduler_output),
                    self.ec_connector.no_forward(scheduler_output).ec_connector_output,
                )
            batch_req_state = self.gather_batch_req_state(scheduler_output)
            batch_desc, num_tokens_across_dp, _ = (
                self._determine_batch_execution_and_padding(
                    len(batch_req_state.req_ids),
                    batch_req_state.query_len,
                    not batch_req_state.decode_graph_eligible,
                )
            )
            assert batch_desc is not None, "this rank has work"
            input_batch = self.prepare_inputs(batch_req_state, batch_desc)
            block_tables = self.prepare_attn(input_batch)
            self.model_state.preprocess_state(input_batch)
            model_inputs = self.model_state.prepare_inputs(input_batch, self.req_states)
            if self._merges_mm_embeds(input_batch):
                # The EC loads feed the gather, so they run on the same steps.
                with self.ec_connector.maybe_get_output(
                    scheduler_output
                ) as ec_connector_output:
                    mm_rows, mm_mask = self.model_state.prepare_mm_embeds(
                        scheduler_output.scheduled_encoder_inputs, input_batch
                    )
                model_inputs |= self._stage_mm_embeds(input_batch, mm_rows, mm_mask)
        else:
            num_reqs = len(scheduler_output.num_scheduled_tokens)
            query_len = scheduler_output.total_num_scheduled_tokens // num_reqs
            use_decode_graph = (
                bool(self.decode_query_lens)
                if dp_idle
                else (query_len in self.decode_query_lens)
            )
            batch_desc, num_tokens_across_dp, _ = (
                self._determine_batch_execution_and_padding(
                    num_reqs,
                    query_len,
                    not use_decode_graph,
                    is_idle=dp_idle,
                    pinned_num_tokens_padded=pinned_num_tokens_padded,
                )
            )
            if batch_desc is None:
                return None
            query_len = batch_desc.query_len
            # An idle rank reports one token. Its decode graph may need more.
            if dp_idle and use_decode_graph and query_len not in self.decode_query_lens:
                query_len = self.decode_query_lens[0]
            num_tokens = num_reqs * query_len
            input_batch = self._pad(
                InputBatch.make_dummy(num_reqs, num_tokens, use_decode_graph),
                batch_desc,
            )
            block_tables = self.prepare_dummy_attn(input_batch)
            model_inputs = self.model_state.prepare_dummy_inputs(num_reqs, num_tokens)
            if self._merges_mm_embeds(input_batch):
                # All text, at the shape a multimodal prefill compiles.
                mm_mask = torch.zeros(
                    num_reqs, num_tokens // num_reqs, 1, dtype=self.model_config.dtype
                )
                model_inputs |= self._stage_mm_embeds(input_batch, [], mm_mask)
        assert self.kv_caches is not None
        attn_metadata = self.model_state.prepare_attn(
            input_batch, block_tables, self.attn_groups, self.kv_caches
        )
        if not dummy_run:
            # Only now, after every host step the tokens do not feed, wait for
            # the previous step's tokens.
            self.apply_sampled(input_batch)
            # RBLN connectors take no load arguments: a load is held, and
            # issued once the forward is submitted.
            self.kv_connector.pre_forward(scheduler_output)
        hidden_states = self._model_forward(
            input_batch,
            attn_metadata,
            model_inputs,
            intermediate_tensors,
            num_tokens_across_dp=num_tokens_across_dp,
        )
        if not dummy_run:
            self.kv_connector.finish_forward()
        if (not dummy_run or dp_idle) and has_kv_transfer_group():
            # Submitted, not awaited: a held read now runs against an idle host.
            flush_deferred_loads(get_kv_transfer_group())
        aux_hidden_states = None
        if isinstance(hidden_states, tuple):
            hidden_states, aux_hidden_states = hidden_states
        self.execute_model_state = ExecuteModelState(
            input_batch,
            attn_metadata,
            hidden_states,
            aux_hidden_states,
            scheduler_output.finished_req_ids,
            ec_connector_output,
        )
        if get_pp_group().is_last_rank:
            return None
        # A stage before the last hands its output on; the worker sends it.
        if intermediate_tensors is not None:
            for key in self.aux_relay_keys:
                hidden_states[key] = intermediate_tensors[key]
        return hidden_states

    def _merges_mm_embeds(self, input_batch: InputBatch) -> bool:
        """Whether the step's graph merges multimodal embeddings: a prefill on
        the first stage of a multimodal model. The decode graph takes none."""
        return (
            self.encoder_cache is not None
            and not input_batch.decode_graph_eligible
            and get_pp_group().is_first_rank
        )

    def _stage_mm_embeds(
        self,
        input_batch: InputBatch,
        mm_rows: list[tuple[int, int, torch.Tensor]],
        mm_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        mm_embeds, mm_mask = self.input_stager.stage_mm_embeds(
            mm_rows,
            mm_mask,
            self.model_state.mm_embeds_size(),
            InputLayout(
                num_reqs=input_batch.num_reqs,
                num_reqs_padded=input_batch.num_reqs_after_padding,
                query_len=input_batch.input_ids.shape[1],
                query_len_padded=input_batch.query_len_after_padding,
            ),
        )
        return {"mm_embeds": mm_embeds, "mm_mask": mm_mask}

    def recv_intermediate_tensors(self) -> IntermediateTensors:
        """The previous stage's output, received into the fixed buffers of its
        shape, as a graph input keeps its address; a fresh buffer each step, as
        upstream's `irecv_tensor_dict` allocates, costs a device copy into it.
        As upstream, the wait is left to the first read of the tensors."""
        pp_group = get_pp_group()
        src = (pp_group.rank_in_group - 1) % pp_group.world_size
        metadata = pp_group.recv_object(src=src)
        num_reqs_padded, query_len = (int(d) for d in metadata[0][1].size[:2])
        buffers = self._intermediate_buffers(num_reqs_padded, query_len)
        handles = [
            torch.distributed.irecv(
                buffers[name], src=pp_group.ranks[src], group=pp_group.device_group
            )
            for name, _ in metadata
        ]
        return AsyncIntermediateTensors(dict(buffers.tensors), comm_handles=handles)

    def _intermediate_buffers(
        self, num_reqs_padded: int, query_len: int
    ) -> IntermediateTensors:
        """The fixed [num_reqs_padded, query_len, ...] graph inputs of a shape."""
        key = (num_reqs_padded, query_len)
        if (buffers := self.intermediate_buffers.get(key)) is None:
            empty = self.model.make_empty_intermediate_tensors(
                batch_size=num_reqs_padded * query_len,
                dtype=self.model_config.dtype,
                device=self.device,
            )
            buffers = IntermediateTensors(
                {k: v.view(num_reqs_padded, query_len, -1) for k, v in empty.items()}
            )
            self.intermediate_buffers[key] = buffers
        return buffers

    def _model_forward(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        model_inputs: dict[str, torch.Tensor],
        intermediate_tensors: IntermediateTensors | None = None,
        num_tokens_across_dp: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        """Stage the batch and run the forward under its attention metadata;
        `model_inputs` joins the staged inputs, or replaces one by name."""
        if not get_pp_group().is_first_rank:
            if intermediate_tensors is None:  # a dummy run
                intermediate_tensors = self._intermediate_buffers(
                    input_batch.num_reqs_after_padding,
                    input_batch.query_len_after_padding,
                )
            # Reading the tensors waits for the receive.
            model_inputs = {
                **model_inputs,
                "intermediate_tensors": IntermediateTensors(
                    dict(intermediate_tensors.tensors)
                ),
            }
        # A drafter that reads the target's states takes every row.
        logits_indices = (
            None
            if isinstance(self.speculator, DraftModelSpeculator)
            else input_batch.logits_indices
        )
        # An M-RoPE state hands its [num_dims, B, S] positions on the host.
        model_inputs = dict(model_inputs)
        positions = model_inputs.pop("positions", None)
        if positions is None:
            positions = torch.from_numpy(input_batch.positions)
        staged = self.input_stager.stage(
            input_ids=torch.from_numpy(input_batch.input_ids),
            positions=positions,
            token_indices=(
                None if logits_indices is None else torch.from_numpy(logits_indices)
            ),
            layout=InputLayout(
                num_reqs=input_batch.num_reqs,
                num_reqs_padded=input_batch.num_reqs_after_padding,
                query_len=input_batch.input_ids.shape[1],
                query_len_padded=input_batch.query_len_after_padding,
            ),
        )
        stage_attn_metadata(self.attn_groups, attn_metadata)
        assert self.kv_caches is not None
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            # The requests' rows, padding after: a verification window's slack
            # rides with its request.
            num_tokens=input_batch.num_reqs * input_batch.input_ids.shape[1],
            num_tokens_across_dp=num_tokens_across_dp,
            num_padded_tokens=input_batch.num_tokens_padded,
            **build_kv_cache_forward_context_kwargs(self.kv_caches.bases),
        ):
            return self.model_forward(
                staged.token_indices,
                **{
                    "input_ids": staged.input_ids,
                    "positions": staged.positions,
                    **model_inputs,
                },
            )

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncOutput | ModelRunnerOutput:
        assert self.execute_model_state is not None
        (
            input_batch,
            attn_metadata,
            hidden_states,
            aux_hidden_states,
            finished_req_ids,
            ec_connector_output,
        ) = self.execute_model_state
        self.execute_model_state = None
        if not get_pp_group().is_last_rank:
            # The last stage samples; this one learns the tokens from the
            # scheduler's next output.
            return ModelRunnerOutput.with_ec_conn_output(
                ModelRunnerOutput.with_kv_conn_output_only(
                    self.kv_connector.post_forward(finished_req_ids)
                ),
                ec_connector_output,
            )

        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )
        parallel_config = self.vllm_config.parallel_config
        model_runner_output = RBLNModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=[],
            ec_connector_output=ec_connector_output,
        )
        async_output = AsyncOutput(
            model_runner_output,
            sampler_output,
            None if num_sampled is None else num_sampled.numpy(),
            fail_fast=self.fail_fast,
            rank=parallel_config.rank,
            dp_rank=parallel_config.data_parallel_rank,
        )
        if self.defers_spec_step:
            self.pending_spec_step = PendingSpecStep(
                async_output,
                input_batch,
                attn_metadata,
                hidden_states if aux_hidden_states is None else aux_hidden_states,
            )
        else:
            # Only a step that defers its drafter leaves the counts unread.
            assert num_sampled is not None
            self.postprocess_sampled(input_batch, async_output, num_sampled.numpy())
            self.model_state.postprocess_state(
                input_batch.idx_mapping_np, num_sampled.numpy()
            )
        # As upstream: the transfer results now, the saves once the draft has
        # written its KV too.
        model_runner_output.kv_connector_output = self.kv_connector.post_forward(
            finished_req_ids, defer_finalize=self.speculator is not None
        )
        if self.speculator is not None:
            # A producer verifies no drafts. A draft model still runs, to write
            # the KV the consumer's drafter reads; a host drafter has nothing to do.
            if not self.defers_spec_step and (
                not self.strict_kv_producer
                or isinstance(self.speculator, DraftModelSpeculator)
            ):
                assert num_sampled is not None
                drafts = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    hidden_states if aux_hidden_states is None else aux_hidden_states,
                    num_sampled.numpy(),
                )
                if not self.strict_kv_producer:
                    self.draft_token_ids = DraftTokenIds(
                        input_batch.req_ids, drafts.tolist()
                    )
                    # With the step's tokens, for the scheduler to apply.
                    model_runner_output.draft_token_ids = self.draft_token_ids
            self.kv_connector.finalize_step()
        return async_output

    @torch.inference_mode()
    def pool(self) -> ModelRunnerOutput:
        """Upstream's pooling step in place of sampling: each finished request's
        pooler output, on the host. A stage before the last returns none."""
        assert self.execute_model_state is not None
        input_batch, _, hidden_states, _, finished_req_ids, ec_connector_output = (
            self.execute_model_state
        )
        self.execute_model_state = None
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
        if self.pooling_runner is None:
            return ModelRunnerOutput.with_ec_conn_output(
                ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output),
                ec_connector_output,
            )
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )
        if isinstance(pooler_output, torch.Tensor):
            pooler_output = list(pooler_output.unbind())
        return ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            pooler_output=[
                out.cpu() if done and out is not None else None
                for out, done in zip(pooler_output, finished_mask, strict=True)
            ],
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
        )

    def resolve_spec_step(self) -> None:
        """Finish the last step under async scheduling with a drafter, before
        this one changes anything the drafter reads: its tokens join the
        history once they reach the host, then it drafts from them, as a
        synchronous step does inside `sample_tokens`."""
        pending, self.pending_spec_step = self.pending_spec_step, None
        if pending is None:
            return
        assert self.speculator is not None
        input_batch = pending.input_batch
        num_sampled = pending.async_output.num_sampled()
        self.postprocess_sampled(input_batch, pending.async_output, num_sampled)
        self.model_state.postprocess_state(input_batch.idx_mapping_np, num_sampled)
        drafts = self.speculator.propose(
            input_batch, pending.attn_metadata, pending.hidden_states, num_sampled
        )
        # No columns from a speculator that skipped the step.
        self.draft_tokens_np[input_batch.idx_mapping_np, : drafts.shape[1]] = drafts

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        """The drafts the last step proposed, once. The scheduler takes real
        tokens, not upstream's draft counts: it checks them against a grammar."""
        if self.defers_spec_step:
            # The engine asks between this step's execute_model and its
            # sample_tokens, for the drafts this step verifies: each request's
            # own, which a batch that sat out a prefill step holds from before.
            assert self.execute_model_state is not None
            input_batch = self.execute_model_state.input_batch
            return DraftTokenIds(
                input_batch.req_ids,
                self.draft_tokens_np[input_batch.idx_mapping_np].tolist(),
            )
        draft_token_ids, self.draft_token_ids = self.draft_token_ids, None
        return draft_token_ids

    def wait_for_pending_sampled(self) -> None:
        """Wait for the last step's token copy, which only the next step reads."""
        pending = self.pending_sampled or self.pending_spec_step
        if pending is not None:
            pending.async_output.sampled_token_ids()
            self.pending_sampled = self.pending_spec_step = None


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any]
    hidden_states: torch.Tensor
    # EAGLE3's: the target's aux hidden states, combined by the draft's fc.
    aux_hidden_states: torch.Tensor | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None


class PendingSampled(NamedTuple):
    """Where a step's sampled tokens go in the host history: the batch row of
    each, its slot and position."""

    async_output: AsyncOutput
    rows: np.ndarray
    slots: np.ndarray
    positions: np.ndarray


class PendingSpecStep(NamedTuple):
    """A step whose tokens are still on the device, and what its drafter takes."""

    async_output: AsyncOutput
    input_batch: InputBatch
    attn_metadata: dict[str, Any]
    # The target's hidden states, or its aux states for EAGLE3.
    hidden_states: torch.Tensor


class BatchReqState(NamedTuple):
    """Host request state for a scheduled batch, in batch (sorted) order."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs]
    # The tokens a request the step runs: a prefill's chunk, a decode's one,
    # or a verification's window.
    query_len: int
    # The drafts each request verifies this step, as the scheduler sent them.
    draft_tokens: list[list[int]]
    idx_mapping_np: np.ndarray  # [num_reqs]
    # The positions the batch starts at, on the host where RBLN builds them.
    num_computed_tokens_np: np.ndarray  # [num_reqs]
    prefill_len_np: np.ndarray  # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]
    is_prefilling_np: np.ndarray  # [num_reqs]
    has_prefill: bool
    prefill_runs_as_decode_np: np.ndarray  # [num_reqs]
    decode_graph_eligible: bool


def sort_batch_req_ids(
    req_ids: list[str], num_computed_tokens: np.ndarray
) -> list[str]:
    """The batch order every input, the sampler and the output share.

    Upstream's name, RBLN's rule: the batched decode kernel handles the first
    `valid_batch[p]` rows of a partition and skips the rest, which is only
    correct with rows in descending sequence length. A stable sort, so equal
    lengths keep the scheduler's order.
    """
    order = np.argsort(-num_computed_tokens, kind="stable")
    return [req_ids[i] for i in order]
