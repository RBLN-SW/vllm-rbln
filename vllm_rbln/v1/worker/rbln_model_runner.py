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

import dataclasses
import os
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from copy import copy, deepcopy
from typing import Any, Literal, NamedTuple, TypeAlias, cast

import numpy as np
import torch
from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.config.cache import CacheConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.parallel_state import TensorMetadata, get_pp_group
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.models.interfaces import (
    SupportsMRoPE,
    SupportsMultiModal,
    supports_eagle3,
    supports_realtime,
    supports_transcription,
)
from vllm.model_executor.models.interfaces_base import (
    VllmModelForPooling,
    is_pooling_model,
    is_text_generation_model,
)
from vllm.multimodal.inputs import MultiModalKwargsItem
from vllm.multimodal.utils import group_and_batch_mm_kwargs
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingType
from vllm.sequence import IntermediateTensors
from vllm.tasks import GenerationTask, PoolingTask, SupportedTask
from vllm.tracing import instrument
from vllm.utils import length_from_prompt_token_ids_or_embeds
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import PIN_MEMORY, kv_cache_dtype_str_to_dtype
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import create_fast_prefill_custom_backend
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.sched.output import (
    GrammarOutput,
    NewRequestData,
)
from vllm.v1.executor.abstract import Executor
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.kv_cache_interface import (
    EncoderOnlyAttentionSpec,
    FullAttentionSpec,
    KVCacheConfig,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    DraftTokenIds,
    ECConnectorOutput,
    KVConnectorOutput,
    LogprobsLists,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
    SamplerOutput,
    make_empty_encoder_model_runner_output,
)
from vllm.v1.sample.logits_processor import (
    LogitsProcessors,
    MoveDirectionality,
    build_logitsprocs,
)
from vllm.v1.sample.logits_processor.interface import LogitsProcessor
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.sampler import Sampler
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.spec_decode.ngram_proposer import NgramProposer
from vllm.v1.spec_decode.suffix_decoding import SuffixDecodingProposer
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.ec_connector_model_runner_mixin import ECConnectorModelRunnerMixin
from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch
from vllm.v1.worker.kv_connector_model_runner_mixin import (
    KVConnectorModelRunnerMixin,
)
from vllm.v1.worker.utils import (
    AttentionGroup,
    AttentionSpec,
    KVCacheGroupSpec,
    KVCacheSpec,
    add_kv_sharing_layers_to_kv_cache_groups,
    sanity_check_mm_encoder_outputs,
)

from vllm_rbln import envs
from vllm_rbln.compilation import (
    build_process_group_dict,
    compile,
    create_compile_context,
    mark_decoder_regions,
    set_compile_stage,
)
from vllm_rbln.config import RBLNConfig
from vllm_rbln.distributed.kv_transfer.kv_connector.v1.utils import (
    SupportsBlockAuxKVCaches,
    flush_deferred_loads,
    iter_kv_connectors,
)
from vllm_rbln.forward_context import set_forward_context
from vllm_rbln.logger import init_logger
from vllm_rbln.model_executor.models.interfaces import (
    SupportsRBLNMultiModal,
    supports_rbln_mm_prefix,
    supports_rbln_multimodal,
)
from vllm_rbln.platform import use_device_tensor
from vllm_rbln.v1.attention.backends.flash_attention import (
    RBLNFlashAttentionMetadata,
    RBLNFlashAttentionMetadataBuilder,
)
from vllm_rbln.v1.attention.backends.gdn_attn import (
    RBLNGDNAttentionMetadata,
    RBLNGDNAttentionMetadataBuilder,
)
from vllm_rbln.v1.attention.backends.mla.indexer import RBLNDeepseekV32IndexerBackend
from vllm_rbln.v1.attention.kv_cache_bindings import (
    KVCacheViewInfo,
    attach_kv_cache_bindings,
    build_kv_cache_base_bindings,
    build_kv_cache_forward_context_kwargs,
    kv_cache_dynamic_axis,
    kv_cache_tensor_key,
    validate_shared_attention_kv_cache_contiguity,
)
from vllm_rbln.v1.core.rbln_kv_cache_manager import KVCacheCopyOp
from vllm_rbln.v1.core.rbln_scheduler import RBLNSchedulerOutput
from vllm_rbln.v1.core.utils import (
    decode_batch_size,
    is_strict_kv_producer,
    num_base_tokens,
    resolve_propagated_token_write,
    step_is_prefill,
    sub_block_size_in_use,
)
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec, RBLNSlidingWindowSpec
from vllm_rbln.v1.sample.ops.fused_penalty import supports_vocab
from vllm_rbln.v1.sample.rbln_logits_processor import build_rbln_logitsprocs
from vllm_rbln.v1.sample.rbln_rejection_sampler import RBLNRejectionSampler
from vllm_rbln.v1.sample.rbln_sampler import WARM_UP_CONFIGS, RBLNSampler
from vllm_rbln.v1.spec_decode import DRAFT_MODEL_PROPOSERS
from vllm_rbln.v1.spec_decode.dflash import RBLNDFlashProposer
from vllm_rbln.v1.spec_decode.eagle import RBLNEagleProposer
from vllm_rbln.v1.spec_decode.eagle3_pp import (
    aux_hidden_states_enabled,
    install_aux_handoff_slots,
)
from vllm_rbln.v1.spec_decode.gemma4 import RBLNGemma4Proposer
from vllm_rbln.v1.spec_decode.medusa import RBLNMedusaProposer
from vllm_rbln.v1.worker import mega_cache
from vllm_rbln.v1.worker.async_output import AsyncRBLNModelRunnerOutput
from vllm_rbln.v1.worker.bucketing import get_bucketing_manager
from vllm_rbln.v1.worker.dp_utils import (
    BatchDescriptor,
    BatchRoute,
    DPStatus,
    ShapeConfig,
    coordinate_batch_across_dp,
    determine_batch_execution_and_padding,
)
from vllm_rbln.v1.worker.input_stager import InputLayout, InputStager, StagedModelInputs
from vllm_rbln.v1.worker.utils import (
    canonical_kv_layers,
    copy_host_device_kv_blocks,
    dynamic_kv_enabled,
    get_kv_cache_names,
    kv_cache_extents,
    prepare_kernel_block_sizes,
    reorder_input_batch,
)

logger = init_logger(__name__)

AttnMetadataDict: TypeAlias = dict[str, AttentionMetadata]
PerLayerAttnMetadata: TypeAlias = AttnMetadataDict  #  | list[AttnMetadataDict]


def _copy_pooler_output(
    raw_pooler_output: PoolerOutput, finished_mask: list[bool]
) -> list[torch.Tensor | None]:
    num_reqs = len(finished_mask)

    if isinstance(raw_pooler_output, torch.Tensor):
        if raw_pooler_output.shape[0] != num_reqs:
            raise ValueError(
                "Pooler output batch size does not match finished mask size: "
                f"{raw_pooler_output.shape[0]} != {num_reqs}"
            )

        num_finished = sum(finished_mask)
        if num_finished == 0:
            return [None] * num_reqs
        if num_finished == num_reqs:
            return list(raw_pooler_output)

        # partial finished
        finished_indices = [i for i, include in enumerate(finished_mask) if include]
        index_tensor = torch.tensor(
            finished_indices, device=raw_pooler_output.device, dtype=torch.long
        )
        finished_outputs = raw_pooler_output.index_select(0, index_tensor)
        partial_pooler_output: list[torch.Tensor | None] = [None] * num_reqs
        for i, out in zip(finished_indices, finished_outputs):
            partial_pooler_output[i] = out
        return partial_pooler_output

    assert isinstance(raw_pooler_output, list)
    if len(raw_pooler_output) != num_reqs:
        raise ValueError(
            "Pooler output batch size does not match finished mask size: "
            f"{len(raw_pooler_output)} != {num_reqs}."
        )

    pooler_output: list[torch.Tensor | None] = [None] * num_reqs
    for i, (out, include) in enumerate(zip(raw_pooler_output, finished_mask)):
        if include and out is not None:
            pooler_output[i] = out
    return pooler_output


class ExecuteModelState(NamedTuple):
    """Ephemeral cached state transferred between execute_model() and
    sample_tokens(), after execute_model() returns None."""

    scheduler_output: RBLNSchedulerOutput
    logits: torch.Tensor
    spec_decode_metadata: SpecDecodeMetadata | None
    spec_decode_common_attn_metadata: CommonAttentionMetadata | None
    hidden_states: torch.Tensor
    sample_hidden_states: torch.Tensor
    combined_hidden_states: torch.Tensor | None


class RBLNModelRunner(KVConnectorModelRunnerMixin, ECConnectorModelRunnerMixin):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        self.vllm_config = vllm_config
        self.fail_fast = issubclass(Executor.get_class(vllm_config), MultiprocExecutor)
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        # self.offload_config = vllm_config.offload_config
        self.compilation_config = vllm_config.compilation_config
        # self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self.rbln_config: RBLNConfig = vllm_config.additional_config

        # Step phase; see is_prefill for authority and lifecycle.
        self._is_prefill_step: bool = False
        # self.observability_config = vllm_config.observability_config

        model_config = self.model_config
        cache_config = self.cache_config
        scheduler_config = self.scheduler_config
        parallel_config = self.parallel_config
        self.device = device
        self.dtype = model_config.dtype

        self.kv_cache_dtype = kv_cache_dtype_str_to_dtype(
            cache_config.cache_dtype, model_config
        )

        # Pooling models
        self.is_pooling_model = model_config.runner_type == "pooling"

        # These will be overridden in load_model()
        self.max_model_len = model_config.max_model_len
        self.max_num_tokens = scheduler_config.max_num_batched_tokens
        assert self.rbln_config.prefill_chunk_size is not None  # resolved at start-up
        self.prefill_chunk_sizes = self.rbln_config.prefill_chunk_size
        self.max_num_reqs = scheduler_config.max_num_seqs

        self.dcp_world_size = self.parallel_config.decode_context_parallel_size

        # Model-related.
        self.cascade_attn_enabled = not self.model_config.disable_cascade_attn
        # Set in load_model by _resolve_mm_support.
        self.supports_mm_inputs = False
        # [3, tokens]: the T / H / W positions of an M-RoPE model that takes
        # images (load_model); None when the model reads plain positions.
        self.mrope_positions: torch.Tensor | None = None

        self.encoder_cache: dict[str, torch.Tensor] = {}

        # NOTE(RBLN): Compilation context for marking the KV cache address as static.
        self.compile_context = (
            create_compile_context(use_weight_sharing=True, use_global_ctx=True)
            if not use_device_tensor()
            else None
        )
        self.runtime_holder: list = []

        self.use_async_scheduling = self.scheduler_config.async_scheduling

        # Sampler
        if self.rbln_config.use_custom_sampler:
            self.sampler = RBLNSampler(
                logprobs_mode=self.model_config.logprobs_mode,
                compile_context=self.compile_context,
                fused_sampling=self.rbln_config.use_fused_sampling,
            )
            logger.info("Using RBLN sampler.")
        else:
            self.sampler = Sampler(self.model_config.logprobs_mode)

        # Async scheduling state.
        self._prev_async_output: AsyncRBLNModelRunnerOutput | None = None
        self._async_logprobs_tensors: LogprobsTensors | None = None
        self._placeholder_pos: dict[str, int] = {}

        # Lazy initialization
        # Initialize in initialize_kv_cache
        self.kv_caches: list[torch.Tensor] = []
        # Layer name -> which axis of its cache a block indexes.
        self.kv_cache_block_axes: dict[str, int] = {}
        self.kv_cache_bases: list[torch.Tensor] = []
        self.kv_cache_view_infos: list[KVCacheViewInfo] = []
        self.aux_kv_cache_specs: dict[str, RBLNBlockAuxSpec] = {}
        # Set in initialize_kv_cache: a recurrent state (a MambaSpec group) under
        # speculative decoding, whose verify step replays the accepted drafts.
        self.replays_accepted_drafts = False
        self.num_accepted_tokens_by_req: dict[str, int] = {}
        # Under replays_accepted_drafts, the last position of each request's previous
        # step: the recurrent state's block that step stored, which the next loads.
        self.state_pos_by_req: dict[str, int] = {}
        # KV cache layer names in the deterministic order
        # the KV connector relies on for region<->layer agreement.
        self.kv_cache_names: list[str] = []
        self.kv_cache_positions: dict[str, int] = {}
        self.kv_cache_allocations: dict[tuple, str] = {}
        # Layers a sub-block hit copies as whole blocks, not just the hit rows.
        self.kv_cache_whole_block_copy: set[str] = set()
        self.kv_cache_head_inner: dict[str, int] = {}
        # Initialize in initialize_kv_cache_tensors
        self.cross_layers_kv_cache: torch.Tensor | None = None
        self.cross_layers_attn_backend: type[AttentionBackend] | None = None
        # indexes: [kv_cache_group_id][attn_group]
        self.attn_groups: list[list[AttentionGroup]] = []

        # Set up speculative decoding.
        # NOTE(Jiayi): We put the entire draft model on the last PP rank.
        # This is not ideal if there are many layers in the draft model.
        self.drafter: (
            RBLNEagleProposer
            | RBLNMedusaProposer
            | NgramProposer
            | SuffixDecodingProposer
            | RBLNDFlashProposer
            | None
        ) = None
        self.use_aux_hidden_state_outputs = aux_hidden_states_enabled(
            self.speculative_config
        )

        if self.speculative_config and get_pp_group().is_last_rank:
            if self.speculative_config.method == "ngram":
                self.drafter = NgramProposer(self.vllm_config)
            elif self.speculative_config.method == "suffix":
                self.drafter = SuffixDecodingProposer(self.vllm_config)
            elif self.speculative_config.method == "medusa":
                self.drafter = RBLNMedusaProposer(self.vllm_config, self.device)
            elif self.speculative_config.method == "dflash":
                self.drafter = RBLNDFlashProposer(self.vllm_config, self.device, self)
            elif self.speculative_config.use_gemma4_mtp():
                self.drafter = RBLNGemma4Proposer(self.vllm_config, self.device, self)
            elif self.speculative_config.use_eagle():
                self.drafter = RBLNEagleProposer(self.vllm_config, self.device, self)
            else:
                raise ValueError(
                    "Unsupported speculative decoding method: "
                    f"{self.speculative_config.method}"
                )
            self.rejection_sampler = RBLNRejectionSampler(
                self.sampler,
                self.compile_context,
                self.speculative_config,
                self.device,
                use_rbln_sampler=self.rbln_config.use_custom_sampler,
            )

        self.num_spec_tokens = 0
        if self.speculative_config:
            self.num_spec_tokens = self.speculative_config.num_speculative_tokens
            draft_config = self.speculative_config.draft_model_config
            if draft_config is not None and draft_config.max_model_len is not None:
                self.effective_drafter_max_model_len = draft_config.max_model_len
            else:
                self.effective_drafter_max_model_len = self.max_model_len

        # Request states.
        self.requests: dict[str, CachedRequestState] = {}
        self.prompt_token_arrays: dict[str, np.ndarray] = {}
        self.num_prompt_logprobs: dict[str, int] = {}

        # Input Batch
        logits_processors = model_config.logits_processors
        custom_logitsprocs: Sequence[str | type[LogitsProcessor]] = (
            tuple(logits_processors) if logits_processors is not None else ()
        )
        placeholder_block_size = (
            self.cache_config.block_size or CacheConfig.DEFAULT_BLOCK_SIZE
        )
        self._init_block_sizes = [placeholder_block_size]
        self._init_kernel_block_sizes = [placeholder_block_size]
        placeholder_max_num_blocks = cdiv(self.max_model_len, placeholder_block_size)
        logitsprocs_builder = (
            build_rbln_logitsprocs
            if self.rbln_config.use_custom_sampler
            else build_logitsprocs
        )

        logitsprocs = logitsprocs_builder(
            self.vllm_config,
            self.device,
            PIN_MEMORY,
            self.is_pooling_model,
            custom_logitsprocs,
        )
        self.input_batch = InputBatch(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            device=self.device,
            vocab_size=model_config.get_vocab_size(),
            block_sizes=[cache_config.block_size],
            kernel_block_sizes=[cache_config.block_size],
            max_num_blocks_per_req=[placeholder_max_num_blocks],
            num_spec_tokens=self.num_spec_tokens,
            logitsprocs=logitsprocs,
            logitsprocs_need_output_token_ids=bool(custom_logitsprocs),
            is_pooling_model=self.is_pooling_model,
            cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
        )

        # Persistent buffers
        self.input_ids = torch.zeros(self.max_num_tokens, dtype=torch.int32)
        self.positions = torch.zeros(self.max_num_tokens, dtype=torch.int64)
        self.query_start_loc = torch.zeros(self.max_num_reqs + 1, dtype=torch.int32)
        self.query_start_loc_np = self.query_start_loc.numpy()
        self.decode_back_pad = torch.zeros(self.max_num_reqs, dtype=torch.int32)
        self.decode_back_pad_np = self.decode_back_pad.numpy()
        self.state_load_pos = torch.zeros(self.max_num_reqs, dtype=torch.int32)
        self.state_load_pos_np = self.state_load_pos.numpy()
        self.seq_lens = torch.zeros(self.max_num_tokens, dtype=torch.int32)
        self.seq_lens_np = self.seq_lens.numpy()
        self.discard_request_mask = torch.zeros(self.max_num_reqs, dtype=torch.bool)
        self.intermediate_tensors_dict: dict[tuple[int, int], IntermediateTensors] = {}
        self.input_stager = InputStager(self.device)
        self._group_shared_staging: dict[tuple, torch.Tensor] = {}

        # OPTIMIZATION: Cache the tensors rather than creating them every step.
        # Keep in int64 to avoid overflow with long context
        self.arange_np = np.arange(
            max(self.max_num_reqs + 1, self.max_model_len, self.max_num_tokens),
            dtype=np.int64,
        )

        # Layer pairings for cross-layer KV sharing.
        # If an Attention layer `layer_name` is in the keys of this dict, it
        # means this layer will perform attention using the keys and values
        # from the KV cache of `shared_kv_cache_layers[layer_name]`.
        self.shared_kv_cache_layers: dict[str, str] = {}
        self.kv_sharing_fast_prefill_eligible_layers: set[str] = set()

        self.kv_sharing_fast_prefill_logits_indices = None
        if self.cache_config.kv_sharing_fast_prefill:
            self.kv_sharing_fast_prefill_logits_indices = torch.zeros(
                self.max_num_tokens, dtype=torch.int32, device=self.device
            )

        # Attention layers that are only in the KVCacheConfig of the runner
        # (e.g., KV sharing, encoder-only attention), but not in the
        # KVCacheConfig of the scheduler.
        self.runner_only_attn_layers: set[str] = set()

        # Cached outputs.
        self._draft_token_ids: list[list[int]] | torch.Tensor | None = None
        # Output tokens of the rows a prefill-only step evicted, as arrays, keyed
        # by request id: what the re-add after it copies instead of the list.
        self._evicted_rows: dict[str, np.ndarray] = {}
        # Under async scheduling the scheduler has no draft ids and schedules -1
        # placeholders: each request's drafts from its last drafter run, which a
        # decode batch that sat out a prefill reads back in a new row order.
        self._draft_token_ids_by_req: dict[str, list[int]] = {}
        # Under async scheduling with a drafter, the last step's drafter inputs and
        # whether they fit the drafter, until the step is resolved.
        self._pending_draft: tuple[ExecuteModelState, bool] | None = None

        # Ephemeral state transferred between execute_model() and sample_tokens().
        self.execute_model_state: ExecuteModelState | None = None
        # KV-connector output carried from execute_model() to sample_tokens()
        # (and across the PP / pooling / empty-batch paths).
        self.kv_connector_output: KVConnectorOutput | None = None
        # The EC-connector output, carried the same way.
        self.ec_connector_output: ECConnectorOutput | None = None

        # NOTE(RBLN): RBLN compiles a fixed decode-batch shape, so bucket to the
        # per-PP-stage decode batch (max_num_seqs // pp_size) -- the same ceiling
        # the scheduler's admission cap uses -- not the raw max_num_seqs.
        self.bucketing_manager = get_bucketing_manager(
            self.rbln_config.decode_batch_bucket_strategy,
            max_batch_size=decode_batch_size(
                self.max_num_reqs, self.parallel_config.pipeline_parallel_size
            ),
            min_batch_size=self.rbln_config.decode_batch_bucket_min,
            step=self.rbln_config.decode_batch_bucket_step,
            limit=self.rbln_config.decode_batch_bucket_limit,
            manual_buckets=self.rbln_config.decode_batch_bucket_manual_buckets,
        )
        logger.info(
            "Using %s. Decode batch buckets: %s",
            type(self.bucketing_manager).__name__,
            self.bucketing_manager.decode_batch_buckets,
        )

        self.is_strict_kv_producer = is_strict_kv_producer(vllm_config)

        self.specialized_moe_decode = (
            parallel_config.data_parallel_size > 1
            and self.rbln_config.specialize_moe_decode
        )
        # The batched dynamic decode kernel on REBEL CR13 processes the first
        # valid_batch[p] rows of partition p and early-exits on the rest, which
        # is only correct when rows are sorted by descending sequence length.
        self.sort_batch_by_length = current_platform.is_cr13()

        # Static, so the per-step decision only has to supply this step's counts.
        self.shape_config = ShapeConfig(
            decode_batch_buckets=self.bucketing_manager.decode_batch_buckets,
            find_bucket=self.bucketing_manager.find_decode_batch_bucket,
            max_num_tokens=self.max_num_tokens,
            specialized_moe_decode=self.specialized_moe_decode,
        )

        self.offload_context = nullcontext
        if use_device_tensor() and not envs.VLLM_RBLN_DISABLE_OFFLOAD:
            self.offload_context = torch.rbln.offload

        # What this step's ranks reported. The draft decides its own shapes from
        # it rather than reducing a second time.
        self.dp_status: DPStatus | None = None

    def _get_positions(self, num_tokens: Any):
        assert not isinstance(num_tokens, int)
        return self.positions[:num_tokens]

    def _init_model_kwargs(self):
        model_kwargs = dict[str, Any]()

        if not self.is_pooling_model:
            return model_kwargs

        num_reqs = self.input_batch.num_reqs
        pooling_params = self.input_batch.get_pooling_params()

        token_type_id_requests = dict[int, Any]()
        for i, param in enumerate(pooling_params):
            if (
                param.extra_kwargs is not None
                and (token_types := param.extra_kwargs.get("compressed_token_type_ids"))
                is not None
            ):
                token_type_id_requests[i] = token_types

        if len(token_type_id_requests) == 0:
            return model_kwargs

        # TODO(RBLN): RBLN keeps seq_lens on CPU for now. If this becomes a device
        # tensor, switch to a CPU-side cached length buffer to avoid device copy.
        seq_lens = self.seq_lens[:num_reqs].tolist()
        token_type_ids = []

        for i in range(num_reqs):
            seq_len_i = seq_lens[i]
            pos = token_type_id_requests.get(i, seq_len_i)
            ids = (torch.arange(seq_len_i) >= pos).int()
            token_type_ids.append(ids)

        token_type_ids_cpu = torch.empty(sum(seq_lens), dtype=torch.int32)
        torch.cat(token_type_ids, out=token_type_ids_cpu)
        model_kwargs["token_type_ids"] = token_type_ids_cpu
        return model_kwargs

    def _may_reorder_batch(self, scheduler_output: RBLNSchedulerOutput) -> None:
        # Upstream splits the batch into decode / prefill regions here. RBLN batches
        # are single-phase, so instead this is a stable sort by descending sequence
        # length, done only when sort_batch_by_length (resolved in __init__) is set.
        if (
            not self.sort_batch_by_length
            or len(self.kv_cache_config.kv_cache_groups) == 0
        ):
            return

        ib = self.input_batch
        n = len(ib.req_ids)
        toks = ib.num_tokens_no_spec[:n]

        # The batch is reordered in place every step, so in steady-state decode
        # it is already sorted and a stable argsort would be identity; skip via
        # an O(n) non-increasing check.
        if n <= 1 or bool(np.all(toks[:-1] >= toks[1:])):
            return

        orig_indices = np.arange(n)
        sorted_order = np.argsort(toks * (-1), kind="stable")
        src_indices = orig_indices[sorted_order]
        src_to_dst = {
            int(src): int(dst)
            for src, dst in zip(src_indices, orig_indices, strict=False)
        }

        # Emit the pairwise-swap records logits processors replay to realign
        # their per-request state (only for non-pooling models, matching
        # swap_states), then apply the permutation in one pass.
        if not ib.is_pooling_model:
            moved = ib.batch_update_builder.moved
            for src in src_to_dst:
                dst = src_to_dst[src]
                while src != dst:
                    moved.append((src, dst, MoveDirectionality.SWAP))
                    next_dst = src_to_dst.get(dst, dst)
                    src_to_dst[dst] = dst
                    dst = next_dst

        reorder_input_batch(ib, sorted_order)

    def _update_states(self, scheduler_output: RBLNSchedulerOutput) -> None:
        """Update the cached states and the persistent batch with the scheduler
        output."""
        # Remove finished requests from the cached states.
        for req_id in scheduler_output.finished_req_ids:
            self.requests.pop(req_id, None)
            self.num_prompt_logprobs.pop(req_id, None)
            self.prompt_token_arrays.pop(req_id, None)
            self.num_accepted_tokens_by_req.pop(req_id, None)
            self.state_pos_by_req.pop(req_id, None)
            self._evicted_rows.pop(req_id, None)
            self._draft_token_ids_by_req.pop(req_id, None)

        for mm_hash in scheduler_output.free_encoder_mm_hashes:
            self.encoder_cache.pop(mm_hash, None)

        # Remove the finished requests from the persistent batch.
        for req_id in scheduler_output.finished_req_ids:
            self.input_batch.remove_request(req_id)
        if isinstance(self.sampler, RBLNSampler):
            self.sampler.forget_requests(scheduler_output.finished_req_ids)

        scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
        cached_req_ids = self.input_batch.req_id_to_index.keys()
        resumed_req_ids = scheduler_output.scheduled_cached_reqs.resumed_req_ids

        # Re-added requests and custom logits processor updates consume history.
        # Repair it before those reads or a streaming update replaces it.
        if (
            self.use_async_scheduling
            and self._prev_async_output is not None
            and (
                self.input_batch.logitsprocs_need_output_token_ids
                or any(
                    req_id in self._prev_async_output.placeholder_pos
                    and (req_id not in cached_req_ids or req_id in resumed_req_ids)
                    for req_id in scheduler_output.scheduled_cached_reqs.req_ids
                )
                or any(
                    req.req_id in self._prev_async_output.placeholder_pos
                    and req.req_id in self.requests
                    for req in scheduler_output.scheduled_new_reqs
                )
            )
        ):
            self._repair_staged_input_ids()

        # Remove the unscheduled requests from the persistent batch.
        unscheduled_req_ids = cached_req_ids - (scheduled_req_ids - resumed_req_ids)
        for req_id in unscheduled_req_ids:
            self._stash_evicted_row(req_id)
            self.input_batch.remove_request(req_id)

        reqs_to_add: list[CachedRequestState] = []
        # Add new requests to the cached states.
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            if req_id in self.requests:
                # For streaming case only.
                req_state = self._update_streaming_request(req_id, new_req_data)
                reqs_to_add.append(req_state)
                continue

            sampling_params = new_req_data.sampling_params
            pooling_params = new_req_data.pooling_params

            if (
                sampling_params
                and sampling_params.sampling_type == SamplingType.RANDOM_SEED
            ):
                logger.warning_once(
                    "Request %s sets `seed`, which RBLN does not support; "
                    "sampling it unseeded.",
                    req_id,
                )

            if self.is_pooling_model:
                assert pooling_params is not None
                task = pooling_params.task
                assert task is not None, "You did not set `task` in the API"

                model = cast(VllmModelForPooling, self.get_model())
                to_update = model.pooler.get_pooling_updates(task)
                to_update.apply(pooling_params)

            req_state = CachedRequestState(
                req_id=req_id,
                prompt_token_ids=new_req_data.prompt_token_ids,
                prompt_embeds=new_req_data.prompt_embeds,
                mm_features=new_req_data.mm_features,
                sampling_params=sampling_params,
                pooling_params=pooling_params,
                generator=None,
                block_ids=new_req_data.block_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                output_token_ids=[],
                lora_request=new_req_data.lora_request,
            )
            self.requests[req_id] = req_state
            if self.mrope_positions is not None:
                self._init_mrope_positions(req_state)

            if sampling_params and sampling_params.prompt_logprobs is not None:
                self.num_prompt_logprobs[req_id] = (
                    self.input_batch.vocab_size
                    if sampling_params.prompt_logprobs == -1
                    else sampling_params.prompt_logprobs
                )

            reqs_to_add.append(req_state)

        # Update the states of the running/resumed requests.
        is_last_rank = get_pp_group().is_last_rank
        req_data = scheduler_output.scheduled_cached_reqs
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        if self.use_async_spec_decode:
            # NOTE(RBLN): the scheduler sizes these from the config, never from
            # the drafter's output (RBLNAsyncScheduler._update_after_schedule).
            drafts = self._draft_token_ids_by_req
            for req_id, placeholders in scheduled_spec_tokens.items():
                assert len(drafts.get(req_id, ())) >= len(placeholders), (
                    f"{req_id}: {len(placeholders)} drafts scheduled, "
                    f"{len(drafts.get(req_id, ()))} drafted"
                )
            scheduled_spec_tokens = {
                req_id: drafts[req_id][: len(placeholders)]
                for req_id, placeholders in scheduled_spec_tokens.items()
            }

        for i, req_id in enumerate(req_data.req_ids):
            req_state = self.requests[req_id]
            num_computed_tokens = req_data.num_computed_tokens[i]
            new_block_ids = req_data.new_block_ids[i]
            resumed_from_preemption = req_id in req_data.resumed_req_ids
            num_output_tokens = req_data.num_output_tokens[i]
            req_index = self.input_batch.req_id_to_index.get(req_id)

            # Update the cached states.
            req_state.num_computed_tokens = num_computed_tokens

            if not is_last_rank:
                assert req_data.new_token_ids
                # Non-async scheduling with PP: The scheduler sends
                # sampled token ids back because there's no direct communication
                # between the first-stage worker and the last-stage worker.
                new_token_ids = req_data.new_token_ids[i]
                # Add the sampled token(s) from the previous step (if any).
                # This doesn't include "unverified" tokens like spec tokens.
                # NOTE(RBLN): new_token_ids is extended backward by num_spec (see
                # the scheduler's multi-accept propagation), so the NEW-token count
                # is the committed delta from base, not len(new_token_ids);
                # new_token_ids[-num_new:] still takes the newest (payload ends at
                # committed_tip).
                base_out = num_base_tokens(
                    scheduler_output.num_scheduled_tokens,
                    scheduled_spec_tokens,
                    req_id,
                )
                num_new_tokens = num_computed_tokens + base_out - req_state.num_tokens
                if num_new_tokens == 1:
                    # Avoid slicing list in most common case.
                    req_state.output_token_ids.append(new_token_ids[-1])
                elif num_new_tokens > 0:
                    req_state.output_token_ids.extend(new_token_ids[-num_new_tokens:])
                if self.replays_accepted_drafts:
                    num_accepted_tokens = max(num_new_tokens, 1)
                    self.num_accepted_tokens_by_req[req_id] = num_accepted_tokens
                    if req_index is not None:
                        self.input_batch.num_accepted_tokens_cpu[req_index] = (
                            num_accepted_tokens
                        )
            elif num_output_tokens < len(req_state.output_token_ids):
                # Some output tokens were discarded due to a sync-KV-load
                # failure. Align the cached state.
                del req_state.output_token_ids[num_output_tokens:]
                if req_index is not None:
                    end_idx = (
                        self.input_batch.num_prompt_tokens[req_index]
                        + num_output_tokens
                    )
                    self.input_batch.num_tokens_no_spec[req_index] = end_idx

            if self.use_async_spec_decode:
                # NOTE(RBLN): the scheduler counted the drafts of this request's
                # step still in flight as accepted, so a decode request sits that
                # many rejections behind its count; the tokens resolved here say
                # where. A count behind the tail is a prefill chunk's and exact.
                ahead = num_computed_tokens - (req_state.num_tokens - 1)
                assert ahead <= self.num_spec_tokens and (
                    ahead >= 0 or req_id not in scheduled_spec_tokens
                ), (
                    f"{req_id}: the scheduler counts {num_computed_tokens} computed "
                    f"tokens and the runner holds {req_state.num_tokens}; a decode "
                    f"step may be 0 to {self.num_spec_tokens} ahead of the last one."
                )
                if ahead > 0:
                    num_computed_tokens -= ahead
                    req_state.num_computed_tokens = num_computed_tokens

            # Update the block IDs.
            if not resumed_from_preemption:
                if new_block_ids is not None:
                    # Append the new blocks to the existing block IDs.
                    for block_ids, new_ids in zip(req_state.block_ids, new_block_ids):
                        block_ids.extend(new_ids)
            else:
                assert req_index is None
                assert new_block_ids is not None
                # The request is resumed from preemption.
                # Replace the existing block IDs with the new ones.
                req_state.block_ids = new_block_ids
                # It recomputes on the new blocks: no drafts of a past step to replay.
                self.num_accepted_tokens_by_req.pop(req_id, None)
                self.state_pos_by_req.pop(req_id, None)
                self._draft_token_ids_by_req.pop(req_id, None)

            if req_index is None:
                # The request is not in the persistent batch.
                # The request was either preempted and resumed later, or was not
                # scheduled in the previous step and needs to be added again.
                reqs_to_add.append(req_state)
                continue

            # Update the persistent batch.
            self.input_batch.num_computed_tokens_cpu[req_index] = num_computed_tokens
            if new_block_ids is not None:
                self.input_batch.block_table.append_row(new_block_ids, req_index)

            # For the last rank, we don't need to update the token_ids_cpu
            # because the sampled tokens are already cached.
            if not is_last_rank:
                # NOTE(RBLN): bring this rank's cursor (num_tokens_no_spec) up to
                # committed_tip by writing the scheduler-propagated tokens. The
                # payload is extended backward by num_spec to span a prior verify's
                # multi-accept lag, and the write idempotently overwrites
                # mis-speculated slots. See resolve_propagated_token_write.
                base = num_base_tokens(
                    scheduler_output.num_scheduled_tokens,
                    scheduled_spec_tokens,
                    req_id,
                )
                start_token_index = self.input_batch.num_tokens_no_spec[req_index]
                write = resolve_propagated_token_write(
                    start_token_index, num_computed_tokens, base, new_token_ids
                )
                if write is not None:
                    committed_tip, tokens = write
                    if tokens:
                        self.input_batch.token_ids_cpu[
                            req_index, start_token_index:committed_tip
                        ] = tokens
                    self.input_batch.is_token_ids[
                        req_index, start_token_index:committed_tip
                    ] = True
                    self.input_batch.num_tokens_no_spec[req_index] = committed_tip

            # Add spec_token_ids to token_ids_cpu.
            self.input_batch.update_req_spec_token_ids(req_state, scheduled_spec_tokens)

        # Add the new or resumed requests to the persistent batch.
        # The smaller empty indices are filled first.
        for request in reqs_to_add:
            req_index = self._add_request_to_batch(request)
            self.input_batch.update_req_spec_token_ids(request, scheduled_spec_tokens)

        # Condense the batched states if there are gaps left by removed requests
        self.input_batch.condense()
        # Allow attention backend to reorder the batch, potentially
        self._may_reorder_batch(scheduler_output)
        # Refresh batch metadata with any pending updates.
        self.input_batch.refresh_metadata()

    def _add_request_to_batch(self, request: CachedRequestState) -> int:
        """Add `request` to the persistent batch from arrays, not lists.

        A prefill-only step evicts every decode request, so each one is re-added
        once per prefill, and add_request is mostly the conversion of its token
        lists. The prompt comes from an array made on the first add; the output
        tokens from the row stashed at eviction, which holds exactly them since
        an evicted request generates nothing. Logits processors and the batch
        get the lists back.
        """
        prompt = request.prompt_token_ids
        if prompt is not None:
            array = self.prompt_token_arrays.get(request.req_id)
            if array is None:
                array = np.asarray(prompt, dtype=np.int32)
                self.prompt_token_arrays[request.req_id] = array
            request.prompt_token_ids = array
        output_token_ids = request.output_token_ids
        stashed = self._evicted_rows.pop(request.req_id, None)
        if (
            stashed is not None
            and len(stashed) == len(output_token_ids)
            and (len(stashed) == 0 or stashed[-1] == output_token_ids[-1])
        ):
            request.output_token_ids = stashed  # type: ignore[assignment]
        try:
            req_index = self.input_batch.add_request(request)
        finally:
            request.prompt_token_ids = prompt
            request.output_token_ids = output_token_ids
        self.input_batch.req_output_token_ids[req_index] = output_token_ids
        if request.req_id in self.num_accepted_tokens_by_req:
            self.input_batch.num_accepted_tokens_cpu[req_index] = (
                self.num_accepted_tokens_by_req[request.req_id]
            )
        if request.sampling_params:
            added = self.input_batch.batch_update_builder.added
            index, params, _, _ = added[-1]
            added[-1] = (index, params, prompt, output_token_ids)
        return req_index

    def _stash_evicted_row(self, req_id: str) -> None:
        """Keep the output tokens of a row about to leave the persistent batch.

        Taken from the batch's own row, where bookkeeping already wrote them,
        so no list is converted; the re-add checks the length and falls back
        to the request's list if anything moved meanwhile.
        """
        # Under async scheduling without a drafter the list still holds a
        # placeholder that the output repair fills in before the re-add, and a
        # rank that does not sample learns its tokens from the scheduler: the
        # row would be stale. With a drafter the last step is recorded already.
        if (
            self.use_async_scheduling and not self.use_async_spec_decode
        ) or not get_pp_group().is_last_rank:
            return
        req_index = self.input_batch.req_id_to_index.get(req_id)
        req_state = self.requests.get(req_id)
        if req_index is None or req_state is None:
            return
        start = int(self.input_batch.num_prompt_tokens[req_index])
        end = start + len(req_state.output_token_ids)
        self._evicted_rows[req_id] = self.input_batch.token_ids_cpu[
            req_index, start:end
        ].copy()

    def _update_streaming_request(
        self, req_id: str, new_req_data: NewRequestData
    ) -> CachedRequestState:
        """Updates streaming session request from `scheduled_new_reqs`

        Removes the request from InputBatch (if present), updates the cached
        state, and prepares it for re-addition to the batch.
        """
        self.input_batch.remove_request(req_id)
        req_state = self.requests[req_id]
        # The prompt changes here, sometimes in place, so drop its cached array.
        self.prompt_token_arrays.pop(req_id, None)
        # Same id, new prompt and params: the fused-sampling state starts over.
        if isinstance(self.sampler, RBLNSampler):
            self.sampler.forget_requests([req_id])

        req_state.prompt_token_ids = new_req_data.prompt_token_ids
        req_state.mm_features = new_req_data.mm_features
        req_state.prompt_embeds = new_req_data.prompt_embeds
        req_state.sampling_params = new_req_data.sampling_params
        req_state.pooling_params = new_req_data.pooling_params
        req_state.block_ids = new_req_data.block_ids
        req_state.num_computed_tokens = new_req_data.num_computed_tokens
        req_state.num_prompt_tokens = length_from_prompt_token_ids_or_embeds(
            req_state.prompt_token_ids, req_state.prompt_embeds
        )

        # Clear `output_token_ids` as previous output tokens are now part of
        # `prompt_token_ids`.
        req_state.output_token_ids.clear()

        if self.mrope_positions is not None:
            self._init_mrope_positions(req_state)

        return req_state

    def _init_mrope_positions(self, req_state: CachedRequestState) -> None:
        assert req_state.prompt_token_ids is not None, (
            "M-RoPE positions need the prompt's token ids"
        )
        (
            req_state.mrope_positions,
            req_state.mrope_position_delta,
        ) = cast(SupportsMRoPE, self.model).get_mrope_input_positions(
            req_state.prompt_token_ids, req_state.mm_features
        )

    def _get_cumsum_and_arange(
        self,
        num_tokens: np.ndarray,
        cumsum_dtype: np.dtype | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get the cumulative sum and batched arange of the given array.
        # E.g., [2, 5, 3] -> ([2, 7, 10], [0, 1, 0, 1, 2, 3, 4, 0, 1, 2])
        # Equivalent to but faster than:
        # np.concatenate([np.arange(n) for n in num_tokens])
        """
        # Step 1. [2, 5, 3] -> [2, 7, 10]
        cu_num_tokens = np.cumsum(num_tokens, dtype=cumsum_dtype)
        total_num_tokens = cu_num_tokens[-1]
        # Step 2. [2, 7, 10] -> [0, 0, 2, 2, 2, 2, 2, 7, 7, 7]
        cumsums_offsets = np.repeat(cu_num_tokens - num_tokens, num_tokens)
        # Step 3. [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        arange = self.arange_np[:total_num_tokens] - cumsums_offsets

        return cu_num_tokens, arange

    def _prepare_inputs(
        self,
        scheduler_output: RBLNSchedulerOutput,
        num_scheduled_tokens: np.ndarray,
    ) -> tuple[torch.Tensor, SpecDecodeMetadata | None, np.ndarray, int]:
        assert scheduler_output.total_num_scheduled_tokens > 0
        assert (num_reqs := self.input_batch.num_reqs) > 0
        logical_num_tokens = num_scheduled_tokens

        # NOTE(RBLN): A decode query is one contiguous KV window, so a step that
        # stages the fixed num_spec_tokens + 1 query puts the slack behind the
        # scheduled tokens. Only a window that would otherwise run past
        # max_model_len shifts, by the overshoot, onto computed positions.
        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        window_fixed = not self.is_prefill and (
            self.uses_fixed_decode_window or use_spec_decode
        )
        if window_fixed:
            query_lengths = np.full(num_reqs, self.num_spec_tokens + 1, dtype=np.int32)
            slack = query_lengths - logical_num_tokens

            assert np.all(slack >= 0), (
                f"query_lengths={query_lengths}, "
                f"logical_num_tokens={logical_num_tokens}"
            )
            num_computed = self.input_batch.num_computed_tokens_cpu[:num_reqs]
            front_pad = np.maximum(
                0, num_computed + query_lengths - self.max_model_len
            ).astype(np.int32)
            if self.replays_accepted_drafts and front_pad.any():
                raise NotImplementedError(
                    "RBLN speculative decoding with recurrent-state replay does not "
                    "support shifting the fixed decode window at max_model_len. "
                    f"num_speculative_tokens={self.num_spec_tokens}, "
                    f"max_model_len={self.max_model_len}, "
                    f"front_pad={front_pad.tolist()}."
                )
            back_pad = slack - front_pad
        else:
            query_lengths = logical_num_tokens
            front_pad = np.zeros_like(logical_num_tokens)
            back_pad = np.zeros_like(logical_num_tokens)

        total_query_tokens = int(query_lengths.sum())

        # Get request indices.
        # E.g., [2, 5, 3] -> [0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
        req_indices = np.repeat(self.arange_np[:num_reqs], query_lengths)

        # cu_num_tokens: [2, 5, 3] -> [2, 7, 10]
        # arange: [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        cu_num_tokens, arange = self._get_cumsum_and_arange(query_lengths)

        # Get positions.
        positions_np = self.positions.numpy()[:total_query_tokens]
        np.add(
            self.input_batch.num_computed_tokens_cpu[req_indices]
            - front_pad[req_indices],
            arange,
            out=positions_np,
        )
        if self.mrope_positions is not None:
            self._fill_mrope_positions(num_reqs, positions_np, cu_num_tokens)

        # Get token indices.
        # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
        # -> [0, 1, M, M + 1, M + 2, M + 3, M + 4, 2 * M, 2 * M + 1, 2 * M + 2]
        # where M is the max_model_len.
        lookup_positions = positions_np
        if window_fixed:
            logical_end = (
                self.input_batch.num_computed_tokens_cpu[:num_reqs]
                + logical_num_tokens
                - 1
            )
            lookup_positions = np.minimum(positions_np, logical_end[req_indices])
        token_indices = (
            lookup_positions + req_indices * self.input_batch.token_ids_cpu.shape[1]
        )
        token_indices_tensor = torch.from_numpy(token_indices)

        # NOTE(woosuk): We use torch.index_select instead of np.take here
        # because torch.index_select is much faster than np.take for large
        # tensors.
        torch.index_select(
            self.input_batch.token_ids_cpu_tensor.flatten(),
            0,
            token_indices_tensor,
            out=self.input_ids[:total_query_tokens],
        )

        self.decode_back_pad_np[:num_reqs] = back_pad
        self.decode_back_pad_np[num_reqs:] = 0

        # Prepare the attention metadata.
        self.query_start_loc_np[0] = 0
        self.query_start_loc_np[1 : num_reqs + 1] = cu_num_tokens
        self.query_start_loc_np[num_reqs + 1 :].fill(cu_num_tokens[-1])

        self.seq_lens_np[:num_reqs] = (
            self.input_batch.num_computed_tokens_cpu[:num_reqs] + logical_num_tokens
        )
        self.seq_lens_np[num_reqs:].fill(0)

        if self.replays_accepted_drafts:
            for i, req_id in enumerate(self.input_batch.req_ids):
                self.state_load_pos_np[i] = self.state_pos_by_req.get(
                    req_id, self.input_batch.num_computed_tokens_cpu[i] - 1
                )
                # TODO(RBLN, #1370): handle output rollback when tracking state
                # positions. This advances before forward and is not restored if
                # the step is discarded. RBLN NIXL currently rejects Mamba
                # groups, blocking this load-failure path.
                self.state_pos_by_req[req_id] = int(self.seq_lens_np[i]) - 1

        num_tokens = [self.requests[r].num_tokens for r in self.input_batch.req_ids]
        num_tokens_np = np.array(num_tokens, dtype=np.int32)

        # Record which requests should not be sampled,
        # so that we could clear the sampled tokens before returningj
        discard_request_mask_np = self.discard_request_mask.numpy()
        discard_request_mask_np[:num_reqs] = self.seq_lens_np[:num_reqs] < num_tokens_np

        if not use_spec_decode:
            # NOTE(woosuk): Due to chunked prefills, the batch may contain
            # partial requests. While we should not sample any token
            # from these partial requests, we do so for simplicity.
            # We will ignore the sampled tokens from the partial requests.
            # TODO: Support prompt logprobs.
            logits_indices = self.query_start_loc[1 : num_reqs + 1] - 1
            if window_fixed:
                logits_indices = logits_indices - self.decode_back_pad[:num_reqs]
            spec_decode_metadata = None
        else:
            # Get the number of draft tokens for each request.
            # Iterate over the dictionary rather than all requests since not all
            # requests have draft tokens.
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
            # For chunked prefills, use -1 as mask rather than 0, as guided
            # decoding may rollback speculative tokens.
            num_decode_draft_tokens = np.full(num_reqs, -1, dtype=np.int32)
            for (
                req_id,
                draft_token_ids,
            ) in scheduler_output.scheduled_spec_decode_tokens.items():
                req_idx = self.input_batch.req_id_to_index[req_id]
                num_draft_tokens[req_idx] = len(draft_token_ids)
                if (
                    self.input_batch.num_computed_tokens_cpu[req_idx]
                    >= self.input_batch.num_prompt_tokens[req_idx]
                ):
                    num_decode_draft_tokens[req_idx] = len(draft_token_ids)
            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens,
                cu_num_tokens - back_pad if window_fixed else cu_num_tokens,
            )
            logits_indices = spec_decode_metadata.logits_indices

        # TODO(RBLN): Hot-Swap lora model

        return (
            logits_indices,
            spec_decode_metadata,
            query_lengths,
            total_query_tokens,
        )

    def _fill_mrope_positions(
        self, num_reqs: int, positions_np: np.ndarray, cu_num_tokens: np.ndarray
    ) -> None:
        """The M-RoPE positions of this step's tokens: the request's precomputed
        ones inside its prompt, the text position + the request's delta after."""
        assert self.mrope_positions is not None
        mrope_np = self.mrope_positions.numpy()
        start = 0
        for i, req_id in enumerate(self.input_batch.req_ids[:num_reqs]):
            req = self.requests[req_id]
            assert req.mrope_positions is not None
            assert req.mrope_position_delta is not None
            end = int(cu_num_tokens[i])
            text = positions_np[start:end]
            in_prompt = text < req.mrope_positions.shape[1]
            mrope_np[:, start:end] = text + req.mrope_position_delta
            mrope_np[:, start:end][:, in_prompt] = req.mrope_positions[
                :, text[in_prompt]
            ].numpy()
            start = end

    def _build_attention_metadata(
        self,
        num_tokens: int,
        num_reqs: int,
        max_query_len: int,
        num_reqs_padded: int,
        logits_indices: torch.Tensor | None = None,
        back_pad: torch.Tensor | None = None,
        mm_prefix_row_ends: torch.Tensor | None = None,
        defer_staging: bool = False,
    ) -> tuple[PerLayerAttnMetadata, CommonAttentionMetadata | None]:
        """
        :return: tuple[attn_metadata, spec_decode_common_attn_metadata]

        Unlike upstream's runner this takes no padded token count: the metadata
        handed to the drafter is built from the unpadded counts here, where
        upstream builds it padded and unpads it again on the way out. The padded
        request count is still needed -- the decode branch of the builder pads
        the batch to it.
        """
        if len(kv_cache_groups := self.kv_cache_config.kv_cache_groups) == 0:
            return {}, None

        attn_metadata: PerLayerAttnMetadata = {}

        def _get_block_table(kv_cache_gid: int):
            blk_table = self.input_batch.block_table[kv_cache_gid]
            blk_table_tensor = blk_table.get_cpu_tensor()[:num_reqs]

            return blk_table_tensor

        cm_base = CommonAttentionMetadata(
            query_start_loc=self.query_start_loc[: num_reqs + 1],
            query_start_loc_cpu=self.query_start_loc[: num_reqs + 1],
            seq_lens=self.seq_lens[:num_reqs],
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=max_query_len,
            max_seq_len=self.seq_lens[:num_reqs].max().item(),
            block_table_tensor=_get_block_table(0),
            slot_mapping=torch.tensor(0),  # dummy
            causal=True,
        )

        if logits_indices is not None and self.cache_config.kv_sharing_fast_prefill:
            cm_base.num_logits_indices = logits_indices.size(0)
            cm_base.logits_indices_padded = self._prepare_kv_sharing_fast_prefill(
                logits_indices
            )

        num_accepted = state_load_pos = None
        if self.replays_accepted_drafts and not self.is_prefill:
            num_accepted = torch.from_numpy(
                np.maximum(self.input_batch.num_accepted_tokens_cpu[:num_reqs] - 1, 0)
            ).to(torch.int32)
            state_load_pos = self.state_load_pos[:num_reqs]

        # Prepare the attention metadata for each KV cache group and make layers
        # in the same group share the same metadata.
        spec_decode_common_attn_metadata = None
        for kv_cache_gid, _ in enumerate(kv_cache_groups):
            cm = copy(cm_base)  # shallow copy

            if kv_cache_gid > 0:
                cm.block_table_tensor = _get_block_table(kv_cache_gid)
            # _group_shared_staging gives every group one buffer for the slots
            # derived from positions, query_start_loc and seq_lens, so a
            # per-group value would silently reach every group as the last
            # group's: only the block table may differ.
            assert cm.query_start_loc is cm_base.query_start_loc
            assert cm.seq_lens is cm_base.seq_lens
            assert cm.num_reqs == cm_base.num_reqs

            # NOTE(RBLN): gate on the drafter, not speculative_config (which every
            # rank has): only the last PP rank drafts, and no other rank consumes
            # this.
            if self.drafter is not None and spec_decode_common_attn_metadata is None:
                if isinstance(self.drafter, DRAFT_MODEL_PROPOSERS):
                    if self.drafter.kv_cache_gid == kv_cache_gid:
                        spec_decode_common_attn_metadata = cm
                else:
                    spec_decode_common_attn_metadata = cm

            for attn_gid in range(len(self.attn_groups[kv_cache_gid])):
                attn_group = self.attn_groups[kv_cache_gid][attn_gid]
                builder = attn_group.get_metadata_builder(0)
                assert isinstance(
                    builder,
                    (
                        RBLNFlashAttentionMetadataBuilder,
                        RBLNGDNAttentionMetadataBuilder,
                    ),
                )

                attn_metadata_i = builder.build(
                    common_attn_metadata=cm,
                    positions=self.positions,
                    is_prefill=self.is_prefill,
                    batch_pad=num_reqs_padded,
                    back_pad=back_pad,
                    is_prompt_sorted=self.sort_batch_by_length,
                    num_accepted=num_accepted,
                    state_load_pos=state_load_pos,
                    mm_prefix_row_ends=mm_prefix_row_ends,
                    group_shared=self._group_shared_staging,
                    defer_staging=defer_staging,
                )

                self.bind_kv_cache_to_metadata(attn_metadata_i)
                for layer_name in attn_group.layer_names:
                    attn_metadata[layer_name] = attn_metadata_i

        return attn_metadata, spec_decode_common_attn_metadata

    def _calc_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_sample_end: np.ndarray,
    ) -> SpecDecodeMetadata:
        # Inputs:
        # cu_sample_end:            [  4, 104, 107, 207, 209]
        # num_draft_tokens:         [  3,   0,   2,   0,   1]
        # Outputs:
        # cu_num_draft_tokens:      [  3,   3,   5,   5,   6]
        # logits_indices:           [  0,   1,   2,   3, 103, 104, 105, 106,
        #                            206, 207, 208]
        # target_logits_indices:    [  0,   1,   2,   5,   6,   9]
        # bonus_logits_indices:     [  3,   4,   7,   8,  10]

        # Compute the logits indices.
        # [4, 1, 3, 1, 2]
        num_sampled_tokens = num_draft_tokens + 1

        # Step 1. cu_num_sampled_tokens: [4, 5, 8, 9, 11]
        # arange: [0, 1, 2, 3, 0, 0, 1, 2, 0, 0, 1]
        cu_num_sampled_tokens, arange = self._get_cumsum_and_arange(
            num_sampled_tokens, cumsum_dtype=np.int32
        )
        # Step 2. [0, 0, 0, 0, 103, 104, 104, 104, 206, 207, 207]
        logits_indices = np.repeat(
            cu_sample_end - num_sampled_tokens, num_sampled_tokens
        )
        # Step 3. [0, 1, 2, 3, 103, 104, 105, 106, 206, 207, 208]
        logits_indices += arange

        # Compute the bonus logits indices.
        bonus_logits_indices = cu_num_sampled_tokens - 1

        # Compute the draft logits indices.
        # cu_num_draft_tokens: [3, 3, 5, 5, 6]
        # arange: [0, 1, 2, 0, 1, 0]
        cu_num_draft_tokens, arange = self._get_cumsum_and_arange(
            num_draft_tokens, cumsum_dtype=np.int32
        )
        # [0, 0, 0, 5, 5, 9]
        target_logits_indices = np.repeat(
            cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens
        )
        # [0, 1, 2, 5, 6, 9]
        target_logits_indices += arange

        # Make tensors.
        cu_num_draft_tokens = torch.from_numpy(cu_num_draft_tokens)
        cu_num_sampled_tokens = torch.from_numpy(cu_num_sampled_tokens)
        logits_indices = torch.from_numpy(logits_indices)
        target_logits_indices = torch.from_numpy(target_logits_indices)
        bonus_logits_indices = torch.from_numpy(bonus_logits_indices)

        # Compute the draft token ids.
        # draft_token_indices:      [  1,   2,   3, 105, 106, 208]
        # Host tensor; the rejection sampler copies it into its graph inputs.
        draft_token_ids = self.input_ids[logits_indices]
        draft_token_ids = draft_token_ids[target_logits_indices + 1]

        return SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens.tolist(),
            cu_num_draft_tokens=cu_num_draft_tokens,
            cu_num_sampled_tokens=cu_num_sampled_tokens,
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            logits_indices=logits_indices,
        )

    def _prepare_kv_sharing_fast_prefill(
        self,
        logits_indices: torch.Tensor,
    ) -> torch.Tensor:
        assert self.kv_sharing_fast_prefill_logits_indices is not None
        num_logits = logits_indices.shape[0]
        assert num_logits > 0
        self.kv_sharing_fast_prefill_logits_indices[:num_logits].copy_(logits_indices)
        # There might have leftover indices in logits_indices[num_logits:]
        # from previous iterations, whose values may be greater than the
        # batch size in the current iteration. To ensure indices are always
        # valid, we fill the padded indices with the last index.
        self.kv_sharing_fast_prefill_logits_indices[num_logits:].fill_(
            logits_indices[-1].item()
        )
        return self.kv_sharing_fast_prefill_logits_indices[:num_logits]

    def get_model(self) -> torch.nn.Module:
        if not hasattr(self, "model"):
            raise ValueError("Cannot get model before model has been initialized")
        return self.model

    def get_supported_generation_tasks(self) -> list[GenerationTask]:
        model = self.get_model()
        supported_tasks = list[GenerationTask]()

        if is_text_generation_model(model):
            supported_tasks.append("generate")

        if supports_transcription(model):
            if model.supports_transcription_only:
                return ["transcription"]

            supported_tasks.append("transcription")

        if supports_realtime(model):
            supported_tasks.append("realtime")

        return supported_tasks

    def get_supported_pooling_tasks(self) -> list[PoolingTask]:
        model = self.get_model()
        if not is_pooling_model(model):
            return []

        supported_tasks = list(model.pooler.get_supported_tasks())

        if "score" in supported_tasks:
            num_labels = getattr(self.model_config.hf_config, "num_labels", 0)
            if num_labels != 1:
                supported_tasks.remove("score")
                logger.debug_once("Score API is only enabled for num_labels == 1.")

        return supported_tasks

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks = list[SupportedTask]()

        if self.model_config.runner_type == "generate":
            tasks.extend(self.get_supported_generation_tasks())
        if self.model_config.runner_type == "pooling":
            tasks.extend(self.get_supported_pooling_tasks())

        return tuple(tasks)

    def _pool(
        self,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
        num_scheduled_tokens_np: np.ndarray,
        kv_connector_output: KVConnectorOutput | None = None,
    ) -> ModelRunnerOutput:
        num_reqs = self.input_batch.num_reqs
        assert num_reqs == len(self.input_batch.pooling_params), (
            "Either all or none of the requests in a batch must be pooling request"
        )

        hidden_states = hidden_states[:num_scheduled_tokens]
        seq_lens_cpu = self.seq_lens[:num_reqs]

        pooling_metadata = self.input_batch.get_pooling_metadata()
        pooling_metadata.build_pooling_cursor(
            num_scheduled_tokens_np, seq_lens_cpu, device=hidden_states.device
        )

        model = cast(VllmModelForPooling, self.model)
        raw_pooler_output: PoolerOutput = model.pooler(
            hidden_states=hidden_states, pooling_metadata=pooling_metadata
        )

        finished_mask = [
            seq_len == prompt_len
            for seq_len, prompt_len in zip(seq_lens_cpu, pooling_metadata.prompt_lens)
        ]

        model_runner_output = ModelRunnerOutput(
            req_ids=self.input_batch.req_ids.copy(),
            req_id_to_index=self.input_batch.req_id_to_index.copy(),
            kv_connector_output=kv_connector_output,
        )

        if raw_pooler_output is None or not any(finished_mask):
            model_runner_output.pooler_output = [None] * num_reqs
            return model_runner_output

        model_runner_output.pooler_output = _copy_pooler_output(
            raw_pooler_output=raw_pooler_output,
            finished_mask=finished_mask,
        )

        return model_runner_output

    def _preprocess(
        self,
        scheduler_output: RBLNSchedulerOutput,
        num_reqs: int,
        num_reqs_padded: int,
        num_input_tokens: int,
        logits_indices: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> tuple[
        StagedModelInputs,
        dict[str, Any],
        InputLayout,
        ECConnectorOutput | None,
    ]:
        """Prepare CPU inputs and model kwargs before staging graph inputs."""
        # For text-only models
        input_ids = self.input_ids[:num_input_tokens].view(num_reqs, -1)
        positions = self.positions[:num_input_tokens].view(num_reqs, -1)
        if self.mrope_positions is not None:
            positions = self.mrope_positions[:, :num_input_tokens].view(3, num_reqs, -1)
        inputs_embeds = None

        if get_pp_group().is_first_rank:
            intermediate_tensors = None
        else:
            assert intermediate_tensors is not None

        is_prefill = self.is_prefill
        query_len_padded = (
            self._padded_prefill_len(input_ids.shape[1])
            if is_prefill
            else input_ids.shape[1]
        )
        layout = InputLayout(
            num_reqs=num_reqs,
            num_reqs_padded=num_reqs_padded,
            query_len=input_ids.shape[1],
            query_len_padded=query_len_padded,
        )
        model_inputs = StagedModelInputs(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            token_indices=logits_indices
            if is_prefill and self.use_wrapped_compute_logits
            else None,
        )

        model_kwargs = {
            **self._init_model_kwargs(),
        }

        ec_connector_output = None
        # The EC connector's loads feed the gather, so they run on the same
        # prefill steps instead of on every step.
        if self.supports_mm_inputs and is_prefill and get_pp_group().is_first_rank:
            with self.maybe_get_ec_connector_output(
                scheduler_output, encoder_cache=self.encoder_cache
            ) as ec_connector_output:
                self._execute_mm_encoder(scheduler_output)
                mm_rows, mm_mask = self._gather_mm_embeddings(
                    scheduler_output, num_input_tokens
                )
            model_kwargs["mm_embeds"] = mm_rows
            model_kwargs["mm_mask"] = mm_mask.view(num_reqs, -1, 1)

        return (
            model_inputs,
            model_kwargs,
            layout,
            ec_connector_output,
        )

    def _padded_prefill_len(self, num_tokens: int) -> int:
        """The prefill chunk length a step of `num_tokens` runs at. The staged
        rows and the mm prefix row ends must agree on it."""
        return min(c for c in self.prefill_chunk_sizes if c >= num_tokens)

    def _resolve_mm_support(self) -> bool:
        """Whether this runner feeds image embeddings to the loaded model.

        A multimodal model that does not merge them inside its graph would get
        the staged `mm_embeds` / `mm_mask` through `**kwargs` and ignore them:
        the encoder would run for nothing and the request would be answered as
        text. Refuse that instead of serving it wrong."""
        if not self.model_config.supports_multimodal_inputs:
            return False
        if not supports_rbln_multimodal(self.model):
            raise ValueError(
                f"{type(self.model).__name__} takes multimodal inputs, but the RBLN "
                "vLLM path serves them only for models that merge image embeddings "
                "inside the compiled graph (SupportsRBLNMultiModal). Serve it "
                "text-only with --limit-mm-per-prompt (every modality 0), or use "
                "the optimum path."
            )
        if self.model_config.is_mm_prefix_lm:
            # A prefill chunk never splits a range, so every cap the scheduler
            # puts on a chunk has to hold the longest range.
            if not supports_rbln_mm_prefix(self.model):
                raise ValueError(
                    f"{type(self.model).__name__} attends both ways inside its "
                    "multimodal ranges (is_mm_prefix_lm), which the RBLN vLLM path "
                    "serves only for models naming their longest range "
                    "(SupportsRBLNMmPrefix). Without it the ranges would run "
                    "causally."
                )
            longest = self.model.max_mm_prefix_range_len(self.vllm_config)
            for flag in ("long_prefill_token_threshold", "max_num_scheduled_tokens"):
                cap = getattr(self.scheduler_config, flag)
                if cap and cap < longest:
                    raise ValueError(
                        f"{flag}={cap} would split a multimodal range of up to "
                        f"{longest} tokens. Raise it to at least {longest}, or "
                        "lower the largest encoder budget with "
                        "--rbln-encoder-token-budgets."
                    )
            chunks = self.rbln_config.prefill_chunk_size
            assert chunks is not None  # resolved at start-up
            if max(chunks) < longest:
                # The example keeps a chunk dividing --block-size, so the default
                # sub-block prefix caching still has one to take.
                block_size = self.cache_config.block_size
                fit = block_size
                while fit % 2 == 0 and fit // 2 >= longest:
                    fit //= 2
                fit = max(fit, longest)
                small = min(chunks)
                # REBEL CR13 stores a chunk longer than a block across blocks.
                cr13 = current_platform.is_cr13()
                within = f", which is at most --block-size ({block_size})"
                within = "" if cr13 else within
                example = (
                    f"--max-num-batched-tokens {fit} "
                    f"--rbln-prefill-chunk-size {small} {fit}"
                    + (f" --block-size {fit}" if fit > block_size and not cr13 else "")
                )
                if block_size % small == 0:
                    tight = -(-longest // 128) * 128
                    example += (
                        f", or --max-num-batched-tokens {tight} "
                        f"--rbln-prefill-chunk-size {small} {tight}"
                    )
                raise ValueError(
                    f"--rbln-prefill-chunk-size {chunks} cannot hold a multimodal "
                    f"range of {longest} tokens, the largest encoder budget "
                    "compiled. The prefill chunk sizes need:\n"
                    f"  1. each at most --max-num-batched-tokens{within};\n"
                    f"  2. the longest at least {longest}, since an image or video "
                    "frame runs in one chunk;\n"
                    f"  3. for sub-block prefix caching, one that divides "
                    f"--block-size ({block_size}).\n"
                    f"For example {example}. Or drop the budgets above the longest "
                    "chunk from --rbln-encoder-token-budgets."
                )
            # TODO(RBLN): the drafter's builders get no row ends, so its sliding
            # layers would run the ranges causally. A Gemma4 MTP assistant only
            # queries the target's last position, which no range runs past.
            spec = self.speculative_config
            if spec is not None and not spec.use_gemma4_mtp():
                raise ValueError(
                    "Speculative decoding is not supported with multimodal inputs of "
                    "an mm prefix LM on RBLN yet."
                )
        return True

    def _execute_mm_encoder(self, scheduler_output: RBLNSchedulerOutput) -> None:
        """Encode this step's scheduled multimodal items on the host into
        ``self.encoder_cache``."""
        mm_hashes: list[str] = []
        mm_kwargs: list[tuple[str, MultiModalKwargsItem]] = []
        for (
            req_id,
            encoder_input_ids,
        ) in scheduler_output.scheduled_encoder_inputs.items():
            req_state = self.requests[req_id]
            for mm_input_id in encoder_input_ids:
                mm_feature = req_state.mm_features[mm_input_id]
                if mm_feature.data is None:
                    continue
                mm_hashes.append(mm_feature.identifier)
                mm_kwargs.append((mm_feature.modality, mm_feature.data))
        if not mm_kwargs:
            return

        model = cast(SupportsMultiModal, self.model)
        encoder_outputs: list[torch.Tensor] = []

        for _modality, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
            mm_kwargs, device="cpu"
        ):
            outputs = model.embed_multimodal(**mm_kwargs_batch)
            sanity_check_mm_encoder_outputs(outputs, expected_num_items=num_items)
            encoder_outputs.extend(outputs)

        for mm_hash, output in zip(mm_hashes, encoder_outputs):
            self.encoder_cache[mm_hash] = output
            self.maybe_save_ec_to_connector(self.encoder_cache, mm_hash)

    def _gather_mm_embeddings(
        self,
        scheduler_output: RBLNSchedulerOutput,
        num_tokens: int,
        shift_computed_tokens: int = 0,
    ) -> tuple[list[tuple[int, int, torch.Tensor]], torch.Tensor]:
        mm_rows: list[tuple[int, int, torch.Tensor]] = []
        is_mm = torch.zeros(num_tokens, dtype=torch.bool)

        req_start_idx = 0
        for req_index, req_id in enumerate(self.input_batch.req_ids):
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            req_state = self.requests[req_id]
            num_computed_tokens = req_state.num_computed_tokens + shift_computed_tokens

            for mm_feature in req_state.mm_features:
                pos_info = mm_feature.mm_position
                start_pos = pos_info.offset
                num_encoder_tokens = pos_info.length

                if start_pos >= num_computed_tokens + num_scheduled_tokens:
                    break
                if start_pos + num_encoder_tokens <= num_computed_tokens:
                    continue

                # [start_idx, end_idx) of the placeholder that this step covers.
                start_idx = max(num_computed_tokens - start_pos, 0)
                end_idx = min(
                    num_computed_tokens - start_pos + num_scheduled_tokens,
                    num_encoder_tokens,
                )
                embeds_start, embeds_end = pos_info.get_embeds_indices_in_range(
                    start_idx, end_idx
                )
                if embeds_start == embeds_end:
                    continue

                encoder_output = self.encoder_cache.get(mm_feature.identifier)
                assert encoder_output is not None, (
                    f"Encoder cache miss for {mm_feature.identifier}."
                )

                first_token = start_pos - num_computed_tokens + start_idx
                dst_start = req_start_idx + first_token
                dst = slice(dst_start, dst_start + end_idx - start_idx)
                embeds = encoder_output[embeds_start:embeds_end].to(self.dtype)
                if pos_info.is_embed is None:
                    assert embeds.shape[0] == end_idx - start_idx
                    is_mm[dst] = True
                    mm_rows.append((req_index, first_token, embeds))
                    continue

                rows = pos_info.is_embed[start_idx:end_idx]
                is_mm[dst] |= rows
                edges = torch.nn.functional.pad(rows.to(torch.int8), (1, 1)).diff()
                run_starts = (edges == 1).nonzero().flatten().tolist()
                run_ends = (edges == -1).nonzero().flatten().tolist()
                taken = 0
                for run_start, run_end in zip(run_starts, run_ends):
                    run_rows = embeds[taken : taken + run_end - run_start]
                    mm_rows.append((req_index, first_token + run_start, run_rows))
                    taken += run_end - run_start
                assert taken == embeds.shape[0]

            req_start_idx += num_scheduled_tokens

        return mm_rows, is_mm.to(self.dtype).unsqueeze(-1)

    def _warmup_mm_encoder(self) -> None:
        """Materialize every encoder bucket before serving and sizing KV caches."""
        if not (self.supports_mm_inputs and get_pp_group().is_first_rank):
            return
        if self.is_ec_consumer_only:
            return
        mm_config = self.model_config.multimodal_config
        assert mm_config is not None
        if all(mm_config.get_limit_per_prompt(m) <= 0 for m in ("image", "video")):
            return
        with torch.inference_mode():
            cast(SupportsRBLNMultiModal, self.model).warmup_mm_encoder()

    def _sample(
        self,
        logits: torch.Tensor,
        spec_decode_metadata: SpecDecodeMetadata | None,
    ) -> SamplerOutput:
        if self.is_intermediate_chunked_prefill:
            # NOTE(RBLN): During intermediate chunked prefill, skip sampling and return
            # empty tensor with expected shape for performance. The output is discarded
            # anyway through discard_request_mask.
            return SamplerOutput(
                sampled_token_ids=torch.full(
                    (1, 1), -1, dtype=torch.int32, device=logits.device
                ),
                logprobs_tensors=None,
            )

        # Sample the next token and get logprobs if needed.
        sampling_metadata = self.input_batch.sampling_metadata
        num_reqs = self.input_batch.num_reqs
        if spec_decode_metadata is None:
            bucket = logits.shape[0]
            extra = (
                {"input_batch": self.input_batch}
                if isinstance(self.sampler, RBLNSampler)
                else {}
            )
            out = self.sampler(
                logits=logits,
                sampling_metadata=_pad_sampling_metadata(sampling_metadata, bucket),
                **extra,
            )
        else:
            if self.rbln_config.use_custom_sampler:
                bucket = self.bucketing_manager.max_batch_size
                spec_decode_metadata = _pad_spec_decode_metadata(
                    spec_decode_metadata, bucket
                )
                sampling_metadata = _pad_sampling_metadata(sampling_metadata, bucket)
            out = self.rejection_sampler(
                spec_decode_metadata,
                None,  # draft_probs
                logits,
                sampling_metadata,
                input_batch=self.input_batch,
            )

        return _depad_sampler_output(out, num_reqs)

    def _resolve_async_spec_step(self) -> None:
        """Finish the last step under async scheduling with a drafter.

        Its output reads the tokens once, on whichever thread asks first. Here,
        on the runner thread and before the next step changes anything the
        drafter reads, the drafter runs for that step, then the tokens are
        recorded, as in a sync step.
        """
        previous = self._prev_async_output
        if previous is None:
            return
        # Nothing touches the batch between sample_tokens() and here.
        assert self.input_batch.req_ids == previous.req_ids
        sampled_token_ids, _ = previous.resolve()
        if self._pending_draft is not None:
            state, input_fits_in_drafter = self._pending_draft
            self._pending_draft = None
            if input_fits_in_drafter:
                with record_function_or_nullcontext("rbln_model_runner: draft"):
                    drafted = self.propose_draft_token_ids(
                        state.scheduler_output,
                        previous.get_sampled_token_ids_cpu(),
                        self.input_batch.sampling_metadata,
                        state.hidden_states,
                        state.sample_hidden_states,
                        state.spec_decode_metadata,
                        state.spec_decode_common_attn_metadata,
                        state.combined_hidden_states,
                    )
                assert isinstance(drafted, torch.Tensor)
                draft_token_ids = drafted.tolist()
            else:
                draft_token_ids = [[0] * self.num_spec_tokens for _ in previous.req_ids]
            self._draft_token_ids_by_req.update(
                zip(previous.req_ids, draft_token_ids, strict=True)
            )
        self._record_sampled_token_ids(sampled_token_ids)
        self._prev_async_output = None

    def _repair_staged_input_ids(
        self,
        staged_model_inputs: StagedModelInputs | None = None,
        req_ids: list[str] | None = None,
    ) -> None:
        """Apply the previous output snapshot to CPU history and staged inputs.

        Consume on the runner thread so output handling never mutates request
        state. A request can leave the batch before its token finishes copying.
        """
        previous = self._prev_async_output
        if previous is None:
            return

        host = previous.get_sampled_token_ids_cpu()
        tokens = host.tolist()
        input_batch = self.input_batch
        prev_rows, cur_rows = [], []
        for prev_row, req_id in enumerate(previous.req_ids):
            start = previous.placeholder_pos.get(req_id)
            if start is None:
                continue
            req_state = self.requests.get(req_id)
            if req_state is None:
                continue
            sampled_ids = tokens[prev_row]
            output_offset = start - req_state.num_prompt_tokens
            if not (
                0 <= output_offset <= len(req_state.output_token_ids) - len(sampled_ids)
            ):
                continue
            req_state.output_token_ids[
                output_offset : output_offset + len(sampled_ids)
            ] = sampled_ids
            req_index = input_batch.req_id_to_index.get(req_id)
            if req_index is None:
                continue
            input_batch.token_ids_cpu[req_index, start : start + len(sampled_ids)] = (
                sampled_ids
            )
            if staged_model_inputs is not None and not self.is_prefill:
                assert req_ids is not None
                assert req_ids[req_index] == req_id
                prev_rows.append(prev_row)
                cur_rows.append(req_index)

        if cur_rows:
            assert staged_model_inputs is not None and req_ids is not None
            input_ids = staged_model_inputs.input_ids
            if cur_rows == list(range(len(req_ids))) and prev_rows == cur_rows:
                input_ids[: len(cur_rows), 0].copy_(host[: len(cur_rows), 0])
            else:
                input_ids[cur_rows, 0] = host[prev_rows, 0].to(input_ids.dtype)

        # The runner owns this reference even on ranks without get_output().
        # Release only after D2H completes; the output thread keeps its own ref.
        self._prev_async_output = None

    def _record_sampled_token_ids(
        self, sampled_token_ids: list[list[int]], placeholders: bool = False
    ) -> None:
        """Append each batch row's sampled tokens to its request.

        With ``placeholders`` the rows hold a -1 for a token still on the device,
        and where it landed is kept for the repair.
        """
        if self.replays_accepted_drafts and not placeholders:
            for i, (req_id, ids) in enumerate(
                zip(self.input_batch.req_ids, sampled_token_ids)
            ):
                num_accepted_tokens = max(len(ids), 1)
                self.input_batch.num_accepted_tokens_cpu[i] = num_accepted_tokens
                self.num_accepted_tokens_by_req[req_id] = num_accepted_tokens

        # Cache the sampled tokens in the model runner, so that the scheduler
        # doesn't need to send them back.
        # NOTE(woosuk): As an exception, when using PP, the scheduler sends
        # the sampled tokens back, because there's no direct communication
        # between the first-stage worker and the last-stage worker.
        req_ids = self.input_batch.req_ids
        for req_idx, sampled_ids in enumerate(sampled_token_ids):
            if not sampled_ids:
                continue
            num_sampled_ids = len(sampled_ids)

            start_idx = self.input_batch.num_tokens_no_spec[req_idx]
            end_idx = start_idx + num_sampled_ids
            assert end_idx <= self.max_model_len, (
                "Sampled token IDs exceed the max model length. "
                f"Total number of tokens: {end_idx} > max_model_len: "
                f"{self.max_model_len}"
            )

            self.input_batch.token_ids_cpu[req_idx, start_idx:end_idx] = sampled_ids
            if placeholders:
                assert num_sampled_ids == 1
                # Remember where the placeholder landed. num_tokens_no_spec moves on
                # every step, so the position cannot be re-derived later.
                self._placeholder_pos[req_ids[req_idx]] = start_idx
            self.input_batch.is_token_ids[req_idx, start_idx:end_idx] = True
            self.input_batch.num_tokens_no_spec[req_idx] = end_idx

            req_id = req_ids[req_idx]
            req_state = self.requests[req_id]
            req_state.output_token_ids.extend(sampled_ids)

    def _bookkeeping_sync(
        self,
        scheduler_output: RBLNSchedulerOutput,
        sampler_output: SamplerOutput,
        logits: torch.Tensor | None,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: int,
    ) -> tuple[
        dict[str, int],
        LogprobsLists,
        list[list[int]],
        dict[str, LogprobsTensors | None],
        list[str],
        dict[str, int],
        list[int],
    ]:
        """
        :return: tuple[num_nans_in_logits, logprobs_lists, valid_sampled_token_ids,
                    prompt_logprobs_dict, req_ids_output_copy,
                    req_id_to_index_output_copy, invalid_req_indices]
        """
        num_nans_in_logits: dict[str, int] = {}
        if envs.VLLM_COMPUTE_NANS_IN_LOGITS:
            num_nans_in_logits = self._get_nans_in_logits(logits)

        num_reqs = self.input_batch.num_reqs
        discard_sampled_tokens_req_indices = np.nonzero(
            self.discard_request_mask.numpy()[:num_reqs]
        )[0]

        # Copy some objects so they don't get modified after returning.
        req_ids_output_copy = self.input_batch.req_ids.copy()
        req_id_to_index_output_copy = self.input_batch.req_id_to_index.copy()

        num_sampled_tokens = sampler_output.sampled_token_ids.shape[0]
        sampled_token_ids = sampler_output.sampled_token_ids
        logprobs_tensors = sampler_output.logprobs_tensors
        logprobs_lists = None
        invalid_req_indices: list[int] = []
        invalid_req_indices_set: set[int] = set()

        if not self.use_async_scheduling:
            # Get the valid generated tokens.
            max_gen_len = sampled_token_ids.shape[-1]
            if max_gen_len == 1:
                # No spec decode tokens.
                valid_sampled_token_ids: list[list[int]] = sampled_token_ids.tolist()
                # Mask out the sampled tokens that should not be sampled.
                for i in discard_sampled_tokens_req_indices:
                    valid_sampled_token_ids[int(i)].clear()

                if logprobs_tensors is not None:
                    logprobs_lists = logprobs_tensors.tolists()
            else:
                # Includes spec decode tokens.
                valid_sampled_token_ids, logprobs_lists = (
                    RBLNRejectionSampler.parse_output(
                        sampled_token_ids,
                        self.input_batch.vocab_size,
                        discard_sampled_tokens_req_indices,
                        logprobs_tensors=logprobs_tensors,
                    )
                )
            self._record_sampled_token_ids(valid_sampled_token_ids)
        else:
            # The sampled tokens and the logprobs stay on device;
            # AsyncRBLNModelRunnerOutput copies them to the host.
            if logprobs_tensors is not None:
                logger.warning_once(
                    "Requesting logprobs adds host CPU work to every decode "
                    "step, so it runs on the host."
                )
            self._async_logprobs_tensors = logprobs_tensors
            valid_sampled_token_ids = []
            invalid_req_indices = discard_sampled_tokens_req_indices.tolist()
            invalid_req_indices_set = set(invalid_req_indices)
            self._placeholder_pos = {}
            # NOTE(RBLN): with a drafter a step's length is its accepted count, so
            # its tokens are recorded once read, before the next step uses them
            # (_resolve_async_spec_step), not as a placeholder here.
            if not self.use_async_spec_decode:
                self._record_sampled_token_ids(
                    [
                        [-1] if i not in invalid_req_indices_set else []
                        for i in range(num_sampled_tokens)
                    ],
                    placeholders=True,
                )

        # Compute prompt logprobs if needed.
        prompt_logprobs_dict = self._get_prompt_logprobs_dict(
            hidden_states[:num_scheduled_tokens],
            scheduler_output.num_scheduled_tokens,
        )

        return (
            num_nans_in_logits,
            logprobs_lists,
            valid_sampled_token_ids,
            prompt_logprobs_dict,
            req_ids_output_copy,
            req_id_to_index_output_copy,
            invalid_req_indices,
        )

    def _create_or_get_intermediate_tensors(
        self, num_reqs_padded: int, query_len: int
    ) -> IntermediateTensors:
        """
        Create a new IntermediateTensors, or reuse an existing one if a matching
        shape is already created.
        """

        key = (num_reqs_padded, query_len)
        if (tensors := self.intermediate_tensors_dict.get(key)) is None:
            empty = self.model.make_empty_intermediate_tensors(
                batch_size=num_reqs_padded * query_len,
                dtype=self.model_config.dtype,
                device=self.device,
            )
            tensors = IntermediateTensors(
                {
                    name: t.view(num_reqs_padded, query_len, -1)
                    for name, t in empty.items()
                }
            )
            self.intermediate_tensors_dict[key] = tensors
        return tensors

    def recv_intermediate_tensors(self) -> IntermediateTensors:
        """Receive the previous PP stage's output into this stage's tensors.

        NOTE(RBLN): this is essentially the same as GroupCoordinator.recv_tensor_dict,
        except that the upstream version allocates a new empty tensor on every call.
        Here we instead reuse buffers via _create_or_get_intermediate_tensors, keeping
        the graph input pinned to a fixed tensor.
        """
        pp_group = get_pp_group()
        src = (pp_group.rank_in_group - 1) % pp_group.world_size

        recv_metadata_list: list[tuple[str, Any]] = pp_group.recv_object(src=src)
        for name, meta in recv_metadata_list:
            assert isinstance(meta, TensorMetadata), (
                f"intermediate {name!r} is not a tensor: {meta!r}"
            )

        num_reqs_padded, query_len = (int(d) for d in recv_metadata_list[0][1].size[:2])
        intermediate_tensors = self._create_or_get_intermediate_tensors(
            num_reqs_padded, query_len
        )
        received = [
            (name, tuple(meta.size), meta.dtype) for name, meta in recv_metadata_list
        ]
        expected = [
            (name, tuple(t.shape), t.dtype) for name, t in intermediate_tensors.items()
        ]
        assert received == expected, (
            f"previous stage sent {received}, this stage expects {expected}"
        )

        group = (
            pp_group.cpu_group
            if self.device == torch.device("cpu")
            else pp_group.device_group
        )
        handles = [
            torch.distributed.irecv(
                intermediate_tensors[name], src=pp_group.ranks[src], group=group
            )
            for name, _ in recv_metadata_list
        ]
        for handle in handles:
            handle.wait()

        return intermediate_tensors

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: RBLNSchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if self.execute_model_state is not None:
            raise RuntimeError(
                "State error: sample_tokens() must be called "
                "after execute_model() returns None."
            )

        if self.use_async_spec_decode:
            # The last step's drafter reads its phase and buffers.
            self._resolve_async_spec_step()

        # Stamp the step's phase before any step logic reads it.
        self.is_prefill = step_is_prefill(
            scheduler_output, strict_kv_producer=self.is_strict_kv_producer
        )

        if has_kv_transfer_group():
            kv_connector_metadata = scheduler_output.kv_connector_metadata
            assert kv_connector_metadata is not None
            kv_connector = get_kv_transfer_group()
            kv_connector.handle_preemptions(kv_connector_metadata)
            # The dummy step a read was handed to may never have run.
            flush_deferred_loads(kv_connector)

        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens

        with record_function_or_nullcontext("rbln_model_runner: preprocess"):
            # Update persistent batch states.
            self._update_states(scheduler_output)

            if self.vllm_config.is_mm_encoder_only:
                with self.maybe_get_ec_connector_output(
                    scheduler_output, encoder_cache=self.encoder_cache
                ) as ec_connector_output:
                    self._execute_mm_encoder(scheduler_output)
                return ModelRunnerOutput.with_ec_conn_output(
                    make_empty_encoder_model_runner_output(scheduler_output),
                    ec_connector_output,
                )

            # Process sub-block KV cache copy operations before the forward
            # pass so that partially cached blocks are populated.
            if scheduler_output.kv_cache_copy_ops:
                self._process_kv_cache_copy_ops(scheduler_output.kv_cache_copy_ops)
            if scheduler_output.kv_cache_block_copies:
                self._copy_kv_cache_blocks(scheduler_output.kv_cache_block_copies)

            if not num_scheduled_tokens:
                if not has_kv_transfer_group():
                    # Return empty ModelRunnerOutput if there's no work to do.
                    output = EMPTY_MODEL_RUNNER_OUTPUT
                else:
                    # KV send/recv even when there is no forward work to do.
                    output = self.kv_connector_no_forward(
                        scheduler_output, self.vllm_config
                    )
                # EC send/recv too, on the ranks that run the EC connector.
                if self.supports_mm_inputs and get_pp_group().is_first_rank:
                    with self.maybe_get_ec_connector_output(
                        scheduler_output, encoder_cache=self.encoder_cache
                    ) as ec_connector_output:
                        pass
                    output = ModelRunnerOutput.with_ec_conn_output(
                        output, ec_connector_output
                    )
                return output

            if self.cache_config.kv_sharing_fast_prefill:
                assert not self.num_prompt_logprobs, (
                    "--kv-sharing-fast-prefill produces incorrect "
                    "logprobs for prompt tokens, tokens, please disable "
                    "it when the requests need prompt logprobs"
                )

            num_reqs = self.input_batch.num_reqs
            req_ids = self.input_batch.req_ids

            tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
            num_scheduled_tokens_np = np.array(tokens, dtype=np.int32)

            (
                logits_indices,
                spec_decode_metadata,
                query_lengths,
                num_query_tokens,
            ) = self._prepare_inputs(
                scheduler_output,
                num_scheduled_tokens_np,
            )

            # Step-local: a text or padding row ends at itself, an mm row at its
            # range's last position.
            mm_prefix_row_ends = None
            if self.is_prefill and self.model_config.is_mm_prefix_lm:
                assert num_reqs == 1
                first = int(self.input_batch.num_computed_tokens_cpu[0])
                n = int(num_scheduled_tokens_np[0])
                mm_prefix_row_ends = torch.arange(self._padded_prefill_len(n))
                for feature in self.requests[req_ids[0]].mm_features:
                    if feature.modality not in ("image", "video"):
                        continue
                    for start, end in feature.mm_position.extract_embeds_range():
                        if start < first + n and end >= first:
                            assert end < first + n, "an mm range straddles two steps"
                            mm_prefix_row_ends[
                                max(start - first, 0) : end - first + 1
                            ] = end - first

            batch_desc, _route, num_tokens_across_dp = (
                self._determine_batch_execution_and_padding(num_reqs, num_query_tokens)
            )
            # A real step has work on this rank, so the group is not drained.
            assert batch_desc is not None

            attn_metadata, spec_decode_common_attn_metadata = (
                self._build_attention_metadata(
                    num_tokens=num_query_tokens,
                    max_query_len=int(query_lengths.max()),
                    num_reqs=num_reqs,
                    num_reqs_padded=batch_desc.num_reqs_padded,
                    logits_indices=logits_indices,
                    back_pad=self.decode_back_pad,
                    mm_prefix_row_ends=mm_prefix_row_ends,
                    defer_staging=True,
                )
            )

            (
                model_inputs,
                model_kwargs,
                input_layout,
                ec_connector_output,
            ) = self._preprocess(
                scheduler_output,
                num_reqs,
                batch_desc.num_reqs_padded,
                num_query_tokens,
                logits_indices,
                intermediate_tensors,
            )

            if self.use_async_scheduling:
                self._repair_staged_input_ids(model_inputs, req_ids)

            staged_model_inputs = self.input_stager.stage(
                **model_inputs.as_kwargs(), layout=input_layout
            )
            if (
                self.supports_mm_inputs
                and self.is_prefill
                and get_pp_group().is_first_rank
            ):
                model_kwargs["mm_embeds"], model_kwargs["mm_mask"] = (
                    self.input_stager.stage_mm_embeds(
                        model_kwargs["mm_embeds"],
                        model_kwargs["mm_mask"],
                        self.model_config.get_hidden_size(),
                        input_layout,
                    )
                )

            for groups in self.attn_groups:
                for group in groups:
                    builder = group.get_metadata_builder(0)
                    builder.stage(
                        attn_metadata[group.layer_names[0]], self._group_shared_staging
                    )
        # Run the model.
        # With spec decode, defer connector finalization (wait_for_save + clear
        # metadata) until after the draft runs in sample_tokens() so the draft
        # also saves its KV. NOTE(RBLN): only the last PP rank -- the finalize
        # runs on the sample path (last rank only), so deferring elsewhere would
        # drop those ranks' KV save; each rank must finalize its own layers.
        defer_kv_connector_finalize = (
            self.speculative_config is not None and get_pp_group().is_last_rank
        )
        with (
            set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=num_query_tokens,
                num_tokens_across_dp=num_tokens_across_dp,
                num_padded_tokens=batch_desc.num_tokens_padded,
                **self.kv_cache_forward_context_kwargs(),
            ),
            record_function_or_nullcontext("rbln_model_runner: forward"),
            self.maybe_get_kv_connector_output(
                scheduler_output,
                defer_finalize=defer_kv_connector_finalize,
            ) as kv_connector_output,
        ):
            model_output = self.model_executable(
                **staged_model_inputs.as_kwargs(),
                **model_kwargs,
            )
            # Submitted, not awaited: a held read now runs against an idle host.
            if has_kv_transfer_group():
                flush_deferred_loads(get_kv_transfer_group())

        with record_function_or_nullcontext("rbln_model_runner: postprocess"):
            hidden_states, logits, combined_hidden_states = model_output

            if not get_pp_group().is_last_rank:
                # Return the intermediate tensors; carry the connector output
                # to the worker (and to sample_tokens via self.kv_connector_output).
                assert isinstance(hidden_states, IntermediateTensors)
                hidden_states.kv_connector_output = kv_connector_output
                self.kv_connector_output = kv_connector_output
                self.ec_connector_output = ec_connector_output
                return hidden_states

            if self.is_pooling_model:
                # Return the pooling output.
                return self._pool(
                    hidden_states.flatten(0, -2),
                    num_scheduled_tokens,
                    num_scheduled_tokens_np,
                    kv_connector_output,
                )

            sample_hidden_states = hidden_states
            assert self.use_wrapped_compute_logits

            if not self.is_prefill and (
                spec_decode_metadata is not None or self.uses_fixed_decode_window
            ):
                num_rows = logits_indices.shape[0]
                window = self.num_spec_tokens + 1
                num_windows = self.bucketing_manager.max_batch_size
                md = spec_decode_metadata
                if (
                    md is not None
                    and self.rbln_config.use_custom_sampler
                    # The grammar bitmask has one row per sampled token.
                    and not scheduler_output.has_structured_output_requests
                    and logits.shape[0] == num_windows * window
                    and logits_indices[md.bonus_logits_indices].tolist()
                    == [r * window + n for r, n in enumerate(md.num_draft_tokens)]
                ):
                    # Every request's rows start at r * window. The rejection
                    # sampler reads them there, padded windows included, which
                    # is the layout its windowed graph takes as the model wrote it.
                    composed = _compose_sampler_indices(md, logits_indices)
                    starts = torch.arange(num_windows, dtype=torch.int32) * window
                    bonus = starts.clone()
                    bonus[: len(md.num_draft_tokens)] = composed.bonus_logits_indices
                    spec_decode_metadata = dataclasses.replace(
                        composed,
                        bonus_logits_indices=bonus,
                        cu_num_sampled_tokens=starts + window,
                    )
                elif int(logits_indices[-1]) == num_rows - 1:
                    # Ascending indices ending at num_rows - 1 are exactly 0..num_rows-1
                    logits = logits[:num_rows]
                elif (
                    spec_decode_metadata is not None
                    and self.input_batch.sampling_metadata.max_num_logprobs is None
                    # The grammar bitmask is laid out by packed rows.
                    and not scheduler_output.has_structured_output_requests
                ):
                    # The rejection sampler gathers its rows itself, so its indices
                    # take this step's and the whole-logits gather is skipped.
                    spec_decode_metadata = _compose_sampler_indices(
                        spec_decode_metadata, logits_indices
                    )
                else:
                    logits = torch.index_select(logits, 0, logits_indices)

        self.execute_model_state = ExecuteModelState(
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            sample_hidden_states,
            combined_hidden_states,
        )
        self.kv_connector_output = kv_connector_output
        self.ec_connector_output = ec_connector_output
        return None

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        if self.execute_model_state is None:
            # No sampling to do (empty batch already handled, or a PP
            # intermediate stage). Surface any KV-connector output stashed by
            # execute_model so finished send/recv notifications still propagate.
            kv_connector_output = self.kv_connector_output
            self.kv_connector_output = None
            output = copy(EMPTY_MODEL_RUNNER_OUTPUT)
            if kv_connector_output is not None:
                output.kv_connector_output = kv_connector_output
            output.ec_connector_output = self.ec_connector_output
            self.ec_connector_output = None
            return output

        # Unpack ephemeral state.
        execute_model_state = self.execute_model_state
        (
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            sample_hidden_states,
            combined_hidden_states,
        ) = execute_model_state
        self.execute_model_state = None  # Clear ephemeral state

        # Nothing waits for the forward here. Its device work and the sampler's
        # are queued in order on the same device, so the sampler cannot start on
        # logits the forward has not written yet.

        # Structured output: mask the logits before sampling. Safe under async
        # even though this step's own tokens do not exist yet -- the grammar is
        # advanced from real sampled tokens in update_from_output, and EngineCore
        # holds this call back until the previous step's tokens have gone through
        # it, so the mask is never built from a -1 placeholder.
        if grammar_output is not None:
            # NOTE(RBLN): `xgr.apply_token_bitmask_inplace` requires logits
            # to be float32 dtype for CPU tensors
            origin_dtype, origin_device = logits.dtype, logits.device
            logits = logits.to(torch.float32).to("cpu")
            apply_grammar_bitmask(
                scheduler_output, grammar_output, self.input_batch, logits
            )
            logits = logits.to(origin_dtype).to(origin_device)

        with record_function_or_nullcontext("rbln_model_runner: sample"):
            sampler_output = self._sample(logits, spec_decode_metadata)

        self._draft_token_ids = None

        def propose_draft_token_ids(sampled_token_ids):
            assert spec_decode_common_attn_metadata is not None
            with record_function_or_nullcontext("rbln_model_runner: draft"):
                self._draft_token_ids = self.propose_draft_token_ids(
                    scheduler_output,
                    sampled_token_ids,
                    self.input_batch.sampling_metadata,
                    hidden_states,
                    sample_hidden_states,
                    spec_decode_metadata,
                    spec_decode_common_attn_metadata,
                    combined_hidden_states,
                )

        spec_config = self.speculative_config
        propose_drafts_after_bookkeeping = False
        if spec_config is not None:
            input_fits_in_drafter = spec_decode_common_attn_metadata is not None and (
                spec_decode_common_attn_metadata.max_seq_len + self.num_spec_tokens
                <= self.effective_drafter_max_model_len
            )
            skip_prefill_draft = False
            # TODO(RBLN): supports mtp and extract hidden states
            if spec_config.use_eagle():
                # Gemma4's assistant keeps no KV of its own, so a prefill step's
                # draft only seeds the first decode, at the price of a drafter
                # pass padded to the decode batch bucket. That decode verifies
                # no drafts.
                skip_prefill_draft = self.is_prefill and isinstance(
                    self.drafter, RBLNGemma4Proposer
                )
                if skip_prefill_draft:
                    self._draft_token_ids = [[] for _ in self.input_batch.req_ids]
                elif self.use_async_spec_decode:
                    # NOTE(RBLN): the drafter call returns only once the target,
                    # the sampler and every draft step are done; drafting when the
                    # step is resolved (_resolve_async_spec_step) lets it return now.
                    self._pending_draft = (execute_model_state, input_fits_in_drafter)
                elif input_fits_in_drafter:
                    propose_draft_token_ids(sampler_output.sampled_token_ids)
            elif not self.is_strict_kv_producer:
                # The proposers here hold no KV of their own, so on a producer
                # they would only build drafts nobody verifies. The draft-model
                # ones took the branch above, where the first pass still runs to
                # write the KV the consumer's drafter reads.
                propose_drafts_after_bookkeeping = input_fits_in_drafter

            if not input_fits_in_drafter and not skip_prefill_draft:
                # Zero out draft tokens so the scheduler does not schedule
                # stale drafts from the previous step. Matches upstream's
                # `gpu_model_runner`, which is why `take_draft_token_ids`
                # needs no `None` case.
                self._draft_token_ids = torch.zeros(
                    1, device=self.device, dtype=torch.int32
                ).expand(len(self.input_batch.req_ids), self.num_spec_tokens)

        with record_function_or_nullcontext("rbln_model_runner: bookkeep"):
            (
                num_nans_in_logits,
                logprobs_lists,
                valid_sampled_token_ids,
                prompt_logprobs_dict,
                req_ids_output_copy,
                req_id_to_index_output_copy,
                invalid_req_indices,
            ) = self._bookkeeping_sync(
                scheduler_output,
                sampler_output,
                logits,
                hidden_states,
                scheduler_output.total_num_scheduled_tokens,
            )

        if propose_drafts_after_bookkeeping:
            propose_draft_token_ids(valid_sampled_token_ids)

        # Finalize the KV connector after the draft model runs. With spec decode,
        # this was deferred from the target model forward so the draft model can
        # also save its KV cache. Unlike finalize_kv_connector(), collect events
        # between wait_for_save and clear_connector_metadata, as upstream does.
        if spec_config is not None and has_kv_transfer_group():
            kv_connector = get_kv_transfer_group()
            kv_connector.wait_for_save()
            late_events = kv_connector.get_kv_connector_kv_cache_events()
            assert self.kv_connector_output is not None
            if late_events is not None:
                early_events = self.kv_connector_output.kv_cache_events
                if early_events is not None:
                    # Both collections belong to this rank and this step.
                    # Each occurrence counts as a rank vote, so replace the
                    # batch with the deduplicated union, keeping early
                    # removals; clear_events() keeps it one worker's vote.
                    events = list(
                        dict.fromkeys(
                            early_events.get_all_events() + late_events.get_all_events()
                        )
                    )
                    late_events.clear_events()
                    late_events.add_events(events)
                self.kv_connector_output.kv_cache_events = late_events
            kv_connector.clear_connector_metadata()

        # self.kv_connector_output may be modified during drafting.
        kv_connector_output = self.kv_connector_output
        self.kv_connector_output = None
        ec_connector_output = self.ec_connector_output
        self.ec_connector_output = None

        with record_function_or_nullcontext("rbln_model_runner: ModelRunnerOutput"):
            output = ModelRunnerOutput(
                req_ids=req_ids_output_copy,
                req_id_to_index=req_id_to_index_output_copy,
                sampled_token_ids=valid_sampled_token_ids,
                logprobs=logprobs_lists,
                prompt_logprobs_dict=prompt_logprobs_dict,
                num_nans_in_logits=num_nans_in_logits,
                kv_connector_output=kv_connector_output,
                ec_connector_output=ec_connector_output,
            )

        if not self.use_async_scheduling:
            return output

        async_output = AsyncRBLNModelRunnerOutput(
            model_runner_output=output,
            sampled_token_ids=sampler_output.sampled_token_ids,
            invalid_req_indices=invalid_req_indices,
            req_ids=list(self.input_batch.req_ids),
            placeholder_pos=dict(self._placeholder_pos),
            logprobs_tensors=self._async_logprobs_tensors,
            vocab_size=self.input_batch.vocab_size,
            fail_fast=self.fail_fast,
            rank=self.parallel_config.rank,
            dp_rank=self.parallel_config.data_parallel_rank,
        )
        assert self._prev_async_output is None
        self._prev_async_output = async_output
        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        req_ids = self.input_batch.req_ids.copy()
        if not self.num_spec_tokens or not req_ids:
            return None
        if self.is_strict_kv_producer:
            # A producer verifies no drafts. Its non-model proposers are skipped
            # above, leaving _draft_token_ids unset, and the eagle placeholder
            # is zeros nobody should schedule.
            return None
        if self.use_async_spec_decode:
            # The engine asks after the next step's execute_model, for the drafts
            # that step verifies; a request still in its prefill has none.
            self._resolve_async_spec_step()
            return DraftTokenIds(
                req_ids,
                [
                    list(self._draft_token_ids_by_req.get(req_id, ()))
                    for req_id in req_ids
                ],
            )
        draft_token_ids = (
            self._draft_token_ids.tolist()
            if isinstance(self._draft_token_ids, torch.Tensor)
            else self._draft_token_ids
        )
        return DraftTokenIds(req_ids, draft_token_ids)

    def propose_draft_token_ids(
        self,
        scheduler_output: RBLNSchedulerOutput,
        sampled_token_ids: torch.Tensor | list[list[int]],
        sampling_metadata: SamplingMetadata,
        hidden_states: torch.Tensor,
        sample_hidden_states: torch.Tensor,
        spec_decode_metadata: SpecDecodeMetadata | None,
        common_attn_metadata: CommonAttentionMetadata,
        combined_hidden_states: torch.Tensor | None,
    ) -> list[list[int]] | torch.Tensor:
        assert (spec_config := self.speculative_config) is not None
        if spec_config.method == "ngram":
            assert isinstance(sampled_token_ids, list)
            assert isinstance(self.drafter, NgramProposer)
            draft_token_ids = self.drafter.propose(
                self.num_spec_tokens,
                sampled_token_ids,
                self.input_batch.num_tokens_no_spec,
                self.input_batch.token_ids_cpu,
            )
        elif spec_config.method == "suffix":
            assert isinstance(sampled_token_ids, list)
            assert isinstance(self.drafter, SuffixDecodingProposer)
            draft_token_ids = self.drafter.propose(
                self.num_spec_tokens, self.input_batch, sampled_token_ids
            )
        elif spec_config.method == "medusa":
            assert isinstance(sampled_token_ids, list)
            assert isinstance(self.drafter, RBLNMedusaProposer)

            if spec_decode_metadata is None:
                target_hidden_states = sample_hidden_states.view(
                    -1, self.drafter.hidden_size
                )
            else:
                batch_indices = torch.arange(
                    len(sampled_token_ids), device=sample_hidden_states.device
                )
                last_token_indices = torch.tensor(
                    [len(t) - 1 for t in sampled_token_ids],
                    device=sample_hidden_states.device,
                )
                target_hidden_states = sample_hidden_states[
                    batch_indices, last_token_indices
                ]

            if self.is_intermediate_chunked_prefill:
                draft_token_ids = torch.zeros(
                    target_hidden_states.shape[0],
                    spec_config.num_speculative_tokens,
                    device=target_hidden_states.device,
                    dtype=torch.int64,
                )
            else:
                draft_token_ids = self.drafter.propose(
                    target_hidden_states, sampling_metadata
                )
        elif spec_config.use_eagle():
            assert isinstance(self.drafter, DRAFT_MODEL_PROPOSERS)
            assert isinstance(sampled_token_ids, torch.Tensor)

            next_token_ids, valid_sampled_tokens_count = (
                self.drafter.prepare_next_token_ids_padded(
                    common_attn_metadata,
                    sampled_token_ids,
                    self.requests,
                    self.input_batch,
                    self.discard_request_mask,
                )
            )

            # eagle3 pre-combines the aux states inside the target graph; every
            # other EAGLE flavour drafts straight off the target hidden states.
            target_hidden_states = (
                hidden_states
                if combined_hidden_states is None
                else combined_hidden_states
            )
            num_rejected_tokens: torch.Tensor | None = None
            num_reqs = self.input_batch.num_reqs
            back_pad = self.decode_back_pad[:num_reqs]
            if spec_decode_metadata is None:
                num_staged_tokens = int(common_attn_metadata.query_start_loc[num_reqs])
                token_indices_to_sample = (
                    common_attn_metadata.query_start_loc[1 : num_reqs + 1]
                    - 1
                    - back_pad
                )
                target_token_ids = self.input_ids[:num_staged_tokens]
                target_positions = self.positions[:num_staged_tokens]
            else:
                (
                    common_attn_metadata,
                    token_indices_to_sample,
                    num_rejected_tokens,
                ) = self.drafter.prepare_inputs_padded(
                    common_attn_metadata,
                    spec_decode_metadata,
                    valid_sampled_tokens_count,
                )
                token_indices_to_sample = token_indices_to_sample - back_pad
                total_num_tokens = common_attn_metadata.num_actual_tokens
                target_token_ids = self.input_ids[:total_num_tokens]
                target_positions = self.positions[:total_num_tokens]

            mm_kwargs: dict[str, Any] = {}
            if self.supports_mm_inputs and self.drafter.supports_mm_inputs:
                if self.is_prefill:
                    mm_kwargs["mm_embed_inputs"] = self._gather_mm_embeddings(
                        scheduler_output,
                        target_token_ids.shape[0],
                        shift_computed_tokens=(
                            self.vllm_config.num_prefill_lookahead_tokens
                        ),
                    )
                if self.drafter.uses_mrope:
                    assert self.mrope_positions is not None
                    mm_kwargs["target_mrope_positions"] = self.mrope_positions[
                        :, : target_token_ids.shape[0]
                    ]

            draft_token_ids = self.drafter.propose(
                target_token_ids=target_token_ids,
                target_positions=target_positions,
                target_hidden_states=target_hidden_states,
                next_token_ids=next_token_ids,
                token_indices_to_sample=token_indices_to_sample,
                common_attn_metadata=common_attn_metadata,
                num_rejected_tokens=num_rejected_tokens,
                **mm_kwargs,
            )

        return draft_token_ids

    @instrument(span_name="Loading (NPU)")
    def load_model(self) -> None:
        logger.info(
            "Starting to load model %s...",
            self.model_config.model,
        )

        model_loader = get_model_loader(self.load_config)
        with self.offload_context():
            self.model = model_loader.load_model(
                vllm_config=self.vllm_config, model_config=self.model_config
            )
        self.supports_mm_inputs = self._resolve_mm_support()
        if self.supports_mm_inputs and self.model_config.uses_mrope:
            self.mrope_positions = torch.zeros(
                3, self.max_num_tokens, dtype=torch.int64
            )

        if hasattr(self.model, "logits_processor"):
            self.logits_processor = self.model.logits_processor
        elif self.model_config.is_multimodal_model and hasattr(
            self.model.get_language_model(), "logits_processor"
        ):
            self.logits_processor = self.model.get_language_model().logits_processor
        else:
            self.logits_processor = None
        # TODO(RBLN): load lora
        if self.drafter is not None:
            logger.info_once("Loading drafter model...")
            self.drafter.load_model(self.model)

        if self.use_aux_hidden_state_outputs:
            if not supports_eagle3(self.get_model()):
                raise RuntimeError(
                    "Model does not support EAGLE3 interface but "
                    "aux_hidden_state_outputs was requested"
                )
            aux_layers = self._get_eagle3_aux_layers_from_config()
            if aux_layers:
                logger.info(
                    "Using auxiliary layers from speculative config: %s",
                    aux_layers,
                )
            else:
                aux_layers = self.model.get_eagle3_default_aux_hidden_state_layers()

            self.model.set_aux_hidden_state_layers(aux_layers)
            # The handoff placeholder has to advertise the aux slots this stage
            # expects, and the layers are only known here. A no-op at PP=1, where
            # a stage receives nothing.
            install_aux_handoff_slots(self.model)

        self._make_weights_contiguous()
        if envs.VLLM_RBLN_USE_NESTED_COMPILE_REGION is not False:
            mark_decoder_regions(self.model)

        # NOTE(RBLN): This wrapper is designed to be compiled by torch.compile.
        # It handles the forward pass of the underlying model and computes
        # the logits from the hidden_states if necessary.
        def model_wrapper(
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            intermediate_tensors: IntermediateTensors | None = None,
            inputs_embeds: torch.Tensor | None = None,
            token_indices: torch.Tensor | None = None,
            **kwargs,
        ):
            model_output = self.model(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

            logits = None
            # Only the last stage gets the aux tensors as a second return value;
            # earlier stages carry them inside the IntermediateTensors handoff, which
            # is model_output itself.
            if self.use_aux_hidden_state_outputs and get_pp_group().is_last_rank:
                hidden_states, aux_hidden_states = model_output
            else:
                hidden_states = model_output
                aux_hidden_states = None

            if (
                get_pp_group().is_last_rank
                and self.use_wrapped_compute_logits
                and self.logits_processor is not None
            ):
                if token_indices is not None:
                    sample_hidden_states = hidden_states[:, token_indices]
                    # NOTE(RBLN): token_indices points to the last-token positions used
                    # for sampling. EAGLE needs the full hidden_states during prefill,
                    # so do not slice them here.
                    if not (
                        self.speculative_config and self.speculative_config.use_eagle()
                    ):
                        hidden_states = sample_hidden_states
                else:
                    sample_hidden_states = hidden_states
                logits = self.model.compute_logits(sample_hidden_states)
                logits = logits.view(-1, logits.size(-1))

            # NOTE(RBLN): fuse the drafter's combine_hidden_states projection
            # into the target graph, so neither proposer projects again.
            combined_hidden_states = None
            if aux_hidden_states is not None:
                combined_hidden_states = torch.cat(
                    [h.view(-1, h.shape[-1]) for h in aux_hidden_states], dim=-1
                )
                if isinstance(self.drafter, DRAFT_MODEL_PROPOSERS):
                    combined_hidden_states = self.drafter.model.combine_hidden_states(
                        combined_hidden_states
                    )

            return hidden_states, logits, combined_hidden_states

        process_group_dict = build_process_group_dict()
        self.model_executable = compile(
            model_wrapper,
            dynamic=False,
            fullgraph=True,
            compile_context=self.compile_context,
            num_devices=1,
            model_trace_method="export" if use_device_tensor() else "",
            process_group_dict=process_group_dict,
            guard_filter_fn=torch.compiler.keep_tensor_guards_unsafe,
            runtime_holder=self.runtime_holder,
            mode="strict" if envs.VLLM_RBLN_COMPILE_STRICT_MODE else "",
            # Logits are consumed by sampling within the same step, so the
            # output buffer can be reused across steps even under async scheduling.
            use_static_output=True,
            use_direct_dispatch=True,
            dtype=self.rbln_config.compile_dtype,
        )
        if self.supports_mm_inputs and not self.is_ec_consumer_only:
            cast(SupportsRBLNMultiModal, self.model).compile_mm_encoder(
                lambda encoder: compile(
                    encoder,
                    dynamic=False,
                    fullgraph=True,
                    compile_context=self.compile_context,
                    num_devices=1,
                    model_trace_method="export" if use_device_tensor() else "",
                    process_group_dict=process_group_dict,
                    guard_filter_fn=torch.compiler.keep_tensor_guards_unsafe,
                    runtime_holder=self.runtime_holder,
                    mode="strict" if envs.VLLM_RBLN_COMPILE_STRICT_MODE else "",
                    use_static_output=True,
                )
            )

    def _get_eagle3_aux_layers_from_config(self) -> tuple[int, ...] | None:
        """Extract Eagle3 auxiliary layer indices from speculative config.

        These indices specify which hidden states from the base model should
        be used as auxiliary inputs for the Eagle3 drafter model during
        speculative decoding.

        Returns:
            Tuple of layer indices if found in draft model config,
            None otherwise.
        """
        if not (self.speculative_config and self.speculative_config.draft_model_config):
            return None

        hf_config = self.speculative_config.draft_model_config.hf_config

        layer_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
        if not layer_ids:
            dflash_config = getattr(hf_config, "dflash_config", None)
            eagle_config = getattr(hf_config, "eagle_config", None)

            if dflash_config and isinstance(dflash_config, dict):
                # Add 1 to convert DFlash's aux layer id semantics
                layer_ids = [
                    i + 1 for i in (dflash_config.get("target_layer_ids") or [])
                ]

            if eagle_config and isinstance(eagle_config, dict):
                layer_ids = eagle_config.get("eagle_aux_hidden_state_layer_ids")

        if layer_ids and isinstance(layer_ids, (list, tuple)):
            return tuple(layer_ids)

        return None

    def _get_prompt_logprobs_dict(
        self,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: dict[str, int],
    ) -> dict[str, LogprobsTensors | None]:
        if not (num_prompt_logprobs_dict := self.num_prompt_logprobs):
            return {}

        prompt_logprobs_dict: dict[str, LogprobsTensors | None] = {}

        # Since prompt logprobs are a rare feature, prioritize simple,
        # maintainable loop over optimal performance.
        completed_prefill_reqs = []
        for req_id, num_prompt_logprobs in num_prompt_logprobs_dict.items():
            num_tokens = num_scheduled_tokens.get(req_id)
            if num_tokens is None:
                # This can happen if the request was preempted in prefill stage.
                continue

            # Get metadata for this request.
            request = self.requests[req_id]
            if request.prompt_token_ids is None:
                # Prompt logprobs is incompatible with prompt embeddings
                continue

            num_prompt_tokens = len(request.prompt_token_ids)
            prompt_token_ids = torch.tensor(request.prompt_token_ids)

            # Set up target LogprobsTensors object.
            logprobs_tensors = request.in_progress_prompt_logprobs_cpu
            if not logprobs_tensors:
                # Create empty logprobs CPU tensors for the entire prompt.
                # If chunked, we'll copy in slice by slice.
                logprobs_tensors = LogprobsTensors.empty_cpu(
                    num_prompt_tokens - 1, num_prompt_logprobs + 1
                )
                request.in_progress_prompt_logprobs_cpu = logprobs_tensors

            # Determine number of logits to retrieve.
            start_idx = request.num_computed_tokens
            start_tok = start_idx + 1
            num_remaining_tokens = num_prompt_tokens - start_tok
            if num_tokens <= num_remaining_tokens:
                # This is a chunk, more tokens remain.
                # In the == case, there are no more prompt logprobs to produce
                # but we want to defer returning them to the next step where we
                # have new generated tokens to return.
                num_logits = num_tokens
            else:
                # This is the last chunk of prompt tokens to return.
                num_logits = num_remaining_tokens
                completed_prefill_reqs.append(req_id)
                prompt_logprobs_dict[req_id] = logprobs_tensors

            if num_logits <= 0:
                # This can happen for the final chunk if we prefilled exactly
                # (num_prompt_tokens - 1) tokens for this request in the prior
                # step. There are no more prompt logprobs to produce.
                continue

            # Get the logits corresponding to this req's prompt tokens.
            # If this is a partial request (i.e. chunked prefill),
            # then there is prompt logprob generated for each index.
            req_idx = self.input_batch.req_id_to_index[req_id]
            offset = self.query_start_loc[req_idx].item()
            prompt_hidden_states = hidden_states[offset : offset + num_logits]
            logits = self.model.compute_logits(prompt_hidden_states)

            # Get the "target" tokens for each index. For prompt at index i,
            # the token at prompt index i+1 is the "sampled" token we want
            # to gather the logprob for.
            tgt_token_ids = prompt_token_ids[start_tok : start_tok + num_logits]

            # Compute prompt logprobs.
            logprobs = self.sampler.compute_logprobs(logits)
            token_ids, logprobs, ranks, _ = self.sampler.gather_logprobs(
                logprobs, num_prompt_logprobs, tgt_token_ids
            )

            # Transfer
            chunk_slice = slice(start_idx, start_idx + num_logits)
            logprobs_tensors.logprob_token_ids[chunk_slice].copy_(
                token_ids, non_blocking=True
            )
            logprobs_tensors.logprobs[chunk_slice].copy_(logprobs, non_blocking=True)
            logprobs_tensors.selected_token_ranks[chunk_slice].copy_(
                ranks, non_blocking=True
            )

        # Remove requests that have completed prefill from the batch
        # num_prompt_logprobs_dict.
        for req_id in completed_prefill_reqs:
            del num_prompt_logprobs_dict[req_id]
            self.requests[req_id].in_progress_prompt_logprobs_cpu = None

        return prompt_logprobs_dict

    def _get_nans_in_logits(
        self,
        logits: torch.Tensor | None,
    ) -> dict[str, int]:
        try:
            if logits is None:
                return {req_id: 0 for req_id in self.input_batch.req_ids}

            num_nans_in_logits = {}
            num_nans_for_index = logits.isnan().sum(dim=-1).numpy()
            for req_id in self.input_batch.req_ids:
                req_index = self.input_batch.req_id_to_index[req_id]
                num_nans_in_logits[req_id] = (
                    int(num_nans_for_index[req_index])
                    if num_nans_for_index is not None and req_index < logits.shape[0]
                    else 0
                )
            return num_nans_in_logits
        except IndexError:
            return {}

    @torch.inference_mode()
    def _dummy_run(
        self,
        num_reqs: int,
        num_tokens_per_req: int,
        is_prefill: bool,
        *,
        num_tokens_padded_override: int | None = None,
        warmup: bool = True,
    ) -> None:
        """Run a dummy forward pass, in one of two modes.

        warmup=True (default, compile-time): trigger compilation of the graph
        for this (num_reqs, num_tokens_per_req) shape ahead of serving.

        warmup=False (serving-time DP-idle step, execute_dummy_batch): this rank
        has no real work. It must still join the cross-DP all-reduce so busy
        peers don't hang, but must NOT drive the shape decision -- it contributes
        a minimal num_reqs=1 entry (excluded from the shape decision via
        is_idle), then adopts the busy-decided shape and runs the same compiled
        graph the busy ranks run.
        """
        if warmup and not is_prefill and self.uses_fixed_decode_window:
            num_tokens_per_req = max(num_tokens_per_req, self.num_spec_tokens + 1)
        num_tokens = num_tokens_per_req * num_reqs
        assert num_reqs <= self.max_num_reqs

        # Stamp the dummy's own phase before any step setup; on the DP-idle path
        # this stops a prior real step's value leaking into a read.
        self.is_prefill = is_prefill

        is_idle = not warmup

        # Decide before staging, then run on the descriptor alone: on the idle path
        # the decided query length is the busy ranks' rather than this rank's own,
        # so this rank runs their graph.
        batch_desc, _route, num_tokens_across_dp = (
            self._determine_batch_execution_and_padding(
                num_reqs,
                num_tokens,
                is_idle,
                pinned_num_tokens_padded=num_tokens_padded_override,
            )
        )
        if batch_desc is None:
            # A drained group: every rank read the same status, so they all stop
            # here and no collective inside the forward is left half-done.
            return
        query_len = batch_desc.query_len
        target_query_len = query_len
        if not is_prefill and self.uses_fixed_decode_window:
            target_query_len = max(query_len, self.num_spec_tokens + 1)
            assert batch_desc.num_tokens_padded is None or (
                batch_desc.num_reqs_padded * target_query_len
                <= batch_desc.num_tokens_padded
            ), (
                f"a decode window of {batch_desc.num_reqs_padded} x "
                f"{target_query_len} does not fit the "
                f"{batch_desc.num_tokens_padded} tokens the ranks settled on"
            )

        # Match serving's prefill bucket for the decided query length.
        query_len_padded = (
            min(c for c in self.prefill_chunk_sizes if c >= target_query_len)
            if is_prefill
            else target_query_len
        )

        num_scheduled_tokens = np.array([target_query_len] * num_reqs, dtype=np.int32)
        num_tokens = int(num_scheduled_tokens.sum())
        # The decided length, not the requested one, is what the buffers below are
        # sliced to.
        assert num_tokens <= self.max_num_tokens
        self.seq_lens_np[:num_reqs] = num_scheduled_tokens
        self.seq_lens_np[num_reqs:] = 0
        # num_tokens_no_spec is the per-request no-spec logical length read
        # downstream (query backfill, spec metadata); on decode it stays 1 so a
        # multi-token speculative query is still sized as a decode.
        if is_prefill:
            self.input_batch.num_tokens_no_spec[:num_reqs] = num_scheduled_tokens
        else:
            self.input_batch.num_tokens_no_spec[:num_reqs] = 1

        cu_num_tokens, _ = self._get_cumsum_and_arange(num_scheduled_tokens)
        self.query_start_loc_np[0] = 0
        self.query_start_loc_np[1 : num_reqs + 1] = cu_num_tokens
        self.query_start_loc_np[num_reqs + 1 :].fill(cu_num_tokens[-1])

        attn_metadata, _ = self._build_attention_metadata(
            num_tokens=num_tokens,
            max_query_len=target_query_len,
            num_reqs=num_reqs,
            num_reqs_padded=batch_desc.num_reqs_padded,
            mm_prefix_row_ends=torch.arange(query_len_padded)
            if is_prefill and self.model_config.is_mm_prefix_lm
            else None,
        )

        if is_idle:
            # Only the real path writes these persistent buffers, so slicing them
            # here would feed this rank its previous request's last token id and
            # position. An idle rank still joins the expert all-gather, so those
            # stale values enter the collective and cost the whole group device
            # time on every step.
            self.input_ids[:num_tokens].zero_()
            self.positions[:num_tokens].zero_()

        input_ids = self.input_ids[:num_tokens]
        inputs_embeds = None
        positions = self.positions[:num_tokens].view(num_reqs, target_query_len)
        if self.mrope_positions is not None:
            positions = positions.expand(3, num_reqs, target_query_len)
        token_indices: torch.Tensor | None = None
        if self.use_wrapped_compute_logits and is_prefill:
            token_indices = torch.arange(
                target_query_len - 1,
                num_reqs * target_query_len,
                target_query_len,
                device=input_ids.device,
                dtype=torch.int32,
            )

        # The stager pads input_ids / positions but passes intermediate tensors
        # through unpadded, so build PP intermediate tensors at the padded batch
        # directly -- num_reqs alone undersizes them when a DP peer forces the
        # bucket above this rank's count.
        if get_pp_group().is_first_rank:
            intermediate_tensors = None
        else:
            intermediate_tensors = self._create_or_get_intermediate_tensors(
                batch_desc.num_reqs_padded, query_len_padded
            )

        layout = InputLayout(
            num_reqs=num_reqs,
            num_reqs_padded=batch_desc.num_reqs_padded,
            query_len=target_query_len,
            query_len_padded=query_len_padded,
        )
        # NOTE(RBLN): Clone tensors to make tensors non-view tensors.
        staged_model_input = self.input_stager.stage(
            input_ids=input_ids.view(num_reqs, target_query_len),
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
            token_indices=token_indices,
            layout=layout,
        )

        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            num_padded_tokens=batch_desc.num_tokens_padded,
            **self.kv_cache_forward_context_kwargs(),
        ):
            _ = self.model_executable(
                **staged_model_input.as_kwargs(), **self._dummy_mm_kwargs(layout)
            )
            # The submission a step with no forward of its own was waiting for.
            if not warmup and has_kv_transfer_group():
                flush_deferred_loads(get_kv_transfer_group())

        if isinstance(self.drafter, DRAFT_MODEL_PROPOSERS):
            if warmup:
                self.drafter.dummy_run(
                    num_reqs,
                    query_len,
                    is_prefill,
                    num_padded_tokens=num_tokens_padded_override,
                )
            else:
                # DP-idle step: run the draft so one whose forward joins a DP
                # all-gather stays in step with the busy ranks, on the length this
                # step decided -- what it stages then fits the dimension the group
                # settled on, whichever route decided it.
                draft_query_len = query_len
                if self.uses_fixed_decode_window and self.num_spec_tokens == 1:
                    draft_query_len = target_query_len
                self.drafter.dummy_run(num_reqs, draft_query_len, is_prefill)

        self.input_batch.num_tokens_no_spec[:num_reqs] = 0

    def _dummy_mm_kwargs(self, layout: InputLayout) -> dict[str, torch.Tensor]:
        """All-text ``mm_embeds`` / ``mm_mask`` for a dummy prefill"""
        if not (
            self.supports_mm_inputs and self.is_prefill and get_pp_group().is_first_rank
        ):
            return {}
        mm_embeds, mm_mask = self.input_stager.stage_mm_embeds(
            [],
            torch.zeros(layout.num_reqs, layout.query_len, 1, dtype=self.dtype),
            self.model_config.get_hidden_size(),
            layout,
        )
        return {"mm_embeds": mm_embeds, "mm_mask": mm_mask}

    @torch.inference_mode()
    def _dummy_sampler_run(self, num_reqs: int) -> None:
        from vllm_rbln.v1.sample import WARM_UP_CONFIGS

        sampler = self.sampler
        if not isinstance(sampler, RBLNSampler):
            return

        logits = torch.randn(
            (num_reqs, self.model_config.get_vocab_size()),
            device=self.device,
            dtype=self.model_config.head_dtype,
        )

        for config in WARM_UP_CONFIGS:
            dummy_metadata = SamplingMetadata(
                temperature=_dummy_tensor_view(
                    self.input_batch.temperature, num_reqs, config.get("temperature")
                ),
                all_greedy=config.get("all_greedy", True),
                all_random=config.get("all_random", False),
                top_p=_dummy_tensor_view(
                    self.input_batch.top_p, num_reqs, config.get("top_p")
                ),
                top_k=_dummy_tensor_view(
                    self.input_batch.top_k, num_reqs, config.get("top_k")
                ),
                generators={},
                max_num_logprobs=None,
                no_penalties=config.get("no_penalties", True),
                prompt_token_ids=torch.zeros(
                    (num_reqs, 1), dtype=torch.long, device=self.device
                )
                if not config.get("no_penalties", True)
                else None,
                frequency_penalties=_dummy_tensor_view(
                    self.input_batch.frequency_penalties,
                    num_reqs,
                    config.get("frequency_penalties", 0.1),
                ),
                presence_penalties=_dummy_tensor_view(
                    self.input_batch.presence_penalties,
                    num_reqs,
                    config.get("presence_penalties", 0.1),
                ),
                repetition_penalties=_dummy_tensor_view(
                    self.input_batch.repetition_penalties,
                    num_reqs,
                    config.get("repetition_penalties", 0.1),
                ),
                output_token_ids=[],
                allowed_token_ids_mask=None,
                bad_words_token_ids={},
                logitsprocs=LogitsProcessors(),
                spec_token_ids=[[] for _ in range(num_reqs)],
            )

            sampler.warm_up(logits=logits, sampling_metadata=dummy_metadata)

            if num_reqs > 1:
                # A batch smaller than the bucket takes `_pad_rows`'s `torch.cat`
                # branch, whose result is not a view. Warm that kind too.
                def shorter(t: torch.Tensor | None) -> torch.Tensor | None:
                    return None if t is None else t[: num_reqs - 1]

                short_metadata = dataclasses.replace(
                    dummy_metadata,
                    temperature=shorter(dummy_metadata.temperature),
                    top_p=shorter(dummy_metadata.top_p),
                    top_k=shorter(dummy_metadata.top_k),
                )
                _ = sampler(
                    logits=logits,
                    sampling_metadata=_pad_sampling_metadata(short_metadata, num_reqs),
                )

    def initialize_attn_backend(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Initialize the attention backends and attention metadata builders.
        """
        assert len(self.attn_groups) == 0, "Attention backends are already initialized"

        class AttentionGroupKey(NamedTuple):
            attn_backend: type[AttentionBackend]
            kv_cache_spec: KVCacheSpec

        def get_attn_backends_for_group(
            kv_cache_group_spec: KVCacheGroupSpec,
        ) -> tuple[dict[AttentionGroupKey, list[str]], set[type[AttentionBackend]]]:
            layer_type = cast(type[Any], AttentionLayerBase)
            layers = get_layers_from_vllm_config(
                self.vllm_config, layer_type, kv_cache_group_spec.layer_names
            )
            attn_backends = {}
            attn_backend_layers = defaultdict(list)
            # Dedupe based on full class name; this is a bit safer than
            # using the class itself as the key because when we create dynamic
            # attention backend subclasses (e.g. ChunkedLocalAttention) unless
            # they are cached correctly, there will be different objects per
            # layer.
            for layer_name in kv_cache_group_spec.layer_names:
                attn_backend = layers[layer_name].get_attn_backend()

                if layer_name in self.kv_sharing_fast_prefill_eligible_layers:
                    attn_backend = create_fast_prefill_custom_backend(
                        "FastPrefill",
                        attn_backend,  # type: ignore[arg-type]
                    )

                full_cls_name = attn_backend.full_cls_name()
                layer_kv_cache_spec = kv_cache_group_spec.kv_cache_spec
                if isinstance(layer_kv_cache_spec, UniformTypeKVCacheSpecs):
                    layer_kv_cache_spec = layer_kv_cache_spec.kv_cache_specs[layer_name]
                key = (full_cls_name, layer_kv_cache_spec)
                attn_backends[key] = AttentionGroupKey(
                    attn_backend, layer_kv_cache_spec
                )
                attn_backend_layers[key].append(layer_name)
            return (
                {attn_backends[k]: v for k, v in attn_backend_layers.items()},
                set(group_key.attn_backend for group_key in attn_backends.values()),
            )

        def create_attn_groups(
            attn_backends_map: dict[AttentionGroupKey, list[str]],
            kv_cache_group_id: int,
        ) -> list[AttentionGroup]:
            attn_groups: list[AttentionGroup] = []
            for (attn_backend, kv_cache_spec), layer_names in attn_backends_map.items():
                attn_group = AttentionGroup(
                    attn_backend,
                    layer_names,
                    kv_cache_spec,
                    kv_cache_group_id,
                )

                attn_groups.append(attn_group)
            return attn_groups

        attention_backend_maps = []
        attention_backend_list = []
        for kv_cache_group_spec in kv_cache_config.kv_cache_groups:
            attn_backends = get_attn_backends_for_group(kv_cache_group_spec)
            attention_backend_maps.append(attn_backends[0])
            attention_backend_list.append(attn_backends[1])

        for i, attn_backend_map in enumerate(attention_backend_maps):
            self.attn_groups.append(create_attn_groups(attn_backend_map, i))

    def initialize_metadata_builders(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
    ) -> None:
        """
        Create the metadata builders for all KV cache groups and attn groups.
        """
        for kv_cache_group_id in range(len(kv_cache_config.kv_cache_groups)):
            for attn_group in self.attn_groups[kv_cache_group_id]:
                attn_group.create_metadata_builders(
                    self.vllm_config,
                    self.device,
                    kernel_block_sizes[kv_cache_group_id]
                    if kv_cache_group_id < len(kernel_block_sizes)
                    else None,
                    num_metadata_builders=1,  # not use ubatching
                )

        # Initialize drafter attention backend.
        if isinstance(self.drafter, DRAFT_MODEL_PROPOSERS):
            self.drafter.initialize_attn_backend(kv_cache_config, kernel_block_sizes)

    def may_reinitialize_input_batch(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
    ) -> None:
        """
        Re-initialize the input batch if the block sizes are different from
        what it was originally created with. This happens when the final
        block size (determined after model loading) differs from the
        placeholder used during __init__, or when there are multiple
        KV cache groups.

        Args:
            kv_cache_config: The KV cache configuration.
            kernel_block_sizes: The kernel block sizes for each KV cache group.
        """
        block_sizes = []
        max_num_blocks = []
        max_model_len = self.max_model_len
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            assert not isinstance(
                kv_cache_group.kv_cache_spec, EncoderOnlyAttentionSpec
            )
            # A MambaSpec group without prefix caching (one state block a request)
            # has block_size = max_model_len, so its table is one block wide.
            block_size = kv_cache_group.kv_cache_spec.block_size
            block_sizes.append(block_size)
            max_num_blocks_per_req = cdiv(max_model_len, block_size)
            max_num_blocks.append(max_num_blocks_per_req)

        if (
            block_sizes != self._init_block_sizes
            or kernel_block_sizes != self._init_kernel_block_sizes
        ):
            self._init_block_sizes = block_sizes
            self._init_kernel_block_sizes = kernel_block_sizes
            self.input_batch = InputBatch(
                max_num_reqs=self.max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                kernel_block_sizes=kernel_block_sizes,
                max_num_blocks_per_req=max_num_blocks,
                num_spec_tokens=self.num_spec_tokens,
                logitsprocs=self.input_batch.logitsprocs,
                logitsprocs_need_output_token_ids=self.input_batch.logitsprocs_need_output_token_ids,
                is_pooling_model=self.is_pooling_model,
            )

        assert self._init_block_sizes == block_sizes, (
            f"InputBatch block_sizes {self._init_block_sizes} != "
            f"kv_cache block_sizes {block_sizes}"
        )
        assert self._init_kernel_block_sizes == kernel_block_sizes, (
            f"InputBatch kernel_block_sizes {self._init_kernel_block_sizes} "
            f"!= kv_cache kernel_block_sizes {kernel_block_sizes}"
        )

    def _allocate_kv_cache_tensors(
        self, kv_cache_config: KVCacheConfig
    ) -> dict[str, torch.Tensor]:
        """
        Initializes the KV cache buffer with the correct size. The buffer needs
        to be reshaped to the desired shape before being used by the models.

        Args:
            kv_cache_config: The KV cache config
        Returns:
            dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        # One buffer per extent, so the layers that alias one cache get one
        # tensor and the rest get their own. Not one pool the layers slice: a
        # graph input is a whole tensor, and dynamo refuses a slice's offset.
        device = self.device if use_device_tensor() else "meta"
        extent_of = kv_cache_extents(kv_cache_config)
        buffers = {
            extent: torch.empty(extent[1], dtype=torch.int8, device=device)
            for extent in set(extent_of.values())
        }
        kv_cache_raw_tensors = {
            layer_name: buffers[extent] for layer_name, extent in extent_of.items()
        }

        layer_names = set()
        for group in kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                layer_names.add(layer_name)
        assert layer_names == set(kv_cache_raw_tensors.keys()), (
            "Some layers are not correctly initialized"
        )
        return kv_cache_raw_tensors

    def _kv_cache_spec_attn_group_iterator(self) -> Iterator[AttentionGroup]:
        if not self.kv_cache_config.kv_cache_groups:
            return
        for attn_groups in self.attn_groups:
            yield from attn_groups

    def _select_canonical_kv_layers_per_pool(
        self,
        kv_cache_config: KVCacheConfig,
        prefer: type[KVCacheSpec] = FullAttentionSpec,
    ) -> set[str]:
        """Pick one layer to stand for each KV cache buffer.

        Layers that share a buffer (`kv_cache_extents`) must be named once
        for `mark_static_address` and bound once as a graph input, in that
        layer's shape. A `KVCacheTensor` is not a buffer: it lists many
        layers, each with its own.
        """
        layer_to_spec: dict[str, KVCacheSpec] = {
            layer_name: attn_group.kv_cache_spec
            for attn_group in self._kv_cache_spec_attn_group_iterator()
            for layer_name in attn_group.layer_names
        }
        return canonical_kv_layers(kv_cache_config, layer_to_spec, prefer)

    def _reshape_kv_cache_tensors(
        self,
        kv_cache_config: KVCacheConfig,
        kv_cache_raw_tensors: dict[str, torch.Tensor],
        kernel_block_sizes: list[int],
    ) -> tuple[
        dict[str, torch.Tensor],
        dict[str, torch.Tensor],
        dict[str, KVCacheViewInfo],
        dict[str, int],
    ]:
        """
        Reshape the KV cache tensors to the desired shape and dtype.

        Args:
            kv_cache_config: The KV cache config
            kv_cache_raw_tensors: The KV cache buffer of each layer, with
                correct size but uninitialized shape.
            kernel_block_sizes: The kernel block sizes for each KV cache group.
        Returns:
            Tuple of (kv_caches, kv_cache_base_tensors, kv_cache_view_infos,
            kv_cache_block_axes):
            - kv_caches: layer name -> reshaped+permuted KV cache tensor
            - kv_cache_base_tensors: layer name -> typed base tensor (pre-permute)
            - kv_cache_view_infos: layer name -> view transformation metadata
            - kv_cache_block_axes: layer name -> axis of the view a block indexes
        """
        kv_caches: dict[str, torch.Tensor] = {}
        kv_cache_base_tensors: dict[str, torch.Tensor] = {}
        kv_cache_view_infos: dict[str, KVCacheViewInfo] = {}
        kv_cache_block_axes: dict[str, int] = {}
        marked_layers: list[tuple[str, int]] = []
        for group in self._kv_cache_spec_attn_group_iterator():
            kv_cache_spec = group.kv_cache_spec
            attn_backend = group.backend
            if group.kv_cache_group_id == len(kernel_block_sizes):
                # There may be a last group for layers without kv cache.
                continue
            kernel_block_size = kernel_block_sizes[group.kv_cache_group_id]
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                raw_tensor = kv_cache_raw_tensors[layer_name]
                assert raw_tensor.numel() % kv_cache_spec.page_size_bytes == 0
                num_blocks = raw_tensor.numel() // kv_cache_spec.page_size_bytes
                if isinstance(kv_cache_spec, AttentionSpec):
                    num_blocks_per_kv_block = (
                        kv_cache_spec.block_size // kernel_block_size
                    )
                    kernel_num_blocks = num_blocks * num_blocks_per_kv_block

                    kv_cache_shape = attn_backend.get_kv_cache_shape(
                        kernel_num_blocks,
                        kernel_block_size,
                        kv_cache_spec.num_kv_heads,
                        kv_cache_spec.head_size,
                        cache_dtype_str=self.cache_config.cache_dtype,
                        **(
                            {"head_inner": True}
                            if layer_name in self.kv_cache_head_inner
                            else {}
                        ),
                    )
                    dtype = kv_cache_spec.dtype
                    try:
                        kv_cache_stride_order = attn_backend.get_kv_cache_stride_order()
                        assert len(kv_cache_stride_order) == len(kv_cache_shape)
                    except (AttributeError, NotImplementedError):
                        kv_cache_stride_order = tuple(range(len(kv_cache_shape)))
                    # The allocation respects the backend-defined stride order
                    # to ensure the semantic remains consistent for each
                    # backend. We first obtain the generic kv cache shape and
                    # then permute it according to the stride order which could
                    # result in a non-contiguous tensor.
                    kv_cache_shape = tuple(
                        kv_cache_shape[i] for i in kv_cache_stride_order
                    )
                    # Maintain original KV shape view.
                    inv_order = [
                        kv_cache_stride_order.index(i)
                        for i in range(len(kv_cache_stride_order))
                    ]
                    base_block_axis = kv_cache_dynamic_axis(
                        attn_backend,
                        kernel_num_blocks,
                        kernel_block_size,
                        kv_cache_spec,
                        self.cache_config.cache_dtype,
                        kv_cache_stride_order,
                        head_inner=layer_name in self.kv_cache_head_inner,
                    )
                    view_block_axis = inv_order.index(base_block_axis)
                    kv_cache_block_axes[layer_name] = view_block_axis
                    if dynamic_kv_enabled(self.vllm_config):
                        base_dynamic_axis = base_block_axis
                        view_dynamic_axis = view_block_axis
                    else:
                        base_dynamic_axis = None
                        view_dynamic_axis = None
                    # Keep the deduped base in a backend-native multidimensional
                    # shape so export/Relay never sees a giant flat dimension.
                    typed_base = (
                        kv_cache_raw_tensors[layer_name]
                        .view(dtype)
                        .view(kv_cache_shape)
                    )
                    kv_caches[layer_name] = typed_base.permute(*inv_order)
                    if view_dynamic_axis is not None:
                        # The graph input when no base is shared across layers
                        # (kv_cache_bases stays empty then); otherwise a no-op.
                        torch._dynamo.mark_dynamic(
                            kv_caches[layer_name], view_dynamic_axis
                        )
                        marked_layers.append((layer_name, view_dynamic_axis))
                    kv_cache_base_tensors[layer_name] = typed_base
                    kv_cache_view_infos[layer_name] = KVCacheViewInfo(
                        view_dtype=dtype,
                        view_shape=kv_cache_shape,
                        permute_order=tuple(inv_order),
                        dynamic_axis=base_dynamic_axis,
                    )
                elif isinstance(kv_cache_spec, MambaSpec):
                    if len(kv_cache_spec.shapes) != 1 or (
                        kv_cache_spec.real_page_size_bytes
                        != kv_cache_spec.page_size_bytes
                    ):
                        raise NotImplementedError(
                            f"{layer_name}: RBLN allocates a MambaSpec of one state "
                            f"that fills its page, got {kv_cache_spec}"
                        )
                    dtype = kv_cache_spec.dtypes[0]
                    kv_cache_shape = (num_blocks, *kv_cache_spec.shapes[0])
                    typed_base = raw_tensor.view(dtype).view(kv_cache_shape)
                    kv_caches[layer_name] = typed_base
                    kv_cache_block_axes[layer_name] = 0
                    dynamic_axis = None
                    if dynamic_kv_enabled(self.vllm_config):
                        dynamic_axis = 0
                        torch._dynamo.mark_dynamic(typed_base, 0)
                        marked_layers.append((layer_name, 0))
                    kv_cache_base_tensors[layer_name] = typed_base
                    kv_cache_view_infos[layer_name] = KVCacheViewInfo(
                        view_dtype=dtype,
                        view_shape=kv_cache_shape,
                        permute_order=tuple(range(len(kv_cache_shape))),
                        dynamic_axis=dynamic_axis,
                    )
                else:
                    raise NotImplementedError

        if marked_layers:
            first_layer, first_axis = marked_layers[0]
            logger.info(
                "[Dynamic KV] mark_dynamic(kv_cache) applied to %d layer(s); "
                "%s dim=%d shape=%s",
                len(marked_layers),
                first_layer,
                first_axis,
                tuple(kv_caches[first_layer].shape),
            )

        return (
            kv_caches,
            kv_cache_base_tensors,
            kv_cache_view_infos,
            kv_cache_block_axes,
        )

    def initialize_kv_cache_tensors(
        self, kv_cache_config: KVCacheConfig, kernel_block_sizes: list[int]
    ) -> dict[str, torch.Tensor]:
        """
        Initialize the memory buffer for KV cache.

        Args:
            kv_cache_config: The KV cache config
            kernel_block_sizes: The kernel block sizes for each KV cache group.

        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        # TODO(RBLN): add uniform kv cache case for kv connector

        # General case
        kv_cache_raw_tensors = self._allocate_kv_cache_tensors(kv_cache_config)

        self.kv_cache_head_inner = self._kv_cache_head_inner_layers(kv_cache_config)

        # Change the memory buffer to the desired shape
        kv_caches, kv_cache_bases_by_layer, kv_cache_view_infos, block_axes = (
            self._reshape_kv_cache_tensors(
                kv_cache_config,
                kv_cache_raw_tensors,
                kernel_block_sizes,
            )
        )

        self._allocate_aux_kv_caches(
            kv_cache_config,
            kv_caches,
            kv_cache_bases_by_layer,
            kv_cache_view_infos,
            block_axes,
        )

        # Set up cross-layer KV cache sharing
        for layer_name, target_layer_name in self.shared_kv_cache_layers.items():
            logger.debug("%s reuses KV cache of %s", layer_name, target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]
            kv_cache_bases_by_layer[layer_name] = kv_cache_bases_by_layer[
                target_layer_name
            ]
            block_axes[layer_name] = block_axes[target_layer_name]
            if target_layer_name in kv_cache_view_infos:
                kv_cache_view_infos[layer_name] = kv_cache_view_infos[target_layer_name]

        validate_shared_attention_kv_cache_contiguity(
            kv_caches,
            kv_cache_bases_by_layer,
            kv_cache_view_infos,
        )

        forward_context = self.compilation_config.static_forward_context
        self.kv_cache_names = get_kv_cache_names(kv_caches)
        self.kv_cache_positions = {
            name: position for position, name in enumerate(self.kv_cache_names)
        }
        canonical = self._select_canonical_kv_layers_per_pool(kv_cache_config)
        # A drafter layer sharing the target's KV puts the buffers in two graphs,
        # and bound in a full-attention shape rebel-compiler places them apart in
        # each. They bind the sliding-window shape then; a sub-block hit copies the
        # layers viewed otherwise as whole blocks, the only bytes both layouts
        # place alike.
        drafter_shares_kv = isinstance(
            self.drafter, DRAFT_MODEL_PROPOSERS
        ) and not self.drafter._draft_attn_layer_names.isdisjoint(
            self.shared_kv_cache_layers
        )
        bound = (
            self._select_canonical_kv_layers_per_pool(
                kv_cache_config, prefer=SlidingWindowSpec
            )
            if drafter_shares_kv
            else canonical
        )
        # A block-aux cache is outside the KV cache config, so no canonical layer
        # names its storage; the aux layers on it all view it in one shape.
        self._update_kv_cache_base_bindings(
            kv_cache_bases_by_layer,
            kv_cache_view_infos,
            bound | set(self.aux_kv_cache_specs),
        )
        # Empty unless a drafter shares the target's KV.
        self.kv_cache_whole_block_copy = {
            name
            for name, info in zip(self.kv_cache_names, self.kv_cache_view_infos)
            if drafter_shares_kv
            and info.view_shape != tuple(self.kv_cache_bases[info.base_index].shape)
        }
        if dynamic_kv_enabled(self.vllm_config) and self.kv_cache_bases:
            # With shared bases these are the graph inputs and the per-layer
            # views are built inside the graph.
            base_axes = {
                info.base_index: info.dynamic_axis
                for info in self.kv_cache_view_infos
                if info.dynamic_axis is not None
            }
            for index, base in enumerate(self.kv_cache_bases):
                torch._dynamo.mark_dynamic(base, base_axes[index])
            logger.info(
                "[Dynamic KV] mark_dynamic(kv_cache_base, dim=%s) applied to %d "
                "deduped base(s); shape=%s",
                sorted(set(base_axes.values())),
                len(self.kv_cache_bases),
                tuple(self.kv_cache_bases[0].shape),
            )
        self.kv_caches = [kv_caches[name] for name in self.kv_cache_names]
        # The runner owns the cache storage until sizing finishes. Rebuild keys
        # on allocation so addresses are never matched across cache generations.
        self.kv_cache_allocations = {}
        for name, cache in zip(self.kv_cache_names, self.kv_caches, strict=True):
            if name not in self.shared_kv_cache_layers:
                self.kv_cache_allocations.setdefault(kv_cache_tensor_key(cache), name)
        self.kv_cache_block_axes = block_axes
        for layer_name, kv_cache in kv_caches.items():
            forward_context[layer_name].kv_cache = kv_cache

        if not use_device_tensor():
            # `mark_static_address` is last-write-wins on storage->name. Pin to
            # one canonical layer per pool so the runtime, the connector's host
            # buffers, and the runtime copy path address the same name (and the
            # same logical block_id space).
            for name, kv_cache in kv_caches.items():
                if name not in canonical:
                    continue
                self.compile_context.mark_static_address(kv_cache, name)

        return kv_caches

    def _allocate_aux_kv_caches(
        self,
        kv_cache_config: KVCacheConfig,
        kv_caches: dict[str, torch.Tensor],
        kv_cache_bases_by_layer: dict[str, torch.Tensor],
        kv_cache_view_infos: dict[str, KVCacheViewInfo],
        block_axes: dict[str, int],
    ) -> None:
        device = self.device if use_device_tensor() else "meta"
        num_blocks = kv_cache_config.num_blocks
        extent_of = kv_cache_extents(kv_cache_config)
        # Sized with the KV cache: the dynamic-KV resize reads their growth from
        # the compiled placement like any KV input's.
        dynamic_axis = 0 if dynamic_kv_enabled(self.vllm_config) else None
        tensors: dict[tuple, torch.Tensor] = {}
        ordinals: defaultdict[tuple, int] = defaultdict(int)
        aux_specs: dict[str, RBLNBlockAuxSpec] = {}
        forward_context = self.compilation_config.static_forward_context
        for layer_name, module in forward_context.items():
            get_aux_spec = getattr(module, "get_aux_cache_spec", None)
            if get_aux_spec is None or (spec := get_aux_spec(self.vllm_config)) is None:
                continue
            assert isinstance(spec, RBLNBlockAuxSpec), spec
            assert spec.owner in extent_of, f"{layer_name}: no owner {spec.owner}"
            if spec.verify_only and self.is_strict_kv_producer:
                # Strict KV producers skip allocating verification-only caches.
                continue
            shape = (num_blocks, *spec.block_shape)
            kind = (spec.owner, shape, spec.dtype)
            key = (extent_of[spec.owner], shape, spec.dtype, ordinals[kind])
            ordinals[kind] += 1
            if (cache := tensors.get(key)) is None:
                cache = torch.empty(shape, dtype=spec.dtype, device=device)
                if dynamic_axis is not None:
                    torch._dynamo.mark_dynamic(cache, dynamic_axis)
                tensors[key] = cache
            kv_caches[layer_name] = cache
            kv_cache_bases_by_layer[layer_name] = cache
            kv_cache_view_infos[layer_name] = KVCacheViewInfo(
                view_dtype=spec.dtype,
                view_shape=shape,
                permute_order=tuple(range(len(shape))),
                dynamic_axis=dynamic_axis,
            )
            block_axes[layer_name] = 0
            aux_specs[layer_name] = spec
        self.aux_kv_cache_specs = aux_specs
        if tensors:
            logger.info(
                "Block-aux KV caches: %d layers on %d tensors, %.3f GiB",
                len(aux_specs),
                len(tensors),
                sum(t.numel() * t.element_size() for t in tensors.values()) / 2**30,
            )
            if (
                dynamic_axis is None
                and self.cache_config.num_gpu_blocks_override is None
            ):
                # vllm sized num_blocks by the KV cache groups' pages alone; the
                # dynamic-KV resize counts these tensors.
                logger.warning(
                    "Block-aux KV caches are outside the KV cache memory budget; "
                    "size the block count for them (num_gpu_blocks_override)."
                )

    def maybe_add_kv_sharing_layers_to_kv_cache_groups(
        self, kv_cache_config: KVCacheConfig
    ) -> None:
        """
        Add layers that re-use KV cache to KV cache group of its target layer.
        Mapping of KV cache tensors happens in `initialize_kv_cache_tensors()`
        """
        if not self.shared_kv_cache_layers:
            # No cross-layer KV sharing, return
            return

        add_kv_sharing_layers_to_kv_cache_groups(
            self.shared_kv_cache_layers,
            kv_cache_config.kv_cache_groups,
            self.runner_only_attn_layers,
        )

        if self.cache_config.kv_sharing_fast_prefill:
            # In You Only Cache Once (https://arxiv.org/abs/2405.05254) or other
            # similar KV sharing setups, only the layers that generate KV caches
            # are involved in the prefill phase, enabling prefill to early exit.
            attn_layers = get_layers_from_vllm_config(self.vllm_config, Attention)
            for layer_name in reversed(attn_layers):
                if layer_name in self.shared_kv_cache_layers:
                    self.kv_sharing_fast_prefill_eligible_layers.add(layer_name)
                else:
                    break

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        """Initialize KV cache based on `kv_cache_config`."""
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self.replays_accepted_drafts = self.speculative_config is not None and any(
            isinstance(group.kv_cache_spec, MambaSpec)
            for group in kv_cache_config.kv_cache_groups
        )
        self.maybe_add_kv_sharing_layers_to_kv_cache_groups(kv_cache_config)
        self.initialize_attn_backend(kv_cache_config)
        # NOTE(RBLN): FP8 DSA scale stores silently drop writes past a KV block.
        if self.cache_config.cache_dtype.startswith("fp8"):
            for group in self._kv_cache_spec_attn_group_iterator():
                if group.backend is RBLNDeepseekV32IndexerBackend:
                    block_size = group.kv_cache_spec.block_size
                    if any(block_size % c for c in self.prefill_chunk_sizes):
                        raise ValueError(
                            "The FP8 DSA indexer scale cache requires block_size "
                            f"({block_size}) to be a multiple of every prefill "
                            "bucket; got "
                            f"prefill_chunk_size={self.prefill_chunk_sizes}. "
                            "A scale update cannot cross a KV block, even when "
                            "prefix or sub-block caching is disabled."
                        )
        # The kernel block size for all KV cache groups. For example, if
        # kv_cache_manager uses block_size 256 for a given group, but the attention
        # backends for that group only supports block_size 64, we will return
        # kernel_block_size 64 and split the 256-token-block to 4 blocks with 64
        # tokens each.
        kernel_block_sizes = prepare_kernel_block_sizes(
            kv_cache_config, self.attn_groups
        )
        self._kernel_block_sizes = kernel_block_sizes
        # Refuses a sub-block setting here rather than once warm-up is done.
        sub_block_size_in_use(
            enable_prefix_caching=self.cache_config.enable_prefix_caching,
            sub_block_cache=self.rbln_config.enable_sub_block_cache,
            block_size=self.cache_config.block_size,
            prefill_chunk_sizes=self.prefill_chunk_sizes,
            kv_cache_config=kv_cache_config,
            model_config=self.model_config,
            cache_dtype=self.cache_config.cache_dtype,
            sub_block_size=self.rbln_config.sub_block_size,
        )

        # create metadata builders
        self.initialize_metadata_builders(kv_cache_config, kernel_block_sizes)

        # Reinitialize need to after initialize_attn_backend
        self.may_reinitialize_input_batch(kv_cache_config, kernel_block_sizes)
        self.initialize_kv_cache_tensors(kv_cache_config, kernel_block_sizes)
        if self.aux_kv_cache_specs and has_kv_transfer_group():
            connectors = list(iter_kv_connectors(get_kv_transfer_group()))
            unsupported = [
                type(connector).__name__
                for connector in connectors
                if not isinstance(connector, SupportsBlockAuxKVCaches)
            ]
            if unsupported:
                raise NotImplementedError(
                    "Block-aux KV cache transfer is not supported by: "
                    f"{', '.join(unsupported)}. "
                    "Auxiliary caches must be transferred with their owners' blocks."
                )
            transferred_aux_specs = {
                name: spec
                for name, spec in self.aux_kv_cache_specs.items()
                if not spec.verify_only
            }
            for connector in connectors:
                connector.register_block_aux_kv_caches(transferred_aux_specs)

        self.cache_config.num_gpu_blocks = kv_cache_config.num_blocks
        self.cache_config.num_cpu_blocks = 0

        # Every tensor reports the whole allocation, not its own share of it.
        total_gb = (
            max((t.size for t in kv_cache_config.kv_cache_tensors), default=0) / 1024**3
        )
        logger.info(
            "KV cache initialized: blocks=%d, groups=%d, tensors=%d, total=%.3f GiB",
            kv_cache_config.num_blocks,
            len(kv_cache_config.kv_cache_groups),
            len(kv_cache_config.kv_cache_tensors),
            total_gb,
        )

    def register_kv_caches_with_connector(self) -> None:
        """Hand the KV caches the runner holds to the KV transfer connector.

        The worker drives this instead of `initialize_kv_cache`: a dynamic-KV
        resize replaces every tensor after warm-up, so the caches worth
        registering are the ones standing at that point. A connector may get a
        view rather than the runner's tensor, so it must not re-point one with
        `set_()`: the runner's tensor would stay on the old storage.
        """
        if not has_kv_transfer_group():
            return
        kv_transfer_group = get_kv_transfer_group()
        if self.cross_layers_kv_cache is not None:
            assert self.cross_layers_attn_backend is not None
            kv_transfer_group.register_cross_layers_kv_cache(
                self.cross_layers_kv_cache, self.cross_layers_attn_backend
            )
        else:
            # Every layer, in layer-index order: a token-level connector (LMCache)
            # addresses each layer through its own view, and RBLN NIXL registers
            # storage and picks one layer per buffer. The DSA indexer scale cache
            # stays flat for the kernels (no squeeze on a dynamic input); connectors
            # get it as [num_blocks, block_size, 1], like the other RBLN MLA caches.
            kv_transfer_group.register_kv_caches(
                {
                    name: cache.unsqueeze(-1) if cache.dim() == 2 else cache
                    for name, cache in zip(
                        self.kv_cache_names, self.kv_caches, strict=True
                    )
                }
            )

        kv_transfer_group.set_host_xfer_buffer_ops(self._copy_host_device_kv_blocks)

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        """
        Generates the KVCacheSpec by parsing the kv cache format from each
        Attention module in the static forward context.
        Returns:
            KVCacheSpec: A dictionary mapping layer names to their KV cache
            format. Layers that do not need KV cache are not included.
        """
        if self.vllm_config.is_mm_encoder_only:
            return {}
        kv_cache_spec: dict[str, KVCacheSpec] = {}
        layer_type = cast(type[Any], AttentionLayerBase)
        attn_layers = get_layers_from_vllm_config(self.vllm_config, layer_type)
        for layer_name, attn_module in attn_layers.items():
            if isinstance(attn_module, Attention) and (
                kv_tgt_layer := attn_module.kv_sharing_target_layer_name
            ):
                # The layer doesn't need its own KV cache and will use that of
                # the target layer. We skip creating a KVCacheSpec for it, so
                # that KV cache management logic will act as this layer does
                # not exist, and doesn't allocate KV cache for the layer. This
                # enables the memory saving of cross-layer kv sharing, allowing
                # a given amount of memory to accommodate longer context lengths
                # or enable more requests to be processed simultaneously.
                self.shared_kv_cache_layers[layer_name] = kv_tgt_layer
                continue
            # Skip modules that don't need KV cache (eg encoder-only attention)
            if spec := attn_module.get_kv_cache_spec(self.vllm_config):
                kv_cache_spec[layer_name] = spec

        return kv_cache_spec

    ####################################################################################################
    # Only RBLN-Specific Methods
    ####################################################################################################

    @property
    def uses_fixed_decode_window(self) -> bool:
        """Whether *every* decode step stages a num_spec_tokens + 1 query."""

        if self.speculative_config is None:
            return False
        # Not `use_eagle()`: that also covers dflash, whose `propose` ignores
        # `token_indices_to_sample` and reads the sampled slot off
        # `query_start_loc`, so the runner's back_pad correction never reaches
        # it and the window's padding would be drafted from. Reserving one
        # decode query length for it would also leave its qlen=1 graph out.
        return self.speculative_config.method in ("eagle", "eagle3", "mtp")

    @property
    def is_prefill(self) -> bool:
        """The step's prefill/decode classification, read off the scheduler
        output by step_is_prefill and stashed at the top of execute_model.

        The single source of truth for all graph/phase selection in the runner.
        Deriving it from input_batch instead would diverge across PP ranks under
        spec-decode -- num_tokens_no_spec is updated on the sampling path on the
        last PP rank but on the scheduler-output path on the others -- whereas
        every rank receives the same scheduler output. On the dummy path
        (_dummy_run, incl. the DP-idle execute_dummy_batch), it is stamped from
        the dummy's own phase instead of a scheduler output.
        """
        return self._is_prefill_step

    @is_prefill.setter
    def is_prefill(self, value: bool) -> None:
        # Sole write path for _is_prefill_step.
        self._is_prefill_step = value

    @property
    def use_async_spec_decode(self) -> bool:
        # NOTE(RBLN): with a drafter an async step sends the scheduler no
        # placeholders. It drafts and records its tokens once resolved, at the
        # start of the next step (_resolve_async_spec_step).
        return self.use_async_scheduling and self.speculative_config is not None

    @property
    def is_intermediate_chunked_prefill(self) -> bool:
        return self.is_prefill and bool(self.discard_request_mask[0])

    @property
    def use_wrapped_compute_logits(self) -> bool:
        return not self.is_pooling_model

    @property
    def is_ec_consumer_only(self) -> bool:
        """It receives encoder outputs through the EC connector instead of
        encoding them."""
        ec_config = self.vllm_config.ec_transfer_config
        return (
            ec_config is not None
            and ec_config.is_ec_consumer
            and not ec_config.is_ec_producer
        )

    def bind_kv_cache_to_metadata(
        self, attn_metadata: RBLNFlashAttentionMetadata | RBLNGDNAttentionMetadata
    ) -> None:
        attach_kv_cache_bindings(
            attn_metadata,
            self.kv_caches,
            self.kv_cache_bases,
            self.kv_cache_view_infos,
            kv_cache_positions=self.kv_cache_positions,
        )

    def kv_cache_forward_context_kwargs(self) -> dict[str, tuple[torch.Tensor, ...]]:
        return build_kv_cache_forward_context_kwargs(self.kv_cache_bases)

    def _determine_batch_execution_and_padding(
        self,
        num_reqs: int,
        num_tokens: int,
        is_idle: bool = False,
        pinned_num_tokens_padded: int | None = None,
    ) -> tuple[BatchDescriptor | None, BatchRoute, torch.Tensor | None]:
        """This step's padded batch (see v1/worker/dp_utils.py).

        Under DP the ranks have to land on one batch, so the decision goes through
        the collective; on a single rank there is nothing to agree with and no
        per-rank token counts to publish.
        """
        dp_size = self.parallel_config.data_parallel_size
        num_tokens_across_dp: torch.Tensor | None = None
        if dp_size == 1:
            batch_desc, route = determine_batch_execution_and_padding(
                cfg=self.shape_config,
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                is_prefill=self.is_prefill,
                status=None,
                pinned_num_tokens_padded=pinned_num_tokens_padded,
            )
        else:
            batch_desc, route, dp_status = coordinate_batch_across_dp(
                cfg=self.shape_config,
                dp_size=dp_size,
                dp_rank=self.parallel_config.data_parallel_rank,
                num_reqs=num_reqs,
                num_tokens=num_tokens,
                is_prefill=self.is_prefill,
                is_idle=is_idle,
                pinned_num_tokens_padded=pinned_num_tokens_padded,
            )
            # Published for the draft, which decides its own shapes from what the
            # ranks reported here rather than repeating the collective.
            self.dp_status = dp_status
            num_tokens_across_dp = dp_status.num_tokens_across_dp
        if batch_desc is None:
            logger.debug_once(
                "RBLN batch: dp_rank=%d route=%s -> nothing to run",
                self.parallel_config.data_parallel_rank,
                route.value,
            )
        else:
            logger.debug_once(
                "RBLN batch: dp_rank=%d route=%s prefill=%d idle=%d "
                "in=(num_reqs=%d query_len=%d) -> "
                "(num_reqs_padded=%d query_len=%d num_tokens_padded=%s)",
                self.parallel_config.data_parallel_rank,
                route.value,
                int(self.is_prefill),
                int(is_idle),
                num_reqs,
                num_tokens // num_reqs,
                batch_desc.num_reqs_padded,
                batch_desc.query_len,
                batch_desc.num_tokens_padded,
            )
        return batch_desc, route, num_tokens_across_dp

    def _update_kv_cache_base_bindings(
        self,
        kv_cache_bases_by_layer: dict[str, torch.Tensor],
        kv_cache_view_infos_by_layer: dict[str, KVCacheViewInfo],
        canonical_layers: set[str],
    ) -> None:
        if not kv_cache_view_infos_by_layer:
            self.kv_cache_bases = []
            self.kv_cache_view_infos = []
            return

        kv_cache_bases, kv_cache_view_infos = build_kv_cache_base_bindings(
            kv_cache_bases_by_layer,
            kv_cache_view_infos_by_layer,
            canonical_layers,
            layer_names=self.kv_cache_names,
        )
        # If no deduplication occurred (each layer has its own unique base),
        # the new system adds overhead without benefit — disable it.
        if len(kv_cache_bases) == len(kv_cache_view_infos):
            self.kv_cache_bases = []
            self.kv_cache_view_infos = []
            return
        self.kv_cache_bases = kv_cache_bases
        self.kv_cache_view_infos = kv_cache_view_infos

    def _make_weights_contiguous(self) -> None:
        """Force weights contiguous before weight-free compile, which hard-errors
        on non-contiguous CPU tensors. Covers parameters, buffers, and plain
        tensor attributes of the main model and, when present, the spec-decode
        drafter model."""

        def model_tensors(model: torch.nn.Module):
            yield from model.parameters()
            yield from model.buffers()
            for module in model.modules():
                for value in module.__dict__.values():
                    if isinstance(value, torch.Tensor):
                        yield value

        models = [self.model]
        if isinstance(self.drafter, DRAFT_MODEL_PROPOSERS):
            models.append(self.drafter.model)

        for model in models:
            for t in model_tensors(model):
                if not t.is_contiguous():
                    t.data = t.data.contiguous()

    @torch.inference_mode()
    def _warmup_sampler_decode_batches(self) -> None:
        """Warm the device rejection-sample op at the decode batch size it will see."""
        if (
            self.speculative_config is None
            or self.num_spec_tokens <= 0
            or self.is_pooling_model
            or not self.rbln_config.use_custom_sampler
        ):
            return

        num_spec = self.num_spec_tokens
        vocab_size = self.model_config.get_vocab_size()
        head_dtype = self.model_config.head_dtype
        # _sample pins the request axis to the per-PP-stage decode bound.
        batch_size = self.bucketing_manager.max_batch_size
        num_tokens = batch_size * num_spec
        num_draft_tokens = [num_spec] * batch_size
        draft_token_ids = torch.zeros(num_tokens, dtype=torch.int32, device=self.device)
        target_logits = torch.zeros(
            num_tokens, vocab_size, dtype=head_dtype, device=self.device
        )
        cu_num_draft_tokens = torch.arange(
            num_spec,
            num_tokens + 1,
            num_spec,
            dtype=torch.int32,
            device=self.device,
        )
        bonus_logits = torch.zeros(
            batch_size, vocab_size, dtype=head_dtype, device=self.device
        )
        dummy_sampling_metadata = SamplingMetadata(
            temperature=None,
            all_greedy=True,
            all_random=False,
            top_p=None,
            top_k=None,
            generators={},
            max_num_logprobs=None,
            no_penalties=True,
            prompt_token_ids=None,
            frequency_penalties=None,
            presence_penalties=None,
            repetition_penalties=None,
            output_token_ids=[],
            allowed_token_ids_mask=None,
            bad_words_token_ids={},
            logitsprocs=LogitsProcessors(),
            spec_token_ids=[[] for _ in range(batch_size)],
        )

        variants: list[tuple[dict, SamplingMetadata]] = []
        # int32, as the bonus sampler's ops return it.
        bonus_token_ids = torch.zeros(
            batch_size, 1, dtype=torch.int32, device=self.device
        )

        logger.info("Warm-up: rejection sampler (decode_batch=%d)", batch_size)
        # One graph per top_k/top_p None-pattern (the sampler's WARM_UP_CONFIGS)
        # plus the one fed bonus token ids (logprobs).
        variants.append(({"bonus_token_ids": bonus_token_ids}, dummy_sampling_metadata))
        # One identity plan per k.
        state = self.rejection_sampler.penalty_state
        fused_shape = torch.Size((batch_size * (num_spec + 1), vocab_size))
        fused_plans = (
            [
                state.identity_plan(fused_shape, self.device, k)
                for k in state.k_buckets(fused_shape)
            ]
            if state is not None and supports_vocab(vocab_size)
            else []
        )
        window_variants: list[tuple[dict, SamplingMetadata]] = []
        for config in WARM_UP_CONFIGS:
            metadata = dataclasses.replace(
                dummy_sampling_metadata,
                all_greedy=config["all_greedy"],
                all_random=config["all_random"],
                temperature=None
                if config["all_greedy"]
                else torch.ones(batch_size, dtype=torch.float32, device=self.device),
                top_p=_dummy_tensor_view(
                    self.input_batch.top_p, batch_size, config.get("top_p")
                ),
                top_k=_dummy_tensor_view(
                    self.input_batch.top_k, batch_size, config.get("top_k")
                ),
            )
            variants.append(({"bonus_logits": bonus_logits}, metadata))
            window_variants.append((config, metadata))
            if (metadata.top_p, metadata.top_k) == (None, None):
                # A plan fills unused filters, so these two configs cover it.
                variants.extend(
                    ({"bonus_logits": bonus_logits, "penalty": plan}, metadata)
                    for plan in fused_plans
                )

            if batch_size > 1 and (metadata.top_p, metadata.top_k) != (None, None):
                # A batch below the bound arrives through `_pad_rows`'s torch.cat,
                # not a buffer view.
                variants.append(
                    (
                        {"bonus_logits": bonus_logits},
                        _pad_sampling_metadata(
                            dataclasses.replace(
                                metadata,
                                top_p=_pad_rows(metadata.top_p, batch_size - 1),
                                top_k=_pad_rows(metadata.top_k, batch_size - 1),
                            ),
                            batch_size,
                        ),
                    )
                )
        # Random bonus sampling needs the largest workspace. Warm it first for reuse.
        variants.sort(key=lambda variant: variant[1].all_greedy)
        # Synthetic mode feeds one more input, i.e. a distinct compiled variant.
        for bonus_kwargs, sampling_metadata in variants:
            self.rejection_sampler.impl.rejection_sample(
                draft_token_ids,
                num_draft_tokens,
                num_spec,
                cu_num_draft_tokens,
                None,
                target_logits,
                bonus_kwargs.get("bonus_token_ids"),
                sampling_metadata,
                synthetic_mode=self.rejection_sampler.synthetic_mode,
                synthetic_conditional_rates=(
                    self.rejection_sampler.synthetic_conditional_rates
                ),
                bonus_logits=bonus_kwargs.get("bonus_logits"),
                penalty=bonus_kwargs.get("penalty"),
            )

        if self.rejection_sampler.synthetic_mode:
            return
        # Logits in decode windows take one graph per top_k/top_p None-pattern. It
        # reads the sampling parameters from the batch's host copy, empty here.
        input_batch = self.input_batch
        window_logits = torch.zeros(fused_shape, dtype=head_dtype, device=self.device)
        host_draft_token_ids = torch.zeros(num_tokens, dtype=torch.int32)
        for config, sampling_metadata in window_variants:
            input_batch.temperature_cpu_tensor.fill_(config["temperature"])
            input_batch.top_p_cpu_tensor.fill_(config.get("top_p", 1.0))
            input_batch.top_k_cpu_tensor.fill_(config.get("top_k", vocab_size))
            self.rejection_sampler.impl.rejection_sample_windowed(
                host_draft_token_ids,
                num_draft_tokens,
                window_logits,
                sampling_metadata,
                input_batch,
            )

    def decode_graph_shapes(self) -> list[tuple[int, int, int | None]]:
        """(num_reqs, query_len, num_tokens_padded_override) per decode graph.

        Warm-up runs one dummy per entry and the KV-cache estimate reserves one
        command-stream buffer per entry.

        Empty on a strict KV producer: every step it runs is a prefill step, so
        a decode runtime would only hold a buffer the KV cache can have instead.
        """
        if self.is_strict_kv_producer:
            return []

        query_lens = [1]
        if self.speculative_config:
            spec_query_len = self.speculative_config.num_speculative_tokens + 1
            query_lens = (
                [spec_query_len]
                if self.uses_fixed_decode_window
                else [1, spec_query_len]
            )
        shapes: list[tuple[int, int, int | None]] = [
            (num_req, query_len, None)
            for num_req in self.bucketing_manager.decode_batch_buckets
            for query_len in query_lens
        ]

        if self.specialized_moe_decode:
            # NOTE(RBLN): Compile decode graphs with prefill-sized padding to
            # cover the DP-asymmetric case (this rank decoding while another
            # rank prefills). Warm-up is symmetric, so it cannot reach those
            # shapes on its own: it pins the token dimension the ANY_PREFILL
            # and QLEN_ASYM routes would ask for, which the small-bucket decode
            # graphs above cannot satisfy.
            num_req = self.bucketing_manager.decode_batch_buckets[-1]
            shapes += [
                (num_req, query_len, self.max_num_tokens) for query_len in query_lens
            ]
            if self.speculative_config and not self.uses_fixed_decode_window:
                # Cover DP-asymmetric decode where a peer runs spec decode.
                spec_query_len = self.speculative_config.num_speculative_tokens + 1
                shapes.append((num_req, 1, num_req * spec_query_len))
        return shapes

    def run_model_graphs(self) -> None:
        """Every model graph once, at the shapes serving will ask for."""
        for chunk in self.prefill_chunk_sizes:
            self._dummy_run(1, chunk, True)
        for num_reqs, query_len, override in self.decode_graph_shapes():
            self._dummy_run(
                num_reqs, query_len, False, num_tokens_padded_override=override
            )

    def warmup_model(self) -> None:
        # NOTE(RBLN): Warm-up must not route through execute_model() while a
        # KV transfer group exists: the KV-connector mixin asserts
        # scheduler_output.kv_connector_metadata is not None, and only the
        # scheduler-side connector can build that metadata. _dummy_run calls
        # the model directly, bypassing the connector lifecycle entirely.
        logger.info("Compile and warming up model.")

        extra_hash_factors: dict[str, object] = {}
        if self.supports_mm_inputs:
            buckets = cast(SupportsRBLNMultiModal, self.model).mm_encoder_patch_buckets
            if buckets:
                extra_hash_factors["mm_encoder_patch_buckets"] = buckets
        sig = mega_cache.config_signature(
            self.vllm_config, extra_hash_factors=extra_hash_factors
        )
        mega_cache.load(self.model_config.model, sig)
        with set_compile_stage("warmup"), self.offload_context():
            if not self.vllm_config.is_mm_encoder_only:
                self.run_model_graphs()

                # NOTE(RBLN): the sampler and the rejection sampler are built on
                # the last PP rank only, so no other rank has anything to warm up here.
                if get_pp_group().is_last_rank:
                    # A strict producer admits one request per step, since every
                    # step it runs is a prefill, so warm-up samples at that width.
                    batch_buckets = (
                        [1]
                        if self.is_strict_kv_producer
                        else self.bucketing_manager.batch_buckets
                    )
                    # 4-1. sampler
                    if not self.is_pooling_model:
                        for size in batch_buckets:
                            self._dummy_sampler_run(size)

                    # 4-2. rejection sampler -- a producer verifies no drafts.
                    if not self.is_strict_kv_producer:
                        self._warmup_sampler_decode_batches()

                # 5. specdec (medusa)
                if isinstance(self.drafter, RBLNMedusaProposer):
                    self.drafter.dummy_run()

            # 6. multimodal encoder
            self._warmup_mm_encoder()

        mega_cache.save(self.model_config.model, sig)

    def _copy_host_device_kv_blocks(
        self,
        src_kv_caches: dict[str, torch.Tensor],
        dst_kv_caches: dict[str, torch.Tensor],
        src_block_ids: list[int],
        dst_block_ids: list[int],
        direction: Literal["h2d", "d2h"],
    ) -> None:
        """The connector's `CopyBlocksOp`, reading the block axes at call time.
        A dynamic-KV reallocation replaces the dict, which a bound one would
        keep a dead reference to."""
        copy_host_device_kv_blocks(
            src_kv_caches,
            dst_kv_caches,
            src_block_ids,
            dst_block_ids,
            direction,
            block_axes=self.kv_cache_block_axes,
        )

    def _copy_kv_cache_blocks(self, copies: list[KVCacheBlockCopy]) -> None:
        """Upstream's copy-on-write of a block a partial prefix hit privatizes.

        A copy names a block, not its group, and every group indexes the one
        block pool, so each cache copies the page; a page another group owns is
        unused by its own group there.
        """
        assert use_device_tensor()
        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        seen: set[int] = set()
        for layer_name, kv_cache in zip(
            self.kv_cache_names, self.kv_caches, strict=True
        ):
            if kv_cache.data_ptr() in seen:
                continue
            seen.add(kv_cache.data_ptr())
            axis = self.kv_cache_block_axes[layer_name]
            for block_copy in copies:
                dsts.append(kv_cache.select(axis, block_copy.dst_block_id))
                srcs.append(kv_cache.select(axis, block_copy.src_block_id))
        torch._foreach_copy_(dsts, srcs)

    def _kv_cache_head_inner_layers(
        self, kv_cache_config: KVCacheConfig
    ) -> dict[str, int]:
        """Blocks-first attention layers using the explicit token-major cache view."""
        if (
            self.rbln_config.use_custom_kernel
            or os.environ.get("RBLN_TMP_KV_HEAD_INNER", "1") != "1"
        ):
            return {}
        # rebel-compiler's attention converter reads the same flag (default off)
        # to accept the token-major cache: set it before anything compiles.
        os.environ["RBLN_TMP_KV_HEAD_INNER"] = "1"
        shards = 1 if os.environ.get("RBLN_EXP_REBEL_CHIPLET_MODE") == "0" else 4
        layers: dict[str, int] = {}
        for group in kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            if not isinstance(spec, AttentionSpec) or self.model_config.use_mla:
                continue
            heads = spec.num_kv_heads
            if isinstance(spec, RBLNSlidingWindowSpec) or spec.dtype not in (
                torch.bfloat16,
                torch.float16,
            ):
                continue
            if heads % shards != 0:
                continue
            if isinstance(spec, SlidingWindowSpec) or heads == shards:
                for name in group.layer_names:
                    layers[name] = shards
        if layers:
            logger.info(
                "[head-inner] %d KV cache layer(s) use [NB, 2, S, H, D], R=%d",
                len(layers),
                shards,
            )
        return layers

    def _process_kv_cache_copy_ops(
        self,
        copy_ops: list[KVCacheCopyOp],
    ) -> None:
        if not use_device_tensor():
            # NOTE(RBLN): The runtime KV-copy interface is no longer actively maintained
            # in this path (--model-impl vllm).
            for op in copy_ops:
                runtime = self.runtime_holder[0]
                runtime._copy_kv_cache(op.src_block_id, op.dst_block_id, op.num_tokens)
            return

        dsts: list[torch.Tensor] = []
        srcs: list[torch.Tensor] = []
        for op in copy_ops:
            group = self.kv_cache_config.kv_cache_groups[op.group_id]
            layer_names = set(group.layer_names)
            src = op.src_block_id
            dst = op.dst_block_id
            nt = op.num_tokens
            per_block = (
                group.kv_cache_spec.block_size // self._kernel_block_sizes[op.group_id]
            )
            for layer_name, kv_cache in zip(
                self.kv_cache_names, self.kv_caches, strict=True
            ):
                if layer_name not in layer_names:
                    continue
                if per_block > 1:
                    # The op names a manager block, which this view holds as
                    # per_block kernel blocks: copy all of them. An eager copy is
                    # placed in the bound view's layout, which need not be the one
                    # the window kernel writes; only a whole block is the same
                    # bytes in both. Rows past the prefix are rewritten before use.
                    axis = self.kv_cache_block_axes[layer_name]
                    dsts.append(kv_cache.narrow(axis, dst * per_block, per_block))
                    srcs.append(kv_cache.narrow(axis, src * per_block, per_block))
                    continue
                # An MLA-family cache is blocks-first whatever the kernel, and
                # the indexer scale one has no axis after its tokens.
                if self.model_config.use_mla:
                    dsts.append(kv_cache[dst, :nt])
                    srcs.append(kv_cache[src, :nt])
                else:
                    axis = self.kv_cache_block_axes[layer_name]
                    rows = (
                        slice(None)
                        if layer_name in self.kv_cache_whole_block_copy
                        else slice(nt)
                    )
                    if layer_name in self.kv_cache_head_inner:
                        dsts.append(kv_cache.select(axis, dst)[:, rows, :, :])
                        srcs.append(kv_cache.select(axis, src)[:, rows, :, :])
                        continue
                    dsts.append(kv_cache.select(axis, dst)[..., rows, :])
                    srcs.append(kv_cache.select(axis, src)[..., rows, :])
        torch._foreach_copy_(dsts, srcs)


def _dummy_tensor_view(
    buffer: torch.Tensor, num_reqs: int, value: int | float | None
) -> torch.Tensor | None:
    """A view of the persistent buffer, as a real step feeds"""
    if value is None:
        return None
    view = buffer[:num_reqs]
    view.fill_(value)
    return view


def _pad_rows(t: torch.Tensor | None, bucket: int) -> torch.Tensor | None:
    """Size `t` to `bucket` rows, reusing its storage when it already has them.

    Reuse keeps the sampler graph's input address fixed across steps. The result
    aliases `t`: read it, do not write to it.
    """
    if t is None:
        return None
    n = t.shape[0]
    if n == bucket:
        return t
    if n > bucket:
        return t[:bucket]
    pad = t[-1:].expand(bucket - n, *t.shape[1:])
    return torch.cat([t, pad], dim=0)


def _compose_sampler_indices(
    md: SpecDecodeMetadata, logits_indices: torch.Tensor
) -> SpecDecodeMetadata:
    """Point the sampler's target and bonus rows at the model's logits directly.

    `md` indexes the rows `logits_indices` would have gathered; the composed
    indices select the same rows from the ungathered logits. `logits_indices`
    itself is kept for the logprobs path, which still reads the gathered rows."""
    return dataclasses.replace(
        md,
        target_logits_indices=logits_indices[md.target_logits_indices],
        bonus_logits_indices=logits_indices[md.bonus_logits_indices],
    )


def _pad_spec_decode_metadata(
    md: SpecDecodeMetadata, bucket: int
) -> SpecDecodeMetadata:
    """Pin the request axis the sampler's graphs are compiled for.

    The rejection-sample op sizes its buffers from `len(num_draft_tokens)` and the
    bonus logits carry one row per request, so the per-step request count recompiles
    those graphs as requests finish. Padded rows draft nothing, so `max_spec_len` and
    `sum(num_draft_tokens)` are unchanged and the op's packed layout still holds --
    which is also why `target_logits_indices` stays packed: the op requires
    `reshaped_target_probs[:N] = target_probs` with N == sum(num_draft_tokens).
    """
    pad = bucket - len(md.num_draft_tokens)
    if pad <= 0:
        return md
    return dataclasses.replace(
        md,
        num_draft_tokens=md.num_draft_tokens + [0] * pad,
        cu_num_draft_tokens=_pad_rows(md.cu_num_draft_tokens, bucket),
        cu_num_sampled_tokens=_pad_rows(md.cu_num_sampled_tokens, bucket),
        bonus_logits_indices=_pad_rows(md.bonus_logits_indices, bucket),
    )


def _pad_sampling_metadata(md: SamplingMetadata, bucket: int) -> SamplingMetadata:
    def _pad_list(lst):
        if not lst:
            return lst
        return lst + [[] for _ in range(bucket - len(lst))]

    kwargs = dict(
        temperature=_pad_rows(md.temperature, bucket),
        top_p=_pad_rows(md.top_p, bucket),
        top_k=_pad_rows(md.top_k, bucket),
        allowed_token_ids_mask=_pad_rows(md.allowed_token_ids_mask, bucket),
    )
    if not md.no_penalties:
        kwargs.update(
            frequency_penalties=_pad_rows(md.frequency_penalties, bucket),
            presence_penalties=_pad_rows(md.presence_penalties, bucket),
            repetition_penalties=_pad_rows(md.repetition_penalties, bucket),
            prompt_token_ids=_pad_rows(md.prompt_token_ids, bucket),
            output_token_ids=_pad_list(md.output_token_ids),
        )
    if md.spec_token_ids:
        kwargs["spec_token_ids"] = _pad_list(md.spec_token_ids)

    return dataclasses.replace(md, **kwargs)


def _depad_sampler_output(out: SamplerOutput, num_reqs: int) -> SamplerOutput:
    lp = out.logprobs_tensors
    if lp is not None:
        num_logprob_rows = num_reqs * out.sampled_token_ids.shape[1]
        lp = LogprobsTensors(
            lp.logprob_token_ids[:num_logprob_rows],
            lp.logprobs[:num_logprob_rows],
            lp.selected_token_ranks[:num_logprob_rows],
        )
    return SamplerOutput(
        sampled_token_ids=out.sampled_token_ids[:num_reqs],
        logprobs_tensors=lp,
    )
