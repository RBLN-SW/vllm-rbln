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

import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
import vllm.envs as envs
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.model_executor.models.interfaces import supports_transcription
from vllm.tasks import SupportedTask
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import kv_cache_dtype_str_to_dtype
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheSpec
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    ECConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.watermarking.factory import create_watermarker
from vllm.v1.worker.cpu.block_table import CPUBlockTables
from vllm.v1.worker.cpu.ec_connector import ECConnector, get_ec_connector
from vllm.v1.worker.cpu.encoder_cache import EncoderCache
from vllm.v1.worker.cpu.input_batch import BatchReqState, InputBuffers
from vllm.v1.worker.cpu.lora_utils import NO_LORA_ID, LoraState
from vllm.v1.worker.cpu.pooling_runner import PoolingRunner
from vllm.v1.worker.cpu.standalone_model_runner import sort_batch_req_ids
from vllm.v1.worker.cpu.structured_outputs import CPUStructuredOutputsWorker
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.utils import get_uniform_decode_token_count, raise_if_nan_logits

from vllm_rbln.logger import init_logger
from vllm_rbln.utils.optimum.block_size import get_attn_block_size
from vllm_rbln.utils.optimum.bucket import get_sampler_bucket_sizes, select_bucket_size
from vllm_rbln.v1.metrics.performance import (
    PerformanceContext,
    Phase,
    get_performance_context,
    metrics_enabled,
)
from vllm_rbln.v1.worker.optimum_cpu_ops import (
    get_logits_indices,
    post_update,
    prepare_pos_seq_lens,
)
from vllm_rbln.v1.worker.optimum_input_batch import InputBatch
from vllm_rbln.v1.worker.optimum_input_buffers import GraphInputBuffers
from vllm_rbln.v1.worker.optimum_model_state import OptimumModelState
from vllm_rbln.v1.worker.sample.rbln_sampler import RBLNSampler
from vllm_rbln.v1.worker.sample.sampler import Sampler
from vllm_rbln.v1.worker.sample.watermark import WatermarkSampler
from vllm_rbln.v1.worker.states import RequestState

if TYPE_CHECKING:
    from optimum.rbln.transformers.models.decoderonly.configuration_lora import (
        RBLNLoRAAdapterConfig,
    )
    from optimum.rbln.transformers.models.decoderonly.modeling_decoderonly import (
        RBLNDecoderOnlyModelForCausalLM,
    )
    from vllm.lora.request import LoRARequest
    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import GrammarOutput
    from vllm.v1.worker.cpu.input_batch import InputBatch as CPUInputBatch
    from vllm.v1.worker.cpu.states import CPURequestState

    from vllm_rbln.config import OptimumRBLNConfig
    from vllm_rbln.model_executor.models.optimum.model_base import (
        RBLNOptimumDecoderMixin,
        RBLNOptimumPrefixCacheMixin,
    )
    from vllm_rbln.model_executor.models.optimum.model_input import ModelInputForRBLN
    from vllm_rbln.v1.core.optimum_scheduler import RBLNSchedulerOutput

logger = init_logger(__name__)


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    hidden_states: torch.Tensor
    ec_connector_output: ECConnectorOutput | None


class RBLNOptimumModelRunner:
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.scheduler_config = vllm_config.scheduler_config
        self.lora_config = vllm_config.lora_config

        self.device = device
        self.model: torch.nn.Module
        self.model_state: OptimumModelState
        self.sampler: Sampler
        self._sampler_bucket_sizes: tuple[int, ...] = ()
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.is_encoder_decoder = self.model_config.is_encoder_decoder
        self.pooling_runner: PoolingRunner | None = None
        self.structured_outputs_worker: CPUStructuredOutputsWorker | None = None
        self.encoder_cache: EncoderCache | None = None
        self.ec_connector: ECConnector
        self.execute_model_state: ExecuteModelState | None = None
        self._padded_logits_buffer: torch.Tensor | None = None
        self._metrics_ctx: PerformanceContext | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.decode_query_len = 1
        self.sort_batch_by_length = False
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        self._lora_model: RBLNDecoderOnlyModelForCausalLM | None = None
        self._lora_adapters: dict[int, RBLNLoRAAdapterConfig] = {}

        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            vocab_size=self.vocab_size,
            device=self.device,
        )
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=device,
        )
        block_size = get_attn_block_size(vllm_config)
        self.block_tables: CPUBlockTables | None = None
        if self.cache_config.enable_prefix_caching:
            # Match the width of the prefix cache manager's outer block table.
            num_blocks = self.max_model_len // block_size
            self.request_block_tables = torch.empty(
                (self.max_num_reqs, num_blocks), dtype=torch.int16, device=device
            )
        else:
            num_blocks = cdiv(self.max_model_len, block_size)
            self.block_tables = CPUBlockTables(
                block_sizes=[block_size],
                max_num_reqs=self.max_num_reqs,
                max_num_batched_tokens=self.max_num_tokens,
                max_num_blocks_per_group=[num_blocks],
                device=device,
                slot_mapping_enabled=[False],
            )
        self.model_graph_input_buffers = GraphInputBuffers(
            self.max_num_reqs,
            num_blocks,
            device,
            enable_lora=self.lora_config is not None,
        )
        self.request_cache_slot_ids = torch.empty(
            self.max_num_reqs, dtype=torch.int16, device=device
        )

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(self, *, model: torch.nn.Module | None = None) -> None:
        if not self.is_pooling_model and self.model_config.use_fp64_gumbel:
            raise NotImplementedError("Optimum does not support FP64 Gumbel sampling.")

        from vllm_rbln.model_executor.models.optimum.model_base import (
            RBLNOptimumMultimodalMixin,
        )

        if model is None:
            from vllm_rbln.model_executor.model_loader.rbln_model_loader import (
                get_optimum_model,
            )

            with set_current_vllm_config(self.vllm_config, check_compile=False):
                model = get_optimum_model(vllm_config=self.vllm_config)

        self.model = model
        compiled_model = getattr(model, "model", None)
        compiled_config = getattr(compiled_model, "rbln_config", None)
        requires_batch_sort = bool(
            getattr(compiled_config, "requires_batch_sort", False)
        )
        if isinstance(model, RBLNOptimumMultimodalMixin) and (
            not self.is_pooling_model or self.lora_config is not None
        ):
            # Optimum multimodal wrappers expose a separate language graph.
            compiled_model = model.get_language_model()
            compiled_config = compiled_model.rbln_config
            requires_batch_sort |= bool(
                getattr(compiled_config, "requires_batch_sort", False)
            )
        self._load_lora_model(compiled_model)

        self.encoder_cache = (
            EncoderCache()
            if (self.is_encoder_decoder and supports_transcription(model))
            or isinstance(model, RBLNOptimumMultimodalMixin)
            else None
        )
        self.ec_connector = get_ec_connector(self.vllm_config, self.encoder_cache)
        self.model_state = OptimumModelState(
            self.vllm_config, self.model, self.encoder_cache, self.device
        )

        # Built for a pooling model too, as upstream's runner does: it refuses
        # custom processors there.
        custom_logits_processors = build_custom_logits_processors(
            self.vllm_config,
            # Read by field name: RBLN's has upstream's, but no `.gpu`.
            self.req_states,  # type: ignore[arg-type]
            self.is_pooling_model,
            self.model_config.logits_processors or (),
        )
        if self.is_pooling_model:
            self.pooling_runner = PoolingRunner(model, self.vllm_config)
            return

        self.sort_batch_by_length = requires_batch_sort
        rbln_config: OptimumRBLNConfig = self.vllm_config.additional_config
        sampler_args = (
            self.max_num_reqs,
            self.vocab_size,
            self.device,
            self.req_states,
        )
        sampler_kwargs: dict[str, Any] = dict(
            custom_logits_processors=custom_logits_processors,
            logprobs_mode=self.model_config.logprobs_mode,
        )
        if (wm_config := self.vllm_config.watermark_config) is not None:
            assert not rbln_config.use_custom_sampler  # refused at start-up
            self.sampler = WatermarkSampler(
                create_watermarker(wm_config),
                *sampler_args,
                deduplicate_contexts=wm_config.deduplicate_contexts,
                deduplicate_contexts_max_history=(
                    wm_config.deduplicate_contexts_max_history
                ),
                **sampler_kwargs,
            )
        elif rbln_config.use_custom_sampler:
            self.sampler = RBLNSampler(
                *sampler_args,
                fused_sampling=rbln_config.use_fused_sampling,
                **sampler_kwargs,
            )
        else:
            self.sampler = Sampler(*sampler_args, **sampler_kwargs)
        self.structured_outputs_worker = CPUStructuredOutputsWorker(
            max_num_logits=self.max_num_reqs * self.decode_query_len,
            vocab_size=self.vocab_size,
            device=self.device,
            mask_stride=self.decode_query_len,
        )
        if isinstance(self.sampler, RBLNSampler):
            decoder_batch_sizes = getattr(model, "decoder_batch_sizes", None)
            self._sampler_bucket_sizes = tuple(
                get_sampler_bucket_sizes(self.max_num_reqs)
                if decoder_batch_sizes is None
                else sorted({1, *decoder_batch_sizes})
            )
            self._padded_logits_buffer = torch.empty(
                (self._sampler_bucket_sizes[-1], self.vocab_size),
                dtype=self.model_config.dtype,
                device=self.device,
            )
            num_buckets = 1 + sum(
                size < self.max_num_reqs for size in self._sampler_bucket_sizes[:-1]
            )
            # Top-k/top-p compiles once per (top-k, top-p) None/tensor combination.
            max_variants_per_frame = 4 * num_buckets
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit, max_variants_per_frame
            )
            torch._dynamo.config.accumulated_recompile_limit = max(
                torch._dynamo.config.accumulated_recompile_limit,
                max_variants_per_frame,
            )

    def _load_lora_model(self, model: "RBLNDecoderOnlyModelForCausalLM | None") -> None:
        compiled_config = getattr(model, "rbln_config", None)
        compiled_lora = (
            getattr(compiled_config, "lora_config", None)
            if getattr(compiled_config, "use_lora", False) is True
            else None
        )
        if compiled_lora is None:
            if self.lora_config is not None:
                raise ValueError(
                    "Optimum LoRA requires a model compiled with adapters."
                )
            return
        if self.lora_config is None:
            raise ValueError("Enable LoRA to use this compiled Optimum model.")

        adapters = {
            adapter.lora_int_id: adapter
            for adapter in compiled_lora.adapters
            if adapter.lora_int_id != NO_LORA_ID
        }
        if self.cache_config.enable_prefix_caching:
            adapter_keys = {
                (adapter.lora_name, Path(adapter.lora_path))
                for adapter in adapters.values()
            }
            if len(adapter_keys) != len(adapters):
                raise ValueError(
                    "Prefix caching requires a unique name and path "
                    "for each LoRA adapter."
                )
        self._lora_model = model
        self._lora_adapters = adapters

    def get_model(self) -> torch.nn.Module:
        return self.model

    def list_loras(self) -> set[int]:
        return set(self._lora_adapters)

    def validate_lora_request(self, lora_request: "LoRARequest") -> None:
        adapter = self._lora_adapters.get(lora_request.lora_int_id)
        if (
            adapter is None
            or adapter.lora_name != lora_request.lora_name
            or Path(adapter.lora_path) != Path(lora_request.lora_path)
        ):
            raise ValueError(
                f"LoRA {lora_request.lora_name!r} (ID {lora_request.lora_int_id}) "
                "must match an adapter compiled into the Optimum model by ID, "
                "name, and path."
            )
        if lora_request.load_inplace:
            raise NotImplementedError(
                "Optimum LoRA adapters are fixed at compile time."
            )

    @property
    def is_ec_producer_only(self) -> bool:
        from vllm_rbln.model_executor.models.optimum.ec_disaggregation import (
            is_ec_producer_only,
        )

        return is_ec_producer_only(self.vllm_config)

    def get_kv_cache_spec(self) -> dict[str, KVCacheSpec]:
        parallel_config = self.vllm_config.parallel_config
        head_size = self.model_config.get_head_size()
        num_layers = self.model_config.get_num_layers(parallel_config)
        num_kv_heads = self.model_config.get_num_kv_heads(parallel_config)
        dtype = kv_cache_dtype_str_to_dtype(
            self.cache_config.cache_dtype, self.model_config
        )
        return {
            str(layer_idx): FullAttentionSpec(
                block_size=self.cache_config.block_size,
                num_kv_heads=num_kv_heads,
                head_size=head_size,
                dtype=dtype,
            )
            for layer_idx in range(num_layers)
        }

    @torch.inference_mode()
    def dummy_sampler_run(self) -> None:
        if (
            self.model_config.runner_type != "generate"
            or not isinstance(self.sampler, RBLNSampler)
            or self.req_states.num_reqs
        ):
            return

        if self.model_config.logprobs_mode in PROCESSED_LOGPROBS_MODES:
            return

        for bucket_size in self._sampler_bucket_sizes:
            logits = torch.zeros(
                (bucket_size, self.vocab_size),
                dtype=self.model_config.dtype,
                device=self.device,
            )
            self.sampler.warm_up(logits)
            if bucket_size >= self.max_num_reqs:
                break

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        if self.pooling_runner is not None:
            self.pooling_runner.release_late_interaction_query_cache(query_keys)

    def _remove_request(self, req_id: str) -> bool:
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        if self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        self.model_state.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        if self.pooling_runner is not None:
            self.pooling_runner.on_requests_finished(finished_req_ids)
        preempted_req_ids = scheduler_output.preempted_req_ids
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        sampler_admitted = False
        for new_req_data in scheduler_output.scheduled_new_reqs:
            req_id = new_req_data.req_id
            sampling_params = new_req_data.sampling_params
            if new_req_data.lora_request is not None:
                self.validate_lora_request(new_req_data.lora_request)
            if new_req_data.mm_features and self.encoder_cache is None:
                raise NotImplementedError(
                    "Multimodal inputs require an encoder cache in Optimum V2."
                )

            # A reused request ID needs a fresh state for the new prefill tokens.
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
            )
            req_index = self.req_states.req_id_to_index[req_id]
            if self.pooling_runner is not None:
                assert new_req_data.pooling_params is not None
                self.pooling_runner.add_request(
                    req_id,
                    req_index,
                    new_req_data.pooling_params,
                    new_req_data.prompt_token_ids,
                )
            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)
                self.model_state.add_request(req_index, new_req_data)
            if self.block_tables is not None and new_req_data.block_ids:
                self.block_tables.append_block_ids(
                    req_index, new_req_data.block_ids, overwrite=True
                )
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)
            if sampling_params is not None:
                self.sampler.add_request(req_index, sampling_params)
                sampler_admitted = True
        if sampler_admitted:
            self.sampler.apply_staged_writes()

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        for req_id, num_computed_tokens, req_new_block_ids in zip(
            reqs.req_ids, reqs.num_computed_tokens, reqs.new_block_ids
        ):
            req_index = self.req_states.req_id_to_index[req_id]
            num_computed_tokens_np[req_index] = num_computed_tokens
            if self.block_tables is not None and req_new_block_ids:
                self.block_tables.append_block_ids(
                    req_index, req_new_block_ids, overwrite=False
                )

        np.minimum(
            self.req_states.num_computed_tokens_np,
            self.req_states.prefill_len.np,
            out=self.req_states.num_computed_prefill_tokens,
        )

    def gather_batch_req_state(
        self, scheduler_output: SchedulerOutput, dummy_run: bool
    ) -> tuple[BatchReqState | None, int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len = max(scheduler_output.num_scheduled_tokens.values())

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, decode_graph_eligible=True
            )

        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(num_tokens_per_req, self.decode_query_len)
        if self.sort_batch_by_length and num_reqs > 1:
            req_indices = [
                self.req_states.req_id_to_index[req_id] for req_id in req_ids
            ]
            if np.all(
                self.req_states.num_computed_prefill_tokens[req_indices]
                >= self.req_states.prefill_len.np[req_indices]
            ):
                total_len = self.req_states.total_len.np
                req_ids.sort(
                    key=lambda req_id: total_len[
                        self.req_states.req_id_to_index[req_id]
                    ],
                    reverse=True,
                )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
        max_seq_len_np = None

        prefill_runs_as_decode_np = None
        decode_graph_eligible = not has_prefill
        if has_prefill:
            # One new prompt token over existing context runs as a decode.
            num_new_tokens = num_scheduled_tokens
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
            decode_graph_eligible = bool(
                (prefill_runs_as_decode_np | ~is_prefilling_np).all()
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        return batch_state, get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )

    def prepare_inputs(
        self,
        batch_req_state: BatchReqState,
    ) -> InputBatch:
        num_tokens = batch_req_state.num_tokens
        assert num_tokens > 0
        req_ids = batch_req_state.req_ids
        num_reqs = len(req_ids)
        num_scheduled_tokens = batch_req_state.num_scheduled_tokens
        if batch_req_state.has_prefill and num_reqs != 1:
            raise NotImplementedError("Prefill must be scheduled on its own.")
        if not batch_req_state.has_prefill and np.any(num_scheduled_tokens != 1):
            raise NotImplementedError("Decode supports one token per request.")

        idx_mapping_np = batch_req_state.idx_mapping_np

        query_start_loc = self.input_buffers.query_start_loc[: num_reqs + 1]
        query_start_loc_np = query_start_loc.numpy()
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens, out=query_start_loc_np[1:])

        num_computed_tokens_np = self.req_states.num_computed_tokens_np[idx_mapping_np]
        input_ids = self.input_buffers.input_ids[:num_tokens]
        if batch_req_state.has_prefill:
            num_computed = int(num_computed_tokens_np[0])
            end = num_computed + num_tokens
            assert end <= batch_req_state.prefill_len_np[0]
            input_ids.copy_(
                self.req_states.all_token_ids.cpu[idx_mapping_np[0], num_computed:end]
            )
        else:
            input_ids.numpy()[:] = self.req_states.all_token_ids.np[
                idx_mapping_np, num_computed_tokens_np
            ]

        seq_lens = self.input_buffers.seq_lens[:num_reqs]
        positions = self.input_buffers.positions[:num_tokens]
        prepare_pos_seq_lens(
            num_computed_tokens_np,
            num_scheduled_tokens,
            positions,
            seq_lens,
        )

        return InputBatch(
            req_ids=req_ids,
            num_reqs_after_padding=num_reqs,
            idx_mapping_np=idx_mapping_np,
            num_scheduled_tokens=num_scheduled_tokens,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            has_prefill=batch_req_state.has_prefill,
            input_ids=input_ids,
            positions=positions,
            logits_indices=get_logits_indices(query_start_loc),
        )

    def _prepare_prefill_graph_inputs(
        self,
        scheduler_output: "RBLNSchedulerOutput",
        input_batch: InputBatch,
    ) -> "ModelInputForRBLN":
        from vllm_rbln.model_executor.models.optimum.model_input import (
            ModelInputForRBLN,
        )

        req_id = input_batch.req_ids[0]
        if self.block_tables is None:
            block_table = scheduler_output.block_table_dict[req_id]
        else:
            req_index = int(input_batch.idx_mapping_np[0])
            block_ids = self.block_tables.block_tables[0][req_index]
            num_blocks = int(self.block_tables.num_blocks_np[0, req_index])
            block_table = self.model_graph_input_buffers.block_tables[0]
            torch.sub(block_ids[:num_blocks], 1, out=block_table[:num_blocks])
            block_table[num_blocks:].zero_()

        cache_slot_ids = self.request_cache_slot_ids[:1]
        cache_slot_ids.fill_(scheduler_output.cache_slot_id_dict[req_id])
        return ModelInputForRBLN(
            input_tokens=input_batch.input_ids.to(torch.int64).unsqueeze(0),
            input_positions=input_batch.positions.to(torch.int32).unsqueeze(0),
            block_tables=block_table,
            running_requests_ids=input_batch.req_ids,
            padded_batch_size=1,
            batch_rows=slice(0, 1),
            is_prompt=True,
            dummy_block=scheduler_output.dummy_block,
            cache_slot_ids=cache_slot_ids,
        )

    def _prepare_prefill_input_batch(
        self,
        model_input: "ModelInputForRBLN",
        input_batch: InputBatch,
    ) -> InputBatch:
        # Encoder embedding placement and pooling use only the graph's query.
        num_tokens = model_input.input_tokens.shape[1]
        cached_tokens = input_batch.num_tokens - num_tokens
        if cached_tokens:
            query_start_loc = input_batch.query_start_loc.clone()
            query_start_loc[-1] = num_tokens
            input_batch = replace(
                input_batch,
                num_scheduled_tokens=np.diff(query_start_loc.numpy()),
                num_computed_tokens_np=input_batch.num_computed_tokens_np
                + cached_tokens,
                query_start_loc=query_start_loc,
                logits_indices=get_logits_indices(query_start_loc),
                input_ids=input_batch.input_ids[cached_tokens:],
                positions=input_batch.positions[cached_tokens:],
            )

        return input_batch

    def _prepare_decode_graph_inputs(
        self,
        scheduler_output: "RBLNSchedulerOutput",
        input_batch: InputBatch,
    ) -> "ModelInputForRBLN":
        """Write decode inputs in graph row order after gathering request state.

        Consume the returned views before preparing the next decode batch.
        """
        from vllm_rbln.model_executor.models.optimum.model_input import (
            ModelInputForRBLN,
        )

        req_ids = input_batch.req_ids
        num_reqs = len(req_ids)
        if input_batch.has_prefill or np.any(input_batch.num_scheduled_tokens != 1):
            raise ValueError("Expected a decode batch with one token per request.")

        idx_mapping = input_batch.idx_mapping
        if self.block_tables is None:
            block_tables = self.request_block_tables[:num_reqs]
            torch.stack(
                [scheduler_output.block_table_dict[req_id] for req_id in req_ids],
                out=block_tables,
            )
        else:
            block_tables = self.block_tables.input_block_tables[0][:num_reqs]
            torch.index_select(
                self.block_tables.block_tables[0], 0, idx_mapping, out=block_tables
            )
            # Scheduler IDs include the null block. Graph IDs start at zero.
            block_tables.sub_(1)
            num_blocks_per_req = self.block_tables.num_blocks[0, idx_mapping]
            block_indices = torch.arange(block_tables.shape[1], device=self.device)
            block_tables.masked_fill_(
                block_indices >= num_blocks_per_req.unsqueeze(1), 0
            )

        cache_slot_ids = self.request_cache_slot_ids[:num_reqs]
        cache_slot_ids.numpy()[:] = [
            scheduler_output.cache_slot_id_dict[req_id] for req_id in req_ids
        ]
        model = cast("RBLNOptimumDecoderMixin", self.model)
        padded_batch_size, rows = model.decode_layout(cache_slot_ids, block_tables)
        assert num_reqs <= padded_batch_size <= self.max_num_reqs
        input_buffers = self.model_graph_input_buffers
        assert block_tables.shape[1] == input_buffers.block_tables.shape[1]

        input_tokens = input_buffers.input_tokens[:padded_batch_size]
        input_positions = input_buffers.input_positions[:padded_batch_size]
        padded_block_tables = input_buffers.block_tables[:padded_batch_size]
        padded_cache_slot_ids = input_buffers.cache_slot_ids[:padded_batch_size]

        pad_block = scheduler_output.dummy_block
        if padded_batch_size > num_reqs:
            if pad_block is None:
                if (
                    num_reqs != self.req_states.num_reqs
                    or model.kv_block_adapter is None
                ):
                    raise ValueError(
                        "Decode padding requires a scheduler scratch KV block."
                    )
                used_blocks = set(block_tables.flatten().tolist())
                pad_block = next(
                    (
                        block_id
                        for block_id in range(
                            model.kv_block_adapter._estimated_num_blocks()
                        )
                        if block_id not in used_blocks
                    ),
                    None,
                )
                if pad_block is None:
                    raise ValueError("No free KV block for decode padding.")

            used_slots = set(cache_slot_ids.tolist())
            pad_slot = next(
                slot for slot in range(padded_batch_size) if slot not in used_slots
            )
            input_tokens.zero_()
            input_positions.zero_()
            padded_block_tables.fill_(pad_block)
            padded_cache_slot_ids.fill_(pad_slot)

        input_tokens[rows, 0] = input_batch.input_ids.to(torch.int64)
        input_positions[rows, 0] = torch.from_numpy(input_batch.num_computed_tokens_np)
        padded_block_tables[rows] = block_tables.to(torch.int16)
        padded_cache_slot_ids[rows, 0] = cache_slot_ids

        return ModelInputForRBLN(
            input_tokens=input_tokens,
            input_positions=input_positions,
            block_tables=padded_block_tables,
            running_requests_ids=req_ids,
            padded_batch_size=padded_batch_size,
            batch_rows=rows,
            dummy_block=scheduler_output.dummy_block,
            cache_slot_ids=padded_cache_slot_ids,
        )

    def _prepare_sampler_logits(
        self,
        hidden_states: torch.Tensor,
        rows: slice | torch.Tensor,
        num_reqs: int,
    ) -> torch.Tensor:
        """Put live logits first in request order for the custom sampler."""
        bucket_size = select_bucket_size(num_reqs, self._sampler_bucket_sizes)
        logits = hidden_states.reshape(
            hidden_states.shape[0], -1, hidden_states.shape[-1]
        )[:, -1, : self.vocab_size]
        is_prefix = (
            rows.indices(logits.shape[0]) == (0, num_reqs, 1)
            if isinstance(rows, slice)
            else rows.tolist() == list(range(num_reqs))
        )
        if is_prefix and logits.is_contiguous() and logits.shape[0] >= bucket_size:
            return logits[:bucket_size]

        buffer = self._padded_logits_buffer
        assert buffer is not None
        live_logits = buffer[:num_reqs]
        if isinstance(rows, slice):
            live_logits.copy_(logits[rows])
        else:
            torch.index_select(logits, 0, rows, out=live_logits)
        return buffer[:bucket_size]

    def _set_active_loras(
        self, request_lora_ids: np.ndarray, model_input: "ModelInputForRBLN"
    ) -> None:
        assert self._lora_model is not None
        lora_id_buffer = self.model_graph_input_buffers.lora_ids
        assert lora_id_buffer is not None
        lora_ids = lora_id_buffer[: model_input.padded_batch_size]
        lora_ids.fill_(NO_LORA_ID)
        lora_ids[model_input.batch_rows] = torch.from_numpy(request_lora_ids)
        self._lora_model.set_lora_int_ids(lora_ids)

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: "GrammarOutput | None",
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        # Optimum graphs can return logits for just the last position.
        logits = hidden_states.reshape(
            input_batch.num_reqs_after_padding, -1, hidden_states.shape[-1]
        )[:, -1, : self.vocab_size]
        if grammar_output is not None and logits.shape[0] > 0:
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits[: input_batch.num_reqs],
                cast("CPUInputBatch", input_batch),
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )

        metrics = self._metrics_ctx
        if metrics is not None:
            sampler_start_time = time.perf_counter()
        if isinstance(self.sampler, RBLNSampler):
            num_reqs = input_batch.num_reqs
            bucket_size = select_bucket_size(num_reqs, self._sampler_bucket_sizes)
            buffer = self._padded_logits_buffer
            assert buffer is not None
            if not logits.is_contiguous() or logits.shape[0] != bucket_size:
                buffer[:num_reqs].copy_(logits[:num_reqs])
                logits = buffer[:bucket_size]
            if bucket_size == 1 and logits.stride() != (logits.shape[1], 1):
                # Contiguity ignores the stride of a singleton row.
                logits = logits.view(-1).view_as(logits)
            logits[num_reqs:].zero_()
        sampler_output = self.sampler(
            logits,
            idx_mapping_np=input_batch.idx_mapping_np,
            pos_np=input_batch.logit_positions_np,
            num_sampled_np=input_batch.num_sampled_np,
        )
        if metrics is not None:
            metrics.add_graph_time(time.perf_counter() - sampler_start_time)
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        post_update(
            self.req_states,
            idx_mapping,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
        )

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        # Pooling query offsets can cover only a cache-miss suffix. The sequence
        # lengths still count the cached prefix and are exact without speculation.
        self.req_states.num_computed_tokens_np[input_batch.idx_mapping_np] = (
            input_batch.seq_lens_cpu_upper_bound.numpy()
        )

    def _merge_ec_connector_no_forward(
        self, scheduler_output: "RBLNSchedulerOutput", output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        return ModelRunnerOutput.with_ec_conn_output(
            output,
            self.ec_connector.no_forward(scheduler_output).ec_connector_output,
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: "RBLNSchedulerOutput",
        intermediate_tensors: "IntermediateTensors | None" = None,
        dummy_run: bool = False,
    ) -> ModelRunnerOutput | None:
        if dummy_run:
            raise NotImplementedError("Optimum V2 does not support dummy runs.")
        if self.execute_model_state is not None:
            raise RuntimeError(
                "State error: sample_tokens() or pool() must be called "
                "after execute_model() returns None."
            )
        if intermediate_tensors is not None:
            raise NotImplementedError(
                "Optimum V2 does not support pipeline parallelism."
            )

        metrics = None
        if metrics_enabled():
            metrics = get_performance_context(self)
            metrics.start_pass()
        self.finish_requests(scheduler_output)
        self.free_states(scheduler_output)
        self.add_requests(scheduler_output)
        self.update_requests(scheduler_output)
        if scheduler_output.total_num_scheduled_tokens == 0:
            if metrics is not None:
                metrics.end_pass()
            return self._merge_ec_connector_no_forward(
                scheduler_output, EMPTY_MODEL_RUNNER_OUTPUT
            )

        batch_req_state, _ = self.gather_batch_req_state(
            scheduler_output, dummy_run=False
        )
        assert batch_req_state is not None
        input_batch = self.prepare_inputs(batch_req_state)
        model_input_batch = input_batch
        if batch_req_state.has_prefill:
            model_input = self._prepare_prefill_graph_inputs(
                scheduler_output, input_batch
            )
            cached_tokens = 0
            use_prefix_cache = self.cache_config.enable_prefix_caching and bool(
                scheduler_output.cached_block_table
            )
            if use_prefix_cache and self.pooling_runner is not None:
                # Token-wise pooling and non-LAST methods need every prompt state.
                req_index = int(input_batch.idx_mapping_np[0])
                pooling_params = self.pooling_runner.pooling_params[req_index]
                pooler_config = self.model_config.pooler_config
                use_prefix_cache = (
                    pooling_params.task == "embed"
                    and not pooling_params.skip_reading_prefix_cache
                    and pooler_config is not None
                    and pooler_config.seq_pooling_type == "LAST"
                )
            if use_prefix_cache:
                from vllm_rbln.model_executor.models.optimum.model_input import (
                    KVCacheCopyError,
                )

                cached_tokens = sum(scheduler_output.cached_length)
                model = cast("RBLNOptimumPrefixCacheMixin", self.model)
                try:
                    model.copy_cached_kv_blocks(
                        scheduler_output.cached_block_table,
                        scheduler_output.cached_length,
                        model_input.block_tables,
                    )
                except KVCacheCopyError:
                    cached_tokens = 0
                    logger.exception(
                        "Copying prefix-cached KV failed for %s. "
                        "Falling back to a full prefill.",
                        model_input.running_requests_ids,
                    )
            if cached_tokens:
                assert cached_tokens < input_batch.num_tokens
                model_input = replace(
                    model_input,
                    input_tokens=model_input.input_tokens[:, cached_tokens:],
                    input_positions=model_input.input_positions[:, cached_tokens:],
                )
            if self.encoder_cache is not None or self.pooling_runner is not None:
                model_input_batch = self._prepare_prefill_input_batch(
                    model_input, input_batch
                )
            if self.pooling_runner is not None:
                input_batch = model_input_batch
        else:
            model_input = self._prepare_decode_graph_inputs(
                scheduler_output, input_batch
            )
        if self.lora_config is not None:
            lora_ids = self.lora_state.lora_ids[input_batch.idx_mapping_np]
            self._set_active_loras(lora_ids, model_input)
        ec_connector_output = None
        if self.encoder_cache is not None:
            with self.ec_connector.maybe_get_output(
                scheduler_output
            ) as ec_connector_output:
                model_input = self.model_state.prepare_inputs(
                    model_input_batch, model_input
                )
        if metrics is not None:
            model_start_time = time.perf_counter()
        hidden_states = self.model(model_input)
        if metrics is not None:
            metrics.add_graph_time(time.perf_counter() - model_start_time)
            metrics.mark_phase(Phase.PREFILL if model_input.is_prompt else Phase.DECODE)
        assert isinstance(hidden_states, torch.Tensor)
        buffer = self._padded_logits_buffer
        if buffer is not None and hidden_states.dtype != buffer.dtype:
            raise RuntimeError(
                f"Optimum model returned logits with dtype {hidden_states.dtype}, "
                f"but the RBLN sampler expects {buffer.dtype}"
            )
        if not model_input.is_prompt:
            rows = model_input.batch_rows
            rbln_config: OptimumRBLNConfig = self.vllm_config.additional_config
            if not self.is_pooling_model and rbln_config.use_custom_sampler:
                sampler_logits = self._prepare_sampler_logits(
                    hidden_states, rows, input_batch.num_reqs
                )
                hidden_states = sampler_logits.unsqueeze(1)
                input_batch.num_reqs_after_padding = sampler_logits.shape[0]
            else:
                hidden_states = hidden_states[rows]

        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            hidden_states=hidden_states,
            ec_connector_output=ec_connector_output,
        )
        return None

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: "GrammarOutput | None"
    ) -> ModelRunnerOutput | None:
        if self.execute_model_state is None:
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )

        metrics = self._metrics_ctx
        if metrics is not None:
            bookkeeping_start_time = time.perf_counter()
        sampled_token_ids = sampler_output.sampled_token_ids.tolist()
        num_sampled_list = num_sampled.tolist()
        for token_ids, num_tokens in zip(
            sampled_token_ids, num_sampled_list, strict=True
        ):
            del token_ids[num_tokens:]

        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            sampled_token_ids=sampled_token_ids,
            ec_connector_output=ec_connector_output,
        )
        if sampler_output.logprobs_tensors is not None:
            model_runner_output.logprobs = sampler_output.logprobs_tensors.tolists()
        if sampler_output.num_nans is not None:
            model_runner_output.num_nans_in_logits = dict(
                zip(
                    input_batch.req_ids,
                    sampler_output.num_nans.tolist(),
                    strict=True,
                )
            )

        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
        )
        if metrics is not None:
            metrics.add_graph_time(time.perf_counter() - bookkeeping_start_time)
        if (
            envs.VLLM_RAISE_ON_LOGIT_NANS
            and model_runner_output.num_nans_in_logits is not None
        ):
            raise_if_nan_logits(model_runner_output.num_nans_in_logits)
        if metrics is not None:
            metrics.end_pass()
        return model_runner_output

    @torch.inference_mode()
    def pool(self) -> ModelRunnerOutput | None:
        if self.execute_model_state is None:
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        assert self.pooling_runner is not None
        # Upstream CPU pooling reads the prompt-length tensor and its device.
        pooling_state = cast(
            "CPURequestState",
            SimpleNamespace(
                prompt_len=self.req_states.prompt_len.cpu, device=self.device
            ),
        )
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, cast("CPUInputBatch", input_batch), pooling_state
        )
        outputs = (
            pooler_output.unbind()
            if isinstance(pooler_output, torch.Tensor)
            else pooler_output
        )
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            pooler_output=[
                None if output is None or not is_finished else output
                for output, is_finished in zip(outputs, finished_mask, strict=True)
            ],
            ec_connector_output=ec_connector_output,
        )
        self.postprocess_num_computed_tokens(input_batch)
        if self._metrics_ctx is not None:
            self._metrics_ctx.end_pass()
        return model_runner_output
