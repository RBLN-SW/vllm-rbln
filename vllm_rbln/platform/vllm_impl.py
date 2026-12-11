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

"""The vllm model path's half of the platform hooks."""

import os
from typing import TYPE_CHECKING, cast

import torch
from vllm.logger import init_logger
from vllm.utils.torch_utils import get_dtype_size, kv_cache_dtype_str_to_dtype

from vllm_rbln import envs
from vllm_rbln.v1.attention.indexer_kv_dtype import resolve_rbln_indexer_kv_dtype

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.inputs.engine import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams

    from vllm_rbln.config import RBLNConfig

logger = init_logger(__name__)

# validate_request gets no config, so check_and_update keeps this process's --
# the last one built, so this assumes one engine per process, as a server has.
# The role is read per request, not here: VllmConfig.__post_init__ can still
# rewrite it after the hook (KV offloading makes it kv_both).
_vllm_config: "VllmConfig | None" = None


def patch_upstream() -> None:
    """Replace the upstream symbols the vllm model path needs.

    This is the process that resolves the model path, so it is the one
    ``register_ops`` cannot serve: that entry point runs before the arguments
    are parsed. Every other process inherits the resolved path and applies the
    same registry from there.
    """
    from vllm_rbln.patches import apply_registered_patches, apply_registrations

    apply_registrations()
    apply_registered_patches()


def check_and_update(vllm_config: "VllmConfig") -> None:
    from vllm_rbln.config import build_rbln_config

    global _vllm_config

    # Everything below reads additional_config as an RBLNConfig.
    vllm_config.additional_config = build_rbln_config(vllm_config.additional_config)

    _validate(vllm_config)
    _override(vllm_config)
    _wire(vllm_config)
    _setup_runtime_env(vllm_config)
    _vllm_config = vllm_config


def validate_request(
    processed_inputs: "EngineInput", params: "SamplingParams | PoolingParams"
) -> None:
    from vllm.exceptions import VLLMValidationError
    from vllm.model_executor.model_loader import get_model_architecture
    from vllm.sampling_params import SamplingParams

    from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
    from vllm_rbln.v1.core.utils import is_strict_kv_producer
    from vllm_rbln.v1.worker.sample.sampler import unsupported_sampling_params

    assert _vllm_config is not None, "validate_request ran before check_and_update"
    model_config = _vllm_config.model_config
    # A range longer than the model's longest has no encoder graph or would be
    # split by a step; either is an engine assert, so refuse the request here.
    # Image and video ranges only, the ones the scheduler keeps whole.
    placeholders = (
        processed_inputs.get("mm_placeholders") or {}
        if model_config.is_mm_prefix_lm
        else {}
    )
    ranges = [
        (modality, last + 1 - first)
        for modality in ("image", "video")
        for placeholder in placeholders.get(modality, [])
        for first, last in placeholder.extract_embeds_range()
    ]
    if ranges:
        model_cls, _ = get_model_architecture(model_config)
        # An image at the largest compiled encoder budget is the longest range.
        longest = max(
            cast(
                type[SupportsRBLNEncoderGraph], model_cls
            ).get_rbln_encoder_token_budgets(_vllm_config)
        )
        for modality, length in ranges:
            if length > longest:
                raise VLLMValidationError(
                    f"{modality.capitalize()} range of {length} tokens is above "
                    f"{longest}, the longest the compiled graphs hold. Request a "
                    "smaller one, or restart with a larger compiled encoder "
                    "budget.",
                    parameter="mm_processor_kwargs",
                    value=length,
                )
    if not isinstance(params, SamplingParams):
        return
    if unsupported := unsupported_sampling_params(params):
        raise VLLMValidationError(
            f"The RBLN sampler does not support {', '.join(unsupported)} yet.",
            parameter=unsupported[0],
        )
    if not is_strict_kv_producer(_vllm_config):
        return
    if params.max_tokens is None or params.max_tokens > 1:
        raise VLLMValidationError(
            "A strict KV producer (kv_role='kv_producer') compiles no decode "
            "graph, so a request to it can ask for one output token only; got "
            f"max_tokens={params.max_tokens}. Generation belongs on the decode "
            "peer.",
            parameter="max_tokens",
            value=params.max_tokens,
        )


def _uses_gated_delta_net(model_config) -> bool:
    """A GatedDeltaNet model (Qwen3.5) by its HF text model type. GLM-5.3's KDA
    layers share the `linear_attention` layer type and stay out."""
    text_config = getattr(model_config, "hf_text_config", model_config.hf_config)
    return getattr(text_config, "model_type", None) in (
        "qwen3_5_text",
        "qwen3_5_moe_text",
    )


def _runs_gated_delta_net(vllm_config: "VllmConfig") -> bool:
    """Whether this instance builds GatedDeltaNet layers: an encoder-only one
    builds no language model."""
    return (
        _uses_gated_delta_net(vllm_config.model_config)
        and not vllm_config.is_mm_encoder_only
    )


def _runs_mamba2(vllm_config: "VllmConfig") -> bool:
    text_config = vllm_config.model_config.hf_text_config
    return text_config.model_type == "nemotron_h" and not vllm_config.is_mm_encoder_only


def _keeps_recurrent_state(vllm_config: "VllmConfig") -> bool:
    """A language model with a recurrent state a request beside its KV cache:
    GLM-5.3's KDA layers, GatedDeltaNet ones or Mamba-2 ones."""
    text_config = vllm_config.model_config.hf_text_config
    return (
        text_config.model_type == "glm5_next_text"
        or _runs_gated_delta_net(vllm_config)
        or _runs_mamba2(vllm_config)
    )


def _quantizes_online(model_config) -> bool:
    """Whether `--quantization` falls to upstream's online path at load time
    though `model_config.quantization_config` stays None: `fp8` and `mxfp4` read
    no quantization file, so they go online without a config.json
    quantization_config; `mxfp8` also reads hf_quant_config.json (ModelOpt)."""
    quantization = model_config.quantization
    if quantization not in ("fp8", "mxfp4", "mxfp8"):
        return False
    if model_config.model_arch_config.quantization_config is not None:
        return False
    if quantization != "mxfp8":
        return True
    from vllm.transformers_utils.repo_utils import file_or_path_exists

    return not file_or_path_exists(
        model_config.model, "hf_quant_config.json", model_config.revision
    )


def _uses_model_parallel(parallel_config) -> bool:
    return (
        parallel_config.tensor_parallel_size > 1
        or parallel_config.pipeline_parallel_size > 1
        or parallel_config.data_parallel_size > 1
        or parallel_config.enable_expert_parallel
    )


def _validate(vllm_config: "VllmConfig") -> None:
    rbln_config: RBLNConfig = vllm_config.additional_config
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config

    if getattr(vllm_config.speculative_config, "enforce_eager", False):
        raise ValueError(
            "speculative_config.enforce_eager is not supported "
            "with the 'vllm' model impl."
        )

    if vllm_config.lora_config is not None:
        raise ValueError("LoRA is not supported on RBLN.")

    # RBLNScheduler.schedule() keeps a step to one kind and caps decodes by the
    # compiled batch; these options steer upstream paths it does not run.
    if scheduler_config.max_num_inflight_kv_loads is not None:
        raise ValueError("--max-num-inflight-kv-loads is not supported on RBLN.")
    if scheduler_config.prefill_schedule_interval > 1:
        raise ValueError("--prefill-schedule-interval > 1 is not supported on RBLN.")
    if vllm_config.aux_output_config.enabled:
        raise ValueError("Auxiliary output connectors are not supported on RBLN.")
    speculative_config = vllm_config.speculative_config
    if (
        speculative_config is not None
        and speculative_config.num_speculative_tokens_per_batch_size
    ):
        raise ValueError(
            "Dynamic speculative decoding (num_speculative_tokens_per_batch_size) "
            "is not supported on RBLN."
        )

    # Only the KV-sharing models (Gemma3n, Gemma4 E2B/E4B) take the fast
    # prefill path, and RBLN serves none of them.
    if vllm_config.cache_config.kv_sharing_fast_prefill:
        raise ValueError("--kv-sharing-fast-prefill is not supported on RBLN.")

    from vllm_rbln.models import SUPPORTED_MODELS

    # As upstream resolves them: a pooling checkpoint's *ForSequenceClassification
    # runs its *ForCausalLM wrapped by the pooling adapter.
    architectures = [
        model_config.registry._normalize_arch(arch, model_config)
        for arch in model_config.hf_config.architectures or []
    ]
    if not set(architectures) & set(SUPPORTED_MODELS):
        raise ValueError(
            "The 'vllm' model impl on RBLN serves only the architectures it has "
            f"an RBLN model class for; got {architectures}, supported: "
            f"{sorted(SUPPORTED_MODELS)}."
        )
    if (spec := vllm_config.speculative_config) is not None:
        if spec.method in ("eagle", "eagle3", "mtp", "dflash"):
            draft_architectures = spec.draft_model_config.hf_config.architectures
            if not set(draft_architectures or []) & set(SUPPORTED_MODELS):
                raise ValueError(
                    "The 'vllm' model impl on RBLN serves only the draft "
                    "architectures it has an RBLN model class for; got "
                    f"{draft_architectures}."
                )
        if spec.rejection_sample_method not in ("standard", "synthetic"):
            raise ValueError(
                "RBLN verifies drafts with the 'standard' or 'synthetic' "
                f"rejection_sample_method only; got {spec.rejection_sample_method!r}."
            )

    # Upstream would attach its online quantization methods (CUDA/Triton GEMMs)
    # to the layers the config names; RBLN implements none of them, so refuse
    # here instead of failing at compile time.
    if getattr(model_config, "quantization_config", None) is not None:
        raise ValueError(
            "--quantization-config (online quantization, or an online "
            "--quantization shorthand such as fp8_per_channel) is not supported "
            f"on RBLN; got {model_config.quantization_config}. Use a "
            "pre-quantized checkpoint whose config.json quantization_config "
            "RBLN supports."
        )
    if _quantizes_online(model_config):
        raise ValueError(
            f"--quantization {model_config.quantization} on a checkpoint "
            "without quantization metadata is online quantization, which is "
            "not supported on RBLN. Use a pre-quantized checkpoint."
        )

    from vllm_rbln.v1.core.utils import has_dsa_indexer, has_short_conv_ring

    text_config = getattr(model_config, "hf_text_config", model_config.hf_config)
    # Upstream ignores the knob on a model without an indexer.
    if has_dsa_indexer(model_config) or getattr(
        text_config, "sparse_attention_config", None
    ):
        resolve_rbln_indexer_kv_dtype(
            vllm_config.cache_config.cache_dtype, vllm_config.attention_config
        )

    # A watermark replaces the noise a token is drawn with, and the RBLN
    # sampling ops draw with their own.
    if rbln_config.use_custom_sampler and vllm_config.watermark_config is not None:
        raise ValueError(
            "watermark_config needs the eager sampler on RBLN. Pass "
            "--no-rbln-use-custom-sampler."
        )
    # The fused graphs are the RBLN sampler's.
    if rbln_config.use_fused_sampling and not rbln_config.use_custom_sampler:
        raise ValueError("--rbln-use-fused-sampling needs --rbln-use-custom-sampler.")

    uses_gdn = _runs_gated_delta_net(vllm_config)
    if uses_gdn:
        if rbln_config.use_custom_kernel:
            raise ValueError(
                "GatedDeltaNet models do not take --rbln-use-custom-kernel on the "
                "RBLN vLLM path yet: its attention kernels read the KV cache in "
                "another layout than the state, which shares that cache's blocks."
            )
        if (
            parallel_config.tensor_parallel_size > 1
            or parallel_config.pipeline_parallel_size > 1
            or parallel_config.data_parallel_size > 1
        ):
            raise ValueError(
                "GatedDeltaNet models run on a single rank on the RBLN vLLM path "
                f"for now; got tensor_parallel_size="
                f"{parallel_config.tensor_parallel_size}, pipeline_parallel_size="
                f"{parallel_config.pipeline_parallel_size}, data_parallel_size="
                f"{parallel_config.data_parallel_size}."
            )
        text_config = model_config.hf_text_config
        num_v_heads = text_config.linear_num_value_heads
        # Per rank, so the rule holds as it is once TP is supported.
        if (num_v_heads // parallel_config.tensor_parallel_size) % 4:
            raise ValueError(
                "The RBLN GatedDeltaNet core splits a rank's value heads over four "
                f"chiplets; got {num_v_heads} heads over "
                f"tensor_parallel_size={parallel_config.tensor_parallel_size}."
            )
        # State and attention share a pool page; its physical capacity must
        # cover the recurrent state, with any remainder as padding.
        cache_config = vllm_config.cache_config
        kv_dtype = kv_cache_dtype_str_to_dtype(cache_config.cache_dtype, model_config)
        if get_dtype_size(kv_dtype) != 1 and not (
            kv_dtype == model_config.dtype == torch.bfloat16
        ):
            raise ValueError(
                "A GatedDeltaNet state is kept in a full-attention KV block on "
                "RBLN, in bfloat16 with bfloat16 activations or as an fp8 page's "
                f"bytes; got --kv-cache-dtype {cache_config.cache_dtype} for dtype "
                f"{model_config.dtype}."
            )
        token_bytes = (
            2
            * model_config.get_num_kv_heads(parallel_config)
            * model_config.get_head_size()
            * get_dtype_size(kv_dtype)
        )
        state_bytes = (
            num_v_heads
            * text_config.linear_key_head_dim
            * text_config.linear_value_head_dim
            * 2
        )
        if cache_config.block_size * token_bytes < state_bytes:
            raise ValueError(
                "A GatedDeltaNet state takes a block of the attention pool on RBLN, "
                f"so its {state_bytes} bytes must fit in a full-attention layer's "
                f"page ({token_bytes} bytes a token): set --block-size to at least "
                f"{state_bytes / token_bytes:g}; got {cache_config.block_size}."
            )

    uses_mamba2 = _runs_mamba2(vllm_config)
    if uses_mamba2:
        if rbln_config.use_custom_kernel:
            raise ValueError(
                "Mamba-2 models do not take --rbln-use-custom-kernel on the RBLN "
                "vLLM path yet: its attention kernels read the KV cache in another "
                "layout than the state, which shares that cache's blocks."
            )
        if (
            parallel_config.tensor_parallel_size > 1
            or parallel_config.pipeline_parallel_size > 1
            or parallel_config.data_parallel_size > 1
        ):
            raise ValueError(
                "Nemotron-H runs on a single rank on the RBLN vLLM path for now; "
                f"got tensor_parallel_size={parallel_config.tensor_parallel_size}, "
                f"pipeline_parallel_size={parallel_config.pipeline_parallel_size}, "
                f"data_parallel_size={parallel_config.data_parallel_size}."
            )
        cache_config = vllm_config.cache_config
        kv_dtype = kv_cache_dtype_str_to_dtype(cache_config.cache_dtype, model_config)
        if get_dtype_size(kv_dtype) != 1 and not (
            kv_dtype == model_config.dtype == torch.bfloat16
        ):
            raise ValueError(
                "A Mamba-2 state is kept in a full-attention KV block on RBLN, in "
                "bfloat16 with bfloat16 activations or as an fp8 page's bytes; got "
                f"--kv-cache-dtype {cache_config.cache_dtype} for dtype "
                f"{model_config.dtype}."
            )
        hf_config = model_config.hf_text_config
        token_bytes = (
            2
            * model_config.get_num_kv_heads(parallel_config)
            * model_config.get_head_size()
            * get_dtype_size(kv_dtype)
        )
        state_bytes = (
            hf_config.mamba_num_heads
            // parallel_config.tensor_parallel_size
            * hf_config.ssm_state_size
            * hf_config.mamba_head_dim
            * 2
        )
        if cache_config.block_size * token_bytes < state_bytes:
            raise ValueError(
                "A Mamba-2 state takes a block of the attention pool on RBLN, so a "
                f"rank's {state_bytes} bytes of it must fit in a full-attention "
                f"layer's page ({token_bytes} bytes a token): set --block-size to "
                f"at least {state_bytes / token_bytes:g}; got "
                f"{cache_config.block_size}."
            )

    if vllm_config.is_mm_encoder_only and (
        parallel_config.data_parallel_size > 1
        or parallel_config.pipeline_parallel_size > 1
    ):
        raise ValueError(
            "An encoder-only instance supports neither data nor pipeline "
            "parallelism on RBLN."
        )

    if getattr(text_config, "model_type", None) == "qwen3_next":
        raise ValueError(
            "Qwen3-Next is not supported on the RBLN vLLM path yet: its "
            "GatedDeltaNet projections are interleaved by key head, a layout the "
            "RBLN layer does not read."
        )
    if (
        model_config.uses_mrope
        and not _uses_gated_delta_net(model_config)
        and getattr(text_config, "model_type", None)
        not in (
            "qwen2_vl_text",
            "qwen2_5_vl_text",
            "qwen3_vl_text",
            "qwen3_vl_moe_text",
        )
    ):
        # The RBLN M-RoPE forward has run on the Qwen-VL models and Qwen3.5 only.
        raise ValueError(
            "M-RoPE models other than Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3-VL-MoE "
            "and Qwen3.5 are not supported on the RBLN vLLM path yet. Use the "
            "optimum path."
        )
    if (
        getattr(model_config.hf_config, "model_type", None)
        in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "exaone4_5")
        and parallel_config.pipeline_parallel_size > 1
    ):
        # The Qwen-VL vision path has run under TP and DP; not under PP.
        raise ValueError(
            "The Qwen-VL models and EXAONE-4.5 do not take pipeline parallelism "
            "on the RBLN vLLM path yet; got pipeline_parallel_size="
            f"{parallel_config.pipeline_parallel_size}."
        )
    if (
        "minimax_m3_sparse" in getattr(text_config, "layer_types", ())
        and model_config.dtype != torch.bfloat16
    ):
        # The MSA indexer kernel is instantiated in one dtype for the index
        # queries, keys and key cache, and it is validated in bf16 (and KV8)
        # only; the model's index-key cache is bf16 for that reason.
        raise ValueError(
            "MiniMax-M3 sparse attention (MSA) is supported in bfloat16 only on "
            f"RBLN; got dtype={model_config.dtype}. Pass --dtype bfloat16."
        )

    if (
        text_config.model_type == "glm5_next_text"
        and not vllm_config.cache_config.cache_dtype.startswith("fp8")
    ):
        raise ValueError(
            "GLM-5.3 needs an fp8 KV cache on RBLN; pass --kv-cache-dtype fp8."
        )
    if (
        text_config.model_type == "glm5_next_text"
        and vllm_config.attention_config.indexer_kv_dtype not in ("auto", "fp8")
    ):
        raise ValueError(
            "The GLM-5.3 indexer keeps an fp8 key cache on RBLN; got "
            f"indexer_kv_dtype={vllm_config.attention_config.indexer_kv_dtype!r}."
        )

    # GLM-5.3's kpool indexer tail ring holds 3 + K positions in at most 8
    # slots. The GatedDeltaNet verify kernel takes up to 7 drafts; 1 to 5 ran
    # on a device. Neither bounds the drafts of a model with Mamba-2 layers only.
    spec = vllm_config.speculative_config
    bounded = text_config.model_type == "glm5_next_text" or _runs_gated_delta_net(
        vllm_config
    )
    if (
        spec is not None
        and _keeps_recurrent_state(vllm_config)
        and (
            spec.method != "mtp"
            or spec.num_speculative_tokens < 1
            or (bounded and spec.num_speculative_tokens > 5)
        )
    ):
        raise ValueError(
            "Speculative decoding over a recurrent state on RBLN runs the model's "
            "MTP head only, with num_speculative_tokens 1 to 5 over GatedDeltaNet "
            f"or GLM-5.3 KDA layers; got method={spec.method!r}, "
            f"num_speculative_tokens={spec.num_speculative_tokens}."
        )

    # Upstream turns chunked prefill off for an engine without a KV cache, such
    # as an encoder-only instance, then validates the config again in EngineCore;
    # and from the start for an encoder-only model.
    encoder_only = model_config.attn_type == "encoder_only"
    if not (
        scheduler_config.enable_chunked_prefill
        or vllm_config.is_mm_encoder_only
        or encoder_only
    ):
        raise ValueError(
            "Disabling chunked prefill is not supported on RBLN. "
            "Please enable chunked prefill by yourself."
        )

    # Upstream builds a rotary encoder (Jina) from other modules than BERT's.
    position_embedding = getattr(
        model_config.hf_config, "position_embedding_type", "absolute"
    )
    if encoder_only and position_embedding != "absolute":
        raise ValueError(
            "An encoder with position_embedding_type="
            f"{position_embedding!r} is not supported on RBLN yet; only "
            "absolute position embeddings are."
        )

    if not vllm_config.cache_config.user_specified_block_size:
        raise ValueError("RBLN requires an explicit block_size. Set --block-size.")

    block_size = vllm_config.cache_config.block_size
    max_num_batched_tokens = scheduler_config.max_num_batched_tokens
    max_block_size = 16384

    if max_num_batched_tokens > max_block_size:
        raise ValueError(
            f"{max_num_batched_tokens=} exceeds the RBLN block size limit of "
            f"{max_block_size}. Set --max-num-batched-tokens to at most "
            f"{max_block_size}."
        )

    from vllm.platforms import current_platform

    # REBEL CR13 stores a step longer than a block across blocks, except in its
    # sparse attention kernels (DeepSeek-V3.2, GLM-5.3, MiniMax-M3).
    sparse = has_dsa_indexer(model_config) or "minimax_m3_sparse" in getattr(
        text_config, "layer_types", ()
    )
    crosses = max_num_batched_tokens > block_size
    if (
        crosses and (sparse or not current_platform.is_cr13())
    ) or block_size > max_block_size:
        lower = "max_num_batched_tokens <= " if crosses else ""
        raise ValueError(
            f"RBLN requires {lower}block_size <= max_block_size, "
            f"got {max_num_batched_tokens=}, {block_size=}, {max_block_size=}. "
            "Set --block-size within this range."
        )

    chunks = rbln_config.prefill_chunk_size or [max_num_batched_tokens]
    if max(chunks) > max_num_batched_tokens:
        raise ValueError(
            f"prefill_chunk_size={chunks} exceeds {max_num_batched_tokens=}."
        )
    # Bidirectional attention reads the whole prompt, so no chunk may split it.
    if encoder_only and model_config.max_model_len > max(chunks):
        raise ValueError(
            "An encoder-only model runs a prompt in one prefill step on RBLN, so "
            "the longest prefill chunk has to hold max_model_len; got "
            f"max_model_len={model_config.max_model_len}, "
            f"prefill_chunk_size={chunks}. Raise --max-num-batched-tokens (and "
            "--rbln-prefill-chunk-size, if set) or lower --max-model-len."
        )

    max_num_scheduled_tokens = scheduler_config.max_num_scheduled_tokens
    if (
        max_num_scheduled_tokens is not None
        and chunks != [max_num_batched_tokens]
        and max(chunks) > max_num_scheduled_tokens
    ):
        raise ValueError(
            f"prefill_chunk_size={chunks} exceeds {max_num_scheduled_tokens=}."
        )
    if (uses_gdn or uses_mamba2) and any(chunk % 128 for chunk in chunks):
        raise ValueError(
            "The RBLN GatedDeltaNet and Mamba-2 prefill kernels run in 128-token "
            "chunks; got "
            f"prefill_chunk_size={chunks}. Each has to be a multiple of 128 "
            "(--rbln-prefill-chunk-size, or --max-num-batched-tokens without it)."
        )
    # TODO(RBLN): The RBLN NIXL connector's resume trim takes
    # max_num_batched_tokens as the prefill chunk. Lifting the refusal means
    # pointing its sites at prefill_chunk_size; #1372 lists them.
    if min(chunks) < max_num_batched_tokens:
        kv_transfer = vllm_config.kv_transfer_config
        connectors = [] if kv_transfer is None else [kv_transfer.kv_connector]
        if connectors == ["MultiConnector"]:
            children = kv_transfer.kv_connector_extra_config.get("connectors", [])
            connectors = [child.get("kv_connector") for child in children]
        unsupported = [
            name
            for name, on in (
                (
                    "RBLN NIXL KV transfer",
                    any(
                        name
                        in (
                            "RblnNixlConnector",
                            "RblnNixlPullConnector",
                            "RblnNixlPushConnector",
                        )
                        for name in connectors
                    ),
                ),
                # The non-causal prefill mask is built at the longest chunk.
                (
                    "non-causal attention",
                    len(chunks) > 1 and vllm_config.attention_config.use_non_causal,
                ),
            )
            if on
        ]
        if unsupported:
            raise ValueError(
                f"prefill_chunk_size={chunks} below {max_num_batched_tokens=} "
                f"is not supported with {', '.join(unsupported)} on RBLN yet."
            )
    # Resolved here so the scheduler and runner read one value, and
    # compile_factors, which runs after this, keys "unset" and "set to the
    # budget" alike.
    rbln_config.prefill_chunk_size = chunks

    cache_config = vllm_config.cache_config
    if cache_config.enable_prefix_caching and _keeps_recurrent_state(vllm_config):
        # MambaModelConfig defaults it to the block size before this hook, so
        # another value is the user's.
        if (
            cache_config.mamba_block_size is not None
            and cache_config.mamba_block_size != block_size
        ):
            raise ValueError(
                "Prefix caching keeps a recurrent state a KV block on RBLN; "
                f"got --mamba-block-size {cache_config.mamba_block_size} and "
                f"--block-size {block_size}."
            )
        # A hit below the block reads the state a step stored at the prompt's
        # last unit boundary, and a step stores one only where it ends.
        unit = cache_config.prefix_match_unit
        if unit is not None and unit < block_size and unit % max(chunks):
            raise ValueError(
                "Prefix caching with a recurrent state hits a whole KV block or a "
                "multiple of the prefill chunk on RBLN; got "
                f"--prefix-match-unit {unit}, --block-size {block_size}, "
                f"prefill_chunk_size={chunks}."
            )
    if cache_config.enable_prefix_caching and has_short_conv_ring(model_config):
        threshold = scheduler_config.long_prefill_token_threshold
        chunk = min(max(chunks), threshold) if threshold > 0 else max(chunks)
        if block_size % chunk:
            raise ValueError(
                "Prefix caching on Inkling resumes the short-convolution ring that "
                "the step ending a KV block stored there, so prefill steps have to "
                f"end on every block boundary; got --block-size {block_size}, "
                f"prefill_chunk_size={chunks}, "
                f"long_prefill_token_threshold={threshold}."
            )

    if envs.VLLM_RBLN_COMPILE_ONLY and envs.VLLM_DISABLE_COMPILE_CACHE:
        # Compile-only compiles each graph and writes the .rbln artifact to
        # the compile cache (the runtime is built on a dummy device so no
        # NPU is needed). With the cache disabled there is nowhere to write
        # the artifact, so the two options are mutually exclusive.
        raise ValueError(
            "VLLM_RBLN_COMPILE_ONLY=1 needs the compile cache enabled "
            "to write compiled artifacts to disk; do not set "
            "VLLM_DISABLE_COMPILE_CACHE=1 together with it."
        )

    if _uses_model_parallel(parallel_config):
        if (
            parallel_config.data_parallel_size > 1
            and scheduler_config.max_num_batched_tokens % scheduler_config.max_num_seqs
            != 0
        ):
            raise ValueError(
                "max_num_batched_tokens must be divisible by max_num_seqs "
                "when DP enabled."
            )

        if (
            parallel_config.data_parallel_size > 1
            or parallel_config.enable_expert_parallel
        ) and not rbln_config.use_moe_tokens_mask:
            raise ValueError(
                "--rbln-use-moe-tokens-mask is required when DP or EP enabled: "
                "the mask marks padded tokens introduced by DP multicast. "
                "It is on by default; drop --no-rbln-use-moe-tokens-mask."
            )

    if rbln_config.use_dynamic_kv_cache is True:
        from vllm_rbln.v1.worker.utils import dynamic_kv_unsupported_reason

        if (reason := dynamic_kv_unsupported_reason(vllm_config)) is not None:
            raise ValueError(
                "--rbln-use-dynamic-kv-cache is set, but this configuration "
                f"cannot size its KV cache from the compiled placement: {reason}. "
                "Leave it unset to serve the pre-compile estimate."
            )

    if (
        vllm_config.speculative_config is not None
        and vllm_config.speculative_config.method == "dflash"
        and scheduler_config.max_num_scheduled_tokens
        != scheduler_config.max_num_batched_tokens
    ):
        # DFlash reserves no drafting slots (upstream's DFlash speculator
        # config), so the auto-computed budget is the whole of
        # max_num_batched_tokens and any other value was set explicitly.
        raise ValueError(
            "DFlash needs max_num_scheduled_tokens left auto-computed "
            f"(expected {scheduler_config.max_num_batched_tokens}, got "
            f"{scheduler_config.max_num_scheduled_tokens}): the prefill "
            "chunk has to stay at max_num_batched_tokens, which is also "
            "the compiled prefill length and the sub-block cache's "
            "granularity."
        )

    # Under PP the compiled per-stage decode batch is max_num_seqs // pp_size
    # (see decode_batch_size). Fail fast on an impossible config.
    pp_size = parallel_config.pipeline_parallel_size
    if pp_size > 1:
        max_num_seqs = scheduler_config.max_num_seqs
        if max_num_seqs < pp_size:
            raise ValueError(
                f"pipeline_parallel_size={pp_size} requires "
                f"max_num_seqs >= {pp_size} (got {max_num_seqs}); "
                f"per-stage decode batch would floor to 0."
            )
        if max_num_seqs % pp_size != 0:
            logger.warning(
                "max_num_seqs=%d is not a multiple of "
                "pipeline_parallel_size=%d; %d decode slot(s) will be unused.",
                max_num_seqs,
                pp_size,
                max_num_seqs % pp_size,
            )
        logger.info_once(
            "pipeline_parallel_size=%d, max_num_seqs=%d -> per-stage decode batch=%d.",
            pp_size,
            max_num_seqs,
            max_num_seqs // pp_size,
        )


def _override(vllm_config: "VllmConfig") -> None:
    rbln_config: RBLNConfig = vllm_config.additional_config
    from vllm.config import CompilationMode

    model_config = vllm_config.model_config

    if rbln_config.enforce_model_fp32:
        if model_config.dtype != torch.float32:
            # FIXME(RBLN): force model dtype into fp32 for graph compilation
            original_dtype = model_config.dtype
            model_config.dtype = torch.float32
            logger.info(
                "Overriding model_config.dtype from %s to %s.",
                original_dtype,
                model_config.dtype,
            )
    else:
        if model_config.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            logger.warning(
                "Unsupported dtype for RBLN: %s. Falling back to %s. "
                "Supported dtypes are torch.float32, torch.float16, "
                "and torch.bfloat16.",
                model_config.dtype,
                torch.float32,
            )
            model_config.dtype = torch.float32

    logger.info("Using model_config.dtype for RBLN: %s", model_config.dtype)

    if (
        _runs_gated_delta_net(vllm_config) or _runs_mamba2(vllm_config)
    ) and model_config.dtype.itemsize != 2:
        raise ValueError(
            "The GatedDeltaNet and Mamba-2 kernels take 16-bit activations on RBLN; "
            f"got dtype {model_config.dtype}."
        )
    if (
        _keeps_recurrent_state(vllm_config)
        and vllm_config.speculative_config is not None
        and model_config.dtype.itemsize != 2
    ):
        raise ValueError(
            "The MTP verify kernel of a recurrent state takes 16-bit activations on "
            f"RBLN; got dtype {model_config.dtype}."
        )

    text_config = model_config.hf_text_config
    if text_config.model_type == "glm5_next_text":
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        block_size = vllm_config.cache_config.block_size
        num_heads = text_config.linear_num_heads // tp_size
        state_bytes = text_config.linear_head_dim**2 * model_config.dtype.itemsize
        group_heads, rem = divmod(block_size * text_config.kv_lora_rank, state_bytes)
        if rem or not group_heads or num_heads % group_heads:
            head_block_size = state_bytes // text_config.kv_lora_rank
            raise ValueError(
                "GLM-5.3 on RBLN fills an fp8 MLA latent block with whole KDA head "
                f"states, so at TP {tp_size} --block-size must be {head_block_size} "
                f"times a divisor of the {num_heads} heads a rank holds (at most "
                f"{head_block_size * num_heads}); got {block_size}."
            )

    if vllm_config.compilation_config.mode != CompilationMode.NONE:
        logger.info(
            "vLLM compilation mode is not used on RBLN because "
            "@support_torch_compile is not supported. "
            "Overriding compilation_config.mode from %s to %s.",
            vllm_config.compilation_config.mode,
            CompilationMode.NONE,
        )
        vllm_config.compilation_config.mode = CompilationMode.NONE
        if (
            len(vllm_config.compilation_config.custom_ops) == 1
            and vllm_config.compilation_config.custom_ops[0] == "none"
        ):
            logger.debug(
                "Clearing compilation_config.custom_ops because "
                "vLLM compilation mode is disabled on RBLN."
            )
            vllm_config.compilation_config.custom_ops = []

    if not model_config.disable_cascade_attn:
        logger.warning(
            "Cascade attention is not supported on RBLN. "
            "Overriding model_config.disable_cascade_attn to True."
        )
        model_config.disable_cascade_attn = True

    cache_config = vllm_config.cache_config
    if (
        _keeps_recurrent_state(vllm_config)
        and cache_config.enable_prefix_caching
        and vllm_config.speculative_config is not None
        and cache_config.prefix_cache_retention_interval != 0
    ):
        # A verify step stores its first token's state and replays the accepted
        # drafts next step, so a block it crossed holds no state at its end. Retention
        # 0 caches only states a prefill stored (prompt end, shared-prefix junction).
        logger.warning(
            "Disabling prefix caching: a recurrent state on RBLN runs it with "
            "speculative decoding only at prefix_cache_retention_interval 0, got %s.",
            cache_config.prefix_cache_retention_interval,
        )
        cache_config.enable_prefix_caching = False
        # MambaModelConfig set these for prefix caching before this hook; back to
        # the values it uses without it.
        cache_config.mamba_cache_mode = "none"
        cache_config.mamba_block_size = model_config.max_model_len

    spec = vllm_config.speculative_config
    if (
        model_config.hf_text_config.model_type == "gemma4_text"
        and spec is not None
        and spec.use_gemma4_mtp()
        and not spec.disable_eagle_block_drop
    ):
        # The assistant reads the target's KV and writes none, so the EAGLE block
        # drop protects nothing. TODO(vllm>=0.34.1): delete with vllm#66234.
        logger.info("Gemma4 MTP: keeping the last block of a prefix hit.")
        spec.disable_eagle_block_drop = True


def _wire(vllm_config: "VllmConfig") -> None:
    rbln_config: RBLNConfig = vllm_config.additional_config
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config

    ec_config = vllm_config.ec_transfer_config
    manager_config = vllm_config.ec_manager_config
    if (
        ec_config is not None
        and ec_config.ec_connector == "RblnECCPUConnector"
        and not vllm_config.model_config.is_encoder_decoder
        and manager_config.encoder_cache_manager_cls is None
    ):
        # NOTE(RBLN): select eviction protection through the manager factory
        # so an explicitly configured cache manager is never replaced.
        manager_config.encoder_cache_manager_cls = (
            "vllm_rbln.v1.core.rbln_scheduler.RBLNEncoderCacheManager"
        )

    if parallel_config.worker_cls == "auto":
        parallel_config.worker_cls = "vllm_rbln.v1.worker.worker.RBLNWorker"

    # The async refusals have to precede the scheduler_cls assignment below,
    # which reads the flag they clear.
    if scheduler_config.async_scheduling and not rbln_config.use_custom_sampler:
        logger.warning(
            "Disabling asynchronous scheduling: --rbln-use-custom-sampler is "
            "required to keep in-flight sampled tokens on the device. "
            "Running synchronously."
        )
        scheduler_config.async_scheduling = False

    # TODO(yskim): Support speculative decoding on RBLN under async scheduling.
    if scheduler_config.async_scheduling and vllm_config.speculative_config is not None:
        logger.warning(
            "Disabling asynchronous scheduling: speculative decoding is "
            "not supported on RBLN under async scheduling, because the "
            "async path feeds one sampled token per step back into the "
            "next. Running synchronously."
        )
        scheduler_config.async_scheduling = False

    # TODO(yskim): Support PP on RBLN under async scheduling.
    if scheduler_config.async_scheduling and parallel_config.pipeline_parallel_size > 1:
        logger.warning(
            "Disabling asynchronous scheduling: pipeline parallelism is "
            "not supported on RBLN under async scheduling. Under PP the "
            "scheduler stops propagating sampled tokens and expects the "
            "runner to broadcast prev_sampled_token_ids from the last "
            "stage, which this runner does not do. Running synchronously."
        )
        scheduler_config.async_scheduling = False

    if scheduler_config.async_scheduling:
        # Only RBLNAsyncScheduler bumps num_output_placeholders at
        # schedule time, which is what lets the batch_queue fill.
        scheduler_config.scheduler_cls = (
            "vllm_rbln.v1.core.rbln_scheduler.RBLNAsyncScheduler"
        )
    else:
        scheduler_config.scheduler_cls = (
            "vllm_rbln.v1.core.rbln_scheduler.RBLNScheduler"
        )


def _setup_runtime_env(vllm_config: "VllmConfig") -> None:
    if not _uses_model_parallel(vllm_config.parallel_config):
        return

    os.environ["RBLN_CTX_STANDALONE"] = "1"
    if os.environ.get("RBLN_RUNTIME_FORCE_SYNC") == "1":
        logger.warning(
            "RBLN_RUNTIME_FORCE_SYNC=1 forces the synchronous runtime, "
            "which may cause performance degradation "
            "when using vLLM model parallel (TP, DP, EP, or PP)."
        )
