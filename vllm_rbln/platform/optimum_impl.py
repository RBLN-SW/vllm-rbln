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

"""The optimum-rbln model path's half of the platform hooks."""

import contextlib
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.inputs.engine import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams

    from vllm_rbln.config import OptimumRBLNConfig

logger = init_logger(__name__)

# validate_request gets no config, so check_and_update keeps this process's --
# the last one built, so this assumes one engine per process, as a server has.
_vllm_config: "VllmConfig | None" = None

_ec_connector_registered = False


def register_ec_connector() -> None:
    """Register RblnECCPUConnector, which the vllm model path registers too.

    That path registers it from its patch registry, which this path does not
    apply, so each registers it only in its own processes. Like the registry,
    ``register_ops`` covers a process that inherits the path and
    ``patch_upstream`` the one that resolves it.
    """
    from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

    global _ec_connector_registered
    # Upstream refuses a second registration of a name, and a process that
    # builds a second engine reaches patch_upstream again.
    if _ec_connector_registered:
        return
    ECConnectorFactory.register_connector(
        "RblnECCPUConnector",
        "vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector",
        "RblnECCPUConnector",
    )
    _ec_connector_registered = True


def patch_upstream() -> None:
    from vllm.v1.sample.ops import topk_topp_sampler

    register_ec_connector()
    # Upstream selects Triton filtering without a platform dispatch hook.
    # The optimum path does not apply the vllm path's patch registry.
    topk_topp_sampler.apply_top_k_top_p = topk_topp_sampler.apply_top_k_top_p_pytorch


def validate_request(
    processed_inputs: "EngineInput", params: "SamplingParams | PoolingParams"
) -> None:
    # A refusal here reaches the client as a request error. Raised in the
    # runner, the same refusal would stop the engine.
    from vllm.exceptions import VLLMValidationError
    from vllm.sampling_params import SamplingParams

    from vllm_rbln.v1.worker.sample.sampler import unsupported_sampling_params

    if not isinstance(params, SamplingParams):
        return
    unsupported = unsupported_sampling_params(params)
    if params.thinking_token_budget is not None:
        unsupported.append("thinking_token_budget")
    if params.trace_decode_token_ids:
        unsupported.append("trace_decode_token_ids")
    if unsupported:
        raise VLLMValidationError(
            f"The optimum model path does not support {', '.join(unsupported)}.",
            parameter=unsupported[0],
        )
    assert _vllm_config is not None, "validate_request ran before check_and_update"
    rbln_config: OptimumRBLNConfig = _vllm_config.additional_config
    if (
        rbln_config.use_custom_sampler
        and params.seed is not None
        and params.temperature != 0.0
    ):
        raise VLLMValidationError(
            "The RBLN sampler does not support per-request seeds. Restart "
            "with --no-rbln-use-custom-sampler for seeded sampling.",
            parameter="seed",
            value=params.seed,
        )


def check_and_update(vllm_config: "VllmConfig") -> None:
    from vllm_rbln.config import build_optimum_rbln_config
    from vllm_rbln.utils.optimum.configuration import sync_vllm_and_optimum
    from vllm_rbln.utils.optimum.predicates import (
        forces_fp32_dtype,
        is_qwen3_embedding,
    )
    from vllm_rbln.utils.optimum.registry import (
        get_rbln_model_info,
        is_encoder_pooling_arch,
        is_multi_modal,
    )

    global _vllm_config

    assert vllm_config.speculative_config is None, (
        "Speculative decoding is not supported on the optimum model impl. "
        "Set --model-impl vllm to use it."
    )
    if vllm_config.cache_config.kv_sharing_fast_prefill:
        raise ValueError(
            "--kv-sharing-fast-prefill is not supported on the optimum model impl."
        )
    ec_config = vllm_config.ec_transfer_config
    if ec_config is not None:
        if ec_config.ec_connector != "RblnECCPUConnector":
            raise ValueError(
                "The optimum model impl supports only the RblnECCPUConnector "
                f"EC connector, not {ec_config.ec_connector!r}."
            )
        if ec_config.ec_role == "ec_both":
            raise ValueError(
                "ec_role 'ec_both' is not supported on the optimum model impl. "
                "Run an 'ec_producer' and an 'ec_consumer' instead."
            )
    # Only an EC producer loads the encoder alone.
    if vllm_config.is_mm_encoder_only and not (
        ec_config is not None and ec_config.is_encode_only
    ):
        raise ValueError(
            "--mm-encoder-only is supported on the optimum model impl only for "
            "an EC producer (--ec-transfer-config with ec_role 'ec_producer')."
        )

    # Everything below, and the sync at the end, reads additional_config as an
    # OptimumRBLNConfig. The sync also writes its derived fields back.
    vllm_config.additional_config = build_optimum_rbln_config(
        vllm_config.additional_config
    )
    # A watermark replaces the noise a token is drawn with, and the RBLN
    # sampling ops draw with their own.
    if (
        vllm_config.additional_config.use_custom_sampler
        and getattr(vllm_config, "watermark_config", None) is not None
    ):
        raise ValueError(
            "watermark_config needs the eager sampler on RBLN. Pass "
            "--no-rbln-use-custom-sampler."
        )

    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    scheduler_config = vllm_config.scheduler_config

    # Raises if the architecture has no optimum-rbln counterpart. Must run
    # before the remap below, which rewrites it to an optimum-rbln-internal
    # name. vLLM has already rejected anything it cannot resolve itself, so
    # this only has to cover the RBLN side.
    get_rbln_model_info(model_config)

    if is_qwen3_embedding(model_config):
        # Qwen3-Embedding and Qwen3-VL-Embedding ship the generation
        # architecture, but optimum-rbln compiles an embedder as the bare
        # backbone, `Qwen3Model` or `Qwen3VLModel`.
        model_config.hf_config.architectures = [
            "Qwen3VLModel" if is_multi_modal(model_config.hf_config) else "Qwen3Model"
        ]

    if model_config.multimodal_config is not None:
        # Optimum visual graphs expect pixels normalized by the CPU processor.
        model_config.multimodal_config.mm_device_do_normalize = False

    if forces_fp32_dtype(model_config):
        model_config.dtype = torch.float32

    if parallel_config.worker_cls == "auto":
        parallel_config.worker_cls = (
            "vllm_rbln.v1.worker.optimum_worker.RBLNOptimumWorker"
        )
    scheduler_config.scheduler_cls = (
        "vllm_rbln.v1.core.optimum_scheduler.RBLNOptimumScheduler"
    )
    # Optimum model runner doesn't support async scheduling.
    if scheduler_config.async_scheduling:
        logger.warning(
            "Disabling asynchronous scheduling: the optimum model runner "
            "does not support it. Running synchronously. Set "
            "--model-impl vllm to use the runner that does."
        )
    scheduler_config.async_scheduling = False

    assert parallel_config.tensor_parallel_size == 1, (
        "Cannot set tensor_parallel_size on the optimum model path. "
        "Use --rbln-num-devices-per-local-rank to compile the model with RSD, "
        "or set --model-impl vllm."
    )
    assert parallel_config.pipeline_parallel_size == 1, (
        "Pipeline parallelism is not supported on the optimum model path. "
        "Set --model-impl vllm to use it."
    )
    # T5EncoderModel is encoder-only but inherits T5Config which has
    # is_encoder_decoder=True. This causes vllm to route inputs
    # through the enc-dec path, prepending decoder_start_token_id and
    # breaking CLS pooling. Set it to False for pooling models.
    # ModelConfig.is_encoder_decoder is a @cached_property that's
    # already evaluated by this point, so invalidate the cache too.
    hf_config = model_config.hf_config
    if is_encoder_pooling_arch(hf_config) and getattr(
        hf_config, "is_encoder_decoder", False
    ):
        hf_config.is_encoder_decoder = False
        with contextlib.suppress(KeyError):
            del model_config.__dict__["is_encoder_decoder"]

    # When the sliding window is at least max_model_len, drop it as
    # --disable-sliding-window does. This keeps vLLM in sync with optimum-rbln's
    # RBLNPhi3ForCausalLM
    text_config = model_config.hf_text_config
    window = getattr(text_config, "sliding_window", None)
    if (
        "Phi3ForCausalLM" in (model_config.architectures or [])
        and window is not None
        and window >= model_config.max_model_len
    ):
        text_config.sliding_window = None

    disable_unsupported_prefix_caching(vllm_config)
    sync_vllm_and_optimum(vllm_config)

    if (
        model_config.runner_type == "generate"
        and getattr(hf_config, "head_dtype", None) is not None
        and model_config.head_dtype != model_config.dtype
    ):
        raise ValueError(
            "A separate head_dtype is unsupported for generation with "
            "--model-impl optimum. "
            "For a separate LM head dtype, use --model-impl vllm."
        )
    _vllm_config = vllm_config


def _disable_prefix_caching(vllm_config: "VllmConfig", reason: str) -> None:
    """Disable prefix caching with warning message."""
    logger.warning(
        "Prefix caching is not available for %s. It has been automatically disabled.",
        reason,
    )
    vllm_config.cache_config.enable_prefix_caching = False


def _uses_sliding_window(hf_config) -> bool:
    """Whether any layer uses sliding-window attention. Reads the text
    sub-config (multimodal composites nest it), honors a
    ``use_sliding_window=False`` opt-out, and treats a sliding ``layer_types``
    entry as sliding. Errs toward True (disabling prefix caching is safe).
    """
    config = (
        hf_config.get_text_config()
        if hasattr(hf_config, "get_text_config")
        else hf_config
    )
    # use_sliding_window is a Qwen2-only opt-out flag; models without it
    # (Gemma/Mistral) are judged by sliding_window/layer_types, so default
    # to True (no opt-out) to avoid short-circuiting their detection.
    if not getattr(config, "use_sliding_window", True):
        return False
    if getattr(config, "sliding_window", None) is not None:
        return True
    layer_types = getattr(config, "layer_types", None) or []
    return any("sliding" in str(layer_type).lower() for layer_type in layer_types)


def disable_unsupported_prefix_caching(vllm_config: "VllmConfig") -> None:
    from vllm_rbln.utils.optimum.predicates import is_qwen3_reranker
    from vllm_rbln.utils.optimum.registry import (
        is_decoder_pooling_arch,
        is_enc_dec_arch,
        is_encoder_pooling_arch,
    )

    if not vllm_config.cache_config.enable_prefix_caching:
        return
    # An EC producer runs only the (vision) encoder and never executes the
    # LLM, so it holds no KV cache. Prefix caching there is a no-op and its
    # KV-cache manager is only a placeholder, so disable it explicitly.
    ec = getattr(vllm_config, "ec_transfer_config", None)
    if ec is not None and ec.is_ec_producer and not ec.is_ec_consumer:
        _disable_prefix_caching(vllm_config, "EC producer (encoder-only)")
        return

    model_config = vllm_config.model_config
    hf_config = model_config.hf_config

    if is_qwen3_reranker(model_config):
        _disable_prefix_caching(vllm_config, "Qwen3 reranker models")
    elif is_enc_dec_arch(hf_config):
        _disable_prefix_caching(vllm_config, "encoder-decoder models")
    elif is_encoder_pooling_arch(hf_config):
        _disable_prefix_caching(vllm_config, "encoder pooling models")
    elif (
        is_decoder_pooling_arch(hf_config)
        and model_config.pooler_config.seq_pooling_type != "LAST"
    ):
        _disable_prefix_caching(vllm_config, "decoder pooling without LAST pooling")
    elif model_config.is_hybrid:
        _disable_prefix_caching(vllm_config, "hybrid models")
        # vLLM already set these for prefix caching before this hook ran.
        # Reset them to the values it uses when prefix caching is off.
        cache_config = vllm_config.cache_config
        cache_config.mamba_block_size = model_config.max_model_len
        cache_config.mamba_cache_mode = "none"
    elif _uses_sliding_window(hf_config):
        _disable_prefix_caching(vllm_config, "sliding window models")
    elif (getattr(hf_config, "quantization_config", None) or {}).get("kv_cache_scheme"):
        _disable_prefix_caching(vllm_config, "quantized KV cache models")
