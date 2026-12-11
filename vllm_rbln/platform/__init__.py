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

import os
from typing import TYPE_CHECKING, Any

import torch
from vllm.v1.attention.backends.registry import AttentionBackendEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.logging import LoggingConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backends.mla.prefill.base import MLAPrefillBackend
    from vllm.v1.attention.backends.mla.prefill.selector import (
        MLAPrefillSelectorConfig,
    )
    from vllm.v1.attention.selector import AttentionSelectorConfig

    from vllm_rbln.config import ModelImpl
else:
    VllmConfig = None

import vllm.logger as vllm_logger
from torch._dynamo import register_backend
from vllm.logger import init_logger
from vllm.platforms import Platform, PlatformEnum

import vllm_rbln.logger
from vllm_rbln import envs

logger = init_logger(__name__)
# Earliest point at which `vllm.envs` is guaranteed to exist, and still before
# any engine code reads a variable.
envs.publish_to_vllm_envs()

_configure_upstream_logging = vllm_logger._configure_vllm_root_logger


def _configure_logging(config: "LoggingConfig | None" = None) -> None:
    _configure_upstream_logging(config)
    vllm_rbln.logger._sync_logging_config(config)


# No logging callback exists for a separate namespace. This must precede
# argument parsing and cover both model paths, before the patch registry runs.
vllm_logger._configure_vllm_root_logger = _configure_logging

# RBLN default for an unset max_num_seqs (upstream vLLM defaults to 256).
RBLN_DEFAULT_MAX_NUM_SEQS = 1
RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS = 512
# RBLN default for gpu_memory_utilization (upstream vLLM defaults to 0.92).
RBLN_DEFAULT_GPU_MEMORY_UTILIZATION = 0.93
# Superseded by RblnPlatform.device_control_env_var.
DEPRECATED_DEVICE_CONTROL_ENV_VAR = "RBLN_DEVICES"
CA_NAME_PREFIX = "RBLN-CA"


def bypass_backend(graph_module: torch.fx.GraphModule, example_inputs):
    return graph_module.forward


register_backend(name="bypass", compiler_fn=bypass_backend)


# The path this process runs, assigned by `_apply_model_impl`: from the
# environment at import, and from the arguments once they name it. Not read back
# off the environment, which carries what this process hands its children.
_MODEL_IMPL: "ModelImpl" = "optimum"


def _impl():
    """The module owning the selected model path.

    Imported lazily so the path modules can read this module's constants at
    their own import time, and one branch at a time so that neither path
    imports the other's module.
    """
    if _MODEL_IMPL == "vllm":
        from vllm_rbln.platform import vllm_impl

        return vllm_impl

    from vllm_rbln.platform import optimum_impl

    return optimum_impl


class RblnPlatform(Platform):
    _enum = PlatformEnum.OOT

    plugin_name: str = "rbln"
    # Placeholders. `_apply_model_impl` assigns the three from the model path.
    # Class attributes rather than properties, so that a process re-importing
    # this module under VLLM_WORKER_MULTIPROC_METHOD=spawn lands on the parent's
    # values without any extra plumbing.
    device_name: str = "cpu"
    device_type: str = "cpu"
    dist_backend: str = ""
    dispatch_key: str = "CPU"
    ray_device_key: str = "RBLN"
    device_control_env_var: str = "RBLN_VISIBLE_DEVICES"
    simple_compile_backend = "bypass"
    # Ray copies only the names `get_env_vars_to_copy` selects, and the leading
    # underscore that keeps the resolved path out of VLLM_RBLN_* misses its prefixes.
    additional_env_vars: list[str] = [envs.RESOLVED_MODEL_IMPL_ENV]

    @classmethod
    def import_kernels(cls) -> None:
        pass

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        if selected_backend is None:
            selected_backend = (
                AttentionBackendEnum.FLASH_ATTN_MLA
                if attn_selector_config.use_mla
                else AttentionBackendEnum.FLASH_ATTN
            )
        if selected_backend and selected_backend not in (
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.FLASH_ATTN_MLA,
        ):
            raise ValueError(f"Cannot use {selected_backend} backend on RBLN.")

        if attn_selector_config.use_sparse and not attn_selector_config.use_mla:
            raise NotImplementedError("Sparse Attention is not supported on RBLN.")

        logger.info("Using %s Backend", selected_backend)

        return selected_backend.get_path()

    @classmethod
    def get_mla_prefill_backend_cls(
        cls, mla_selector_config: "MLAPrefillSelectorConfig"
    ) -> "type[MLAPrefillBackend]":
        from vllm_rbln.v1.attention.backends.mla.flashattn_mla import (
            RBLNMLAPrefillBackend,
        )

        return RBLNMLAPrefillBackend

    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: "VllmConfig") -> str:
        return "vllm_rbln.v1.core.kv_cache_config_builder.RBLNKVCacheConfigBuilder"

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        # rebel is imported where it is used, so that the config hooks of this
        # package (vllm_impl) import in a process without rebel-compiler.
        import rebel

        # No NPU mounted (e.g., CPU-only compile worker): fall back to the env var
        # the compiler CI sets - RBLN_FORCE_NPU_NAME (RBLN_TARGET_SOC = legacy).
        device_name = (
            rebel.get_npu_name(device_id)
            or os.environ.get("RBLN_FORCE_NPU_NAME")
            or os.environ.get("RBLN_TARGET_SOC")
        )
        if not device_name:
            raise RuntimeError(
                "Could not determine the RBLN NPU name "
                f"(rebel.get_npu_name({device_id}) returned None). On a host "
                "without an NPU mounted (e.g., a CPU-only compile worker running "
                "with VLLM_RBLN_COMPILE_ONLY=1), set RBLN_FORCE_NPU_NAME to the "
                "target NPU (e.g., RBLN-CA25) so compilation can target it."
            )
        return device_name

    @classmethod
    def is_cr13(cls) -> bool:
        return cls.get_device_name().strip().upper() == "RBLN-CR13"

    @classmethod
    def is_ca(cls) -> bool:
        return cls.get_device_name().strip().upper().startswith(CA_NAME_PREFIX)

    @staticmethod
    def inference_mode():
        return torch.no_grad()

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        import rebel

        rebel.manual_seed(seed)

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """
        Set the device for the current platform.
        """
        logger.warning("set_device is not supported on RBLN.")
        pass

    @classmethod
    def _override_default_max_num_seqs(cls) -> None:
        """Default an unset max_num_seqs to RBLN_DEFAULT_MAX_NUM_SEQS.

        Wraps EngineArgs.get_batch_defaults() so RBLN's default applies to both
        `vllm serve` and `LLM(...)`. Explicit values are not None and untouched.
        """
        from vllm.engine.arg_utils import EngineArgs

        if getattr(EngineArgs, "_rbln_max_num_seqs_patched", False):
            return

        orig_get_batch_defaults = EngineArgs.get_batch_defaults.__func__

        def get_batch_defaults(cls_, world_size):
            from vllm.usage.usage_lib import UsageContext

            default_batched_tokens, _ = orig_get_batch_defaults(cls_, world_size)
            # Cover every usage context plus None (create_engine_config's
            # usage_context is UsageContext | None);
            # otherwise .get(ctx, DEFAULT_MAX_NUM_SEQS) falls through to 128.
            default_max_num_seqs = {
                ctx: RBLN_DEFAULT_MAX_NUM_SEQS for ctx in UsageContext
            }
            default_max_num_seqs[None] = RBLN_DEFAULT_MAX_NUM_SEQS
            return default_batched_tokens, default_max_num_seqs

        EngineArgs.get_batch_defaults = classmethod(get_batch_defaults)
        EngineArgs._rbln_max_num_seqs_patched = True

    @classmethod
    def _capture_model_impl(cls) -> None:
        """Adopt the model path as soon as the arguments name it.

        `create_engine_config` is where `additional_config` first exists parsed,
        and `pre_register_and_update()` is its first statement but takes no
        arguments, so it is wrapped instead. `register_ops` installs the wrapper,
        being the one hook both `vllm serve` and `LLM(...)` reach before the
        config is built. Not a registry patch: the registry applies from inside
        `create_engine_config`, too late to wrap it, and `patches/` is the
        vllm model path's alone while this has to run on both.
        """
        from vllm.config.utils import replace
        from vllm.engine.arg_utils import EngineArgs

        from vllm_rbln.config import resolve_model_impl

        if getattr(EngineArgs, "_rbln_model_impl_patched", False):
            return

        orig_create_engine_config = EngineArgs.create_engine_config

        def create_engine_config(self, *args, **kwargs):
            model_impl = resolve_model_impl(
                self.additional_config, self.model_impl, engine_args=self
            )
            if (
                model_impl == "vllm"
                and (legacy := envs.VLLM_RBLN_USE_DEVICE_TENSOR) is not None
            ):
                if legacy.lower() not in ("true", "1"):
                    raise ValueError(
                        "The vllm model path no longer supports host-tensor execution. "
                        "Unset VLLM_RBLN_USE_DEVICE_TENSOR to run with device tensors."
                    )
                logger.warning_once(
                    "VLLM_RBLN_USE_DEVICE_TENSOR is deprecated. Unset it: "
                    "the vllm model path always uses device tensors."
                )
            # Upstream reads this field too, and there `transformers` means its
            # own Transformers backend, which refuses several of the models
            # optimum-rbln supports. Hand the default back so that resolution is
            # the one it would have done without us.
            self.model_impl = "auto"
            if model_impl == "vllm" and self.max_num_batched_tokens is None:
                self.max_num_batched_tokens = RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
            _apply_model_impl(model_impl)
            if model_impl == "vllm" and _encoder_device(self.additional_config) == (
                "cpu"
            ):
                # NOTE(RBLN): --rbln-encoder-device cpu. Upstream builds the
                # DeviceConfig below from this, and the worker hands that device
                # to the runner: model loading, input staging and the encoder
                # all follow it. A spawned process re-imports this module onto
                # `rbln` and reads the device off the config it is handed.
                RblnPlatform.device_type = "cpu"
            # TODO(vllm-rbln>=0.14.0): delete the legacy chunk-size alias.
            if model_impl == "optimum" and self.max_num_batched_tokens is not None:
                from vllm_rbln.config import build_optimum_rbln_config
                from vllm_rbln.utils.optimum.registry import is_chunked_prefill_arch

                logger.warning_once(
                    "--max-num-batched-tokens (max_num_batched_tokens) on the "
                    "optimum model impl is deprecated and will be removed in "
                    "0.14.0. To set the prefill chunk size explicitly, use "
                    "--rbln-prefill-chunk-size."
                )
                if is_chunked_prefill_arch(self.create_model_config().hf_config):
                    rbln_config = build_optimum_rbln_config(self.additional_config)
                    chunk = rbln_config.single_prefill_chunk_size
                    if chunk is not None and chunk != self.max_num_batched_tokens:
                        raise ValueError(
                            "Conflicting prefill chunk size: "
                            f"max_num_batched_tokens ({self.max_num_batched_tokens}) "
                            f"!= prefill_chunk_size ({chunk}). Set only "
                            "--rbln-prefill-chunk-size."
                        )
                    self.additional_config = replace(
                        rbln_config, prefill_chunk_size=[self.max_num_batched_tokens]
                    )
                self.max_num_batched_tokens = None
            return orig_create_engine_config(self, *args, **kwargs)

        EngineArgs.create_engine_config = create_engine_config
        EngineArgs._rbln_model_impl_patched = True

    @classmethod
    def _adopt_deprecated_device_control_env_var(cls) -> None:
        """Fold ``RBLN_DEVICES`` into ``device_control_env_var`` and unset it.

        The runtime takes both names but prefers ``RBLN_DEVICES``, so one left
        in the environment would override the pool a worker narrows itself to
        and put every rank on the same NPUs.
        """
        legacy = os.environ.pop(DEPRECATED_DEVICE_CONTROL_ENV_VAR, None)
        if legacy is None:
            return
        in_effect = os.environ.setdefault(cls.device_control_env_var, legacy)
        logger.warning_once(
            "%s is deprecated and will be removed in a future release. Please "
            "use %s instead; this run uses %s=%s.",
            DEPRECATED_DEVICE_CONTROL_ENV_VAR,
            cls.device_control_env_var,
            cls.device_control_env_var,
            in_effect,
        )

    @classmethod
    def pre_register_and_update(
        cls, parser: "FlexibleArgumentParser | None" = None
    ) -> None:
        # Early enough that vLLM has read neither the device-control env var nor
        # max_num_seqs, which is still None here.
        cls._adopt_deprecated_device_control_env_var()
        cls._override_default_max_num_seqs()

        if parser is None:
            # Post-parse window: create_engine_config calls this as its first
            # statement, so the replacements land before anything reads them.
            _impl().patch_upstream()
            return

        for action in parser._actions:
            if action.dest == "device":
                action.choices.append("rbln")
            elif action.dest == "block_size":
                action.choices = None  # Override choices
            elif action.dest == "gpu_memory_utilization":
                action.default = RBLN_DEFAULT_GPU_MEMORY_UTILIZATION

        # Not dispatched: the flags cover both paths, because which one runs is
        # not known until the arguments are parsed.
        from vllm_rbln.config import add_rbln_cli_args

        add_rbln_cli_args(parser)

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: VllmConfig) -> None:
        """Default gpu_memory_utilization to RBLN_DEFAULT_GPU_MEMORY_UTILIZATION.

        The field has no unset sentinel: EngineArgs and LLM.__init__ both bake
        upstream's default in before any platform hook runs, so a value equal to
        upstream's own default is the only sign that the user left it alone. An
        explicit value equal to that default is therefore raised as well.
        """
        from vllm.config import CacheConfig

        cache_config = vllm_config.cache_config
        if cache_config.gpu_memory_utilization == CacheConfig.gpu_memory_utilization:
            cache_config.gpu_memory_utilization = RBLN_DEFAULT_GPU_MEMORY_UTILIZATION

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        ec_config = vllm_config.ec_transfer_config
        if (
            vllm_config.is_mm_encoder_only
            and ec_config is not None
            and ec_config.is_ec_consumer
        ):
            raise ValueError(
                "--mm-encoder-only skips the language model, so it cannot be used "
                "on an EC consumer."
            )

        if vllm_config.model_config.enforce_eager:
            raise ValueError("--enforce-eager is not supported on RBLN.")

        _impl().check_and_update(vllm_config)

        parallel_config = vllm_config.parallel_config
        if parallel_config.distributed_executor_backend not in (None, "mp", "uni"):
            logger.warning(
                "%s is not supported on RBLN. Keeping the selected distributed "
                "executor backend; use 'mp' for supported multi-worker execution.",
                parallel_config.distributed_executor_backend,
            )

    @classmethod
    def validate_request(
        cls,
        processed_inputs: "EngineInput",
        params: "SamplingParams | PoolingParams",
    ) -> None:
        _impl().validate_request(processed_inputs, params)

    @classmethod
    def register_custom_kv_cache_specs(cls, vllm_config: "VllmConfig") -> None:
        from vllm.v1.kv_cache_interface import MambaSpec
        from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

        from vllm_rbln.v1.kv_cache import (
            RBLNDeepseekV4WindowManager,
            RBLNDeepseekV4WindowSpec,
            RBLNMambaManager,
            RBLNMambaSpec,
            RBLNSlidingWindowManager,
            RBLNSlidingWindowSpec,
        )

        KVCacheSpecRegistry.register(
            RBLNSlidingWindowSpec,
            RBLNSlidingWindowManager,
            uniform_type_base_spec=RBLNSlidingWindowSpec,
        )
        KVCacheSpecRegistry.register(
            RBLNDeepseekV4WindowSpec,
            RBLNDeepseekV4WindowManager,
            uniform_type_base_spec=RBLNDeepseekV4WindowSpec,
        )
        KVCacheSpecRegistry.register(
            RBLNMambaSpec, RBLNMambaManager, uniform_type_base_spec=MambaSpec
        )

    @classmethod
    def is_pin_memory_available(cls):
        logger.warning("Pin memory is not supported on RBLN.")
        return False

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm_rbln.distributed.rbln_communicator.RblnCommunicator"  # noqa

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm_rbln.lora.punica_wrapper.punica_rbln.PunicaWrapperRBLN"

    @classmethod
    def can_update_inplace(cls) -> bool:
        return False

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def get_nixl_supported_devices(cls) -> dict[str, tuple[str, ...]]:
        # Map each execution device type to its supported NIXL KV buffer devices.
        return {"rbln": ("rbln", "cpu")}

    @classmethod
    def get_nixl_memory_type(cls) -> str | None:
        return "DRAM"

    @classmethod
    def discover_numa_topology(cls) -> list[list[int]]:
        """
        Discover NUMA topology and keep the last physical core of each numa
        into one core group list for nixl start_kv_load()
        """
        return []

    @classmethod
    def set_additional_forward_context(cls, *args, **kwargs) -> dict[str, Any]:
        """
        Set some additional forward context for the current platform if needs.
        """
        additional_kwargs: dict[str, Any] = {}
        if "kv_cache_bases" in kwargs:
            additional_kwargs["kv_cache_bases"] = kwargs["kv_cache_bases"]

        return additional_kwargs


def _encoder_device(additional_config: Any) -> str | None:
    """`encoder_device` as the arguments give it, ahead of the resolved config:
    a mapping of field names, or a config built by the caller."""
    if isinstance(additional_config, dict):
        return additional_config.get("encoder_device")
    return getattr(additional_config, "encoder_device", None)


def _apply_model_impl(model_impl: "ModelImpl", *, publish: bool = True) -> None:
    """Adopt `model_impl`, and publish it for the processes this one spawns.

    Called at import, where only the environment names the path, and again once
    the arguments do -- ahead of the `DeviceConfig` that reads `device_type`.
    Everything the path decides is mapped here and nowhere else.

    Only a caller that resolved the path publishes it. The import-time answer is
    a guess while the deprecated variable still selects the path, and
    `register_ops` reads the variable as proof that someone resolved it.
    """
    global _MODEL_IMPL

    _MODEL_IMPL = model_impl
    if publish:
        os.environ[envs.RESOLVED_MODEL_IMPL_ENV] = model_impl
    on_rbln = model_impl == "vllm"
    RblnPlatform.device_name = "rbln" if on_rbln else "cpu"
    RblnPlatform.device_type = "rbln" if on_rbln else "cpu"
    RblnPlatform.dist_backend = "rbln-ccl" if on_rbln else ""


_apply_model_impl(envs.model_impl_from_env(), publish=False)  # type: ignore[arg-type]
