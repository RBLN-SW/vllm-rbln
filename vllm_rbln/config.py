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

"""RBLN options for the vllm model path.

On this path the config *is* `VllmConfig.additional_config`, which
`check_and_update_config` replaces with the resolved object. Being a
`VllmConfig` field is what carries it to every worker in the config pickle,
and what makes `VllmConfig.compute_hash()` call our `compute_hash`.
`platform/__init__.py` gates all of it on the model path.

Resolution order, highest first:

  1. `additional_config`, one of the two config classes or a dict of field
     names. The `--rbln-*` flags write into it. Which class it resolves into is
     upstream's `--model-impl` to say, and a built config says it by being one.
  2. `VLLM_RBLN_<FIELD>`, read through `envs.py` so the parsing there still
     applies. `_ENV_PROBE` lists the names that break the pattern.
  3. the field default

`envs.py` still carries the variables and their parsing. The options that stay
there rather than move -- a patch condition reads two of them before this config
exists, and the rest are bring-up knobs -- are not fields here.
"""

import argparse
import os
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from pydantic import Field, field_validator
from vllm.config.utils import config as vllm_config_dataclass

from vllm_rbln.logger import init_logger

if TYPE_CHECKING:
    # `Field` here is pydantic's, which a field definition below calls.
    from dataclasses import Field as DataclassField

    from vllm.utils.argparse_utils import FlexibleArgumentParser


logger = init_logger(__name__)

_GROUP_TITLE = "RBLNConfig"

# No `--rbln-*` flag; the field's own docstring says why. Still accepted through
# `additional_config`, which is how one of them arrives before the config exists.
_NO_FLAG = {"no_flag": True}

# Written by the config sync, from the compiled artifact or from other fields. A
# value given here is overwritten, and hashing it would key the compile cache on
# something derived from the artifact the key is looking for.
_DERIVED = {"no_flag": True, "derived": True}

# Sampler graphs compile with use_cache=False, so they never enter the bundle.
_UNHASHED_SAMPLER_FIELDS = frozenset({"use_custom_sampler", "use_fused_sampling"})

ModelImpl = Literal["vllm", "optimum"]

DecodeBatchBucketStrategy = Literal["exponential", "linear", "manual"]
CompileDtype = Literal["", "float16", "bfloat16"]


@vllm_config_dataclass
class RBLNConfigBase:
    """RBLN NPU options that are not specific to one model path."""

    use_custom_sampler: bool = True
    """Use the customized RBLN sampler."""

    use_fused_sampling: bool = False
    """Run the sampling step's logits processing inside the compiled sampling
    graph: repetition / frequency / presence penalties and logit bias, on the
    vocab chunks they touch, and min_p. Needs `use_custom_sampler`."""

    sub_block_size: int | None = Field(default=None, gt=0)
    """Token granularity for prefix cache hit calculation.
    If None, uses the longest prefill_chunk_size that divides block_size.
    """

    prefill_chunk_size: list[int] | None = None
    """Compiled prefill graph lengths, separate from the scheduling token budget.

    The vllm model path accepts multiple lengths and chooses the shortest that
    fits each chunk. If unset, it uses [max_num_batched_tokens].

    The optimum model path accepts exactly one length. If unset, it uses
    optimum-rbln's default for compilation or the pre-compiled model's chunk size.
    """

    @field_validator("prefill_chunk_size", mode="before")
    @classmethod
    def _normalize_prefill_chunk_size(cls, value: Any) -> Any:
        return [value] if isinstance(value, int) else value


@vllm_config_dataclass
class RBLNConfig(RBLNConfigBase):
    """RBLN NPU options for the vllm model path."""

    enforce_model_fp32: bool = False
    """Force the model dtype to fp32 instead of model_config.dtype."""

    use_custom_kernel: bool = False
    """Use the custom RBLN kernels."""

    use_dynamic_kv_cache: bool | None = None
    """Size the KV cache from the compiled placement and the device instead of
    the pre-compile estimate. Unset, a configuration the path cannot size turns
    it off on its own; True refuses such a configuration at start-up; False
    keeps the estimate."""

    enable_sub_block_cache: bool = True
    """Enable sub-block prefix caching, at `sub_block_size` granularity."""

    prefill_chunk_size: list[int] | None = None
    """Lengths the prefill graphs are compiled at. A prefill step runs the
    shortest that holds its chunk, and the longest is the longest prefill chunk
    the scheduler hands one, below the `max_num_batched_tokens` step budget. A
    single length keeps one prefill graph. If None, uses
    `max_num_batched_tokens`."""

    specialize_moe_decode: bool = True
    """Specialize the case where every instance is at the decode stage."""

    use_moe_tokens_mask: bool = True
    """Apply the tokens mask to the MoE expert kernel."""

    use_all2all_dispatch: bool = False
    """Use all2all dispatch instead of all-gather for MoE DP dispatch."""

    use_all2all_combine: bool = False
    """Use all2all combine instead of reduce-scatter for MoE DP combine."""

    decode_batch_bucket_strategy: DecodeBatchBucketStrategy = "exponential"
    """How the decode batch buckets are laid out."""

    decode_batch_bucket_min: int = 1
    """Smallest decode batch bucket."""

    decode_batch_bucket_step: int = 2
    """Step between decode batch buckets."""

    decode_batch_bucket_limit: int = 1
    """Largest decode batch bucket."""

    decode_batch_bucket_manual_buckets: list[int] = field(default_factory=list)
    """Explicit decode batch sizes, used when the strategy is `manual`."""

    encoder_token_budgets: list[int] = field(default_factory=list)
    """Output-token capacities of compiled encoder graphs, shared across modalities.
    Empty lets the model choose: MiniMax-M3 takes the processor upper bounds of
    the enabled modalities, Gemma4 every supported soft token budget one prefill
    step holds (the largest is the most a request's image may take), Qwen3.5
    powers of two from 128 up to the longest prefill chunk (512 at least) and
    the processor upper bound for an image or a video frame."""

    use_w8a8: bool = False
    """Opt in to W8A8. W8A16 runs on every RBLN NPU, W8A8 only on the ones
    whose kernels take an fp8 activation."""

    compile_dtype: CompileDtype = ""
    """dtype the compiled graphs run in on the device. Empty keeps the
    compiler's per-target default."""

    multi_block_store: bool | None = field(default=None, metadata=_NO_FLAG)
    """Whether the NPU stores a step longer than a block across blocks (REBEL
    CR13). The platform's config hook sets it from the host's NPU when unset,
    and to False on a host that cannot name its NPU. No flag: a serve runs on
    the NPU it finds. A tool that runs the config hooks or the scheduler without
    an NPU gives it here."""

    def compute_hash(self) -> str:
        """Hash of the fields that change the compiled artifact.

        `VllmConfig.compute_hash()` calls this and `mega_cache` uses that for
        its bundle key, so changing a field listed below keeps the compiled
        graphs.
        """
        from vllm.config.utils import get_hash_factors, hash_factors

        ignored_factors = _UNHASHED_SAMPLER_FIELDS | {
            # Sub-block caching changes what runs, not what is built.
            "enable_sub_block_cache",
            "sub_block_size",
            "encoder_token_budgets",
            # Follows the host's NPU, which mega_cache keys its bundle on.
            "multi_block_store",
        }
        factors = get_hash_factors(self, ignored_factors)
        # Unset and True build the same graph; only False changes the artifact.
        factors["use_dynamic_kv_cache"] = self.use_dynamic_kv_cache is not False
        return hash_factors(factors)

    @property
    def max_prefill_chunk_size(self) -> int:
        """The longest prefill chunk."""
        assert self.prefill_chunk_size is not None  # resolved at start-up
        return max(self.prefill_chunk_size)

    def __post_init__(self) -> None:
        buckets = self.decode_batch_bucket_manual_buckets
        if any(b <= 0 for b in buckets):
            raise ValueError("decode_batch_bucket_manual_buckets must all be > 0")
        if len(buckets) != len(set(buckets)):
            raise ValueError("decode_batch_bucket_manual_buckets must be unique")
        if self.decode_batch_bucket_strategy == "manual" and not buckets:
            raise ValueError(
                "decode_batch_bucket_strategy='manual' needs at least one entry "
                "in decode_batch_bucket_manual_buckets"
            )
        budgets = self.encoder_token_budgets
        if any(b <= 0 for b in budgets):
            raise ValueError("encoder_token_budgets must all be > 0")
        if len(budgets) != len(set(budgets)):
            raise ValueError("encoder_token_budgets must be unique")
        sizes = self.prefill_chunk_size
        if sizes is not None:
            if not sizes:
                raise ValueError("prefill_chunk_size must not be empty")
            if any(s <= 0 for s in sizes):
                raise ValueError("prefill_chunk_size must all be > 0")
            if len(sizes) != len(set(sizes)):
                raise ValueError("prefill_chunk_size must be unique")
            self.prefill_chunk_size = sorted(sizes)


@dataclass(frozen=True)
class OptimumWeightsIdentity:
    source: Literal["local", "hub"]
    value: str


@dataclass
class OptimumRBLNCompileConfig:
    """Resolved model compilation settings shared by cache hashing and compilation.

    Must remain serializable for worker transfer via `additional_config`.
    """

    model: str
    dtype: Any
    model_cls: str
    rbln_config: dict[str, Any]
    # Keep third-party config dataclasses opaque to pydantic validation.
    hf_config: Any
    npu_name: str
    weights_identity: OptimumWeightsIdentity | None = None


@vllm_config_dataclass
class OptimumRBLNConfig(RBLNConfigBase):
    """RBLN NPU options for the optimum-rbln model path."""

    @field_validator("prefill_chunk_size")
    @classmethod
    def _validate_prefill_chunk_size(cls, value: list[int] | None) -> list[int] | None:
        if value is not None:
            if len(value) != 1:
                raise ValueError(
                    "The optimum model path requires exactly one prefill_chunk_size."
                )
            if value[0] <= 0:
                raise ValueError("prefill_chunk_size must be greater than 0")
        return value

    @property
    def single_prefill_chunk_size(self) -> int | None:
        """The single prefill length used by optimum-rbln."""
        return (
            self.prefill_chunk_size[0] if self.prefill_chunk_size is not None else None
        )

    num_devices_per_local_rank: int = 1
    """Number of NPU devices assigned to each local rank."""

    optimum_overrides: dict[str, Any] = field(default_factory=dict)
    """Entries for optimum-rbln's own model config, laid over what vllm-rbln
    derives from the vLLM settings when the model is compiled. With a
    pre-compiled model only the `device` entries apply."""

    num_blocks_override: int | None = field(default=None, metadata=_NO_FLAG)
    """`--num-gpu-blocks-override` as given, before the prefix-cache block ratio
    is applied to it."""

    # Written during runtime synchronization and carried to workers.
    attn_block_size: int | None = field(default=None, metadata=_DERIVED)
    """The compiled KV-cache block size, retained when prefix caching uses
    smaller blocks in `cache_config.block_size`."""

    image_prefill_chunk_size: list[int] | None = field(default=None, metadata=_DERIVED)
    """Compiled image-prefill buckets (gemma3/gemma4) used for scheduler padding."""

    compile_config: OptimumRBLNCompileConfig | None = field(
        default=None, metadata=_DERIVED
    )
    """Settings shared by cache lookup and compilation.

    Runtime synchronization must not mutate them.
    """

    artifact_path: str | None = field(default=None, metadata=_DERIVED)
    """Artifact selected for loading, or the destination for a new compilation."""

    precompiled: bool = field(default=False, metadata=_DERIVED)
    """Whether synchronization selected an existing artifact to load."""

    num_blocks_synced: bool = field(default=False, metadata=_DERIVED)
    """Set once num_gpu_blocks is derived from the compiled model, so the second
    run of the sync in EngineCore does not derive it again."""

    def compute_hash(self) -> str:
        """Hash of the fields that change the compiled artifact.

        `VllmConfig.compute_hash()` requires this of an `additional_config` that
        is not a dict, and `mega_cache` keys its bundle on the result.
        """
        from vllm.config.utils import get_hash_factors, hash_factors

        ignored_factors = _UNHASHED_SAMPLER_FIELDS | {
            f.name for f in _fields_of(type(self)) if f.metadata.get("derived")
        }
        return hash_factors(get_hash_factors(self, ignored_factors))


# Every class a `--rbln-*` flag can belong to.
_CONFIG_CLASSES: tuple[type[RBLNConfigBase], ...] = (OptimumRBLNConfig, RBLNConfig)

# TODO(vllm-rbln>=0.14.0): delete. Former additional_config keys, still accepted
# with a warning.
_RENAMED_KEYS: dict[type[RBLNConfigBase], dict[str, str]] = {
    OptimumRBLNConfig: {
        "rbln_config": "optimum_overrides",
        "prefix_block_size": "sub_block_size",
    },
}

_C = TypeVar("_C", bound=RBLNConfigBase)


def _fields_of(cls: type[RBLNConfigBase]) -> tuple["DataclassField[Any]", ...]:
    # `vllm_config_dataclass` is a `dataclass_transform`, but the mypy hook runs
    # without vllm installed, so it cannot see that this makes a dataclass.
    return fields(cls)  # type: ignore[arg-type]


# Which env name means "the user set this field". It is VLLM_RBLN_<FIELD>
# unless listed here.
# The envs.py attribute a renamed field reads. Goes away with the env vars.
_ENV_NAME: dict[str, str] = {
    "use_custom_sampler": "VLLM_RBLN_SAMPLER",
    "use_all2all_dispatch": "VLLM_RBLN_DISPATCH_ALL2ALL",
    "use_all2all_combine": "VLLM_RBLN_COMBINE_ALL2ALL",
    "enable_sub_block_cache": "VLLM_RBLN_SUB_BLOCK_CACHE",
}

_ENV_PROBE: dict[str, tuple[str, ...]] = {
    # `envs.py` still honors the deprecated VLLM_RBLN_TP_SIZE alias.
    "num_devices_per_local_rank": (
        "VLLM_RBLN_NUM_DEVICES_PER_LOCAL_RANK",
        "VLLM_RBLN_TP_SIZE",
    ),
    "use_custom_kernel": ("RBLN_USE_CUSTOM_KERNEL",),
}


def _env_source(field_name: str) -> tuple[str, tuple[str, ...]]:
    """The envs.py attribute a field reads, and the os.environ names that mean
    the user set it."""
    attr = _ENV_NAME.get(field_name, f"VLLM_RBLN_{field_name.upper()}")
    return attr, _ENV_PROBE.get(field_name, (attr,))


def _env_overrides(cls: type[RBLNConfigBase]) -> dict[str, Any]:
    from vllm_rbln import envs

    overrides: dict[str, Any] = {}
    deprecated: list[str] = []
    for f in _fields_of(cls):
        attr, probes = _env_source(f.name)
        if attr not in envs.environment_variables:
            # No variable of its own; the CLI or the default is the only source.
            continue
        for probe in probes:
            if probe in os.environ:
                overrides[f.name] = getattr(envs, attr)
                deprecated.append(f"{probe} -> --rbln-{f.name.replace('_', '-')}")
                break

    if deprecated:
        # TODO(vllm-rbln>=0.14.0): delete, with the variables themselves. Every
        # field here has a flag now, and the flag is what the config records; a
        # variable reaches it only through this function.
        logger.warning_once(
            "These environment variables are deprecated and will be removed in "
            "0.14.0. Use the flag instead, or the additional_config key it "
            "writes, which is the flag without the --rbln- prefix: %s.",
            ", ".join(sorted(deprecated)),
        )
    return overrides


# What upstream's `--model-impl` values mean here. `auto` maps to no answer at
# all: every `EngineArgs` carries it whether or not the user typed it, so
# reading it as a path would overrule the one a parent process handed down.
# Left to the ladder below it still lands on optimum in a process that was
# handed nothing, which is the default either way. `terratorch` is absent on
# purpose: it has no RBLN implementation.
_MODEL_IMPL_ALIASES: dict[str, ModelImpl | None] = {
    "auto": None,
    "transformers": "optimum",
    "optimum": "optimum",
    "vllm": "vllm",
}


def _reject_disabled_model_impl(
    model_impl: ModelImpl, selected_by: str, remedy: str
) -> None:
    """Refuse a model path that is disabled on this host's device.

    A host that cannot name its NPU is left alone: a compile-only worker names
    its target later.

    Each input that can name the path is undone somewhere else, so the caller is
    told which one named it and what to do about that one. Naming a flag they
    never typed sends them to a refusal above this one instead.
    """
    if model_impl != "vllm":
        return

    from vllm_rbln.platform import RblnPlatform

    try:
        if not RblnPlatform.is_ca():
            return
    except RuntimeError:
        return
    raise ValueError(
        "The vllm model path is not supported on "
        f"{RblnPlatform.get_device_name()}; {selected_by} selected it. {remedy}"
    )


def _as_model_impl(value: Any) -> ModelImpl | None:
    """The path `value` names, or None where it names none."""
    if not isinstance(value, str) or value not in _MODEL_IMPL_ALIASES:
        raise ValueError(
            f"unsupported model implementation {value!r}; --model-impl takes "
            f"{sorted(_MODEL_IMPL_ALIASES)} on RBLN"
        )
    return _MODEL_IMPL_ALIASES[value]


def resolve_model_impl(
    additional_config: Any = None,
    model_impl: str | None = None,
    engine_args: Any = None,
) -> ModelImpl:
    """The model path, before there is a config to read it off.

    `model_impl` is upstream's `--model-impl` as the caller was given it, mapped
    through `_MODEL_IMPL_ALIASES`; `auto` is the absence of an answer, since
    every `EngineArgs` carries it whether or not the user typed it. An
    `additional_config` that is already one of the two classes answers on its
    own, and disagreeing with the flag is refused rather than resolved.

    With neither, the path is the one this process was handed, and then the one
    the model asks for: `engine_args` is the `EngineArgs` whose model `auto`
    reads. It is read this early because `RblnPlatform` points itself at a
    device before any config exists, and because the processes it spawns run
    their plugin entry points before one reaches them.
    """
    flagged = _as_model_impl(model_impl) if model_impl is not None else None

    given: ModelImpl | None = None
    selected_by = remedy = ""
    if isinstance(additional_config, RBLNConfigBase):
        # A built config is the path: each class holds one path's options, and
        # `check_and_update` resolves into the class the path picks.
        given = "vllm" if isinstance(additional_config, RBLNConfig) else "optimum"
        selected_by = f"an {type(additional_config).__name__} additional_config"
        remedy = "Pass an OptimumRBLNConfig instead."
        if flagged is not None and flagged != given:
            raise ValueError(
                f"--model-impl names the {flagged} model path and "
                f"additional_config is an {type(additional_config).__name__}, "
                f"which holds the {given} one's options. Pass the config class "
                "for the path you want, or leave --model-impl at auto."
            )
    elif flagged is not None:
        given = flagged
        selected_by = f"--model-impl {model_impl}"
        remedy = "Use --model-impl optimum."

    from vllm_rbln import envs

    # TODO(vllm-rbln>=0.14.0): delete, with VLLM_RBLN_USE_VLLM_MODEL itself.
    if "VLLM_RBLN_USE_VLLM_MODEL" in os.environ:
        legacy: ModelImpl = "vllm" if envs.VLLM_RBLN_USE_VLLM_MODEL else "optimum"
        if given is not None and given != legacy:
            # Not the shadow warning `_resolve` gives an ordinary field, which
            # the additional_config value simply wins. This one picks the config
            # class, the device identity and the patch set, and the module
            # import has already adopted the environment's answer by the time
            # the key is read here.
            raise ValueError(
                f"VLLM_RBLN_USE_VLLM_MODEL selects the {legacy!r} model path "
                f"and model_impl selects {given!r}. VLLM_RBLN_USE_VLLM_MODEL "
                "is deprecated: unset it and keep --model-impl."
            )
        logger.warning_once(
            "VLLM_RBLN_USE_VLLM_MODEL is deprecated and will be removed in "
            "0.14.0. Use --model-impl, or hand additional_config the config "
            "class of the path you want, instead."
        )

    resolved = given
    if resolved is None:
        if envs.INHERITED_MODEL_IMPL:
            # A parent resolved this already, `auto` included. Reading the model
            # again here could answer differently and split a run across paths.
            resolved = cast("ModelImpl", envs.INHERITED_MODEL_IMPL)
            selected_by = envs.RESOLVED_MODEL_IMPL_ENV
            remedy = "Start the process that published it on the optimum path."
        elif "VLLM_RBLN_USE_VLLM_MODEL" in os.environ:
            resolved = "vllm" if envs.VLLM_RBLN_USE_VLLM_MODEL else "optimum"
            selected_by = "VLLM_RBLN_USE_VLLM_MODEL"
            # Not `--model-impl optimum`: with the variable still set that is
            # the disagreement the refusal above this one is for.
            remedy = "Unset VLLM_RBLN_USE_VLLM_MODEL."
        else:
            # `create_engine_config` is the only caller that reaches this, and
            # it always has its own engine args.
            assert engine_args is not None
            resolved, selected_by, remedy = _model_impl_for(engine_args)
    _reject_disabled_model_impl(resolved, selected_by, remedy)
    return resolved


def _model_impl_for(engine_args: Any) -> tuple[ModelImpl, str, str]:
    """The path `auto` takes for this model, with the wording a refusal needs.

    The two strings name what selected the path and how to undo it, and are
    empty for the optimum path, which no host refuses. The arguments mirror the
    ones `ModelConfig` reads the same config with a moment later, `hf_overrides`
    included, since an override can rewrite the `architectures` this reads.
    """
    from vllm.transformers_utils.config import get_config
    from vllm.transformers_utils.utils import maybe_model_redirect

    # Owned by the optimum path, and imported here so that a run which named
    # its path, and never reaches this, does not import it at all.
    from vllm_rbln.utils.optimum.path import is_compiled_dir
    from vllm_rbln.utils.optimum.registry import is_arch_supported

    model = maybe_model_redirect(engine_args.hf_config_path or engine_args.model)
    if is_compiled_dir(model):
        logger.info(
            "--model-impl auto takes the optimum model path: %s holds a "
            "compiled optimum-rbln artifact.",
            model,
        )
        return "optimum", "", ""

    overrides = engine_args.hf_overrides
    overrides_fn = overrides if callable(overrides) else None
    overrides_kw = (
        {}
        if overrides_fn
        else {k: v for k, v in (overrides or {}).items() if not isinstance(v, dict)}
    )
    try:
        hf_config = get_config(
            model,
            engine_args.trust_remote_code,
            engine_args.revision,
            engine_args.code_revision,
            engine_args.config_format,
            hf_overrides_kw=overrides_kw,
            hf_overrides_fn=overrides_fn,
            token=engine_args.hf_token,
        )
    except (ValueError, OSError) as exc:
        # Not a path this cannot run, just one this cannot read. `ModelConfig`
        # fetches the same config next and says what is wrong with it.
        logger.warning(
            "--model-impl auto takes the vllm model path: %s's config could "
            "not be read (%s). Name the path to be sure of it.",
            model,
            exc,
        )
        return (
            "vllm",
            "a model whose config could not be read",
            "Make the config readable, or use --model-impl optimum.",
        )

    architectures = getattr(hf_config, "architectures", None) or []
    if is_arch_supported(hf_config):
        logger.info(
            "--model-impl auto takes the optimum model path: optimum-rbln runs %s.",
            architectures,
        )
        return "optimum", "", ""
    logger.info(
        "--model-impl auto takes the vllm model path: optimum-rbln has no "
        "implementation for %s.",
        architectures,
    )
    return "vllm", "the model's architecture", "Use a model optimum-rbln implements."


def build_rbln_config(additional_config: Any = None) -> RBLNConfig:
    if "VLLM_RBLN_BATCH_ATTN_OPT" in os.environ:
        logger.warning_once(
            "VLLM_RBLN_BATCH_ATTN_OPT has been removed and is ignored. "
            "Remove it from your environment."
        )
    if (
        isinstance(additional_config, dict)
        and "use_batch_attn_opt" in additional_config
    ):
        logger.warning_once(
            "additional_config.use_batch_attn_opt has been removed. "
            "Remove it from your configuration."
        )
    return _resolve(RBLNConfig, additional_config)


def build_optimum_rbln_config(additional_config: Any = None) -> OptimumRBLNConfig:
    return _resolve(OptimumRBLNConfig, additional_config)


def _resolve(cls: type[_C], additional_config: Any) -> _C:
    """Resolve `cls` from `additional_config` and the environment.

    A resolved config is returned unchanged, so a process that receives one
    cannot resolve it into something different.
    """
    if isinstance(additional_config, cls):
        return additional_config

    if isinstance(additional_config, RBLNConfigBase):
        # Two ways here: an object whose model_impl disagrees with the class it
        # is, which is the value the path was read off, or a caller asking for
        # the other class outright. Neither is inferred, since the message that
        # named the wrong one read backwards.
        raise ValueError(
            f"additional_config is an {type(additional_config).__name__}, and "
            f"the {cls.__name__} path is the one being resolved. A config class "
            "belongs to one model path."
        )

    given: dict[str, Any] = additional_config or {}
    if not isinstance(given, dict):
        raise ValueError(
            f"additional_config must be a {cls.__name__} or a mapping of its "
            f"field names, got {type(given).__name__}"
        )

    for old, new in _RENAMED_KEYS.get(cls, {}).items():
        if old in given:
            logger.warning_once(
                "additional_config[%r] is deprecated and will be removed in "
                "0.14.0; use %r.",
                old,
                new,
            )
            given = {k: v for k, v in given.items() if k != old} | {new: given[old]}

    known = {f.name for f in _fields_of(cls)}
    if unknown := sorted(set(given) - known):
        # `extra="forbid"` would catch these too, but its message talks about
        # keyword arguments. Upstream's --gdn-prefill-backend arrives this way:
        # arg_utils writes it into additional_config.
        raise ValueError(
            f"additional_config takes only {cls.__name__} fields, and "
            f"{unknown} are not fields. The fields are {sorted(known)}."
        )

    overrides = _env_overrides(cls)
    shadowed = sorted(set(given) & set(overrides))
    overrides.update(given)

    if shadowed:
        logger.warning_once(
            "Both the environment and additional_config set %s; %s takes the "
            "additional_config value.",
            ", ".join(shadowed),
            cls.__name__,
        )

    resolved = cls(**overrides)

    # Upstream's `non-default args` covers what the CLI was given, but not what
    # the environment resolved to, and `VllmConfig.__str__` leaves
    # additional_config out entirely. This is the only record of the values a
    # run actually used.
    defaults = cls()
    changed = {
        f.name: getattr(resolved, f.name)
        for f in _fields_of(cls)
        if getattr(resolved, f.name) != getattr(defaults, f.name)
    }
    logger.info("RBLN config: %s", changed or "all defaults")

    return resolved


def get_rbln_config() -> RBLNConfig:
    """The RBLN section of the config the current model is being built under.

    For code that cannot reach a `vllm_config` of its own -- a free function, or
    a constructor whose signature upstream owns. Every such call site runs
    inside `set_current_vllm_config`, which upstream opens around worker start-up,
    device init and model construction. Read `vllm_config.additional_config`
    directly wherever one is in hand.
    """
    from vllm.config import get_current_vllm_config

    rbln_config = get_current_vllm_config().additional_config
    if not isinstance(rbln_config, RBLNConfig):
        raise RuntimeError(
            "additional_config is not an RBLNConfig; each path resolves it into "
            "its own class, so this is the optimum-rbln path's "
            f"OptimumRBLNConfig or an unbuilt config: {rbln_config!r}"
        )
    return rbln_config


# `from_cli_args` only copies dataclass fields, so a `--rbln-*` flag cannot
# have an `EngineArgs` field of its own. Each one writes into
# `additional_config` instead, which is a real field. That is why the actions
# below exist instead of plain `store`.

_OWNED = "_rbln_additional_config_owned"


def _additional_config(namespace: argparse.Namespace) -> dict[str, Any]:
    """The namespace's `additional_config`, copied so we can write into it.

    argparse seeds the namespace with the `--additional-config` action's own
    default object. A reused parser would share that object between
    `parse_args()` calls, so copy it once before writing.
    """
    if not getattr(namespace, _OWNED, False):
        current = getattr(namespace, "additional_config", None)
        namespace.additional_config = dict(current) if isinstance(current, dict) else {}
        setattr(namespace, _OWNED, True)
    return namespace.additional_config


class _StoreRbln(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        _additional_config(namespace)[self.dest.removeprefix("rbln_")] = values


class _StoreRblnBool(argparse.BooleanOptionalAction):
    def __call__(self, parser, namespace, values, option_string=None):
        if option_string in self.option_strings:
            _additional_config(namespace)[
                self.dest.removeprefix("rbln_")
            ] = not option_string.startswith("--no-")


class _MergeAdditionalConfig(argparse.Action):
    """Replacement for `--additional-config`'s own action: merge, don't clobber.

    `FlexibleArgumentParser.parse_args()` rewrites `--additional-config.x v`
    into one `--additional-config <json>` and appends it at the end of argv.
    A plain store action would then drop what the `--rbln-*` flags wrote.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        if not isinstance(values, dict):
            # Upstream allows a bare string here, so keep that.
            namespace.additional_config = values
            setattr(namespace, _OWNED, False)
            return
        _additional_config(namespace).update(values)


def add_rbln_cli_args(parser: "FlexibleArgumentParser") -> None:
    """Add every `--rbln-*` flag to `parser`. Safe to call twice.

    `RblnPlatform.pre_register_and_update(parser)` calls this from inside
    `AsyncEngineArgs.add_cli_args()`, before `parse_args()`. That is early
    enough for `--help`, `--help=all` and `--help=rblnconfig`, and too early to
    know the model path, so both paths' fields are registered. `_resolve`
    rejects a field the selected class does not have.
    """
    if any(group.title == _GROUP_TITLE for group in parser._action_groups):
        return

    from vllm.engine.arg_utils import get_kwargs

    group = parser.add_argument_group(
        title=_GROUP_TITLE,
        description=(
            "RBLN NPU options for both model paths. Each flag is also an "
            "additional_config key, spelled without the --rbln- prefix: "
            '--rbln-use-w8a8 is additional_config={"use_w8a8": true}.'
        ),
    )
    seen: set[str] = set()
    for cls in _CONFIG_CLASSES:
        kwargs = get_kwargs(cls)
        for f in _fields_of(cls):
            if f.name in seen:
                continue
            seen.add(f.name)
            if f.metadata.get("no_flag"):
                continue
            field_kwargs = kwargs[f.name]
            is_bool = field_kwargs.pop("action", None) is argparse.BooleanOptionalAction
            group.add_argument(
                f"--rbln-{f.name.replace('_', '-')}",
                dest=f"rbln_{f.name}",
                action=_StoreRblnBool if is_bool else _StoreRbln,
                **field_kwargs,
            )

    for action in parser._actions:
        if action.dest == "additional_config":
            action.__class__ = _MergeAdditionalConfig
            break
    else:
        logger.warning(
            "--additional-config not found on the parser; --rbln-* flags may be "
            "overwritten when --additional-config is also passed."
        )
