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
"""torch.compiler mega-cache bundle helpers for the rbln model runner.

Persists/restores the rbln mega-cache bundle (torch.compiler cache-artifact
layout, written and read by rebel.core.mega_cache) as a per-(model,
config-signature, rank) file under VLLM_CACHE_ROOT.
"""

import contextlib
import dataclasses
import errno
import hashlib
import os
import re
from collections.abc import Mapping

import vllm.envs as envs
from vllm.config.utils import hash_config, hash_factors

from vllm_rbln.logger import init_logger
from vllm_rbln.v1.core.utils import is_strict_kv_producer
from vllm_rbln.v1.worker.utils import dynamic_kv_enabled

logger = init_logger(__name__)


def _safe_name(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", model).strip("_") or "unknown"


def _rebel_major_minor(version: str | None = None) -> str:
    """major.minor of the rebel version; patch bumps stay cache-compatible."""
    if version is None:
        try:
            import rebel

            version = getattr(rebel, "__version__", "") or ""
        except Exception:  # pylint: disable=broad-exception-caught
            version = ""
    match = re.match(r"\s*(\d+)\.(\d+)", version)
    return f"{match.group(1)}.{match.group(2)}" if match else "unknown"


def _compile_env_factors() -> str:
    """Hash of rbln_envs.RBLN_COMPILE_ENV, rank- and host-invariant.

    Keys on the rbln partition, not compile_factors(): that walks ~240 vLLM
    env vars, so host paths and ports alone discarded the bundle.
    """
    from vllm.config.utils import hash_factors, normalize_value

    import vllm_rbln.envs as rbln_envs

    factors: dict[str, object] = {
        name: normalize_value(getattr(rbln_envs, name, None))
        for name in rbln_envs.RBLN_COMPILE_ENV
    }
    nested_region = "VLLM_RBLN_USE_NESTED_COMPILE_REGION"
    factors[nested_region] = factors[nested_region] is not False
    return hash_factors(factors)


def _npu_name() -> str:
    """Target NPU name, from the source the per-graph `meta=npu:...` hash uses."""
    try:
        from vllm_rbln.platform import RblnPlatform

        return RblnPlatform.get_device_name() or "unknown"
    except Exception:  # pylint: disable=broad-exception-caught
        return "unknown"


# Copy of the request-default keys local to
# ModelConfig.get_diff_sampling_param().
_SAMPLING_DEFAULT_KEYS = frozenset(
    {
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "temperature",
        "top_k",
        "top_p",
        "min_p",
        "max_new_tokens",
        "skip_special_tokens",
    }
)


@contextlib.contextmanager
def _patched(obj, values: Mapping[str, object]):
    if obj is None:
        yield
        return
    saved = {name: getattr(obj, name) for name in values}
    try:
        for name, value in values.items():
            object.__setattr__(obj, name, value)
        yield
    finally:
        for name, value in saved.items():
            object.__setattr__(obj, name, value)


_REQUEST_LIMIT_FIELDS = {"max_logprobs": 0}


def _draft_model(vllm_config):
    spec = getattr(vllm_config, "speculative_config", None)
    return getattr(spec, "draft_model_config", None)


def _draft_model_hash(draft) -> str | None:
    if draft is None:
        return None
    with _patched(draft, _REQUEST_LIMIT_FIELDS):
        return hash_config(draft)


def _warmup_graph_set_factors(
    vllm_config, extra_hash_factors: Mapping[str, object] | None = None
) -> str:
    """Hash of the graph-shaping config that hash_config() leaves out.

    Includes caller-supplied factors for resolved graph sets. Without them
    two runs can share a bundle that only partly hits.
    """
    from vllm.config.utils import hash_factors, normalize_value

    scheduler = getattr(vllm_config, "scheduler_config", None)
    cache = getattr(vllm_config, "cache_config", None)
    spec = getattr(vllm_config, "speculative_config", None)
    # Not draft_parallel_config: it carries the same per-launch ports.
    draft = _draft_model(vllm_config)
    ec = vllm_config.ec_transfer_config
    factors: dict[str, object] = {
        "max_num_seqs": normalize_value(getattr(scheduler, "max_num_seqs", None)),
        "num_gpu_blocks_override": normalize_value(
            getattr(cache, "num_gpu_blocks_override", None)
        ),
        "gpu_memory_utilization": normalize_value(
            getattr(cache, "gpu_memory_utilization", None)
        ),
        "dynamic_kv_enabled": normalize_value(dynamic_kv_enabled(vllm_config)),
        "num_speculative_tokens": normalize_value(
            getattr(spec, "num_speculative_tokens", None)
        ),
        "spec_method": normalize_value(getattr(spec, "method", None)),
        "draft_model": _draft_model_hash(draft),
        "draft_tensor_parallel_size": normalize_value(
            getattr(spec, "draft_tensor_parallel_size", None)
        ),
        # hash_config() takes in the EC config but leaves its role out.
        "ec_role": ec.ec_role if ec is not None else None,
        # Not kv_role itself: only the strict producer builds a different set.
        "prefill_only": is_strict_kv_producer(vllm_config),
    }

    if extra_hash_factors:
        factors.update(
            {name: normalize_value(value) for name, value in extra_hash_factors.items()}
        )
    return hash_factors(factors)


def _generation_config_factors(model_config) -> str:
    from vllm.config.utils import hash_factors, normalize_value

    effective = model_config.try_get_generation_config()
    effective.update(model_config.override_generation_config)
    return hash_factors(
        {
            k: normalize_value(v)
            for k, v in effective.items()
            if k not in _SAMPLING_DEFAULT_KEYS and k != "transformers_version"
        }
    )


def _stable_compute_hash(vllm_config) -> str:
    """hash_config() with the per-launch ParallelConfig ports zeroed, the
    request limits pinned, the generation config reset, and the per-prompt
    multimodal item limits dropped; _generation_config_factors() keys the
    generation config, and the encoder buckets the limits resolve to key the
    warm-up graph set."""
    pc = vllm_config.parallel_config
    ports = {f.name: 0 for f in dataclasses.fields(pc) if "port" in f.name.lower()}
    model_fields = {
        "generation_config": "auto",
        "override_generation_config": {},
        **_REQUEST_LIMIT_FIELDS,
    }
    with (
        _patched(pc, ports),
        _patched(vllm_config.model_config, model_fields),
        _patched(_draft_model(vllm_config), _REQUEST_LIMIT_FIELDS),
    ):
        factors = vllm_config.compile_factors()
    factors["model"].pop("mm_limit_per_prompt", None)
    return hash_factors(factors)


def config_signature(
    vllm_config, extra_hash_factors: Mapping[str, object] | None = None
) -> str:
    """vLLM config hash + generation config + warm-up graph set + rbln compile
    env + NPU name + rebel major.minor; launch- and host-stable, shared by all
    TP/DP ranks (the rank subdir isolates shards)."""
    cfg = _stable_compute_hash(vllm_config)
    gen = _generation_config_factors(vllm_config.model_config)
    graphs = _warmup_graph_set_factors(vllm_config, extra_hash_factors)
    env = _compile_env_factors()
    npu = _npu_name()
    rebel_ver = _rebel_major_minor()
    digest = hashlib.sha1(
        "|".join([cfg, gen, graphs, env, f"npu={npu}", f"rebel={rebel_ver}"]).encode(
            "utf-8"
        )
    )
    sig = digest.hexdigest()[:16]
    logger.info(
        "mega-cache config_signature=%s (cfg=%s gen=%s graphs=%s env=%s npu=%s "
        "rebel=%s)",
        sig,
        cfg[:8],
        gen[:8],
        graphs[:8],
        env[:8],
        npu,
        rebel_ver,
    )
    return sig


def bundle_path(model: str, sig: str) -> str:
    """Per-(model, sig, local_rank) bundle path under VLLM_CACHE_ROOT
    (assumed node-local; override per node on a shared filesystem)."""
    raw = model or "unknown"
    suffix = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
    local_rank = os.environ.get("LOCAL_RANK", "0")
    return os.path.join(
        envs.VLLM_CACHE_ROOT,
        "rbln",
        f"{_safe_name(raw)}-{suffix}",
        sig,
        f"rank{local_rank}",
        "mega_cache.bin",
    )


def cache_root() -> str:
    """Directory the rbln backend should use for populate/lookup."""
    return os.path.join(envs.VLLM_CACHE_ROOT, "rbln")


def load(model: str, sig: str) -> None:
    """Restore artifacts from disk so first-compile cache-hits."""
    if envs.VLLM_DISABLE_COMPILE_CACHE:
        return
    from rebel.core import mega_cache as rbln_mega_cache

    rbln_mega_cache.set_dir(cache_root())
    path = bundle_path(model, sig)
    if not os.path.isfile(path):
        return
    try:
        with open(path, "rb") as src:
            info = rbln_mega_cache.read_bundle(src)
        if info is None:
            logger.warning(
                "Ignored an unreadable rbln mega-cache bundle at %s; recompiling",
                path,
            )
        else:
            logger.info("Loaded rbln mega-cache bundle from %s", path)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Failed to load rbln mega-cache bundle: %s", exc)


def save(model: str, sig: str) -> None:
    """Persist artifacts atomically. Call only after warm-up succeeds."""
    if envs.VLLM_DISABLE_COMPILE_CACHE:
        return
    from rebel.core import mega_cache as rbln_mega_cache

    rbln_mega_cache.set_dir(cache_root())
    path = bundle_path(model, sig)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp_path, "wb") as dst:
            written = rbln_mega_cache.write_bundle(dst)
            if written:
                # Delayed allocation defers ENOSPC to flush, so a bundle could
                # be renamed into place truncated without this.
                dst.flush()
                os.fsync(dst.fileno())
        if not written:
            os.remove(tmp_path)
            return
        os.replace(tmp_path, path)
        logger.info(
            "Saved rbln mega-cache bundle to %s (%.1f MiB)",
            path,
            os.path.getsize(path) / (1 << 20),
        )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        out_of_space = isinstance(exc, OSError) and exc.errno in (
            errno.ENOSPC,
            errno.EDQUOT,
        )
        logger.error(
            "Could not persist the rbln mega-cache bundle to %s: %s%s. The "
            "previous bundle is left untouched, so every restart recompiles "
            "from scratch until this is resolved.",
            path,
            exc,
            " (out of disk space)" if out_of_space else "",
        )
