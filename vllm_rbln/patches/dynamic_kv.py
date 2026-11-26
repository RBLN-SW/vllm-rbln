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
"""Hand the dynamic-KV block count to the scheduler after warm-up, then tell
the KV connectors the cache is final."""

# NOTE(RBLN): `EngineCore._initialize_kv_caches` is the only hook that works for
# both single-process and TP>1 -- it warms the workers up before returning, and
# the caller builds the `Scheduler` only afterwards. A vLLM upgrade that reorders
# either fails loudly: no runtime reports a profile, or the resize lands too late.

from typing import Any

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_rbln.logger import init_logger
from vllm_rbln.patches.registry import register_patch
from vllm_rbln.v1.attention.backends.deepseek_v4 import RBLNDeepseekV4WindowSpec
from vllm_rbln.v1.worker.utils import (
    dynamic_kv_unsupported_reason,
    rescale_kv_cache_config,
)

logger = init_logger(__name__)

# Held at import time: the registry replaces the attribute outright.
engine_core_original_initialize_kv_caches = EngineCore._initialize_kv_caches


def resolve_rank_num_blocks(num_blocks_per_rank: list[Any]) -> int | None:
    """Reduce the per-rank answers to the single block count to apply.

    All ranks run the same gates, so a mixed inactive result means one rank's
    query failed. Fixed-only ranks return infinity and do not limit the pool.
    """
    if all(n is None for n in num_blocks_per_rank):
        return None
    if any(n is None for n in num_blocks_per_rank):
        raise RuntimeError(
            "dynamic KV cache: some ranks computed a block count and some did not "
            f"({num_blocks_per_rank}); one rank's profile query failed."
        )
    num_blocks = min(num_blocks_per_rank)
    return None if num_blocks == float("inf") else num_blocks


@register_patch(
    target="vllm.v1.engine.core.EngineCore._initialize_kv_caches",
    reason=(
        "the true block count exists only after warm-up, when the compiled "
        "artifact reports its memory profile. Upstream's extensible KV cache "
        "resizes then, but `_resolve_extensible_kv_cache` turns it off on a "
        "non-CUDA-alike platform after the platform hook, and it only "
        "shrinks the pre-compile reservation. Connectors hear the cache is final "
        "only after the resize (backport of vllm-project/vllm#66574)."
    ),
)
def patched_initialize_kv_caches(
    self: EngineCore, vllm_config: VllmConfig
) -> KVCacheConfig:
    requested_block_size = vllm_config.cache_config.block_size
    kv_cache_config = engine_core_original_initialize_kv_caches(self, vllm_config)
    groups = kv_cache_config.kv_cache_groups
    if any(
        isinstance(g.kv_cache_spec, RBLNDeepseekV4WindowSpec)
        and g.kv_cache_spec.prefix_cacheable
        for g in groups
    ):
        vllm_config.cache_config.block_size = min(
            (
                g.kv_cache_spec.block_size
                for g in groups
                if not isinstance(g.kv_cache_spec, RBLNDeepseekV4WindowSpec)
                and g.kv_cache_spec.prefix_cacheable
            ),
            default=requested_block_size,
        )
    resize_to_dynamic_kv(self, vllm_config, kv_cache_config)

    # TODO(vllm>0.34.0): vLLM main's `_initialize_kv_caches` notifies the
    # connectors itself (vllm-project/vllm#66574), before this resize. On that
    # upgrade drop upstream's call, not this one: a connector must hear it once,
    # after the cache is final (kv_cache_ready.py refuses to import until then).
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
        self.model_executor.collective_rpc("notify_kv_cache_ready")
    return kv_cache_config


def resize_to_dynamic_kv(
    self: EngineCore, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> None:
    """Resize the workers' caches and ``kv_cache_config`` in place to the block
    count the compiled artifacts report, when the dynamic KV cache is on."""
    if vllm_config.additional_config.use_dynamic_kv_cache is False:
        return
    # The workers resolve this independently and stay on the estimate too.
    if (reason := dynamic_kv_unsupported_reason(vllm_config)) is not None:
        logger.warning(
            "dynamic KV cache: off for this run (%s); the block pool stays at the "
            "estimated %d blocks.",
            reason,
            kv_cache_config.num_blocks,
        )
        return

    # The worker gates on the override too, so nothing has been resized here.
    override = vllm_config.cache_config.num_gpu_blocks_override
    if override is not None:
        # WARNING: two features that each size the KV cache are on, one ignored.
        logger.warning(
            "dynamic KV cache: --num-gpu-blocks-override=%d wins over "
            "the dynamic KV cache; the block pool stays at %d.",
            override,
            kv_cache_config.num_blocks,
        )
        return

    num_blocks_per_rank = self.model_executor.collective_rpc(
        "compute_dynamic_kv_num_blocks"
    )
    num_blocks = resolve_rank_num_blocks(num_blocks_per_rank)
    logger.info(
        "dynamic KV cache: compute_dynamic_kv_num_blocks=%s per rank -> apply(%s)",
        num_blocks_per_rank,
        num_blocks,
    )

    if num_blocks is None:
        # Nothing usable: tell the workers to put the pre-shrink count back.
        self.model_executor.collective_rpc("apply_dynamic_kv_num_blocks", args=(None,))
        return

    self.model_executor.collective_rpc(
        "apply_dynamic_kv_num_blocks", args=(num_blocks,)
    )

    old_num_blocks = kv_cache_config.num_blocks
    rescale_kv_cache_config(kv_cache_config, num_blocks)
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    # The frontend picks this up on its own: EngineCoreReadyResponse is built
    # from cache_config.num_gpu_blocks after __init__ has finished.
    # The capacity `_initialize_kv_caches` derived is the shrunk cache's, and
    # nothing recomputes it after this point.
    num_tokens, max_concurrency = get_kv_cache_capacity(vllm_config, kv_cache_config)
    vllm_config.cache_config.kv_cache_size_tokens = num_tokens
    vllm_config.cache_config.kv_cache_max_concurrency = max_concurrency

    logger.info(
        "dynamic KV cache: scheduler block pool resized %d -> %d blocks",
        old_num_blocks,
        num_blocks,
    )
    check_enough_kv_cache_blocks_after_resize(vllm_config, kv_cache_config)
    _log_gpu_kv_cache_size(vllm_config, kv_cache_config)


def check_enough_kv_cache_blocks_after_resize(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> None:
    """Fail loudly when the resized pool cannot hold one max-length request."""
    # NOTE(RBLN): upstream's `check_enough_kv_cache_memory` runs against the
    # pre-compile estimate and nothing re-checks the number substituted here, so
    # without this the server starts and a prompt that cannot fit waits forever.
    one_request = sum(
        cdiv(
            group.kv_cache_spec.max_memory_usage_bytes(vllm_config),
            group.kv_cache_spec.page_size_bytes,
        )
        for group in kv_cache_config.kv_cache_groups
        if not isinstance(group.kv_cache_spec, RBLNDeepseekV4WindowSpec)
    )
    # +1: the block pool keeps block 0 as the null block.
    if kv_cache_config.num_blocks > one_request:
        return
    raise ValueError(
        f"The KV cache sized from the compiled placement holds "
        f"{kv_cache_config.num_blocks} blocks, but it needs {one_request + 1}: "
        f"{one_request} for one request of max_model_len="
        f"{vllm_config.model_config.max_model_len} across "
        f"{len(kv_cache_config.kv_cache_groups)} KV cache group(s), plus the null "
        "block. Reduce max_model_len, raise "
        "gpu_memory_utilization, or give the model more devices."
    )


def _log_gpu_kv_cache_size(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> None:
    """Re-announce the KV cache size after the resize.

    Upstream emits its line before warm-up and `info_once` will not repeat it,
    so these keep upstream's wording for whatever parses the first one.
    """
    max_model_len = vllm_config.model_config.max_model_len
    num_tokens = vllm_config.cache_config.kv_cache_size_tokens
    max_concurrency = vllm_config.cache_config.kv_cache_max_concurrency
    logger.info(
        "GPU KV cache size: %s tokens (num_blocks=%d, after the dynamic KV resize)",
        f"{num_tokens:,}",
        kv_cache_config.num_blocks,
    )
    logger.info(
        "Maximum concurrency for %s tokens per request: %.2fx (after the "
        "dynamic KV resize)",
        f"{max_model_len:,}",
        max_concurrency,
    )
