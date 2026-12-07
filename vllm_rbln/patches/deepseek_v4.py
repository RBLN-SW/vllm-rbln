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

import functools

from vllm_rbln.patches.registry import add_registration, register_patch


@add_registration(
    reason=(
        "RBLN's paged windows require bounded prefix retention, "
        "do not support KV transfer, and limit speculative lookahead."
    )
)
def register_deepseek_v4_config() -> None:
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        DeepseekV4ForCausalLMConfig,
    )

    class RBLNDeepseekV4Config(DeepseekV4ForCausalLMConfig):
        @classmethod
        def verify_and_update_config(cls, vllm_config) -> None:
            cache = vllm_config.cache_config
            if (
                cache.enable_prefix_caching
                and cache.prefix_cache_retention_interval is None
            ):
                raise ValueError(
                    "DeepSeek-V4 prefix_cache_retention_interval must be 0 "
                    "or a positive interval; dense retention (None) is "
                    "not supported."
                )
            speculative = vllm_config.speculative_config
            if cache.enable_prefix_caching and speculative is not None:
                speculative.disable_eagle_block_drop = True
            if speculative is not None and speculative.num_speculative_tokens > 3:
                raise ValueError(
                    "DeepSeek-V4 on RBLN supports at most 3 speculative tokens; "
                    "longer verification windows are not supported yet."
                )
            if vllm_config.kv_transfer_config is not None:
                raise ValueError(
                    "DeepSeek-V4 KV transfer requires separate capacities and slot "
                    "IDs for compressed and window caches; this is not supported "
                    "by the RBLN connectors yet."
                )
            super().verify_and_update_config(vllm_config)

    MODELS_CONFIG_MAP["DeepseekV4ForCausalLM"] = RBLNDeepseekV4Config


@register_patch(
    target="vllm.v1.core.kv_cache_manager.get_kv_cache_coordinator",
    reason=(
        "vLLM has no coordinator registration. The RBLN DeepSeek-V4 windows "
        "keep their own bounded pools and resume a prefix at whole-window "
        "boundaries, which the hybrid coordinator cannot express."
    ),
    build=True,
)
def _build_deepseek_v4_cache_coordinator():
    from vllm.v1.core import kv_cache_manager

    from vllm_rbln.v1.kv_cache import (
        RBLNDeepseekV4CacheCoordinator,
        RBLNDeepseekV4WindowSpec,
    )

    original = kv_cache_manager.get_kv_cache_coordinator

    @functools.wraps(original)
    def get_kv_cache_coordinator(kv_cache_config, *args, **kwargs):
        if kwargs["enable_caching"] and any(
            isinstance(g.kv_cache_spec, RBLNDeepseekV4WindowSpec)
            for g in kv_cache_config.kv_cache_groups
        ):
            return RBLNDeepseekV4CacheCoordinator(kv_cache_config, *args, **kwargs)
        return original(kv_cache_config, *args, **kwargs)

    return get_kv_cache_coordinator


@register_patch(
    target="vllm.v1.engine.core.EngineCore.__init__",
    reason=(
        "vLLM resolves the hash lookahead only with EAGLE block drop on, which "
        "DeepSeek-V4 turns off under prefix caching, and it resolves it after "
        "the model's config hook. Install the drafter's lookahead before "
        "requests are created for the DeepSeek-V4 coordinator."
    ),
    build=True,
)
def _build_deepseek_v4_request_hasher():
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher
    from vllm.v1.engine.core import EngineCore

    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4CacheCoordinator

    original = EngineCore.__init__

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        coordinator = self.scheduler.kv_cache_manager.coordinator
        if isinstance(coordinator, RBLNDeepseekV4CacheCoordinator):
            self.request_block_hasher = get_request_block_hasher(
                self.scheduler.hash_block_size,
                get_hash_fn_by_name(
                    self.vllm_config.cache_config.prefix_caching_hash_algo
                ),
                coordinator.num_hash_lookahead_tokens,
            )

    return initialize


@register_patch(
    target="vllm.v1.engine.core.resolve_kv_cache_block_sizes",
    reason=(
        "DSV4 window pages can be smaller than prefix_match_unit. Hash at the "
        "physical page GCD and reconcile hits at whole-window/compression "
        "boundaries; compressed pages alone need partial copies."
    ),
    build=True,
)
def _build_deepseek_v4_prefix_block_sizes():
    from copy import copy
    from math import lcm

    from vllm.v1.engine import core
    from vllm.v1.kv_cache_interface import iter_layer_specs

    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

    original = core.resolve_kv_cache_block_sizes

    @functools.wraps(original)
    def resolve_kv_cache_block_sizes(kv_cache_config, vllm_config):
        specs = [
            spec
            for group in kv_cache_config.kv_cache_groups
            for spec in iter_layer_specs(group.kv_cache_spec)
        ]
        windows = [s for s in specs if isinstance(s, RBLNDeepseekV4WindowSpec)]
        if not windows or not vllm_config.cache_config.enable_prefix_caching:
            return original(kv_cache_config, vllm_config)
        minimum = lcm(
            *(s.block_size for s in windows),
            *(s.tokens_per_state for s in specs if isinstance(s.tokens_per_state, int)),
        )
        requested = vllm_config.cache_config.prefix_match_unit or minimum
        config = copy(vllm_config)
        config.cache_config = copy(vllm_config.cache_config)
        config.cache_config.prefix_match_unit = None
        scheduler_size, hash_size = original(kv_cache_config, config)
        if requested % minimum or scheduler_size % requested:
            raise ValueError(
                f"DeepSeek-V4 prefix_match_unit={requested} must be a multiple "
                f"of {minimum} and divide the {scheduler_size}-token cache alignment."
            )
        return scheduler_size, hash_size

    return resolve_kv_cache_block_sizes


@register_patch(
    target="vllm.v1.engine.core.get_kv_cache_configs",
    reason=(
        "Core turns the available memory into a block count by one divisor, but "
        "the DeepSeek-V4 windows hold a fixed slot count whatever the paged "
        "block count, and a PP rank may hold windows alone. Charge the windows "
        "first, so auto-fit, the admission check and the block count see only "
        "the paged memory, and place a windows-only rank at the paged count."
    ),
    build=True,
)
def _build_deepseek_v4_kv_cache_configs():
    from vllm.v1.core import kv_cache_planning
    from vllm.v1.engine import core

    from vllm_rbln.v1.core.kv_cache_config_builder import (
        fixed_pool_bytes,
        window_pool_pages,
    )
    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

    original = core.get_kv_cache_configs

    @functools.wraps(original)
    def get_kv_cache_configs(
        vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups
    ):
        if window_pool_pages(global_kv_cache_groups) is None:
            return original(
                vllm_config, kv_cache_specs, available_memory, global_kv_cache_groups
            )
        workers = []
        for specs, memory in zip(kv_cache_specs, available_memory, strict=True):
            groups = kv_cache_planning._project_kv_cache_groups_to_worker(
                global_kv_cache_groups, specs
            )
            paged_memory = memory - fixed_pool_bytes(groups)
            if paged_memory < 0:
                raise ValueError(
                    f"DeepSeek-V4 window caches need {fixed_pool_bytes(groups)} "
                    f"bytes, but only {memory} are available for the KV cache."
                )
            # A projection keeps every group, those of no layer here as well.
            held = [group for group in groups if group.layer_names]
            windows_only = bool(held) and all(
                isinstance(group.kv_cache_spec, RBLNDeepseekV4WindowSpec)
                for group in held
            )
            workers.append((specs, paged_memory, groups, windows_only))
        configs = iter(
            original(
                vllm_config,
                [specs for specs, _, _, windows_only in workers if not windows_only],
                [memory for _, memory, _, windows_only in workers if not windows_only],
                global_kv_cache_groups,
            )
        )
        result = [None if worker[3] else next(configs) for worker in workers]
        paged = next(cfg for cfg in result if cfg is not None)
        builder = kv_cache_planning.get_kv_cache_config_builder(vllm_config)
        for index, (_, _, groups, windows_only) in enumerate(workers):
            if not windows_only:
                continue
            cfg = builder.get_kv_cache_config_from_groups(
                vllm_config, groups, paged.num_blocks
            )
            cfg.kv_tp_replicas = kv_cache_planning.kv_cache_groups_tp_replicas(
                groups,
                vllm_config.parallel_config.tensor_parallel_size,
                vllm_config.parallel_config.decode_context_parallel_size,
            )
            cfg.needs_kv_cache_zeroing = paged.needs_kv_cache_zeroing
            result[index] = cfg
        return result

    return get_kv_cache_configs


def _paged_blocks_per_request(vllm_config, kv_cache_groups) -> int:
    from vllm.utils.math_utils import cdiv

    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

    return sum(
        cdiv(
            group.kv_cache_spec.max_memory_usage_bytes(vllm_config),
            group.kv_cache_spec.page_size_bytes,
        )
        for group in kv_cache_groups
        if not isinstance(group.kv_cache_spec, RBLNDeepseekV4WindowSpec)
    )


@register_patch(
    target="vllm.v1.core.kv_cache_planning._max_memory_usage_bytes_from_groups",
    reason=(
        "Upstream charges every group to the one paged pool. The DeepSeek-V4 "
        "windows draw from bounded pools of their own, which get_kv_cache_configs "
        "has already taken out of the memory this is checked against."
    ),
    build=True,
)
def _build_deepseek_v4_memory_usage():
    from vllm.v1.core import kv_cache_planning

    from vllm_rbln.v1.core.kv_cache_config_builder import window_pool_pages

    original = kv_cache_planning._max_memory_usage_bytes_from_groups

    @functools.wraps(original)
    def max_memory_usage(builder, vllm_config, kv_cache_groups):
        pages = window_pool_pages(kv_cache_groups)
        if pages is None:
            return original(builder, vllm_config, kv_cache_groups)
        page_bytes = sum(page for _, page, slots in pages if slots is None)
        return page_bytes * _paged_blocks_per_request(vllm_config, kv_cache_groups)

    return max_memory_usage


@register_patch(
    target="vllm.v1.core.kv_cache_utils.get_max_concurrency_for_kv_cache_config",
    reason=(
        "The DeepSeek-V4 window IDs come from bounded pools separate from the "
        "paged blocks. Upstream's single-pool estimate counts them as paged "
        "blocks and misses the windows' own request limit."
    ),
    build=True,
)
def _build_deepseek_v4_max_concurrency():
    from vllm.v1.core import kv_cache_utils

    from vllm_rbln.v1.kv_cache import RBLNDeepseekV4WindowSpec

    original = kv_cache_utils.get_max_concurrency_for_kv_cache_config

    @functools.wraps(original)
    def get_max_concurrency(vllm_config, kv_cache_config):
        windows = [
            group.kv_cache_spec
            for group in kv_cache_config.kv_cache_groups
            if isinstance(group.kv_cache_spec, RBLNDeepseekV4WindowSpec)
        ]
        if not windows:
            return original(vllm_config, kv_cache_config)
        limits = [float(spec.max_requests) for spec in windows]
        if blocks := _paged_blocks_per_request(
            vllm_config, kv_cache_config.kv_cache_groups
        ):
            limits.append((kv_cache_config.num_blocks - 1) / blocks)
        return min(limits)

    return get_max_concurrency
