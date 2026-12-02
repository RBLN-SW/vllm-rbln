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

from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING

import torch

try:
    from lmcache.integration.vllm.kv_cache_groups import (
        group_layer_specs,
        is_scratch_group,
    )
except ImportError as e:
    raise ImportError(
        "RBLNLMCacheMPConnector requires an LMCache build with the engine-driven "
        "cache-group APIs (LMCache/LMCache#6027) and the RBLN MP companion change; "
        "the lmcache 0.5.7 wheel pinned in uv.lock predates them"
    ) from e
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.logger import init_logger
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

logger = init_logger(__name__)


def _check_stage_groups(config: KVCacheConfig) -> None:
    # LMCache numbers object groups by position and assumes a stage holds a
    # prefix of them (LMCache#6027). A stage missing an engine group that a later
    # group follows would shift every later number against the other stages.
    missing = None
    for index, group in enumerate(config.kv_cache_groups):
        if not group.layer_names:
            if missing is None:
                missing = index
        elif missing is not None and not is_scratch_group(group):
            raise ValueError(
                f"This pipeline stage holds no layer of KV cache group {missing} "
                f"but holds group {index}; LMCache would number this stage's "
                "object groups differently from the other stages"
            )


def _state_view(name, tensor, block_shape, dtype):
    # The runner adds a trailing singleton to rank-two caches at registration.
    expected = tuple(block_shape)
    actual = tuple(tensor.shape[1:])
    if tensor.dtype != dtype or not (
        actual == expected or (len(expected) == 1 and actual == (*expected, 1))
    ):
        raise ValueError(
            f"{name}: expected blocks of {expected} {dtype}, got "
            f"{tensor.shape} {tensor.dtype}"
        )
    return tensor.view(tensor.shape[0], 1, prod(expected)).view(torch.int8)


def _registration_layout(config: KVCacheConfig, caches, aux_specs):
    views = {}
    groups = []
    owners = {}
    for index, group in enumerate(config.kv_cache_groups):
        for name, spec in group_layer_specs(group).items():
            owners[name] = index, spec
            tensor = caches[name]
            if isinstance(spec, MambaSpec):
                if len(spec.shapes) != 1 or len(spec.dtypes) != 1:
                    raise ValueError(
                        f"{name}: expected one RBLN recurrent state tensor"
                    )
                (shape,), (dtype,) = spec.shapes, spec.dtypes
                tensor = _state_view(name, tensor, shape, dtype)
            views[name] = tensor
        groups.append(group)

    additions: list[dict[str, KVCacheSpec]] = [{} for _ in groups]
    for name, spec in aux_specs.items():
        if not spec.prefix_cacheable or spec.verify_only:
            continue
        if spec.owner not in owners:
            raise ValueError(f"{name}: unknown KV cache owner {spec.owner!r}")
        index, owner_spec = owners[spec.owner]
        view = _state_view(name, caches[name], spec.block_shape, spec.dtype)
        views[name] = view
        if isinstance(owner_spec, MLAAttentionSpec):
            # This region holds one byte row per logical block, independent
            # of the owner's attention state count or physical page size.
            owner_spec = replace(
                owner_spec,
                tokens_per_state=owner_spec.block_size,
                head_size=view.shape[-1],
                dtype=view.dtype,
                page_size_padded=None,
                storage_block_size=None,
            )
        additions[index][name] = owner_spec

    for index, extra in enumerate(additions):
        if not extra:
            continue
        group = groups[index]
        specs = {**group_layer_specs(group), **extra}
        if isinstance(getattr(group, "kv_cache_specs", None), dict):
            groups[index] = replace(
                group, layer_names=list(specs), kv_cache_specs=specs
            )
            continue
        spec = group.kv_cache_spec
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = replace(spec, kv_cache_specs=specs)
        elif any(layer_spec != spec for layer_spec in extra.values()):
            spec = UniformTypeKVCacheSpecs(
                block_size=spec.block_size, kv_cache_specs=specs
            )
        groups[index] = replace(group, layer_names=list(specs), kv_cache_spec=spec)
    # LMCache numbers its transfer groups by first tensor occurrence. Keep
    # auxiliary tensors with their engine group, regardless of insertion order.
    ordered_views = {
        name: views[name] for group in groups for name in group.layer_names
    }
    return replace(config, kv_cache_groups=groups), ordered_views


class RBLNLMCacheMPConnector(LMCacheMPConnector):
    """Register RBLN block state with its owner's engine block table."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: "KVConnectorRole",
        kv_cache_config: KVCacheConfig | None = None,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._engine_kv_cache_config = kv_cache_config

    def register_block_aux_kv_caches(self, specs: dict[str, RBLNBlockAuxSpec]) -> None:
        self._aux_specs = specs

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        config = self._engine_kv_cache_config
        aux = getattr(self, "_aux_specs", {})
        if config is not None:
            _check_stage_groups(config)
        if not aux and (config is None or not config.has_mamba_layers):
            self._kv_cache_config = config
            return super().register_kv_caches(kv_caches)
        if self._save_unfull_chunk:
            raise ValueError("RBLN engine-driven state transfer requires full chunks")
        if config is None:
            raise ValueError(
                "RBLN auxiliary KV caches require a KV cache configuration"
            )
        # The parent may consume this configuration later, at engine readiness.
        self._kv_cache_config, views = _registration_layout(config, kv_caches, aux)
        # Layer counts may differ between pipeline stages, but every stage must
        # have auxiliary tensors in the same groups: a group's auxiliary tensors
        # add an LMCache object group, and LMCache#6027 cannot detect the shift.
        logger.info(
            "RBLN LMCache MP registration: per engine group (layers, aux) %s",
            [
                (
                    len(group.layer_names),
                    sum(name in aux for name in group.layer_names),
                )
                for group in self._kv_cache_config.kv_cache_groups
            ],
        )
        super().register_kv_caches(views)
