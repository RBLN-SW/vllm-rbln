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

from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)

from vllm_rbln.patches.model_arch_config import register_convertor
from vllm_rbln.patches.registry import add_registration, register_patch

_MODULE = "vllm_rbln.model_executor.models.glm5_next"


class Glm5NextMTPConvertor(ModelArchConfigConvertorBase):
    def get_num_hidden_layers(self) -> int:
        return self.hf_text_config.num_nextn_predict_layers


@add_registration(
    reason=(
        "Upstream's GLM-5.3 model binds FLA / TileLang / DeepGEMM kernels and the "
        "hybrid mamba state manager, so the RBLN model replaces its architectures."
    )
)
def register_glm5_next() -> None:
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(
        "Glm5NextForCausalLM", f"{_MODULE}:RBLNGlm5NextForCausalLM"
    )
    ModelRegistry.register_model(
        "Glm5NextForConditionalGeneration",
        f"{_MODULE}:RBLNGlm5NextForConditionalGeneration",
    )
    # The MTP drafter vLLM's speculative config selects for a glm5_next target.
    ModelRegistry.register_model("Glm5NextMTPModel", f"{_MODULE}:RBLNGlm5NextMTP")


@add_registration(
    reason=(
        "Upstream has no model arch config convertor for glm5_next_mtp, the type "
        "SpeculativeConfig gives a GLM-5.3 MTP draft, so the base convertor reports "
        "the target's num_hidden_layers as the draft's layer count. Report "
        "num_nextn_predict_layers, as upstream's DeepSeek and GLM-4 MoE MTP "
        "convertors do."
    )
)
def register_glm5_next_mtp_convertor() -> None:
    # TODO(vllm): delete once upstream registers a glm5_next_mtp convertor;
    # register_convertor raises from then on.
    register_convertor("glm5_next_mtp", Glm5NextMTPConvertor)


@add_registration(
    reason=(
        "The RBLN GLM-5.3 model is not IsHybrid (its KDA states are MambaSpec head "
        "groups on MLA latent blocks), so vLLM skips the Mamba cache setup a hybrid "
        "model gets. Mapping its architectures to MambaModelConfig gives prefix "
        "caching the 'align' mode and a Mamba block of block_size."
    )
)
def register_glm5_next_mamba_config() -> None:
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP, MambaModelConfig

    for arch in ("Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"):
        MODELS_CONFIG_MAP[arch] = MambaModelConfig


@register_patch(
    target="vllm.v1.core.kv_cache_utils._pp_balanced_mamba_group_count",
    reason=(
        "Upstream reads each GLM-5.3 cache's layer with extract_layer_index, which "
        "asserts one integer a name; the RBLN caches carry a slot after the layer "
        "(model.layers.<layer>.self_attn.attn.<slot>), so pipeline parallel fails "
        "there. The wrapper drops the slot and calls upstream."
    ),
    build=True,
)
def _build_pp_balanced_mamba_group_count():
    from vllm.v1.core import kv_cache_utils

    original = kv_cache_utils._pp_balanced_mamba_group_count

    @functools.wraps(original)
    def _pp_balanced_mamba_group_count(
        vllm_config, mamba_layer_names: list[str], mla_layer_names: list[str]
    ) -> int | None:
        return original(
            vllm_config,
            [name.rsplit(".", 1)[0] for name in mamba_layer_names],
            [name.rsplit(".", 1)[0] for name in mla_layer_names],
        )

    return _pp_balanced_mamba_group_count


@register_patch(
    target="vllm.v1.core.kv_cache_utils._get_kv_cache_groups_glm5_next",
    reason=(
        "Upstream exposes no group-placement hook. Its KDA groups make "
        "whole-pool graph inputs cross attention periods inconsistently. "
        "Groups aligned with attention phases while retaining scheduler's group count."
    ),
    build=True,
)
def _build_glm5_next_phase_groups():
    from vllm.distributed.utils import get_pp_indices
    from vllm.model_executor.models.utils import extract_layer_index
    from vllm.v1.core.kv_cache_utils import _get_kv_cache_groups_glm5_next
    from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

    @functools.wraps(_get_kv_cache_groups_glm5_next)
    def phase_groups(vllm_config, kv_cache_spec):
        groups = _get_kv_cache_groups_glm5_next(vllm_config, kv_cache_spec)
        if groups is None:
            return groups
        config = vllm_config.model_config.hf_text_config
        if config.model_type not in ("glm5_next", "glm5_next_text"):
            return groups
        states = sorted(
            (
                extract_layer_index(name.rsplit(".", 1)[0]),
                int(name.rsplit(".", 1)[1]),
                name,
            )
            for name, spec in kv_cache_spec.items()
            if isinstance(spec, MambaSpec)
        )
        state_groups = [g for g in groups if isinstance(g.kv_cache_spec, MambaSpec)]
        # Residual slots follow the convolution and draft slots. Keep a stable
        # independent-ID fallback when there are too few groups for every phase.
        slots = {slot for _, slot, _ in states}
        residual_slots = slots - set(range(len(slots)))
        if residual_slots:
            ordered = [name for _, _, name in states]
            for i, group in enumerate(state_groups):
                group.layer_names = ordered[i :: len(state_groups)]
        elif vllm_config.kv_transfer_config is not None:
            return groups

        layer_types = config.layer_types
        period = next(
            p
            for p in range(1, len(layer_types) + 1)
            if all(kind == layer_types[i % p] for i, kind in enumerate(layer_types))
        )
        phases = sorted({(layer % period, shard) for layer, shard, _ in states})
        if len(phases) > len(state_groups):
            return groups

        mla_layers = [
            extract_layer_index(name.rsplit(".", 1)[0])
            for name, spec in kv_cache_spec.items()
            if type(spec) is MLAAttentionSpec and spec.tokens_per_state == 1
        ]
        phase_ids = {phase: i for i, phase in enumerate(phases)}
        names: list[list[str]] = [[] for _ in state_groups]
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        total_layers = vllm_config.model_config.get_total_num_hidden_layers()
        for rank in range(pp_size):
            start, end = get_pp_indices(total_layers, rank, pp_size)
            if rank == pp_size - 1:
                # Draft attention belongs to the last stage and also owns slots.
                end = max(end, max(mla_layers) + 1, states[-1][0] + 1)
            capacity = sum(start <= layer < end for layer in mla_layers)
            local: list[list[str]] = [[] for _ in state_groups]
            by_phase: list[list[tuple[int, int, str]]] = [[] for _ in phases]
            for layer, slot, name in states:
                if start <= layer < end:
                    by_phase[phase_ids[layer % period, slot]].append(
                        (layer, slot, name)
                    )
            overflow = []
            for group_id, ((_, slot), members) in enumerate(zip(phases, by_phase)):
                excess = max(0, len(members) - capacity)
                if excess > capacity:
                    return groups
                retained, spilled = members[:capacity], members[capacity:]
                if slot in residual_slots and excess:
                    # Move residual overflow to the front and put the tail in
                    # its place. Interior layers keep matching high/low pools,
                    # and a tail's two planes still have distinct block tables.
                    retained = members[capacity:] + members[excess:capacity]
                    spilled = members[:excess]
                overflow.extend(spilled)
                local[group_id] = [name for _, _, name in retained]

            extra_groups = len(state_groups) - len(phases)
            if overflow and not extra_groups:
                return groups
            for i, (_, _, name) in enumerate(sorted(overflow)):
                local[len(phases) + i % extra_groups].append(name)
            assert all(len(group) <= capacity for group in local)
            for selected, stage_names in zip(names, local):
                selected.extend(stage_names)

        for group, selected in zip(state_groups, names):
            group.layer_names = selected
        return groups

    return phase_groups
