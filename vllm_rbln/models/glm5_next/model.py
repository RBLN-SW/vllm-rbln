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

"""GLM-5.3 for the RBLN model runner: the RBLN GLM-5.3 classes, on the
Transformers config vLLM 0.34 builds.

The RBLN classes read the field names of the config vLLM itself shipped for
GLM-5.3 before; Transformers names five of them differently and spells a DSA
layer `indexed_attention`, so each class gives the config those names first. vLLM
0.34 also merges the processor kwargs without a modality, so the processing
info reads a modality's own `images_kwargs` / `videos_kwargs` itself.

The model groups its caches itself (upstream's SupportsKVCacheGrouping): the
MLA latent and indexer caches share one block table, and the KDA states are
groups whose pages the RBLN KV cache config builder lays on the MLA latent
blocks, as vLLM 0.31 grouped GLM-5.3.
"""

from dataclasses import replace
from typing import Any

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.models.interfaces import SupportsKVCacheGrouping
from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index
from vllm.models.glm5next.common.model import (
    _MHC_POST_MULT_VALUE,
    _VISION_RMS_NORM_EPS,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_planning import create_kv_cache_group_specs
from vllm.v1.kv_cache_interface import (
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)

from vllm_rbln.models.glm5_next import modeling as glm5_next
from vllm_rbln.models.interfaces import SupportsRBLNEncoderGraph
from vllm_rbln.models.vision import GridThwEncoderItems
from vllm_rbln.utils import EncoderInput


def use_rbln_config_names(config: PretrainedConfig) -> None:
    config.mhc_num_residual_streams = config.hc_mult
    config.mhc_sinkhorn_iterations = config.hc_sinkhorn_iters
    config.mhc_post_mult_value = _MHC_POST_MULT_VALUE
    config.moe_renormalize = config.norm_topk_prob
    config.num_experts_per_token = config.num_experts_per_tok
    # Upstream counts both spellings as attention layers.
    config.layer_types = [
        "deepseek_sparse_attention" if kind == "indexed_attention" else kind
        for kind in config.layer_types
    ]


def _layer_index(cache_name: str) -> int:
    # A cache name carries its slot after the layer's attention module.
    return extract_layer_index(cache_name.rsplit(".", 1)[0])


class Glm5NextKVCacheGrouping(SupportsKVCacheGrouping):
    @classmethod
    def get_kv_cache_groups(
        cls, vllm_config: VllmConfig, kv_cache_spec: dict[str, KVCacheSpec]
    ) -> list[KVCacheGroupSpec]:
        """One group of the MLA latent and indexer caches, then the KDA states
        on MLA latent pages: as many groups as the most states a pipeline stage
        holds per MLA latent cache, each state in the group of its layer's phase
        in the attention period and its head group."""
        state_specs = {
            name: spec
            for name, spec in kv_cache_spec.items()
            if isinstance(spec, MambaSpec)
        }
        attn_specs = {
            name: spec
            for name, spec in kv_cache_spec.items()
            if not isinstance(spec, MambaSpec)
        }
        assert all(type(spec) is MLAAttentionSpec for spec in attn_specs.values())
        attn_spec = UniformTypeKVCacheSpecs.from_specs(attn_specs)
        assert attn_spec is not None
        attn_group = KVCacheGroupSpec(list(attn_specs), attn_spec)
        if not state_specs:
            return [attn_group]
        mla_names = [
            name
            for name, spec in attn_specs.items()
            if isinstance(spec, MLAAttentionSpec) and spec.tokens_per_state == 1
        ]
        mla_pages = {attn_specs[name].page_size_bytes for name in mla_names}
        assert len(mla_pages) == 1, mla_pages
        mla_page = mla_pages.pop()
        state_spec = next(iter(state_specs.values()))
        assert all(spec == state_spec for spec in state_specs.values())
        if state_spec.real_page_size_bytes > mla_page:
            raise ValueError(
                f"the KDA state page ({state_spec.real_page_size_bytes} bytes) "
                f"does not fit the MLA latent page ({mla_page} bytes)"
            )

        # States by (layer, head group), and each pipeline stage's layers with
        # the draft's attention on the last.
        states = sorted(
            (_layer_index(name), int(name.rsplit(".", 1)[1]), name)
            for name in state_specs
        )
        mla_layers = [_layer_index(name) for name in mla_names]
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        total_layers = vllm_config.model_config.get_total_num_hidden_layers()
        stages = []
        for rank in range(pp_size):
            start, end = get_pp_indices(total_layers, rank, pp_size)
            if rank == pp_size - 1:
                end = max(end, max(mla_layers) + 1, states[-1][0] + 1)
            stages.append((start, end))
        num_groups = cdiv(len(states), len(mla_layers))
        for start, end in stages:
            num_states = sum(start <= layer < end for layer, _, _ in states)
            num_mla = sum(start <= layer < end for layer in mla_layers)
            if num_states and not num_mla:
                raise ValueError(
                    "a pipeline stage has KDA layers but no MLA layer to share "
                    "blocks with; realign the stage boundaries "
                    "(VLLM_PP_LAYER_PARTITION)"
                )
            if num_states:
                num_groups = max(num_groups, cdiv(num_states, num_mla))

        layer_types = vllm_config.model_config.hf_text_config.layer_types
        period = next(
            p
            for p in range(1, len(layer_types) + 1)
            if all(kind == layer_types[i % p] for i, kind in enumerate(layer_types))
        )
        phases = sorted({(layer % period, slot) for layer, slot, _ in states})
        names: list[list[str]] = [[] for _ in range(num_groups)]
        if len(phases) > num_groups or vllm_config.kv_transfer_config is not None:
            for index, name in enumerate(state_specs):
                names[index % num_groups].append(name)
        else:
            phase_ids = {phase: i for i, phase in enumerate(phases)}
            for start, end in stages:
                capacity = sum(start <= layer < end for layer in mla_layers)
                local: list[list[str]] = [[] for _ in range(num_groups)]
                overflow = []
                for layer, slot, name in states:
                    if not start <= layer < end:
                        continue
                    group_id = phase_ids[layer % period, slot]
                    if len(local[group_id]) < capacity:
                        local[group_id].append(name)
                    else:
                        overflow.append(name)
                extra_groups = num_groups - len(phases)
                assert not overflow or extra_groups > 0
                for i, name in enumerate(overflow):
                    local[len(phases) + i % extra_groups].append(name)
                assert all(len(group) <= capacity for group in local)
                for selected, stage_names in zip(names, local):
                    selected.extend(stage_names)
        padded = {
            name: replace(spec, page_size_padded=mla_page)
            for name, spec in state_specs.items()
        }
        return [attn_group] + create_kv_cache_group_specs(padded, names)


class Glm5NextForCausalLM(glm5_next.RBLNGlm5NextForCausalLM, Glm5NextKVCacheGrouping):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        use_rbln_config_names(vllm_config.model_config.hf_text_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    @staticmethod
    def get_model_state_cls():
        # The KDA states are recurrent, though the model is not IsHybrid: under
        # MTP a verify step replays the accepted drafts.
        from vllm_rbln.v1.worker.model_states.mamba_hybrid import (
            RBLNMambaHybridModelState,
        )

        return RBLNMambaHybridModelState


class Glm5NextProcessingInfo(glm5_next.RBLNGlm5NextProcessingInfo):
    def get_max_frame_tokens(self, modality: str) -> int:
        processor = getattr(self.get_hf_processor(), f"{modality}_processor")
        kwargs = (
            self.ctx.model_config.get_multimodal_config().merge_mm_processor_kwargs({})
        )
        scoped = kwargs.get(f"{modality}s_kwargs")
        limit = {**kwargs, **(scoped or {})}.get("max_image_tokens")
        return processor.max_image_tokens if limit is None else int(limit)


@MULTIMODAL_REGISTRY.register_processor(
    glm5_next._RBLNGlm5NextMultiModalProcessor,
    info=Glm5NextProcessingInfo,
    dummy_inputs=glm5_next.Glm4vDummyInputsBuilder,
)
class Glm5NextForConditionalGeneration(
    glm5_next.RBLNGlm5NextForConditionalGeneration,
    Glm5NextKVCacheGrouping,
    GridThwEncoderItems,
    SupportsRBLNEncoderGraph,
):
    vision_tower_attr = "visual"

    @staticmethod
    def get_model_state_cls():
        # The KDA states are recurrent, though the model is not IsHybrid: under
        # MTP a verify step replays the accepted drafts.
        from vllm_rbln.v1.worker.model_states.mamba_hybrid import (
            RBLNMambaHybridModelState,
        )

        return RBLNMambaHybridModelState

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        hf_config = vllm_config.model_config.hf_config
        use_rbln_config_names(vllm_config.model_config.hf_text_config)
        # The tower was trained with this eps, not the checkpoint's; vLLM 0.31's
        # config forced it, and upstream now keeps it in the model instead.
        hf_config.vision_config.rms_norm_eps = _VISION_RMS_NORM_EPS
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if isinstance(self.visual, PPMissingLayer):
            return
        self._rotary_table = glm5_next._rotary_table(self.visual)
        # The RBLN class derives its buckets apart, until the two merge.
        assert self.mm_encoder_patch_buckets == [
            budget * self.visual.spatial_merge_size**2
            for budget in self.get_rbln_encoder_token_budgets(vllm_config)
        ]

    # The encoder graph manager's.
    @classmethod
    def get_rbln_encoder_token_budgets(cls, vllm_config: VllmConfig) -> list[int]:
        """Unset, the processor's largest frame of each modality served."""
        model_config = vllm_config.model_config
        mm_config = model_config.get_multimodal_config()
        modalities = [
            m for m in ("image", "video") if mm_config.get_limit_per_prompt(m) > 0
        ]
        if not modalities:
            return []
        if budgets := vllm_config.additional_config.encoder_token_budgets:
            return sorted(budgets)
        info = MULTIMODAL_REGISTRY.create_processor(model_config).info
        return sorted({info.get_max_frame_tokens(m) for m in modalities})

    def get_rbln_encoder_module(self) -> nn.Module:
        return glm5_next._RBLNGlm5NextVisionEncoder(self.visual, self.mm_embeds_dtype)

    def get_rbln_encoder_input_specs(self, token_budget: int) -> list[EncoderInput]:
        return self._mm_input_specs(token_budget * self.visual.spatial_merge_size**2)

    def prepare_rbln_encoder_replay_buffers(
        self, mm_kwargs: dict[str, Any]
    ) -> list[list[torch.Tensor]]:
        """One run a temporal patch, as upstream's cu_seqlens splits attention
        at each. The 2D RoPE layout is `[h, w, h, w]` across each head, from
        one table for both spatial axes."""
        key = "pixel_values" if "pixel_values" in mm_kwargs else "pixel_values_videos"
        grid_key = "image_grid_thw" if key == "pixel_values" else "video_grid_thw"
        ((_, h, w),) = mm_kwargs[grid_key].tolist()
        merge = self.visual.spatial_merge_size
        spatial_order = (
            torch.arange(h * w)
            .view(h // merge, merge, w // merge, merge)
            .permute(0, 2, 1, 3)
            .flatten()
        )
        assert self._rotary_table is not None
        cos_rows, sin_rows = self._rotary_table.rows(max(h, w))
        h_ids, w_ids = spatial_order // w, spatial_order % w
        cos_h, cos_w = cos_rows[h_ids], cos_rows[w_ids]
        sin_h, sin_w = sin_rows[h_ids], sin_rows[w_ids]
        cos = torch.cat([cos_h, cos_w, cos_h, cos_w], dim=-1)
        sin = torch.cat([sin_h, sin_w, sin_h, sin_w], dim=-1)
        key_bias = torch.zeros(1, 1, h * w)
        return [[frame, cos, sin, key_bias] for frame in mm_kwargs[key].split(h * w)]


class Glm5NextMTP(glm5_next.RBLNGlm5NextMTP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        use_rbln_config_names(vllm_config.model_config.hf_text_config)
        super().__init__(vllm_config=vllm_config, prefix=prefix)
