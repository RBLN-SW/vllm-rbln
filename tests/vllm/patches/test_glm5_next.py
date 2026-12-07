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

from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.utils import get_pp_indices
from vllm.v1.core import kv_cache_utils
from vllm.v1.kv_cache_interface import MambaSpec, MLAAttentionSpec

from vllm_rbln import envs
from vllm_rbln.v1.kv_cache import (
    RBLNMambaSpec,
    RBLNScratchMambaSpec,
    RBLNSideMLASpec,
)
from vllm_rbln.v1.worker.utils import kv_cache_extents


def test_nvfp4_dispatch_preserves_checkpoint_exclusions(monkeypatch):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.linear import (
        ReplicatedLinear,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.quantization import get_quantization_config
    from vllm.model_executor.model_loader.utils import configure_quant_config

    from vllm_rbln.model_executor.layers.quantization.nvfp4 import (
        RBLNModelOptNvFp4FusedMoE,
        RBLNModelOptNvFp4LinearMethod,
    )
    from vllm_rbln.model_executor.models.glm5_next import (
        RBLNGlm5NextForConditionalGeneration,
    )
    from vllm_rbln.patches import apply_registrations, modelopt_mixed_config

    apply_registrations()

    config = get_quantization_config("modelopt_fp4").from_config(
        {
            "quant_algo": "NVFP4",
            "ignore": [
                "model.language_model.layers.3.mlp.gate",
                "model.language_model.layers.3.mlp.shared_experts*",
                "model.language_model.layers.3.self_attn*",
            ],
        }
    )
    configure_quant_config(config, RBLNGlm5NextForConditionalGeneration)
    monkeypatch.setattr(
        modelopt_mixed_config,
        "current_platform",
        SimpleNamespace(is_cr13=lambda: True),
    )
    layer = ReplicatedLinear.__new__(ReplicatedLinear)
    assert isinstance(
        config.get_quant_method(layer, "model.layers.0.mlp.down_proj"),
        RBLNModelOptNvFp4LinearMethod,
    )
    experts = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(experts)
    experts.moe_config = SimpleNamespace()
    assert isinstance(
        config.get_quant_method(experts, "model.layers.3.mlp.experts"),
        RBLNModelOptNvFp4FusedMoE,
    )
    for name in ("mlp.gate", "mlp.shared_experts.gate_up_proj", "self_attn.q_b_proj"):
        assert isinstance(
            config.get_quant_method(layer, f"model.layers.3.{name}"),
            UnquantizedLinearMethod,
        )
    monkeypatch.setattr(
        modelopt_mixed_config,
        "current_platform",
        SimpleNamespace(is_cr13=lambda: False),
    )
    with pytest.raises(ValueError, match="RBLN-CR13"):
        config.get_quant_method(layer, "model.layers.0.mlp.down_proj")


@pytest.mark.parametrize(
    "pp, pool_start, same_phase_layers", [(4, 11, (12, 16)), (8, 10, (10, 14))]
)
@pytest.mark.parametrize("shards", [1, 2, 4])
@pytest.mark.parametrize("mtp", [False, True])
def test_short_pp_stages_align_kda_groups_and_cache_pools(
    monkeypatch, pp, pool_start, same_phase_layers, shards, mtp
):
    monkeypatch.setattr(envs, "VLLM_RBLN_NUM_HIDDEN_LAYERS", 0)
    layer_types = ["dsa" if i % 4 == 3 else "kda" for i in range(45)]
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="glm5_next_text", layer_types=layer_types
            ),
            get_total_num_hidden_layers=lambda: 45,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp),
        attention_config=SimpleNamespace(hisparse_config=None),
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=128, prefix_cache_retention_interval=None
        ),
    )
    specs = {}
    for layer in range(45 + int(mtp)):
        prefix = f"model.layers.{layer}.self_attn.attn."
        if layer % 4 == 3 or layer == 45:
            for slot, head_size, tokens_per_state in ((0, 512, 1), (1, 128, 4)):
                specs[prefix + str(slot)] = MLAAttentionSpec(
                    block_size=1024,
                    num_kv_heads=1,
                    head_size=head_size,
                    dtype=torch.uint8,
                    tokens_per_state=tokens_per_state,
                )
        else:
            for shard in range(shards):
                specs[prefix + str(shard)] = MambaSpec(
                    block_size=16384,
                    shapes=((1024, 512),),
                    dtypes=(torch.uint8,),
                )

    groups = kv_cache_utils._get_kv_cache_groups_glm5_next(config, specs)
    assert groups is not None
    group_ids = {
        name: i for i, group in enumerate(groups) for name in group.layer_names
    }
    assert sorted(name for group in groups for name in group.layer_names) == sorted(
        specs
    )
    for shard in range(shards):
        first = f"model.layers.{same_phase_layers[0]}.self_attn.attn.{shard}"
        second = f"model.layers.{same_phase_layers[1]}.self_attn.attn.{shard}"
        assert group_ids[first] == group_ids[second]

    for rank in range(pp):
        start, end = get_pp_indices(45, rank, pp)
        if rank == pp - 1:
            end += int(mtp)
        worker = {n: s for n, s in specs.items() if start <= int(n.split(".")[2]) < end}
        projected = kv_cache_utils._project_kv_cache_groups_to_worker(groups, worker)
        capacity = sum(
            isinstance(spec, MLAAttentionSpec) and spec.tokens_per_state == 1
            for spec in worker.values()
        )
        assert all(
            len(group.layer_names) <= capacity
            for group in projected
            if isinstance(group.kv_cache_spec, MambaSpec)
        )
        cache = kv_cache_utils.get_kv_cache_config_from_groups(
            config, projected, 1 << 30
        )
        extents = kv_cache_extents(cache)
        assert set(extents) == set(worker)
        if start <= pool_start < end:
            extent = extents[f"model.layers.{pool_start}.self_attn.attn.0"]
            for layer in range(pool_start, pool_start + 4):
                for shard in range(1 if layer % 4 == 3 else shards):
                    assert (
                        extents[f"model.layers.{layer}.self_attn.attn.{shard}"]
                        == extent
                    )


def test_indexer_rows_join_the_attention_group_and_states_get_side_groups(
    monkeypatch,
):
    """The indexer's scale and tail rows share the key's block ids; the conv ring
    and draft records are groups of their own. Every page size is its own
    tensors, and a state still aliases a latent slot."""
    monkeypatch.setattr(envs, "VLLM_RBLN_NUM_HIDDEN_LAYERS", 0)
    layer_types = ["dsa" if i % 4 == 3 else "kda" for i in range(8)]
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type="glm5_next_text", layer_types=layer_types
            ),
            get_total_num_hidden_layers=lambda: 8,
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None, prefix_cache_retention_interval=None
        ),
    )

    def mla(head_size, dtype, tokens_per_state, cls=MLAAttentionSpec):
        return cls(
            block_size=1024,
            num_kv_heads=1,
            head_size=head_size,
            dtype=dtype,
            tokens_per_state=tokens_per_state,
        )

    state = RBLNMambaSpec(block_size=1024, shapes=((1024, 512),), dtypes=(torch.uint8,))
    conv = RBLNMambaSpec(
        block_size=1024, shapes=((4, 3, 2, 64),), dtypes=(torch.bfloat16,)
    )
    drafts = RBLNScratchMambaSpec(
        block_size=1024, shapes=((2, 1, 4, 128),), dtypes=(torch.bfloat16,)
    )
    attention = {
        0: mla(512, torch.uint8, 1),
        1: mla(128, torch.uint8, 4),
        2: mla(1, torch.float16, 4, RBLNSideMLASpec),
        3: mla(256, torch.bfloat16, 128, RBLNSideMLASpec),
    }
    specs = {}
    for layer, kind in enumerate(layer_types):
        prefix = f"model.layers.{layer}.self_attn.attn."
        if kind == "dsa":
            specs.update({prefix + str(slot): s for slot, s in attention.items()})
        else:
            specs[prefix + "0"] = state
            specs[prefix + "1"] = conv
            specs[prefix + "2"] = drafts

    groups = kv_cache_utils.get_kv_cache_groups(config, dict(specs))
    group_of = {name: i for i, group in enumerate(groups) for name in group.layer_names}
    assert sorted(group_of) == sorted(specs)
    for layer in (3, 7):
        prefix = f"model.layers.{layer}.self_attn.attn."
        assert len({group_of[prefix + str(slot)] for slot in attention}) == 1
    for spec in (conv, drafts):
        assert len({group_of[n] for n, s in specs.items() if s is spec}) == 1
    assert (
        len({group_of[n] for n, s in specs.items() if s in (state, conv, drafts)}) > 2
    )

    blocks = 6
    per_block = kv_cache_utils._get_kv_cache_bytes_per_block(groups)
    cache = kv_cache_utils.get_kv_cache_config_from_groups(
        config, groups, blocks * per_block
    )
    extents = kv_cache_extents(cache)
    assert set(extents) == set(specs)
    assert all(
        n == specs[name].page_size_bytes * blocks for name, (_, n) in extents.items()
    )
    latent = {extents[n] for n, s in specs.items() if s is attention[0]}
    assert {extents[n] for n, s in specs.items() if s is state} <= latent
    own = [n for n, s in specs.items() if s is not state]
    assert len({extents[n] for n in own}) == len(own)
