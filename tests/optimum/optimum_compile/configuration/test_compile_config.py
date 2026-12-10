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

import json
from pathlib import Path
from stat import S_IFREG
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import ResolvedRevision
from optimum.rbln import RBLNAutoModelForCausalLM
from transformers import GptOssConfig, LlamaConfig, PretrainedConfig, Qwen3Config

from vllm_rbln.config import OptimumWeightsIdentity, build_optimum_rbln_config
from vllm_rbln.utils.optimum.configuration import sync
from vllm_rbln.utils.optimum.configuration.compile_config import (
    compile_cache_name,
    prepare_compile_config,
)
from vllm_rbln.utils.optimum.configuration.multimodal import MULTIMODAL_CONFIG_BUILDERS
from vllm_rbln.utils.optimum.configuration.multimodal.qwen import (
    build_qwen3_5_config,
)


@pytest.fixture(autouse=True)
def npu_name(monkeypatch):
    monkeypatch.setattr(
        "vllm_rbln.platform.RblnPlatform.get_device_name", lambda: "RBLN-CA25"
    )


def _vllm_config(hf_config, *, optimum_overrides=None, prefill_chunk_size=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model="org/model",
            dtype=torch.bfloat16,
            max_model_len=8192,
            hf_config=hf_config,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        cache_config=SimpleNamespace(
            block_size=8192,
            user_specified_block_size=True,
            enable_prefix_caching=False,
            gpu_memory_utilization=0.9,
            num_gpu_blocks_override=None,
        ),
        additional_config=build_optimum_rbln_config(
            {
                "optimum_overrides": optimum_overrides or {},
                "prefill_chunk_size": prefill_chunk_size,
            }
        ),
    )


@pytest.mark.parametrize(
    ("env", "enabled"),
    [
        pytest.param(None, False, id="unset"),
        pytest.param("0", False, id="off"),
        pytest.param("1", True, id="on"),
    ],
)
@pytest.mark.parametrize(
    "config_cls, architecture",
    [(GptOssConfig, "GptOssForCausalLM"), (Qwen3Config, "Qwen3ForCausalLM")],
)
def test_decoder_region_model_selection(
    monkeypatch, env, enabled, config_cls, architecture
):
    if env is None:
        monkeypatch.delenv("VLLM_RBLN_USE_NESTED_COMPILE_REGION", raising=False)
    else:
        monkeypatch.setenv("VLLM_RBLN_USE_NESTED_COMPILE_REGION", env)
    config = config_cls(architectures=[architecture])
    inputs = prepare_compile_config(_vllm_config(config))
    assert inputs.model_cls == RBLNAutoModelForCausalLM.__name__
    assert inputs.rbln_config.get("nested_compile_region", False) is enabled


@pytest.mark.parametrize(
    "architecture, key",
    [
        ("Gemma3ForConditionalGeneration", "language_model"),
        ("Llama4ForConditionalGeneration", "language_model"),
        ("Idefics3ForConditionalGeneration", "text_model"),
        ("Qwen3VLForConditionalGeneration", None),
    ],
)
def test_multimodal_decoder_option(monkeypatch, architecture, key):
    monkeypatch.setenv("VLLM_RBLN_USE_NESTED_COMPILE_REGION", "1")
    config = PretrainedConfig(architectures=[architecture])
    inputs = prepare_compile_config(_vllm_config(config))
    decoder = inputs.rbln_config[key] if key else inputs.rbln_config
    assert decoder["nested_compile_region"] is True
    if key:
        assert "nested_compile_region" not in inputs.rbln_config


@pytest.mark.parametrize(
    "num_blocks, override_blocks, expected_blocks",
    [
        (None, None, None),
        (None, 0, None),
        (None, 16, 16),
        (16, None, 16),
        (16, 0, 16),
        (16, 16, 16),
    ],
)
@pytest.mark.parametrize(
    "architecture, key, override_key",
    [
        ("LlamaForCausalLM", None, None),
        ("Qwen3VLForConditionalGeneration", None, None),
        ("Gemma3ForConditionalGeneration", "language_model", "language_model"),
        ("Gemma3ForConditionalGeneration", "language_model", None),
        ("Idefics3ForConditionalGeneration", "text_model", "text_model"),
    ],
)
def test_explicit_blocks_replace_automatic_memory_budget(
    architecture, key, override_key, num_blocks, override_blocks, expected_blocks
):
    overrides = (
        {} if override_blocks is None else {"kvcache_num_blocks": override_blocks}
    )
    overrides = {override_key: overrides} if override_key else overrides
    cfg = _vllm_config(
        PretrainedConfig(architectures=[architecture]), optimum_overrides=overrides
    )
    cfg.cache_config.num_gpu_blocks_override = num_blocks
    inputs = prepare_compile_config(cfg)
    decoder = inputs.rbln_config[key] if key else inputs.rbln_config
    if expected_blocks is None:
        assert decoder["memory_budget"] == 0.9
    else:
        assert "memory_budget" not in decoder
        assert decoder["kvcache_num_blocks"] == expected_blocks
        if key:
            assert "kvcache_num_blocks" not in inputs.rbln_config
    assert cfg.additional_config.optimum_overrides == overrides
    assert cfg.cache_config.num_gpu_blocks_override == num_blocks
    assert cfg.cache_config.gpu_memory_utilization == 0.9


@pytest.mark.parametrize("memory_budget", [0.8, None])
@pytest.mark.parametrize("block_source", ["vllm", "optimum"])
@pytest.mark.parametrize(
    "architecture, decoder_key, budget_key",
    [
        ("LlamaForCausalLM", None, None),
        ("Qwen3VLForConditionalGeneration", None, None),
        ("Gemma3ForConditionalGeneration", "language_model", "language_model"),
        ("Gemma3ForConditionalGeneration", "language_model", None),
        ("Idefics3ForConditionalGeneration", "text_model", "text_model"),
        ("Idefics3ForConditionalGeneration", "text_model", None),
    ],
)
def test_explicit_blocks_validate_memory_budget_override(
    architecture, decoder_key, budget_key, block_source, memory_budget
):
    overrides: dict = {}
    decoder_overrides = (
        overrides.setdefault(decoder_key, {}) if decoder_key else overrides
    )
    if block_source == "optimum":
        decoder_overrides["kvcache_num_blocks"] = 16
    budget_overrides = overrides.setdefault(budget_key, {}) if budget_key else overrides
    budget_overrides["memory_budget"] = memory_budget
    cfg = _vllm_config(
        PretrainedConfig(architectures=[architecture]), optimum_overrides=overrides
    )
    if block_source == "vllm":
        cfg.cache_config.num_gpu_blocks_override = 16

    if memory_budget is not None:
        with pytest.raises(ValueError, match="memory_budget.*explicit.*block count"):
            prepare_compile_config(cfg)
    else:
        inputs = prepare_compile_config(cfg)
        decoder = inputs.rbln_config[decoder_key] if decoder_key else inputs.rbln_config
        assert decoder.get("memory_budget") is None
        assert decoder["kvcache_num_blocks"] == 16
    assert cfg.additional_config.optimum_overrides == overrides


def test_flag_conflicts_with_decoder_override(monkeypatch):
    monkeypatch.setenv("VLLM_RBLN_USE_NESTED_COMPILE_REGION", "1")
    with pytest.raises(ValueError, match="nested_compile_region"):
        prepare_compile_config(
            _vllm_config(
                Qwen3Config(architectures=["Qwen3ForCausalLM"]),
                optimum_overrides={"nested_compile_region": False},
            )
        )


def test_paligemma_compile_config_uses_full_prompt_prefill():
    cfg = _vllm_config(
        PretrainedConfig(architectures=["PaliGemmaForConditionalGeneration"])
    )
    inputs = prepare_compile_config(cfg)
    assert inputs.rbln_config["language_model"]["prefill_chunk_size"] == 8192
    assert cfg.additional_config.optimum_overrides == {}


def test_dtype_override_points_to_vllm_dtype():
    cfg = _vllm_config(
        Qwen3Config(architectures=["Qwen3ForCausalLM"]),
        optimum_overrides={"dtype": "bfloat16"},
    )
    with pytest.raises(ValueError, match="`dtype` cannot be set"):
        prepare_compile_config(cfg)


@pytest.mark.parametrize(
    "arch, overrides",
    [
        ("Qwen3ForCausalLM", {"prefill_chunk_size": 256}),
        (
            "Gemma4ForConditionalGeneration",
            {"language_model": {"prefill_chunk_size": 256}},
        ),
    ],
)
def test_prefill_chunk_size_conflicting_with_override_is_rejected(arch, overrides):
    cfg = _vllm_config(
        PretrainedConfig(architectures=[arch]),
        optimum_overrides=overrides,
        prefill_chunk_size=512,
    )
    with pytest.raises(ValueError, match="Conflicting prefill chunk size"):
        prepare_compile_config(cfg)


@pytest.mark.parametrize("model_name", MULTIMODAL_CONFIG_BUILDERS)
@pytest.mark.parametrize(
    "kv_cache_capacity_fields", [{"memory_budget": 0.9}, {"kvcache_num_blocks": 16}]
)
def test_multimodal_builders_apply_kv_cache_capacity(
    model_name, kv_cache_capacity_fields
):
    config = MULTIMODAL_CONFIG_BUILDERS[model_name](
        4, 8192, 1024, 1, kv_cache_capacity_fields, 256
    )
    decoder = config.get("language_model", config.get("text_model", config))
    actual = {
        key: decoder[key]
        for key in ("memory_budget", "kvcache_num_blocks")
        if key in decoder
    }
    assert actual == kv_cache_capacity_fields


class TestQwen35ConfigBuilder:
    """Qwen3.5 takes the same parameters as the other Qwen VLMs: a block_size below
    max_model_len partitions the cache and selects flash attention, and a block_size
    equal to it leaves optimum's default, eager."""

    cfg = {
        "batch_size": 1,
        "num_devices": 1,
        "kv_cache_capacity_fields": {"memory_budget": 0.9},
        "prefill_chunk_size": 128,
    }

    def test_valid_partition_sets_kvcache_partition_len(self):
        param = build_qwen3_5_config(max_model_len=4096, block_size=1024, **self.cfg)
        assert param["attn_impl"] == "flash_attn"
        # block_size is actually carried into the compiled model.
        assert param["kvcache_partition_len"] == 1024
        assert param["max_seq_len"] == 4096

    def test_block_size_equal_max_model_len_leaves_eager(self):
        # One partition is not a partition: nothing is set, so optimum keeps its
        # default and the whole cache is one block.
        param = build_qwen3_5_config(max_model_len=4096, block_size=4096, **self.cfg)
        assert "attn_impl" not in param
        assert "kvcache_partition_len" not in param
        assert param["max_seq_len"] == 4096


@pytest.mark.usefixtures("compile_environment")
class TestCompileCacheName:
    def test_hub_commit_changes_hash(self, vllm_config_factory):
        cfg = vllm_config_factory(sync_config=False)
        model_config = cfg.model_config
        first_sha = "a" * 40
        model_config.revision = ResolvedRevision(first_sha, "main", model_config.model)
        first = prepare_compile_config(cfg)
        assert first.weights_identity == OptimumWeightsIdentity("hub", first_sha)

        model_config.revision = first_sha
        assert compile_cache_name(prepare_compile_config(cfg)) == compile_cache_name(
            first
        )

        model_config.revision = ResolvedRevision("b" * 40, "main", model_config.model)
        assert compile_cache_name(prepare_compile_config(cfg)) != compile_cache_name(
            first
        )

    def test_hub_config_commit_fallback_requires_same_repository(
        self, vllm_config_factory
    ):
        cfg = vllm_config_factory(sync_config=False)
        cfg.model_config.revision = "main"
        cfg.model_config.hf_config._commit_hash = "a" * 40
        assert prepare_compile_config(cfg).weights_identity == OptimumWeightsIdentity(
            "hub", "a" * 40
        )

        cfg.model_config.hf_config_path = "other/config"
        assert prepare_compile_config(cfg).weights_identity is None

        cfg.model_config.revision = "b" * 40
        assert prepare_compile_config(cfg).weights_identity == OptimumWeightsIdentity(
            "hub", "b" * 40
        )

    def test_local_weight_metadata_changes_hash(
        self, monkeypatch, tmp_path, vllm_config_factory
    ):
        weight = tmp_path / "model.safetensors"
        weight.touch()
        stat = Path.stat
        metadata = SimpleNamespace(
            st_mode=S_IFREG, st_size=1, st_mtime_ns=2, st_ctime_ns=3
        )

        def stat_weight(path, **kwargs):
            if path.parent == tmp_path and path.suffix == ".safetensors":
                return metadata
            return stat(path, **kwargs)

        monkeypatch.setattr(Path, "stat", stat_weight)

        def cache_name():
            cfg = vllm_config_factory(sync_config=False)
            cfg.model_config.model = str(tmp_path)
            cfg.model_config.hf_config._commit_hash = "a" * 40
            inputs = prepare_compile_config(cfg)
            assert inputs.weights_identity is not None
            assert inputs.weights_identity.source == "local"
            return compile_cache_name(inputs)

        initial = cache_name()
        assert cache_name() == initial

        for field in ("st_size", "st_mtime_ns", "st_ctime_ns"):
            before = getattr(metadata, field)
            setattr(metadata, field, before + 1)
            assert cache_name() != initial, field
            setattr(metadata, field, before)

        weight.rename(tmp_path / "model-00001-of-00001.safetensors")
        assert cache_name() != initial

    def test_local_weight_index_changes_hash(self, tmp_path, vllm_config_factory):
        first = tmp_path / "model-00001-of-00002.safetensors"
        second = tmp_path / "model-00002-of-00002.safetensors"
        first.write_bytes(b"first")
        second.write_bytes(b"second")
        index = tmp_path / "model.safetensors.index.json"
        weight_map = {"a": first.name, "b": second.name}
        index.write_text(json.dumps({"weight_map": weight_map}))
        cfg = vllm_config_factory(sync_config=False)
        cfg.model_config.model = str(tmp_path)
        initial = compile_cache_name(prepare_compile_config(cfg))

        first.write_bytes(b"larger shard")
        resized = compile_cache_name(prepare_compile_config(cfg))
        assert resized != initial

        weight_map["a"], weight_map["b"] = weight_map["b"], weight_map["a"]
        index.write_text(json.dumps({"weight_map": weight_map}))
        assert compile_cache_name(prepare_compile_config(cfg)) != resized

    @pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "globbed"])
    @pytest.mark.parametrize(
        ("name", "content"),
        [
            pytest.param(
                "pytorch_model.bin.index.json",
                json.dumps(
                    {"weight_map": {"a": "pytorch_model-00001-of-00001.bin"}}
                ).encode(),
                id="bin-index-without-shards",
            ),
            pytest.param("pytorch_model.bin", b"weights", id="bin-shard"),
        ],
    )
    def test_weights_the_loader_skips_do_not_change_hash(
        self, tmp_path, vllm_config_factory, indexed, name, content
    ):
        shard = tmp_path / "model-00001-of-00001.safetensors"
        shard.write_bytes(b"weights")
        if indexed:
            (tmp_path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": shard.name}})
            )
        cfg = vllm_config_factory(sync_config=False)
        cfg.model_config.model = str(tmp_path)
        safetensors_only = compile_cache_name(prepare_compile_config(cfg))

        (tmp_path / name).write_bytes(content)

        assert compile_cache_name(prepare_compile_config(cfg)) == safetensors_only

    def test_npu_type_changes_hash(self, monkeypatch, vllm_config_factory):
        ca25 = compile_cache_name(
            vllm_config_factory().additional_config.compile_config
        )
        monkeypatch.setattr(
            "vllm_rbln.platform.RblnPlatform.get_device_name", lambda: "RBLN-CA22"
        )
        assert (
            compile_cache_name(vllm_config_factory().additional_config.compile_config)
            != ca25
        )

    def test_npu_name_is_normalized(self, monkeypatch, vllm_config_factory):
        canonical = compile_cache_name(
            vllm_config_factory().additional_config.compile_config
        )
        monkeypatch.setattr(
            "vllm_rbln.platform.RblnPlatform.get_device_name", lambda: " rbln-ca25 "
        )
        cfg = vllm_config_factory()
        assert cfg.additional_config.compile_config.npu_name == "RBLN-CA25"
        assert compile_cache_name(cfg.additional_config.compile_config) == canonical

    def test_resolved_npu_type_is_preserved(self, monkeypatch, vllm_config_factory):
        cfg = vllm_config_factory()
        original = compile_cache_name(cfg.additional_config.compile_config)
        monkeypatch.setattr(
            "vllm_rbln.platform.RblnPlatform.get_device_name", lambda: "RBLN-CA22"
        )
        sync.sync_vllm_and_optimum(cfg)
        assert cfg.additional_config.compile_config.npu_name == "RBLN-CA25"
        assert compile_cache_name(cfg.additional_config.compile_config) == original

    def test_prefill_chunk_size_changes_hash(self, vllm_config_factory):
        # Two runs that would compile different prefill chunk sizes must not
        # collide on the same cache key.
        name_512 = compile_cache_name(
            vllm_config_factory(512).additional_config.compile_config
        )
        name_256 = compile_cache_name(
            vllm_config_factory(256).additional_config.compile_config
        )
        assert name_512 != name_256

    def test_scheduling_budget_does_not_change_hash(self, vllm_config_factory):
        first = vllm_config_factory(256, max_num_batched_tokens=8192)
        second = vllm_config_factory(256, max_num_batched_tokens=16384)
        assert compile_cache_name(first.additional_config.compile_config) == (
            compile_cache_name(second.additional_config.compile_config)
        )

    def test_dtype_changes_hash(self, vllm_config_factory):
        name_bf16 = compile_cache_name(
            vllm_config_factory(dtype=torch.bfloat16).additional_config.compile_config
        )
        name_fp32 = compile_cache_name(
            vllm_config_factory(dtype=torch.float32).additional_config.compile_config
        )
        assert name_bf16 != name_fp32

    @pytest.mark.parametrize(
        "overrides",
        [
            {"num_hidden_layers": 1},
            {"layer_types": ["sliding_attention"]},
            {"rope_parameters": {"rope_type": "linear", "factor": 2.0}},
            {"vision_config": {"num_hidden_layers": 1}},
            {"device": "custom_compile_target"},
        ],
    )
    def test_resolved_hf_overrides_change_hash(self, overrides, vllm_config_factory):
        hf_config = LlamaConfig(architectures=["LlamaForCausalLM"])
        hf_config.update(overrides)
        assert compile_cache_name(
            vllm_config_factory(hf_config=hf_config).additional_config.compile_config
        ) != compile_cache_name(vllm_config_factory().additional_config.compile_config)

    def test_equivalent_hf_configs_share_the_compiled_artifact(
        self, vllm_config_factory
    ):
        hf_config = LlamaConfig(architectures=["LlamaForCausalLM"])
        same_config = LlamaConfig.from_dict(hf_config.to_dict())
        assert compile_cache_name(
            vllm_config_factory(hf_config=hf_config).additional_config.compile_config
        ) == compile_cache_name(
            vllm_config_factory(hf_config=same_config).additional_config.compile_config
        )

    def test_nested_region_changes_hash(self, monkeypatch, vllm_config_factory):
        monkeypatch.delenv("VLLM_RBLN_USE_NESTED_COMPILE_REGION", raising=False)
        default = compile_cache_name(
            vllm_config_factory().additional_config.compile_config
        )
        monkeypatch.setenv("VLLM_RBLN_USE_NESTED_COMPILE_REGION", "0")
        assert (
            compile_cache_name(vllm_config_factory().additional_config.compile_config)
            == default
        )
        monkeypatch.setenv("VLLM_RBLN_USE_NESTED_COMPILE_REGION", "1")
        assert (
            compile_cache_name(vllm_config_factory().additional_config.compile_config)
            != default
        )

    def test_default_and_explicit_chunk_share_the_compiled_artifact(
        self, vllm_config_factory
    ):
        assert compile_cache_name(
            vllm_config_factory().additional_config.compile_config
        ) == compile_cache_name(
            vllm_config_factory(128).additional_config.compile_config
        )

    def test_key_survives_sync_and_model_path_replacement(self, vllm_config_factory):
        cfg = vllm_config_factory()
        original = compile_cache_name(cfg.additional_config.compile_config)
        cfg.model_config.model = cfg.additional_config.artifact_path
        cfg.cache_config.block_size = 128
        cfg.scheduler_config.max_num_batched_tokens = 512
        cfg.additional_config.optimum_overrides = {}
        cfg.model_config.hf_config.num_hidden_layers = 1
        assert compile_cache_name(cfg.additional_config.compile_config) == original

    @pytest.mark.parametrize("key", ["device", "create_runtimes"])
    def test_load_only_options_do_not_change_the_key(self, key, vllm_config_factory):
        cfg = vllm_config_factory()
        original = compile_cache_name(cfg.additional_config.compile_config)
        cfg.additional_config.compile_config.rbln_config[key] = 1
        assert compile_cache_name(cfg.additional_config.compile_config) == original

    def test_prefix_cache_sub_blocks_do_not_change_the_compiled_artifact(
        self, vllm_config_factory
    ):
        cfg = vllm_config_factory(prefix_caching=True)
        assert cfg.cache_config.block_size == 128
        assert cfg.additional_config.attn_block_size == 8192
        assert compile_cache_name(
            cfg.additional_config.compile_config
        ) == compile_cache_name(vllm_config_factory().additional_config.compile_config)


@pytest.mark.parametrize(
    "architecture, overrides, prefill_chunk_size, expected_chunk, default_calls",
    [
        ("LlamaForCausalLM", {}, None, 256, 1),
        ("LlamaForCausalLM", {"prefill_chunk_size": 384}, None, 384, 0),
        ("LlamaForCausalLM", {}, 512, 512, 0),
        ("Qwen3Model", {}, None, 256, 1),
        ("Qwen3Model", {"prefill_chunk_size": None}, None, 256, 1),
        ("Qwen3Model", {"prefill_chunk_size": 384}, None, 384, 0),
        (
            "Gemma3ForConditionalGeneration",
            {"language_model": {"prefill_chunk_size": 384}},
            None,
            384,
            0,
        ),
        ("PaliGemmaForConditionalGeneration", {}, None, 8192, 0),
    ],
)
def test_compile_config_resolve_chunk_before_considering_the_npu_default(
    monkeypatch,
    architecture,
    overrides,
    prefill_chunk_size,
    expected_chunk,
    default_calls,
):
    from vllm_rbln.utils.optimum.configuration import compile_config as compile_module

    calls = []

    def default_chunk():
        calls.append(True)
        return 256

    monkeypatch.setattr(compile_module, "default_prefill_chunk_size", default_chunk)
    cfg = _vllm_config(
        PretrainedConfig(architectures=[architecture]),
        optimum_overrides=overrides,
        prefill_chunk_size=prefill_chunk_size,
    )
    inputs = prepare_compile_config(cfg)
    decoder_config = inputs.rbln_config.get("language_model", inputs.rbln_config)
    assert decoder_config["prefill_chunk_size"] == expected_chunk
    assert len(calls) == default_calls


@pytest.mark.parametrize(
    "architecture, overrides, expected",
    [
        ("LlamaForCausalLM", {}, (1, 8192, 8192, 1)),
        (
            "LlamaForCausalLM",
            {
                "batch_size": 2,
                "max_seq_len": 4096,
                "kvcache_partition_len": 1024,
                "num_devices": 2,
            },
            (2, 4096, 1024, 2),
        ),
        ("Qwen3Model", {}, (1, 8192, 8192, 1)),
        (
            "Gemma3ForConditionalGeneration",
            {
                "language_model": {
                    "batch_size": 2,
                    "max_seq_len": 4096,
                    "kvcache_block_size": 1024,
                    "device": [0, 1],
                }
            },
            (2, 4096, 1024, 2),
        ),
        ("WhisperForConditionalGeneration", {}, (1, 8192, 8192, 1)),
    ],
)
def test_compile_config_contains_resolved_values(architecture, overrides, expected):
    hf_config = PretrainedConfig(
        architectures=[architecture], max_target_positions=8192
    )
    inputs = prepare_compile_config(
        _vllm_config(hf_config, optimum_overrides=overrides)
    )
    selected = inputs.rbln_config.get("language_model", inputs.rbln_config)
    length_key = (
        "dec_max_seq_len"
        if architecture == "WhisperForConditionalGeneration"
        else "max_seq_len"
    )
    assert (
        selected["batch_size"],
        selected[length_key],
        selected["kvcache_block_size"],
        selected["num_devices"],
    ) == expected


def test_whisper_rejects_a_block_size_that_conflicts_with_decoder_length():
    hf_config = PretrainedConfig(
        architectures=["WhisperForConditionalGeneration"], max_target_positions=8192
    )
    cfg = _vllm_config(hf_config, optimum_overrides={"kvcache_block_size": 4096})
    with pytest.raises(ValueError, match="kvcache_block_size"):
        prepare_compile_config(cfg)
