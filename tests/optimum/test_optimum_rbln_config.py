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

"""`--rbln-*` CLI flags -> `additional_config` -> `OptimumRBLNConfig`."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

from vllm_rbln import envs
from vllm_rbln.config import _GROUP_TITLE, OptimumRBLNConfig, _resolve


@pytest.fixture(autouse=True)
def on_the_optimum_path():
    """Either name in the environment would silently move this file to the other
    path, so say so instead of testing the wrong one."""
    assert envs.model_impl_from_env() == "optimum"


@pytest.fixture(scope="module")
def parser() -> FlexibleArgumentParser:
    # add_cli_args() ends in current_platform.pre_register_and_update(parser),
    # which is where the RBLN group is registered.
    return AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())


def test_the_flags_are_registered_on_this_path(parser):
    """The group is added before the arguments are parsed, so it cannot depend
    on which path was selected."""
    assert any(g.title == _GROUP_TITLE for g in parser._action_groups)


@pytest.mark.parametrize("registration", ["platform", "plugin"])
def test_gemma4_ec_metadata_builds_image_placeholders(monkeypatch, registration):
    import torch
    from transformers import Gemma4Config
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
    from vllm.multimodal.inputs import MultiModalKwargsItems
    from vllm.v1.sample.ops import topk_topp_sampler

    from vllm_rbln.model_executor.models.optimum.gemma4 import (
        RBLNOptimumGemma4ForConditionalGeneration,
    )
    from vllm_rbln.platform import RblnPlatform

    monkeypatch.setitem(
        ModelRegistry.models,
        "Gemma4ForConditionalGeneration",
        ModelRegistry.models["Gemma4ForConditionalGeneration"],
    )
    ModelRegistry.register_model(
        "Gemma4ForConditionalGeneration", Gemma4ForConditionalGeneration
    )
    monkeypatch.setattr(
        topk_topp_sampler, "apply_top_k_top_p", topk_topp_sampler.apply_top_k_top_p
    )
    if registration == "platform":
        RblnPlatform.pre_register_and_update()
    else:
        import vllm_rbln

        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", "optimum")
        monkeypatch.setattr(RblnPlatform, "_use_v1_model_runner", Mock())
        monkeypatch.setattr(RblnPlatform, "_capture_model_impl", Mock())
        vllm_rbln.register_ops()
    model_cls, _ = ModelRegistry.resolve_model_cls(
        "Gemma4ForConditionalGeneration", SimpleNamespace(model_impl="optimum")
    )
    assert model_cls is RBLNOptimumGemma4ForConditionalGeneration
    assert model_cls.get_placeholder_str("image", 1) == "<image_soft_token>"
    assert model_cls.get_placeholder_str("image_embeds", 1) == "<image_soft_token>"
    hf_processor = SimpleNamespace(image_token_id=2, image_token="<|image|>")
    ctx = SimpleNamespace(
        tokenizer=hf_processor,
        model_config=SimpleNamespace(
            multimodal_config=SimpleNamespace(allow_missing_mm_embeddings=True)
        ),
        get_hf_config=lambda *a: Gemma4Config(
            audio_config=None, boi_token_id=3, eoi_token_id=4
        ),
        get_hf_processor=lambda *a, **kw: hf_processor,
        call_hf_processor=Mock(
            side_effect=AssertionError("Unexpected image processing")
        ),
    )
    processor = model_cls._processor_factory.build_processor(ctx)
    items = processor.data_parser.parse_mm_data(
        {"image": {"image_num_tokens": torch.tensor([[70], [63]])}}
    )
    processed = processor._apply_hf_processor_main(items, {})
    kwargs = MultiModalKwargsItems.from_hf_inputs(
        processed, processor._get_mm_fields_config(processed, {})
    )
    update = processor._get_prompt_updates(items, {}, kwargs)[0]

    assert update.resolve(0).content.full == [3] + [2] * 70 + [4]
    assert update.resolve(1).content.full == [3] + [2] * 63 + [4]
    ctx.call_hf_processor.assert_not_called()


def test_defaults_when_nothing_is_passed(parser):
    args = parser.parse_args([])
    assert _resolve(OptimumRBLNConfig, args.additional_config) == OptimumRBLNConfig()


@pytest.mark.parametrize(
    "model", ["Qwen/Qwen2-VL-7B-Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"]
)
def test_multimodal_normalization_stays_in_the_processor(model, monkeypatch):
    # Building the config asks the NPU for its family, and this lane has none.
    from vllm_rbln import platform

    monkeypatch.setattr(platform.rebel, "get_npu_name", lambda *a, **kw: "RBLN-CA25")
    config = AsyncEngineArgs(
        model=model, model_impl="optimum", max_model_len=4096, block_size=4096
    ).create_engine_config()

    mm_config = config.model_config.multimodal_config
    assert mm_config.mm_device_do_normalize is False
    processor_kwargs = mm_config.merge_mm_processor_kwargs({})
    assert processor_kwargs.get("do_normalize") is not False
    assert processor_kwargs.get("do_rescale") is not False


def test_an_optimum_field_reaches_the_config(parser):
    args = parser.parse_args(["--rbln-sub-block-size", "256"])
    config = _resolve(OptimumRBLNConfig, args.additional_config)
    assert config.sub_block_size == 256


def test_the_overrides_arrive_as_a_mapping(parser):
    """The only dict-valued flag, so it is the one that needs the JSON path."""
    args = parser.parse_args(["--rbln-optimum-overrides", '{"device": [0, 1]}'])
    config = _resolve(OptimumRBLNConfig, args.additional_config)
    assert config.optimum_overrides == {"device": [0, 1]}


def test_a_field_of_the_other_path_is_rejected():
    with pytest.raises(ValueError, match="are not fields"):
        _resolve(OptimumRBLNConfig, {"use_w8a8": True})


def test_a_shared_field_is_taken(parser):
    args = parser.parse_args(["--rbln-num-devices-per-local-rank", "4"])
    assert _resolve(OptimumRBLNConfig, args.additional_config) == OptimumRBLNConfig(
        num_devices_per_local_rank=4
    )


def test_a_no_flag_field_has_no_flag(parser):
    group = next(g for g in parser._action_groups if g.title == _GROUP_TITLE)
    flags = {a.dest for a in group._group_actions}
    assert "rbln_attn_block_size" not in flags


@pytest.fixture
def capture_engine_config(monkeypatch, tmp_path):
    from transformers import LlamaConfig

    from vllm_rbln import platform

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    monkeypatch.setattr(EngineArgs, "create_engine_config", lambda self: "created")
    monkeypatch.setattr(EngineArgs, "_rbln_model_impl_patched", False, raising=False)
    monkeypatch.setattr(platform.logger, "warning_once", Mock())
    platform.RblnPlatform._capture_model_impl()
    return EngineArgs.create_engine_config, platform.logger.warning_once, str(tmp_path)


@pytest.mark.parametrize("separate_config", [False, True])
@pytest.mark.parametrize("overrides", [None, "dict", "callable"])
def test_legacy_budget_reads_hf_config_without_building_model_config(
    capture_engine_config, monkeypatch, separate_config, overrides
):
    create_config, warning, model = capture_engine_config
    kwargs = {}
    if separate_config:
        kwargs["hf_config_path"] = model
        model = "unused-model"
    if overrides == "dict":
        kwargs["hf_overrides"] = {"architectures": ["WhisperForConditionalGeneration"]}
    elif overrides == "callable":

        def override(config):
            config.architectures = ["BertModel"]
            return config

        kwargs["hf_overrides"] = override
    args = EngineArgs(
        model=model, model_impl="optimum", max_num_batched_tokens=128, **kwargs
    )
    monkeypatch.setattr(
        args,
        "create_model_config",
        Mock(
            side_effect=AssertionError("ModelConfig must be built after registration")
        ),
    )

    assert create_config(args) == "created"
    assert args.max_num_batched_tokens is None
    if overrides is None:
        assert args.additional_config.prefill_chunk_size == [128]
    else:
        assert args.additional_config == {}
    warning.assert_called_once()


@pytest.mark.parametrize("built", [False, True])
@pytest.mark.parametrize(
    ("budget", "chunk", "error"),
    [
        (128, 256, "Conflicting prefill chunk size"),
        (0, None, "greater than 0"),
        (-1, None, "greater than 0"),
        (128.5, None, "int_from_float"),
        (float("nan"), None, "finite_number"),
        (float("inf"), None, "finite_number"),
    ],
)
def test_invalid_legacy_budget_is_rejected(
    capture_engine_config, built, budget, chunk, error
):
    create_config, _, model = capture_engine_config
    config = {"prefill_chunk_size": chunk}
    if built:
        config = OptimumRBLNConfig(**config)
    args = EngineArgs(
        model=model,
        model_impl="optimum",
        additional_config=config,
        max_num_batched_tokens=budget,
    )
    with pytest.raises(ValueError, match=error):
        create_config(args)


@pytest.mark.parametrize("arch", ["WhisperForConditionalGeneration", "BertModel"])
def test_legacy_budget_is_ignored_without_chunked_prefill(capture_engine_config, arch):
    create_config, warning, model = capture_engine_config
    args = EngineArgs(
        model=model,
        model_impl="optimum",
        additional_config=None,
        max_num_batched_tokens=128,
        hf_overrides={"architectures": [arch]},
    )
    assert create_config(args) == "created"
    assert args.additional_config is None
    assert args.max_num_batched_tokens is None
    warning.assert_called_once()


@pytest.mark.parametrize("config", [None, {}, OptimumRBLNConfig()])
def test_unset_budget_is_left_to_vllm_defaults(capture_engine_config, config):
    create_config, warning, _ = capture_engine_config
    args = SimpleNamespace(
        model_impl="optimum", additional_config=config, max_num_batched_tokens=None
    )
    assert create_config(args) == "created"
    warning.assert_not_called()
    assert args.max_num_batched_tokens is None
    assert args.additional_config is config
    if isinstance(config, dict):
        assert config == {}


def test_prefill_chunk_size_flag(parser):
    args = parser.parse_args(["--rbln-prefill-chunk-size", "256"])
    assert args.additional_config["prefill_chunk_size"] == [256]
    assert _resolve(OptimumRBLNConfig, args.additional_config).prefill_chunk_size == [
        256
    ]


@pytest.mark.parametrize("reverse_classes", [False, True])
def test_prefill_chunk_cli_type_is_independent_of_class_order(
    monkeypatch, reverse_classes
):
    from vllm_rbln import config

    if reverse_classes:
        monkeypatch.setattr(config, "_CONFIG_CLASSES", config._CONFIG_CLASSES[::-1])
    parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--rbln-prefill-chunk-size", "256", "512"])
    assert args.additional_config["prefill_chunk_size"] == [256, 512]
    with pytest.raises(ValueError, match="exactly one prefill_chunk_size"):
        _resolve(OptimumRBLNConfig, args.additional_config)


@pytest.mark.parametrize("size", [256, [256]])
def test_prefill_chunk_size_accepts_one_length(size):
    config = _resolve(OptimumRBLNConfig, {"prefill_chunk_size": size})
    assert config.prefill_chunk_size == [256]
    assert config.single_prefill_chunk_size == 256


@pytest.mark.parametrize("sizes", [[], [256, 512]])
def test_prefill_chunk_size_rejects_multiple_or_missing_lengths(sizes):
    with pytest.raises(ValueError, match="exactly one prefill_chunk_size"):
        _resolve(OptimumRBLNConfig, {"prefill_chunk_size": sizes})


@pytest.mark.parametrize("size", [0, -1, [0], [-1]])
def test_invalid_prefill_chunk_size_is_rejected(size):
    with pytest.raises(ValueError, match="greater than 0"):
        _resolve(OptimumRBLNConfig, {"prefill_chunk_size": size})


def test_the_former_overrides_key_is_accepted():
    """TODO(vllm-rbln>=0.14.0): delete with the key."""
    config = _resolve(OptimumRBLNConfig, {"rbln_config": {"device": [0]}})
    assert config.optimum_overrides == {"device": [0]}


@pytest.mark.parametrize("size", [0, -1])
def test_a_sub_block_size_of_zero_or_less_is_rejected(size):
    """The converter divides by the size, so 0 is refused before it gets there.
    Unset is None, not 0."""
    with pytest.raises(ValueError, match="greater_than"):
        _resolve(OptimumRBLNConfig, {"sub_block_size": size})
    assert OptimumRBLNConfig().sub_block_size is None


def test_the_former_prefix_block_size_key_is_accepted():
    """TODO(vllm-rbln>=0.14.0): delete with the key."""
    config = _resolve(OptimumRBLNConfig, {"prefix_block_size": 256})
    assert config.sub_block_size == 256


def test_only_compile_fields_change_the_hash():
    """A field the sync derives cannot key the artifact it was derived from."""
    base = OptimumRBLNConfig().compute_hash()
    assert OptimumRBLNConfig(attn_block_size=64).compute_hash() == base
    assert OptimumRBLNConfig(artifact_path="/tmp/x").compute_hash() == base
    assert OptimumRBLNConfig(precompiled=True).compute_hash() == base
    assert OptimumRBLNConfig(num_blocks_synced=True).compute_hash() == base
    assert OptimumRBLNConfig(use_custom_sampler=False).compute_hash() == base
    assert OptimumRBLNConfig(prefill_chunk_size=512).compute_hash() != base
    assert OptimumRBLNConfig(prefill_chunk_size=512).compute_hash() == (
        OptimumRBLNConfig(prefill_chunk_size=[512]).compute_hash()
    )
    assert OptimumRBLNConfig(sub_block_size=256).compute_hash() != base


def test_coexists_with_additional_config(parser):
    """`add_rbln_cli_args` installs the merging action, and it now runs here too."""
    args = parser.parse_args(
        [
            "--rbln-sub-block-size",
            "256",
            "--additional-config.num_devices_per_local_rank",
            "4",
        ]
    )
    assert args.additional_config == {
        "sub_block_size": 256,
        "num_devices_per_local_rank": 4,
    }
