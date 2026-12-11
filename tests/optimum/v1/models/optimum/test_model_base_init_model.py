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
"""Test model loading paths and config forwarding to optimum-rbln.

Configs defined in transformers are passed directly as objects. Other configs
are passed as kwargs containing ``num_hidden_layers`` and, when available,
``layer_types``, nested under ``text_config`` for composite models.
NPU-dependent operations are replaced with test doubles.
"""

import types
from copy import deepcopy
from unittest.mock import ANY, Mock

import optimum.rbln
import pytest
import torch
from optimum.rbln import modeling_base as optimum_modeling_base
from optimum.rbln.transformers.models.gpt_oss import modeling_gpt_oss
from optimum.rbln.transformers.utils import rbln_quantization
from safetensors.torch import save_file
from transformers import (
    Gemma4Config,
    GptOssConfig,
    LlamaConfig,
    PretrainedConfig,
    Qwen3VLConfig,
)

from vllm_rbln.config import (
    OptimumRBLNCompileConfig,
    OptimumRBLNConfig,
    OptimumWeightsIdentity,
)
from vllm_rbln.model_executor.models.optimum import model_base
from vllm_rbln.model_executor.models.optimum.gemma4 import (
    RBLNOptimumGemma4ForConditionalGeneration,
)
from vllm_rbln.model_executor.models.optimum.model_base import RBLNOptimumModelBase
from vllm_rbln.model_executor.models.optimum.qwen3_vl import (
    RBLNOptimumQwen3VLForConditionalGeneration,
    RBLNOptimumQwen3VLMoeForConditionalGeneration,
)
from vllm_rbln.utils.optimum.configuration.rbln_config import get_field


class ExternalConfig(PretrainedConfig):
    pass


def _build_model(
    tmp_path,
    hf_config,
    *,
    model_cls,
    precompiled=False,
    hf_snapshot=None,
    weights_identity=None,
    wrapper_cls=RBLNOptimumModelBase,
):
    obj = wrapper_cls.__new__(wrapper_cls)
    obj.model_config = types.SimpleNamespace(
        hf_config=hf_config,
        model="repo",
        max_model_len=4096,
        dtype=torch.float16,
        hf_token=True,
    )
    obj.scheduler_config = types.SimpleNamespace(
        max_num_seqs=1, max_num_batched_tokens=128
    )
    obj.vllm_config = types.SimpleNamespace(
        # What `check_and_update` leaves on the config, which is what
        # `init_model` reads its options off.
        additional_config=OptimumRBLNConfig(
            artifact_path=str(tmp_path),
            precompiled=precompiled,
            compile_config=OptimumRBLNCompileConfig(
                model="compile-source",
                dtype=torch.bfloat16,
                model_cls=model_cls,
                hf_config=deepcopy(hf_config if hf_snapshot is None else hf_snapshot),
                npu_name="RBLN-CA25",
                rbln_config={"prefill_chunk_size": 256},
                weights_identity=weights_identity,
            ),
        ),
        model_config=obj.model_config,
        scheduler_config=obj.scheduler_config,
        cache_config=types.SimpleNamespace(gpu_memory_utilization=0.9),
        ec_transfer_config=None,
        is_mm_encoder_only=False,
    )
    return obj


def _init_model_with(monkeypatch, tmp_path, hf_config, **kwargs) -> dict:
    passed = {}

    class FakeRBLNModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            passed["model"] = path
            passed.update(kwargs)
            return types.SimpleNamespace(
                rbln_config=types.SimpleNamespace(),
                save_pretrained=lambda path: passed.update(saved_to=path),
            )

    monkeypatch.setattr(
        model_base.optimum.rbln, "FakeRBLNModel", FakeRBLNModel, raising=False
    )
    monkeypatch.setattr(
        model_base, "get_rbln_model_info", lambda cfg: ("fake", "FakeRBLNModel")
    )
    obj = _build_model(tmp_path, hf_config, model_cls="FakeRBLNModel", **kwargs)
    obj.init_model()
    passed["compile_config"] = obj.vllm_config.additional_config.compile_config
    passed["source_model"] = obj.model_config.model
    return passed


def test_flat_config_passes_layer_count_as_top_level_kwargs(monkeypatch, tmp_path):
    # For a flat non-transformers config, pass layer settings as top-level
    # kwargs rather than passing the config object.
    hf_config = ExternalConfig(
        architectures=["Qwen3ForCausalLM"],
        num_hidden_layers=2,
        layer_types=["full_attention", "full_attention"],
    )
    passed = _init_model_with(monkeypatch, tmp_path, hf_config)

    assert "config" not in passed
    assert passed["num_hidden_layers"] == 2
    assert passed["layer_types"] == ["full_attention", "full_attention"]
    assert "text_config" not in passed


def test_composite_config_nests_layer_count_under_text_config(monkeypatch, tmp_path):
    # For a composite non-transformers config, nest the layer override under
    # text_config rather than passing it as a top-level kwarg.
    text_config = ExternalConfig(num_hidden_layers=2)
    hf_config = ExternalConfig(
        architectures=["Qwen3ASRForConditionalGeneration"],
        text_config=text_config,
    )

    passed = _init_model_with(monkeypatch, tmp_path, hf_config)

    assert "config" not in passed
    assert passed["text_config"] == {"num_hidden_layers": 2}
    assert "num_hidden_layers" not in passed


def test_transformers_config_is_forwarded_as_an_owned_config_object(
    monkeypatch, tmp_path
):
    # gemma4's config carries per-layer state that the kwargs cannot reproduce,
    # and transformers defines the class, so the object itself goes through.
    hf_config = Gemma4Config()
    hf_config.architectures = ["Gemma4ForConditionalGeneration"]

    passed = _init_model_with(monkeypatch, tmp_path, hf_config)

    assert isinstance(passed["config"], Gemma4Config)
    assert passed["config"] is not hf_config
    assert passed["config"].to_dict() == hf_config.to_dict()
    assert "text_config" not in passed
    assert "num_hidden_layers" not in passed


@pytest.mark.parametrize(
    "hf_config",
    [
        pytest.param(LlamaConfig(), id="transformers-flat"),
        pytest.param(Gemma4Config(), id="transformers-composite"),
        pytest.param(ExternalConfig(), id="external-flat"),
        pytest.param(
            ExternalConfig(text_config=PretrainedConfig()), id="external-composite"
        ),
    ],
)
def test_compilation_uses_hf_snapshot_after_original_changes(
    monkeypatch, tmp_path, hf_config
):
    text_config = hf_config.get_text_config()
    text_config.num_hidden_layers = 2
    text_config.layer_types = ["full_attention", "sliding_attention"]
    snapshot = deepcopy(hf_config)
    text_config.num_hidden_layers = 3
    text_config.layer_types.append("full_attention")

    passed = _init_model_with(monkeypatch, tmp_path, hf_config, hf_snapshot=snapshot)
    if "config" in passed:
        compiled_text = passed["config"].get_text_config()
    else:
        compiled_text = passed.get("text_config", passed)
    assert get_field(compiled_text, "num_hidden_layers") == 2
    compiled_layers = get_field(compiled_text, "layer_types")
    assert compiled_layers == ["full_attention", "sliding_attention"]

    compiled_layers.append("full_attention")
    assert passed["compile_config"].hf_config.get_text_config().layer_types == [
        "full_attention",
        "sliding_attention",
    ]


def test_compilation_uses_the_inputs_that_were_hashed(monkeypatch, tmp_path):
    hf_config = ExternalConfig(architectures=["Qwen3ForCausalLM"], num_hidden_layers=2)
    passed = _init_model_with(
        monkeypatch,
        tmp_path,
        hf_config,
        weights_identity=OptimumWeightsIdentity("local", "a" * 64),
    )
    assert passed["model"] == "compile-source"
    assert passed["dtype"] == torch.bfloat16
    assert passed["rbln_config"] == {"prefill_chunk_size": 256}
    assert "revision" not in passed
    assert "token" not in passed

    passed["rbln_config"]["prefill_chunk_size"] = 512
    assert passed["compile_config"].rbln_config["prefill_chunk_size"] == 256


def test_hub_compilation_pins_weight_loading_to_the_hashed_commit(
    monkeypatch, tmp_path
):
    config = LlamaConfig()
    config._commit_hash = "b" * 40
    commit = "a" * 40
    passed = _init_model_with(
        monkeypatch,
        tmp_path,
        config,
        weights_identity=OptimumWeightsIdentity("hub", commit),
    )

    assert passed["model"] == "compile-source"
    assert passed["revision"] == commit
    assert passed["token"] is True
    assert passed["config"]._commit_hash == commit
    assert passed["compile_config"].hf_config._commit_hash == "b" * 40


def test_gpt_oss_loads_weights_from_the_hashed_hub_commit(monkeypatch, tmp_path):
    commit = "a" * 40
    config_commit = "b" * 40
    filename = "model.safetensors"
    pinned_weights = torch.ones(1, 1)
    for revision, weights in (
        (commit, pinned_weights),
        (config_commit, torch.zeros_like(pinned_weights)),
    ):
        snapshot = tmp_path / revision
        snapshot.mkdir()
        save_file({"weight": weights}, snapshot / filename)

    # optimum-rbln fetches the checkpoint's safetensors with one snapshot_download;
    # an unpinned revision resolves to the commit the config came from.
    download = Mock(
        side_effect=lambda repo_id, revision, **kwargs: str(
            tmp_path / (revision or config_commit)
        )
    )
    monkeypatch.setattr(rbln_quantization, "snapshot_download", download)
    monkeypatch.setattr(
        optimum_modeling_base,
        "pull_compiled_model_from_hub",
        Mock(side_effect=FileNotFoundError),
    )
    monkeypatch.setattr(
        optimum_modeling_base, "maybe_load_preprocessors", Mock(return_value=[])
    )

    pytorch_model = torch.nn.Linear(1, 1, bias=False)
    construct = Mock(return_value=pytorch_model)
    monkeypatch.setattr(modeling_gpt_oss.AutoModelForCausalLM, "from_config", construct)
    monkeypatch.setattr(
        modeling_gpt_oss.RBLNGptOssForCausalLM,
        "from_model",
        Mock(
            return_value=types.SimpleNamespace(rbln_config=None, save_pretrained=Mock())
        ),
    )
    obj = _build_model(
        tmp_path,
        GptOssConfig(architectures=["GptOssForCausalLM"], _commit_hash=config_commit),
        model_cls="RBLNGptOssForCausalLM",
        weights_identity=OptimumWeightsIdentity("hub", commit),
    )

    obj.init_model()

    torch.testing.assert_close(pytorch_model.weight, pinned_weights)
    download.assert_called_once()
    assert download.call_args.kwargs["repo_id"] == "compile-source"
    assert download.call_args.kwargs["revision"] == commit
    assert download.call_args.kwargs["token"] is True
    assert construct.call_args.kwargs == {"dtype": torch.bfloat16}


@pytest.mark.parametrize("precompiled", [False, True])
def test_model_loading_preserves_the_sync_decision_and_source_id(
    monkeypatch, tmp_path, precompiled
):
    if not precompiled:
        (tmp_path / "rbln_config.json").write_text("{}")
    hf_config = ExternalConfig(architectures=["Qwen3ForCausalLM"], num_hidden_layers=2)
    passed = _init_model_with(monkeypatch, tmp_path, hf_config, precompiled=precompiled)
    assert passed["source_model"] == "repo"
    assert passed["model"] == (str(tmp_path) if precompiled else "compile-source")
    if not precompiled:
        assert passed["saved_to"] == str(tmp_path)


def test_qwen3_vl_disaggregation_compiles_on_cache_miss_only_for_consumer(
    monkeypatch, tmp_path
):
    model_cls = optimum.rbln.RBLNQwen3VLForConditionalGeneration
    obj = _build_model(
        tmp_path,
        Qwen3VLConfig(architectures=["Qwen3VLForConditionalGeneration"]),
        model_cls=model_cls.__name__,
        wrapper_cls=RBLNOptimumQwen3VLForConditionalGeneration,
    )
    model = Mock()
    load_model = Mock(return_value=model)
    monkeypatch.setattr(model_cls, "from_pretrained", load_model)
    ec_config = types.SimpleNamespace(is_ec_producer=False, is_ec_consumer=True)
    obj.vllm_config.ec_transfer_config = ec_config

    obj.init_model()

    assert obj.model is model
    model.save_pretrained.assert_called_once_with(str(tmp_path))
    ec_config.is_ec_producer = True
    ec_config.is_ec_consumer = False
    obj.vllm_config.is_mm_encoder_only = True
    with pytest.raises(ValueError, match="requires a pre-compiled model"):
        obj.init_model()
    load_model.assert_called_once_with(
        "compile-source",
        rbln_config={"prefill_chunk_size": 256},
        dtype=torch.bfloat16,
        config=ANY,
    )


@pytest.mark.parametrize(
    ("overrides", "encoder_device"),
    [
        ({"device": [0, 1], "visual": {"device": 1}}, 1),
        ({"device": [0, 1]}, [0, 1]),
    ],
    ids=["visual-device", "root-device"],
)
def test_qwen3_vl_disaggregation_loads_only_the_runtime_for_each_role(
    monkeypatch, tmp_path, overrides, encoder_device
):
    architecture = "Qwen3VLForConditionalGeneration"
    wrapper_cls = RBLNOptimumQwen3VLForConditionalGeneration
    model_cls = optimum.rbln.RBLNQwen3VLForConditionalGeneration
    obj = _build_model(
        tmp_path,
        ExternalConfig(architectures=[architecture]),
        model_cls=model_cls.__name__,
        precompiled=True,
        wrapper_cls=wrapper_cls,
    )
    device_overrides = deepcopy(overrides)
    obj.vllm_config.additional_config.optimum_overrides = device_overrides
    path = tmp_path / "visual"
    path.mkdir()
    optimum.rbln.RBLNQwen3VLVisionModelConfig(max_seq_len=256).save(path)
    PretrainedConfig(patch_size=16).save_pretrained(path)
    encoder = Mock()
    load_encoder = Mock(return_value=encoder)
    load_visual_encoder = Mock(wraps=model_cls.load_visual_encoder)
    load_model = Mock()
    monkeypatch.setattr(
        optimum.rbln.RBLNQwen3VLVisionModel, "from_pretrained", load_encoder
    )
    monkeypatch.setattr(model_cls, "load_visual_encoder", load_visual_encoder)
    monkeypatch.setattr(model_cls, "from_pretrained", load_model)
    obj.vllm_config.ec_transfer_config = types.SimpleNamespace(
        is_ec_producer=True, is_ec_consumer=False
    )
    obj.vllm_config.is_mm_encoder_only = True

    wrapper_cls.__init__(obj, obj.vllm_config)

    load_encoder.assert_called_once_with(
        str(tmp_path),
        export=False,
        subfolder="visual",
        config=ANY,
        rbln_config={"device": encoder_device},
    )
    load_visual_encoder.assert_called_once()
    assert load_encoder.call_args.kwargs["config"].patch_size == 16
    load_model.assert_not_called()
    assert obj.model.visual is encoder
    assert obj.kv_block_adapter is None

    obj.vllm_config.ec_transfer_config = types.SimpleNamespace(
        is_ec_producer=False, is_ec_consumer=True
    )
    obj.vllm_config.is_mm_encoder_only = False
    obj.init_model()

    load_model.assert_called_once_with(
        str(tmp_path),
        rbln_config={
            **overrides,
            "visual": {**overrides.get("visual", {}), "create_runtimes": False},
        },
    )
    assert device_overrides == overrides


@pytest.mark.parametrize("producer_only", [True, False], ids=["producer", "consumer"])
def test_disaggregation_rejects_qwen3_vl_moe(tmp_path, producer_only):
    architecture = "Qwen3VLMoeForConditionalGeneration"
    obj = _build_model(
        tmp_path,
        ExternalConfig(architectures=[architecture]),
        model_cls=f"RBLN{architecture}",
        precompiled=True,
        wrapper_cls=RBLNOptimumQwen3VLMoeForConditionalGeneration,
    )
    obj.vllm_config.ec_transfer_config = types.SimpleNamespace(
        is_ec_producer=producer_only, is_ec_consumer=not producer_only
    )
    obj.vllm_config.is_mm_encoder_only = producer_only

    with pytest.raises(ValueError, match="Encoder disaggregation is not supported"):
        obj.init_model()


@pytest.mark.parametrize("producer_only", [True, False], ids=["producer", "consumer"])
def test_gemma4_disaggregation_splits_projector_and_text_runtimes(
    monkeypatch, tmp_path, producer_only
):
    model_cls = optimum.rbln.RBLNGemma4ForConditionalGeneration
    rbln_config_cls = model_cls.get_rbln_config_class()
    rbln_config_cls(
        vision_tower=optimum.rbln.RBLNGemma4VisionModelConfig(),
        language_model=optimum.rbln.RBLNGemma4ForCausalLMConfig(use_inputs_embeds=True),
    ).save(tmp_path)
    wrapper_cls = RBLNOptimumGemma4ForConditionalGeneration
    obj = _build_model(
        tmp_path,
        Gemma4Config(architectures=["Gemma4ForConditionalGeneration"]),
        model_cls=model_cls.__name__,
        precompiled=True,
        wrapper_cls=wrapper_cls,
    )
    obj.vllm_config.ec_transfer_config = types.SimpleNamespace(
        is_ec_producer=producer_only, is_ec_consumer=not producer_only
    )
    obj.vllm_config.is_mm_encoder_only = producer_only
    overrides = {"vision_tower": {"device": 1}, "language_model": {"device": 2}}
    obj.vllm_config.additional_config.optimum_overrides = overrides

    def load_model(path, *, rbln_config):
        return Mock(rbln_config=rbln_config_cls.from_pretrained(path, rbln_config))

    monkeypatch.setattr(model_cls, "from_pretrained", load_model)
    if producer_only:
        wrapper_cls.__init__(obj, obj.vllm_config)
        assert obj.kv_block_adapter is None
    else:
        obj.init_model()

    config = obj.model.rbln_config
    assert config.create_runtimes is producer_only  # embed_vision projector
    assert config.vision_tower.create_runtimes is producer_only
    assert config.language_model.create_runtimes is not producer_only
    assert config.vision_tower.device == 1
    assert config.language_model.device == 2
    assert overrides == {"vision_tower": {"device": 1}, "language_model": {"device": 2}}
