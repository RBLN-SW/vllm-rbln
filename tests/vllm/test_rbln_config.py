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

"""`--rbln-*` CLI flags -> `additional_config` -> `RBLNConfig`."""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.utils.argparse_utils import FlexibleArgumentParser

import vllm_rbln.envs as envs
from vllm_rbln.config import (
    _GROUP_TITLE,
    OptimumRBLNConfig,
    RBLNConfig,
    _env_source,
    build_optimum_rbln_config,
    build_rbln_config,
    resolve_model_impl,
)
from vllm_rbln.envs import RESOLVED_MODEL_IMPL_ENV
from vllm_rbln.utils.optimum.path import RBLN_CONFIG_FILE


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """conftest pins VLLM_RBLN_NUM_HIDDEN_LAYERS; start from the defaults."""
    for f in dataclasses.fields(RBLNConfig):
        _, probes = _env_source(f.name)
        for name in probes:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def parser() -> FlexibleArgumentParser:
    # add_cli_args() ends in current_platform.pre_register_and_update(parser),
    # which is where the RBLN group is registered.
    return AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())


def resolve(parser, argv: list[str]) -> RBLNConfig:
    args = parser.parse_args(argv)
    engine_args = AsyncEngineArgs.from_cli_args(args)
    return build_rbln_config(engine_args.additional_config)


def test_group_is_registered(parser):
    assert any(g.title == _GROUP_TITLE for g in parser._action_groups)


def test_every_field_gets_a_flag(parser):
    # The group is built before the model path is known, so it carries both
    # classes' fields. A field on the shared base is registered once, and a
    # field the code fills in gets no flag at all.
    group = next(g for g in parser._action_groups if g.title == _GROUP_TITLE)
    flags = {a.dest for a in group._group_actions}
    assert flags == {
        f"rbln_{f.name}"
        for cls in (RBLNConfig, OptimumRBLNConfig)
        for f in dataclasses.fields(cls)
        if not f.metadata.get("no_flag")
    }


@pytest.mark.parametrize(
    "entry", [{"optimum_overrides": {}}, {"num_devices_per_local_rank": 2}]
)
def test_a_field_of_the_other_path_is_rejected(entry):
    """Both paths' flags are registered, so the class is what narrows them."""
    with pytest.raises(ValueError, match="are not fields"):
        build_rbln_config(entry)


def test_defaults_when_nothing_is_passed(parser):
    assert resolve(parser, []) == RBLNConfig()


@pytest.mark.parametrize(
    "argv, enabled",
    [
        ([], False),
        (["--rbln-use-fused-sampling"], True),
        (["--additional-config", '{"use_fused_sampling": false}'], False),
    ],
)
def test_fused_sampling_can_be_disabled(parser, argv, enabled):
    assert resolve(parser, argv).use_fused_sampling is enabled


def test_flags_reach_the_config(parser):
    config = resolve(
        parser,
        [
            "--no-rbln-use-custom-sampler",
            "--rbln-decode-batch-bucket-strategy",
            "manual",
            "--rbln-decode-batch-bucket-manual-buckets",
            "1",
            "4",
            "16",
        ],
    )
    assert config.use_custom_sampler is False
    assert config.decode_batch_bucket_strategy == "manual"
    assert config.decode_batch_bucket_manual_buckets == [1, 4, 16]


def test_encoder_token_budgets_accept_flags(parser):
    config = resolve(parser, ["--rbln-encoder-token-budgets", "256", "576", "3072"])
    assert config.encoder_token_budgets == [256, 576, 3072]


@pytest.mark.parametrize("budgets", [[], [256, 576, 3072]])
def test_encoder_token_budgets_accept_additional_config(budgets):
    config = build_rbln_config({"encoder_token_budgets": budgets})
    assert config.encoder_token_budgets == budgets


def test_coexists_with_additional_config(parser):
    """The dotted form is appended at the end of argv, so it must merge."""
    args = parser.parse_args(
        [
            "--rbln-use-custom-kernel",
            "--additional-config.decode_batch_bucket_limit",
            "2",
        ]
    )
    assert args.additional_config == {
        "use_custom_kernel": True,
        "decode_batch_bucket_limit": 2,
    }
    config = build_rbln_config(args.additional_config)
    assert (config.use_custom_kernel, config.decode_batch_bucket_limit) == (True, 2)


def test_json_form_is_equivalent(parser):
    """`LLM(additional_config=...)` goes through the same code."""
    config = resolve(parser, ['--additional-config={"use_custom_kernel": true}'])
    assert config.use_custom_kernel is True


def test_an_instance_passes_through(parser):
    given = RBLNConfig(use_custom_kernel=True)
    assert build_rbln_config(given) is given


def test_env_is_still_honored(parser, monkeypatch):
    monkeypatch.setenv("VLLM_RBLN_SPECIALIZE_MOE_DECODE", "0")
    assert resolve(parser, []).specialize_moe_decode is False


def test_unprefixed_custom_kernel_env_is_honored(parser, monkeypatch):
    monkeypatch.setenv("RBLN_USE_CUSTOM_KERNEL", "1")
    assert resolve(parser, []).use_custom_kernel is True


def test_dynamic_kv_cache_is_tri_state(parser):
    assert resolve(parser, []).use_dynamic_kv_cache is None
    assert resolve(parser, ["--rbln-use-dynamic-kv-cache"]).use_dynamic_kv_cache is True
    assert (
        resolve(parser, ["--no-rbln-use-dynamic-kv-cache"]).use_dynamic_kv_cache
        is False
    )


def test_cli_wins_over_env(parser, monkeypatch):
    monkeypatch.setenv("VLLM_RBLN_SPECIALIZE_MOE_DECODE", "0")
    config = resolve(parser, ["--rbln-specialize-moe-decode"])
    assert config.specialize_moe_decode is True


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="are not fields"):
        build_rbln_config({"use_custom_samplerr": False})


@pytest.mark.parametrize("raw", ["1", "0", ""])
def test_removed_batch_attention_env_warns_and_is_ignored(monkeypatch, raw):
    monkeypatch.setenv("VLLM_RBLN_BATCH_ATTN_OPT", raw)
    with patch("vllm_rbln.config.logger.warning_once") as warning:
        assert build_rbln_config() == RBLNConfig()
    warning.assert_called_once()
    assert "VLLM_RBLN_BATCH_ATTN_OPT" in warning.call_args.args[0]
    assert "has been removed and is ignored" in warning.call_args.args[0]


@pytest.mark.parametrize("value", [True, False])
def test_removed_batch_attention_key_warns_before_rejection(value):
    with (
        patch("vllm_rbln.config.logger.warning_once") as warning,
        pytest.raises(ValueError, match="use_batch_attn_opt.*are not fields"),
    ):
        build_rbln_config({"use_batch_attn_opt": value})
    warning.assert_called_once()
    assert (
        "additional_config.use_batch_attn_opt has been removed"
        in warning.call_args.args[0]
    )


def test_absent_batch_attention_settings_do_not_warn(monkeypatch):
    monkeypatch.delenv("VLLM_RBLN_BATCH_ATTN_OPT", raising=False)
    with patch("vllm_rbln.config.logger.warning_once") as warning:
        build_rbln_config()
    warning.assert_not_called()


def test_a_config_of_the_other_path_is_rejected():
    """Two ways to hand a resolution the wrong class, and one message for both.

    A caller can hand either builder the other path's class, and the message
    has to read the same way round for both: what it was handed, then what is
    being resolved.
    """
    with pytest.raises(ValueError, match="belongs to one model path") as said:
        build_optimum_rbln_config(RBLNConfig())
    assert "is an RBLNConfig" in str(said.value)
    assert "OptimumRBLNConfig path is the one being resolved" in str(said.value)

    with pytest.raises(ValueError, match="belongs to one model path") as said:
        build_rbln_config(OptimumRBLNConfig())
    assert "is an OptimumRBLNConfig" in str(said.value)
    assert "RBLNConfig path is the one being resolved" in str(said.value)


def test_upstream_key_is_rejected():
    """`--gdn-prefill-backend` is written into additional_config by arg_utils."""
    with pytest.raises(ValueError, match="gdn_prefill_backend"):
        build_rbln_config({"gdn_prefill_backend": "auto"})


def test_manual_strategy_needs_buckets():
    with pytest.raises(ValueError, match="needs at least one entry"):
        RBLNConfig(decode_batch_bucket_strategy="manual")


@pytest.mark.parametrize(("value", "sizes"), [(512, [512]), ([512, 256], [256, 512])])
def test_prefill_chunk_sizes_are_a_sorted_list(value, sizes):
    config = RBLNConfig(prefill_chunk_size=value)
    assert (config.prefill_chunk_size, config.max_prefill_chunk_size) == (
        sizes,
        sizes[-1],
    )


@pytest.mark.parametrize(
    ("sizes", "error"),
    [
        ([], "must not be empty"),
        ([0, 64], "must all be > 0"),
        ([64, 64], "unique"),
    ],
)
def test_prefill_chunk_sizes_are_positive_and_unique(sizes, error):
    with pytest.raises(ValueError, match=error):
        RBLNConfig(prefill_chunk_size=sizes)


@pytest.mark.parametrize(
    ("budgets", "error"),
    [
        ([0, 576], "must all be > 0"),
        ([-1, 576], "must all be > 0"),
        ([576, 576], "unique"),
    ],
)
def test_encoder_token_budgets_are_positive_and_unique(budgets, error):
    with pytest.raises(ValueError, match=error):
        RBLNConfig(encoder_token_budgets=budgets)


@pytest.mark.parametrize("size", [0, -1])
def test_a_sub_block_size_of_zero_or_less_is_rejected(size):
    """`sub_block_size_in_use()` takes a size or None, so the field refuses
    the values that would mean neither. Unset is None, not 0."""
    with pytest.raises(ValueError, match="greater_than"):
        build_rbln_config({"sub_block_size": size})
    assert RBLNConfig().sub_block_size is None


def test_get_rbln_config_needs_the_current_config_context():
    """It reads the config the model is being built under, so there has to be one."""
    from vllm_rbln.config import get_rbln_config

    with pytest.raises(AssertionError, match="Current vLLM config is not set"):
        get_rbln_config()


@pytest.mark.parametrize("other", [{}, OptimumRBLNConfig()], ids=["unbuilt", "optimum"])
def test_get_rbln_config_rejects_a_config_that_is_not_ours(other):
    """The two classes share a base, so `isinstance` has to reject the sibling."""
    from vllm.config import set_current_vllm_config

    from vllm_rbln.config import get_rbln_config

    with (
        set_current_vllm_config(SimpleNamespace(additional_config=other)),
        pytest.raises(RuntimeError, match="not an RBLNConfig"),
    ):
        get_rbln_config()


def test_json_values_are_coerced():
    """`additional_config` arrives as JSON, so the types need converting."""
    assert build_rbln_config({"use_custom_kernel": "false"}).use_custom_kernel is False
    assert (
        build_rbln_config({"decode_batch_bucket_limit": "8"}).decode_batch_bucket_limit
        == 8
    )


def test_invalid_value_is_rejected():
    with pytest.raises(ValueError):
        build_rbln_config({"decode_batch_bucket_strategy": "garbage"})
    with pytest.raises(ValueError):
        build_rbln_config({"use_custom_kernel": "junk"})


def test_no_field_is_read_from_the_environment():
    """A field is the source, so nothing may read its variable instead.

    `envs.py` resolves the variable into the field; a reader that goes around
    that would ignore `--rbln-*` and `additional_config`. The options that stay
    in `envs.py` are not fields, so they are exempt by construction.

    Both paths resolve their own class now, so neither is excluded. The probe
    comes from `_env_source`, not from the field name, because a renamed field
    reads a variable that no longer matches it.
    """
    import vllm_rbln

    root = pathlib.Path(vllm_rbln.__file__).parent
    sources = "\n".join(
        path.read_text()
        for path in root.rglob("*.py")
        if path.relative_to(root).as_posix() not in ("envs.py", "config.py")
    )
    assert not [
        f.name
        for cls in (RBLNConfig, OptimumRBLNConfig)
        for f in dataclasses.fields(cls)
        if f"envs.{_env_source(f.name)[0]}" in sources
    ]


def test_the_model_path_keys_the_compile_cache():
    """A different model implementation is a different artifact.

    The path is not a field any more, so what keeps the two apart in the
    mega-cache bundle key is that each path hashes a class of its own. Handing a
    run the other path's artifact is what this prevents.
    """
    assert RBLNConfig().compute_hash() != OptimumRBLNConfig().compute_hash()
    optimum = OptimumRBLNConfig().compute_hash()
    assert OptimumRBLNConfig(use_fused_sampling=True).compute_hash() == optimum


def test_only_compile_fields_change_the_hash():
    """`mega_cache` uses this for its bundle key, via VllmConfig.

    A str and a list among the values, since they have to survive
    normalize_value() to reach the key at all.
    """
    base = RBLNConfig().compute_hash()
    assert RBLNConfig(use_custom_sampler=False).compute_hash() == base
    assert RBLNConfig(use_fused_sampling=False).compute_hash() == base
    assert RBLNConfig(enable_sub_block_cache=False).compute_hash() == base
    assert RBLNConfig(sub_block_size=64).compute_hash() == base
    # mega_cache keys on the buckets the model resolves from this one.
    encoder_budgets = RBLNConfig(encoder_token_budgets=[256, 576])
    assert encoder_budgets.compute_hash() == base
    assert RBLNConfig(use_custom_kernel=True).compute_hash() != base
    assert RBLNConfig(compile_dtype="float16").compute_hash() != base
    assert RBLNConfig(decode_batch_bucket_strategy="linear").compute_hash() != base
    buckets = RBLNConfig(decode_batch_bucket_manual_buckets=[1, 2, 4])
    assert buckets.compute_hash() != base
    # Unset and True resolve to the same graph; False compiles a static one.
    assert RBLNConfig(use_dynamic_kv_cache=True).compute_hash() == base
    assert RBLNConfig(use_dynamic_kv_cache=False).compute_hash() != base


# Resolving the vllm path reads the host's device now that RBLN-CA* refuses it,
# so the chip is named here rather than inherited from whatever card ran this.
@pytest.mark.usefixtures("cr13")
class TestResolveModelImpl:
    """The model path has to be readable before the config class is known.

    Which path runs picks the class, so `resolve_model_impl` reads upstream's
    `--model-impl` and the environment instead of building anything.
    """

    def test_a_built_config_states_its_own_path(self):
        """Each class defaults to the path it belongs to.

        `LLM(additional_config=RBLNConfig(...))` is a documented way in, and a
        native config that answered "optimum" here would be resolved as one and
        rejected for not being an OptimumRBLNConfig.
        """
        assert resolve_model_impl(RBLNConfig()) == "vllm"
        assert resolve_model_impl(OptimumRBLNConfig()) == "optimum"

    def test_a_disagreeing_deprecated_variable_is_rejected(self, monkeypatch):
        """Two inputs naming the path differently is a mistake, not a ladder.

        Every other field takes the additional_config value over the
        environment. This one cannot: the plugin entry points have acted on the
        variable before anything reads the flag.
        """
        # TODO(vllm-rbln>=0.14.0): delete with VLLM_RBLN_USE_VLLM_MODEL itself.
        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "1")
        with pytest.raises(ValueError, match="VLLM_RBLN_USE_VLLM_MODEL"):
            resolve_model_impl(model_impl="optimum")
        with pytest.raises(ValueError, match="VLLM_RBLN_USE_VLLM_MODEL"):
            resolve_model_impl(OptimumRBLNConfig())

        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "0")
        with pytest.raises(ValueError, match="VLLM_RBLN_USE_VLLM_MODEL"):
            resolve_model_impl(model_impl="vllm")

    def test_an_agreeing_deprecated_variable_is_not_a_conflict(self, monkeypatch):
        # TODO(vllm-rbln>=0.14.0): delete with VLLM_RBLN_USE_VLLM_MODEL itself.
        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "1")
        assert resolve_model_impl(model_impl="vllm") == "vllm"
        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "0")
        assert resolve_model_impl(model_impl="optimum") == "optimum"

    def test_the_deprecated_variable_still_selects_the_path(self, monkeypatch):
        # TODO(vllm-rbln>=0.14.0): delete with VLLM_RBLN_USE_VLLM_MODEL itself.
        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", None)
        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "1")
        assert resolve_model_impl() == "vllm"

    def test_the_inherited_path_wins_over_the_deprecated_variable(self, monkeypatch):
        # A spawned process is handed the resolved path; what the shell exported
        # has already been folded into it.
        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "1")
        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", "optimum")
        assert resolve_model_impl() == "optimum"

    def test_the_flag_wins_over_the_inherited_path(self, monkeypatch):
        """A worker is handed the path, but an explicit flag still decides.

        Nothing relies on this today; it keeps the ladder total, so a reader
        does not have to guess which of the two wins.
        """
        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", "optimum")
        assert resolve_model_impl(model_impl="vllm") == "vllm"

    @pytest.mark.parametrize(
        ("given", "resolved"),
        [("vllm", "vllm"), ("optimum", "optimum"), ("transformers", "optimum")],
    )
    def test_upstream_spellings_name_a_path(self, given, resolved):
        """`--model-impl` is the flag now, so its vocabulary is what arrives.

        `transformers` is the optimum path's name there: the models it runs come
        from optimum-rbln, which is a transformers implementation, and upstream's
        own Transformers backend does not run on RBLN.
        """
        assert resolve_model_impl(model_impl=given) == resolved

    def test_auto_leaves_the_path_to_the_ladder(self, monkeypatch):
        """Every EngineArgs carries `auto`, typed or not.

        Read as a path it would overrule what a parent handed down, so it is no
        answer at all and the process that was handed one keeps it.
        """
        monkeypatch.delenv("VLLM_RBLN_USE_VLLM_MODEL", raising=False)
        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", "vllm")
        assert resolve_model_impl(model_impl="auto") == "vllm"

    def test_a_flag_that_disagrees_with_the_config_class_is_rejected(self):
        """The class holds one path's options and the flag names a path.

        Letting either win silently drops the other: the class would ignore what
        the caller typed, and the flag would hand the resolution a config it
        cannot read.
        """
        with pytest.raises(ValueError, match="--model-impl names the optimum"):
            resolve_model_impl(RBLNConfig(), model_impl="optimum")
        with pytest.raises(ValueError, match="--model-impl names the vllm"):
            resolve_model_impl(OptimumRBLNConfig(), model_impl="vllm")

        # The same pair agreeing is how a built config is normally passed.
        assert resolve_model_impl(RBLNConfig(), model_impl="vllm") == "vllm"
        assert resolve_model_impl(OptimumRBLNConfig(), model_impl="auto") == "optimum"

    @pytest.mark.parametrize(
        ("device_name", "model_impl", "refused"),
        [
            ("RBLN-CA25", "vllm", True),
            (" rbln-ca02 ", "vllm", True),
            ("RBLN-CA25", "optimum", False),
            ("RBLN-CR03", "vllm", False),
        ],
    )
    def test_a_disabled_path_is_rejected(
        self, monkeypatch, device_name, model_impl, refused
    ):
        """The vllm path is disabled on RBLN-CA*, and this is where paths are named.

        Refusing at resolution puts the failure on the flag the caller typed,
        before anything is built from it.
        """
        from vllm_rbln import platform

        monkeypatch.setattr(
            platform.rebel, "get_npu_name", lambda *a, **kw: device_name
        )
        if refused:
            with pytest.raises(ValueError, match=device_name.strip()):
                resolve_model_impl(model_impl=model_impl)
        else:
            assert resolve_model_impl(model_impl=model_impl) == model_impl

    @pytest.mark.parametrize(
        ("kwargs", "remedy"),
        [
            (
                {"model_impl": "vllm"},
                "--model-impl vllm selected it. Use --model-impl optimum.",
            ),
            (
                {"additional_config": RBLNConfig()},
                "an RBLNConfig additional_config selected it. Pass an "
                "OptimumRBLNConfig instead.",
            ),
        ],
    )
    def test_the_refusal_names_what_selected_the_path(
        self, monkeypatch, kwargs, remedy
    ):
        """Three inputs can name this path and each is undone somewhere else.

        A caller sent to --model-impl optimum by name lands on the refusal above
        this one whenever a config class chose the path.
        """
        from vllm_rbln import platform

        monkeypatch.setattr(
            platform.rebel, "get_npu_name", lambda *a, **kw: "RBLN-CA25"
        )
        with pytest.raises(ValueError, match=re.escape(remedy)):
            resolve_model_impl(**kwargs)

    def test_the_refusal_names_the_deprecated_variable(self, monkeypatch):
        # TODO(vllm-rbln>=0.14.0): delete with VLLM_RBLN_USE_VLLM_MODEL itself.
        from vllm_rbln import platform

        monkeypatch.setattr(
            platform.rebel, "get_npu_name", lambda *a, **kw: "RBLN-CA25"
        )
        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", None)
        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "1")
        with pytest.raises(
            ValueError,
            match="VLLM_RBLN_USE_VLLM_MODEL selected it. Unset "
            "VLLM_RBLN_USE_VLLM_MODEL.",
        ):
            resolve_model_impl()

    def test_a_host_that_cannot_name_its_npu_keeps_every_path(self, monkeypatch):
        """A compile-only worker names its target later, so nothing is refused."""
        from vllm_rbln import platform

        monkeypatch.setattr(platform.rebel, "get_npu_name", lambda *a, **kw: None)
        monkeypatch.delenv("RBLN_FORCE_NPU_NAME", raising=False)
        monkeypatch.delenv("RBLN_TARGET_SOC", raising=False)
        assert resolve_model_impl(model_impl="vllm") == "vllm"

    @pytest.mark.parametrize("value", ["terratorch", "vLLM", "", True])
    def test_an_unsupported_implementation_is_rejected(self, value):
        # `terratorch` is upstream's fourth value and has no RBLN
        # implementation. None is not here: it is the argument's own absence.
        with pytest.raises(ValueError, match="unsupported model implementation"):
            resolve_model_impl(model_impl=value)


def _model_dir(tmp_path: pathlib.Path, **config) -> str:
    """A model directory a config read resolves without touching the hub."""
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def _engine_args(model: str, **fields) -> SimpleNamespace:
    """The `EngineArgs` fields the resolution reads, and nothing else."""
    return SimpleNamespace(
        **{
            "model": model,
            "hf_config_path": None,
            "hf_overrides": {},
            "trust_remote_code": False,
            "revision": None,
            "code_revision": None,
            "config_format": "auto",
            "hf_token": None,
            **fields,
        }
    )


# Names the chip for the same reason `TestResolveModelImpl` does: half of these
# resolve the vllm path, which RBLN-CA* refuses.
@pytest.mark.usefixtures("cr13")
class TestAutoReadsTheModel:
    """The bottom rung: `auto`, with nothing handed down, reads the model.

    optimum-rbln implements a fixed set of architectures, and a model outside it
    has no optimum path to take, so the vllm one runs it.
    """

    @pytest.fixture(autouse=True)
    def unanswered(self, monkeypatch):
        """Neither a parent nor the deprecated variable answers above it."""
        monkeypatch.delenv("VLLM_RBLN_USE_VLLM_MODEL", raising=False)
        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", None)

    @pytest.mark.parametrize(
        ("model_type", "architecture", "resolved"),
        [
            ("llama", "LlamaForCausalLM", "optimum"),
            ("mixtral", "MixtralForCausalLM", "vllm"),
        ],
    )
    def test_the_architecture_names_the_path(
        self, tmp_path, model_type, architecture, resolved
    ):
        model = _model_dir(
            tmp_path, model_type=model_type, architectures=[architecture]
        )
        assert resolve_model_impl(engine_args=_engine_args(model)) == resolved

    @pytest.mark.parametrize("additional_config", [None, {}])
    def test_an_additional_config_that_names_no_path_reads_the_model(
        self, tmp_path, additional_config
    ):
        """Only the two classes name a path; a dict carries options."""
        model = _model_dir(
            tmp_path, model_type="mixtral", architectures=["MixtralForCausalLM"]
        )
        args = _engine_args(model)

        assert resolve_model_impl(additional_config, engine_args=args) == "vllm"

    def test_hf_overrides_are_read_with_the_model(self, tmp_path):
        """`architectures` is one of the fields an override can rewrite.

        Reading the config without them would name a path for the model on disk
        while `ModelConfig` builds the overridden one a moment later.
        """
        model = _model_dir(
            tmp_path, model_type="llama", architectures=["LlamaForCausalLM"]
        )
        args = _engine_args(
            model, hf_overrides={"architectures": ["MixtralForCausalLM"]}
        )
        assert resolve_model_impl(engine_args=args) == "vllm"

    def test_a_compiled_artifact_is_recognised_without_a_config_read(self, tmp_path):
        """Only the optimum path runs one, and the directory says so on its own.

        No `config.json` here, so a resolution that read the model instead of
        the artifact would fall back to the vllm path.
        """
        (tmp_path / RBLN_CONFIG_FILE).write_text("{}")
        assert resolve_model_impl(engine_args=_engine_args(str(tmp_path))) == "optimum"

    def test_a_model_that_cannot_be_read_takes_the_vllm_path(self, tmp_path, caplog):
        """A config that fails to parse says nothing about which path runs it.

        `ModelConfig` reads the same file next and raises there, so this one
        warns and picks rather than pre-empting an error it cannot phrase.
        """
        (tmp_path / "config.json").write_text("not json")
        with caplog.at_level(logging.WARNING, logger="vllm_rbln.config"):
            assert resolve_model_impl(engine_args=_engine_args(str(tmp_path))) == "vllm"
        assert "could not be read" in caplog.text

    def test_a_refusal_says_why_the_model_was_read_as_vllm(self, tmp_path, monkeypatch):
        """An unreadable config and an unsupported architecture are undone by
        different things, so the two outcomes cannot share one remedy.
        """
        from vllm_rbln import platform

        monkeypatch.setattr(
            platform.rebel, "get_npu_name", lambda *a, **kw: "RBLN-CA25"
        )
        (tmp_path / "config.json").write_text("not json")

        with pytest.raises(ValueError, match="Make the config readable"):
            resolve_model_impl(engine_args=_engine_args(str(tmp_path)))

    def test_a_config_without_architectures_takes_the_vllm_path(
        self, tmp_path, monkeypatch
    ):
        """A remote-code config can leave the field unset rather than empty.

        optimum-rbln is keyed on the architecture, so one it cannot read is one
        it does not implement.
        """
        monkeypatch.setattr(
            "vllm.transformers_utils.config.get_config",
            lambda *a, **kw: SimpleNamespace(architectures=None),
        )
        model = _model_dir(tmp_path, model_type="llama")

        assert resolve_model_impl(engine_args=_engine_args(model)) == "vllm"

    def test_a_named_path_is_taken_without_reading_the_model(self, tmp_path):
        # The model is one optimum-rbln runs, so a resolution that read it would
        # answer differently from what the caller typed.
        model = _model_dir(
            tmp_path, model_type="llama", architectures=["LlamaForCausalLM"]
        )
        args = _engine_args(model)
        assert resolve_model_impl(model_impl="vllm", engine_args=args) == "vllm"
        assert resolve_model_impl(RBLNConfig(), engine_args=args) == "vllm"

    def test_the_deprecated_variable_answers_before_the_model(
        self, tmp_path, monkeypatch
    ):
        """A stated path is never re-read, and this variable states one.

        It says optimum while the model says vllm, so the answer names the rung
        that gave it.
        """
        # TODO(vllm-rbln>=0.14.0): delete with VLLM_RBLN_USE_VLLM_MODEL itself.
        monkeypatch.setenv("VLLM_RBLN_USE_VLLM_MODEL", "0")
        model = _model_dir(
            tmp_path, model_type="mixtral", architectures=["MixtralForCausalLM"]
        )

        assert resolve_model_impl(engine_args=_engine_args(model)) == "optimum"

    def test_a_model_that_needs_the_disabled_path_is_refused(
        self, monkeypatch, tmp_path
    ):
        """RBLN-CA* has no vllm model path, and reading the model cannot route
        around that. The refusal names the architecture, since nothing the
        caller typed chose this path for them.
        """
        from vllm_rbln import platform

        monkeypatch.setattr(
            platform.rebel, "get_npu_name", lambda *a, **kw: "RBLN-CA25"
        )
        model = _model_dir(
            tmp_path, model_type="mixtral", architectures=["MixtralForCausalLM"]
        )

        with pytest.raises(ValueError, match="the model's architecture selected it"):
            resolve_model_impl(engine_args=_engine_args(model))

    def test_an_inherited_path_is_kept_without_reading_the_model(
        self, tmp_path, monkeypatch
    ):
        """Every worker would otherwise read the model its parent already read.

        The unit lane builds well over a hundred configs, and the suites state
        their path for exactly this reason.
        """
        monkeypatch.setattr(envs, "INHERITED_MODEL_IMPL", "vllm")
        model = _model_dir(
            tmp_path, model_type="llama", architectures=["LlamaForCausalLM"]
        )
        assert resolve_model_impl(engine_args=_engine_args(model)) == "vllm"


def test_the_path_has_no_rbln_flag_of_its_own(parser):
    """Upstream's `--model-impl` is the flag, so this field does not add one.

    Registering both would give the same field two spellings that can disagree.
    """
    group = next(g for g in parser._action_groups if g.title == _GROUP_TITLE)
    assert "rbln_model_impl" not in {a.dest for a in group._group_actions}
    assert "model_impl" in {a.dest for a in parser._actions}


def test_model_impl_has_no_variable_of_its_own():
    """The path is a flag now, so it gains no `VLLM_RBLN_MODEL_IMPL`.

    Only the deprecated name keeps working, and only through
    `resolve_model_impl`.
    """
    from vllm_rbln import envs

    assert _env_source("model_impl")[0] not in envs.environment_variables


def test_only_two_modules_decide_the_model_path():
    """AGENTS.md: the selector lives in config.py, two modules branch on it.

    The whole split rests on this. A path branch anywhere else sends the two
    paths down one another's code, and reading the resolved path is what a
    branch starts from, so that is what this looks for.
    """
    import vllm_rbln

    root = pathlib.Path(vllm_rbln.__file__).parent
    allowed = {"__init__.py", "platform/__init__.py", "config.py", "envs.py"}
    readers = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        if path.relative_to(root).as_posix() not in allowed
        and (
            "model_impl_from_env" in (text := path.read_text())
            or "resolve_model_impl" in text
        )
    )
    assert not readers, f"{readers} resolve the model path; see AGENTS.md"


def test_the_deprecated_variable_survives_being_set_before_vllm_is_imported():
    """How every caller that has not migrated still starts: export, then import.

    `vllm_rbln.platform` reads the path while `vllm` is part-way through
    importing itself, so anything on that road that touches `vllm` again -- a
    logger, most easily -- raises out of the half-built module. A subprocess,
    because the failure is in import order and this one is long past it.
    """
    import os
    import subprocess
    import sys

    probe = (
        "import os;"
        "os.environ['VLLM_RBLN_USE_VLLM_MODEL'] = '1';"
        "from vllm import LLM;"
        "from vllm_rbln.config import resolve_model_impl;"
        "print('PATH' + resolve_model_impl())"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_RBLN")}
    env.pop(RESOLVED_MODEL_IMPL_ENV, None)
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env
    )

    assert out.returncode == 0, out.stderr[-2000:]
    assert "PATHvllm" in out.stdout, out.stdout
