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

# RblnPlatform on the vllm model path only (--model-impl vllm). Written
# against outcomes rather than call paths -- a real config is built so the engine's
# own entry point (VllmConfig.__post_init__ -> check_and_update_config) does the
# work, and the assertions read the resulting config, the raised error, or the
# process env. That survives splitting the optimum and vllm model paths apart.

from __future__ import annotations

import copy
import os
import subprocess
import sys
import textwrap
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from vllm.config import CompilationMode, ECTransferConfig, VllmConfig
from vllm.config.ec_manager_config import EncoderCacheManagerConfig
from vllm.engine.arg_utils import AsyncEngineArgs, EngineArgs
from vllm.usage.usage_lib import UsageContext
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.attention.backends.registry import AttentionBackendEnum

import vllm_rbln.platform as platform
from tests.vllm.vllm_config import local_model_path
from vllm_rbln.config import OptimumRBLNConfig, RBLNConfig
from vllm_rbln.platform import (
    RBLN_DEFAULT_GPU_MEMORY_UTILIZATION,
    RBLN_DEFAULT_MAX_NUM_SEQS,
    RblnPlatform,
)

# Small, non-gated and already needed by the spec-decode tests; a config build
# never touches the device.
_MODEL = "JackFram/llama-68m"
_ENGINE_ARGS = dict(
    max_model_len=2048,
    block_size=1024,
    max_num_batched_tokens=128,
    enable_chunked_prefill=True,
)

# Modules that read the device flag. The DP launcher of vllm-rbln-executor
# imports them before the model path is resolved.
_STANDALONE = "RBLN_CTX_STANDALONE"
# Means "the platform did not touch it". Set rather than deleted so monkeypatch
# has recorded the key and can roll back the platform's direct os.environ write.
_UNTOUCHED = ""


def _build(**engine_kwargs) -> VllmConfig:
    """A real config, so building it *is* running the platform hook.

    Not vllm_config.make_vllm_config: that pins max_num_seqs, which this file
    needs unset to observe the RBLN default.
    """
    return EngineArgs(
        **{"model": local_model_path(_MODEL), **_ENGINE_ARGS, **engine_kwargs}
    ).create_engine_config()


def _build_encoder(**engine_kwargs) -> VllmConfig:
    """An XLM-RoBERTa encoder: bidirectional attention and no KV cache."""
    return _build(
        model=local_model_path("BAAI/bge-m3"),
        runner="pooling",
        max_model_len=512,
        block_size=512,
        **engine_kwargs,
    )


@pytest.fixture(scope="module")
def configured() -> VllmConfig:
    """One plain config on the vllm model path, built once."""
    return _build()


@pytest.fixture
def reconfigure(configured):
    """Copy the built config, mutate it, run the hook again.

    For branches EngineArgs cannot express -- an unsupported dtype, chunked
    prefill off (upstream rejects it first), a LoRA config, more ranks. Re-running
    is safe because every field the hook writes is already at its final value.
    """

    def run(mutate) -> VllmConfig:
        config = copy.deepcopy(configured)
        mutate(config)
        RblnPlatform.check_and_update_config(config)
        return config

    return run


@pytest.fixture(autouse=True)
def isolated_standalone_env(monkeypatch):
    monkeypatch.setenv(_STANDALONE, _UNTOUCHED)


@pytest.fixture
def run_logging_probe(tmp_path):
    def run(probe, bootstrap_logging, color):
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(probe), str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=60,
            env={
                **os.environ,
                "VLLM_CONFIGURE_LOGGING": bootstrap_logging,
                "VLLM_LOGGING_LEVEL": "INFO",
                "VLLM_LOGGING_CONFIG_PATH": "",
                "VLLM_LOGGING_COLOR": color,
                "NO_COLOR": "",
            },
        )
        assert result.returncode == 0, result.stdout + result.stderr

    return run


@pytest.mark.parametrize("bootstrap_logging", ["0", "1"])
@pytest.mark.parametrize("color", ["0", "1"])
def test_logging_initialization_honors_upstream_config(
    run_logging_probe, bootstrap_logging, color
):
    run_logging_probe(
        r"""
        import logging
        import os
        import re
        import sys
        from copy import deepcopy

        from vllm.config.logging import LoggingConfig
        from vllm.logger import configure_logging

        configure_logging(LoggingConfig(configure_logging=True, log_level="ERROR"))
        import vllm_rbln.platform
        import vllm_rbln.logger as rbln_logger

        assert logging.getLogger("vllm_rbln").getEffectiveLevel() == logging.ERROR
        defaults = deepcopy(rbln_logger.DEFAULT_LOGGIN_CONFIG)
        os.environ["VLLM_CONFIGURE_LOGGING"] = "1"
        os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
        rbln_logger._configure_vllm_root_logger()
        assert rbln_logger.DEFAULT_LOGGIN_CONFIG == defaults
        source = sys.modules[LoggingConfig.__module__].__file__
        record = logging.LogRecord(
            "vllm_rbln.logging_test", logging.ERROR, source, 7, "path marker", (), None
        )
        root = logging.getLogger("vllm_rbln")
        rendered = root.handlers[0].formatter.format(record)
        assert "[config/logging.py:7]" in re.sub(r"\x1b\[[0-9;]*m", "", rendered)
        """,
        bootstrap_logging,
        color,
    )


@pytest.mark.parametrize("bootstrap_logging", ["0", "1"])
@pytest.mark.parametrize("color", ["0", "1"])
def test_logging_reconfiguration_preserves_rbln_output(
    run_logging_probe, bootstrap_logging, color
):
    run_logging_probe(
        r"""
        import io
        import logging
        import re
        import sys
        from contextlib import closing
        from pathlib import Path

        from vllm.config.logging import LoggingConfig
        from vllm.logger import configure_logging, init_logger

        import vllm_rbln.platform
        from vllm_rbln.logger import make_file_handler

        root = logging.getLogger("vllm_rbln")
        source = sys.modules[LoggingConfig.__module__].__file__
        record = logging.LogRecord(
            "vllm_rbln.logging_test", logging.ERROR, source, 7, "path marker", (), None
        )
        configure_logging(LoggingConfig(configure_logging=True, log_level="INFO"))
        console, = root.handlers
        output = io.StringIO()
        console.setStream(output)
        formatter = console.formatter
        logger = init_logger("vllm_rbln.logging_test")
        file_path = Path(sys.argv[1]) / "metrics.log"
        file_handler = make_file_handler(str(file_path))
        logger.addHandler(file_handler)

        for level in ("INFO", "ERROR", "DEBUG", "INFO"):
            configure_logging(LoggingConfig(configure_logging=True, log_level=level))
            assert root.getEffectiveLevel() == getattr(logging, level)
            assert root.handlers == [console]
            assert type(console.formatter) is type(formatter)
            assert console.stream is output
            assert logger.handlers == [file_handler]
            output.seek(0)
            output.truncate()
            logger.debug("debug marker")
            logger.info("info marker")
            logger.error("error marker")
            logger.handle(record)
            text = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())
            assert ("debug marker" in text) == (level == "DEBUG"), text
            assert ("info marker" in text) == (level != "ERROR"), text
            assert text.count("error marker") == 1, text
            assert all(line.startswith("[vllm-rbln] ") for line in text.splitlines())
            assert "pid=" not in text
            location = "config/logging.py" if level == "DEBUG" else "logging.py"
            assert f"[{location}:7]" in text, text
            assert f"[{location}:7]" in file_path.read_text().splitlines()[-1]
            level_path = Path(sys.argv[1]) / f"{level}.log"
            with closing(make_file_handler(str(level_path))) as level_handler:
                level_handler.handle(record)
            assert f"[{location}:7]" in level_path.read_text()

        configure_logging(LoggingConfig(configure_logging=False, log_level="ERROR"))
        assert root.getEffectiveLevel() == logging.INFO
        logger.info("file marker")
        file_handler.flush()
        assert "[vllm-rbln] INFO" in file_path.read_text()
        assert "file marker" in file_path.read_text()
        logger.removeHandler(file_handler)
        file_handler.close()
        """,
        bootstrap_logging,
        color,
    )


@pytest.mark.parametrize("bootstrap_logging", ["0", "1"])
@pytest.mark.parametrize("color", ["0", "1"])
def test_logging_custom_config_and_default_transition(
    run_logging_probe, bootstrap_logging, color
):
    run_logging_probe(
        r"""
        import io
        import json
        import logging
        import re
        import sys
        from contextlib import redirect_stdout
        from pathlib import Path

        from vllm.config.logging import LoggingConfig
        from vllm.logger import configure_logging, init_logger

        import vllm_rbln.platform
        from vllm_rbln.logger import make_file_handler

        configure_logging(LoggingConfig(configure_logging=True, log_level="INFO"))
        root = logging.getLogger("vllm_rbln")
        output = io.StringIO()
        root.handlers[0].setStream(output)
        logger = init_logger("vllm_rbln.logging_test")

        custom_path = Path(sys.argv[1]) / "logging.json"
        custom_path.write_text(json.dumps({
            "version": 1,
            "incremental": True,
            "handlers": {"vllm_rbln": {"level": "ERROR"}},
            "loggers": {"vllm_rbln": {"level": "WARNING"}},
        }))
        configure_logging(LoggingConfig(
            configure_logging=True,
            log_level="DEBUG",
            pylogging_config_file=str(custom_path),
        ))
        assert root.getEffectiveLevel() == logging.WARNING
        output.seek(0)
        output.truncate()
        logger.warning("filtered marker")
        logger.error("incremental marker")
        assert "filtered marker" not in output.getvalue()
        assert output.getvalue().count("incremental marker") == 1

        for name in ("application_console", "vllm_rbln"):
            custom_path.write_text(json.dumps({
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {"custom": {"format": "[custom] %(message)s"}},
                "handlers": {name: {
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stdout",
                    "formatter": "custom",
                }},
                "loggers": {"vllm_rbln": {
                    "handlers": [name], "level": "INFO", "propagate": False,
                }},
            }))
            output = io.StringIO()
            with redirect_stdout(output):
                configure_logging(LoggingConfig(
                    configure_logging=True, pylogging_config_file=str(custom_path),
                ))
                persistent_path = Path(sys.argv[1]) / f"{name}.log"
                persistent = make_file_handler(str(persistent_path))
                root.addHandler(persistent)
                logger.info("custom marker")
                assert output.getvalue().strip() == "[custom] custom marker"
                output.seek(0)
                output.truncate()
                configure_logging(LoggingConfig(
                    configure_logging=True, log_level="INFO",
                ))
                logger.info("transition marker")
            text = re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue())
            assert text.count("transition marker") == 1, text
            assert text.startswith("[vllm-rbln] "), text
            assert persistent in root.handlers
            assert "transition marker" in persistent_path.read_text()
            root.removeHandler(persistent)
            persistent.close()
        """,
        bootstrap_logging,
        color,
    )


class TestPlatformIdentity:
    """Values frozen at import: the class body derives them from the env, so a
    spawned worker re-importing the module must land on the same lane."""

    def test_device_triple_moves_together(self):
        # A device_type of "rbln" with an empty dist_backend (or the reverse)
        # would half-enable the device lane.
        triple = (
            RblnPlatform.device_name,
            RblnPlatform.device_type,
            RblnPlatform.dist_backend,
        )
        assert triple == ("rbln", "rbln", "rbln-ccl")

    def test_simple_compile_backend_is_registered(self):
        # Named at class scope; an unregistered name only fails once vLLM
        # compiles something.
        assert torch._dynamo.lookup_backend(RblnPlatform.simple_compile_backend)


def _spec(method: str, **fields) -> SimpleNamespace:
    """A stand-in speculative config with the fields `_validate` reads of any
    one: an RBLN draft architecture, standard verification, a fixed K."""
    hf_config = SimpleNamespace(architectures=["LlamaForCausalLM"])
    fields.setdefault("num_speculative_tokens_per_batch_size", None)
    return SimpleNamespace(
        method=method,
        rejection_sample_method="standard",
        draft_model_config=SimpleNamespace(hf_config=hf_config),
        **fields,
    )


def _as_glm5_next(config: VllmConfig) -> None:
    """GLM-5.3's text config on the test model: its KDA heads and MLA latent."""
    text_config = config.model_config.hf_text_config
    text_config.model_type = "glm5_next_text"
    text_config.linear_num_heads = 64
    text_config.linear_head_dim = 128
    text_config.kv_lora_rank = 512
    config.model_config.dtype = torch.bfloat16
    config.cache_config.cache_dtype = "fp8"


class TestRejectedConfigs:
    @pytest.mark.parametrize(
        ("block_size", "max_num_batched_tokens", "invalid_block_size"),
        [(16384, 128, 16385), (16384, 16384, 16385)],
    )
    def test_block_size_range(
        self, block_size, max_num_batched_tokens, invalid_block_size
    ):
        _build(block_size=block_size, max_num_batched_tokens=max_num_batched_tokens)
        with pytest.raises(ValidationError, match="block_size <= max_block_size"):
            _build(
                block_size=invalid_block_size,
                max_num_batched_tokens=max_num_batched_tokens,
            )

    @pytest.mark.parametrize("npu", ["RBLN-CR03", "RBLN-CR13"])
    def test_only_cr13_takes_a_step_longer_than_a_block(self, monkeypatch, npu):
        monkeypatch.setattr("rebel.get_npu_name", lambda *a, **kw: npu)
        if npu == "RBLN-CR13":
            _build(block_size=127, max_num_batched_tokens=128)
            return
        with pytest.raises(ValidationError, match="max_num_batched_tokens <= block"):
            _build(block_size=127, max_num_batched_tokens=128)

    def test_a_step_within_a_block_does_not_ask_the_device(self, monkeypatch):
        monkeypatch.setattr("rebel.get_npu_name", lambda *a, **kw: None)
        _build(block_size=128, max_num_batched_tokens=128)

    @pytest.mark.parametrize(
        ("where", "field", "value"),
        [
            ("hf_text_config", "index_topk", 2048),
            ("hf_config", "index_topk", 2048),
            ("hf_text_config", "layer_types", ["full_attention", "minimax_m3_sparse"]),
        ],
    )
    def test_sparse_attention_keeps_a_step_within_a_block_on_cr13(
        self, monkeypatch, reconfigure, where, field, value
    ):
        monkeypatch.setattr("rebel.get_npu_name", lambda *a, **kw: "RBLN-CR13")

        def mutate(config):
            model_config = config.model_config
            model_config.hf_config = copy.copy(model_config.hf_text_config)
            setattr(getattr(model_config, where), field, value)
            config.model_config.dtype = torch.bfloat16
            config.cache_config.block_size = 64

        with pytest.raises(ValueError, match="max_num_batched_tokens <= block"):
            reconfigure(mutate)

    @pytest.mark.parametrize("max_num_batched_tokens", [16, 128, None])
    def test_block_size_must_be_explicit(self, max_num_batched_tokens):
        with pytest.raises(ValidationError, match="requires an explicit block_size"):
            _build(block_size=None, max_num_batched_tokens=max_num_batched_tokens)

    def test_token_budget_exceeds_block_size_limit(self):
        with pytest.raises(
            ValidationError,
            match="max_num_batched_tokens=16385.*--max-num-batched-tokens",
        ):
            _build(block_size=16384, max_num_batched_tokens=16385)

    def test_an_explicit_dynamic_kv_on_an_unsizable_config(self, reconfigure):
        def custom_kernel(dynamic):
            def mutate(config):
                config.additional_config.use_custom_kernel = True
                config.additional_config.use_dynamic_kv_cache = dynamic

            return mutate

        with pytest.raises(ValueError, match="RBLN_USE_CUSTOM_KERNEL"):
            reconfigure(custom_kernel(True))
        reconfigure(custom_kernel(None))

    def test_an_ec_consumer_without_its_language_model(self, reconfigure):
        def role(ec_role, mm_encoder_only):
            def mutate(config):
                config.ec_transfer_config = ECTransferConfig(
                    ec_connector="RblnECCPUConnector", ec_role=ec_role
                )
                config.model_config.multimodal_config = SimpleNamespace(
                    mm_encoder_only=mm_encoder_only
                )

            return mutate

        for refused in (role("ec_consumer", True), role("ec_both", True)):
            with pytest.raises(ValueError, match="--mm-encoder-only"):
                reconfigure(refused)
        reconfigure(role("ec_producer", True))
        reconfigure(role("ec_consumer", False))
        reconfigure(role("ec_both", False))

    @pytest.mark.parametrize("field", ["data_parallel_size", "pipeline_parallel_size"])
    def test_an_encoder_only_instance_across_ranks(self, reconfigure, field):
        def mutate(config):
            config.model_config.multimodal_config = SimpleNamespace(
                mm_encoder_only=True
            )
            setattr(config.parallel_config, field, 2)

        with pytest.raises(ValueError, match="encoder-only instance"):
            reconfigure(mutate)

    def test_lora(self, reconfigure):
        with pytest.raises(ValueError, match="LoRA"):
            reconfigure(lambda config: setattr(config, "lora_config", object()))

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (
                lambda c: setattr(c.scheduler_config, "max_num_inflight_kv_loads", 2),
                "--max-num-inflight-kv-loads",
            ),
            (
                lambda c: setattr(c.scheduler_config, "prefill_schedule_interval", 2),
                "--prefill-schedule-interval",
            ),
            (
                lambda c: setattr(
                    c.aux_output_config, "enable_return_routed_experts", True
                ),
                "Auxiliary output connectors",
            ),
            (
                lambda c: setattr(
                    c,
                    "speculative_config",
                    _spec("ngram", num_speculative_tokens_per_batch_size={1: 2}),
                ),
                "num_speculative_tokens_per_batch_size",
            ),
        ],
        ids=["inflight-kv-loads", "prefill-interval", "aux-output", "dynamic-k"],
    )
    def test_scheduler_options_without_an_rbln_path(self, reconfigure, mutate, message):
        # RBLNScheduler.schedule() does not run the upstream paths these options steer.
        with pytest.raises(ValueError, match=message):
            reconfigure(mutate)

    def test_kv_sharing_fast_prefill(self, reconfigure):
        with pytest.raises(ValueError, match="--kv-sharing-fast-prefill"):
            reconfigure(
                lambda config: setattr(
                    config.cache_config, "kv_sharing_fast_prefill", True
                )
            )

    def test_online_quantization_config(self):
        with pytest.raises(ValueError, match="--quantization-config"):
            _build(quantization_config={"linear": "fp8_per_channel"})

    @pytest.mark.parametrize("quantization", ["fp8", "mxfp4", "mxfp8"])
    def test_online_quantization_shorthand(self, reconfigure, tmp_path, quantization):
        """`--quantization` on a checkpoint without quantization metadata leaves
        quantization_config None and goes online at load time."""

        def quantize(arch_config=None, model=None):
            def mutate(config):
                config.model_config.quantization = quantization
                config.model_config.model_arch_config.quantization_config = arch_config
                if model is not None:
                    config.model_config.model = str(model)

            return mutate

        with pytest.raises(ValueError, match="online quantization"):
            reconfigure(quantize())
        reconfigure(quantize(arch_config={"quant_method": quantization}))
        # A ModelOpt MXFP8 checkpoint may carry only hf_quant_config.json.
        (tmp_path / "hf_quant_config.json").write_text("{}")
        if quantization == "mxfp8":
            reconfigure(quantize(model=tmp_path))
        else:
            with pytest.raises(ValueError, match="online quantization"):
                reconfigure(quantize(model=tmp_path))

    @pytest.mark.parametrize(
        ("where", "field", "value"),
        [
            ("hf_text_config", "index_topk", 2048),
            ("hf_config", "index_topk", 2048),
            ("hf_text_config", "sparse_attention_config", {"freq": [0, 1]}),
        ],
    )
    def test_indexer_kv_dtype(self, reconfigure, where, field, value):
        def indexer(indexer_kv_dtype, *, sparse=True):
            def mutate(config):
                model_config = config.model_config
                model_config.hf_config = copy.copy(model_config.hf_text_config)
                if sparse:
                    setattr(getattr(model_config, where), field, value)
                model_config.dtype = torch.bfloat16
                config.attention_config.indexer_kv_dtype = indexer_kv_dtype

            return mutate

        for indexer_kv_dtype in ("auto", "bf16", "fp8"):
            config = reconfigure(indexer(indexer_kv_dtype))
            assert config.attention_config.indexer_kv_dtype == indexer_kv_dtype
        for indexer_kv_dtype in ("mxfp4", "nvfp4"):
            with pytest.raises(ValueError, match="indexer_kv_dtype"):
                reconfigure(indexer(indexer_kv_dtype))
            # Upstream ignores the knob on a model without an indexer.
            reconfigure(indexer(indexer_kv_dtype, sparse=False))

    def test_a_watermark_with_the_rbln_sampler(self, reconfigure):
        def sampler(use_custom_sampler):
            def mutate(config):
                config.watermark_config = object()
                config.additional_config.use_custom_sampler = use_custom_sampler

            return mutate

        with pytest.raises(ValueError, match="watermark_config needs the eager"):
            reconfigure(sampler(True))
        reconfigure(sampler(False))

    def test_fused_sampling_without_the_rbln_sampler(self, reconfigure):
        def sampler(use_custom_sampler):
            def mutate(config):
                config.additional_config.use_fused_sampling = True
                config.additional_config.use_custom_sampler = use_custom_sampler

            return mutate

        with pytest.raises(ValueError, match="fused-sampling needs"):
            reconfigure(sampler(False))
        reconfigure(sampler(True))

    @pytest.mark.parametrize("field", ["enable_trace_replay", "return_sampling_mask"])
    def test_the_rbln_sampler_takes_trace_replay_and_the_sampling_mask(
        self, reconfigure, field
    ):
        def mutate(config):
            setattr(config.model_config, field, True)
            config.additional_config.use_custom_sampler = True

        reconfigure(mutate)

    def test_msa_models_need_bfloat16(self, reconfigure):
        def msa(dtype):
            def mutate(config):
                config.model_config.hf_text_config.layer_types = [
                    "full_attention",
                    "minimax_m3_sparse",
                ]
                config.model_config.dtype = dtype

            return mutate

        for dtype in (torch.float16, torch.float32):
            with pytest.raises(ValueError, match="bfloat16 only"):
                reconfigure(msa(dtype))
        reconfigure(msa(torch.bfloat16))

    def test_glm5_next_configs(self, reconfigure):
        def glm5_next(
            *, cache_dtype="fp8", spec=None, tp=1, indexer_kv_dtype="auto", **cache
        ):
            def mutate(config):
                _as_glm5_next(config)
                config.cache_config.cache_dtype = cache_dtype
                config.attention_config.indexer_kv_dtype = indexer_kv_dtype
                config.speculative_config = spec
                config.parallel_config.tensor_parallel_size = tp
                for name, value in cache.items():
                    setattr(config.cache_config, name, value)

            return mutate

        def spec(method, num_speculative_tokens):
            return _spec(method=method, num_speculative_tokens=num_speculative_tokens)

        reconfigure(glm5_next())
        reconfigure(glm5_next(spec=spec("mtp", 5)))
        with pytest.raises(ValueError, match="--kv-cache-dtype fp8"):
            reconfigure(glm5_next(cache_dtype="auto"))
        for indexer_kv_dtype in ("auto", "fp8"):
            reconfigure(glm5_next(indexer_kv_dtype=indexer_kv_dtype))
        with pytest.raises(ValueError, match="GLM-5.3 indexer keeps an fp8"):
            reconfigure(glm5_next(indexer_kv_dtype="bf16"))
        for method, num_speculative_tokens in (("mtp", 6), ("ngram", 1)):
            with pytest.raises(ValueError, match="MTP head"):
                reconfigure(glm5_next(spec=spec(method, num_speculative_tokens)))
        block_size = _build().cache_config.block_size
        with pytest.raises(ValueError, match="a recurrent state a KV block"):
            reconfigure(
                glm5_next(
                    enable_prefix_caching=True,
                    mamba_block_size=2 * block_size,
                )
            )
        chunk = max(_build().additional_config.prefill_chunk_size)
        # Set by the user, never derived from sub-block caching.
        assert (
            reconfigure(
                glm5_next(enable_prefix_caching=True)
            ).cache_config.prefix_match_unit
            is None
        )
        for unit in (chunk, 2 * chunk):
            assert (
                reconfigure(
                    glm5_next(enable_prefix_caching=True, prefix_match_unit=unit)
                ).cache_config.prefix_match_unit
                == unit
            )
        with pytest.raises(ValueError, match="multiple of the prefill chunk"):
            reconfigure(
                glm5_next(enable_prefix_caching=True, prefix_match_unit=chunk // 2)
            )

        reconfigure(glm5_next(tp=4, block_size=1024))
        for tp, block_size in ((4, 2048), (1, 8192), (1, 192), (1, 160)):
            with pytest.raises(ValueError, match="whole KDA head states"):
                reconfigure(glm5_next(tp=tp, block_size=block_size))

        def bf16_forced_to_fp32(config):
            glm5_next(block_size=8192)(config)
            config.additional_config = replace(
                config.additional_config, enforce_model_fp32=True
            )

        reconfigure(bf16_forced_to_fp32)

    def test_glm5_next_prefix_caching_with_mtp_needs_retention_0(self, reconfigure):
        # A KDA verify step leaves no state at the end of a block it crossed, so
        # only retention 0 (states a prefill stored) keeps prefix caching on.
        def glm5_next_mtp(retention):
            def mutate(config):
                _as_glm5_next(config)
                config.cache_config.enable_prefix_caching = True
                # What MambaModelConfig sets up for prefix caching before the hook.
                config.cache_config.mamba_cache_mode = "align"
                config.cache_config.prefix_cache_retention_interval = retention
                config.speculative_config = _spec(
                    method="mtp", num_speculative_tokens=1
                )

            return mutate

        assert reconfigure(glm5_next_mtp(0)).cache_config.enable_prefix_caching
        config = reconfigure(glm5_next_mtp(1))
        assert not config.cache_config.enable_prefix_caching
        assert config.cache_config.mamba_cache_mode == "none"
        assert config.cache_config.mamba_block_size == config.model_config.max_model_len

    def test_inkling_prefix_caching_ends_a_step_on_every_block(self, reconfigure):
        # Its short-convolution ring is stored a block, by the step ending there.
        def inkling(prefix_caching=True, chunks=None, threshold=0):
            def mutate(config):
                config.model_config.hf_text_config.sconv_kernel_size = 4
                config.cache_config.enable_prefix_caching = prefix_caching
                config.scheduler_config.long_prefill_token_threshold = threshold
                rbln_config = config.additional_config
                config.additional_config = replace(
                    rbln_config,
                    prefill_chunk_size=chunks or rbln_config.prefill_chunk_size,
                )

            return mutate

        reconfigure(inkling())
        reconfigure(inkling(threshold=64))
        reconfigure(inkling(prefix_caching=False, threshold=96))
        for refused in (inkling(chunks=[96]), inkling(threshold=96)):
            with pytest.raises(ValueError, match="every block boundary"):
                reconfigure(refused)

    @pytest.mark.parametrize("gemma4_mtp", [True, False])
    def test_gemma4_mtp_keeps_the_last_block_of_a_prefix_hit(
        self, reconfigure, gemma4_mtp
    ):
        # Only the Gemma4 MTP assistant writes no KV of its own; another Gemma4
        # drafter keeps the EAGLE block drop.
        def gemma4(config):
            config.model_config.hf_text_config.model_type = "gemma4_text"
            config.speculative_config = _spec(
                method="mtp",
                num_speculative_tokens=4,
                use_gemma4_mtp=lambda: gemma4_mtp,
                disable_eagle_block_drop=False,
            )

        config = reconfigure(gemma4)
        assert config.speculative_config.disable_eagle_block_drop is gemma4_mtp

    def test_glm5_next_mtp_takes_16_bit_activations(self, reconfigure):
        def forced_to_fp32(config):
            _as_glm5_next(config)
            config.speculative_config = _spec(method="mtp", num_speculative_tokens=1)
            config.additional_config = replace(
                config.additional_config, enforce_model_fp32=True
            )

        with pytest.raises(ValueError, match="16-bit activations"):
            reconfigure(forced_to_fp32)

    @pytest.fixture
    def gdn(self, monkeypatch):
        """The hook sees a GatedDeltaNet model with Qwen3.5-4B's 32 value heads."""
        from vllm_rbln.platform import vllm_impl

        monkeypatch.setattr(
            vllm_impl, "_uses_gated_delta_net", lambda model_config: True
        )

        def mutate(config):
            model_config = config.model_config
            text_config = model_config.hf_text_config
            text_config.linear_num_value_heads = 32
            # 32 x 8 x a token's K and V: a state fills a full-attention page
            # at block_size 256.
            text_config.linear_key_head_dim = 8
            text_config.linear_value_head_dim = (
                2
                * model_config.get_num_kv_heads(config.parallel_config)
                * model_config.get_head_size()
            )
            config.cache_config.block_size = 256

        return mutate

    @pytest.mark.parametrize("model_type, name", [("qwen3_next", "Qwen3-Next")])
    def test_other_gdn_models_are_refused(self, reconfigure, model_type, name):
        def other_model(config):
            config.model_config.hf_text_config.model_type = model_type

        with pytest.raises(ValueError, match=name):
            reconfigure(other_model)

    def test_gdn_models_need_128_token_prefill_chunks(self, reconfigure, gdn):
        def chunk_of_192(config):
            gdn(config)
            config.scheduler_config.max_num_batched_tokens = 192
            # Unset, so the prefill chunk is the token budget.
            config.additional_config = replace(
                config.additional_config, prefill_chunk_size=None
            )

        with pytest.raises(ValueError, match="multiple of 128"):
            reconfigure(chunk_of_192)
        reconfigure(gdn)

    def test_gdn_models_run_on_a_single_rank(self, reconfigure, gdn):
        for parallel in (
            dict(tensor_parallel_size=2),
            dict(pipeline_parallel_size=2),
            dict(data_parallel_size=2),
        ):

            def widened(config, parallel=parallel):
                gdn(config)
                _ranks(**parallel)(config)

            with pytest.raises(ValueError, match="single rank"):
                reconfigure(widened)

    @pytest.fixture
    def nemotron_h(self):
        """The hook sees a Mamba-2 model, Nemotron-H, with 32 heads."""

        def mutate(config):
            model_config = config.model_config
            text_config = model_config.hf_text_config
            text_config.model_type = "nemotron_h"
            text_config.mamba_num_heads = 32
            # 32 x 8 x a token's K and V: a state fills a full-attention page
            # at block_size 256.
            text_config.ssm_state_size = 8
            text_config.mamba_head_dim = (
                2
                * model_config.get_num_kv_heads(config.parallel_config)
                * model_config.get_head_size()
            )
            config.cache_config.block_size = 256

        return mutate

    def test_mamba2_models_run_on_a_single_rank(self, reconfigure, nemotron_h):
        reconfigure(nemotron_h)
        for parallel in (
            dict(tensor_parallel_size=2),
            dict(pipeline_parallel_size=2),
            dict(data_parallel_size=2),
        ):

            def widened(config, parallel=parallel):
                nemotron_h(config)
                _ranks(**parallel)(config)

            with pytest.raises(ValueError, match="single rank"):
                reconfigure(widened)

    @pytest.mark.parametrize(
        "dtype, cache_dtype", [(torch.bfloat16, "float16"), (torch.float16, "auto")]
    )
    def test_mamba2_models_refuse_another_16_bit_kv_cache(
        self, reconfigure, nemotron_h, dtype, cache_dtype
    ):
        def other_16_bit_cache(config):
            nemotron_h(config)
            config.model_config.dtype = dtype
            config.cache_config.cache_dtype = cache_dtype

        with pytest.raises(ValueError, match="kv-cache-dtype"):
            reconfigure(other_16_bit_cache)

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_mamba2_state_takes_an_fp8_page_as_its_bytes(
        self, reconfigure, nemotron_h, dtype
    ):
        def fp8_cache(block_scale):
            def mutate(config):
                nemotron_h(config)
                config.model_config.dtype = dtype
                config.cache_config.cache_dtype = "fp8"
                config.cache_config.block_size *= block_scale

            return mutate

        with pytest.raises(ValueError, match="must fit in a full-attention"):
            reconfigure(fp8_cache(1))
        assert reconfigure(fp8_cache(2)).cache_config.cache_dtype == "fp8"

    def test_mamba2_models_take_16_bit_activations(self, reconfigure, nemotron_h):
        def fp32(cache_dtype, enforced):
            def mutate(config):
                nemotron_h(config)
                config.cache_config.cache_dtype = cache_dtype
                config.cache_config.block_size *= 2
                if enforced:
                    config.additional_config = replace(
                        config.additional_config, enforce_model_fp32=True
                    )
                else:
                    config.model_config.dtype = torch.float32

            return mutate

        for cache_dtype, enforced in (("auto", True), ("fp8", True), ("fp8", False)):
            with pytest.raises(ValueError, match="Mamba-2 kernels take 16-bit"):
                reconfigure(fp32(cache_dtype, enforced))

    @pytest.mark.parametrize("model", ["gdn", "glm5_next"])
    def test_recurrent_state_models_speculate_with_their_mtp_head_only(
        self, reconfigure, request, model
    ):
        as_model = request.getfixturevalue("gdn") if model == "gdn" else _as_glm5_next

        def speculative(method, num_speculative_tokens):
            def mutate(config):
                as_model(config)
                config.speculative_config = _spec(
                    method=method, num_speculative_tokens=num_speculative_tokens
                )

            return mutate

        for method, drafts in (("eagle", 1), ("mtp", 0), ("mtp", 6)):
            with pytest.raises(ValueError, match="num_speculative_tokens 1 to 5"):
                reconfigure(speculative(method, drafts))
        for drafts in (1, 5):
            reconfigure(speculative("mtp", drafts))

    def test_mamba2_models_speculate_with_their_mtp_head_only(
        self, reconfigure, nemotron_h
    ):
        def speculative(method, num_speculative_tokens):
            def mutate(config):
                nemotron_h(config)
                config.speculative_config = _spec(
                    method=method, num_speculative_tokens=num_speculative_tokens
                )

            return mutate

        for method, drafts in (("eagle", 1), ("mtp", 0)):
            with pytest.raises(ValueError, match="MTP head only"):
                reconfigure(speculative(method, drafts))
        reconfigure(speculative("mtp", 8))

    def test_gdn_mtp_takes_16_bit_activations(self, reconfigure, gdn):
        def forced_to_fp32(config):
            gdn(config)
            config.speculative_config = _spec(method="mtp", num_speculative_tokens=1)
            config.additional_config = replace(
                config.additional_config, enforce_model_fp32=True
            )

        with pytest.raises(ValueError, match="16-bit activations"):
            reconfigure(forced_to_fp32)

    def test_gdn_models_reject_the_custom_kernel_option(self, reconfigure, gdn):
        def custom_kernel(config):
            gdn(config)
            config.additional_config.use_custom_kernel = True

        with pytest.raises(ValueError, match="rbln-use-custom-kernel"):
            reconfigure(custom_kernel)

    @pytest.mark.parametrize(
        "dtype, cache_dtype",
        [
            (torch.bfloat16, "float16"),
            # The kernels take a 16-bit page's state beside bfloat16 activations.
            (torch.float16, "auto"),
        ],
    )
    def test_gdn_models_refuse_another_16_bit_kv_cache(
        self, reconfigure, gdn, dtype, cache_dtype
    ):
        def other_16_bit_cache(config):
            gdn(config)
            config.model_config.dtype = dtype
            config.cache_config.cache_dtype = cache_dtype

        with pytest.raises(ValueError, match="kv-cache-dtype"):
            reconfigure(other_16_bit_cache)

    # Unlike a 16-bit page, an fp8 page's bytes take either 16-bit activation dtype.
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    def test_gdn_state_takes_an_fp8_page_as_its_bytes(self, reconfigure, gdn, dtype):
        # The page holds the 16-bit states' bytes: twice the block of a page in
        # the activation dtype.
        def fp8_cache(block_scale):
            def mutate(config):
                gdn(config)
                config.model_config.dtype = dtype
                config.cache_config.cache_dtype = "fp8"
                config.cache_config.block_size *= block_scale

            return mutate

        with pytest.raises(ValueError, match="must fit in a full-attention"):
            reconfigure(fp8_cache(1))
        assert reconfigure(fp8_cache(2)).cache_config.cache_dtype == "fp8"

    def test_gdn_models_take_16_bit_activations(self, reconfigure, gdn):
        # The fp32 option applies after the KV cache rule, and the state is
        # sized in its 16-bit cells either way, so each reaches this refusal.
        def fp32(cache_dtype, enforced):
            def mutate(config):
                gdn(config)
                config.cache_config.cache_dtype = cache_dtype
                config.cache_config.block_size *= 2
                if enforced:
                    config.additional_config = replace(
                        config.additional_config, enforce_model_fp32=True
                    )
                else:
                    config.model_config.dtype = torch.float32

            return mutate

        for cache_dtype, enforced in (("auto", True), ("fp8", True), ("fp8", False)):
            with pytest.raises(ValueError, match="kernels take 16-bit activations"):
                reconfigure(fp32(cache_dtype, enforced))

    def test_every_gdn_prefill_chunk_size_is_a_multiple_of_128(self, reconfigure, gdn):
        def chunks(sizes):
            def mutate(config):
                gdn(config)
                config.scheduler_config.max_num_batched_tokens = 256
                _prefill_chunk(sizes)(config)

            return mutate

        with pytest.raises(ValueError, match="multiple of 128"):
            reconfigure(chunks([64, 256]))
        config = reconfigure(chunks([128, 256]))
        assert config.additional_config.prefill_chunk_size == [128, 256]

    @pytest.mark.parametrize("block_size", [256, 512, 1024])
    def test_gdn_state_fits_a_full_attention_page(self, reconfigure, gdn, block_size):
        def sized_block(config):
            gdn(config)
            config.cache_config.block_size = block_size

        config = reconfigure(sized_block)
        assert config.cache_config.block_size == block_size

    def test_gdn_state_rejects_an_undersized_attention_page(self, reconfigure, gdn):
        def smaller_block(config):
            gdn(config)
            config.cache_config.block_size //= 2

        with pytest.raises(ValueError, match="must fit in a full-attention"):
            reconfigure(smaller_block)

    def test_gdn_rules_skip_an_encoder_only_instance(self, reconfigure, gdn):
        # Neither the state's page, the prefill kernel's chunk nor prefix
        # caching's state a KV block is met.
        def encoder_only(config):
            gdn(config)
            config.model_config.multimodal_config = SimpleNamespace(
                mm_encoder_only=True
            )
            config.scheduler_config.max_num_batched_tokens = 192
            config.additional_config = replace(
                config.additional_config, prefill_chunk_size=None
            )
            config.cache_config.block_size = 192
            config.cache_config.enable_prefix_caching = True
            config.cache_config.mamba_block_size = 512

        reconfigure(encoder_only)

    def test_gdn_prefix_caching_keeps_a_state_a_kv_block(self, reconfigure, gdn):
        def cached(**cache):
            def mutate(config):
                gdn(config)
                config.cache_config.enable_prefix_caching = True
                for name, value in cache.items():
                    setattr(config.cache_config, name, value)

            return mutate

        assert reconfigure(cached()).cache_config.enable_prefix_caching
        with pytest.raises(ValueError, match="a recurrent state a KV block"):
            reconfigure(cached(mamba_block_size=512))
        chunk = max(reconfigure(cached()).additional_config.prefill_chunk_size)
        assert (
            reconfigure(cached(prefix_match_unit=chunk)).cache_config.prefix_match_unit
            == chunk
        )
        with pytest.raises(ValueError, match="multiple of the prefill chunk"):
            reconfigure(cached(prefix_match_unit=chunk // 2))

    def test_gdn_prefix_caching_with_mtp_needs_retention_0(self, reconfigure, gdn):
        # As for GLM-5.3: a verify step leaves no state at the end of a block it
        # crossed.
        def gdn_mtp(retention):
            def mutate(config):
                gdn(config)
                config.cache_config.enable_prefix_caching = True
                config.cache_config.mamba_cache_mode = "align"
                config.cache_config.prefix_cache_retention_interval = retention
                config.speculative_config = _spec(
                    method="mtp", num_speculative_tokens=1
                )

            return mutate

        assert reconfigure(gdn_mtp(0)).cache_config.enable_prefix_caching
        config = reconfigure(gdn_mtp(1))
        assert not config.cache_config.enable_prefix_caching
        assert config.cache_config.mamba_cache_mode == "none"

    def test_gdn_value_heads_split_over_the_chiplets(self, reconfigure, gdn):
        def six_heads(config):
            gdn(config)
            config.model_config.hf_text_config.linear_num_value_heads = 6

        with pytest.raises(ValueError, match="four chiplets"):
            reconfigure(six_heads)

    def test_mrope_models_are_rejected(self, reconfigure, monkeypatch):
        from vllm.config import ModelConfig

        monkeypatch.setattr(ModelConfig, "uses_mrope", property(lambda self: True))
        with pytest.raises(ValueError, match="M-RoPE"):
            reconfigure(lambda config: None)

    @pytest.mark.parametrize("model_type", ["qwen3_5_text", "qwen3_5_moe_text"])
    def test_mrope_is_allowed_for_qwen3_5(
        self, reconfigure, gdn, monkeypatch, model_type
    ):
        from vllm.config import ModelConfig

        monkeypatch.setattr(ModelConfig, "uses_mrope", property(lambda self: True))

        def qwen3_5(config):
            gdn(config)
            config.model_config.hf_text_config.model_type = model_type

        reconfigure(qwen3_5)

    @pytest.mark.parametrize(
        "model_type, uses",
        [("qwen3_5_text", True), ("qwen3_5_moe_text", True), ("qwen3_next", False)],
    )
    def test_dense_and_moe_qwen3_5_build_gated_delta_net(self, model_type, uses):
        from vllm_rbln.platform.vllm_impl import _uses_gated_delta_net

        text_config = SimpleNamespace(model_type=model_type)
        model_config = SimpleNamespace(
            hf_text_config=text_config, hf_config=text_config
        )
        assert _uses_gated_delta_net(model_config) is uses

    def test_an_architecture_without_an_rbln_model_class(self, reconfigure):
        def unported(config):
            config.model_config.hf_config.architectures = ["UnportedForCausalLM"]

        with pytest.raises(ValueError, match="only the architectures it has"):
            reconfigure(unported)

    def test_a_draft_architecture_without_an_rbln_model_class(self, reconfigure):
        def mutate(config):
            config.speculative_config = _spec(method="eagle3")
            hf_config = config.speculative_config.draft_model_config.hf_config
            hf_config.architectures = ["UnportedForCausalLM"]

        with pytest.raises(ValueError, match="only the draft architectures"):
            reconfigure(mutate)

    def test_a_rejection_sample_method_rbln_does_not_verify(self, reconfigure):
        def mutate(config):
            config.speculative_config = _spec(method="ngram")
            config.speculative_config.rejection_sample_method = "block"

        with pytest.raises(ValueError, match="rejection_sample_method only"):
            reconfigure(mutate)

    def test_pp_needs_a_decode_slot_per_stage(self, reconfigure):
        with pytest.raises(ValueError, match="requires max_num_seqs >= 2"):
            reconfigure(_ranks(pipeline_parallel_size=2, max_num_seqs=1))

    @pytest.mark.parametrize(
        "model_type",
        ["qwen2_vl_text", "qwen2_5_vl_text", "qwen3_vl_text", "qwen3_vl_moe_text"],
    )
    def test_mrope_is_allowed_for_the_qwen_vl_models(
        self, reconfigure, monkeypatch, model_type
    ):
        from vllm.config import ModelConfig

        monkeypatch.setattr(ModelConfig, "uses_mrope", property(lambda self: True))

        def qwen_vl(config):
            config.model_config.hf_text_config.model_type = model_type

        reconfigure(qwen_vl)

    @pytest.mark.parametrize(
        "model_type",
        ["qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_vl_moe", "exaone4_5"],
    )
    def test_the_qwen_vl_models_take_tp_and_dp_but_not_pp(
        self, reconfigure, model_type
    ):
        def qwen_vl(ranks):
            def mutate(config):
                config.model_config.hf_config.model_type = model_type
                _ranks(**ranks)(config)

            return mutate

        reconfigure(qwen_vl({"tensor_parallel_size": 2}))
        reconfigure(qwen_vl({"data_parallel_size": 2}))
        with pytest.raises(ValueError, match="pipeline parallelism"):
            reconfigure(qwen_vl({"pipeline_parallel_size": 2, "max_num_seqs": 2}))

    def test_chunked_prefill_off(self, reconfigure):
        with pytest.raises(ValueError, match="chunked prefill"):
            reconfigure(
                lambda config: setattr(
                    config.scheduler_config, "enable_chunked_prefill", False
                )
            )

    def test_chunked_prefill_off_on_an_encoder_only_instance(self, reconfigure):
        # Upstream turns it off once the engine finds no KV cache, then runs
        # the hook again.
        def mutate(config):
            config.model_config.multimodal_config = SimpleNamespace(
                mm_encoder_only=True
            )
            config.scheduler_config.enable_chunked_prefill = False

        reconfigure(mutate)

    def test_an_encoder_only_model_runs_without_chunked_prefill(self):
        # Upstream's default for bidirectional attention, which no chunk may split.
        config = _build_encoder(max_num_batched_tokens=512, enable_chunked_prefill=None)

        assert not config.scheduler_config.enable_chunked_prefill

    def test_an_encoder_only_prompt_longer_than_the_longest_chunk(self):
        with pytest.raises(ValueError, match="one prefill step"):
            _build_encoder(max_num_batched_tokens=128)

    def test_an_encoder_with_rotary_position_embeddings(self):
        # Upstream serves it with JinaRobertaModel, which RBLN has no class for.
        # Its config class is remote code, so the built config is edited.
        config = _build_encoder(max_num_batched_tokens=512)
        config.model_config.hf_config.position_embedding_type = "rotary"

        with pytest.raises(ValueError, match="position_embedding_type='rotary'"):
            RblnPlatform.check_and_update_config(config)

    def test_eagle3_runs_under_pipeline_parallelism(self, reconfigure):
        # The runner relays the aux hidden states across stages per key.
        def mutate(config: VllmConfig) -> None:
            _ranks(pipeline_parallel_size=2, max_num_seqs=4)(config)
            config.speculative_config = _spec(method="eagle3")

        reconfigure(mutate)

    def test_dp_needs_a_divisible_token_budget(self, reconfigure):
        with pytest.raises(ValueError, match="divisible"):
            reconfigure(_ranks(data_parallel_size=2, max_num_seqs=5))

    def test_glm5_next_prefill_buckets_without_sub_blocks(self, reconfigure):
        def mutate(config):
            _as_glm5_next(config)
            config.model_config.hf_text_config.index_topk = 2048
            config.cache_config.enable_prefix_caching = True
            config.cache_config.block_size = 1024
            config.additional_config.prefill_chunk_size = [64, 96]

        reconfigure(mutate)

    def test_a_prefill_chunk_above_the_token_budget_is_refused(self, reconfigure):
        with pytest.raises(ValueError, match="exceeds"):
            reconfigure(_prefill_chunk(256))

    def test_prefill_chunk_above_max_num_scheduled_tokens_is_refused(self, reconfigure):
        def mutate(config):
            _prefill_chunk([32, 64])(config)
            config.scheduler_config.max_num_scheduled_tokens = 32

        with pytest.raises(ValueError, match="max_num_scheduled_tokens"):
            reconfigure(mutate)

    def test_an_unset_prefill_chunk_resolves_to_the_token_budget(self, reconfigure):
        config = reconfigure(lambda config: None)
        assert config.additional_config.prefill_chunk_size == [
            config.scheduler_config.max_num_batched_tokens
        ]

    def test_a_prefill_chunk_below_the_token_budget_is_taken(self, reconfigure):
        config = reconfigure(_prefill_chunk(64))
        assert config.additional_config.prefill_chunk_size == [64]

    @pytest.mark.parametrize("sizes", [64, [32, 64]])
    def test_prefill_chunk_below_the_token_budget_takes_data_parallelism(
        self, reconfigure, sizes
    ):
        def mutate(config):
            _prefill_chunk(sizes)(config)
            _ranks(data_parallel_size=2)(config)

        config = reconfigure(mutate)
        assert config.additional_config.prefill_chunk_size == (
            sizes if isinstance(sizes, list) else [sizes]
        )

    def test_several_prefill_chunk_sizes_refuse_non_causal_attention(self, reconfigure):
        def mutate(config):
            _prefill_chunk([32, 64])(config)
            config.attention_config.use_non_causal = True

        with pytest.raises(ValueError, match="non-causal attention"):
            reconfigure(mutate)

    def test_one_prefill_chunk_size_keeps_non_causal_attention(self, reconfigure):
        def mutate(config):
            _prefill_chunk(64)(config)
            config.attention_config.use_non_causal = True

        reconfigure(mutate)

    @pytest.mark.parametrize(
        "kv_connector, extra",
        [
            ("RblnNixlConnector", {}),
            ("RblnNixlPushConnector", {}),
            (
                "MultiConnector",
                {"connectors": [{"kv_connector": "RblnNixlPullConnector"}]},
            ),
        ],
    )
    def test_a_prefill_chunk_below_the_token_budget_refuses_a_nixl_connector(
        self, reconfigure, kv_connector, extra
    ):
        def mutate(config):
            _prefill_chunk(64)(config)
            config.kv_transfer_config = SimpleNamespace(
                kv_connector=kv_connector, kv_connector_extra_config=extra
            )

        with pytest.raises(ValueError, match="RBLN NIXL KV transfer"):
            reconfigure(mutate)

    def test_a_prefill_chunk_below_the_token_budget_takes_spec_decode(
        self, reconfigure
    ):
        def mutate(config):
            _prefill_chunk(64)(config)
            config.speculative_config = _spec(method="ngram")

        reconfigure(mutate)

    def test_a_prefill_chunk_below_the_token_budget_takes_sub_block_caching(
        self, reconfigure
    ):
        def mutate(config):
            _prefill_chunk(64)(config)
            config.cache_config.enable_prefix_caching = True

        reconfigure(mutate)

    def test_a_prefill_chunk_below_the_token_budget_takes_other_connectors(
        self, reconfigure
    ):
        # Only the RBLN NIXL connectors read the budget as the prefill chunk.
        def mutate(config):
            _prefill_chunk(64)(config)
            config.kv_transfer_config = SimpleNamespace(
                kv_connector="RBLNLMCacheConnectorV1", kv_connector_extra_config={}
            )

        reconfigure(mutate)

    @pytest.mark.parametrize("ranks", [dict(data_parallel_size=2), dict(ep=True)])
    def test_dp_and_ep_need_the_moe_tokens_mask(self, reconfigure, ranks):
        with pytest.raises(ValueError, match="--rbln-use-moe-tokens-mask"):
            reconfigure(_ranks(moe_tokens_mask=False, **ranks))

    def test_tp_inherits_neither_dp_rule(self, reconfigure):
        # Both rules guard padding introduced by DP multicast, so TP alone must
        # pass even with the mask off and an indivisible budget.
        reconfigure(
            _ranks(tensor_parallel_size=2, max_num_seqs=5, moe_tokens_mask=False)
        )

    def test_moe_tokens_mask_defaults_on(self):
        # The error above calls it the default; a flipped default breaks DP.
        assert RBLNConfig().use_moe_tokens_mask is True


def _ranks(
    *,
    ep: bool = False,
    max_num_seqs: int | None = None,
    moe_tokens_mask: bool | None = None,
    **parallel,
):
    """A mutator that widens a config to more ranks."""

    def mutate(config: VllmConfig) -> None:
        for field, value in parallel.items():
            setattr(config.parallel_config, field, value)
        if ep:
            config.parallel_config.enable_expert_parallel = True
        if max_num_seqs is not None:
            config.scheduler_config.max_num_seqs = max_num_seqs
        if moe_tokens_mask is not None:
            config.additional_config = replace(
                config.additional_config, use_moe_tokens_mask=moe_tokens_mask
            )

    return mutate


def _prefill_chunk(size: int | list[int]):
    """A mutator that sets --rbln-prefill-chunk-size, with sub-block caching off."""

    def mutate(config: VllmConfig) -> None:
        config.additional_config = replace(
            config.additional_config, prefill_chunk_size=size
        )
        config.cache_config.enable_prefix_caching = False

    return mutate


class TestModelParallelSideEffect:
    @pytest.mark.parametrize(
        "ranks",
        [
            dict(data_parallel_size=2),
            dict(tensor_parallel_size=2),
            # PP compiles max_num_seqs // pp_size decode slots per stage, so the
            # budget must be >= pp_size (the default of 1 would floor to 0).
            dict(pipeline_parallel_size=2, max_num_seqs=2),
            dict(ep=True),
        ],
        ids=["dp", "tp", "pp", "ep"],
    )
    def test_any_model_parallel_axis_sets_standalone_context(self, reconfigure, ranks):
        reconfigure(_ranks(**ranks))
        assert os.environ[_STANDALONE] == "1"

    def test_single_rank_leaves_it_alone(self, reconfigure):
        reconfigure(lambda config: None)
        assert os.environ[_STANDALONE] == _UNTOUCHED


class TestDtype:
    def test_supported_dtype_is_kept(self):
        assert _build(dtype="float16").model_config.dtype == torch.float16

    def test_unsupported_dtype_falls_back_to_fp32(self, reconfigure):
        config = reconfigure(
            lambda config: setattr(config.model_config, "dtype", torch.float64)
        )
        assert config.model_config.dtype == torch.float32

    def test_enforce_fp32_overrides_a_supported_dtype(self):
        config = _build(dtype="float16", additional_config={"enforce_model_fp32": True})
        assert config.model_config.dtype == torch.float32


class TestWorkerAndScheduler:
    @pytest.mark.parametrize(
        "encoder_decoder,custom_manager,expected",
        [
            (False, None, "vllm_rbln.v1.core.rbln_scheduler.RBLNEncoderCacheManager"),
            (True, None, None),
            (
                False,
                "vllm.v1.core.encoder_cache_manager.EncoderCacheManager",
                "vllm.v1.core.encoder_cache_manager.EncoderCacheManager",
            ),
        ],
    )
    def test_ec_encoder_cache_manager_selection(
        self, reconfigure, encoder_decoder, custom_manager, expected
    ):
        def mutate(config: VllmConfig) -> None:
            config.ec_transfer_config = ECTransferConfig(
                ec_connector="RblnECCPUConnector", ec_role="ec_both"
            )
            config.model_config.is_encoder_decoder = encoder_decoder
            config.ec_manager_config = EncoderCacheManagerConfig(
                encoder_cache_manager_cls=custom_manager
            )

        config = reconfigure(mutate)
        assert config.ec_manager_config.encoder_cache_manager_cls == expected

    def test_a_sampling_parameter_the_sampler_lacks_is_refused(self):
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingParams

        from vllm_rbln.platform import vllm_impl

        _build()
        with pytest.raises(VLLMValidationError, match="prompt_logprob_token_ids"):
            vllm_impl.validate_request({}, SamplingParams(prompt_logprob_token_ids=[1]))

    def test_auto_worker_becomes_the_rbln_worker(self, configured):
        assert (
            configured.parallel_config.worker_cls
            == "vllm_rbln.v1.worker.worker.RBLNWorker"
        )

    def test_an_explicit_worker_is_respected(self):
        assert (
            _build(worker_cls="pkg.mod.MyWorker").parallel_config.worker_cls
            == "pkg.mod.MyWorker"
        )

    def test_scheduler_is_replaced_unconditionally(self, reconfigure):
        # Unlike worker_cls there is no "auto" guard: whatever was asked for is
        # overwritten. Reading the expectation back off the config under test
        # would agree with whatever the platform decided, so the carriers are
        # pinned off and the sync scheduler named outright.

        def mutate(config: VllmConfig) -> None:
            config.scheduler_config.scheduler_cls = "pkg.mod.MyScheduler"
            config.additional_config = replace(
                config.additional_config, use_custom_sampler=False
            )

        config = reconfigure(mutate)
        assert (
            config.scheduler_config.scheduler_cls
            == "vllm_rbln.v1.core.rbln_scheduler.RBLNScheduler"
        )

    def test_a_plain_build_lands_on_the_async_scheduler(self, monkeypatch):
        # Nobody passes --async-scheduling here: vLLM resolves the unset flag to
        # True before this platform hook, and with the custom sampler on nothing
        # refuses it, so the vllm model path selects the async scheduler. This is
        # what the async support changed, and it went unasserted.
        monkeypatch.setenv("VLLM_RBLN_SAMPLER", "1")
        config = _build()
        assert config.scheduler_config.async_scheduling is True
        assert (
            config.scheduler_config.scheduler_cls
            == "vllm_rbln.v1.core.rbln_scheduler.RBLNAsyncScheduler"
        )

    def test_async_scheduling_needs_the_rbln_sampler(self, monkeypatch):
        monkeypatch.setenv("VLLM_RBLN_SAMPLER", "0")
        config = _build(async_scheduling=True)
        assert config.scheduler_config.async_scheduling is False
        assert config.scheduler_config.scheduler_cls.endswith("RBLNScheduler")

    def test_async_scheduling_is_refused_with_speculative_decoding(self, reconfigure):
        # The async path feeds one sampled token a step back into the next.
        def mutate(config: VllmConfig) -> None:
            config.scheduler_config.async_scheduling = True
            config.additional_config.use_custom_sampler = True
            config.speculative_config = _spec(method="eagle")

        config = reconfigure(mutate)
        assert config.scheduler_config.async_scheduling is False
        assert config.scheduler_config.scheduler_cls.endswith("RBLNScheduler")

    def test_async_scheduling_is_refused_under_pipeline_parallelism(self, reconfigure):
        # A stage before the last reads the sampled tokens the scheduler sends
        # back, which only a synchronous scheduler sends.
        def mutate(config: VllmConfig) -> None:
            config.scheduler_config.async_scheduling = True
            _ranks(pipeline_parallel_size=2, max_num_seqs=2)(config)

        config = reconfigure(mutate)
        assert config.scheduler_config.async_scheduling is False
        assert config.scheduler_config.scheduler_cls.endswith("RBLNScheduler")

    def test_the_kv_cache_config_builder_is_the_rbln_one(self, configured):
        from vllm.v1.core.kv_cache_config_builder import get_kv_cache_config_builder

        from vllm_rbln.v1.core.kv_cache_config_builder import RBLNKVCacheConfigBuilder

        builder = get_kv_cache_config_builder(configured)
        assert type(builder) is RBLNKVCacheConfigBuilder


class TestCompilation:
    def test_vllm_compilation_is_disabled(self, configured):
        # @support_torch_compile is unsupported; RBLN compiles in its own runner.
        assert configured.compilation_config.mode == CompilationMode.NONE

    def test_a_lone_none_custom_op_is_cleared(self):
        assert (
            _build(
                compilation_config={"custom_ops": ["none"]}
            ).compilation_config.custom_ops
            == []
        )

    def test_only_a_lone_none_is_cleared(self):
        # Two entries fall outside the guard, so "none" survives as upstream
        # meant it. (The default list is upstream's business, not ours.)
        assert _build(
            compilation_config={"custom_ops": ["none", "+rms_norm"]}
        ).compilation_config.custom_ops == ["none", "+rms_norm"]


class TestSchedulerOverrides:
    @pytest.mark.parametrize(
        ("engine_args_cls", "usage_context"),
        [
            (EngineArgs, UsageContext.LLM_CLASS),
            (AsyncEngineArgs, UsageContext.OPENAI_API_SERVER),
            (EngineArgs, None),
        ],
    )
    @pytest.mark.parametrize(
        "max_num_batched_tokens, expected", [(None, 512), (128, 128)]
    )
    def test_token_budget_default(
        self, engine_args_cls, usage_context, max_num_batched_tokens, expected
    ):
        config = engine_args_cls(
            model=local_model_path(_MODEL),
            **{**_ENGINE_ARGS, "max_num_batched_tokens": max_num_batched_tokens},
        ).create_engine_config(usage_context=usage_context)

        assert config.scheduler_config.max_num_batched_tokens == expected

    def test_throughput_mode_keeps_the_rbln_token_budget_default(self):
        config = _build(max_num_batched_tokens=None, performance_mode="throughput")

        assert config.scheduler_config.max_num_batched_tokens == 512

    def test_cascade_attention_is_disabled(self, configured):
        assert configured.model_config.disable_cascade_attn is True

    def test_unset_max_num_seqs_takes_the_rbln_default(self, configured):
        assert configured.scheduler_config.max_num_seqs == RBLN_DEFAULT_MAX_NUM_SEQS

    def test_an_explicit_max_num_seqs_is_respected(self):
        assert _build(max_num_seqs=8).scheduler_config.max_num_seqs == 8


class TestCacheOverrides:
    def test_upstream_default_gpu_memory_utilization_takes_the_rbln_default(
        self, configured
    ):
        assert (
            configured.cache_config.gpu_memory_utilization
            == RBLN_DEFAULT_GPU_MEMORY_UTILIZATION
        )

    def test_an_explicit_gpu_memory_utilization_is_respected(self):
        config = _build(gpu_memory_utilization=0.5)
        assert config.cache_config.gpu_memory_utilization == 0.5

    def test_serve_advertises_the_rbln_gpu_memory_utilization(self):
        parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
        assert (
            parser.get_default("gpu_memory_utilization")
            == RBLN_DEFAULT_GPU_MEMORY_UTILIZATION
        )


class TestEnforceEager:
    def test_rejects_target_eager(self, reconfigure):
        def mutate(config):
            config.model_config.enforce_eager = True

        with pytest.raises(
            ValueError,
            match="--enforce-eager is not supported on RBLN",
        ):
            reconfigure(mutate)

    def test_rejects_draft_eager(self, reconfigure):
        def mutate(config):
            config.speculative_config = SimpleNamespace(
                method="eagle", enforce_eager=True
            )

        with pytest.raises(
            ValueError,
            match=r"speculative_config\.enforce_eager is not supported "
            "with the 'vllm' model impl",
        ):
            reconfigure(mutate)


def _selector(*, use_mla: bool = False, use_sparse: bool = False) -> SimpleNamespace:
    return SimpleNamespace(use_mla=use_mla, use_sparse=use_sparse)


class TestAttentionBackend:
    @pytest.mark.parametrize(
        ("use_mla", "expected"),
        [
            (False, AttentionBackendEnum.FLASH_ATTN),
            (True, AttentionBackendEnum.FLASH_ATTN_MLA),
        ],
    )
    def test_unset_backend_resolves_by_mla(self, use_mla, expected):
        assert (
            RblnPlatform.get_attn_backend_cls(None, _selector(use_mla=use_mla))
            == expected.get_path()
        )

    @pytest.mark.parametrize(
        "backend",
        [AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.FLASH_ATTN_MLA],
    )
    def test_an_allowed_backend_passes_through(self, backend):
        assert (
            RblnPlatform.get_attn_backend_cls(backend, _selector())
            == backend.get_path()
        )

    def test_any_other_backend_is_rejected(self):
        other = next(
            backend
            for backend in AttentionBackendEnum
            if backend
            not in (
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.FLASH_ATTN_MLA,
            )
        )
        with pytest.raises(ValueError, match="Cannot use"):
            RblnPlatform.get_attn_backend_cls(other, _selector())

    def test_sparse_attention_is_unsupported(self):
        with pytest.raises(NotImplementedError, match="Sparse"):
            RblnPlatform.get_attn_backend_cls(
                AttentionBackendEnum.FLASH_ATTN, _selector(use_sparse=True)
            )


class TestDeviceName:
    """The NPU name drives compilation, so a compile-only host without an NPU
    must still be able to name its target."""

    @pytest.fixture(autouse=True)
    def no_host_override(self, monkeypatch):
        # Both are host passthrough vars the suite does not scrub.
        monkeypatch.delenv("RBLN_FORCE_NPU_NAME", raising=False)
        monkeypatch.delenv("RBLN_TARGET_SOC", raising=False)

    def test_the_driver_answer_wins(self, monkeypatch):
        monkeypatch.setenv("RBLN_FORCE_NPU_NAME", "RBLN-FROM-ENV")
        monkeypatch.setattr("rebel.get_npu_name", lambda *a: "RBLN-CR03")
        assert RblnPlatform.get_device_name() == "RBLN-CR03"

    @pytest.mark.parametrize("env", ["RBLN_FORCE_NPU_NAME", "RBLN_TARGET_SOC"])
    def test_env_fallbacks_when_no_npu_is_mounted(self, monkeypatch, env):
        monkeypatch.setattr("rebel.get_npu_name", lambda *a: None)
        monkeypatch.setenv(env, "RBLN-CA25")
        assert RblnPlatform.get_device_name() == "RBLN-CA25"

    def test_no_npu_and_no_override_raises(self, monkeypatch):
        monkeypatch.setattr("rebel.get_npu_name", lambda *a: None)
        with pytest.raises(RuntimeError, match="RBLN_FORCE_NPU_NAME"):
            RblnPlatform.get_device_name()

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("RBLN-CR13", True),
            (" rbln-cr13 ", True),
            ("RBLN-CR03", False),
            ("RBLN-CA25", False),
        ],
    )
    def test_is_cr13_matches_the_exact_soc_name(self, monkeypatch, name, expected):
        monkeypatch.setattr("rebel.get_npu_name", lambda *a: name)
        assert RblnPlatform.is_cr13() is expected

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("RBLN-CA25", True),
            ("RBLN-CA22", True),
            (" rbln-ca02 ", True),
            ("RBLN-CR03", False),
            ("RBLN-CR13", False),
        ],
    )
    def test_is_ca_matches_the_soc_name_prefix(self, monkeypatch, name, expected):
        """A family, not one part: a new RBLN-CA* needs no code change here."""
        monkeypatch.setattr("rebel.get_npu_name", lambda *a: name)
        assert RblnPlatform.is_ca() is expected


class TestAdditionalForwardContext:
    def test_kv_cache_bases_passes_through(self):
        bases = object()
        assert RblnPlatform.set_additional_forward_context(kv_cache_bases=bases) == {
            "kv_cache_bases": bases
        }

    @pytest.mark.parametrize("kwargs", [{}, {"kv_bases": 1}, {"attn_metadata": 1}])
    def test_everything_else_is_dropped(self, kwargs):
        assert RblnPlatform.set_additional_forward_context(**kwargs) == {}


class TestPreRegisterAndUpdate:
    def test_parser_gains_rbln_and_loses_block_size_choices(self):
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--device", choices=["cuda", "cpu"])
        parser.add_argument("--block-size", dest="block_size", choices=[8, 16])

        RblnPlatform.pre_register_and_update(parser)

        device, block_size = parser._actions[1], parser._actions[2]
        assert device.choices is not None and "rbln" in device.choices
        # RBLN block sizes are not from upstream's list.
        assert block_size.choices is None

    def test_the_engine_args_patches_are_idempotent(self):
        # Applied at plugin load already; wrapping twice would stack wrappers.
        # __func__ because each attribute access rebinds the classmethod.
        before = EngineArgs.get_batch_defaults.__func__
        RblnPlatform.pre_register_and_update()
        assert EngineArgs.get_batch_defaults.__func__ is before


class TestDeprecatedDeviceControlEnvVar:
    """``RBLN_DEVICES`` is folded into ``device_control_env_var`` and unset.

    Unsetting is the point: the runtime takes both names but prefers the
    deprecated one, so one left behind would override the pool a worker
    narrows itself to.
    """

    @pytest.fixture(autouse=True)
    def _isolated_env(self):
        # patch.dict, not monkeypatch.delenv: the code under test creates the
        # current name, and a key a test never held is not restored.
        with patch.dict(os.environ):
            os.environ.pop("RBLN_DEVICES", None)
            os.environ.pop(RblnPlatform.device_control_env_var, None)
            yield

    def test_legacy_value_carries_over_and_the_name_goes(self):
        os.environ["RBLN_DEVICES"] = "4,5"

        RblnPlatform.pre_register_and_update()

        assert os.environ[RblnPlatform.device_control_env_var] == "4,5"
        assert "RBLN_DEVICES" not in os.environ

    def test_the_current_name_wins_when_both_are_set(self):
        os.environ["RBLN_DEVICES"] = "4,5"
        os.environ[RblnPlatform.device_control_env_var] = "6,7"

        RblnPlatform.pre_register_and_update()

        assert os.environ[RblnPlatform.device_control_env_var] == "6,7"
        assert "RBLN_DEVICES" not in os.environ

    def test_nothing_is_invented_when_neither_is_set(self):
        RblnPlatform.pre_register_and_update()

        assert RblnPlatform.device_control_env_var not in os.environ


class TestCustomKvCacheSpecs:
    @pytest.fixture(autouse=True)
    def restore_registry(self):
        # The registry is a process global with lazy init: it populates itself
        # only while empty, so leaving it half-filled makes every later test that
        # builds a scheduler fail with "No manager registered for ...".
        from vllm.v1 import kv_cache_spec_registry as registry

        saved = dict(registry._REGISTRY_KVCACHESPEC_LIST)
        yield
        registry._REGISTRY_KVCACHESPEC_LIST.clear()
        registry._REGISTRY_KVCACHESPEC_LIST.update(saved)

    def test_the_sliding_window_manager_is_reachable(self, configured):
        # The runner looks the manager up by spec at KV-cache init; an
        # unregistered pair only fails there, on a device. Registered through
        # register_all_kvcache_specs like production does -- it fills in the
        # built-in specs first and calls the platform hook last.
        from vllm.v1.core.single_type_kv_cache_manager import (
            register_all_kvcache_specs,
        )
        from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

        from vllm_rbln.v1.kv_cache import (
            RBLNSlidingWindowManager,
            RBLNSlidingWindowSpec,
        )

        register_all_kvcache_specs(configured)
        spec = RBLNSlidingWindowSpec(
            block_size=1024,
            num_kv_heads=2,
            head_size=8,
            dtype=torch.float16,
            sliding_window=512,
        )
        assert KVCacheSpecRegistry.get_manager_class(spec) is RBLNSlidingWindowManager


def test_running_the_hook_twice_changes_nothing(configured, reconfigure):
    """The premise every reconfigure() test rests on: each field the hook writes
    is already at its final value, so a second pass is a no-op. Should the hook
    start appending instead of assigning, this fails first."""
    again = reconfigure(lambda config: None)

    assert again.model_config.dtype == configured.model_config.dtype
    assert again.parallel_config.worker_cls == configured.parallel_config.worker_cls
    assert (
        again.scheduler_config.scheduler_cls
        == configured.scheduler_config.scheduler_cls
    )
    assert again.compilation_config.mode == configured.compilation_config.mode
    assert (
        again.compilation_config.custom_ops == configured.compilation_config.custom_ops
    )
    assert (
        again.cache_config.enable_prefix_caching
        == configured.cache_config.enable_prefix_caching
    )


def test_default_single_worker_uses_uni_without_warning(caplog):
    config = _build()
    assert config.parallel_config.distributed_executor_backend == "uni"
    assert not any(
        record.name == platform.logger.name
        and "distributed executor backend" in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.parametrize("backend", [None, "mp", "uni", "ray", "external_launcher"])
def test_executor_backend_warning_preserves_selection(reconfigure, caplog, backend):
    caplog.clear()
    config = reconfigure(
        lambda config: setattr(
            config.parallel_config, "distributed_executor_backend", backend
        )
    )
    assert config.parallel_config.distributed_executor_backend == backend
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == platform.logger.name
        and "distributed executor backend" in record.getMessage()
    ]
    if backend in ("ray", "external_launcher"):
        assert len(messages) == 1
        assert "Keeping the selected" in messages[0]
    else:
        assert messages == []


class TestDflashTokenBudget:
    """DFlash reserves no drafting slots, so the auto-computed budget is the
    whole of `max_num_batched_tokens`; anything else was set explicitly, and no
    other prefill chunk lands on a KV block boundary."""

    def _mutate(self, scheduled):
        def mutate(config: VllmConfig) -> None:
            config.speculative_config = _spec(method="dflash")
            config.scheduler_config.max_num_scheduled_tokens = scheduled

        return mutate

    def test_the_auto_computed_budget_is_accepted(self, reconfigure, configured):
        budget = configured.scheduler_config.max_num_batched_tokens
        config = reconfigure(self._mutate(budget))
        assert config.scheduler_config.max_num_scheduled_tokens == budget

    @pytest.mark.parametrize("delta", [-1, -8, 1])
    def test_any_other_budget_is_refused(self, reconfigure, configured, delta):
        budget = configured.scheduler_config.max_num_batched_tokens
        with pytest.raises(ValueError, match="auto-computed"):
            reconfigure(self._mutate(budget + delta))

    def test_only_dflash_is_gated(self, reconfigure, configured):
        def mutate(config: VllmConfig) -> None:
            config.speculative_config = _spec(method="eagle3")
            config.scheduler_config.max_num_scheduled_tokens = 8

        assert reconfigure(mutate).scheduler_config.max_num_scheduled_tokens == 8


class TestStrictProducerRequests:
    # The config is built right before validating, since the hook keeps the
    # last config built in this process and reads its role per request.
    @staticmethod
    def _validate(kv_role, max_tokens, **engine_kwargs):
        from vllm.config import KVTransferConfig
        from vllm.sampling_params import SamplingParams

        _build(
            kv_transfer_config=KVTransferConfig(
                kv_connector="RblnNixlConnector", kv_role=kv_role
            ),
            **engine_kwargs,
        )
        RblnPlatform.validate_request(None, SamplingParams(max_tokens=max_tokens))

    @pytest.mark.parametrize("max_tokens", [2, None])
    def test_a_producer_refuses_more_than_one_output_token(self, max_tokens):
        from vllm.exceptions import VLLMValidationError

        # A client error, so the API server returns the message to the caller.
        with pytest.raises(VLLMValidationError, match=f"got max_tokens={max_tokens}"):
            self._validate("kv_producer", max_tokens)

    def test_a_producer_accepts_the_prefill_leg(self):
        self._validate("kv_producer", 1)

    def test_a_producer_leaves_pooling_alone(self):
        from vllm.config import KVTransferConfig
        from vllm.pooling_params import PoolingParams

        _build(
            kv_transfer_config=KVTransferConfig(
                kv_connector="RblnNixlConnector", kv_role="kv_producer"
            )
        )
        RblnPlatform.validate_request(None, PoolingParams())

    @pytest.mark.parametrize("kv_role", ["kv_both", "kv_consumer"])
    def test_a_role_that_decodes_accepts_any_length(self, kv_role):
        self._validate(kv_role, None)

    def test_kv_offloading_turns_a_producer_into_a_role_that_decodes(self):
        # Upstream rewrites the role to kv_both after the platform hook runs.
        self._validate("kv_producer", 4, kv_offloading_size=1)


class TestMmPrefixRangeRequests:
    """The frontend refuses an mm prefix range longer than the compiled graphs
    hold, which the scheduler would otherwise assert on."""

    @staticmethod
    def _validate(monkeypatch, placeholders, **engine_kwargs):
        from vllm.config import ModelConfig
        from vllm.model_executor import model_loader
        from vllm.sampling_params import SamplingParams

        from vllm_rbln.models.gemma4.model import Gemma4ForConditionalGeneration

        _build(**engine_kwargs)
        monkeypatch.setattr(ModelConfig, "is_mm_prefix_lm", property(lambda self: True))
        # An image and a video a prompt, of a text model's config.
        monkeypatch.setattr(
            ModelConfig,
            "get_multimodal_config",
            lambda self: SimpleNamespace(get_limit_per_prompt=lambda modality: 1),
        )
        monkeypatch.setattr(
            model_loader,
            "get_model_architecture",
            lambda model_config: (Gemma4ForConditionalGeneration, "Gemma4"),
        )
        RblnPlatform.validate_request(
            {"mm_placeholders": placeholders}, SamplingParams()
        )

    @staticmethod
    def _image(length):
        from vllm.multimodal.inputs import PlaceholderRange

        return {"image": [PlaceholderRange(offset=4, length=length)]}

    def test_an_image_at_the_largest_compiled_budget_is_taken(self, monkeypatch):
        # A 128-token chunk compiles the 70 budget only.
        self._validate(monkeypatch, self._image(70))

    def test_an_image_above_the_largest_compiled_budget_is_refused(self, monkeypatch):
        from vllm.exceptions import VLLMValidationError

        with pytest.raises(VLLMValidationError, match="140 tokens is above 70"):
            self._validate(monkeypatch, self._image(140))

    @pytest.mark.parametrize("length, refused", [(560, False), (1120, True)])
    def test_the_ceiling_follows_the_longest_chunk(self, monkeypatch, length, refused):
        from vllm.exceptions import VLLMValidationError

        # A 1024-token chunk compiles budgets up to 560; the check reads the
        # compiled ceiling, never the engine's max_soft_tokens default.
        def validate():
            self._validate(
                monkeypatch,
                self._image(length),
                max_num_batched_tokens=1024,
                additional_config={"prefill_chunk_size": [128, 1024]},
            )

        if refused:
            with pytest.raises(VLLMValidationError, match="1120 tokens is above 560"):
                validate()
        else:
            validate()

    def test_an_audio_range_needs_no_encoder_budget(self, monkeypatch):
        from vllm.multimodal.inputs import PlaceholderRange

        from vllm_rbln.models.gemma4.model import Gemma4ForConditionalGeneration

        # Image and video off: no vision budget, so only an audio range comes.
        monkeypatch.setattr(
            Gemma4ForConditionalGeneration,
            "get_rbln_encoder_token_budgets",
            classmethod(lambda cls, vllm_config: []),
        )
        audio = {"audio": [PlaceholderRange(offset=4, length=750)]}
        self._validate(monkeypatch, audio)

    def test_video_frames_are_checked_one_by_one(self, monkeypatch):
        from vllm.multimodal.inputs import PlaceholderRange

        # Three 70-token frames, each behind two timestamp tokens.
        frame = [False, False] + [True] * 70
        video = PlaceholderRange(
            offset=4, length=3 * len(frame), is_embed=torch.tensor(frame * 3)
        )
        self._validate(monkeypatch, {"video": [video]})

    def test_a_video_frame_above_the_ceiling_is_refused(self, monkeypatch):
        from vllm.exceptions import VLLMValidationError
        from vllm.multimodal.inputs import PlaceholderRange

        frame = [False, False] + [True] * 140
        video = PlaceholderRange(
            offset=4, length=len(frame), is_embed=torch.tensor(frame)
        )
        with pytest.raises(VLLMValidationError, match="Video range of 140 tokens"):
            self._validate(monkeypatch, {"video": [video]})


# Resolving the vllm path reads the host's device now that RBLN-CA* refuses it,
# so the chip is named here rather than inherited from whatever card ran this.
@pytest.mark.usefixtures("cr13")
class TestModelImpl:
    """`--model-impl` decides the path, and the path decides the device.

    The frontend only learns it after the arguments are parsed, later than the
    module scope where RblnPlatform's device identity is first computed, so the
    values are assigned again from the parsed config.
    """

    @pytest.fixture(autouse=True)
    def _restore(self):
        before = platform.envs.model_impl_from_env()
        yield
        platform._apply_model_impl(before)

    @pytest.mark.parametrize(
        ("model_impl", "expected"),
        [("vllm", ("rbln", "rbln", "rbln-ccl")), ("optimum", ("cpu", "cpu", ""))],
    )
    def test_the_path_moves_the_device_identity(self, model_impl, expected):
        platform._apply_model_impl(model_impl)
        assert (
            RblnPlatform.device_name,
            RblnPlatform.device_type,
            RblnPlatform.dist_backend,
        ) == expected

    def test_the_path_picks_the_impl_module(self):
        platform._apply_model_impl("vllm")
        assert platform._impl().__name__.endswith("vllm_impl")
        platform._apply_model_impl("optimum")
        assert platform._impl().__name__.endswith("optimum_impl")

    @pytest.fixture
    def on_the_other_path(self, monkeypatch):
        """Start where the flag has to move the platform from.

        The suite exports the deprecated variable and this module resolved it at
        import, so without this the assertions below would pass on import-time
        state and prove nothing.
        """
        monkeypatch.delenv("VLLM_RBLN_USE_VLLM_MODEL", raising=False)
        # Set, not deleted, so monkeypatch has the key recorded and can roll
        # back what _apply_model_impl writes.
        monkeypatch.setenv(platform.envs.RESOLVED_MODEL_IMPL_ENV, _UNTOUCHED)
        platform._apply_model_impl("optimum")

    def test_building_a_config_from_the_flag_alone_reaches_the_device(
        self, on_the_other_path
    ):
        """`LLM(...)` builds its config without ever parsing a command line.

        It is the entry point that skips `add_cli_args`, so a wrapper installed
        from there would never see this call, and a run with the flag set would
        stay on the optimum path.
        """
        assert RblnPlatform.device_type == "cpu"

        config = _build(model_impl="vllm")

        assert isinstance(config.additional_config, RBLNConfig)
        assert RblnPlatform.device_type == "rbln"
        assert os.environ[platform.envs.RESOLVED_MODEL_IMPL_ENV] == "vllm"

    def test_legacy_device_tensor_off_requires_unsetting_it(
        self, on_the_other_path, monkeypatch
    ):
        monkeypatch.setenv("VLLM_RBLN_USE_DEVICE_TENSOR", "0")

        with pytest.raises(
            ValueError, match="host-tensor.*Unset VLLM_RBLN_USE_DEVICE_TENSOR"
        ):
            _build(model_impl="vllm")

    @pytest.fixture
    def clean_validation_env(self, monkeypatch):
        from vllm.envs import environment_variables

        for name in tuple(os.environ):
            if name.startswith("VLLM_") and name not in environment_variables:
                monkeypatch.delenv(name)

    def test_legacy_device_tensor_on_warns_under_strict_validation(
        self, on_the_other_path, clean_validation_env, monkeypatch, caplog
    ):
        monkeypatch.setenv("VLLM_RBLN_USE_DEVICE_TENSOR", "1")
        monkeypatch.setattr(platform.logger, "propagate", True)

        config = _build(model_impl="vllm", fail_on_environ_validation=True)

        assert isinstance(config.additional_config, RBLNConfig)
        assert "VLLM_RBLN_USE_DEVICE_TENSOR is deprecated" in caplog.text

    def test_auto_reads_the_model_off_the_engine_args(
        self, clean_validation_env, monkeypatch
    ):
        """The wrapper is the only place `auto` can be handed a model to read.

        Resolution takes the flag and the additional_config as arguments, and
        the model sits on the EngineArgs the wrapper is called on. This one is
        an architecture optimum-rbln runs, and the suite runs on the vllm path.
        """
        from vllm.v1.sample.ops import topk_topp_sampler

        from vllm_rbln.platform import optimum_impl

        monkeypatch.setattr(optimum_impl, "_vllm_config", None)
        monkeypatch.setattr(
            topk_topp_sampler, "apply_top_k_top_p", topk_topp_sampler.apply_top_k_top_p
        )
        monkeypatch.setattr(platform.envs, "INHERITED_MODEL_IMPL", None)
        monkeypatch.delenv("VLLM_RBLN_USE_VLLM_MODEL", raising=False)
        monkeypatch.setenv("VLLM_RBLN_USE_DEVICE_TENSOR", "0")
        monkeypatch.setenv(platform.envs.RESOLVED_MODEL_IMPL_ENV, _UNTOUCHED)
        platform._apply_model_impl("vllm")

        config = _build(max_num_batched_tokens=None, fail_on_environ_validation=True)

        assert isinstance(config.additional_config, OptimumRBLNConfig)
        assert RblnPlatform.device_type == "cpu"

    def test_a_built_config_passed_in_keeps_its_path(self, on_the_other_path):
        """`LLM(additional_config=RBLNConfig(...))` hands in a resolved object.

        The wrapper must read the path off it rather than overwrite it with a
        dict, which would drop every other field the caller set. The class is
        what states the path; nothing here says it a second time.
        """
        given = RBLNConfig(use_w8a8=True)

        config = _build(additional_config=given)

        assert config.additional_config is given
        assert config.additional_config.use_w8a8 is True
        assert RblnPlatform.device_type == "rbln"

    def test_the_write_back_keeps_the_rest_of_additional_config(
        self, on_the_other_path
    ):
        """The flag picks the path and additional_config keeps carrying options.

        The two arrive separately now, so a run that sets both has to end up
        with the path the flag named and every field the dict held.
        """
        config = _build(model_impl="vllm", additional_config={"use_w8a8": True})

        assert isinstance(config.additional_config, RBLNConfig)
        assert config.additional_config.use_w8a8 is True

    def test_a_second_engine_does_not_take_the_first_one_s_path(self, monkeypatch):
        """The published path is for the processes this one spawns.

        Read back here it would let the first engine decide for every one after
        it, and `LLM(...)` built with no path of its own would run on that one
        instead of the default. Both engines are resolved in this process, which
        is where two `LLM(...)` calls in one script build their configs.
        """
        from vllm.engine.arg_utils import EngineArgs

        monkeypatch.setattr(EngineArgs, "create_engine_config", lambda self: None)
        monkeypatch.setattr(
            EngineArgs, "_rbln_model_impl_patched", False, raising=False
        )
        monkeypatch.setattr(platform.envs, "INHERITED_MODEL_IMPL", None)
        monkeypatch.delenv("VLLM_RBLN_USE_VLLM_MODEL", raising=False)
        RblnPlatform._capture_model_impl()

        first = EngineArgs(model=local_model_path(_MODEL), model_impl="vllm")
        EngineArgs.create_engine_config(first)
        assert platform._MODEL_IMPL == "vllm"
        assert first.max_num_batched_tokens == 512

        # Left at `auto`, so the path is the model's own: optimum-rbln runs this
        # architecture, and the first engine's answer is not consulted.
        second = EngineArgs(model=local_model_path(_MODEL))
        EngineArgs.create_engine_config(second)
        assert platform._MODEL_IMPL == "optimum"
        assert second.max_num_batched_tokens is None

    def test_the_upstream_flag_picks_the_path_and_is_handed_back(self):
        """`--model-impl` says which path runs, and upstream never sees that.

        Its own meaning for the value is a different question: `transformers`
        there is vLLM's Transformers backend, which refuses several models
        optimum-rbln supports, and it is asked at config time. Putting the
        default back leaves that resolution exactly as it would have been.
        """
        config = _build(model_impl="vllm")

        assert isinstance(config.additional_config, RBLNConfig)
        assert config.model_config.model_impl == "auto"

    def test_a_ray_actor_is_told_the_path(self):
        """Ray copies a chosen set of names, not the environment.

        The leading underscore keeps the resolved path out of the VLLM_RBLN_*
        namespace, and out of the `VLLM_` prefix Ray copies on. Without the
        platform listing it, an actor would start on the default path and run
        the worker against upstream nobody patched.
        """
        from vllm.ray.ray_env import get_env_vars_to_copy

        copied = get_env_vars_to_copy(
            additional_vars=set(RblnPlatform.additional_env_vars)
        )

        assert platform.envs.RESOLVED_MODEL_IMPL_ENV in copied

    def test_a_bare_string_additional_config_is_left_to_upstream(self):
        """`_MergeAdditionalConfig` keeps the bare string the CLI action takes,
        and `VllmConfig`, which types the field, is what refuses it. Merging the
        path into it first raises a TypeError from an operator instead."""
        with pytest.raises(ValidationError, match="additional_config"):
            _build(additional_config="something")

    def test_creating_the_engine_config_publishes_the_path(self, monkeypatch):
        """The wrapper is the only place the flag and the spawned processes meet.

        It writes the path back into additional_config, so the config that
        reaches a worker states its own path, and publishes it for the entry
        points that run before that config arrives.
        """
        from vllm.engine.arg_utils import EngineArgs

        seen = []
        monkeypatch.setattr(
            EngineArgs,
            "create_engine_config",
            lambda self, *a, **k: seen.append(self.additional_config),
            raising=False,
        )
        monkeypatch.delattr(EngineArgs, "_rbln_model_impl_patched", raising=False)
        monkeypatch.setenv(platform.envs.RESOLVED_MODEL_IMPL_ENV, _UNTOUCHED)
        RblnPlatform._capture_model_impl()

        EngineArgs.create_engine_config(
            SimpleNamespace(
                additional_config={"model_impl": "vllm"},
                model_impl="auto",
                max_num_batched_tokens=None,
            )
        )

        assert seen == [{"model_impl": "vllm"}]
        assert os.environ[platform.envs.RESOLVED_MODEL_IMPL_ENV] == "vllm"
        assert RblnPlatform.device_type == "rbln"

    def test_a_disabled_path_stops_the_config(self, monkeypatch):
        """The wrapper resolves the path, so a disabled one fails here."""
        from vllm.engine.arg_utils import EngineArgs

        monkeypatch.setattr("rebel.get_npu_name", lambda *a, **kw: "RBLN-CA25")
        monkeypatch.setattr(
            EngineArgs, "create_engine_config", lambda self, *a, **k: None
        )
        monkeypatch.delattr(EngineArgs, "_rbln_model_impl_patched", raising=False)
        monkeypatch.setenv(platform.envs.RESOLVED_MODEL_IMPL_ENV, _UNTOUCHED)
        RblnPlatform._capture_model_impl()

        with pytest.raises(ValueError, match="RBLN-CA25"):
            EngineArgs.create_engine_config(
                SimpleNamespace(
                    max_num_batched_tokens=None,
                    additional_config=None,
                    model_impl="vllm",
                )
            )
        assert os.environ[platform.envs.RESOLVED_MODEL_IMPL_ENV] == _UNTOUCHED

    def test_register_ops_applies_no_patch_before_the_path_is_resolved(self):
        import subprocess
        import sys

        probe = (
            "import sys;"
            "from vllm.platforms import current_platform;"
            "import vllm_rbln;"
            "vllm_rbln.register_model();"
            "vllm_rbln.register_ops();"
            "applied = sys.modules.get('vllm_rbln.patches.registry');"
            "print(applied and applied._applied_patch_keys)"
        )
        out = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            env={
                k: v
                for k, v in os.environ.items()
                if not k.startswith("VLLM_RBLN")
                and k != platform.envs.RESOLVED_MODEL_IMPL_ENV
            },
        )
        assert out.returncode == 0, out.stderr[-2000:]
        assert out.stdout.strip().endswith("None"), out.stdout


def test_the_config_hooks_import_without_rebel():
    """A process without rebel-compiler, such as a simulator that runs vLLM on its CPU
    platform with no platform plugin and no torch backend autoload, imports the platform
    and its vllm model path hooks. Blocking ``rebel`` in ``sys.modules`` makes every
    ``import rebel`` fail, as an install without it does."""
    probe = (
        "import sys;"
        "sys.modules['rebel'] = None;"
        "from vllm_rbln.platform import vllm_impl;"
        "print(callable(vllm_impl._wire))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=120,
        env={
            **os.environ,
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
            "VLLM_PLUGINS": "",
            "VLLM_TARGET_DEVICE": "cpu",
        },
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("True"), out.stdout
