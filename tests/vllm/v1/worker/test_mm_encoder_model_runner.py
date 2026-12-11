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

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import ECTransferConfig
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import ECConnectorOutput

import vllm_rbln.v1.worker.model_runner as model_runner_module
from tests.vllm.v1.worker.utils import make_runner_config, schedule_new
from vllm_rbln.v1.kv_cache import RBLNBlockAuxSpec
from vllm_rbln.v1.worker.mm_encoder_model_runner import RBLNMMEncoderModelRunner


def _no_language_model(*args, **kwargs):
    raise AssertionError("the language model ran")


def _encoder_only_config():
    # An EC producer is an encoder-only instance; the config resolves it so.
    config = make_runner_config(
        model="Qwen/Qwen3.5-4B",
        ec_transfer_config=ECTransferConfig(
            ec_connector="RblnECCPUConnector", ec_role="ec_producer"
        ),
    )
    assert config.is_mm_encoder_only
    return config


def _make_runner(make_model_runner, config):
    runner = make_model_runner(
        vllm_config=config,
        layers=("layer.0",),
        # What the engine hands an instance that reports no KV cache spec.
        kv_cache_config=KVCacheConfig(
            num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[]
        ),
        runner_cls=RBLNMMEncoderModelRunner,
    )
    runner._model_forward = _no_language_model
    runner._dummy_sampler_run = _no_language_model
    return runner


@pytest.fixture
def runner(make_model_runner):
    return _make_runner(make_model_runner, _encoder_only_config())


class _ECConnector:
    """Upstream's wrapper, reduced to the output a step reports."""

    loaded = ECConnectorOutput(finished_sending={"loaded"})

    @contextmanager
    def maybe_get_output(self, scheduler_output):
        yield self.loaded

    def no_forward(self, scheduler_output):
        return SimpleNamespace(ec_connector_output=self.loaded)


def test_an_encoder_only_instance_holds_no_kv_cache(runner):
    assert runner.get_kv_cache_spec() == {}


def test_the_language_model_s_aux_caches_are_not_allocated(make_model_runner):
    # The language model's layers stay registered, a block-aux one included.
    config = _encoder_only_config()
    config.compilation_config.static_forward_context["layer.0.ring"] = SimpleNamespace(
        get_aux_cache_spec=lambda c: RBLNBlockAuxSpec("layer.0", (4,), torch.float32),
        bind_kv_cache=lambda cache: None,
    )

    runner = _make_runner(make_model_runner, config)

    assert runner.kv_caches.names == []


def test_a_step_encodes_and_samples_nothing(runner):
    encoded: list[dict[str, list[int]]] = []
    runner.model_state.execute_mm_encoder = encoded.append
    runner.ec_connector = ec = _ECConnector()
    out = schedule_new("a", prompt_token_ids=[[1, 2, 3]], block_ids=[()])
    out.scheduled_encoder_inputs = {"a": [0]}

    output = runner.execute_model(out)

    assert encoded == [{"a": [0]}]
    assert output.req_ids == ["a"]
    assert output.sampled_token_ids == [[]]
    assert output.ec_connector_output is ec.loaded
    assert runner.execute_model_state is None


def test_warm_up_builds_only_the_encoder(runner, monkeypatch):
    cache = SimpleNamespace(config_signature=Mock(), load=Mock(), save=Mock())
    monkeypatch.setattr(model_runner_module, "mega_cache", cache)
    runner.model_state.encoder_graph_manager = manager = Mock(token_budgets=[256])

    runner.warmup_model()

    manager.warmup.assert_called_once_with()
    cache.save.assert_called_once_with(
        runner.model_config.model, cache.config_signature.return_value
    )


def test_a_step_with_no_tokens_reports_the_connectors_without_encoding(runner):
    encoded: list = []
    runner.model_state.execute_mm_encoder = encoded.append
    runner.ec_connector = ec = _ECConnector()

    output = runner.execute_model(schedule_new())

    assert encoded == []
    assert output.ec_connector_output is ec.loaded


def test_a_finished_request_leaves_the_runner(runner):
    runner.model_state.execute_mm_encoder = lambda inputs: None
    runner.ec_connector = _ECConnector()
    runner.execute_model(
        schedule_new("a", prompt_token_ids=[[1, 2, 3]], block_ids=[()])
    )

    runner.execute_model(schedule_new(finished_req_ids={"a"}))

    assert "a" not in runner.req_states.req_id_to_index


def test_a_step_hands_the_encoder_cache_its_input_updates(runner):
    runner.model_state.execute_mm_encoder = lambda inputs: None
    runner.ec_connector = _ECConnector()
    runner.encoder_cache.update_encoder_inputs = update = Mock()
    out = schedule_new("a", prompt_token_ids=[[1, 2, 3]], block_ids=[()])
    out.encoder_input_updates = {"a": {0: None}}

    runner.execute_model(out)

    update.assert_called_once_with("a", {0: None})
