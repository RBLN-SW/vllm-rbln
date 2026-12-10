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
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import vllm.v1.engine.core as engine_core
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.encoder_output_width import (
    get_encoder_output_width,
)
from vllm.v1.engine.core import EngineCore

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.patches.engine_core import patched_post_step


def test_the_patch_is_the_one_installed():
    assert EngineCore.post_step is patched_post_step


def test_a_step_fetches_no_drafts():
    # The drafts come with the step's output instead.
    engine = SimpleNamespace(
        check_for_draft_tokens=True,
        async_scheduling=False,
        model_executor=Mock(),
        scheduler=Mock(),
    )

    patched_post_step(engine, model_executed=True)

    engine.model_executor.take_draft_token_ids.assert_not_called()
    engine.scheduler.update_draft_token_ids.assert_not_called()


def test_an_ec_producer_sizes_transfers_without_encoding():
    config = make_vllm_config(
        model="Qwen/Qwen3.5-4B",
        ec_transfer_config=ECTransferConfig(
            ec_connector="RblnECCPUConnector", ec_role="ec_producer"
        ),
    )

    def encode_on_the_workers(*args, **kwargs):
        raise AssertionError("the width was measured by an encode")

    # The engine's own reference, as EngineCore calls it before the KV cache.
    engine_core.measure_encoder_output_widths(config, encode_on_the_workers)

    width = config.model_config.get_inputs_embeds_size()
    # What the EC CPU scheduler reads to size an item's transfer.
    assert get_encoder_output_width(config, "image") == width
    assert get_encoder_output_width(config, "video") == width
