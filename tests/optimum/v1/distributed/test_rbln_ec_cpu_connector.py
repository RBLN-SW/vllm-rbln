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

import os
import subprocess
import sys
import uuid
from types import SimpleNamespace

import pytest
import torch
import vllm.distributed.ec_transfer.ec_connector.cpu.worker as cpu_worker
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUConnectorMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.factory import ECConnectorFactory

from vllm_rbln.distributed.ec_transfer.ec_connector.rbln_ec_cpu_connector import (
    RblnECCPUConnector,
)

HIDDEN = 4


@pytest.fixture
def connect(monkeypatch):
    """Build worker connectors that share one region, and clean it up."""
    monkeypatch.setattr(cpu_worker, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        cpu_worker, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    instance_id = uuid.uuid4().hex
    connectors = []

    def build(ec_role):
        vllm_config = SimpleNamespace(
            instance_id=instance_id,
            use_v2_model_runner=False,
            parallel_config=SimpleNamespace(
                data_parallel_index=0,
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
                distributed_executor_backend="uni",
            ),
            model_config=SimpleNamespace(
                model="ec-test-model",
                dtype=torch.bfloat16,
                hf_config=SimpleNamespace(),
                get_inputs_embeds_size=lambda: HIDDEN,
            ),
            ec_transfer_config=ECTransferConfig(
                ec_connector="RblnECCPUConnector",
                ec_role=ec_role,
                ec_connector_extra_config={"ec_cpu_bytes": 8 * HIDDEN * 2},
            ),
        )
        connector = RblnECCPUConnector(vllm_config, ECConnectorRole.WORKER)
        connectors.append(connector)
        return connector

    yield build
    for connector in connectors:
        connector.shutdown()


def _step(connector, metadata, run):
    connector.bind_connector_metadata(metadata)
    run()
    connector.get_finished(set())
    connector.clear_connector_metadata()


@pytest.mark.parametrize(
    "width", [2 * HIDDEN, HIDDEN + HIDDEN // 2], ids=["deepstack", "partial-block"]
)
def test_an_output_wider_than_a_block_loads_back_as_is(connect, width):
    producer, consumer = connect("ec_producer"), connect("ec_consumer")
    embeds = torch.arange(3 * width, dtype=torch.bfloat16).reshape(3, width)
    block_ids = [7, 0, 5, 2, 3, 6][: -(-3 * width // HIDDEN)]
    encoder_cache: dict[str, torch.Tensor] = {}

    _step(
        producer,
        ECCPUConnectorMetadata(saves={"img": block_ids}),
        lambda: producer.save_caches({"img": embeds}, "img"),
    )
    _step(
        consumer,
        ECCPUConnectorMetadata(loads={"img": (9, block_ids, (3, width))}),
        lambda: consumer.start_load_caches(encoder_cache),
    )

    assert torch.equal(encoder_cache["img"], embeds)


def test_the_optimum_model_path_registers_the_connector(monkeypatch):
    from vllm.v1.sample.ops import topk_topp_sampler

    from vllm_rbln.platform import optimum_impl

    monkeypatch.setattr(ECConnectorFactory, "_registry", {})
    monkeypatch.setattr(optimum_impl, "_ec_connector_registered", False)
    # Restores what patch_upstream swaps besides.
    monkeypatch.setattr(
        topk_topp_sampler, "apply_top_k_top_p", topk_topp_sampler.apply_top_k_top_p
    )
    # Once from register_ops, then from a second engine's patch_upstream.
    optimum_impl.register_ec_connector()
    optimum_impl.patch_upstream()

    cls = ECConnectorFactory._registry["RblnECCPUConnector"]()
    assert cls is RblnECCPUConnector


def test_register_ops_registers_the_connector_on_an_inherited_optimum_path():
    from vllm_rbln import envs

    probe = (
        "import vllm_rbln;"
        "vllm_rbln.register_ops();"
        "from vllm.distributed.ec_transfer.ec_connector.factory import "
        "ECConnectorFactory;"
        "print(ECConnectorFactory._registry['RblnECCPUConnector']().__name__)"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_RBLN")}
    env[envs.RESOLVED_MODEL_IMPL_ENV] = "optimum"
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, env=env
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("RblnECCPUConnector"), out.stdout
