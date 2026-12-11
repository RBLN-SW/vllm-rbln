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
"""Fixtures the vision-encoder tests share."""

from unittest.mock import Mock

import pytest
import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager


@pytest.fixture
def vision_tower(tmp_path):
    """Build an upstream vision tower under a one-rank model-parallel group,
    in fp32 with small random weights."""
    with set_current_vllm_config(make_vllm_config()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path}/dist",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)

        def build(make_tower):
            torch.manual_seed(0)
            tower = make_tower().float()
            for param in tower.parameters():
                param.data.normal_(0, 0.05)
            return tower

        try:
            yield build
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.fixture
def encoder_graph_manager():
    """The RBLN model class over `visual` under its encoder graph manager,
    with the given token budgets; `compile_fn` wraps each encoder."""

    def make(model_cls, visual, budgets, compile_fn=Mock) -> RBLNEncoderGraphManager:
        model = model_cls.__new__(model_cls)
        torch.nn.Module.__init__(model)
        model.visual = visual
        manager = RBLNEncoderGraphManager(model, budgets, visual.device)
        manager.compile(lambda encoder: compile_fn(wraps=encoder))
        return manager

    return make
