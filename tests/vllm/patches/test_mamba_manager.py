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

"""allocate_slots admits a connector hit on align-mode Mamba groups only when
the pool holds every block it takes.

Real KVCacheManager on CPU block bookkeeping; no model or device.
"""

import pytest
import torch
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import MambaSpec

from tests.vllm.v1.core.utils import (
    full_attention_spec,
    make_kv_cache_config,
    make_request,
)

BLOCK_SIZE = 16
PROMPT_LEN = 8 * BLOCK_SIZE
NUM_SPEC = 1


def _manager(num_mamba_groups: int, num_blocks: int = 200) -> KVCacheManager:
    mamba = MambaSpec(
        block_size=BLOCK_SIZE,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=NUM_SPEC,
    )
    # Mamba groups first, so the attention group allocates last and is the
    # one left short, as in the Qwen GDN models.
    config = make_kv_cache_config(
        [mamba] * num_mamba_groups + [full_attention_spec(BLOCK_SIZE)], num_blocks
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
    )


def _allocate(manager: KVCacheManager, num_external_tokens: int, num_new_tokens: int):
    request = make_request("r", list(range(PROMPT_LEN)), BLOCK_SIZE)
    return manager.allocate_slots(
        request,
        num_new_tokens,
        num_external_computed_tokens=num_external_tokens,
        num_lookahead_tokens=NUM_SPEC,
        delay_cache_blocks=True,
    )


def _blocks_taken(
    num_mamba_groups: int, num_external_tokens: int, num_new_tokens: int
) -> int:
    manager = _manager(num_mamba_groups)
    free = manager.block_pool.get_num_free_blocks()
    assert _allocate(manager, num_external_tokens, num_new_tokens) is not None
    return free - manager.block_pool.get_num_free_blocks()


def _manager_with_free_blocks(num_mamba_groups: int, num_free: int) -> KVCacheManager:
    manager = _manager(num_mamba_groups)
    pool = manager.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks() - num_free)
    return manager


@pytest.mark.parametrize("num_mamba_groups", [1, 3])
@pytest.mark.parametrize(
    ("num_external_tokens", "num_new_tokens"),
    [
        # The chunk crosses into a block past the hit: the hit's state block
        # comes on top of the chunk's own.
        (64, 64),
        (69, 59),
        (64, 1),
        # An async load step, and a chunk that ends inside the hit's last
        # block: no block on top, so none may be counted either.
        (64, 0),
        (70, 2),
    ],
)
class TestConnectorHit:
    def test_one_block_short_is_not_admitted(
        self, num_mamba_groups, num_external_tokens, num_new_tokens
    ):
        needed = _blocks_taken(num_mamba_groups, num_external_tokens, num_new_tokens)
        manager = _manager_with_free_blocks(num_mamba_groups, needed - 1)

        assert _allocate(manager, num_external_tokens, num_new_tokens) is None
        assert manager.block_pool.get_num_free_blocks() == needed - 1

    def test_exactly_enough_blocks_is_admitted(
        self, num_mamba_groups, num_external_tokens, num_new_tokens
    ):
        needed = _blocks_taken(num_mamba_groups, num_external_tokens, num_new_tokens)
        manager = _manager_with_free_blocks(num_mamba_groups, needed)

        assert _allocate(manager, num_external_tokens, num_new_tokens) is not None
        assert manager.block_pool.get_num_free_blocks() == 0


def _seeded_manager(num_mamba_groups: int, num_local_tokens: int) -> KVCacheManager:
    manager = _manager(num_mamba_groups)
    donor = make_request(
        "d",
        list(range(num_local_tokens)) + [-1] * (PROMPT_LEN - num_local_tokens),
        BLOCK_SIZE,
    )
    assert (
        manager.allocate_slots(donor, num_local_tokens, num_lookahead_tokens=NUM_SPEC)
        is not None
    )
    manager.free(donor)
    # Mamba refuses a hit on a state cached in the current step.
    manager.new_step_starts()
    return manager


def _allocate_after_local_hit(
    manager: KVCacheManager, num_external_tokens: int, num_new_tokens: int
):
    request = make_request("r", list(range(PROMPT_LEN)), BLOCK_SIZE)
    blocks, num_local_tokens, _ = manager.get_computed_blocks(request)
    assert num_local_tokens > 0
    return manager.allocate_slots(
        request,
        num_new_tokens,
        num_new_computed_tokens=num_local_tokens,
        new_computed_blocks=blocks,
        num_external_computed_tokens=num_external_tokens,
        num_lookahead_tokens=NUM_SPEC,
        delay_cache_blocks=True,
    )


@pytest.mark.parametrize("num_mamba_groups", [1, 3])
@pytest.mark.parametrize(
    ("num_local_tokens", "num_external_tokens", "num_new_tokens"),
    [(32, 32, 64), (32, 32, 0), (32, 37, 1), (48, 16, 16)],
)
def test_a_connector_hit_past_a_local_hit_is_admitted_on_exactly_enough_blocks(
    num_mamba_groups, num_local_tokens, num_external_tokens, num_new_tokens
):
    # The local hit's state blocks before the external hit's last state are
    # nulled, so they take no block.
    manager = _seeded_manager(num_mamba_groups, num_local_tokens)
    free = manager.block_pool.get_num_free_blocks()
    assert (
        _allocate_after_local_hit(manager, num_external_tokens, num_new_tokens)
        is not None
    )
    needed = free - manager.block_pool.get_num_free_blocks()

    for num_free, admitted in ((needed - 1, False), (needed, True)):
        manager = _seeded_manager(num_mamba_groups, num_local_tokens)
        manager.block_pool.get_new_blocks(
            manager.block_pool.get_num_free_blocks() - num_free
        )
        result = _allocate_after_local_hit(manager, num_external_tokens, num_new_tokens)
        assert (result is not None) == admitted
