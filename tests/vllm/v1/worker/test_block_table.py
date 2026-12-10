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

from types import SimpleNamespace

import numpy as np
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_rbln.v1.worker.attn_utils import map_to_kernel_block_table
from vllm_rbln.v1.worker.block_table import BlockTables


def _tables(max_num_reqs: int, max_num_blocks: int) -> BlockTables:
    """One full-attention group of 16-token blocks."""
    return BlockTables([16], max_num_reqs, [max_num_blocks], [0])


def test_appended_blocks_follow_the_ones_a_request_holds():
    tables = _tables(max_num_reqs=2, max_num_blocks=4)
    tables.append_block_ids(0, ([5, 6],), overwrite=True)
    tables.append_block_ids(0, ([9],), overwrite=False)
    (table,) = tables.gather_block_tables(np.array([0]), 1, np.zeros(4, np.int32))
    assert table[0].tolist() == [5, 6, 9, NULL_BLOCK_ID]


def test_a_reused_slot_drops_the_blocks_of_its_last_request():
    # A prefill kernel may address the block after the last one a request
    # holds, so a stale id there would be read as this request's.
    tables = _tables(max_num_reqs=1, max_num_blocks=4)
    tables.append_block_ids(0, ([5, 6, 7],), overwrite=True)
    tables.append_block_ids(0, ([8],), overwrite=True)
    (table,) = tables.gather_block_tables(np.array([0]), 1, np.zeros(4, np.int32))
    assert table[0].tolist() == [8, NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID]


def test_the_gathered_table_is_in_batch_order_with_null_padding_rows():
    tables = _tables(max_num_reqs=3, max_num_blocks=2)
    tables.append_block_ids(0, ([1],), overwrite=True)
    tables.append_block_ids(2, ([3],), overwrite=True)
    (table,) = tables.gather_block_tables(np.array([2, 0]), 4, np.zeros(4, np.int32))
    assert table[:, 0].tolist() == [3, 1, NULL_BLOCK_ID, NULL_BLOCK_ID]


def test_a_sliding_window_group_nulls_the_blocks_below_its_window():
    # 16-token blocks, a 32-token reach: a request whose first scheduled token
    # is at 70 can read back to 38, so blocks 0 and 1 (tokens 0-31) are null.
    tables = BlockTables([16, 16], 1, [8, 8], [0, 32])
    tables.append_block_ids(0, ([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]), overwrite=True)
    full, swa = tables.gather_block_tables(np.array([0]), 1, np.array([70]))
    assert full[0, :5].tolist() == [1, 2, 3, 4, 5]
    assert swa[0, :5].tolist() == [NULL_BLOCK_ID, NULL_BLOCK_ID, 8, 9, 10]


def test_a_kernel_block_table_keeps_null_entries_null():
    group = SimpleNamespace(
        kernel_block_size=4,
        kernel_block_stride=0,
        kv_cache_spec=SimpleNamespace(block_size=16),
    )
    table = np.array([[2, 3, NULL_BLOCK_ID]], dtype=np.int32)
    assert map_to_kernel_block_table(table, group)[0].tolist() == [
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        *[NULL_BLOCK_ID] * 4,
    ]
