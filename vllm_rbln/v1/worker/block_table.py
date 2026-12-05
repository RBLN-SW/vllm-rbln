# Copyright 2025 Rebellions Inc. All rights reserved.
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
"""Block tables on the request-slot axis, gathered into batch order per step.

Upstream's `gpu/block_table.py` on the host: the RBLN kernels take the table
as a graph input that the runner stages with the rest. The tables hold the KV
cache manager's block ids; the attention metadata maps them to kernel blocks.
"""

import numpy as np
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


class BlockTables:
    def __init__(
        self,
        block_sizes: list[int],
        max_num_reqs: int,
        max_num_blocks_per_group: list[int],
        sliding_window_reach: list[int],
    ) -> None:
        """`sliding_window_reach` is, for a sliding-window group, the tokens
        below a request's first scheduled position that must stay readable,
        and 0 for any other group."""
        self.block_sizes = block_sizes
        self.sliding_window_reach = sliding_window_reach
        # A prefill kernel may address the block after the last one a request
        # holds, so the entries past it must stay the null block.
        self.block_tables = [
            np.full((max_num_reqs, max_num_blocks), NULL_BLOCK_ID, dtype=np.int32)
            for max_num_blocks in max_num_blocks_per_group
        ]
        self.num_blocks = np.zeros((len(block_sizes), max_num_reqs), dtype=np.int32)

    def append_block_ids(
        self,
        req_index: int,
        new_block_ids: tuple[list[int], ...],
        overwrite: bool,
    ) -> None:
        for i, block_ids in enumerate(new_block_ids):
            if overwrite:
                self.block_tables[i][req_index] = NULL_BLOCK_ID
                self.num_blocks[i, req_index] = 0
            start = self.num_blocks[i, req_index]
            end = start + len(block_ids)
            row_capacity = self.block_tables[i].shape[1]
            if end > row_capacity:
                raise RuntimeError(
                    f"Block table write for request {req_index}, group {i} exceeds "
                    f"row capacity ({end} > {row_capacity})"
                )
            self.block_tables[i][req_index, start:end] = block_ids
            self.num_blocks[i, req_index] = end

    def gather_block_tables(
        self,
        idx_mapping_np: np.ndarray,
        num_reqs_padded: int,
        num_computed_tokens: np.ndarray,
    ) -> tuple[np.ndarray, ...]:
        """A [num_reqs_padded, max_num_blocks] table a group, in batch order;
        the padded rows hold only the null block.

        `num_computed_tokens` is indexed like the tables. As upstream, a
        sliding-window group's entries wholly below the window of a request's
        first scheduled token become the null block: the manager may have
        freed and reused them.
        """
        num_reqs = len(idx_mapping_np)
        tables = []
        for block_table, block_size, reach in zip(
            self.block_tables, self.block_sizes, self.sliding_window_reach, strict=True
        ):
            table = np.full(
                (num_reqs_padded, block_table.shape[-1]), NULL_BLOCK_ID, dtype=np.int32
            )
            table[:num_reqs] = block_table[idx_mapping_np]
            if reach > 0:
                first_pos = num_computed_tokens[idx_mapping_np]
                num_null = np.maximum(first_pos - reach, 0) // block_size
                below = np.arange(table.shape[-1]) < num_null[:, None]
                table[:num_reqs][below] = NULL_BLOCK_ID
            tables.append(table)
        return tuple(tables)

    def get_dummy_block_tables(self, num_reqs: int) -> tuple[np.ndarray, ...]:
        """Tables that address only the null block."""
        return tuple(
            np.full((num_reqs, block_table.shape[-1]), NULL_BLOCK_ID, dtype=np.int32)
            for block_table in self.block_tables
        )
