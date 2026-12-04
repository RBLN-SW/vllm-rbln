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

"""Count the state block an align-mode Mamba group takes for external tokens."""

from __future__ import annotations

import functools
from collections.abc import Sequence

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

from vllm_rbln.patches import register_patch


@register_patch(
    target=(
        "vllm.v1.core.single_type_kv_cache_manager.MambaManager."
        "get_num_blocks_to_allocate"
    ),
    reason=(
        "In align mode a same-step connector hit takes a state block that the "
        "count folds into the per-step cap, so allocate_slots admits a request "
        "one block short per Mamba group and get_new_blocks raises "
        "(vllm-project/vllm#70742). TODO(vllm-project/vllm#70743): delete once "
        "that fix is released."
    ),
    key="vllm_rbln.patches.mamba_manager.get_num_blocks_to_allocate",
    owner_module="vllm_rbln.patches.mamba_manager",
    build=True,
)
def _build_get_num_blocks_to_allocate():
    original = MambaManager.get_num_blocks_to_allocate

    @functools.wraps(original)
    def get_num_blocks_to_allocate(
        self: MambaManager,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        num_external_blocks = 0
        if (
            self.mamba_cache_mode == "align"
            and total_computed_tokens > num_local_computed_tokens
            and not self.req_to_blocks.get(request_id)
            and not (
                new_computed_blocks
                and new_computed_blocks[-1].block_hash in self.cached_blocks_this_step
            )
        ):
            # Hand the original the blocks the request holds once the hit is
            # adopted: nulls for skipped states, the hits it keeps, and the
            # external state block. Its cap then covers the chunk alone, and
            # the external block is counted on top, as #70743 does. Without a
            # kept hit there is no tail to CoW.
            num_skipped = (total_computed_tokens - 1) // self.block_size
            kept = list(new_computed_blocks[num_skipped:])
            num_held = num_skipped + len(kept)
            num_hit = max(num_held, cdiv(total_computed_tokens, self.block_size))
            num_external_blocks = num_hit - num_held
            new_computed_blocks = [self._null_block] * (num_hit - len(kept)) + kept
            if not kept:
                num_local_computed_tokens -= num_local_computed_tokens % self.block_size
        return num_external_blocks + original(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
        )

    return get_num_blocks_to_allocate
