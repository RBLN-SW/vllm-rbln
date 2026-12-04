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
        "In align mode the count leaves out the block that the inherited "
        "allocate_external_computed_blocks takes for the state at the end of "
        "a connector hit, so allocate_slots admits a request one block short "
        "per Mamba group and get_new_blocks raises. TODO(vllm): delete once "
        "upstream MambaManager counts that block."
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
        num_blocks = original(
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
        if (
            self.mamba_cache_mode != "align"
            or request_id in self.num_cached_block
            or total_computed_tokens <= num_local_computed_tokens
        ):
            return num_blocks
        # add_local_computed_blocks leaves the request this many blocks (nulls
        # for the skipped states, then the hits it keeps); the external
        # allocation fills the rest up to the last computed token.
        num_held = max(
            (total_computed_tokens - 1) // self.block_size, len(new_computed_blocks)
        )
        return num_blocks + max(
            cdiv(total_computed_tokens, self.block_size) - num_held, 0
        )

    return get_num_blocks_to_allocate
