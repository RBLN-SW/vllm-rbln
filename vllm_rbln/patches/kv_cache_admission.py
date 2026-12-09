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

from collections.abc import Sequence

from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from vllm_rbln.patches import register_patch


@register_patch(
    target=(
        "vllm.v1.core.single_type_kv_cache_manager."
        "SlidingWindowManager.get_num_blocks_to_allocate"
    ),
    reason=(
        "Upstream caps logical positions before accounting for skipped and cached "
        "blocks, undercounting sliding-window demand when admitting requests with "
        "prefix hits. Remove when the pinned vLLM caps additional physical demand "
        "on admission (vllm-project/vllm#69841)."
    ),
    build=True,
)
def _build_sliding_window_admission():
    original = SlidingWindowManager.get_num_blocks_to_allocate

    def get_num_blocks_to_allocate(
        self: SlidingWindowManager,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        cap = (
            self.max_admission_blocks_per_request
            if apply_admission_cap and not self.req_to_blocks.get(request_id)
            else None
        )
        num_blocks = original(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap and cap is None,
            prefill_end=prefill_end,
        )
        if cap is None:
            return num_blocks
        # The temporary copy-on-write block is outside the window reservation.
        copy_on_write = self._has_partial_local_hit(
            new_computed_blocks, num_local_computed_tokens
        )
        return min(num_blocks - copy_on_write, cap) + copy_on_write

    return get_num_blocks_to_allocate
