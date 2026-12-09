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

from vllm.distributed.kv_events import MEDIUM_GPU
from vllm.v1.core.block_pool import BlockHashToBlockMap, BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock


class RBLNBlockHashToBlockMap(BlockHashToBlockMap):
    def get_one_block(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        block_ids = self._dup_ids.get(key)
        if block_ids is None:
            return None
        # The newest block belongs to the current request.
        newest_first = reversed(block_ids)
        next(newest_first)
        return self._blocks[next(newest_first)]


class RBLNBlockPool(BlockPool):
    def __init__(
        self,
        num_gpu_blocks: int,
        enable_caching: bool,
        hash_block_size: int,
        enable_kv_cache_events: bool = False,
        metrics_collector: KVCacheMetricsCollector | None = None,
        is_encoder_decoder: bool = False,
        medium: str = MEDIUM_GPU,
    ):
        super().__init__(
            num_gpu_blocks=num_gpu_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            medium=medium,
        )
        self.cached_block_hash_to_block = RBLNBlockHashToBlockMap(self.blocks)

        # Encoder-decoder models (e.g. Whisper) need a scratch block that the
        # decoder runtime can write into for padded slots. Reserve the last
        # block by removing it from the free queue so it is never handed out
        # to a real request.
        self.dummy_block: KVCacheBlock | None = None
        if is_encoder_decoder:
            assert num_gpu_blocks >= 2, (
                "Encoder-decoder models require at least 2 blocks "
                "(1 null block + 1 dummy block)."
            )
            self.dummy_block = self.blocks[num_gpu_blocks - 1]
            self.free_block_queue.remove(self.dummy_block)
