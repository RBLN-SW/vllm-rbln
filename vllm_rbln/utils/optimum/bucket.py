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

import bisect
from functools import cache


@cache
def select_bucket_size(original_batch_size: int, bucket_sizes: tuple) -> int:
    index = bisect.bisect_left(bucket_sizes, original_batch_size)
    return bucket_sizes[index]


def get_sampler_bucket_sizes(max_num_seqs: int) -> list[int]:
    bucket_sizes = [size for size in (1, 2, 4) if size <= max_num_seqs]
    if max_num_seqs >= 8:
        bucket_sizes.extend(range(8, min(max_num_seqs + 1, 256), 8))
    if max_num_seqs >= 256:
        bucket_sizes.extend(range(256, max_num_seqs + 1, 16))
    if max_num_seqs not in bucket_sizes:
        bucket_sizes.append(max_num_seqs)
    return bucket_sizes
