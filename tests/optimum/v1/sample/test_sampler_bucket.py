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
import pytest

from vllm_rbln.utils.optimum.bucket import get_sampler_bucket_sizes


@pytest.mark.parametrize(
    "num_seqs, expected_bucket_sizes",
    [
        pytest.param(1, [1], id="1_seq"),
        pytest.param(2, [1, 2], id="2_seq"),
        pytest.param(16, [1, 2, 4, 8, 16], id="16_seq"),
        pytest.param(17, [1, 2, 4, 8, 16, 17], id="17_seq"),
        pytest.param(61, [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 61], id="61_seq"),
        # Powers of two to 16, then step 8 to 256, then step 16 to 512, and
        # a non-bucket max_num_seqs is appended as its own final bucket.
        pytest.param(
            512,
            [1, 2, 4, 8, *range(16, 257, 8), *range(272, 513, 16)],
            id="512_seq",
        ),
        pytest.param(
            515,
            [1, 2, 4, 8, *range(16, 257, 8), *range(272, 513, 16), 515],
            id="515_seq",
        ),
    ],
)
def test_get_bucket_sizes(num_seqs: int, expected_bucket_sizes: list[int]):
    assert get_sampler_bucket_sizes(num_seqs) == expected_bucket_sizes
