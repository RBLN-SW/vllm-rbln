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

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm_rbln.v1.sample.rbln_rejection_sampler import RBLNRejectionSampler
    from vllm_rbln.v1.sample.rbln_sampler import WARM_UP_CONFIGS, RBLNSampler

__all__ = [
    "RBLNRejectionSampler",
    "WARM_UP_CONFIGS",
    "RBLNSampler",
]


# Temporary during the vLLM 0.34 upgrade: defer imports of the legacy sampler.
def __getattr__(name: str):
    if name == "RBLNRejectionSampler":
        from .rbln_rejection_sampler import RBLNRejectionSampler

        return RBLNRejectionSampler
    if name in ("RBLNSampler", "WARM_UP_CONFIGS"):
        from . import rbln_sampler

        return getattr(rbln_sampler, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
