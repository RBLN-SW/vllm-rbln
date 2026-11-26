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

from vllm.v1.attention.backends.registry import (
    AttentionBackendEnum,
    MambaAttentionBackendEnum,
)

from vllm_rbln.patches.attention import register_rbln_attention_backends


def test_the_attention_backends_resolve_to_the_rbln_ones_by_path():
    register_rbln_attention_backends()
    backends = "vllm_rbln.v1.attention.backends"
    assert AttentionBackendEnum.FLASH_ATTN.get_path() == (
        f"{backends}.flash_attention.RBLNFlashAttentionBackend"
    )
    assert AttentionBackendEnum.FLASH_ATTN_MLA.get_path() == (
        f"{backends}.mla.flashattn_mla.RBLNFlashAttnMLABackend"
    )
    assert MambaAttentionBackendEnum.GDN_ATTN.get_class().__name__ == (
        "RBLNGDNAttentionBackend"
    )
