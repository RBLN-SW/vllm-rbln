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


from vllm_rbln.patches.registry import add_registration


@add_registration(
    reason=(
        "Upstream resolves an attention backend through its enum's path, so the "
        "RBLN backends take over FLASH_ATTN, FLASH_ATTN_MLA, GDN_ATTN and MAMBA2 by "
        "path; each module loads only when a layer selects it."
    ),
)
def register_rbln_attention_backends() -> None:
    from vllm.v1.attention.backends.registry import (
        AttentionBackendEnum,
        MambaAttentionBackendEnum,
        register_backend,
    )

    backends = "vllm_rbln.v1.attention.backends"
    register_backend(
        AttentionBackendEnum.FLASH_ATTN,
        f"{backends}.flash_attention.RBLNFlashAttentionBackend",
    )
    register_backend(
        AttentionBackendEnum.FLASH_ATTN_MLA,
        f"{backends}.mla.flashattn_mla.RBLNFlashAttnMLABackend",
    )
    register_backend(
        MambaAttentionBackendEnum.GDN_ATTN,
        f"{backends}.gdn_attn.RBLNGDNAttentionBackend",
        is_mamba=True,
    )
    register_backend(
        MambaAttentionBackendEnum.MAMBA2,
        f"{backends}.mamba2_attn.RBLNMamba2AttentionBackend",
        is_mamba=True,
    )
