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

"""DeepSeek-V4's vLLM config hook on RBLN, registered from `patches/models.py`."""

from vllm.model_executor.models.config import DeepseekV4ForCausalLMConfig


class RBLNDeepseekV4Config(DeepseekV4ForCausalLMConfig):
    """RBLN's paged windows require bounded prefix retention, do not support
    KV transfer, and limit speculative lookahead."""

    @classmethod
    def verify_and_update_config(cls, vllm_config) -> None:
        cache = vllm_config.cache_config
        if (
            cache.enable_prefix_caching
            and cache.prefix_cache_retention_interval is None
        ):
            raise ValueError(
                "DeepSeek-V4 prefix_cache_retention_interval must be 0 "
                "or a positive interval; dense retention (None) is "
                "not supported."
            )
        speculative = vllm_config.speculative_config
        if cache.enable_prefix_caching and speculative is not None:
            speculative.disable_eagle_block_drop = True
        if speculative is not None and speculative.num_speculative_tokens > 3:
            raise ValueError(
                "DeepSeek-V4 on RBLN supports at most 3 speculative tokens; "
                "longer verification windows are not supported yet."
            )
        if vllm_config.kv_transfer_config is not None:
            raise ValueError(
                "DeepSeek-V4 KV transfer requires separate capacities and slot "
                "IDs for compressed and window caches; this is not supported "
                "by the RBLN connectors yet."
            )
        super().verify_and_update_config(vllm_config)
