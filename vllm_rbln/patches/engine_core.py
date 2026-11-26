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
from collections.abc import Callable
from typing import Any

from vllm.config import VllmConfig
from vllm.v1.engine.core import EngineCore

from vllm_rbln.patches import register_patch


@register_patch(
    target="vllm.v1.engine.core.EngineCore.post_step",
    reason=(
        "Skip the post-step draft fetch until a running request holds a sampled "
        "token; is_prefill_chunk alone reads a just-scheduled last chunk as a "
        "decode. The scheduler drops drafts it cannot verify, but under PP the "
        "fetch is a synchronous round-trip to the last stage that stops the "
        "engine refilling batch_queue, so the pipeline runs one microbatch "
        "deep. Each request's first decode step goes unspeculated."
    ),
    key="vllm_rbln.patches.engine_core.post_step",
    owner_module="vllm_rbln.patches.engine_core",
)
def patched_post_step(self: EngineCore, model_executed: bool) -> None:
    if self.check_for_draft_tokens and not self.async_scheduling and model_executed:
        running = self.scheduler.running
        will_verify_drafts = any(
            not request.is_prefill_chunk and request.num_output_tokens > 0
            for request in running
        )
        if running and not will_verify_drafts:
            return
        draft_token_ids = self.model_executor.take_draft_token_ids()
        if draft_token_ids is not None:
            self.scheduler.update_draft_token_ids(draft_token_ids)


@register_patch(
    target="vllm.v1.engine.core.measure_encoder_output_widths",
    reason=(
        "Upstream measures an EC producer's encoder output width by encoding a "
        "dummy item eagerly before the KV cache exists, which on RBLN is an "
        "eager run of minutes or an encoder compile ahead of warm-up. The RBLN "
        "runner already fixes that width at the inputs-embeds size for its "
        "encoder outputs, so record the same value for every modality."
    ),
)
def measure_encoder_output_widths(
    vllm_config: VllmConfig, collective_rpc: Callable[..., list[Any]]
) -> None:
    ec_config = vllm_config.ec_transfer_config
    if ec_config is None or not ec_config.is_ec_producer:
        return
    from vllm.multimodal import MULTIMODAL_REGISTRY

    model_config = vllm_config.model_config
    modalities = MULTIMODAL_REGISTRY.create_processor(
        model_config
    ).info.supported_mm_limits
    ec_config.mm_encoder_output_widths = dict.fromkeys(
        modalities, model_config.get_inputs_embeds_size()
    )
