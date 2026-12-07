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

"""Hybrid P/D with an upstream GPU producer: the consumer receives the GPU
engine's KV page format into NPU HBM staging and converts it on device.

`kv_connector_extra_config["gpu_kv_format"]` names the format. On a consumer it
selects the receiving side. On a `kv_producer` it makes this RBLN engine serve
that format, standing in for the GPU engine no test rig here has. Only the pull
connector reads it.
"""

from vllm.config import VllmConfig

GPU_KV_FORMATS = ("flash_attn", "ds_mla", "glm5", "minimax_m3")


def worker_class(base: type, vllm_config: VllmConfig) -> type:
    """`base`, or `base` under the mixin `gpu_kv_format` selects."""
    transfer_config = vllm_config.kv_transfer_config
    assert transfer_config is not None
    kv_format = transfer_config.get_from_extra_config("gpu_kv_format", None)
    if kv_format is None:
        return base
    if kv_format not in GPU_KV_FORMATS:
        raise ValueError(
            f"RBLN NIXL: gpu_kv_format {kv_format!r} is not one of {GPU_KV_FORMATS}"
        )
    produces = transfer_config.kv_role == "kv_producer"
    if kv_format == "glm5":
        from . import glm5

        mixin = glm5.Glm5GpuProducer if produces else glm5.Glm5GpuConsumer
    elif kv_format == "minimax_m3":
        from . import minimax_m3

        mixin = (
            minimax_m3.MinimaxM3GpuProducer
            if produces
            else minimax_m3.MinimaxM3GpuConsumer
        )
    elif kv_format == "ds_mla":
        from . import ds_mla

        mixin = ds_mla.DsMlaGpuProducer if produces else ds_mla.DsMlaGpuConsumer
    else:
        from . import flash_attn

        mixin = (
            flash_attn.FlashAttnGpuProducer
            if produces
            else flash_attn.FlashAttnGpuConsumer
        )
    return type(f"{mixin.__name__}{base.__name__}", (mixin, base), {})
