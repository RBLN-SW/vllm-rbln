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

import torch
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    FusedMoEParallelConfig,
    RoutedExperts,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.mxfp4 import (
    GptOssMxfp4Config,
    GptOssMxfp4MoEMethod,
    Mxfp4MoeBackend,
)

from vllm_rbln import envs
from vllm_rbln.logger import init_logger
from vllm_rbln.model_executor.layers.fused_moe.utils import (
    custom_moe_act,
    split_gate_up,
)

logger = init_logger(__name__)

# custom_moe's weight_dtype for fp4 weights: two values a byte in a uint8
# container. The E8M0 (uint8) scales make it MXFP4.
_MXFP4_WEIGHT_DTYPE = "float4_e2m1fn"


class RBLNGptOssMxfp4Config(GptOssMxfp4Config):
    """GPT-OSS MXFP4 quantization config for RBLN.

    This keeps upstream GPT-OSS MXFP4 quantization detection and non-MoE
    fallbacks, but selects the RBLN MoE quantization method for routed experts
    so GPT-OSS MXFP4 MoE layers execute through the RBLN custom op.
    """

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            return RBLNGptOssMxfp4MoEMethod(layer.moe_config)
        return super().get_quant_method(layer, prefix)


class RBLNGptOssMxfp4MoEMethod(GptOssMxfp4MoEMethod):
    def __init__(self, moe: FusedMoEConfig) -> None:
        # Do not call GptOssMxfp4MoEMethod.__init__().
        # It selects upstream CUDA/CPU/XPU MXFP4 backends.
        FusedMoEMethodBase.__init__(self, moe)
        self.mxfp4_backend = Mxfp4MoeBackend.NONE
        self.moe_kernel = None

    @property
    def is_monolithic(self) -> bool:
        # Prevent vLLM from trying to initialize modular-kernel plumbing.
        # RBLNMoERunner.forward calls apply() directly.
        return True

    @property
    def skip_forward_padding(self) -> bool:
        return False

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        hidden_size, intermediate_size_per_partition = super().maybe_roundup_sizes(
            hidden_size,
            intermediate_size_per_partition,
            act_dtype,
            moe_parallel_config,
        )

        if hidden_size % 32 != 0:
            raise ValueError(f"RBLN GPT-OSS MXFP4 requires {hidden_size=} % 32 == 0")
        if intermediate_size_per_partition % 64 != 0:
            raise ValueError(
                "RBLN GPT-OSS MXFp4 requires "
                f"{intermediate_size_per_partition=} % 64 == 0"
            )
        return hidden_size, intermediate_size_per_partition

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        act = layer.activation
        gate_blocks, up_blocks = split_gate_up(layer.w13_weight.data, act)
        gate_scales, up_scales = split_gate_up(layer.w13_weight_scale.data, act)
        self._set_buffer(layer, "gate_proj_blocks", gate_blocks)
        self._set_buffer(layer, "gate_proj_scales", gate_scales)
        self._set_buffer(layer, "up_proj_blocks", up_blocks)
        self._set_buffer(layer, "up_proj_scales", up_scales)

        if not hasattr(layer, "w13_bias") or not hasattr(layer, "w2_bias"):
            raise NotImplementedError("RBLN GPT-OSS MXFP4 requires MoE bias tensors")

        gate_bias, up_bias = split_gate_up(layer.w13_bias.data, act)
        self._set_buffer(layer, "gate_proj_bias", gate_bias)
        self._set_buffer(layer, "up_proj_bias", up_bias)
        self._set_buffer(layer, "down_proj_blocks", layer.w2_weight.data)
        self._set_buffer(layer, "down_proj_scales", layer.w2_weight_scale.data)
        self._set_buffer(layer, "down_proj_bias", layer.w2_bias.data)

    @staticmethod
    def _set_buffer(layer: torch.nn.Module, name: str, value: torch.Tensor) -> None:
        if name in layer._buffers:
            layer._buffers[name] = value
        else:
            layer.register_buffer(name, value)

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return None

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
        # router_logits is now pre-computed masked_routing_weights
        # (topk + softmax already done in fused_moe_forward_rbln)
        orig_shape = x.shape
        num_tokens = orig_shape[:-1].numel()
        hidden_states = x.reshape(num_tokens, -1)
        masked_routing_weights = router_logits

        if envs.VLLM_RBLN_USE_NESTED_COMPILE_REGION is not False:
            # Pass each shared base into the region once; form its views inside.
            act = layer.activation
            gate_blocks, up_blocks = split_gate_up(layer.w13_weight, act)
            gate_scales, up_scales = split_gate_up(layer.w13_weight_scale, act)
            gate_bias, up_bias = split_gate_up(layer.w13_bias, act)
        else:
            gate_blocks, up_blocks = layer.gate_proj_blocks, layer.up_proj_blocks
            gate_scales, up_scales = layer.gate_proj_scales, layer.up_proj_scales
            gate_bias, up_bias = layer.gate_proj_bias, layer.up_proj_bias

        out = torch.ops.rbln_custom_ops.custom_moe(
            hidden_states,
            gate_blocks,
            up_blocks,
            layer.down_proj_blocks,
            masked_routing_weights,
            custom_moe_act(layer.activation),
            gate_proj_scale=gate_scales,
            up_proj_scale=up_scales,
            down_proj_scale=layer.down_proj_scales,
            weight_dtype=_MXFP4_WEIGHT_DTYPE,
            gate_proj_bias=gate_bias,
            up_proj_bias=up_bias,
            down_proj_bias=layer.down_proj_bias,
            # None reads SwiGLU-OAI's gpt-oss values (1.702 / 7.0 / 1.0) in the op.
            swiglu_alpha=layer.swiglu_alpha,
            swiglu_limit=layer.swiglu_limit or None,
            swiglu_beta=layer.swiglu_beta,
            expert_map=layer.expert_map,
        )
        return out.reshape(orig_shape)

    def apply_monolithic(self, layer, x, router_logits, input_ids=None):
        raise RuntimeError
