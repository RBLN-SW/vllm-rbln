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
from torch.nn.parameter import Parameter
from vllm.model_executor.layers.fused_moe import (
    FusedMoEConfig,
    FusedMoEMethodBase,
    RoutedExperts,
)
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ACT,
    WEIGHT,
    CkptCtx,
    KNvfp4Dynamic,
    KNvfp4Static,
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
    Shapes,
)

from vllm_rbln.model_executor.layers.fused_moe.utils import (
    custom_moe_act,
    split_gate_up,
)

_PACKED_FP4_WEIGHT_DTYPE = "float4_e2m1fn"


@register_weight_loader_v2_supported_method
class RBLNModelOptNvFp4LinearMethod(LinearMethodBase):
    """ModelOpt packed NVFP4 linear with 16-bit activations on RBLN."""

    def __init__(self, quant_config: ModelOptNvFp4Config) -> None:
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        group_size = self.quant_config.group_size
        if group_size not in (16, 32) or input_size_per_partition % group_size:
            raise ValueError(
                f"NVFP4 requires complete groups of 16 or 32 per input shard, "
                f"got {input_size_per_partition=} and {group_size=}"
            )
        layer.logical_widths = output_partition_sizes
        shapes = Shapes(output_partition_sizes, input_size_per_partition, params_dtype)
        ctx = CkptCtx(group_size=group_size)
        loader = extra_weight_attrs.get("weight_loader")
        KNvfp4Static().create_weights(layer, WEIGHT, ctx, shapes, loader)
        layer.weight_scale_2.data.fill_(float("nan"))
        # A W4A4 export, or a legacy W4A16 one, includes input_scale. Load it for
        # checkpoint compatibility; group_quant_linear takes the original activation.
        KNvfp4Dynamic().create_weights(layer, ACT, ctx, shapes, loader)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            torch.isnan(layer.weight_scale.float()).any()
            or torch.isnan(layer.weight_scale_2).any()
        ):
            raise ValueError("Missing or invalid ModelOpt NVFP4 weight scales")

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # A fused gate/up projection can have a different global scale per half.
        outputs = []
        offset = 0
        for index, width in enumerate(layer.logical_widths):
            rows = slice(offset, offset + width)
            outputs.append(
                torch.ops.rbln_custom_ops.group_quant_linear(
                    x,
                    layer.weight[rows],
                    layer.weight_scale[rows],
                    group_size=self.quant_config.group_size,
                    weight_scale_2=layer.weight_scale_2[index],
                    bias=None if bias is None else bias[rows],
                    weight_dtype=_PACKED_FP4_WEIGHT_DTYPE,
                )
            )
            offset += width
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)


class RBLNModelOptNvFp4FusedMoE(ModelOptNvFp4FusedMoE):
    """NVFP4 MoE that dequantises through the RBLN group-dequantise custom op."""

    def __init__(
        self, quant_config: ModelOptNvFp4Config, moe_config: FusedMoEConfig
    ) -> None:
        FusedMoEMethodBase.__init__(self, moe_config)
        self.quant_config = quant_config
        self.nvfp4_backend = None
        self.experts_cls = None
        self.use_global_sf = False

        group_size = quant_config.group_size
        if group_size not in (16, 32):
            raise ValueError(
                f"RBLN NVFP4 MoE requires {group_size=} in (16, 32); the packed "
                f"FP4 kernel takes no other group size"
            )

    @property
    def is_monolithic(self) -> bool:
        # Prevent vLLM from trying to initialize modular-kernel plumbing.
        # RBLNMoERunner.forward calls apply() directly.
        return True

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        layer.w13_weight = Parameter(layer.w13_weight.data, requires_grad=False)
        layer.w2_weight = Parameter(layer.w2_weight.data, requires_grad=False)
        layer.w13_weight_scale = Parameter(
            layer.w13_weight_scale.data, requires_grad=False
        )
        layer.w2_weight_scale = Parameter(
            layer.w2_weight_scale.data, requires_grad=False
        )
        layer.w13_weight_scale_2 = Parameter(
            layer.w13_weight_scale_2.data, requires_grad=False
        )
        layer.w2_weight_scale_2 = Parameter(
            layer.w2_weight_scale_2.data, requires_grad=False
        )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        return _nvfp4_moe(layer, x, router_logits, self.quant_config.group_size)

    def apply_monolithic(self, layer, x, router_logits, input_ids=None):
        raise RuntimeError


class RBLNModelOptNvFp4Config(ModelOptNvFp4Config):
    FusedMoEMethodCls = RBLNModelOptNvFp4FusedMoE


class RBLNCompressedTensorsW4A4Nvfp4MoEMethod(CompressedTensorsW4A4Nvfp4MoEMethod):
    """compressed-tensors NVFP4 MoE through the RBLN group-dequantise custom op.

    Upstream's weights and checkpoint names are kept. The activations stay
    unquantized (W4A16) whatever the checkpoint's input scheme, as for
    RBLNModelOptNvFp4FusedMoE.
    """

    def __init__(self, moe: FusedMoEConfig, use_a16: bool) -> None:
        FusedMoEMethodBase.__init__(self, moe)
        self.group_size = 16
        self.use_a16 = use_a16
        self.nvfp4_backend = None
        self.experts_cls = None
        self.use_global_sf = False

    @property
    def is_monolithic(self) -> bool:
        # RBLNMoERunner.forward calls apply() directly.
        return True

    def get_fused_moe_quant_config(self, layer: torch.nn.Module):
        return None

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        # compressed-tensors stores the second-level scale as its reciprocal.
        for w in ("w13", "w2"):
            packed = getattr(layer, f"{w}_weight_packed").data
            global_scale = getattr(layer, f"{w}_weight_global_scale").data
            scale = getattr(layer, f"{w}_weight_scale").data
            for name in ("weight_packed", "weight_global_scale", "input_global_scale"):
                delattr(layer, f"{w}_{name}")
            setattr(layer, f"{w}_weight", Parameter(packed, requires_grad=False))
            setattr(layer, f"{w}_weight_scale", Parameter(scale, requires_grad=False))
            setattr(
                layer,
                f"{w}_weight_scale_2",
                Parameter(1.0 / global_scale, requires_grad=False),
            )

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        **kwargs: object,
    ) -> torch.Tensor:
        return _nvfp4_moe(layer, x, router_logits, self.group_size)

    def apply_monolithic(self, layer, x, router_logits, input_ids=None):
        raise RuntimeError("RBLNMoERunner calls apply(), not apply_monolithic()")


def _nvfp4_moe(
    layer: RoutedExperts,
    x: torch.Tensor,
    masked_routing_weights: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """custom_moe over packed-fp4 experts."""
    orig_shape = x.shape
    num_tokens = orig_shape[:-1].numel()
    hidden_states = x.reshape(num_tokens, -1)

    act = layer.activation
    gate_proj_weight, up_proj_weight = split_gate_up(layer.w13_weight, act)
    gate_proj_scale, up_proj_scale = split_gate_up(layer.w13_weight_scale, act)
    # w13_weight_scale_2: [E, 2] (gate, up), or [E, 1] (up) when non-gated.
    gate_proj_scale_2 = (
        layer.w13_weight_scale_2[:, 0].contiguous() if act.is_gated else None
    )

    out = torch.ops.rbln_custom_ops.custom_moe(
        hidden_states,
        gate_proj_weight,
        up_proj_weight,
        layer.w2_weight,
        masked_routing_weights,
        custom_moe_act(layer.activation),
        gate_proj_scale=gate_proj_scale,
        up_proj_scale=up_proj_scale,
        down_proj_scale=layer.w2_weight_scale,
        group_size=group_size,
        expert_map=layer.expert_map,
        gate_proj_scale_2=gate_proj_scale_2,
        up_proj_scale_2=layer.w13_weight_scale_2[:, -1].contiguous(),
        down_proj_scale_2=layer.w2_weight_scale_2,
        weight_dtype=_PACKED_FP4_WEIGHT_DTYPE,
        swiglu_alpha=layer.swiglu_alpha,
        # 0 is upstream's "no clamp"; custom_moe clamps whenever a limit is given.
        swiglu_limit=layer.swiglu_limit or None,
        swiglu_beta=layer.swiglu_beta,
    )
    return out.reshape(orig_shape)


class RBLNModelOptMixedPrecisionConfig(ModelOptMixedPrecisionConfig):
    """ModelOpt MIXED_PRECISION config for RBLN."""

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            quant_algo = self._resolve_quant_algo(prefix)
            if quant_algo == "NVFP4":
                return RBLNModelOptNvFp4FusedMoE(self.nvfp4_config, layer.moe_config)
            if quant_algo == "W4A16_NVFP4":
                return RBLNModelOptNvFp4FusedMoE(
                    self.w4a16_nvfp4_config, layer.moe_config
                )
        return super().get_quant_method(layer, prefix)
