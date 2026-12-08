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

"""Upstream's quantization hooks, pointed at the RBLN methods in
model_executor/layers/quantization: register_quantization_config replaces a
whole config, LINEAR_METHOD_BUILDERS a ModelOpt linear algo, and the OOT
entries of the linear kernel lists an FP8 block, weight-only FP8, NVFP4 or
wNa16 kernel."""

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
    CompressedTensorsW8A8Fp8MoEMethod,
)
from vllm.model_executor.layers.quantization.modelopt import LINEAR_METHOD_BUILDERS
from vllm.platforms import current_platform

from vllm_rbln.logger import init_logger
from vllm_rbln.model_executor.layers.quantization.deepseek_v4 import (
    RBLNDeepseekV4FP8Config,
)
from vllm_rbln.model_executor.layers.quantization.fp8 import (
    RBLNCompressedTensorsW8A8Fp8MoEMethod,
    RBLNCompressedTensorsW8A16Fp8MoEMethod,
    RBLNFp8Config,
)
from vllm_rbln.model_executor.layers.quantization.inkling2 import (
    RBLNInkling2QuantConfig,
)
from vllm_rbln.model_executor.layers.quantization.modelopt_fp8 import (
    RBLNModelOptFp8LinearMethod,
)
from vllm_rbln.model_executor.layers.quantization.modelopt_mxfp8 import (
    RBLNModelOptMxFp8LinearMethod,
)
from vllm_rbln.model_executor.layers.quantization.mxfp4 import RBLNGptOssMxfp4Config
from vllm_rbln.model_executor.layers.quantization.nvfp4 import (
    RBLNCompressedTensorsW4A4Nvfp4MoEMethod,
    RBLNModelOptMixedPrecisionConfig,
    RBLNModelOptNvFp4Config,
    RBLNModelOptNvFp4LinearMethod,
)
from vllm_rbln.patches.registry import add_registration

logger = init_logger(__name__)


@add_registration(
    reason=(
        "Fp8MoEMethod is no CustomOp to register_oot, and upstream's FP8 MoE "
        "oracle takes no out-of-tree backend yet (its TODO in "
        "fused_moe/oracle/fp8.py), so an Fp8Config whose MoE layers take the "
        "RBLN block-fp8 MoE method replaces 'fp8'; other layers keep upstream's."
    ),
)
def register_rbln_fp8_config() -> None:
    register_quantization_config("fp8")(RBLNFp8Config)


@add_registration(
    reason=(
        "Override the built-in ModelOpt MIXED_PRECISION (modelopt_mixed) config "
        "so NVFP4 routed-expert MoE layers dequantise through the RBLN "
        "group-dequantise custom op instead of the upstream CUDA/Marlin kernels."
    )
)
def register_rbln_modelopt_mixed_config() -> None:
    register_quantization_config("modelopt_mixed")(RBLNModelOptMixedPrecisionConfig)


@add_registration(
    reason=(
        "Override the built-in ModelOpt NVFP4 (modelopt_fp4) config so the "
        "routed experts it quantizes dequantise through the RBLN "
        "group-dequantise custom op instead of the upstream CUDA kernels."
    )
)
def register_rbln_modelopt_fp4_config() -> None:
    register_quantization_config("modelopt_fp4")(RBLNModelOptNvFp4Config)


@add_registration(
    reason=(
        "Override the built-in GPT-OSS MXFP4 quantization config so GPT-OSS "
        "MoE layers use the RBLN MXFP4 custom-op method while preserving "
        "upstream quantization detection and non-MoE fallbacks."
    )
)
def register_rbln_gpt_oss_mxfp4_config() -> None:
    register_quantization_config("gpt_oss_mxfp4")(RBLNGptOssMxfp4Config)


@add_registration(
    reason=(
        "Override the built-in deepseek_v4_fp8 config so the block-FP8 "
        "linears keep their "
        "fp8 weights with a folded bf16 scale (W8A16) and the MXFP4 "
        "experts run through the RBLN op."
    )
)
def register_rbln_deepseek_v4_fp8_config() -> None:
    register_quantization_config("deepseek_v4_fp8")(RBLNDeepseekV4FP8Config)


@add_registration(
    reason=(
        "vLLM before 0.35 does not ship Inkling2's quantization method, which "
        "reads the checkpoint's per-tensor fp8 and NVFP4 split."
    )
)
def register_rbln_inkling2_quant_config() -> None:
    # TODO(vllm>=0.35): upstream registers "inkling2"; replace it as the others.
    register_quantization_config("inkling2")(RBLNInkling2QuantConfig)


class RBLNCompressedTensorsConfig(CompressedTensorsConfig):
    """compressed-tensors config for RBLN."""

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            self._add_fused_moe_to_target_scheme_map()
            scheme = self.get_scheme_dict(layer, f"{prefix}.0.gate_proj")
            if scheme is not None and self._is_nvfp4_format(scheme.get("weights")):
                input_quant = scheme.get("input_activations")
                if input_quant is None or self._is_nvfp4_format(input_quant):
                    return RBLNCompressedTensorsW4A4Nvfp4MoEMethod(
                        layer.moe_config, use_a16=input_quant is None
                    )
            if scheme is not None and scheme.get("input_activations") is None:
                weight_quant = scheme.get("weights")
                # Upstream reads weight-only fp8 experts as wNa16 and rejects
                # their float-quantized format.
                if (
                    self._is_fp8_w8a16(weight_quant, None)
                    and weight_quant.num_bits == 8
                ):
                    return RBLNCompressedTensorsW8A16Fp8MoEMethod(
                        weight_quant, layer.moe_config
                    )
        method = super().get_quant_method(layer, prefix)
        if isinstance(method, CompressedTensorsW8A8Fp8MoEMethod) and method.block_quant:
            return RBLNCompressedTensorsW8A8Fp8MoEMethod(
                method.weight_quant, method.input_quant, layer.moe_config
            )
        return method


@add_registration(
    reason=(
        "Upstream's compressed-tensors fp8 and NVFP4 MoE methods pick among "
        "CUDA/ROCm kernels and have no RBLN backend, and it has no weight-only fp8 "
        "MoE method, so those experts fail at load. Override the built-in "
        "compressed-tensors config so they run through the RBLN custom_moe op; "
        "every other scheme keeps upstream's method."
    )
)
def register_rbln_compressed_tensors_config() -> None:
    register_quantization_config("compressed-tensors")(RBLNCompressedTensorsConfig)


@add_registration(
    reason=(
        "Upstream's generic ModelOptLinearMethod requantises a fused layer's "
        "halves to one max scale, which is lossy and needs an eager fp8 quant "
        "this platform cannot run at load time. LINEAR_METHOD_BUILDERS is "
        "upstream's hook for an algo whose create/process/apply lifecycle "
        "differs; it is read by build_linear_method, which both the plain FP8 "
        "config and the mixed-precision config dispatch through."
    )
)
def register_rbln_modelopt_fp8_linear_method() -> None:
    LINEAR_METHOD_BUILDERS["FP8"] = lambda config, prefix: RBLNModelOptFp8LinearMethod(
        config
    )


@add_registration(
    reason=(
        "vLLM's generic MXFP8 linear method either quantizes activations too "
        "(DeepGEMM W8A8 on CUDA) or dequantizes the weight to bf16 once at "
        "load. RBLN keeps the e4m3 weight and e8m0 block scales as loaded and "
        "dequantizes per 32-element group in the compiled graph (W8A16), so the "
        "weight stays one byte on the device. LINEAR_METHOD_BUILDERS is the "
        "hook build_linear_method reads first."
    )
)
def register_rbln_modelopt_mxfp8_linear_method() -> None:
    LINEAR_METHOD_BUILDERS["MXFP8"] = lambda config, prefix: (
        RBLNModelOptMxFp8LinearMethod()
    )


def _build_nvfp4_linear_method(config, prefix) -> RBLNModelOptNvFp4LinearMethod:
    if not current_platform.is_cr13():
        raise ValueError("ModelOpt NVFP4 linear layers require an RBLN-CR13 target")
    return RBLNModelOptNvFp4LinearMethod(config)


@add_registration(
    reason=(
        "vLLM's generic NVFP4 linear method runs the CUDA cutlass (W4A4) or "
        "Marlin (W4A16) GEMM. RBLN keeps the packed e2m1 weight and both "
        "scales as loaded and dequantizes per group in the compiled graph "
        "(W4A16). LINEAR_METHOD_BUILDERS is the hook build_linear_method "
        "reads first."
    )
)
def register_rbln_modelopt_nvfp4_linear_method() -> None:
    for algo in ("NVFP4", "W4A16_NVFP4"):
        LINEAR_METHOD_BUILDERS[algo] = _build_nvfp4_linear_method


def _register_fp8_block_kernel() -> None:
    from vllm.model_executor.kernels import linear
    from vllm.platforms import PlatformEnum

    from vllm_rbln.model_executor.kernels.linear.block_fp8 import (
        RBLNW8A8BlockFp8LinearKernel,
        RBLNW8A16BlockFp8LinearKernel,
    )

    block_kernels = linear._POSSIBLE_FP8_BLOCK_KERNELS.setdefault(PlatformEnum.OOT, [])
    for kernel_cls in (RBLNW8A16BlockFp8LinearKernel, RBLNW8A8BlockFp8LinearKernel):
        if kernel_cls not in block_kernels:
            block_kernels.insert(0, kernel_cls)


def _register_wfp8a16_linear_kernel() -> None:
    from vllm.model_executor.kernels import linear
    from vllm.platforms import PlatformEnum

    from vllm_rbln.model_executor.kernels.linear.w8a16_fp8 import (
        RBLNW8A16Fp8LinearKernel,
    )

    kernels = linear._POSSIBLE_WFP8A16_KERNELS.setdefault(PlatformEnum.OOT, [])
    if RBLNW8A16Fp8LinearKernel not in kernels:
        kernels.insert(0, RBLNW8A16Fp8LinearKernel)


def _register_nvfp4_linear_kernel() -> None:
    from vllm.model_executor.kernels import linear
    from vllm.platforms import PlatformEnum

    from vllm_rbln.model_executor.kernels.linear.nvfp4.rbln import (
        RBLNNvFp4LinearKernel,
    )

    kernels = linear._POSSIBLE_NVFP4_KERNELS.setdefault(PlatformEnum.OOT, [])
    if RBLNNvFp4LinearKernel not in kernels:
        kernels.insert(0, RBLNNvFp4LinearKernel)


def _register_unpacked_wna16_linear_kernel() -> None:
    from vllm.model_executor.kernels import linear
    from vllm.platforms import PlatformEnum

    from vllm_rbln.model_executor.kernels.linear.mixed_precision.unpacked_wna16 import (
        RBLNUnpackedwNa16LinearKernel,
    )

    kernels = linear._POSSIBLE_KERNELS.setdefault(PlatformEnum.OOT, [])
    if RBLNUnpackedwNa16LinearKernel not in kernels:
        kernels.insert(0, RBLNUnpackedwNa16LinearKernel)

        logger.debug(
            "Registered RBLN unpacked wna16 linear kernel for OOT platform: %s",
            RBLNUnpackedwNa16LinearKernel.__name__,
        )


@add_registration(
    reason=(
        "vLLM picks a linear kernel from a per-platform list, "
        "_POSSIBLE_FP8_BLOCK_KERNELS for block FP8, _POSSIBLE_WFP8A16_KERNELS for "
        "weight-only FP8, _POSSIBLE_NVFP4_KERNELS for NVFP4 and _POSSIBLE_KERNELS "
        "for mixed precision; the RBLN kernels go first under PlatformEnum.OOT."
    )
)
def register_rbln_linear_kernels() -> None:
    _register_fp8_block_kernel()
    _register_wfp8a16_linear_kernel()
    _register_unpacked_wna16_linear_kernel()
    _register_nvfp4_linear_kernel()
