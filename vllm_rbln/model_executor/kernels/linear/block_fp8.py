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
from vllm.model_executor.kernels.linear.scaled_mm import (
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)

from vllm_rbln.logger import init_logger

logger = init_logger(__name__)


class RBLNW8A16BlockFp8LinearKernel(Fp8BlockScaledMMLinearKernel):
    apply_input_quant = False

    @classmethod
    def is_supported(cls, _: int | None = None) -> tuple[bool, str | None]:
        return True, None

    @classmethod
    def check_shape(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        ok, reason = super().can_implement(config)
        if not ok:
            return ok, reason

        weight_group_shape = config.weight_quant_key.scale.group_shape
        block_n = int(weight_group_shape.row)
        block_k = int(weight_group_shape.col)

        if block_n <= 0 or block_k <= 0:
            return False, (
                "RBLN block FP8 linear kernel requires positive block size, "
                f"got ({block_n}, {block_k})."
            )

        _, in_features = config.weight_shape

        if in_features % block_k != 0:
            return False, (
                "RBLN block FP8 linear kernel requires input features to be divisible "
                f"by block_k. got {in_features=}, {block_k=}"
            )

        return True, None

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        ok, reason = cls.check_shape(config)
        if not ok:
            return ok, reason

        from vllm_rbln.config import get_rbln_config

        if get_rbln_config().use_w8a8:
            return False, "RBLN W8A16 block fp8 kernel is off when W8A8 is requested."
        return True, None

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        del As

        # One group_quant_linear over the fp8 weight and its block scales: the
        # compiler runs it as one dense that dequantizes the weight itself.
        _block_n, block_k = [int(v) for v in self.weight_group_shape]
        return torch.ops.rbln_custom_ops.group_quant_linear(
            A, B, self._row_weight_scale(B, Bs, A.dtype), block_k
        )

    def _row_weight_scale(
        self, weight: torch.Tensor, weight_scale: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        # The scale goes per output row, which also covers a ragged last block.
        # It goes in the activation dtype, as the dequantize it replaces used it:
        # a float32 scale would be stored at another precision and shift logits.
        block_n, _block_k = [int(v) for v in self.weight_group_shape]
        scale = weight_scale.repeat_interleave(block_n, dim=0)[: weight.shape[0]]
        return scale.to(dtype)


class RBLNW8A8BlockFp8LinearKernel(RBLNW8A16BlockFp8LinearKernel):
    """W8A8 block FP8 linear for RBLN."""

    @classmethod
    def can_implement(
        cls, config: FP8ScaledMMLinearLayerConfig
    ) -> tuple[bool, str | None]:
        ok, reason = cls.check_shape(config)
        if not ok:
            return ok, reason

        from vllm_rbln.config import get_rbln_config

        if not get_rbln_config().use_w8a8:
            return False, "RBLN W8A8 block fp8 kernel requires --rbln-use-w8a8."
        return True, None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        params = self._get_layer_params(layer)
        weight = params.weight
        weight_scale = (
            params.weight_scale
            if params.weight_scale_inv is None
            else params.weight_scale_inv
        )
        _block_n, block_k = [int(v) for v in self.weight_group_shape]

        # The activation quantized per token group and the fp8 weight go to one
        # group_quant_linear, which the compiler runs as one quantized dense.
        x_q, x_scale = torch.ops.rbln_custom_ops.per_token_group_quant(x, block_k)
        return torch.ops.rbln_custom_ops.group_quant_linear(
            x_q,
            weight,
            self._row_weight_scale(weight, weight_scale, x.dtype),
            block_k,
            bias=bias,
            input_scale=x_scale,
            out_dtype=str(self.config.out_dtype).removeprefix("torch."),
        )
