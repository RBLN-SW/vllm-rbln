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

"""A.X-K1 for the RBLN model runner: upstream's, with RBLN forwards.

Upstream builds the MoE block with no hook to swap it, so once upstream's model
is built, each is made the RBLN class below, as DeepSeek-V3's are. The MLA layer
is the RBLN wrapper upstream builds through the plugin registry, and the MLPs
are AXK1MLP below, which patches/axk1.py puts in upstream's place.
"""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models import AXK1 as axk1

from vllm_rbln.models.deepseek_v2.model import DeepseekV2MoE


class AXK1MLP(torch.nn.Module):
    """Upstream's MLP with gate and up as two linears, not one merged layer."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        is_sequence_parallel: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.gate_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.gate_proj",
        )
        self.up_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=False,
            quant_config=quant_config,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            disable_tp=is_sequence_parallel,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, _ = self.gate_proj(x)
        up, _ = self.up_proj(x)
        x, _ = self.down_proj(F.silu(gate) * up)
        return x


class AXK1MoE(axk1.AXK1MoE):
    # DeepSeek-V3's block under other names: the same routed scale, shared
    # experts and TP all-reduce around the RBLN MoE runner.
    forward = DeepseekV2MoE.forward


class AXK1Model(axk1.AXK1Model):
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Upstream's loader, with AXK1MLP's gate and up loaded under their
        checkpoint names: upstream stacks both into a gate_up_proj AXK1MLP
        does not have. Routed experts keep upstream's expert mapping."""
        params_dict = dict(self.named_parameters())
        loaded_params: set[str] = set()

        def stacked_by_upstream() -> Iterable[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                if name in params_dict and (
                    ".gate_proj." in name or ".up_proj." in name
                ):
                    param = params_dict[name]
                    param.weight_loader(param, loaded_weight)
                    loaded_params.add(name)
                else:
                    yield name, loaded_weight

        loaded_params |= super().load_weights(stacked_by_upstream())
        return loaded_params


class AXK1ForCausalLM(axk1.AXK1ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if not vllm_config.model_config.use_mla:
            raise NotImplementedError("RBLN runs A.X-K1 only through MLA.")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model = self.model
        model.__class__ = AXK1Model
        for layer in model.layers[model.start_layer : model.end_layer]:
            if isinstance(layer.mlp, axk1.AXK1MoE):
                layer.mlp.__class__ = AXK1MoE
