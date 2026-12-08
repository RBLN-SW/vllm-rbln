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

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers.feature_extraction_utils import BatchFeature
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.distributed.utils import get_pp_indices
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.utils import maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (
    ProcessorInputs,
    PromptReplacement,
    PromptUpdate,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

import vllm_rbln.utils as rbln_utils
from vllm_rbln.logger import init_logger
from vllm_rbln.model_executor.layers.quantization.inkling2 import (
    RBLNInkling2QuantConfig,
)
from vllm_rbln.model_executor.models.inkling import (
    RBLNInklingConvRing,
    RBLNInklingKVCache,
)
from vllm_rbln.model_executor.models.interfaces import SupportsRBLNMultiModal
from vllm_rbln.patches.inkling2.processing import (
    IMAGE_MARKER_ID,
    IMAGE_PAD_ID,
    IMAGE_PLACEHOLDER,
    PATCH_SIZE,
    Inkling2DummyInputsBuilder,
    Inkling2MultiModalProcessor,
    Inkling2ProcessingInfo,
)
from vllm_rbln.platform import RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS

logger = init_logger(__name__)

_LOOP_STREAMS = ("attn", "k", "v", "mlp")
_PACKED_FP4 = "float4_e2m1fn"
_MASKED = -30000.0


def _l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    x = x.float()
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x * (threshold / (norm + 1e-6)).clamp(max=1.0)


def _unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def _attn_res(
    blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor
) -> torch.Tensor:
    states = torch.stack([b.float() for b in (*blocks, partial)], dim=-2)
    states = _unweighted_rms_norm(states, 1e-6)
    logits = torch.matmul(states, query.t()) * query.shape[-1] ** -0.5
    weights = torch.softmax(logits, dim=-2)
    return torch.matmul(weights.transpose(-1, -2), states)


def _heads_first(t: torch.Tensor, n: int, g: int) -> torch.Tensor:
    """[B, L, n * g, X] -> [B, n, g, L, X], the attention kernels' layout."""
    batch, seq_len = t.shape[:2]
    t = t.reshape(batch, seq_len, n, g, t.shape[-1])
    return t.permute(0, 2, 3, 1, 4).contiguous()


def _linear(in_size: int, out_size: int, prefix: str) -> ReplicatedLinear:
    return ReplicatedLinear(in_size, out_size, bias=False, prefix=prefix)


class RBLNInkling2MessageGate(nn.Module):
    def __init__(self, hidden_size: int, rank: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.down = nn.Parameter(torch.empty(rank, 2 * hidden_size))
        self.gain = nn.Parameter(torch.empty(hidden_size, rank))
        self.forget = nn.Parameter(torch.empty(hidden_size, rank))

    def forward(self, dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        pair = torch.cat(
            [
                _unweighted_rms_norm(dest, self.eps),
                _unweighted_rms_norm(message, self.eps),
            ],
            dim=-1,
        )
        hidden = F.linear(pair.to(self.down.dtype), self.down).float()
        forget = torch.tanh(F.linear(hidden, self.forget.float()))
        gain = torch.tanh(F.linear(hidden, self.gain.float()))
        return (1.0 - forget) * dest + gain * message


class RBLNInkling2StreamConv(nn.Module):
    def __init__(
        self, channels: int, kernel_size: int, owners: list[str], prefix: str
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, kernel_size))
        self.rings = nn.ModuleList(
            RBLNInklingConvRing(f"{owner}.{prefix}", owner, 1, channels, kernel_size)
            for owner in owners
        )
        self.scale = (kernel_size + 1) ** -0.5

    def forward(self, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
        out = self.rings[pass_idx].conv([x], [self.weight])[:, :, 0]
        return ((x.float() + out) * self.scale).to(x.dtype)


class RBLNInkling2Attention(nn.Module):
    def __init__(
        self, config, layer_id: int, is_local: bool, owners: list[str], prefix: str
    ) -> None:
        super().__init__()
        if is_local:
            num_heads = config.swa_num_attention_heads
            num_kv_heads = config.swa_num_key_value_heads
            head_dim = config.swa_head_dim
        else:
            num_heads = config.num_attention_heads
            num_kv_heads = config.num_key_value_heads
            head_dim = config.head_dim
        hidden = config.hidden_size
        kernel_size = config.sconv_kernel_size
        kv_size = num_kv_heads * head_dim
        self.is_local = is_local
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.kernel_size = kernel_size
        self.extent = config.sliding_window_size if is_local else config.rel_extent
        self.qk_clip = config.qk_l2_clip_threshold
        self.rel_clip = config.rel_l2_clip_threshold
        self.eps = config.rms_norm_eps
        self.log_scaling = None
        if not is_local:
            self.log_scaling = (config.log_scaling_alpha, config.log_scaling_n_floor)

        self.q_proj = _linear(hidden, num_heads * head_dim, f"{prefix}.q_proj")
        self.k_proj = _linear(hidden, kv_size, f"{prefix}.k_proj")
        self.v_proj = _linear(hidden, kv_size, f"{prefix}.v_proj")
        self.r_proj = _linear(hidden, num_heads * config.d_rel, f"{prefix}.r_proj")
        self.gate_proj = _linear(hidden, num_heads * head_dim, f"{prefix}.gate_proj")
        self.sink_proj = _linear(hidden, num_heads, f"{prefix}.sink_proj")
        self.o_proj = _linear(num_heads * head_dim, hidden, f"{prefix}.o_proj")
        self.q_scale = nn.Parameter(torch.empty(num_heads, head_dim))
        self.rel_scale = nn.Parameter(torch.empty(num_heads, config.d_rel))
        # Reversed along the distance at load time, the order rel_bias takes.
        self.rel_proj = nn.Parameter(torch.empty(config.d_rel, self.extent))
        if is_local:
            self.k_sconv = nn.Parameter(torch.empty(kv_size, kernel_size))
            self.v_sconv = nn.Parameter(torch.empty(kv_size, kernel_size))
            num_ring_inputs = 2
        else:
            # Tap `lag` weights the token `lag` steps back (0 is the current one).
            self.k_static = nn.Parameter(torch.empty(kernel_size, kv_size))
            self.v_static = nn.Parameter(torch.empty(kernel_size, kv_size))
            taps = num_kv_heads * kernel_size
            self.k_tap_proj = _linear(hidden, taps, f"{prefix}.k_tap_proj")
            self.v_tap_proj = _linear(hidden, taps, f"{prefix}.v_tap_proj")
            # kda_conv with one-hot taps reads back the K - 1 earlier tokens.
            lags = torch.zeros(kernel_size - 1, kv_size, kernel_size)
            for lag in range(1, kernel_size):
                lags[lag - 1, :, kernel_size - 1 - lag] = 1.0
            self.register_buffer("lag_taps", lags, persistent=False)
            num_ring_inputs = 2 * (kernel_size - 1)
        self.kv_caches = nn.ModuleList(
            RBLNInklingKVCache(
                owner, num_kv_heads, head_dim, self.extent if is_local else None
            )
            for owner in owners
        )
        self.kv_rings = nn.ModuleList(
            RBLNInklingConvRing(
                f"{owner}.kv_ring", owner, num_ring_inputs, kv_size, kernel_size
            )
            for owner in owners
        )
        self.scale = torch.tensor(
            head_dim**-0.5,
            dtype=torch.float32,
            device=get_current_vllm_config().device_config.device,
        )

    def _tau(self, positions: torch.Tensor) -> torch.Tensor:
        assert self.log_scaling is not None
        alpha, n_floor = self.log_scaling
        return 1.0 + alpha * torch.log(
            ((positions + 1).float() / n_floor).clamp(min=1.0)
        )

    def _short_convs(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        pass_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ring = self.kv_rings[pass_idx]
        if self.is_local:
            out = ring.conv([k, v], [self.k_sconv, self.v_sconv])
            scale = (self.kernel_size + 1) ** -0.5
            return (
                ((k.float() + out[:, :, 0]) * scale).to(k.dtype),
                ((v.float() + out[:, :, 1]) * scale).to(v.dtype),
            )
        width = self.kernel_size - 1
        lagged = ring.conv([k] * width + [v] * width, [*self.lag_taps] * 2)
        results = []
        for i, (x, static, tap_proj, xin) in enumerate(
            (
                (k, self.k_static, self.k_tap_proj, xk),
                (v, self.v_static, self.v_tap_proj, xv),
            )
        ):
            batch, seq_len, channels = x.shape
            # windows[..., lag]: the token `lag` steps back, [B, T, C, K].
            windows = torch.stack(
                [x.float(), *lagged[:, :, i * width : (i + 1) * width].unbind(2)],
                dim=-1,
            )
            taps, _ = tap_proj(xin)
            taps = taps.float().view(batch, seq_len, self.num_kv_heads, 1, -1)
            weights = (
                static.float().t().reshape(self.num_kv_heads, -1, self.kernel_size)
            )
            weights = (weights + taps).reshape(batch, seq_len, channels, -1)
            out = (windows * weights).sum(-1)
            out = (out + x.float()) * (2 * self.kernel_size + 1) ** -0.5
            results.append(out.to(x.dtype))
        return results[0], results[1]

    def forward(
        self,
        positions: torch.Tensor,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        pass_idx: int,
    ) -> torch.Tensor:
        batch, seq_len, _ = xq.shape
        heads, kv_heads, dim = self.num_heads, self.num_kv_heads, self.head_dim
        groups = heads // kv_heads

        q, _ = self.q_proj(xq)
        k, _ = self.k_proj(xk)
        v, _ = self.v_proj(xv)
        r, _ = self.r_proj(xq)
        k, v = self._short_convs(k, v, xk, xv, pass_idx)
        q = _l2_clip(
            q.view(batch, seq_len, heads, dim) * self.q_scale.float(), self.qk_clip
        )
        r = r.float().view(batch, seq_len, heads, -1) * self.rel_scale.float()
        # The per-head clip factor and tau scale the extent-wide bias, each on
        # its own: a broadcast over a lane-short last axis, or a product of two
        # such operands, leaves the device.
        r_norm = torch.linalg.vector_norm(r, dim=-1, keepdim=True)
        r_factor = (self.rel_clip / (r_norm + 1e-6)).clamp(max=1.0)
        rel = torch.matmul(r.to(xq.dtype), self.rel_proj).float() * r_factor
        q = q.to(xq.dtype)
        if self.log_scaling is not None:
            tau = self._tau(positions)[..., None, None]
            q = (q.float() * tau).to(xq.dtype)
            rel = rel * tau
        rel = rel.to(xq.dtype)
        k = _l2_clip(k.view(batch, seq_len, kv_heads, dim), self.qk_clip).to(xq.dtype)
        v = _unweighted_rms_norm(v.view(batch, seq_len, kv_heads, dim), self.eps)
        v = v.to(xq.dtype)
        sinks, _ = self.sink_proj(xq)

        cache = self.kv_caches[pass_idx]
        kv_cache, metadata = cache.inputs()
        block_tables = metadata.block_tables
        if block_tables.dim() == 1:
            block_tables = block_tables[None]
        args = (
            _heads_first(q, kv_heads, groups),
            _heads_first(k, kv_heads, 1),
            _heads_first(v, kv_heads, 1),
            kv_cache,
            metadata.seq_lens,
            self.scale,
            block_tables,
        )
        extra = {
            "is_prompt_sorted": metadata.is_prompt_sorted,
            "rel_bias": _heads_first(rel, kv_heads, groups),
            "sinks": _heads_first(sinks[..., None], kv_heads, groups),
            "cache_dtype": cache.cache_dtype,
        }
        if self.is_local:
            out = torch.ops.rbln_custom_ops.sliding_window_attention_v1(
                *args, self.extent, **extra
            )
        else:
            out = torch.ops.rbln_custom_ops.gqa(
                *args, null_block_id=NULL_BLOCK_ID, **extra
            )
        out = out.view(batch, heads, seq_len, dim).transpose(1, 2)
        out = out.reshape(batch, seq_len, heads * dim)
        gate, _ = self.gate_proj(xq)
        out = (out.float() * torch.sigmoid(gate.float())).to(xq.dtype)
        out, _ = self.o_proj(out)
        return out


class RBLNInkling2MoE(nn.Module):
    def __init__(self, config, mxfp8: bool) -> None:
        super().__init__()
        if config.n_shared_experts:
            raise NotImplementedError("Inkling2 on RBLN expects no shared experts")
        experts, hidden = config.n_routed_experts, config.hidden_size
        inter = config.intermediate_size
        self.mxfp8 = mxfp8
        self.top_k = config.num_experts_per_tok
        self.route_scale = config.route_scale
        self.gate_cap = config.mlp_gate_softcap
        self.up_cap = config.mlp_up_softcap
        self.gate_weight = nn.Parameter(torch.empty(experts, hidden))
        self.gate_bias = nn.Parameter(torch.empty(experts, dtype=torch.float32))
        pack, group = (1, 32) if mxfp8 else (2, 16)
        weight_dtype = torch.float8_e4m3fn if mxfp8 else torch.uint8
        scale_dtype = torch.uint8 if mxfp8 else torch.float8_e4m3fn
        self.group = group
        for name, (rows, cols) in (
            ("w13", (2 * inter, hidden)),
            ("w2", (hidden, inter)),
        ):

            def param(*shape, dtype):
                return nn.Parameter(
                    torch.empty(*shape, dtype=dtype), requires_grad=False
                )

            setattr(
                self,
                f"{name}_weight",
                param(experts, rows, cols // pack, dtype=weight_dtype),
            )
            setattr(
                self,
                f"{name}_weight_scale",
                param(experts, rows, cols // group, dtype=scale_dtype),
            )
            if not mxfp8:
                setattr(
                    self, f"{name}_weight_amax", param(experts, dtype=torch.float32)
                )
                setattr(
                    self,
                    f"{name}_weight_outer_scale_denominator",
                    param(1, dtype=torch.float32),
                )

    def process_weights_after_loading(self) -> None:
        # The checkpoint interleaves the gate and up rows of w13.
        for suffix in ("weight", "weight_scale"):
            param = getattr(self, f"w13_{suffix}")
            param.data = torch.cat([param.data[:, 0::2], param.data[:, 1::2]], dim=1)
        if self.mxfp8:
            return
        # The per-expert second-level scale replaces amax in place.
        for name in ("w13", "w2"):
            amax = getattr(self, f"{name}_weight_amax")
            denominator = getattr(self, f"{name}_weight_outer_scale_denominator")
            amax.data = amax.data / denominator.data

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        tokens = x.reshape(-1, shape[-1])
        logits = F.linear(tokens.float(), self.gate_weight.float()).transpose(0, 1)
        scores = torch.sigmoid(logits)
        _, selected = torch.topk(
            scores + self.gate_bias.unsqueeze(1), self.top_k, dim=0
        )
        weights = scores.gather(0, selected)
        weights = weights / weights.sum(dim=0, keepdim=True).clamp_min(1e-20)
        masked = torch.zeros_like(logits)
        masked.scatter_(0, selected, weights)

        inter = self.w13_weight.shape[1] // 2
        # MXFP8 is fp8 weights under their uint8 E8M0 scales, with no
        # weight_dtype or second-level scale.
        quant = {
            "gate_proj_scale": self.w13_weight_scale[:, :inter],
            "up_proj_scale": self.w13_weight_scale[:, inter:],
            "down_proj_scale": self.w2_weight_scale,
            "group_size": self.group,
        }
        if not self.mxfp8:
            quant |= {
                "weight_dtype": _PACKED_FP4,
                "gate_proj_scale_2": self.w13_weight_amax,
                "up_proj_scale_2": self.w13_weight_amax,
                "down_proj_scale_2": self.w2_weight_amax,
            }
        out = torch.ops.rbln_custom_ops.custom_moe(
            tokens,
            self.w13_weight[:, :inter],
            self.w13_weight[:, inter:],
            self.w2_weight,
            masked,
            "softcap_swiglu",
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            swiglu_limit=self.up_cap,
            swiglu_gate_limit=self.gate_cap,
            **quant,
        )
        return (out * self.route_scale).reshape(shape)


class RBLNInkling2DecoderLayer(nn.Module):
    def __init__(
        self, config, quant_config, layer_id: int, is_core: bool, prefix: str
    ) -> None:
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        kernel_size = config.sconv_kernel_size
        self.layer_id = layer_id
        self.is_local = layer_id in set(config.local_layer_ids)
        self.is_block_boundary = layer_id % config.n_layers_per_attn_res_block == 0
        self.is_core = is_core
        num_passes = config.num_loop_passes if self.is_core else 1
        owners = [
            f"{prefix}.attn" + (f".pass{p}" if p else "") for p in range(num_passes)
        ]
        self.attn = RBLNInkling2Attention(
            config, layer_id, self.is_local, owners, f"{prefix}.attn"
        )
        if self.is_local:
            self.attn_norm = RMSNorm(hidden, eps=eps)
        else:
            self.q_input_norm = RMSNorm(hidden, eps=eps)
            self.k_input_norm = RMSNorm(hidden, eps=eps)
            self.v_input_norm = RMSNorm(hidden, eps=eps)
        self.attn_sconv = RBLNInkling2StreamConv(
            hidden, kernel_size, owners, "attn_ring"
        )
        self.mlp_norm = RMSNorm(hidden, eps=eps)
        mxfp8 = isinstance(quant_config, RBLNInkling2QuantConfig) and (
            quant_config.is_mxfp8_layer(layer_id)
        )
        self.mlp = RBLNInkling2MoE(config, mxfp8)
        self.mlp_sconv = RBLNInkling2StreamConv(hidden, kernel_size, owners, "mlp_ring")
        if layer_id > 0:
            self.attn_query = nn.Parameter(
                torch.empty(1 if self.is_local else 3, hidden, dtype=torch.float32),
                requires_grad=False,
            )
        self.mlp_query = nn.Parameter(
            torch.empty(1, hidden, dtype=torch.float32), requires_grad=False
        )
        if self.is_core:
            rank = config.loop_config["gate_rank"]
            self.message_gates = nn.ModuleDict(
                {s: RBLNInkling2MessageGate(hidden, rank, eps) for s in _LOOP_STREAMS}
            )
            # The (attn, k, v, mlp) message queries, one parameter per layer:
            # indexing a stacked one folds into a weight transform the
            # runtime fails to apply.
            self.message_query = nn.Parameter(
                torch.empty(len(_LOOP_STREAMS), hidden, dtype=torch.float32),
                requires_grad=False,
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None,
        pass_idx: int,
    ) -> torch.Tensor:
        """bf16 `[B, T, D]` -> bf16 `[B, T, D]`; `blocks` are the completed
        block-residual states, `messages` fp32 `[B, T, 4, D]` or None."""
        dtype = hidden.dtype
        if self.layer_id == 0:
            inputs = [hidden.float()] * 3
        else:
            mixed = _attn_res(blocks, hidden, self.attn_query)
            inputs = [mixed[:, :, i] for i in ([0] * 3 if self.is_local else range(3))]
        if messages is not None:
            inputs = [
                self.message_gates[s](x, messages[:, :, i])
                for i, (s, x) in enumerate(zip(_LOOP_STREAMS, inputs))
            ]
        if self.is_local and messages is None:
            xq = xk = xv = self.attn_norm(inputs[0]).to(dtype)
        else:
            if self.is_local:
                norms = [self.attn_norm] * 3
            else:
                norms = [self.q_input_norm, self.k_input_norm, self.v_input_norm]
            xq, xk, xv = (norm(x).to(dtype) for norm, x in zip(norms, inputs))
        attn = self.attn(positions, xq, xk, xv, pass_idx)
        residual = self.attn_sconv(attn, pass_idx).float()
        if self.is_block_boundary:
            blocks = [*blocks, hidden]
        else:
            residual = hidden.float() + residual
        mlp_in = _attn_res(blocks, residual, self.mlp_query)[:, :, 0]
        if messages is not None:
            mlp_in = self.message_gates["mlp"](mlp_in, messages[:, :, 3])
        mlp = self.mlp(self.mlp_norm(mlp_in).to(dtype))
        mlp = self.mlp_sconv(mlp, pass_idx)
        return (residual + mlp.float()).to(dtype)


class RBLNInkling2Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.config = config
        hidden = config.hidden_size
        self.embed_tokens = VocabParallelEmbedding(config.padded_vocab_size, hidden)
        self.embed_norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        # get_pp_indices honors VLLM_RBLN_NUM_HIDDEN_LAYERS (bring-up cuts).
        _, self.num_layers = get_pp_indices(config.num_hidden_layers, 0, 1)
        core = config.loop_core_layers
        self.core = range(core.start, min(core.stop, self.num_layers))
        self.layers = nn.ModuleList(
            RBLNInkling2DecoderLayer(
                config,
                vllm_config.quant_config,
                i,
                i in self.core,
                f"{prefix}.layers.{i}",
            )
            for i in range(self.num_layers)
        )
        self.norm = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.output_query = nn.Parameter(
            torch.empty(1, hidden, dtype=torch.float32), requires_grad=False
        )
        self.num_passes = config.num_loop_passes

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = (
            inputs_embeds
            if inputs_embeds is not None
            else self.embed_input_ids(input_ids)
        )
        core = self.core or range(len(self.layers), len(self.layers))
        visits = [(i, 0) for i in range(core.start)]
        visits += [(i, p) for p in range(self.num_passes) for i in core]
        visits += [(i, 0) for i in range(core.stop, len(self.layers))]
        blocks: list[torch.Tensor] = []
        prelude_hidden, prelude_blocks = hidden, blocks
        bank_blocks, bank_partial = blocks, hidden
        for i, pass_idx in visits:
            layer = self.layers[i]
            if i == core.start:
                if pass_idx == 0:
                    prelude_hidden, prelude_blocks = hidden, blocks
                else:
                    # The previous pass's blocks after its first, with its
                    # output as the partial, carry the messages.
                    bank_blocks = blocks[len(prelude_blocks) + 1 :]
                    bank_partial = hidden
                    hidden, blocks = prelude_hidden, prelude_blocks
            messages = None
            if pass_idx > 0:
                messages = _attn_res(bank_blocks, bank_partial, layer.message_query)
            new_hidden = layer(positions, hidden, blocks, messages, pass_idx)
            if layer.is_block_boundary:
                blocks = [*blocks, hidden]
            hidden = new_hidden
        hidden = _attn_res(blocks, hidden, self.output_query)[:, :, 0]
        return self.norm(hidden).to(self.embed_tokens.weight.dtype)


# The model card's largest image side. Upstream never resizes and bounds an
# image only by its encoder cache; the compiled buckets need a fixed bound.
MAX_IMAGE_SIDE = 4096


class RBLNInkling2ProcessingInfo(Inkling2ProcessingInfo):
    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        side = min(MAX_IMAGE_SIDE, PATCH_SIZE * max(1, math.isqrt(seq_len)))
        return {"image": math.ceil(side / PATCH_SIZE) ** 2}


# TODO(vllm>=0.35): upstream renders Inkling2 chats with its Inkling renderer,
# which emits the bare marker; drop the seed id from here and the placeholder.
_IMAGE_SEED = [IMAGE_MARKER_ID, IMAGE_PAD_ID]


class RBLNInkling2MultiModalProcessor(Inkling2MultiModalProcessor):
    """Upstream's processor, refusing per request an image above the engine's
    start-up limit, which the vision encoder buckets are sized to hold. vLLM
    before 0.35 renders chats with the checkpoint's template, which seeds one
    `<|unused_200054|>` after each marker: the update replaces the pair."""

    def get_dummy_inputs(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> ProcessorInputs:
        inputs = super().get_dummy_inputs(seq_len, mm_counts, mm_options)
        inputs.prompt = _IMAGE_SEED * mm_counts.get("image", 0)
        return inputs

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> list[PromptUpdate]:
        (update,) = super()._get_prompt_updates(
            mm_items, hf_processor_mm_kwargs, out_mm_kwargs
        )
        return [
            PromptReplacement(
                modality="image", target=_IMAGE_SEED, replacement=update.replacement
            )
        ]

    def _apply_hf_processor_main(
        self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]
    ) -> BatchFeature:
        outputs = super()._apply_hf_processor_main(mm_items, hf_kwargs)
        if "vision_pixels" not in outputs:
            return outputs
        limit = self.info.get_mm_max_tokens_per_item(
            seq_len=self.info.ctx.model_config.max_model_len,
            mm_counts={"image": 1},
        )["image"]
        for _, rows, cols in outputs["vision_grid_thw"].tolist():
            if rows * cols > limit:
                raise ValueError(
                    f"The image has {rows}x{cols} cells of {PATCH_SIZE} pixels, "
                    f"{rows * cols} tokens, more than the {limit} the RBLN vision "
                    "encoder is compiled for. Downscale the image."
                )
        return outputs


class RBLNInkling2VisionAttention(nn.Module):
    def __init__(self, width: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        # q and k rows hold each head's interleaved rotary pairs as two halves
        # (load_weights permutes them), so the rope is the rotate-half form.
        self.qkv_proj = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)


class RBLNInkling2VisionMLP(nn.Module):
    def __init__(self, width: int, intermediate_size: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(width, intermediate_size)
        self.c_proj = nn.Linear(intermediate_size, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x)))


class RBLNInkling2VisionLayerScale(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.empty(width), requires_grad=False)


class RBLNInkling2VisionLayer(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        width, eps = config["hidden_size"], config["layer_norm_eps"]
        self.ln_1 = nn.LayerNorm(width, eps=eps)
        self.self_attn = RBLNInkling2VisionAttention(
            width, config["num_attention_heads"]
        )
        self.ln_2 = nn.LayerNorm(width, eps=eps)
        self.mlp = RBLNInkling2VisionMLP(width, int(width * config["mlp_ratio"]))
        self.ls_1 = RBLNInkling2VisionLayerScale(width)
        self.ls_2 = RBLNInkling2VisionLayerScale(width)

    @torch.compiler.nested_compile_region
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
        rot: torch.Tensor,
    ) -> torch.Tensor:
        n, width = x.shape
        attn = self.self_attn
        qkv = attn.qkv_proj(self.ln_1(x))
        q, k, v = qkv.view(n, 3, attn.num_heads, attn.head_dim).unbind(1)
        # float32 cos and sin, as upstream; `rot` is exact in bf16.
        q = (q * cos + torch.matmul(q, rot) * sin).to(x.dtype).transpose(0, 1)
        k = (k * cos + torch.matmul(k, rot) * sin).to(x.dtype).transpose(0, 1)
        v = v.transpose(0, 1)
        scores = torch.matmul(q, k.transpose(1, 2)) * attn.head_dim**-0.5 + key_bias
        out = torch.matmul(torch.softmax(scores, dim=-1), v)
        out = attn.out_proj(out.transpose(0, 1).reshape(n, width))
        x = x + self.ls_1.gamma * out
        return x + self.ls_2.gamma * self.mlp(self.ln_2(x))


class RBLNInkling2VisionEmbeddings(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        width, grid = config["hidden_size"], config["posemb_grid_size"]
        self.patch_embedding = nn.Linear(
            3 * config["native_patch_size"] ** 2, width, bias=False
        )
        self.position_embedding = nn.Parameter(
            torch.empty(grid * grid, width), requires_grad=False
        )
        self.class_embedding = nn.Parameter(torch.empty(width), requires_grad=False)
        self.cls_position_embedding = nn.Parameter(
            torch.empty(width), requires_grad=False
        )


class RBLNInkling2VisionBackbone(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.embeddings = RBLNInkling2VisionEmbeddings(config)
        self.ln_pre = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])
        self.layers = nn.ModuleList(
            RBLNInkling2VisionLayer(config) for _ in range(config["num_hidden_layers"])
        )


class RBLNInkling2VisionEncoder(nn.Module):
    def __init__(self, config: Mapping[str, Any], text_hidden_size: int) -> None:
        super().__init__()
        self.merge_size = config["adapter_merge_size"]
        self.backbone = RBLNInkling2VisionBackbone(config)
        self.proj_in = nn.Linear(
            self.merge_size**2 * config["hidden_size"],
            config["projection_hidden_dim"],
            bias=config["projector_bias"],
        )
        self.proj_out = nn.Linear(
            config["projection_hidden_dim"],
            text_hidden_size,
            bias=config["projector_bias"],
        )
        half = config["hidden_size"] // config["num_attention_heads"] // 2
        rot = torch.zeros(2 * half, 2 * half)
        for j in range(half):
            rot[j + half, j] = -1.0
            rot[j, j + half] = 1.0
        self.register_buffer("rope_rot", rot, persistent=False)

    def forward(
        self,
        patches: torch.Tensor,
        pos_embeds: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        key_bias: torch.Tensor,
    ) -> torch.Tensor:
        embeddings = self.backbone.embeddings
        cls = embeddings.class_embedding + embeddings.cls_position_embedding
        x = embeddings.patch_embedding(patches) + pos_embeds
        x = self.backbone.ln_pre(torch.cat((x, cls.unsqueeze(0))))
        # The CLS row: rotary angle 0, never masked.
        cos = F.pad(cos, (0, 0, 0, 1), value=1.0).unsqueeze(1)
        sin = F.pad(sin, (0, 0, 0, 1)).unsqueeze(1)
        key_bias = F.pad(key_bias, (0, 1))
        for layer in self.backbone.layers:
            x = layer(x, cos, sin, key_bias, self.rope_rot)
        pooled = x[: patches.shape[0]].reshape(-1, self.merge_size**2 * x.shape[-1])
        return self.proj_out(F.gelu(self.proj_in(pooled)))


@MULTIMODAL_REGISTRY.register_processor(
    RBLNInkling2MultiModalProcessor,
    info=RBLNInkling2ProcessingInfo,
    dummy_inputs=Inkling2DummyInputsBuilder,
)
class RBLNInkling2ForConditionalGeneration(
    nn.Module, SupportsMultiModal, SupportsRBLNMultiModal
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        parallel = vllm_config.parallel_config
        if parallel.world_size_across_dp != 1:
            raise NotImplementedError(
                "Inkling2 on RBLN runs on one device: its experts run unsharded"
            )
        if vllm_config.cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
        ):
            raise NotImplementedError(
                "Inkling2 on RBLN keeps its KV cache in bf16 or unit-scale fp8 "
                "e4m3, the dtypes upstream's Inkling2 supports"
            )
        if vllm_config.speculative_config is not None:
            raise NotImplementedError(
                "Inkling2 on RBLN does not support speculative decoding: a "
                "short-convolution ring keeps the rejected drafts"
            )
        if config.loop_config is not None and config.loop_share_cache:
            raise NotImplementedError("Inkling2 on RBLN keeps one KV cache per pass")
        self.config = config
        self.model = RBLNInkling2Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.padded_vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(
            config.padded_vocab_size,
            org_vocab_size=config.vocab_size,
            soft_cap=config.final_logit_softcapping,
        )
        self.visual: RBLNInkling2VisionEncoder | None = None
        self._mm_encoder: rbln_utils.BufferedVisionEncoder | None = None
        self._pos_table: torch.Tensor | None = None
        self._rotary: rbln_utils.RotaryTable | None = None
        self.mm_encoder_patch_buckets: list[int] = []
        model_config = vllm_config.model_config
        vision_config = model_config.hf_config.vision_config
        mm_config = model_config.get_multimodal_config()
        if vision_config is None or mm_config.get_limit_per_prompt("image") == 0:
            return
        self.visual = RBLNInkling2VisionEncoder(vision_config, config.hidden_size)
        info = MULTIMODAL_REGISTRY.get_processing_info(model_config)
        max_tokens = info.get_mm_max_tokens_per_item(
            seq_len=model_config.max_model_len, mm_counts={"image": 1}
        )["image"]
        merge = self.visual.merge_size
        rbln_config = vllm_config.additional_config
        budgets = sorted(rbln_config.encoder_token_budgets)
        if not budgets:
            # Unset: powers of two from the default prefill chunk counted in
            # patches up to the longest prefill chunk in output tokens (the
            # default one at least), then the largest image.
            default_chunk = RBLN_DEFAULT_MAX_NUM_BATCHED_TOKENS
            top = max(default_chunk, rbln_config.max_prefill_chunk_size)
            budgets = [default_chunk // merge**2]
            while budgets[-1] * 2 < top:
                budgets.append(budgets[-1] * 2)
            budgets.append(top)
            budgets = [b for b in budgets if b < max_tokens] + [max_tokens]
        if budgets[-1] < max_tokens:
            raise ValueError(
                f"encoder_token_budgets {budgets} must reach {max_tokens} output "
                "tokens, the largest image the processor takes at max_model_len "
                f"{model_config.max_model_len}. Add a budget that large."
            )
        self.mm_encoder_patch_buckets = [b * merge**2 for b in budgets]
        logger.info("Vision encoder buckets: patches=%s", self.mm_encoder_patch_buckets)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_PLACEHOLDER + "<|unused_200054|>"
        raise ValueError("Only image modality is supported")

    def get_language_model(self) -> nn.Module:
        return self.model

    def compile_mm_encoder(self, compile_fn: Callable[[nn.Module], nn.Module]) -> None:
        if self.visual is None:
            return
        embeddings = self.visual.backbone.embeddings
        grid = math.isqrt(embeddings.position_embedding.shape[0])
        table = embeddings.position_embedding.detach().float().cpu()
        self._pos_table = table.view(grid, grid, -1).permute(2, 0, 1).unsqueeze(0)
        half = self.visual.backbone.layers[0].self_attn.head_dim // 2
        inv_freq = 10000.0 ** -(torch.arange(0, half, 2, dtype=torch.float) / half)
        self._rotary = rbln_utils.RotaryTable(inv_freq)
        weight = embeddings.patch_embedding.weight
        self._mm_encoder = rbln_utils.BufferedVisionEncoder(
            compile_fn(self.visual.eval()),
            specs_by_bucket={
                size: self._mm_input_specs(size)
                for size in self.mm_encoder_patch_buckets
            },
            device=weight.device,
            dtype=weight.dtype,
        )

    def warmup_mm_encoder(self) -> None:
        if self._mm_encoder is None:
            return
        buffered_encoder = self._mm_encoder
        with torch.inference_mode():
            for bucket_size in sorted(self.mm_encoder_patch_buckets, reverse=True):
                inputs = buffered_encoder.input_buffers.warmup_inputs(
                    bucket_size, fill_overrides={"key_bias": 0.0}
                )
                buffered_encoder.encoder(*inputs)

    def _mm_input_specs(self, bucket_size: int) -> list[rbln_utils.EncoderInput]:
        assert self.visual is not None
        embeddings = self.visual.backbone.embeddings
        attn = self.visual.backbone.layers[0].self_attn
        return [
            rbln_utils.EncoderInput(
                "patches",
                (bucket_size, embeddings.patch_embedding.in_features),
                axis=0,
                pad=0.0,
                use_registered_host_buffer=True,
            ),
            rbln_utils.EncoderInput(
                "pos_embeds",
                (bucket_size, embeddings.patch_embedding.out_features),
                axis=0,
                pad=0.0,
            ),
            rbln_utils.EncoderInput(
                "cos",
                (bucket_size, attn.head_dim),
                axis=0,
                pad=1.0,
                dtype=torch.float32,
            ),
            rbln_utils.EncoderInput(
                "sin",
                (bucket_size, attn.head_dim),
                axis=0,
                pad=0.0,
                dtype=torch.float32,
            ),
            rbln_utils.EncoderInput(
                "key_bias",
                (1, 1, bucket_size),
                axis=2,
                pad=_MASKED,
                allow_prefix_copy=False,
            ),
        ]

    def _encoder_inputs(
        self, pixels: torch.Tensor, rows: int, cols: int
    ) -> tuple[list[torch.Tensor], int]:
        """Stage one image's `[rows * cols, 40, 40, 3]` raw RGB cells (padding
        pixels at -1) for its smallest bucket."""
        buffered_encoder = self._mm_encoder
        assert (
            self.visual is not None
            and buffered_encoder is not None
            and self._pos_table is not None
            and self._rotary is not None
        )
        merge = self.visual.merge_size
        num_tokens = rows * cols
        num_patches = num_tokens * merge**2
        fits = [b for b in self.mm_encoder_patch_buckets if b >= num_patches]
        assert fits, (
            f"an image of {num_patches} patches exceeds the vision encoder's "
            f"{self.mm_encoder_patch_buckets[-1]}-patch bucket"
        )
        dtype = self.visual.backbone.embeddings.patch_embedding.weight.dtype
        # transformers' Inkling2ImageProcessor: [0, 255] (and the -1 padding)
        # to [-1, 1]; each cell is 2x2 native patches of (py, px, c) features.
        side = PATCH_SIZE // merge
        cells = pixels.to("cpu", torch.float32) / 127.5 - 1.0
        patches = cells.view(num_tokens, merge, side, merge, side, 3).transpose(2, 3)
        patches = patches.reshape(num_patches, -1).to(dtype)
        height, width = rows * merge, cols * merge
        order = torch.arange(height * width).view(rows, merge, cols, merge)
        order = order.permute(0, 2, 1, 3).flatten()
        grid = F.interpolate(
            self._pos_table, size=(height, width), mode="bilinear", align_corners=False
        )
        pos_embeds = grid.flatten(2)[0, :, order].t().to(dtype)
        # Patches sit at 1-based (row, col), the CLS row (in the graph) at 0;
        # each head half rotates by [width, height] angles.
        cos, sin = self._rotary.rows(max(height, width) + 1)
        row, col = order // width + 1, order % width + 1
        cos = torch.cat((cos[col], cos[row], cos[col], cos[row]), dim=-1)
        sin = torch.cat((sin[col], sin[row], sin[col], sin[row]), dim=-1)
        bucket_size = fits[0]
        key_bias = torch.full((1, 1, bucket_size), _MASKED)
        key_bias[..., :num_patches] = 0.0
        inputs = buffered_encoder.input_buffers.stage(
            bucket_size, [patches, pos_embeds, cos, sin, key_bias], num_patches
        )
        return inputs, num_tokens

    def embed_multimodal(self, **kwargs: object) -> tuple[torch.Tensor, ...]:
        pixels = kwargs.get("vision_pixels")
        grid_thw = kwargs.get("vision_grid_thw")
        if pixels is None or grid_thw is None:
            return ()
        assert isinstance(pixels, torch.Tensor) and isinstance(grid_thw, torch.Tensor)
        assert self._mm_encoder is not None
        embeds = []
        start = 0
        with torch.inference_mode():
            for _, rows, cols in grid_thw.tolist():
                inputs, num_tokens = self._encoder_inputs(
                    pixels[start : start + rows * cols], rows, cols
                )
                embeds.append(
                    rbln_utils.run_mm_encoder(
                        self._mm_encoder.encoder, inputs, num_tokens
                    )
                )
                start += rows * cols
        return tuple(embeds)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        mm_embeds: torch.Tensor | None = None,
        mm_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if mm_embeds is not None and inputs_embeds is None:
            assert mm_mask is not None
            # Image rows replace the normed text embeddings, as upstream.
            text_embeds = self.model.embed_input_ids(input_ids)
            inputs_embeds = torch.where(mm_mask > 0.5, mm_embeds, text_embeds)
            input_ids = None
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        num_layers = self.model.num_layers
        core = self.model.core
        loaded: set[str] = set()
        cross_pass: dict[str, torch.Tensor] = {}

        def load(name: str, weight: torch.Tensor) -> None:
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)
            loaded.add(name)

        qkv_shards: dict[str, int] = {}
        for name, weight in weights:
            if name.startswith("model.visual."):
                if self.visual is None:
                    continue
                name = "visual." + name.removeprefix("model.visual.")
                proj = name.split(".")[-2]
                if proj not in ("q_proj", "k_proj", "v_proj"):
                    load(name, weight)
                    continue
                target = name.replace(proj, "qkv_proj")
                width = params[target].shape[0] // 3
                if proj != "v_proj":
                    # Interleaved rotary pairs -> halves, the same on q and k.
                    head_dim = self.visual.backbone.layers[0].self_attn.head_dim
                    perm = torch.cat(
                        (torch.arange(0, head_dim, 2), torch.arange(1, head_dim, 2))
                    )
                    heads = weight.view(width // head_dim, head_dim, -1)[:, perm]
                    weight = heads.reshape(weight.shape)
                shard = ("q_proj", "k_proj", "v_proj").index(proj)
                params[target].data[shard * width : (shard + 1) * width] = weight
                qkv_shards[target] = qkv_shards.get(target, 0) + 1
                if qkv_shards[target] == 3:
                    loaded.add(target)
                continue
            if not name.startswith("model.llm."):
                continue
            name = name.removeprefix("model.llm.")
            parts = name.split(".")
            if parts[0] == "middle_cycle_cross_pass_queries":
                cross_pass["queries"] = weight
                continue
            if parts[0] == "middle_cycle_cross_pass_kv_queries":
                cross_pass["kv"] = weight
                continue
            if parts[0] == "attn_res":
                if parts[1] == "output_query":
                    load("model.output_query", weight.view(1, -1))
                    continue
                layer = int(parts[2]) + (1 if parts[1] == "attn_queries" else 0)
                if layer >= num_layers:
                    continue
                kind = "attn_query" if parts[1] == "attn_queries" else "mlp_query"
                target = f"model.layers.{layer}.{kind}"
                load(target, weight.view(params[target].shape))
                continue
            if parts[0] in ("embed", "embed_norm", "norm", "unembed"):
                target = {
                    "embed": "model.embed_tokens.weight",
                    "embed_norm": "model.embed_norm.weight",
                    "norm": "model.norm.weight",
                    "unembed": "lm_head.weight",
                }[parts[0]]
                load(target, weight)
                continue
            assert parts[0] == "layers", name
            layer = int(parts[1])
            if layer >= num_layers:
                continue
            base = f"model.layers.{layer}"
            rest = ".".join(parts[2:])
            target, value = _layer_param(rest, weight)
            load(f"{base}.{target}", value)

        if core:
            # Per core layer, rows (attn, mlp) and (k, v).
            queries = cross_pass["queries"].view(-1, 2, cross_pass["queries"].shape[-1])
            kv = cross_pass["kv"].view(queries.shape)
            queries, kv = queries[: len(core)], kv[: len(core)]
            stacked = torch.stack(
                (queries[:, 0], kv[:, 0], kv[:, 1], queries[:, 1]), dim=1
            )
            for i, query in zip(core, stacked):
                load(f"model.layers.{i}.message_query", query)
        if missing := params.keys() - loaded:
            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
        for module in self.modules():
            if isinstance(module, RBLNInkling2MoE):
                module.process_weights_after_loading()
        return loaded


_ATTN_RENAMES = {
    "wq_du.weight": "q_proj.weight",
    "wk_dv.weight": "k_proj.weight",
    "wv_dv.weight": "v_proj.weight",
    "wr_du.weight": "r_proj.weight",
    "wo_ud.weight": "o_proj.weight",
    "gate_attn.weight": "gate_proj.weight",
    "attn_sink_proj.weight": "sink_proj.weight",
    "q_l2_clip.scale": "q_scale",
    "rel_l2_clip.scale": "rel_scale",
    "k_sconv.static_w": "k_static",
    "v_sconv.static_w": "v_static",
    "k_sconv.weight_proj": "k_tap_proj.weight",
    "v_sconv.weight_proj": "v_tap_proj.weight",
}


def _layer_param(rest: str, weight: torch.Tensor) -> tuple[str, torch.Tensor]:
    """A decoder layer's checkpoint tensor (name after `layers.<i>.`) -> the
    parameter (name after `model.layers.<i>.`) and the value it takes."""
    if rest.startswith("attn."):
        key = rest.removeprefix("attn.")
        if key == "rel_logits_proj.proj":
            return "attn.rel_proj", weight.flip(-1)
        if key in ("k_sconv.weight", "v_sconv.weight"):
            return f"attn.{key.split('.')[0]}", weight.squeeze(1)
        return f"attn.{_ATTN_RENAMES[key]}", weight
    if rest in ("attn_sconv.weight", "mlp_sconv.weight"):
        return rest, weight.squeeze(1)
    if rest.startswith("controllers."):
        _, stream, kind = rest.split(".")
        return f"message_gates.{stream}.{kind.removesuffix('_weight')}", weight
    if rest == "mlp.gate.weight":
        return "mlp.gate_weight", weight
    if rest == "mlp.gate.bias":
        return "mlp.gate_bias", weight
    if rest.startswith("mlp.experts."):
        return "mlp." + rest.removeprefix("mlp.experts."), weight
    return rest, weight
