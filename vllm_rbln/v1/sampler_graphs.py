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

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

import vllm_rbln.envs as envs
from vllm_rbln.platform import use_device_tensor

if TYPE_CHECKING:
    import rebel


CHUNK = 64
_DROP = -1e4


def k_cap(row_vocab: int) -> int:
    """Most chunk slots a row can use. A graph with more fails to compile."""
    # TODO: use the plain chunk count once the pinned compiler pads gather and
    # scatter indices itself (rebel_compiler#15631).
    return row_vocab // CHUNK // CHUNK * CHUNK


def supports_vocab(vocab_size: int) -> bool:
    return vocab_size % (2 * CHUNK) == 0 and k_cap(vocab_size // 2) > 0


def rbln_top_k_top_p_sample(
    logits: torch.Tensor,
    temperature: torch.Tensor | None,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """
    Implementation of RBLN top-k top-p sampling with temperature scaling.
    To avoid self parameter issues when torch.compile is used,
    we define this as a static method.
    """
    if temperature is not None:
        logits = logits.div_(temperature.to(logits.dtype).unsqueeze(dim=1))

    # Apply top-k top-p sampling using RBLN custom op.
    # It requires softmax prior to calling the op.
    probs = torch.nn.functional.softmax(logits, dim=-1)
    sampled = torch.ops.rbln.top_k_top_p(probs, k, p)
    return sampled


def apply_min_p(logits: torch.Tensor, log_min_p: torch.Tensor) -> torch.Tensor:
    # Compare the gap to the max, not the logit to max + log(min_p): the gap
    # rounds relative to itself, while a threshold near the max rounds by ~6%.
    gap = logits - logits.amax(dim=-1, keepdim=True)
    keep = gap >= log_min_p.to(logits.dtype).unsqueeze(1)
    # An additive mask, not where(keep, logits, -inf): the latter fails to tile
    # next to top_k_top_p at some batch sizes. Softmax still gives 0 there.
    return logits + torch.where(keep, 0.0, _DROP).to(logits.dtype)


def rbln_min_p_sample(
    logits: torch.Tensor,
    temperature: torch.Tensor | None,
    k: torch.Tensor,
    p: torch.Tensor,
    log_min_p: torch.Tensor,
) -> torch.Tensor:
    """Temperature, min_p, then top-k top-p. `k` and `p` are never None here, so
    one graph serves every filter combination."""
    if temperature is not None:
        logits = logits.div_(temperature.to(logits.dtype).unsqueeze(dim=1))
    probs = torch.nn.functional.softmax(apply_min_p(logits, log_min_p), dim=-1)
    return torch.ops.rbln.top_k_top_p(probs, k, p)


def rbln_greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    """Implementation of RBLN greedy sampling.

    To avoid self parameter issues when torch.compile is used,
    we define this as a static method.
    """
    # NOTE(RBLN): argmax op is registered in the compiler
    return torch.ops.rbln.argmax(logits)


def compile_sampler(
    op: Callable[..., torch.Tensor],
    compile_context: "rebel.CompileContext | None",
) -> Callable[..., torch.Tensor]:
    from vllm_rbln.compilation import compile, create_compile_context

    compile_context = (
        compile_context
        or create_compile_context(
            use_global_ctx=True,
        )
        if not use_device_tensor()
        else None
    )
    return compile(
        op,
        dynamic=False,
        fullgraph=True,
        compile_context=compile_context,
        num_devices=1 if use_device_tensor() else None,
        model_trace_method="export" if use_device_tensor() else "",
        mode="strict" if envs.VLLM_RBLN_COMPILE_STRICT_MODE else "",
        use_global_ctx=True if not use_device_tensor() else None,
        global_device_id=0 if not use_device_tensor() else None,
        # FIXME: Currently, sampler ops do not support caching.
        # Reusing seed buffer is not supported when the compiled sampler is loaded.
        use_cache=False,
        # Batch-owned and step-made inference tensors differ in dispatch keys,
        # which Dynamo's guards would recompile on.
        use_direct_dispatch=True,
    )
