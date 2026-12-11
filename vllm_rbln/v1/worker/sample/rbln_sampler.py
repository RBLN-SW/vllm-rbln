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
"""The sampler on compiled RBLN sampling graphs.

The slot state and the interface are the eager `Sampler`'s; drawing the token
runs the RBLN ops instead. Each `None` pattern of top-k and top-p compiles a
graph of its own, at each batch size.

The logits processing a batch needs runs eagerly before the graph, in place on
the model-dtype logits: the processors, then temperature and min_p when a row
uses min_p. Processed logprobs need the eager sampler. With fused sampling the
penalties, the logit bias and min_p run in the graphs instead, on the vocab
chunks they touch (see `fused_penalty`).
"""

from collections.abc import Callable
from types import FunctionType
from typing import Literal

import numpy as np
import torch
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.sampling_params import _SAMPLING_EPS

import vllm_rbln.envs as envs
from vllm_rbln.compilation import compile
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.worker.sample.fused_penalty import (
    FusedPenaltyPlan,
    FusedPenaltyState,
    apply_fused_penalty,
    supports_vocab,
)
from vllm_rbln.v1.worker.sample.logit_bias import LogitBiasState
from vllm_rbln.v1.worker.sample.penalties import PenaltiesState
from vllm_rbln.v1.worker.sample.sampler import Sampler

logger = init_logger(__name__)


_DROP = -1e4


def rbln_greedy_sample(logits: torch.Tensor) -> torch.Tensor:
    return torch.ops.rbln.argmax(logits)


def rbln_top_k_top_p_sample(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Temperature, then top-k and top-p sampling; the op takes probabilities.
    A `None` filter stays out of the op, and with both `None` it runs the
    multinomial kernel."""
    logits = logits.div_(temperature.to(logits.dtype).unsqueeze(dim=1))
    probs = torch.nn.functional.softmax(logits, dim=-1)
    return torch.ops.rbln.top_k_top_p(probs, k, p)


def apply_min_p(logits: torch.Tensor, log_min_p: torch.Tensor) -> torch.Tensor:
    """min_p in logits: a token survives when it is within log(min_p) of the
    row's highest, which needs no softmax. A row without min_p carries -inf."""
    # Compare the gap to the max, not the logit to max + log(min_p): the gap
    # rounds relative to itself, while a threshold near the max rounds by ~6%.
    gap = logits - logits.amax(dim=-1, keepdim=True)
    keep = gap >= log_min_p.to(logits.dtype).unsqueeze(1)
    # An additive mask, not where(keep, logits, -inf): the latter fails to tile
    # next to top_k_top_p at some batch sizes. Softmax still gives 0 there.
    return logits + torch.where(keep, 0.0, _DROP).to(logits.dtype)


def rbln_min_p_sample(
    logits: torch.Tensor,
    temperature: torch.Tensor,
    k: torch.Tensor,
    p: torch.Tensor,
    log_min_p: torch.Tensor,
) -> torch.Tensor:
    """Temperature, min_p, then top-k top-p. `k` and `p` are never None here, so
    one graph serves every filter combination."""
    logits = logits.div_(temperature.to(logits.dtype).unsqueeze(dim=1))
    probs = torch.nn.functional.softmax(apply_min_p(logits, log_min_p), dim=-1)
    return torch.ops.rbln.top_k_top_p(probs, k, p)


FusedGraphKind = Literal["penalize", "greedy", "top_k_top_p"]


def _fused_graph_fn(
    kind: FusedGraphKind, rows: int, vocab_size: int, k: int
) -> Callable[..., torch.Tensor]:
    def penalize(logits, cidx, lanes):
        return apply_fused_penalty(logits, cidx, lanes)

    def greedy(logits, cidx, lanes):
        return rbln_greedy_sample(penalize(logits, cidx, lanes))

    def top_k_top_p(logits, cidx, lanes, temperature, top_k, top_p):
        logits = penalize(logits, cidx, lanes)
        return rbln_top_k_top_p_sample(logits, temperature, top_k, top_p)

    graphs: dict[str, Callable[..., torch.Tensor]] = {
        "penalize": penalize,
        "greedy": greedy,
        "top_k_top_p": top_k_top_p,
    }
    fn = graphs[kind]
    # Dynamo caps compiled entries per code object, so each key gets its own.
    code = fn.__code__.replace(co_name=f"fused_{kind}_{rows}x{vocab_size}_k{k}")
    return FunctionType(code, fn.__globals__, code.co_name, None, fn.__closure__)


def _fresh(t: torch.Tensor | None) -> torch.Tensor | None:
    """`t` in a buffer no graph has run on. Under held PV, a variant compiled on
    one accepts what serving feeds: a new upload, or a buffer the graph laid out
    itself. One compiled on another graph's leftover layout accepts neither."""
    return None if t is None else t.clone()


def _compile(op, static_output: bool = True):
    return compile(
        op,
        dynamic=False,
        fullgraph=True,
        num_devices=1,
        model_trace_method="export",
        mode="strict" if envs.VLLM_RBLN_COMPILE_STRICT_MODE else "",
        # The ops reuse a seed buffer a loaded artifact does not restore.
        use_cache=False,
        use_direct_dispatch=True,
        # Each output is consumed within its step. A static one is not patched
        # into the graph and uploaded on every run, but each graph holds it.
        use_static_output=static_output,
    )


class RBLNSampler(Sampler):
    def __init__(self, *args, fused_sampling: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._greedy = _compile(rbln_greedy_sample)
        self._top_k_top_p = _compile(rbln_top_k_top_p_sample)
        # The graphs return no processed logits for logprobs to read.
        self._eager = self.logprobs_mode in PROCESSED_LOGPROBS_MODES
        if self._eager:
            logger.warning_once(
                "The RBLN sampling ops do not support logprobs_mode=%s; using "
                "the eager sampler instead.",
                self.logprobs_mode,
            )
        self._fused = (
            FusedPenaltyState() if fused_sampling and not self._eager else None
        )
        self._fused_graphs: dict[tuple, Callable[..., torch.Tensor]] = {}
        self._graph_inputs: dict[str, tuple[np.ndarray, torch.Tensor]] = {}
        self._min_p = _compile(rbln_min_p_sample) if self._fused is not None else None
        (self._logit_bias,) = (
            p for p in self.logits_processors if isinstance(p, LogitBiasState)
        )
        (self._penalties,) = (
            p for p in self.logits_processors if isinstance(p, PenaltiesState)
        )

    def add_request(self, req_idx: int, sampling_params) -> None:
        super().add_request(req_idx, sampling_params)
        if self._fused is not None:
            # The lanes kept under the slot are the previous request's.
            self._fused.forget([str(req_idx)])

    def raw_logprob_scores(self, logits: torch.Tensor) -> tuple[torch.Tensor, bool]:
        # Taken before the processing and the graphs change `logits` in place,
        # and read as is: the fp32 log-softmax, or a fp32 copy in raw_logits mode.
        if self.logprobs_mode == "raw_logprobs":
            return logits.log_softmax(dim=-1, dtype=torch.float32), True
        return logits.to(torch.float32, copy=True), True

    def warm_up(self, logits: torch.Tensor) -> None:
        """Compile every graph a batch of `logits`' shape can reach."""
        rows = logits.shape[0]
        temperature = torch.full((rows,), 0.5, device=self.device)
        k = torch.ones(rows, dtype=torch.int32, device=self.device)
        p = torch.full((rows,), 0.9, device=self.device)
        self._greedy(logits.clone())
        for top_k, top_p in ((None, None), (None, p), (k, None), (k, p)):
            self._top_k_top_p(*map(_fresh, (logits, temperature, top_k, top_p)))
        if self._fused is None or not supports_vocab(logits.shape[-1]):
            return
        assert self._min_p is not None
        keep_k = torch.full(
            (rows,), logits.shape[-1], dtype=torch.int32, device=self.device
        )
        keep_p = torch.ones(rows, device=self.device)
        no_min_p = torch.full((rows,), float("-inf"), device=self.device)
        self._min_p(*map(_fresh, (logits, temperature, keep_k, keep_p, no_min_p)))
        # Largest first, as the model graphs.
        for chunks in reversed(self._fused.k_buckets(logits.shape[-1])):
            plan = self._fused.identity_plan(rows, self.device, chunks)
            inputs = (logits, plan.cidx, plan.lanes)
            self._fused_graph("greedy", logits, plan)(*map(_fresh, inputs))
            self._fused_graph("penalize", logits, plan)(*map(_fresh, inputs))
            self._fused_graph("top_k_top_p", logits, plan)(
                *map(_fresh, (*inputs, temperature, keep_k, keep_p))
            )

    def apply_sampling_params(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> torch.Tensor:
        """The processing `sample` runs, in place on the model-dtype logits,
        then temperature and min_p: what a draft verification samples from
        reads the logits as the sampling graphs would."""
        if self._eager:
            return super().apply_sampling_params(logits, idx_mapping_np, pos_np)
        self._process(logits, idx_mapping_np, pos_np)
        self.sampling_states.apply_temperature(logits, idx_mapping_np)
        self.sampling_states.apply_min_p(logits, idx_mapping_np)
        return logits

    def _process(
        self,
        logits: torch.Tensor,
        idx_mapping_np: np.ndarray,
        pos_np: np.ndarray,
        fused: bool = False,
    ) -> None:
        """The eager processing; with `fused`, the penalties and the logit bias
        are left to the fused graph. The rest only masks to -inf, which the
        bias, the scaling and the subtraction keep, so the order holds."""
        if np.any(self.uses_logits_processors[idx_mapping_np]):
            for processor in self.logits_processors:
                if isinstance(processor, LogitBiasState):
                    processor.apply(logits, idx_mapping_np, pos_np, with_bias=not fused)
                elif not (fused and isinstance(processor, PenaltiesState)):
                    processor.apply(logits, idx_mapping_np, pos_np)
            if np.any(self.uses_custom_logits_processors[idx_mapping_np]):
                # Upstream hands them fp32 logits.
                logits.copy_(
                    self.apply_custom_logits_processors(
                        logits.float(), idx_mapping_np, pos_np
                    )
                )
            self.thinking_budget_state.apply(logits, idx_mapping_np, pos_np)

    def _fused_plan(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> FusedPenaltyPlan | None:
        """The step's fused plan, or None to process eagerly. A thinking budget
        writes the logits after the penalties, so its batch stays eager; so
        does a custom processor's, which reads them penalized."""
        if (
            self._fused is None
            or np.any(self.thinking_budget_state.use_thinking_budget[idx_mapping_np])
            or np.any(self.uses_custom_logits_processors[idx_mapping_np])
        ):
            return None
        return self._fused.plan(
            idx_mapping_np,
            pos_np,
            self.req_states,
            self._penalties,
            self._logit_bias,
            logits.shape,
            self.device,
        )

    def _fused_graph(
        self, kind: FusedGraphKind, logits: torch.Tensor, plan: FusedPenaltyPlan
    ) -> Callable[..., torch.Tensor]:
        key = (kind, *logits.shape, plan.cidx.shape[1])
        fn = self._fused_graphs.get(key)
        if fn is None:
            # Only penalize returns logits; a static output would stay pinned
            # for every (rows, k) graph, while the others return a token a row.
            fn = self._fused_graphs[key] = _compile(
                _fused_graph_fn(*key), static_output=kind != "penalize"
            )
        return fn

    def sample(
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """([rows] sampled token ids, the logits), on the device. The rows past
        the batch's requests are padding, sampled greedily."""
        if self._eager:
            return super().sample(logits, idx_mapping_np, pos_np)
        rows, num_reqs = logits.shape[0], len(idx_mapping_np)
        states = self.sampling_states
        temperature = states.temperature[idx_mapping_np]
        is_random = temperature >= _SAMPLING_EPS
        if any(int(s) in states.generators for s in idx_mapping_np[is_random]):
            logger.warning_once(
                "The RBLN sampling ops ignore per-request seeds; pass "
                "--no-rbln-use-custom-sampler for seeded sampling."
            )

        plan = self._fused_plan(logits, idx_mapping_np, pos_np)
        # A view of the requests' rows: the processing writes through it.
        req_logits = logits[:num_reqs]
        self._process(req_logits, idx_mapping_np, pos_np, fused=plan is not None)
        if not is_random.any():
            if plan is not None:
                greedy = self._fused_graph("greedy", logits, plan)
                return greedy(logits, plan.cidx, plan.lanes).view(-1), logits
            return self._greedy(logits).view(-1), logits

        scale = np.ones(rows, dtype=np.float32)
        min_p = states.min_p[idx_mapping_np]
        graph_min_p = (
            self._min_p is not None
            and supports_vocab(logits.shape[-1])
            and bool(np.any(min_p != 0.0))
        )
        if np.any(min_p != 0.0) and not graph_min_p:
            # min_p reads the temperature-scaled logits, so temperature is
            # applied here and the graph divides by 1.
            temp = np.where(is_random, temperature, 1.0).astype(np.float32)
            req_logits.div_(self._to_device(temp).to(logits.dtype).unsqueeze(dim=1))
            probs = torch.nn.functional.softmax(req_logits, dim=-1)
            max_probs = torch.amax(probs, dim=-1, keepdim=True)
            threshold = max_probs * self._to_device(min_p).to(logits.dtype)[:, None]
            req_logits.masked_fill_(probs < threshold, float("-inf"))
        else:
            scale[:num_reqs][is_random] = temperature[is_random]

        top_k = states.top_k[idx_mapping_np]
        top_p = states.top_p[idx_mapping_np]
        k: np.ndarray | None = None
        p: np.ndarray | None = None
        if is_random.all() and rows == num_reqs:
            if (top_k < self.vocab_size).any():
                k = top_k.astype(np.int32)
            if (top_p < 1.0).any():
                p = top_p
        else:
            # A greedy or padding row is a top-k of one, and stays at the
            # temperature it is divided by.
            k = np.ones(rows, dtype=np.int32)
            k[:num_reqs][is_random] = top_k[is_random]
            if (top_p[is_random] < 1.0).any():
                p = np.ones(rows, dtype=np.float32)
                p[:num_reqs][is_random] = top_p[is_random]
        if not (graph_min_p or plan is not None):
            sampled = self._top_k_top_p(
                logits,
                self._graph_input("scale", scale),
                None if k is None else self._graph_input("k", k),
                None if p is None else self._graph_input("p", p),
            )
            return sampled.view(-1), logits

        # One graph for every filter combination: an unused one keeps all.
        keep_k = np.full(rows, logits.shape[-1], dtype=np.int32) if k is None else k
        keep_p = np.ones(rows, dtype=np.float32) if p is None else p
        filters = (
            self._graph_input("keep_k", keep_k),
            self._graph_input("keep_p", keep_p),
        )
        if graph_min_p:
            assert self._min_p is not None
            if plan is not None:
                # min_p reads the penalized logits.
                penalize = self._fused_graph("penalize", logits, plan)
                logits = penalize(logits, plan.cidx, plan.lanes)
            log_min_p = np.full(rows, -np.inf, dtype=np.float32)
            log_min_p[:num_reqs][min_p > 0] = np.log(min_p[min_p > 0])
            sampled = self._min_p(
                logits,
                self._graph_input("scale", scale),
                *filters,
                self._graph_input("log_min_p", log_min_p),
            )
        else:
            assert plan is not None
            sampled = self._fused_graph("top_k_top_p", logits, plan)(
                logits,
                plan.cidx,
                plan.lanes,
                self._graph_input("scale", scale),
                *filters,
            )
        return sampled.view(-1), logits

    def _to_device(self, host: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(host).to(self.device)

    def _graph_input(self, name: str, host: np.ndarray) -> torch.Tensor:
        """`host` on the device, copied again only when it changed. A decode
        step rarely changes its sampling params, and each small copy costs a
        sizable share of a sampling step. The graphs only read these inputs."""
        cached = self._graph_inputs.get(name)
        if (
            cached is not None
            and cached[0].dtype == host.dtype
            and np.array_equal(cached[0], host)
        ):
            return cached[1]
        device = self._to_device(host)
        self._graph_inputs[name] = (host.copy(), device)
        return device
