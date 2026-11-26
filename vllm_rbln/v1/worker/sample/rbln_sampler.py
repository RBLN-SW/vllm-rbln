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
the model-dtype logits, as the RBLN sampler always has: the processors, then
temperature and min_p when a row uses min_p. Processed logprobs need the eager
sampler.
"""

import numpy as np
import torch
from vllm.config.model import PROCESSED_LOGPROBS_MODES
from vllm.sampling_params import _SAMPLING_EPS

import vllm_rbln.envs as envs
from vllm_rbln.compilation import compile
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.worker.sample.sampler import Sampler

logger = init_logger(__name__)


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


def _compile(op):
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
    )


class RBLNSampler(Sampler):
    def __init__(self, *args, **kwargs) -> None:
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

    def raw_logprob_scores(self, logits: torch.Tensor) -> tuple[torch.Tensor, bool]:
        # Taken before the processing and the graphs change `logits` in place,
        # and read as is: the fp32 log-softmax, or a fp32 copy in raw_logits
        # mode, as the RBLN sampler always took them.
        if self.logprobs_mode == "raw_logprobs":
            return logits.log_softmax(dim=-1, dtype=torch.float32), True
        return logits.to(torch.float32), True

    def warm_up(self, logits: torch.Tensor) -> None:
        """Compile every graph a batch of `logits`' shape can reach."""
        rows = logits.shape[0]
        temperature = torch.full((rows,), 0.5, device=self.device)
        k = torch.ones(rows, dtype=torch.int32, device=self.device)
        p = torch.full((rows,), 0.9, device=self.device)
        self._greedy(logits.clone())
        for top_k, top_p in ((None, None), (None, p), (k, None), (k, p)):
            self._top_k_top_p(logits.clone(), temperature, top_k, top_p)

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
        self, logits: torch.Tensor, idx_mapping_np: np.ndarray, pos_np: np.ndarray
    ) -> None:
        if np.any(self.uses_logits_processors[idx_mapping_np]):
            for processor in self.logits_processors:
                processor.apply(logits, idx_mapping_np, pos_np)
            self.thinking_budget_state.apply(logits, idx_mapping_np, pos_np)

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
                "The RBLN sampling ops ignore per-request seeds; set "
                "VLLM_RBLN_SAMPLER=0 for seeded sampling."
            )

        # A view of the requests' rows: the processing writes through it.
        req_logits = logits[:num_reqs]
        self._process(req_logits, idx_mapping_np, pos_np)
        if not is_random.any():
            return self._greedy(logits).view(-1), logits

        scale = np.ones(rows, dtype=np.float32)
        min_p = states.min_p[idx_mapping_np]
        if np.any(min_p != 0.0):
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
        sampled = self._top_k_top_p(
            logits,
            self._to_device(scale),
            None if k is None else self._to_device(k),
            None if p is None else self._to_device(p),
        ).view(-1)
        return sampled, logits

    def _to_device(self, host: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(host).to(self.device)
