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
"""Wall-clock instrumentation for the vllm model path.

The shared context records execute_model through sample_tokens (or pool) as E2E
and sums the forward call, the sampler and the step's blocking reads as
MODEL + SAMPLE. A step that samples nothing waits for the device in the sampler's
place. Without asynchronous scheduling, sample_tokens ends on the read of the
sampled tokens that the executor would otherwise make after it returns; with it,
that read stays in the next step, as it does when serving. A speculator reads
them before drafting, so that read is in the sum and the drafter is not. A stage
before the last ends on a device wait, its hand-off being asynchronous.
With RBLN_RUNTIME_TIMER on, HOST OP sums the host-op time of timed runs completed
on the calling thread during the forward call. Each vision encoder run is
reported per staged input shape as ENCODER, through the device wait its CPU copy
would make. Warm-up and the dynamic-KV materialize end with a device
synchronize, so the first measured pass does not wait behind their graph runs.
"""

import functools
import time

import rebel
import torch
from vllm.distributed import get_dp_group
from vllm.sequence import IntermediateTensors

from vllm_rbln import envs
from vllm_rbln.patches import register_patch
from vllm_rbln.v1.metrics.performance import (
    _CTX_ATTR,
    PerformanceContext,
    Phase,
    get_performance_context,
    metrics_enabled,
)
from vllm_rbln.v1.worker.async_utils import AsyncOutput
from vllm_rbln.v1.worker.dp_utils import BatchRoute
from vllm_rbln.v1.worker.dynamic_kv_sizer import DynamicKvSizer
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager
from vllm_rbln.v1.worker.model_runner import RBLNModelRunner
from vllm_rbln.v1.worker.worker import RBLNWorker

_execute_model = RBLNModelRunner.execute_model
_sample_tokens = RBLNModelRunner.sample_tokens
_pool = RBLNModelRunner.pool
_sample = RBLNModelRunner.sample
_postprocess_sampled = RBLNModelRunner.postprocess_sampled
_load_model = RBLNModelRunner.load_model
_warmup_model = RBLNModelRunner.warmup_model
_determine_batch_execution_and_padding = (
    RBLNModelRunner._determine_batch_execution_and_padding
)
_materialize = DynamicKvSizer.materialize
_compile_encoder = RBLNEncoderGraphManager.compile
_shutdown = RBLNWorker.shutdown

_ACTIVE_CTX: PerformanceContext | None = None


@functools.wraps(_execute_model)
def execute_model(self, *args, **kwargs):
    global _ACTIVE_CTX
    ctx = get_performance_context(self)
    if kwargs.get("dummy_run"):
        # Warm-up and an idle DP rank's dummy batch: no pass to measure.
        return _execute_model(self, *args, **kwargs)
    _ACTIVE_CTX = ctx
    ctx.start_pass()
    output = _execute_model(self, *args, **kwargs)
    # None and a stage's hand-off are closed by sample_tokens or pool; an output
    # here is a step with no forward, which nobody else would end.
    if output is not None and not isinstance(output, IntermediateTensors):
        ctx.end_pass()
    return output


@functools.wraps(_sample_tokens)
def sample_tokens(self, *args, **kwargs):
    output = _sample_tokens(self, *args, **kwargs)
    ctx = get_performance_context(self)
    if ctx.in_pass:
        start = time.perf_counter()
        if not isinstance(output, AsyncOutput):
            # A stage before the last: its hand-off does not wait on its compute.
            torch.rbln.synchronize()
        elif not self.scheduler_config.async_scheduling:
            output.sampled_token_ids()
        ctx.add_graph_time(time.perf_counter() - start)
    ctx.end_pass()
    return output


@functools.wraps(_pool)
def pool(self, *args, **kwargs):
    # The pooler's outputs are copied to the host inside the call.
    output = _pool(self, *args, **kwargs)
    get_performance_context(self).end_pass()
    return output


@functools.wraps(_sample)
def sample(self, hidden_states, input_batch, grammar_output):
    ctx = get_performance_context(self)
    if not ctx.in_pass:
        return _sample(self, hidden_states, input_batch, grammar_output)
    start = time.perf_counter()
    output = _sample(self, hidden_states, input_batch, grammar_output)
    # sample()'s early return: nothing reads this step's output, so the forward
    # would finish inside the next pass.
    if input_batch.window_offsets_np is None and not input_batch.num_sampled_np.any():
        torch.rbln.synchronize()
    ctx.add_graph_time(time.perf_counter() - start)
    return output


@functools.wraps(_postprocess_sampled)
def postprocess_sampled(self, *args, **kwargs):
    start = time.perf_counter()
    try:
        return _postprocess_sampled(self, *args, **kwargs)
    finally:
        get_performance_context(self).add_graph_time(time.perf_counter() - start)


@functools.wraps(_load_model)
def load_model(self, *args, **kwargs):
    _load_model(self, *args, **kwargs)
    model_forward = self.model_forward

    def timed_model_forward(*call_args, **call_kwargs):
        ctx = get_performance_context(self)
        if not ctx.in_pass:
            # Warm-up and dummy runs: skip the clock reads as well as the record.
            return model_forward(*call_args, **call_kwargs)
        host_op_before = rebel.get_accumulated_host_op_time_us()
        start = time.perf_counter()
        output = model_forward(*call_args, **call_kwargs)
        ctx.add_graph_time(time.perf_counter() - start)
        host_op_after = rebel.get_accumulated_host_op_time_us()
        if host_op_after is not None:
            ctx.add_host_op_time((host_op_after - (host_op_before or 0)) / 1e6)
        replays = envs.VLLM_RBLN_METRICS_PREFILL_REPLAYS
        if replays > 0 and ctx.phase is Phase.PREFILL:
            _replay_prefill(self, ctx, replays, model_forward, call_args, call_kwargs)
        return output

    self.model_forward = timed_model_forward


def _replay_prefill(runner, ctx, replays, model_forward, args, kwargs) -> None:
    # Rewriting a prefill's KV slots from the same inputs leaves the cache as it
    # was. A recurrent state would advance instead, and a data-parallel peer
    # would not join the replays' collectives.
    from vllm_rbln.v1.worker.model_states.mamba_hybrid import (
        RBLNMambaHybridModelState,
    )

    if isinstance(runner.model_state, RBLNMambaHybridModelState):
        raise RuntimeError(
            "VLLM_RBLN_METRICS_PREFILL_REPLAYS does not support models with "
            "recurrent state: each replay would advance it."
        )
    if get_dp_group().world_size > 1:
        raise RuntimeError(
            "VLLM_RBLN_METRICS_PREFILL_REPLAYS does not support data parallelism: "
            "the other ranks would not join the replays' collectives."
        )
    # The pass's own wait for its forward, made here instead of in the sampler.
    start = time.perf_counter()
    torch.rbln.synchronize()
    ctx.add_graph_time(time.perf_counter() - start)
    runs = []
    for _ in range(replays):
        start = time.perf_counter()
        model_forward(*args, **kwargs)
        torch.rbln.synchronize()
        runs.append(time.perf_counter() - start)
    ctx.add_replay(min(runs), sum(runs))


@functools.wraps(_compile_encoder)
def compile_encoder(self, *args, **kwargs):
    _compile_encoder(self, *args, **kwargs)
    encoder = self.encoder

    def timed_encoder(*inputs):
        ctx = _ACTIVE_CTX
        if ctx is None or not ctx.in_pass:
            return encoder(*inputs)
        start = time.perf_counter()
        output = encoder(*inputs)
        # The caller's CPU copy would wait here.
        torch.rbln.synchronize()
        ctx.record_encoder(
            "x".join(map(str, inputs[0].shape)), time.perf_counter() - start
        )
        return output

    self.encoder = timed_encoder


@functools.wraps(_determine_batch_execution_and_padding)
def determine_batch_execution_and_padding(
    self, num_reqs, query_len, is_prefill, **kwargs
):
    result = _determine_batch_execution_and_padding(
        self, num_reqs, query_len, is_prefill, **kwargs
    )
    batch_desc, _, route = result
    if batch_desc is None:
        # A drained group runs nothing, so no pass opens.
        return result
    if is_prefill:
        phase = Phase.PREFILL
    elif route is BatchRoute.ANY_PREFILL:
        phase = Phase.PADDED_DECODE
    else:
        phase = Phase.DECODE
    # A no-op on the dummy run, which reaches this with no pass open.
    get_performance_context(self).mark_phase(phase)
    return result


@functools.wraps(_warmup_model)
def warmup_model(self, *args, **kwargs):
    _warmup_model(self, *args, **kwargs)
    torch.rbln.synchronize()


@functools.wraps(_materialize)
def materialize(self, *args, **kwargs):
    _materialize(self, *args, **kwargs)
    torch.rbln.synchronize()


@functools.wraps(_shutdown)
def shutdown(self):
    # The runner is built in init_device(), not __init__, so a worker that failed
    # before that has none and must still tear down.
    runner = getattr(self, "model_runner", None)
    ctx = getattr(runner, _CTX_ATTR, None)
    if ctx is not None:
        ctx.print_stats()
    _shutdown(self)


_RUNNER = "vllm_rbln.v1.worker.model_runner.RBLNModelRunner"


def _register_patches() -> None:
    for target, replacement, reason in (
        (
            f"{_RUNNER}.execute_model",
            execute_model,
            "Opens the measured pass. The runner cannot mark its own boundary without "
            "carrying metrics code on the serving path.",
        ),
        (
            f"{_RUNNER}.sample_tokens",
            sample_tokens,
            "Closes the measured pass, which spans two inbound calls, through the "
            "read or device wait that ends the step.",
        ),
        (
            f"{_RUNNER}.pool",
            pool,
            "Closes a pooling model's pass, which ends in the pooler instead of "
            "sample_tokens.",
        ),
        (
            f"{_RUNNER}.sample",
            sample,
            "Times the logits and sampler graphs, and waits for the forward on a step "
            "that samples nothing, where no read follows.",
        ),
        (
            f"{_RUNNER}.postprocess_sampled",
            postprocess_sampled,
            "Holds the read of the sampled tokens a speculator drafts from, which "
            "waits for the forward and the sampler.",
        ),
        (
            f"{_RUNNER}.load_model",
            load_model,
            "Wraps the compiled model_forward once it exists; it is an instance "
            "attribute, so it cannot be replaced through the registry.",
        ),
        (
            "vllm_rbln.v1.worker.encoder_graph.RBLNEncoderGraphManager.compile",
            compile_encoder,
            "Wraps the compiled vision encoder, an instance attribute, so each run "
            "is timed through the device wait its CPU copy makes.",
        ),
        (
            f"{_RUNNER}._determine_batch_execution_and_padding",
            determine_batch_execution_and_padding,
            "Reads the pass phase where it is decided; the padded batch is a local "
            "of execute_model.",
        ),
        (
            f"{_RUNNER}.warmup_model",
            warmup_model,
            "Graph runs return before the device finishes them; without a drain the "
            "first measured pass waits behind the warm-up graphs.",
        ),
        (
            "vllm_rbln.v1.worker.dynamic_kv_sizer.DynamicKvSizer.materialize",
            materialize,
            "Runs every graph again after the KV resize, just before the first "
            "request; without a drain the first measured prefill waits behind them.",
        ),
        (
            "vllm_rbln.v1.worker.worker.RBLNWorker.shutdown",
            shutdown,
            "Reports the collected metrics before teardown; the worker holds the only "
            "shutdown hook that still has the runner.",
        ),
    ):
        register_patch(
            target=target,
            reason=reason,
            key=f"vllm_rbln.patches.metrics.{target.rsplit('.', 1)[-1]}",
            owner_module="vllm_rbln.patches.metrics",
            condition=metrics_enabled,
        )(replacement)


_register_patches()
