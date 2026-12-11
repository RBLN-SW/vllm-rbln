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

import json
import types
from typing import Any

import numpy as np
import pytest
import torch
from vllm.sequence import IntermediateTensors

import vllm_rbln.envs as envs
import vllm_rbln.patches.metrics as pm
import vllm_rbln.v1.metrics.performance as wm
from vllm_rbln.patches import registry
from vllm_rbln.v1.worker.async_utils import AsyncOutput
from vllm_rbln.v1.worker.dp_utils import BatchDescriptor, BatchRoute

MS = 0.001


class _Clock:
    # Stands in for the time module; only perf_counter is used.
    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _Runner:
    """Stands in for the runner attributes the wrappers read."""

    def __init__(self, *, async_scheduling: bool = True, **attrs) -> None:
        self.max_num_tokens = 128
        self.scheduler_config = types.SimpleNamespace(async_scheduling=async_scheduling)
        self.model_forward: Any = None
        self.__dict__.update(attrs)


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(pm, "time", fake)
    monkeypatch.setattr(wm, "time", fake)
    return fake


@pytest.fixture
def ctx(monkeypatch):
    # The rank tag reads the parallelism groups; it is irrelevant here.
    monkeypatch.setattr(wm, "_rank_tag", lambda: "")
    return wm.PerformanceContext("runner")


@pytest.fixture
def device_waits(monkeypatch, clock):
    """torch.rbln.synchronize, as a 5 ms wait the test can count."""
    waits: list[str] = []

    def synchronize():
        waits.append("sync")
        clock.advance(5 * MS)

    monkeypatch.setattr(pm.torch.rbln, "synchronize", synchronize, raising=False)
    return waits


def run_pass(ctx, clock, *, phase, before=0.0, model=0.0, sample=None, after=0.0):
    """Drive one pass the way the patched runner methods do.

    ``sample=None`` is a pass whose sampler never ran: a step that samples nothing,
    or a stage before the last.
    """
    ctx.start_pass()
    clock.advance(before)
    ctx.mark_phase(phase)
    clock.advance(model)
    ctx.add_graph_time(model)
    if sample is not None:
        clock.advance(sample)
        ctx.add_graph_time(sample)
    clock.advance(after)
    ctx.end_pass()


def _desc(num_tokens_padded):
    """A decode batch descriptor with the specified padded token count."""
    return BatchDescriptor(
        num_reqs_padded=4, query_len=1, num_tokens_padded=num_tokens_padded
    )


def _async_output(read=lambda: None):
    """An AsyncOutput whose sampled-token read is `read`."""
    output = AsyncOutput.__new__(AsyncOutput)
    output.sampled_token_ids = read
    return output


def _input_batch(*, num_sampled, window_offsets=None):
    return types.SimpleNamespace(
        num_sampled_np=np.array(num_sampled), window_offsets_np=window_offsets
    )


def _decode_pass(monkeypatch, *, sample_ms=0.0, clock=None):
    """Stub the runner methods one decode pass calls."""
    monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: None)
    monkeypatch.setattr(
        pm,
        "_determine_batch_execution_and_padding",
        lambda self, *a, **k: (_desc(64), None, BatchRoute.AGREED),
    )

    def sample(self, *args):
        if clock is not None:
            clock.advance(sample_ms)
        return "sampled"

    monkeypatch.setattr(pm, "_sample", sample)


def _run_decode_pass(runner):
    pm.execute_model(runner, "scheduler_output")
    pm.determine_batch_execution_and_padding(runner, 1, 1, False)
    pm.sample(runner, "hidden", _input_batch(num_sampled=[1]), None)
    return pm.sample_tokens(runner, None)


class TestMetrics:
    def test_record_appends_latency(self):
        m = wm._Metrics()
        m.record(0.01)
        m.record(0.02)
        assert m.latencies == [0.01, 0.02]
        assert m.call_count == 2

    def test_mean_latency_ms_scales_to_ms(self):
        m = wm._Metrics()
        m.record(0.01)
        m.record(0.03)
        assert m.mean_latency_ms() == 20.0  # mean 0.02 s -> 20 ms

    def test_empty_metrics_report_zero_and_no_percentiles(self):
        m = wm._Metrics()
        assert m.mean_latency_ms() == 0.0
        assert m.latency_percentiles_ms() == {}

    def test_percentile_keys_and_ms_scaling(self):
        m = wm._Metrics()
        for v in (0.01, 0.02, 0.03):
            m.record(v)
        pct = m.latency_percentiles_ms()
        assert set(pct) == {"p50", "p90", "p99"}
        assert pct["p50"] == 20.0  # median of [10,20,30] ms

    def test_to_dict_carries_count_and_latencies_only(self):
        m = wm._Metrics()
        m.record(0.01)
        assert set(m.to_dict()) == {
            "call_count",
            "mean_latency_ms",
            "latency_percentiles_ms",
        }


class TestPassAccounting:
    def test_e2e_covers_the_whole_pass_and_graph_covers_the_calls(self, ctx, clock):
        run_pass(
            ctx,
            clock,
            phase=wm.Phase.PREFILL,
            before=1 * MS,
            model=8 * MS,
            sample=2 * MS,
            after=1 * MS,
        )
        assert ctx._e2e[wm.Phase.PREFILL].mean_latency_ms() == pytest.approx(12.0)
        # MODEL + SAMPLE is the sum of the two calls; the 2ms outside them is the host
        # overhead the difference of the two means is read for.
        assert ctx._graph[wm.Phase.PREFILL].mean_latency_ms() == pytest.approx(10.0)

    def test_counts_stay_equal_across_the_two_sections(self, ctx, clock):
        for _ in range(3):
            run_pass(ctx, clock, phase=wm.Phase.DECODE, model=8 * MS, sample=1 * MS)
            clock.advance(5 * MS)
        run_pass(ctx, clock, phase=wm.Phase.DECODE, model=8 * MS)  # sampler-less

        assert ctx._graph[wm.Phase.DECODE].call_count == 4
        assert ctx._e2e[wm.Phase.DECODE].call_count == 4

    def test_time_between_passes_is_excluded(self, ctx, clock):
        for _ in range(2):
            run_pass(ctx, clock, phase=wm.Phase.DECODE, model=1 * MS)
            clock.advance(10 * MS)  # engine and idle time between passes
        assert ctx._e2e[wm.Phase.DECODE].latencies == pytest.approx([1 * MS, 1 * MS])

    def test_pass_without_a_phase_is_dropped(self, ctx, clock):
        # Empty batch, or KV send/recv with no forward work.
        ctx.start_pass()
        clock.advance(1 * MS)
        ctx.add_graph_time(1 * MS)
        ctx.end_pass()
        assert ctx._e2e == {} and ctx._graph == {}

    def test_pass_without_graph_time_is_dropped(self, ctx, clock):
        # A pass that set its phase but raised before the forward.
        ctx.start_pass()
        ctx.mark_phase(wm.Phase.DECODE)
        clock.advance(1 * MS)
        ctx.end_pass()
        assert ctx._e2e == {} and ctx._graph == {}

    def test_end_without_start_is_a_noop(self, ctx, clock):
        ctx.end_pass()
        assert ctx._e2e == {} and ctx._graph == {}

    def test_second_end_does_not_record_again(self, ctx, clock):
        run_pass(ctx, clock, phase=wm.Phase.DECODE, model=1 * MS)
        clock.advance(5 * MS)
        ctx.end_pass()
        assert ctx._e2e[wm.Phase.DECODE].call_count == 1

    def test_phase_and_graph_time_do_not_carry_over(self, ctx, clock):
        run_pass(ctx, clock, phase=wm.Phase.DECODE, model=1 * MS)
        ctx.start_pass()
        clock.advance(5 * MS)
        ctx.end_pass()  # no phase, no graph time this time
        assert ctx._e2e[wm.Phase.DECODE].call_count == 1
        assert ctx._graph[wm.Phase.DECODE].latencies == pytest.approx([1 * MS])

    def test_host_op_time_is_recorded_only_for_passes_that_report_it(self, ctx, clock):
        ctx.start_pass()
        ctx.mark_phase(wm.Phase.DECODE)
        ctx.add_graph_time(8 * MS)
        ctx.add_host_op_time(2 * MS)
        ctx.end_pass()
        run_pass(ctx, clock, phase=wm.Phase.DECODE, model=8 * MS)
        assert ctx._host_op[wm.Phase.DECODE].latencies == pytest.approx([2 * MS])
        assert ctx._graph[wm.Phase.DECODE].call_count == 2

    def test_marks_outside_a_pass_are_ignored(self, ctx, clock):
        # Warm-up and dummy runs reach the same code with no pass open.
        ctx.mark_phase(wm.Phase.PREFILL)
        ctx.add_graph_time(9 * MS)
        assert not ctx.in_pass
        run_pass(ctx, clock, phase=wm.Phase.DECODE, model=1 * MS)
        assert ctx._graph[wm.Phase.DECODE].latencies == pytest.approx([1 * MS])


class TestReporting:
    def _labels(self, ctx, monkeypatch):
        monkeypatch.setattr(envs, "VLLM_RBLN_METRICS_DIR", "")
        captured: list[str] = []
        monkeypatch.setattr(wm.logger, "info", lambda fmt, msg: captured.append(msg))
        ctx.print_stats()
        return [
            line.removesuffix(" METRICS:")
            for line in captured[0].split("\n")
            if line.endswith("METRICS:")
        ]

    def test_sections_are_grouped_by_range_then_phase_order(
        self, ctx, clock, monkeypatch
    ):
        run_pass(ctx, clock, phase=wm.Phase.PADDED_DECODE, model=3 * MS)
        run_pass(ctx, clock, phase=wm.Phase.PREFILL, model=10 * MS, sample=2 * MS)
        run_pass(ctx, clock, phase=wm.Phase.DECODE, model=8 * MS, sample=1 * MS)

        # Phase order follows the enum, not the order the phases were seen.
        assert self._labels(ctx, monkeypatch) == [
            "MODEL + SAMPLE (PREFILL)",
            "MODEL + SAMPLE (DECODE)",
            "MODEL + SAMPLE (PADDED DECODE)",
            "E2E (PREFILL)",
            "E2E (DECODE)",
            "E2E (PADDED DECODE)",
        ]

    def test_host_op_section_sits_between_the_graph_and_e2e(
        self, ctx, clock, monkeypatch
    ):
        ctx.start_pass()
        ctx.mark_phase(wm.Phase.DECODE)
        ctx.add_graph_time(8 * MS)
        ctx.add_host_op_time(2 * MS)
        ctx.end_pass()
        assert self._labels(ctx, monkeypatch) == [
            "MODEL + SAMPLE (DECODE)",
            "HOST OP (DECODE)",
            "E2E (DECODE)",
        ]

    def test_replay_section_follows_e2e(self, ctx, clock, monkeypatch):
        ctx.start_pass()
        ctx.mark_phase(wm.Phase.PREFILL)
        ctx.add_graph_time(8 * MS)
        ctx.add_replay(6 * MS, 20 * MS)
        ctx.end_pass()
        assert self._labels(ctx, monkeypatch) == [
            "MODEL + SAMPLE (PREFILL)",
            "E2E (PREFILL)",
            "DEVICE REPLAY (PREFILL)",
        ]

    def test_unseen_phase_is_omitted(self, ctx, clock, monkeypatch):
        run_pass(ctx, clock, phase=wm.Phase.DECODE, model=8 * MS, sample=1 * MS)
        assert self._labels(ctx, monkeypatch) == [
            "MODEL + SAMPLE (DECODE)",
            "E2E (DECODE)",
        ]

    def test_print_stats_with_no_data(self, ctx, monkeypatch):
        assert self._labels(ctx, monkeypatch) == []

    def test_encoder_sections_follow_the_passes_smallest_bucket_first(
        self, ctx, clock, monkeypatch
    ):
        run_pass(ctx, clock, phase=wm.Phase.PREFILL, model=10 * MS, sample=2 * MS)
        ctx.record_encoder("5184x1176", 40 * MS)
        ctx.record_encoder("576x1176", 5 * MS)

        assert self._labels(ctx, monkeypatch) == [
            "MODEL + SAMPLE (PREFILL)",
            "E2E (PREFILL)",
            "ENCODER (576x1176)",
            "ENCODER (5184x1176)",
        ]


class TestWriteMetricsJson:
    def test_no_metrics_dir_skips_write(self, monkeypatch, tmp_path):
        monkeypatch.setattr(envs, "VLLM_RBLN_METRICS_DIR", "")
        wm._write_metrics_json("runner", "", {})  # must not raise
        assert list(tmp_path.iterdir()) == []

    def test_writes_payload_with_section_dicts(self, monkeypatch, tmp_path):
        monkeypatch.setattr(envs, "VLLM_RBLN_METRICS_DIR", str(tmp_path))
        m = wm._Metrics()
        m.record(0.01)
        wm._write_metrics_json("runner", "", {"E2E (DECODE)": m})
        data = json.loads((tmp_path / "metrics.json").read_text())
        assert data["name"] == "runner" and data["rank"] == ""
        assert data["sections"]["E2E (DECODE)"]["call_count"] == 1

    def test_rank_tag_lowercased_into_filename_suffix(self, monkeypatch, tmp_path):
        monkeypatch.setattr(envs, "VLLM_RBLN_METRICS_DIR", str(tmp_path))
        wm._write_metrics_json("runner", "TP1 DP0", {})
        assert (tmp_path / "metrics_tp1_dp0.json").exists()


class TestRankTag:
    @staticmethod
    def _grp(world, rank):
        return types.SimpleNamespace(world_size=world, rank_in_group=rank)

    def _patch_groups(self, monkeypatch, tp, pp, dp, ep):
        import vllm.distributed as d

        monkeypatch.setattr(d, "get_tp_group", lambda: tp)
        monkeypatch.setattr(d, "get_pp_group", lambda: pp)
        monkeypatch.setattr(d, "get_dp_group", lambda: dp)
        monkeypatch.setattr(d, "get_ep_group", lambda: ep)

    def test_degree_one_axes_are_excluded(self, monkeypatch):
        one = self._grp(1, 0)
        self._patch_groups(monkeypatch, one, one, one, one)
        assert wm._rank_tag() == ""

    def test_only_multi_degree_axes_in_fixed_order(self, monkeypatch):
        self._patch_groups(
            monkeypatch,
            tp=self._grp(2, 1),
            pp=self._grp(1, 0),
            dp=self._grp(4, 3),
            ep=self._grp(1, 0),
        )
        assert wm._rank_tag() == "TP1 DP3"

    def test_group_lookup_failure_yields_empty(self, monkeypatch):
        import vllm.distributed as d

        def boom():
            raise RuntimeError("group not initialized")

        for name in ("get_tp_group", "get_pp_group", "get_dp_group", "get_ep_group"):
            monkeypatch.setattr(d, name, boom)
        assert wm._rank_tag() == ""


class TestRenderMetrics:
    def test_no_data_branch(self):
        assert wm._render_metrics("E2E (DECODE)", wm._Metrics()) == [
            "E2E (DECODE) METRICS: No data recorded"
        ]

    def test_p50_is_labelled_median(self):
        m = wm._Metrics()
        m.record(0.01)
        text = "\n".join(wm._render_metrics("E2E (PREFILL)", m))
        assert "Median latency (ms)" in text
        assert "P90 latency (ms)" in text

    def test_report_wraps_sections_with_named_header(self):
        m = wm._Metrics()
        m.record(0.01)
        text = "\n".join(wm._render_metrics_report("runner", {"E2E (DECODE)": m}))
        assert "PERFORMANCE STATISTICS [runner]" in text
        assert "E2E (DECODE) METRICS:" in text


class TestPhase:
    @pytest.mark.parametrize(
        "is_prefill, route, num_tokens_padded, expected",
        [
            (True, BatchRoute.LOCAL, None, wm.Phase.PREFILL),
            (True, BatchRoute.ANY_PREFILL, 128, wm.Phase.PREFILL),
            (False, BatchRoute.ANY_PREFILL, 128, wm.Phase.PADDED_DECODE),
            (False, BatchRoute.AGREED, 64, wm.Phase.DECODE),
            (False, BatchRoute.LOCAL, None, wm.Phase.DECODE),
        ],
    )
    def test_phase_follows_the_batch_route(
        self, monkeypatch, is_prefill, route, num_tokens_padded, expected
    ):
        padding = (_desc(num_tokens_padded), None, route)
        monkeypatch.setattr(
            pm, "_determine_batch_execution_and_padding", lambda self, *a, **k: padding
        )
        runner = _Runner()
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        assert (
            pm.determine_batch_execution_and_padding(runner, 1, 1, is_prefill)
            == padding
        )
        assert ctx._phase is expected

    @pytest.mark.parametrize(
        "route, expected",
        [
            (BatchRoute.UNSPECIALIZED, wm.Phase.DECODE),
            (BatchRoute.ANY_PREFILL, wm.Phase.PADDED_DECODE),
        ],
    )
    def test_dp_routes_with_the_same_padding_have_different_phases(
        self, monkeypatch, route, expected
    ):
        from vllm_rbln.v1.worker import model_runner

        monkeypatch.setattr(
            model_runner,
            "coordinate_batch_across_dp",
            lambda **kwargs: (
                _desc(128),
                route,
                types.SimpleNamespace(num_tokens_across_dp=None),
            ),
        )
        runner = _Runner(dp_size=2, dp_rank=0, shape_config=object(), dp_status=None)
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        pm.determine_batch_execution_and_padding(runner, 4, 1, False)

        assert ctx._phase is expected

    def test_phase_is_not_marked_outside_a_pass(self, monkeypatch):
        # The dummy run reaches the same method with no pass open.
        monkeypatch.setattr(
            pm,
            "_determine_batch_execution_and_padding",
            lambda self, *a, **k: (_desc(128), None, BatchRoute.ANY_PREFILL),
        )
        runner = _Runner()
        ctx = wm.get_performance_context(runner)

        pm.determine_batch_execution_and_padding(runner, 1, 1, False)
        assert ctx._phase is None


class TestPassBoundary:
    def test_a_dummy_run_opens_no_pass(self, monkeypatch):
        # Warm-up and an idle DP rank's dummy batch run through execute_model.
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: None)
        runner = _Runner()

        pm.execute_model(runner, "scheduler_output", dummy_run=True)
        assert not wm.get_performance_context(runner).in_pass

    @pytest.mark.parametrize(
        "output", [None, IntermediateTensors({})], ids=["last-stage", "hand-off"]
    )
    def test_a_forward_leaves_the_pass_open_for_sample_tokens(
        self, monkeypatch, output
    ):
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: output)
        runner = _Runner()

        assert pm.execute_model(runner, "scheduler_output") is output
        assert wm.get_performance_context(runner).in_pass

    def test_a_step_without_a_forward_ends_the_pass(self, monkeypatch):
        # The engine calls sample_tokens only after a None, so nobody else would end it.
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: "output")
        runner = _Runner()

        assert pm.execute_model(runner, "scheduler_output") == "output"
        assert not wm.get_performance_context(runner).in_pass

    def test_the_pooler_ends_the_pass(self, monkeypatch):
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: None)
        monkeypatch.setattr(pm, "_pool", lambda self: "pooled")
        runner = _Runner()

        pm.execute_model(runner, "scheduler_output")
        assert pm.pool(runner) == "pooled"
        assert not wm.get_performance_context(runner).in_pass

    def test_whole_pass_records_one_sample_per_section(self, monkeypatch):
        _decode_pass(monkeypatch)
        monkeypatch.setattr(pm, "_sample_tokens", lambda self, *a: _async_output())
        runner = _Runner()

        _run_decode_pass(runner)

        ctx = wm.get_performance_context(runner)
        assert not ctx.in_pass
        assert ctx._e2e[wm.Phase.DECODE].call_count == 1
        assert ctx._graph[wm.Phase.DECODE].call_count == 1

    def test_a_raising_pass_does_not_corrupt_the_next_one(self, monkeypatch, clock):
        def boom(self, *args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(pm, "_execute_model", boom)
        runner = _Runner()
        with pytest.raises(RuntimeError, match="boom"):
            pm.execute_model(runner, "scheduler_output")
        ctx = wm.get_performance_context(runner)
        assert ctx.in_pass  # left open: there is no abort path by design

        clock.advance(50 * MS)  # time the failed pass must not claim
        _decode_pass(monkeypatch)

        def sample_tokens(self, *args):
            clock.advance(2 * MS)
            return _async_output()

        monkeypatch.setattr(pm, "_sample_tokens", sample_tokens)
        _run_decode_pass(runner)

        # One record, timed from the second start_pass -- none of the 50ms before it.
        recorded = ctx._e2e[wm.Phase.DECODE]
        assert recorded.latencies == pytest.approx([2 * MS])

    def test_graph_time_from_a_failed_pass_does_not_leak(self, monkeypatch, clock):
        """A pass that raised after its forward must not lend its time to the next."""

        def boom(self, *args, **kwargs):
            raise RuntimeError("boom")

        _decode_pass(monkeypatch, sample_ms=7 * MS, clock=clock)
        monkeypatch.setattr(pm, "_sample_tokens", boom)
        runner = _Runner()
        with pytest.raises(RuntimeError, match="boom"):
            _run_decode_pass(runner)

        _decode_pass(monkeypatch, sample_ms=1 * MS, clock=clock)
        monkeypatch.setattr(pm, "_sample_tokens", lambda self, *a: _async_output())
        _run_decode_pass(runner)

        graph = wm.get_performance_context(runner)._graph[wm.Phase.DECODE]
        assert graph.latencies == pytest.approx([1 * MS])


class TestStepEnd:
    """What sample_tokens waits for before it closes the pass: the read the V1
    runner made, and nothing it did not."""

    def _end_pass(self, monkeypatch, runner, output):
        monkeypatch.setattr(pm, "_sample_tokens", lambda self, *a: output)
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()
        ctx.mark_phase(wm.Phase.DECODE)
        ctx.add_graph_time(1 * MS)
        assert pm.sample_tokens(runner, None) is output
        assert not ctx.in_pass
        return ctx._graph[wm.Phase.DECODE].latencies

    def test_without_async_scheduling_the_read_of_the_tokens_ends_the_step(
        self, monkeypatch, clock, device_waits
    ):
        reads = []

        def read():
            reads.append("read")
            clock.advance(4 * MS)

        graph = self._end_pass(
            monkeypatch, _Runner(async_scheduling=False), _async_output(read)
        )
        assert reads == ["read"] and not device_waits
        assert graph == pytest.approx([5 * MS])

    def test_with_async_scheduling_the_read_stays_in_the_next_step(
        self, monkeypatch, clock, device_waits
    ):
        reads = []
        graph = self._end_pass(
            monkeypatch,
            _Runner(async_scheduling=True),
            _async_output(lambda: reads.append("read")),
        )
        assert not reads and not device_waits
        assert graph == pytest.approx([1 * MS])

    def test_a_stage_before_the_last_waits_for_its_compute(
        self, monkeypatch, clock, device_waits
    ):
        # Its hand-off is sent asynchronously, so nothing else waits on the forward.
        graph = self._end_pass(monkeypatch, _Runner(), "kv-connector-output")
        assert device_waits == ["sync"]
        assert graph == pytest.approx([6 * MS])

    def test_no_wait_outside_a_pass(self, monkeypatch, device_waits):
        reads = []
        output = _async_output(lambda: reads.append("read"))
        monkeypatch.setattr(pm, "_sample_tokens", lambda self, *a: output)

        pm.sample_tokens(_Runner(async_scheduling=False), None)
        assert not reads and not device_waits


class TestSample:
    @pytest.mark.parametrize(
        "batch, waits",
        [
            pytest.param(_input_batch(num_sampled=[1, 0]), [], id="samples"),
            pytest.param(_input_batch(num_sampled=[0, 0]), ["sync"], id="no-sample"),
            # A verification window runs the sampler even with nothing sampled yet.
            pytest.param(
                _input_batch(num_sampled=[0], window_offsets=np.array([0])),
                [],
                id="verifies",
            ),
        ],
    )
    def test_only_a_step_that_samples_nothing_waits_for_the_forward(
        self, monkeypatch, clock, device_waits, batch, waits
    ):
        def sample(self, *args):
            clock.advance(1 * MS)
            return "sampled"

        monkeypatch.setattr(pm, "_sample", sample)
        runner = _Runner()
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        assert pm.sample(runner, "hidden", batch, None) == "sampled"
        assert device_waits == waits
        assert ctx._graph_latency == pytest.approx((1 + 5 * len(waits)) * MS)

    @pytest.mark.parametrize(
        "num_sampled, early", [([0, 0], True), ([1, 0], False)], ids=["no", "yes"]
    )
    def test_the_wait_matches_the_runners_own_early_return(self, num_sampled, early):
        # The wrapper repeats sample()'s condition; the runner must agree with it.
        class LogitsRan(Exception):
            pass

        def compute_logits(hidden_states):
            raise LogitsRan

        runner = types.SimpleNamespace(
            compute_logits=compute_logits,
            _sample_hidden_states=lambda batch, hidden_states: hidden_states,
        )
        batch = types.SimpleNamespace(
            num_sampled_np=np.array(num_sampled), window_offsets_np=None, num_reqs=2
        )
        if early:
            pm._sample(runner, torch.zeros(2, 4), batch, None)
        else:
            with pytest.raises(LogitsRan):
                pm._sample(runner, torch.zeros(2, 4), batch, None)

    def test_the_sampler_is_not_timed_outside_a_pass(self, monkeypatch, device_waits):
        monkeypatch.setattr(pm, "_sample", lambda self, *a: "sampled")
        runner = _Runner()

        pm.sample(runner, "hidden", _input_batch(num_sampled=[0]), None)
        assert not device_waits
        assert wm.get_performance_context(runner)._graph_latency is None

    def test_the_read_a_speculator_drafts_from_is_graph_time(self, monkeypatch, clock):
        def postprocess(self, *args):
            clock.advance(3 * MS)

        monkeypatch.setattr(pm, "_postprocess_sampled", postprocess)
        runner = _Runner()
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        pm.postprocess_sampled(runner, "input_batch", "async_output", "num_sampled")
        assert ctx._graph_latency == pytest.approx(3 * MS)


class TestModelForward:
    def test_the_forward_is_timed_only_inside_a_pass(self, monkeypatch, clock):
        calls: list[dict] = []

        def fake_load_model(self):
            def model_forward(**kwargs):
                calls.append(kwargs)
                clock.advance(1 * MS)
                return "hidden"

            self.model_forward = model_forward

        monkeypatch.setattr(pm, "_load_model", fake_load_model)
        runner = _Runner()
        pm.load_model(runner)
        ctx = wm.get_performance_context(runner)

        assert runner.model_forward(step=1) == "hidden"  # warm-up
        assert ctx._graph_latency is None

        ctx.start_pass()
        runner.model_forward(step=2)
        assert ctx._graph_latency == pytest.approx(1 * MS)
        assert calls == [{"step": 1}, {"step": 2}]

    @pytest.mark.parametrize(
        "before, run_times_us, expected",
        [
            pytest.param(1000, [1500], [1.5 * MS], id="one-run"),
            pytest.param(1000, [600, 900], [1.5 * MS], id="multiple-runs"),
            pytest.param(1000, [], [0], id="no-run"),
            pytest.param(None, [1500], [1.5 * MS], id="first-run"),
            pytest.param(None, [0], [0], id="first-zero-time-run"),
            pytest.param(None, [], [], id="no-timed-run"),
        ],
    )
    def test_the_calls_accumulated_host_op_time_joins_the_pass(
        self, monkeypatch, before, run_times_us, expected
    ):
        accumulated_us = before

        def fake_load_model(self):
            def model_forward():
                nonlocal accumulated_us
                for elapsed_us in run_times_us:
                    accumulated_us = (accumulated_us or 0) + elapsed_us
                return "hidden"

            self.model_forward = model_forward

        monkeypatch.setattr(pm, "_load_model", fake_load_model)
        monkeypatch.setattr(
            pm.rebel, "get_accumulated_host_op_time_us", lambda: accumulated_us
        )
        runner = _Runner()
        pm.load_model(runner)
        ctx = wm.get_performance_context(runner)

        ctx.start_pass()
        ctx.mark_phase(wm.Phase.DECODE)
        assert runner.model_forward() == "hidden"
        ctx.end_pass()
        assert ctx._host_op[wm.Phase.DECODE].latencies == pytest.approx(expected)


class TestPrefillReplay:
    @pytest.fixture
    def runner(self, monkeypatch, clock, device_waits):
        """A runner whose forward takes 2 ms, then 3, 1 and 4 ms on replay."""
        durations = iter([2 * MS, 3 * MS, 1 * MS, 4 * MS])
        calls: list[tuple] = []

        def fake_load_model(self):
            def model_forward(*args, **kwargs):
                calls.append((args, kwargs))
                clock.advance(next(durations))
                return f"hidden{len(calls)}"

            self.model_forward = model_forward

        monkeypatch.setattr(pm, "_load_model", fake_load_model)
        monkeypatch.setattr(pm.rebel, "get_accumulated_host_op_time_us", lambda: None)
        monkeypatch.setattr(
            pm, "get_dp_group", lambda: types.SimpleNamespace(world_size=1)
        )
        runner = _Runner(model_state=object())
        pm.load_model(runner)
        runner.calls = calls
        return runner

    @staticmethod
    def _open(runner, phase):
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()
        ctx.mark_phase(phase)
        return ctx

    def test_a_prefill_records_its_fastest_replay_outside_the_pass(
        self, runner, monkeypatch, device_waits
    ):
        monkeypatch.setenv("VLLM_RBLN_METRICS_PREFILL_REPLAYS", "3")
        ctx = self._open(runner, wm.Phase.PREFILL)
        assert runner.model_forward("idx", input_ids="ids") == "hidden1"
        ctx.end_pass()

        assert runner.calls == [(("idx",), {"input_ids": "ids"})] * 4
        assert device_waits == ["sync"] * 4
        # Each replay runs through its 5 ms device wait: 3+5, 1+5, 4+5.
        assert ctx._replay[wm.Phase.PREFILL].latencies == pytest.approx([6 * MS])
        # The forward and its own wait; the replays are in neither section.
        assert ctx._graph[wm.Phase.PREFILL].latencies == pytest.approx([7 * MS])
        assert ctx._e2e[wm.Phase.PREFILL].latencies == pytest.approx([7 * MS])

    @pytest.mark.parametrize(
        "phase, replays",
        [
            pytest.param(wm.Phase.DECODE, "3", id="decode"),
            pytest.param(wm.Phase.PADDED_DECODE, "3", id="padded-decode"),
            pytest.param(wm.Phase.PREFILL, "0", id="not-asked"),
        ],
    )
    def test_only_an_asked_for_prefill_is_replayed(
        self, runner, monkeypatch, device_waits, phase, replays
    ):
        monkeypatch.setenv("VLLM_RBLN_METRICS_PREFILL_REPLAYS", replays)
        ctx = self._open(runner, phase)
        runner.model_forward()
        ctx.end_pass()
        assert len(runner.calls) == 1
        assert device_waits == []
        assert not ctx._replay

    def test_refused_with_data_parallelism(self, runner, monkeypatch):
        monkeypatch.setenv("VLLM_RBLN_METRICS_PREFILL_REPLAYS", "3")
        monkeypatch.setattr(
            pm, "get_dp_group", lambda: types.SimpleNamespace(world_size=2)
        )
        self._open(runner, wm.Phase.PREFILL)
        with pytest.raises(RuntimeError, match="data parallelism"):
            runner.model_forward()
        assert len(runner.calls) == 1

    def test_refused_for_a_model_with_recurrent_state(self, runner, monkeypatch):
        from vllm_rbln.v1.worker.model_states.mamba_hybrid import (
            RBLNMambaHybridModelState,
        )

        monkeypatch.setenv("VLLM_RBLN_METRICS_PREFILL_REPLAYS", "3")
        runner.model_state = RBLNMambaHybridModelState.__new__(
            RBLNMambaHybridModelState
        )
        self._open(runner, wm.Phase.PREFILL)
        with pytest.raises(RuntimeError, match="recurrent state"):
            runner.model_forward()
        assert len(runner.calls) == 1


class TestEncoder:
    @pytest.fixture
    def manager(self, monkeypatch, clock):
        def fake_compile(self, compile_fn):
            def encoder(pixel_values):
                clock.advance(2 * MS)  # submission; the device wait follows
                return pixel_values

            self.encoder = encoder

        monkeypatch.setattr(pm, "_compile_encoder", fake_compile)
        manager = types.SimpleNamespace(encoder=None)
        pm.compile_encoder(manager, lambda module: module)
        return manager

    def test_each_run_is_a_sample_per_staged_shape_only_while_recording(
        self, ctx, monkeypatch, manager, device_waits
    ):
        monkeypatch.setattr(pm, "_ACTIVE_CTX", ctx)

        manager.encoder(torch.zeros(4, 3))  # warm-up
        ctx.start_pass()
        manager.encoder(torch.zeros(4, 3))
        ctx.end_pass()
        ctx.start_pass()
        manager.encoder(torch.zeros(8, 3))
        ctx.end_pass()
        manager.encoder(torch.zeros(16, 3))
        monkeypatch.setattr(pm, "_ACTIVE_CTX", None)
        manager.encoder(torch.zeros(32, 3))

        # The run's 2 ms and the 5 ms its CPU copy would wait.
        assert {k: m.latencies for k, m in ctx._encoder.items()} == {
            "4x3": [pytest.approx(7 * MS)],
            "8x3": [pytest.approx(7 * MS)],
        }
        assert device_waits == ["sync", "sync"]

    def test_encoder_time_is_in_e2e_and_separate_from_model_time(
        self, ctx, clock, monkeypatch, manager, device_waits, tmp_path
    ):
        monkeypatch.setattr(envs, "VLLM_RBLN_METRICS_DIR", str(tmp_path))
        monkeypatch.setattr(pm, "_ACTIVE_CTX", ctx)
        ctx.start_pass()
        ctx.mark_phase(wm.Phase.PREFILL)
        manager.encoder(torch.zeros(4, 3))
        clock.advance(2 * MS)
        ctx.add_graph_time(2 * MS)
        ctx.end_pass()
        ctx.print_stats()

        sections = json.loads((tmp_path / "metrics.json").read_text())["sections"]
        assert sections["ENCODER (4x3)"]["mean_latency_ms"] == pytest.approx(7)
        assert sections["MODEL + SAMPLE (PREFILL)"]["mean_latency_ms"] == pytest.approx(
            2
        )
        assert sections["E2E (PREFILL)"]["mean_latency_ms"] == pytest.approx(9)


class TestShutdown:
    def test_stats_are_reported_before_teardown(self, monkeypatch):
        order: list[str] = []
        monkeypatch.setattr(pm, "_shutdown", lambda self: order.append("shutdown"))
        runner = _Runner()
        ctx = wm.get_performance_context(runner)
        monkeypatch.setattr(ctx, "print_stats", lambda: order.append("stats"))

        pm.shutdown(types.SimpleNamespace(model_runner=runner))
        assert order == ["stats", "shutdown"]

    def test_shutdown_before_init_device_still_tears_down(self, monkeypatch):
        # model_runner is built in init_device(), so a worker that failed earlier has
        # none; reporting must not mask that failure.
        order: list[str] = []
        monkeypatch.setattr(pm, "_shutdown", lambda self: order.append("shutdown"))

        pm.shutdown(types.SimpleNamespace())
        assert order == ["shutdown"]

    def test_shutdown_without_a_context_still_tears_down(self, monkeypatch):
        # Nothing ever ran, so no context was built.
        order: list[str] = []
        monkeypatch.setattr(pm, "_shutdown", lambda self: order.append("shutdown"))

        pm.shutdown(types.SimpleNamespace(model_runner=_Runner()))
        assert order == ["shutdown"]


class TestBootDrain:
    @pytest.mark.parametrize(
        ("wrapper", "original"),
        [("warmup_model", "_warmup_model"), ("materialize", "_materialize")],
    )
    def test_drains_the_device_after_the_graph_runs(
        self, monkeypatch, wrapper, original
    ):
        order: list[str] = []
        monkeypatch.setattr(pm, original, lambda self: order.append("graphs"))
        monkeypatch.setattr(
            pm.torch.rbln, "synchronize", lambda: order.append("sync"), raising=False
        )

        getattr(pm, wrapper)(types.SimpleNamespace())
        assert order == ["graphs", "sync"]


class TestDescriptors:
    def test_every_target_resolves_to_an_existing_attribute(self):
        ours = [
            d
            for d in registry.get_registered_patch_descriptors()
            if d.owner_module == "vllm_rbln.patches.metrics"
        ]
        assert len(ours) == 11
        for descriptor in ours:
            owner, attr = registry._resolve_patch_target_owner(descriptor.target)
            assert hasattr(owner, attr), descriptor.target
