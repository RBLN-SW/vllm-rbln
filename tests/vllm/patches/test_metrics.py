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

import inspect
import json
import types
from typing import Any

import pytest
import torch
from vllm.sequence import IntermediateTensors

import vllm_rbln.envs as envs
import vllm_rbln.patches.metrics as pm
import vllm_rbln.v1.metrics.performance as wm
from vllm_rbln.patches import registry
from vllm_rbln.v1.worker.dp_utils import BatchDescriptor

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

    def __init__(self, **attrs) -> None:
        self.is_prefill = False
        self.is_intermediate_chunked_prefill = False
        self.max_num_tokens = 128
        self.model_executable: Any = None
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


def run_pass(ctx, clock, *, phase, before=0.0, model=0.0, sample=None, after=0.0):
    """Drive one pass the way the patched runner methods do.

    ``sample=None`` is a pass whose sampler never ran: an intermediate chunked prefill,
    or a non-last PP rank.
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
    """The descriptor as the metrics patch reads it: only the padded token
    dimension decides the phase."""
    return BatchDescriptor(
        num_reqs_padded=4, query_len=1, num_tokens_padded=num_tokens_padded
    )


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
        "is_prefill, num_tokens_padded, expected",
        [
            (True, None, wm.Phase.PREFILL),
            (True, 128, wm.Phase.PREFILL),
            # num_tokens_padded is the MoE pad dimension: matching the prefill dim
            # means this decode ran the prefill-sized graph.
            (False, 128, wm.Phase.PADDED_DECODE),
            (False, 64, wm.Phase.DECODE),
            # Without DP the runner computes no padding at all.
            (False, None, wm.Phase.DECODE),
        ],
    )
    def test_phase_follows_the_padded_token_count(
        self, monkeypatch, is_prefill, num_tokens_padded, expected
    ):
        padding = (_desc(num_tokens_padded), None, None)
        monkeypatch.setattr(
            pm, "_determine_batch_execution_and_padding", lambda self, *a: padding
        )
        runner = _Runner(is_prefill=is_prefill, max_num_tokens=128)
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        assert pm.determine_batch_execution_and_padding(runner, 1, 1) == padding
        assert ctx._phase is expected

    def test_phase_is_not_marked_outside_a_pass(self, monkeypatch):
        # The dummy run reaches the same method with no pass open.
        monkeypatch.setattr(
            pm,
            "_determine_batch_execution_and_padding",
            lambda self, *a: (_desc(128), None, None),
        )
        runner = _Runner()
        ctx = wm.get_performance_context(runner)

        pm.determine_batch_execution_and_padding(runner, 1, 1)
        assert ctx._phase is None


class TestPassBoundary:
    def test_deferred_output_leaves_the_pass_open(self, monkeypatch):
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: None)
        runner = _Runner()

        assert pm.execute_model(runner) is None
        assert wm.get_performance_context(runner).in_pass

    def test_early_output_ends_the_pass(self, monkeypatch):
        # The engine calls sample_tokens only after a None, so nobody else would end it.
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: "output")
        runner = _Runner()

        assert pm.execute_model(runner) == "output"
        assert not wm.get_performance_context(runner).in_pass

    def test_hand_off_output_leaves_the_pass_open(self, monkeypatch):
        # The hand-off follows, so the pass stays open for its wall.
        monkeypatch.setattr(
            pm, "_execute_model", lambda self, *a, **k: IntermediateTensors({})
        )
        runner = _Runner()

        out = pm.execute_model(runner)

        assert isinstance(out, IntermediateTensors)
        assert wm.get_performance_context(runner).in_pass

    def test_hand_off_folds_the_send_into_the_pass(self, monkeypatch, clock):
        def fake_forward(self, *a, **k):
            ctx = wm.get_performance_context(self)
            ctx.mark_phase(wm.Phase.DECODE)
            clock.advance(1 * MS)  # dispatch cost
            ctx.add_graph_time(1 * MS)
            return IntermediateTensors({})

        monkeypatch.setattr(pm, "_execute_model", fake_forward)
        monkeypatch.setattr(
            pm, "_send_handoff", lambda self, *a, **k: clock.advance(4 * MS)
        )
        runner = _Runner()
        worker = types.SimpleNamespace(model_runner=runner)

        pm.execute_model(runner)
        pm.send_handoff(worker, {})

        ctx = wm.get_performance_context(runner)
        assert not ctx.in_pass
        assert ctx._graph[wm.Phase.DECODE].latencies == pytest.approx([5 * MS])
        assert ctx._e2e[wm.Phase.DECODE].latencies == pytest.approx([5 * MS])

    def test_raising_hand_off_records_nothing(self, monkeypatch, clock):
        def fake_forward(self, *a, **k):
            ctx = wm.get_performance_context(self)
            ctx.mark_phase(wm.Phase.DECODE)
            ctx.add_graph_time(1 * MS)
            return IntermediateTensors({})

        def boom(self, *a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(pm, "_execute_model", fake_forward)
        monkeypatch.setattr(pm, "_send_handoff", boom)
        runner = _Runner()

        pm.execute_model(runner)
        with pytest.raises(RuntimeError, match="boom"):
            pm.send_handoff(types.SimpleNamespace(model_runner=runner), {})

        ctx = wm.get_performance_context(runner)
        assert ctx.in_pass  # left open, like any raising pass
        assert not ctx._e2e and not ctx._graph

    def test_whole_pass_records_one_sample_per_section(self, monkeypatch):
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: None)
        monkeypatch.setattr(pm, "_sample_tokens", lambda self, *a, **k: "out")
        monkeypatch.setattr(pm, "_sample", lambda self, *a, **k: "sampled")
        monkeypatch.setattr(
            pm,
            "_determine_batch_execution_and_padding",
            lambda self, *a: (_desc(64), None, None),
        )
        runner = _Runner()

        pm.execute_model(runner)
        pm.determine_batch_execution_and_padding(runner, 1, 1)
        pm.sample(runner)
        assert pm.sample_tokens(runner) == "out"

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
            pm.execute_model(runner)
        ctx = wm.get_performance_context(runner)
        assert ctx.in_pass  # left open: there is no abort path by design

        clock.advance(50 * MS)  # time the failed pass must not claim
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: None)
        monkeypatch.setattr(
            pm,
            "_determine_batch_execution_and_padding",
            lambda self, *a: (_desc(64), None, None),
        )
        monkeypatch.setattr(pm, "_sample", lambda self, *a, **k: "sampled")

        def sample_tokens(self, *args, **kwargs):
            clock.advance(2 * MS)
            return "out"

        monkeypatch.setattr(pm, "_sample_tokens", sample_tokens)

        pm.execute_model(runner)
        pm.determine_batch_execution_and_padding(runner, 1, 1)
        pm.sample(runner)
        pm.sample_tokens(runner)

        # One record, timed from the second start_pass -- none of the 50ms before it.
        recorded = ctx._e2e[wm.Phase.DECODE]
        assert recorded.call_count == 1
        assert recorded.latencies == pytest.approx([2 * MS])

    def test_graph_time_from_a_failed_pass_does_not_leak(self, monkeypatch, clock):
        """A pass that raised after its forward must not lend its time to the next."""
        monkeypatch.setattr(pm, "_execute_model", lambda self, *a, **k: None)
        monkeypatch.setattr(
            pm,
            "_determine_batch_execution_and_padding",
            lambda self, *a: (_desc(64), None, None),
        )

        def sample_for(ms):
            def _sample(self, *args, **kwargs):
                clock.advance(ms)
                return "sampled"

            return _sample

        def boom(self, *args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(pm, "_sample", sample_for(7 * MS))
        monkeypatch.setattr(pm, "_sample_tokens", boom)
        runner = _Runner()
        pm.execute_model(runner)
        pm.determine_batch_execution_and_padding(runner, 1, 1)
        pm.sample(runner)  # 7ms of graph time on a pass that is about to fail
        with pytest.raises(RuntimeError, match="boom"):
            pm.sample_tokens(runner)

        monkeypatch.setattr(pm, "_sample", sample_for(1 * MS))
        monkeypatch.setattr(pm, "_sample_tokens", lambda self, *a, **k: "out")
        pm.execute_model(runner)
        pm.determine_batch_execution_and_padding(runner, 1, 1)
        pm.sample(runner)
        pm.sample_tokens(runner)

        graph = wm.get_performance_context(runner)._graph[wm.Phase.DECODE]
        assert graph.latencies == pytest.approx([1 * MS])


class TestSamplerTiming:
    def test_sampler_call_adds_graph_time(self, monkeypatch):
        monkeypatch.setattr(pm, "_sample", lambda self, *a, **k: "sampled")
        runner = _Runner()
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        assert pm.sample(runner) == "sampled"
        assert ctx._graph_latency is not None

    def test_intermediate_chunked_prefill_is_not_timed(self, monkeypatch):
        # Returns a placeholder without running the sampler.
        monkeypatch.setattr(pm, "_sample", lambda self, *a, **k: "placeholder")
        runner = _Runner(is_intermediate_chunked_prefill=True)
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        assert pm.sample(runner) == "placeholder"
        assert ctx._graph_latency is None


class TestDraftSync:
    @pytest.fixture
    def calls(self, monkeypatch, clock):
        order: list[str] = []

        def synchronize():
            order.append("sync")
            clock.advance(3 * MS)

        def propose(self, *args, **kwargs):
            order.append("draft")
            clock.advance(5 * MS)
            return "drafts"

        monkeypatch.setattr(pm.torch.rbln, "synchronize", synchronize, raising=False)
        monkeypatch.setattr(pm, "_propose_draft_token_ids", propose)
        return order

    @staticmethod
    def _runner(use_eagle):
        spec = types.SimpleNamespace(use_eagle=lambda: use_eagle)
        return _Runner(speculative_config=spec)

    def test_eagle_counts_the_wait_but_not_the_drafter(self, calls):
        runner = self._runner(use_eagle=True)
        ctx = wm.get_performance_context(runner)
        ctx.start_pass()

        assert pm.propose_draft_token_ids(runner) == "drafts"
        assert calls == ["sync", "draft"]
        assert ctx._graph_latency == pytest.approx(3 * MS)

    @pytest.mark.parametrize(
        "in_pass, use_eagle",
        [
            pytest.param(False, True, id="outside-a-pass"),
            pytest.param(True, False, id="drafts-after-bookkeeping"),
        ],
    )
    def test_no_sync(self, calls, in_pass, use_eagle):
        runner = self._runner(use_eagle)
        ctx = wm.get_performance_context(runner)
        if in_pass:
            ctx.start_pass()

        pm.propose_draft_token_ids(runner)
        assert calls == ["draft"]
        assert ctx._graph_latency is None


class TestModelExecutable:
    @pytest.mark.parametrize(
        "intermediate, expected",
        [
            pytest.param(True, 6 * MS, id="intermediate-chunk"),
            pytest.param(False, 1 * MS, id="other-pass"),
        ],
    )
    def test_only_an_intermediate_chunk_waits_for_the_device(
        self, monkeypatch, clock, intermediate, expected
    ):
        # The call returns at submission; the wait carries the device time.
        def fake_load_model(self, *args, **kwargs):
            self.model_executable = lambda: clock.advance(1 * MS)

        monkeypatch.setattr(pm, "_load_model", fake_load_model)
        monkeypatch.setattr(torch.rbln, "synchronize", lambda: clock.advance(5 * MS))
        runner = _Runner(is_intermediate_chunked_prefill=intermediate)
        pm.load_model(runner)
        ctx = wm.get_performance_context(runner)

        runner.model_executable()  # warm-up
        assert clock.now == pytest.approx(1 * MS)

        ctx.start_pass()
        runner.model_executable()
        assert ctx._graph_latency == pytest.approx(expected)

    def test_the_executable_is_timed_only_inside_a_pass(self, monkeypatch):
        calls: list[dict] = []

        def fake_load_model(self, *args, **kwargs):
            def executable(**kwargs):
                calls.append(kwargs)
                return "logits"

            self.model_executable = executable

        monkeypatch.setattr(pm, "_load_model", fake_load_model)
        runner = _Runner()
        pm.load_model(runner)
        ctx = wm.get_performance_context(runner)

        assert runner.model_executable(step=1) == "logits"  # warm-up
        assert ctx._graph_latency is None

        ctx.start_pass()
        runner.model_executable(step=2)
        assert ctx._graph_latency is not None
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

        def fake_load_model(self, *args, **kwargs):
            def executable():
                nonlocal accumulated_us
                for elapsed_us in run_times_us:
                    accumulated_us = (accumulated_us or 0) + elapsed_us
                return "logits"

            self.model_executable = executable

        monkeypatch.setattr(pm, "_load_model", fake_load_model)
        monkeypatch.setattr(
            pm.rebel, "get_accumulated_host_op_time_us", lambda: accumulated_us
        )
        runner = _Runner()
        pm.load_model(runner)
        ctx = wm.get_performance_context(runner)

        ctx.start_pass()
        ctx.mark_phase(wm.Phase.DECODE)
        assert runner.model_executable() == "logits"
        ctx.end_pass()
        assert ctx._host_op[wm.Phase.DECODE].latencies == pytest.approx(expected)


class TestMmEncoder:
    @staticmethod
    def _encoder(clock, *, latency):
        def encoder(pixel_values):
            clock.advance(latency)
            return pixel_values

        return encoder

    def test_a_call_is_a_sample_per_input_shape_only_while_recording(
        self, ctx, clock, monkeypatch
    ):
        monkeypatch.setattr(pm, "_ACTIVE_CTX", ctx)
        encoder = self._encoder(clock, latency=7 * MS)

        pm.run_mm_encoder(encoder, [torch.zeros(4, 3)], 1)  # warm-up
        ctx.start_pass()
        pm.run_mm_encoder(encoder, [torch.zeros(4, 3)], 1)
        ctx.end_pass()
        ctx.start_pass()
        pm.run_mm_encoder(encoder, [torch.zeros(8, 3)], 1)
        ctx.end_pass()
        pm.run_mm_encoder(encoder, [torch.zeros(16, 3)], 1)
        monkeypatch.setattr(pm, "_ACTIVE_CTX", None)
        pm.run_mm_encoder(encoder, [torch.zeros(32, 3)], 1)

        assert {k: m.latencies for k, m in ctx._encoder.items()} == {
            "4x3": [pytest.approx(7 * MS)],
            "8x3": [pytest.approx(7 * MS)],
        }

    @pytest.mark.parametrize("model_name", ["glm", "minimax"])
    def test_model_handoff_records_each_image_through_its_existing_cpu_copy(
        self, ctx, clock, monkeypatch, model_name
    ):
        import vllm_rbln.utils as utils
        from vllm_rbln.model_executor.models.glm5_next import (
            RBLNGlm5NextForConditionalGeneration,
        )
        from vllm_rbln.model_executor.models.minimax_m3 import (
            RBLNMiniMaxM3SparseForConditionalGeneration,
        )

        cls, tower = {
            "glm": (RBLNGlm5NextForConditionalGeneration, "visual"),
            "minimax": (RBLNMiniMaxM3SparseForConditionalGeneration, "vision_tower"),
        }[model_name]
        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        model.mm_embeds_dtype = torch.bfloat16
        vision_model = types.SimpleNamespace(vision_segment_max_frames=None)
        setattr(
            model,
            tower,
            types.SimpleNamespace(spatial_merge_size=1, vision_model=vision_model),
        )
        # MiniMax-M3 also passes the modality.
        model._encoder_inputs = lambda encoder, pixels, grid, *modality: [pixels]
        events = []

        class PendingOutput:
            def __init__(self, pixels):
                self.pixels = pixels

            def __getitem__(self, index):
                events.append("slice")
                return PendingOutput(self.pixels[index])

            def cpu(self):
                events.append("cpu")
                # Completion and transfer occur at the model's existing CPU copy.
                clock.advance(30 * MS)
                return self.pixels.clone()

            def to(self, *, device, dtype):
                assert device == "cpu"
                events.append("to")
                clock.advance(35 * MS)
                return self.pixels.to(dtype=dtype)

        def encoder(pixels):
            events.append("encoder")
            clock.advance(1 * MS)
            return PendingOutput(pixels)

        model._mm_encoder = utils.BufferedVisionEncoder(
            encoder,
            specs_by_bucket={},
            device="cpu",
            dtype=torch.bfloat16,
        )
        monkeypatch.setattr(utils, "run_mm_encoder", pm.run_mm_encoder)
        monkeypatch.setattr(pm, "_ACTIVE_CTX", ctx)
        pixels = torch.arange(9).view(3, 3)
        ctx.start_pass()
        outputs = model.embed_multimodal(
            pixel_values=pixels, image_grid_thw=torch.tensor([[1, 1, 1], [1, 1, 2]])
        )
        ctx.end_pass()

        assert events == ["encoder", "slice", "to"] * 2
        torch.testing.assert_close(outputs[0], pixels[:1].to(torch.bfloat16))
        torch.testing.assert_close(outputs[1], pixels[1:].to(torch.bfloat16))
        assert {shape: m.latencies for shape, m in ctx._encoder.items()} == {
            "1x3": [pytest.approx(36 * MS)],
            "2x3": [pytest.approx(36 * MS)],
        }

    def test_encoder_time_is_in_e2e_and_separate_from_model_time(
        self, ctx, clock, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(envs, "VLLM_RBLN_METRICS_DIR", str(tmp_path))
        monkeypatch.setattr(pm, "_ACTIVE_CTX", ctx)
        encoder = self._encoder(clock, latency=7 * MS)
        ctx.start_pass()
        ctx.mark_phase(wm.Phase.PREFILL)
        pm.run_mm_encoder(encoder, [torch.zeros(4, 3)], 1)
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


class TestTimedRegion:
    """Spec decode's device wait sits in the postprocess gather, an inline region:
    timed_region must fold exactly that one into the graph sum, and only while a
    pass is open."""

    def _in_pass(self, ctx, clock, monkeypatch):
        monkeypatch.setattr(pm, "_ACTIVE_CTX", ctx)
        ctx.start_pass()

    def test_graph_region_adds_graph_time(self, ctx, clock, monkeypatch):
        self._in_pass(ctx, clock, monkeypatch)
        with pm.timed_region("rbln_model_runner: postprocess"):
            clock.advance(3 * MS)
        assert ctx._graph_latency == pytest.approx(3 * MS)

    def test_other_regions_do_not_touch_graph_time(self, ctx, clock, monkeypatch):
        self._in_pass(ctx, clock, monkeypatch)
        with pm.timed_region("rbln_model_runner: preprocess"):
            clock.advance(3 * MS)
        assert ctx._graph_latency is None

    def test_no_pass_open_is_a_no_op(self, ctx, clock, monkeypatch):
        monkeypatch.setattr(pm, "_ACTIVE_CTX", ctx)
        with pm.timed_region("rbln_model_runner: postprocess"):
            clock.advance(3 * MS)
        assert ctx._graph_latency is None

    def test_no_active_ctx_is_a_no_op(self, clock, monkeypatch):
        monkeypatch.setattr(pm, "_ACTIVE_CTX", None)
        with pm.timed_region("rbln_model_runner: postprocess"):
            clock.advance(3 * MS)

    def test_the_region_literal_matches_the_runner_source(self):
        # timed_region matches execute_model's region by its literal name, so a
        # rename in the runner would silently drop the spec-decode device wait
        # from the graph sum. Pin the string to the source it must match.
        source = inspect.getsource(pm._execute_model)
        assert f'"{pm._GRAPH_REGION}"' in source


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
        assert len(ours) == 13
        for descriptor in ours:
            owner, attr = registry._resolve_patch_target_owner(descriptor.target)
            assert hasattr(owner, attr), descriptor.target
