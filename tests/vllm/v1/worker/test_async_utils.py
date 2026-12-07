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

# Each case reads back through a pinned host buffer and a device event.

import json
import os
import subprocess
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput

import vllm_rbln.v1.worker.utils as worker_utils
from vllm_rbln.v1.worker.async_utils import AsyncOutput
from vllm_rbln.v1.worker.sample.rbln_sampler import _compile, rbln_greedy_sample

pytestmark = pytest.mark.use_device


def _async_output(
    tokens: torch.Tensor,
    num_sampled: list[int] | None = None,
    *,
    fail_fast: bool = False,
    rank: int = 0,
    dp_rank: int = 0,
) -> AsyncOutput:
    """The output of a step that sampled `tokens` [num_reqs, 1]."""
    n = tokens.shape[0]
    num_sampled_np = np.array(num_sampled or [1] * n, dtype=np.int32)
    return AsyncOutput(
        ModelRunnerOutput(req_ids=[f"r{i}" for i in range(n)], sampled_token_ids=[]),
        SamplerOutput(
            sampled_token_ids=tokens.to("rbln"),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=torch.from_numpy(num_sampled_np),
            num_rejected=torch.zeros(n, dtype=torch.int32),
        ),
        num_sampled_np,
        fail_fast=fail_fast,
        rank=rank,
        dp_rank=dp_rank,
    )


def test_the_output_holds_the_tokens_each_request_sampled():
    # The second request is a prefill chunk that samples nothing.
    output = _async_output(torch.tensor([[7], [8], [9]]), [1, 0, 1])
    assert output.sampled_token_ids()[:, 0].tolist() == [7, 8, 9]
    assert output.get_output().sampled_token_ids == [[7], [], [9]]
    assert output.get_kv_connector_output() is None


def test_an_unread_verification_ends_each_request_at_its_first_placeholder():
    # A rejection sampler that defers its read hands over the verified rows
    # as the graph wrote them, without the counts.
    output = AsyncOutput(
        ModelRunnerOutput(req_ids=["r0", "r1"], sampled_token_ids=[]),
        SamplerOutput(
            sampled_token_ids=torch.tensor([[7, 8, -1], [9, -1, -1]]).to("rbln"),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=None,
            num_rejected=None,
        ),
        None,
        fail_fast=False,
        rank=0,
        dp_rank=0,
    )
    assert output.num_sampled().tolist() == [2, 1]
    assert output.get_output().sampled_token_ids == [[7, 8], [9]]


@pytest.mark.parametrize("failure_stage", ["copy", "logprobs"])
@pytest.mark.parametrize(
    ("fail_fast", "disabled", "should_exit"),
    [
        (True, "0", True),
        (True, "1", False),
        (False, "0", False),
    ],
)
def test_output_thread_failure_uses_worker_exit_policy(
    monkeypatch, failure_stage, fail_fast, disabled, should_exit
):
    output = _async_output(torch.tensor([[7]]), fail_fast=fail_fast)
    error = RuntimeError("device output failed")
    if failure_stage == "copy":
        monkeypatch.setattr(output, "sampled_token_ids", Mock(side_effect=error))
    else:
        output.sampler_output.logprobs_tensors = SimpleNamespace(
            tolists=Mock(side_effect=error)
        )
    monkeypatch.setenv("VLLM_RBLN_DISABLE_WORKER_FAIL_FAST", disabled)
    exit_codes = []

    def fake_exit(code):
        exit_codes.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(worker_utils.os, "_exit", fake_exit)
    expected = SystemExit if should_exit else RuntimeError
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(expected) as excinfo:
        pool.submit(output.get_output).result(timeout=5)
    if should_exit:
        assert exit_codes == [70]
        assert excinfo.value.code == 70
    else:
        assert exit_codes == []
        assert excinfo.value is error


def test_output_thread_failure_names_its_rank(monkeypatch, capfd):
    # The decorator's receiver here is the output, not the worker, so the
    # ranks must travel with the output for the event to name them.
    output = _async_output(torch.tensor([[7]]), fail_fast=True, rank=2, dp_rank=1)
    monkeypatch.setattr(
        output,
        "sampled_token_ids",
        Mock(side_effect=RuntimeError("device output failed")),
    )
    monkeypatch.setenv("VLLM_RBLN_DISABLE_WORKER_FAIL_FAST", "0")
    monkeypatch.setattr(worker_utils.os, "_exit", Mock(side_effect=SystemExit(70)))
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(SystemExit):
        pool.submit(output.get_output).result(timeout=5)
    (event,) = [
        json.loads(line)
        for line in capfd.readouterr().err.splitlines()
        if line.startswith('{"event":"rbln.worker.fatal"')
    ]
    assert event["where"] == "AsyncOutput.get_output"
    assert (event["rank"], event["dp_rank"]) == (2, 1)


def test_output_thread_failure_terminates_the_process():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                from threading import Thread
                from unittest.mock import Mock

                import torch

                from tests.vllm.v1.worker.test_async_utils import _async_output

                output = _async_output(torch.tensor([[7]]), fail_fast=True)
                output.sampled_token_ids = Mock(
                    side_effect=RuntimeError("subprocess output copy failed")
                )
                thread = Thread(target=output.get_output, daemon=True)
                thread.start()
                thread.join(timeout=10)
                raise SystemExit(1)
            """),
        ],
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "VLLM_RBLN_DISABLE_WORKER_FAIL_FAST": "0",
        },
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 70, result.stdout + result.stderr
    assert "subprocess output copy failed" in result.stdout + result.stderr


@pytest.mark.parametrize("first_reader", ["feedback", "output"])
def test_device_tokens_are_copied_behind_the_sampler(first_reader):
    # The D2H is async only if the source lives on the device. A sampler
    # output does, hence the compiled sampler; a tensor fresh from .to("rbln")
    # is still host-resident.
    greedy = _compile(rbln_greedy_sample)
    logits = torch.tensor([[0.0, 5.0, 1.0], [9.0, 0.0, 2.0]], dtype=torch.float16)
    src = greedy(logits.to("rbln")).unsqueeze(-1)
    output = _async_output(src)
    # A copy issued at construction must preserve the original tokens even if
    # the device source changes before the output is read.
    src.copy_(torch.tensor([[5], [6]], dtype=src.dtype).to("rbln"))
    if first_reader == "feedback":
        assert output.sampled_token_ids().tolist() == [[1], [0]]
    else:
        assert output.get_output().sampled_token_ids == [[1], [0]]
    assert output.get_output().sampled_token_ids == [[1], [0]]
    assert output.sampled_token_ids().tolist() == [[1], [0]]


def test_the_snapshot_survives_an_in_place_trim_of_the_output():
    output = _async_output(torch.tensor([[7], [8]]))
    result = output.get_output()
    for ids in result.sampled_token_ids:
        ids.clear()
    assert result.sampled_token_ids == [[], []]
    assert output.sampled_token_ids().tolist() == [[7], [8]]


def test_the_output_carries_each_request_s_nan_count():
    output = _async_output(torch.tensor([[7], [8]]))
    output.sampler_output.num_nans = torch.tensor([0, 2])
    assert output.get_output().num_nans_in_logits == {"r0": 0, "r1": 2}
