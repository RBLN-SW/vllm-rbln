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

"""Tests for the input staging buffers (input_stager.py): pad-and-copy into
reused, key-cached buffers, compared on .cpu() (device from current_platform)."""

from types import SimpleNamespace

import pytest
import torch
from vllm.platforms import current_platform

from vllm_rbln.v1.worker.input_stager import (
    InputLayout,
    InputStager,
    StagedModelInputs,
)


def _stager() -> InputStager:
    return InputStager(torch.device(current_platform.device_type))


def _layout(
    *,
    num_reqs: int = 2,
    num_reqs_padded: int = 4,
    query_len: int = 3,
    query_len_padded: int = 8,
    **kwargs,
) -> InputLayout:
    return InputLayout(
        num_reqs=num_reqs,
        num_reqs_padded=num_reqs_padded,
        query_len=query_len,
        query_len_padded=query_len_padded,
        **kwargs,
    )


def _ids(rows: int, cols: int, base: int = 1) -> torch.Tensor:
    # Non-zero, distinct values so they never collide with the pad value.
    return torch.arange(rows * cols, dtype=torch.int64).reshape(rows, cols) + base


class TestInputLayout:
    def test_shape_is_padded_dims(self):
        layout = _layout(num_reqs=2, num_reqs_padded=4, query_len=3, query_len_padded=8)
        assert layout.shape == (4, 8)


class TestStagedModelInputs:
    def test_as_kwargs_maps_all_fields(self):
        a, b, c, d, e = (object() for _ in range(5))
        staged = StagedModelInputs(
            input_ids=a,
            positions=b,
            intermediate_tensors=c,
            inputs_embeds=d,
            token_indices=e,
        )
        assert staged.as_kwargs() == {
            "input_ids": a,
            "positions": b,
            "intermediate_tensors": c,
            "inputs_embeds": d,
            "token_indices": e,
        }


@pytest.mark.use_device
class TestStage:
    def test_copies_complete_pinned_host_buffers(self, monkeypatch):
        stager = _stager()
        layout = _layout()
        copies = []
        original = torch.Tensor.copy_

        def copy(dst, src, *args, **kwargs):
            if src.is_pinned():
                copies.append((src, dst, kwargs.get("non_blocking", False)))
            return original(dst, src, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "copy_", copy)
        stager.stage(input_ids=_ids(2, 3), positions=_ids(2, 3), layout=layout)

        assert len(copies) == 2
        for src, dst, non_blocking in copies:
            assert src.shape == dst.shape == layout.shape
            assert src.is_contiguous() and dst.is_contiguous()
            assert non_blocking
        sources = [src for src, _, _ in copies]
        copies.clear()
        stager.stage(input_ids=_ids(2, 3, base=9), positions=_ids(2, 3), layout=layout)
        assert all(src is previous for (src, _, _), previous in zip(copies, sources))

    def test_copies_into_top_left_and_pads_rest(self):
        stager = _stager()
        layout = _layout(num_reqs=2, num_reqs_padded=4, query_len=3, query_len_padded=8)
        input_ids = _ids(2, 3, base=1)
        positions = _ids(2, 3, base=100)
        staged = stager.stage(input_ids=input_ids, positions=positions, layout=layout)

        expected_ids = torch.zeros(4, 8, dtype=torch.int64)
        expected_ids[:2, :3] = input_ids
        expected_pos = torch.zeros(4, 8, dtype=torch.int64)
        expected_pos[:2, :3] = positions
        assert staged.input_ids.shape == (4, 8)
        assert torch.equal(staged.input_ids.cpu(), expected_ids)
        assert torch.equal(staged.positions.cpu(), expected_pos)

    def test_custom_pad_values(self):
        stager = _stager()
        layout = _layout(input_pad_value=7, position_pad_value=9)
        input_ids = _ids(2, 3, base=1)
        positions = _ids(2, 3, base=100)
        staged = stager.stage(input_ids=input_ids, positions=positions, layout=layout)

        ids = staged.input_ids.cpu()
        pos = staged.positions.cpu()
        # A padding cell holds the custom pad value; the data region is intact.
        assert ids[3, 7] == 7
        assert pos[3, 7] == 9
        assert torch.equal(ids[:2, :3], input_ids)
        assert torch.equal(pos[:2, :3], positions)

    def test_no_padding_when_full(self):
        stager = _stager()
        layout = _layout(num_reqs=4, num_reqs_padded=4, query_len=8, query_len_padded=8)
        input_ids = _ids(4, 8, base=1)
        positions = _ids(4, 8, base=100)
        staged = stager.stage(input_ids=input_ids, positions=positions, layout=layout)
        assert torch.equal(staged.input_ids.cpu(), input_ids)
        assert torch.equal(staged.positions.cpu(), positions)

    def test_mrope_positions_pad_each_axis(self):
        stager = _stager()
        layout = _layout(num_reqs=2, num_reqs_padded=4, query_len=3, query_len_padded=8)
        positions = torch.arange(18, dtype=torch.int64).reshape(3, 2, 3) + 100
        staged = stager.stage(input_ids=_ids(2, 3), positions=positions, layout=layout)

        expected = torch.zeros(3, 4, 8, dtype=torch.int64)
        expected[:, :2, :3] = positions
        assert torch.equal(staged.positions.cpu(), expected)
        # Text positions under the same layout get their own [batch, seq] buffer.
        text = stager.stage(input_ids=_ids(2, 3), positions=_ids(2, 3), layout=layout)
        assert text.positions.shape == (4, 8)

    def test_buffers_live_on_configured_device(self):
        stager = _stager()
        staged = stager.stage(
            input_ids=_ids(2, 3),
            positions=_ids(2, 3),
            layout=_layout(),
        )
        assert staged.input_ids.device.type == current_platform.device_type
        assert staged.positions.device.type == current_platform.device_type


@pytest.mark.use_device
class TestBufferReuse:
    def test_same_layout_and_dtype_reuses_buffer(self):
        stager = _stager()
        layout = _layout()
        s1 = stager.stage(input_ids=_ids(2, 3), positions=_ids(2, 3), layout=layout)
        s2 = stager.stage(input_ids=_ids(2, 3), positions=_ids(2, 3), layout=layout)
        assert s1.input_ids is s2.input_ids
        assert s1.positions is s2.positions

    def test_reuse_clears_stale_data(self):
        stager = _stager()
        # Same padded shape (4, 8) and dtypes -> same buffer is reused.
        big = _layout(num_reqs=3, num_reqs_padded=4, query_len=6, query_len_padded=8)
        small = _layout(num_reqs=1, num_reqs_padded=4, query_len=2, query_len_padded=8)
        stager.stage(
            input_ids=torch.full((3, 6), 5, dtype=torch.int64),
            positions=torch.full((3, 6), 5, dtype=torch.int64),
            layout=big,
        )
        staged = stager.stage(
            input_ids=torch.full((1, 2), 9, dtype=torch.int64),
            positions=torch.full((1, 2), 9, dtype=torch.int64),
            layout=small,
        )
        # No stale value from call 1 survives: the whole buffer is the new data
        # over pad (e.g. cell [2, 5] was 5 before, must be 0 now).
        expected = torch.zeros(4, 8, dtype=torch.int64)
        expected[:1, :2] = 9
        assert torch.equal(staged.input_ids.cpu(), expected)

    def test_different_shape_creates_new_buffer(self):
        stager = _stager()
        s1 = stager.stage(
            input_ids=_ids(2, 3),
            positions=_ids(2, 3),
            layout=_layout(query_len_padded=8),
        )
        s2 = stager.stage(
            input_ids=_ids(2, 3),
            positions=_ids(2, 3),
            layout=_layout(query_len_padded=16),
        )
        assert s1.input_ids is not s2.input_ids

    def test_different_input_dtype_creates_new_buffer(self):
        stager = _stager()
        layout = _layout()
        s1 = stager.stage(
            input_ids=torch.ones(2, 3, dtype=torch.int64),
            positions=torch.ones(2, 3, dtype=torch.int64),
            layout=layout,
        )
        s2 = stager.stage(
            input_ids=torch.ones(2, 3, dtype=torch.int32),
            positions=torch.ones(2, 3, dtype=torch.int64),
            layout=layout,
        )
        assert s1.input_ids is not s2.input_ids
        # The buffer honors the input dtype (not a hardcoded one).
        assert s1.input_ids.dtype == torch.int64
        assert s2.input_ids.dtype == torch.int32

    def test_different_positions_dtype_creates_new_buffer(self):
        stager = _stager()
        layout = _layout()
        s1 = stager.stage(
            input_ids=torch.ones(2, 3, dtype=torch.int64),
            positions=torch.ones(2, 3, dtype=torch.int64),
            layout=layout,
        )
        s2 = stager.stage(
            input_ids=torch.ones(2, 3, dtype=torch.int64),
            positions=torch.ones(2, 3, dtype=torch.int32),
            layout=layout,
        )
        # positions.dtype is a distinct component of the buffer key.
        assert s1.positions is not s2.positions
        assert s2.positions.dtype == torch.int32


@pytest.mark.use_device
class TestTokenIndices:
    @staticmethod
    def _base_kwargs():
        return {
            "input_ids": torch.ones(2, 3, dtype=torch.int64),
            "positions": torch.ones(2, 3, dtype=torch.int64),
            "layout": _layout(),
        }

    def test_none_returns_none(self):
        stager = _stager()
        staged = stager.stage(**self._base_kwargs(), token_indices=None)
        assert staged.token_indices is None

    def test_stages_and_copies_contents(self):
        stager = _stager()
        ti = torch.tensor([3, 1, 4, 1], dtype=torch.int64)
        staged = stager.stage(**self._base_kwargs(), token_indices=ti)
        assert staged.token_indices is not None
        assert staged.token_indices.device.type == current_platform.device_type
        assert torch.equal(staged.token_indices.cpu(), ti)

    def test_reuses_buffer_and_pads_to_padded_batch(self):
        stager = _stager()
        # Same padded batch, four live requests and then two.
        s1 = stager.stage(
            input_ids=torch.ones(4, 3, dtype=torch.int64),
            positions=torch.ones(4, 3, dtype=torch.int64),
            layout=_layout(num_reqs=4),
            token_indices=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
        )
        s2 = stager.stage(
            **self._base_kwargs(),
            token_indices=torch.tensor([5, 6], dtype=torch.int64),
        )
        # Same (dtype, num_reqs_padded) -> same buffer object, refreshed to the
        # new values; the shrunk tail is pad, never the last call's indices.
        assert s1.token_indices is s2.token_indices
        assert torch.equal(
            s2.token_indices.cpu(), torch.tensor([5, 6, 0, 0], dtype=torch.int64)
        )

    def test_new_buffer_for_different_padded_batch(self):
        stager = _stager()
        s1 = stager.stage(
            **self._base_kwargs(),
            token_indices=torch.tensor([1, 2, 3], dtype=torch.int64),
        )
        s2 = stager.stage(
            **{**self._base_kwargs(), "layout": _layout(num_reqs_padded=8)},
            token_indices=torch.tensor([1, 2, 3], dtype=torch.int64),
        )
        assert s1.token_indices is not s2.token_indices
        assert s2.token_indices.shape == (8,)

    def test_new_buffer_for_different_dtype(self):
        stager = _stager()
        s1 = stager.stage(
            **self._base_kwargs(),
            token_indices=torch.tensor([1, 2, 3], dtype=torch.int64),
        )
        s2 = stager.stage(
            **self._base_kwargs(),
            token_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
        )
        # dtype is a distinct component of the token-indices buffer key.
        assert s1.token_indices is not s2.token_indices


@pytest.mark.use_device
class TestHiddenStates:
    # The eagle3 drafter's third input, staged into the same padded layout.
    @staticmethod
    def _base_kwargs():
        return {
            "input_ids": torch.ones(2, 3, dtype=torch.int64),
            "positions": torch.ones(2, 3, dtype=torch.int64),
            "layout": _layout(),
        }

    def test_copies_into_top_left_and_reuses_buffer(self):
        stager = _stager()
        hidden = torch.full((2, 3, 4), 5.0)
        s1 = stager.stage(**self._base_kwargs(), hidden_states=hidden)
        expected = torch.zeros(4, 8, 4)
        expected[:2, :3] = hidden
        assert s1.hidden_states.shape == (4, 8, 4)
        assert torch.equal(s1.hidden_states.cpu(), expected)

        # Reused across steps: the pad region must not keep the stale values.
        s2 = stager.stage(
            input_ids=torch.ones(1, 2, dtype=torch.int64),
            positions=torch.ones(1, 2, dtype=torch.int64),
            layout=_layout(num_reqs=1, query_len=2),
            hidden_states=torch.full((1, 2, 4), 9.0),
        )
        assert s2.hidden_states is s1.hidden_states
        expected = torch.zeros(4, 8, 4)
        expected[:1, :2] = 9.0
        assert torch.equal(s2.hidden_states.cpu(), expected)


@pytest.mark.use_device
class TestMultimodalEmbeddings:
    @pytest.mark.parametrize(
        "source_on_cpu", [True, False], ids=["cpu_source", "device_source"]
    )
    @pytest.mark.parametrize("source_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("split_first", [False, True])
    def test_scatters_embeddings_across_text_holes_and_padded_requests(
        self, split_first, source_dtype, source_on_cpu
    ):
        stager = _stager()
        source_device = torch.device("cpu") if source_on_cpu else stager.device
        first = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4) + 1
        second = torch.full((1, 4), 7.0, dtype=torch.bfloat16)
        mask = torch.tensor([[[1], [0], [1]], [[1], [0], [0]]], dtype=torch.bfloat16)
        sources = [first[:1], first[1:], second] if split_first else [first, second]
        staged, staged_mask = stager.stage_mm_embeds(
            [rows.to(device=source_device, dtype=source_dtype) for rows in sources],
            mask,
            4,
            _layout(),
        )
        expected = torch.zeros(4, 8, 4, dtype=torch.bfloat16)
        expected[0, 0] = first[0]
        expected[0, 2] = first[1]
        expected[1, 0] = second
        expected_mask = torch.zeros(4, 8, 1, dtype=torch.bfloat16)
        expected_mask[:2, :3] = mask
        torch.testing.assert_close(staged.cpu(), expected)
        torch.testing.assert_close(staged_mask.cpu(), expected_mask)

        # A later step rewrites only its own positions; the mask hides the rest.
        third = torch.full((1, 4), 9.0, dtype=torch.bfloat16)
        next_embeds, next_mask = stager.stage_mm_embeds(
            [third.to(device=source_device, dtype=source_dtype)],
            torch.tensor([[[1], [0]]], dtype=torch.bfloat16),
            4,
            _layout(num_reqs=1, query_len=2),
        )
        assert next_embeds is staged
        assert next_mask is staged_mask
        expected[0, 0] = third
        torch.testing.assert_close(next_embeds.cpu(), expected)
        expected_mask.zero_()
        expected_mask[0, 0] = 1
        torch.testing.assert_close(next_mask.cpu(), expected_mask)

        empty_embeds, empty_mask = stager.stage_mm_embeds(
            [],
            torch.zeros(1, 2, 1, dtype=torch.bfloat16),
            4,
            _layout(num_reqs=1, query_len=2),
        )
        assert empty_embeds is staged
        torch.testing.assert_close(empty_embeds.cpu(), expected)
        torch.testing.assert_close(empty_mask.cpu(), torch.zeros_like(expected_mask))


@pytest.mark.use_device
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_stage_mm_embeds_has_no_d2h(dtype):
    from rebel.core.torch_compile import rbln_backend

    device = torch.device("rbln:0")
    stager = InputStager(device)
    layout = _layout(query_len=6)
    mm_mask = torch.zeros(2, 6, 1, dtype=dtype)
    mm_mask[0, 1:3] = 1
    mm_mask[0, 5] = 1
    mm_mask[1, 0] = 1
    expected = torch.arange(4 * 64, dtype=torch.float32).reshape(4, 64).to(dtype)
    lhs = torch.eye(4, dtype=dtype).to(device)
    rhs = expected.to(device)
    matmul = torch.compile(
        torch.matmul,
        backend=rbln_backend,
        fullgraph=True,
        dynamic=False,
        options={"dtype": str(dtype).removeprefix("torch."), "use_static_output": True},
    )
    previous = None
    for _ in range(2):
        # Refresh the device output after correctness checks synchronize host data.
        source = matmul(lhs, rhs)
        with torch.rbln.explain(with_stack=True) as trace:
            staged, mask = stager.stage_mm_embeds(
                [source[:2], source[2:]], mm_mask, 64, layout
            )
            torch.rbln.synchronize(device)
        residency = trace.dump()["runtime_residency"]
        assert residency["available"], trace.report()
        assert residency["real_host_sync_d2h"] == {"count": 0, "bytes": 0}, residency
        with torch.rbln.explain(with_stack=True) as cpu_trace:
            host_source = source.cpu()
        assert cpu_trace.dump()["runtime_residency"]["real_host_sync_d2h"] == {
            "count": 1,
            "bytes": source.numel() * source.element_size(),
        }
        torch.testing.assert_close(host_source, expected, atol=0, rtol=0)
        if previous is not None:
            assert staged is previous
        previous = staged
        expected_staged = torch.zeros(4, 8, 64, dtype=dtype)
        expected_staged[0, 1:3] = expected[:2]
        expected_staged[0, 5] = expected[2]
        expected_staged[1, 0] = expected[3]
        torch.testing.assert_close(staged.cpu(), expected_staged, atol=0, rtol=0)
        expected_mask = torch.zeros(4, 8, 1, dtype=dtype)
        expected_mask[:2, :6] = mm_mask
        torch.testing.assert_close(mask.cpu(), expected_mask, atol=0, rtol=0)


@pytest.mark.use_device
@pytest.mark.parametrize("model_name", ["gemma4", "glm5_next", "qwen3_5", "minimax_m3"])
def test_multimodal_encoder_to_stager_has_no_d2h(model_name):
    from rebel.core.torch_compile import rbln_backend

    from vllm_rbln.model_executor.models.gemma4 import (
        RBLNGemma4ForConditionalGeneration,
    )
    from vllm_rbln.model_executor.models.glm5_next import (
        RBLNGlm5NextForConditionalGeneration,
    )
    from vllm_rbln.model_executor.models.minimax_m3 import (
        RBLNMiniMaxM3SparseForConditionalGeneration,
    )
    from vllm_rbln.model_executor.models.qwen3_5 import (
        RBLNQwen3_5ForConditionalGeneration,
    )

    # Exercise each model's tensor handoff using a real compiled static output.
    model_class = {
        "gemma4": RBLNGemma4ForConditionalGeneration,
        "glm5_next": RBLNGlm5NextForConditionalGeneration,
        "qwen3_5": RBLNQwen3_5ForConditionalGeneration,
        "minimax_m3": RBLNMiniMaxM3SparseForConditionalGeneration,
    }[model_name]
    model = model_class.__new__(model_class)
    torch.nn.Module.__init__(model)
    device = torch.device("rbln:0")
    dtype = torch.bfloat16
    pixels = torch.arange(8 * 64, dtype=torch.float32).view(2, 4, 64)
    weights = torch.eye(64, dtype=dtype, device=device)

    def project(frame, weights):
        return frame.to(weights.dtype) @ weights

    compiled = torch.compile(
        project,
        backend=rbln_backend,
        fullgraph=True,
        dynamic=False,
        options={"dtype": "bfloat16", "use_static_output": True},
    )

    def encoder(frame, *args):
        return compiled(frame.view(4, 64), weights).view_as(frame)

    input_buffers = SimpleNamespace(
        device=device,
        stage=lambda bucket, inputs, num_valid: [
            tensor.to(device) for tensor in inputs
        ],
    )
    object.__setattr__(
        model,
        "_mm_encoder",
        SimpleNamespace(encoder=encoder, input_buffers=input_buffers),
    )
    model.mm_encoder_patch_buckets = [4]
    model.mm_embeds_dtype = dtype
    model.model_dtype = dtype
    model.is_multimodal_pruning_enabled = False
    model.visual = SimpleNamespace(device=device, spatial_merge_size=1)
    model.vision_tower = torch.nn.Linear(1, 1, device=device)
    model.vision_tower.config = SimpleNamespace(pooling_kernel_size=1)
    model.vision_tower.spatial_merge_size = 1
    model.vision_tower.vision_model = SimpleNamespace(vision_segment_max_frames=1)
    model._encoder_inputs = lambda buffered, frame, *args: [frame.to(device)]

    video = dict(
        pixel_values_videos=pixels.flatten(0, 1),
        video_grid_thw=torch.tensor([[2, 2, 2]]),
    )
    if model_name == "gemma4":
        positions = torch.cartesian_prod(torch.arange(2), torch.arange(2))
        video = dict(
            pixel_values_videos=pixels,
            pixel_position_ids_videos=positions.expand(2, -1, -1),
            video_frame_counts=torch.tensor([2]),
        )

    stager = InputStager(device)
    layout = InputLayout(1, 1, 8, 8)
    mask = torch.ones(1, 8, 1, dtype=dtype)
    with torch.inference_mode():
        model.embed_multimodal(**video)
        torch.rbln.synchronize(device)
        with torch.rbln.explain(with_stack=True) as trace:
            embeds = model.embed_multimodal(**video)
            staged, _ = stager.stage_mm_embeds(embeds, mask, 64, layout)
            torch.rbln.synchronize(device)

        residency = trace.dump()["runtime_residency"]
        assert residency["available"], trace.report()
        d2h = residency["real_host_sync_d2h"]
        print(f"{model_name}: D2H {d2h['count']} transfers, {d2h['bytes']} bytes")
        assert d2h == {"count": 0, "bytes": 0}, trace.report()
        assert len(embeds) == 1 and embeds[0].device == device
        torch.testing.assert_close(staged.cpu(), pixels.view(1, 8, 64).to(dtype))

        # Confirm that a host read of a fresh compiled output is observable.
        source = encoder(pixels[0].to(device))
        with torch.rbln.explain(with_stack=True) as cpu_trace:
            source.cpu()
        assert cpu_trace.dump()["runtime_residency"]["real_host_sync_d2h"]["count"] > 0


@pytest.mark.use_device
class TestPassthrough:
    def test_intermediate_and_embeds_passed_through(self):
        stager = _stager()
        inter = object()
        emb = object()
        staged = stager.stage(
            input_ids=_ids(2, 3),
            positions=_ids(2, 3),
            layout=_layout(),
            intermediate_tensors=inter,
            inputs_embeds=emb,
        )
        assert staged.intermediate_tensors is inter
        assert staged.inputs_embeds is emb
