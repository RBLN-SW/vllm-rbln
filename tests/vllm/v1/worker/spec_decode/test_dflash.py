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

# The DFlash drafter's host side, the compiled graphs stubbed out: the block
# mask, where the context K/V lands in the cache, which rows are the context,
# and the drafters it refuses.

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import vllm_rbln.v1.worker.spec_decode.dflash.speculator as dflash_module
from vllm_rbln.v1.worker.input_stager import InputStager
from vllm_rbln.v1.worker.spec_decode.dflash.speculator import DFlashSpeculator
from vllm_rbln.v1.worker.states import RequestState

LAYER = "model.layers.32.self_attn.attn"


def _speculator(k: int = 2, max_model_len: int = 16) -> DFlashSpeculator:
    speculator = object.__new__(DFlashSpeculator)
    speculator.num_speculative_steps = k
    speculator.strict_kv_producer = False
    speculator.num_query_per_req = 1 + k
    speculator.max_model_len = max_model_len
    speculator.max_num_tokens = 32
    speculator.req_states = RequestState(4, max_model_len, 8, torch.device("cpu"))
    return speculator


class TestBlockMask:
    def test_each_query_sees_the_context_and_the_whole_block(self):
        mask = _speculator(k=2)._block_mask(np.array([3, 5]), 2)

        assert mask.shape == (2, 1, 1, 3, 16)
        # Request 0's block holds positions 3-5, request 1's 5-7.
        assert mask[0, 0, 0].sum(-1).tolist() == [6, 6, 6]
        assert mask[1, 0, 0, 0].nonzero().view(-1).tolist() == list(range(8))

    def test_a_padded_row_sees_nothing(self):
        mask = _speculator(k=1)._block_mask(np.array([2]), 4)

        assert mask.shape[0] == 4
        assert not mask[1:].any()

    def test_a_sliding_window_bounds_each_query_but_keeps_the_block(self):
        # The block holds positions 6-8; a window of 3 keys behind each query.
        mask = _speculator(k=2)._block_mask(np.array([6]), 1, window=3)

        assert mask.shape == (1, 1, 1, 3, 16)
        seen = [row.nonzero().view(-1).tolist() for row in mask[0, 0, 0]]
        assert seen == [[4, 5, 6, 7, 8], [5, 6, 7, 8], [6, 7, 8]]


def _write(speculator, reqs, positions, block_table, block_size=4):
    """Write a context whose token t carries t + 1 in every head, into one
    draft layer of 2 KV heads; returns the layer's cache."""
    cache = torch.zeros(8, 2, 2, 1, block_size, 3)  # [blocks, k/v, heads, 1, S, D]
    num_context = len(positions)
    keys = (
        torch.arange(1.0, num_context + 1)
        .view(1, 1, -1, 1)
        .expand(1, 2, num_context, 3)
        .clone()
    )
    group = SimpleNamespace(
        kernel_block_size=None,
        kernel_block_stride=None,
        kv_cache_spec=SimpleNamespace(block_size=block_size),
        layer_names=[LAYER],
    )
    speculator.attn_groups = [[group]]
    speculator.block_tables = SimpleNamespace(block_tables=[np.array(block_table)])
    speculator.kv_caches = lambda: SimpleNamespace(
        caches=[cache], positions={LAYER: 0}, block_axes={LAYER: 0}
    )
    speculator.proj_buckets = (3, 32)
    speculator.proj_states = torch.zeros(32, 4)
    speculator.proj_positions = torch.zeros(1, 32, dtype=torch.int64)
    speculator.project_context_kv = lambda states, pos: (keys, -keys)
    speculator.model = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name=LAYER))
                )
            ]
        )
    )
    speculator._write_context_kv(
        np.arange(len(block_table)),
        np.array(reqs),
        np.array(positions),
        torch.zeros(num_context, 4),
    )
    return cache


class TestContextWrite:
    def test_a_context_crossing_a_block_lands_at_its_positions(self):
        # Request 0's positions 2-5 cross from block 5 into block 6.
        cache = _write(_speculator(), [0, 0, 0, 0], [2, 3, 4, 5], [[5, 6, 0, 0]])

        assert cache[5, 0, :, 0, 2:4, 0].tolist() == [[1.0, 2.0]] * 2
        assert cache[6, 0, :, 0, 0:2, 0].tolist() == [[3.0, 4.0]] * 2
        assert cache[6, 1, 1, 0, 0:2, 0].tolist() == [-3.0, -4.0]
        assert cache[[0, 1, 2, 3, 4, 7]].abs().sum() == 0

    def test_each_request_writes_through_its_own_table(self):
        cache = _write(_speculator(), [0, 1], [1, 1], [[2, 0, 0, 0], [3, 0, 0, 0]])

        assert cache[2, 0, 0, 0, 1, 0] == 1.0
        assert cache[3, 0, 0, 0, 1, 0] == 2.0


def _propose(speculator, positions, num_sampled, window_offsets=None, last=None):
    """Propose with the context write and the query pass recorded; the pass
    drafts 100 + its block start for every mask."""
    calls: dict[str, tuple] = {}

    def write(slots, reqs, ctx_positions, states):
        calls["write"] = (
            reqs.tolist(),
            ctx_positions.tolist(),
            states.view(-1).tolist(),
        )

    def query(slots, block_starts, sampled, dummy):
        calls["query"] = (block_starts.tolist(), sampled.tolist())
        k = speculator.num_speculative_steps
        return np.repeat(100 + block_starts, k).astype(np.int32)

    speculator._write_context_kv = write
    speculator._run_query_pass = query
    positions = np.array(positions)
    num_reqs, query_len = positions.shape
    states = speculator.req_states
    states.total_len.np[:num_reqs] = last if last is not None else positions[:, -1] + 1
    states.all_token_ids.np[np.arange(num_reqs), states.total_len.np[:num_reqs] - 1] = [
        7 + i for i in range(num_reqs)
    ]
    batch = SimpleNamespace(
        num_reqs=num_reqs,
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        positions=positions,
        num_scheduled_tokens=np.full(num_reqs, query_len),
        query_len_after_padding=query_len,
        window_offsets_np=None if window_offsets is None else np.array(window_offsets),
    )
    # Row r of request i holds 10 * i + r.
    hidden = torch.tensor(
        [10.0 * i + r for i in range(num_reqs) for r in range(query_len)]
    ).view(-1, 1)
    drafts = speculator.propose(batch, {}, hidden, np.array(num_sampled))
    return drafts.tolist(), calls


class TestPropose:
    def test_a_verify_step_writes_the_accepted_run_and_drafts_past_it(self):
        speculator = _speculator(k=2)
        # Windows start at rows 0 and 1; 2 and 1 tokens were committed.
        drafts, calls = _propose(
            speculator, [[4, 5, 6], [7, 8, 9]], [2, 1], window_offsets=[0, 1]
        )

        assert calls["write"] == ([0, 0, 1], [4, 5, 8], [0.0, 1.0, 11.0])
        assert calls["query"] == ([6, 9], [7, 8])
        assert drafts == [[106, 106], [109, 109]]

    def test_a_prefill_chunk_writes_every_token_but_drafts_nothing(self):
        speculator = _speculator(k=2)
        drafts, calls = _propose(speculator, [[0, 1, 2]], [0], last=8)

        assert calls["write"][1] == [0, 1, 2]
        assert drafts == [[7, 7]]

    def test_a_block_past_max_model_len_runs_no_query_pass(self):
        speculator = _speculator(k=2, max_model_len=16)
        drafts, calls = _propose(speculator, [[13]], [1])

        assert "write" in calls and "query" not in calls
        assert drafts == [[7, 7]]

    def test_a_request_past_max_model_len_leaves_the_others_drafting(self):
        speculator = _speculator(k=2, max_model_len=16)
        drafts, calls = _propose(speculator, [[4], [13], [8]], [1, 1, 1])

        assert calls["query"] == ([5, 9], [7, 9])
        assert drafts == [[105, 105], [8, 8], [109, 109]]

    def test_a_producer_writes_the_context_and_runs_no_query_pass(self):
        # The context KV is what a consumer's drafter reads; the drafts go
        # nowhere.
        speculator = _speculator(k=2)
        speculator.strict_kv_producer = True
        drafts, calls = _propose(speculator, [[4]], [1])

        assert "write" in calls and "query" not in calls
        assert drafts == [[0, 0]]


def _draft_config(**kwargs):
    config = dict(num_hidden_layers=2, layer_types=["full_attention"] * 2)
    config.update(kwargs)
    return SimpleNamespace(**config)


def _draft(*modules, causal=(False,)):
    draft = nn.Sequential(*modules)
    draft.get_draft_attn_causal = lambda: list(causal)
    return draft


def test_a_drafter_mixing_causal_and_non_causal_layers_is_refused(monkeypatch):
    monkeypatch.setattr(
        dflash_module,
        "load_dflash_model",
        lambda target, config: _draft(causal=(True, False)),
    )
    speculator = _speculator()
    speculator.vllm_config = None

    with pytest.raises(NotImplementedError, match="mixing causal"):
        speculator.load_draft_model(nn.Module(), set())


def test_a_causal_sliding_drafter_on_the_shift_kernel_cache_is_refused(monkeypatch):
    from vllm_rbln.v1.kv_cache import RBLNSlidingWindowSpec

    spec = object.__new__(RBLNSlidingWindowSpec)
    group = SimpleNamespace(layer_names=["d"], kv_cache_spec=spec)
    monkeypatch.setattr(
        dflash_module.DraftModelSpeculator,
        "set_attn",
        lambda self, attn_groups, *args, **kwargs: setattr(
            self, "attn_groups", attn_groups
        ),
    )

    with pytest.raises(NotImplementedError, match="paged sliding-window"):
        _speculator().set_attn([[group]])


def test_a_sliding_layer_reads_its_window_mask_and_the_full_one_the_block(
    monkeypatch,
):
    sliding, full = "model.layers.0.self_attn.attn", "model.layers.1.self_attn.attn"
    staged_slots = []

    class Builder:
        def _stage(self, t, slot):
            staged_slots.append(slot)
            return t

    group = SimpleNamespace(
        layer_names=[sliding, full], get_metadata_builder=lambda: Builder()
    )
    shared = SimpleNamespace(attn_masks=None)
    seen = {}

    def query_pass(input_ids, positions, token_indices):
        return torch.zeros(2, dtype=torch.int64)

    monkeypatch.setattr(
        dflash_module,
        "build_attn_metadata",
        lambda *args: {sliding: shared, full: shared},
    )
    monkeypatch.setattr(dflash_module, "stage_attn_metadata", lambda *args: None)

    class Context:
        def __init__(self, attn_metadata, *args, **kwargs):
            seen.update(attn_metadata)

        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(dflash_module, "set_forward_context", Context)
    monkeypatch.setattr(
        dflash_module, "build_kv_cache_forward_context_kwargs", lambda bases: {}
    )
    speculator = _speculator(k=1)
    speculator.vllm_config = None
    speculator.device = "cpu"
    speculator.d2t = None
    speculator.mask_token_id = 0
    speculator.attn_groups = [[group]]
    speculator.causal = False
    speculator.model = SimpleNamespace(sliding_layers={sliding: 2})
    speculator.block_tables = SimpleNamespace(
        get_dummy_block_tables=lambda num_reqs: ()
    )
    speculator.kv_caches = lambda: SimpleNamespace(bases=None)
    speculator._step_padding = lambda num_reqs, query_len: (num_reqs, {})
    speculator.input_stager = SimpleNamespace(
        stage=lambda **kw: SimpleNamespace(input_ids=None, positions=None)
    )
    speculator.query_pass = query_pass

    speculator._run_query_pass(np.array([0]), np.array([4]), np.array([9]), True)

    assert staged_slots == ["window_attn_masks_2"]
    # The full layer keeps the shared metadata and its whole-context mask.
    assert seen[full] is shared
    assert shared.attn_masks[0, 0, 0, 0].nonzero().view(-1).tolist() == list(range(6))
    assert seen[sliding] is not shared
    assert seen[sliding].attn_masks[0, 0, 0, 0].nonzero().view(-1).tolist() == [
        3,
        4,
        5,
    ]


def test_a_causal_drafter_keeps_the_builders_metadata(monkeypatch):
    # The block is a prefill chunk to a causal drafter: no mask replaces the
    # builder's, sliding-window layers included.
    metadata = SimpleNamespace(attn_masks=None)
    group = SimpleNamespace(layer_names=[LAYER], get_metadata_builder=lambda: None)
    seen = {}
    monkeypatch.setattr(
        dflash_module, "build_attn_metadata", lambda *args: {LAYER: metadata}
    )
    monkeypatch.setattr(dflash_module, "stage_attn_metadata", lambda *args: None)

    @contextlib.contextmanager
    def context(attn_metadata, *args, **kwargs):
        seen.update(attn_metadata)
        yield

    monkeypatch.setattr(dflash_module, "set_forward_context", context)
    monkeypatch.setattr(
        dflash_module, "build_kv_cache_forward_context_kwargs", lambda bases: {}
    )
    speculator = _speculator(k=1)
    speculator.vllm_config = None
    speculator.device = "cpu"
    speculator.d2t = None
    speculator.mask_token_id = 0
    speculator.attn_groups = [[group]]
    speculator.causal = True
    speculator.model = SimpleNamespace(sliding_layers={})
    speculator.block_tables = SimpleNamespace(
        get_dummy_block_tables=lambda num_reqs: ()
    )
    speculator.kv_caches = lambda: SimpleNamespace(bases=None)
    speculator._step_padding = lambda num_reqs, query_len: (num_reqs, {})
    speculator.input_stager = SimpleNamespace(
        stage=lambda **kw: SimpleNamespace(input_ids=None, positions=None)
    )
    speculator.query_pass = lambda *args: torch.zeros(1, dtype=torch.int64)

    speculator._run_query_pass(np.array([0]), np.array([4]), np.array([9]), True)

    assert seen[LAYER] is metadata
    assert metadata.attn_masks is None


def test_a_query_pass_runs_at_the_bucket_and_keeps_the_real_rows(monkeypatch):
    # Three requests at bucket 4: each block is the sampled token then mask
    # tokens at consecutive positions, the graph argmaxes the mask rows only,
    # and the padded request's drafts never come back.
    monkeypatch.setattr(dflash_module, "build_attn_metadata", lambda *args: {})
    monkeypatch.setattr(dflash_module, "stage_attn_metadata", lambda *args: None)
    monkeypatch.setattr(
        dflash_module, "set_forward_context", lambda *a, **k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dflash_module, "build_kv_cache_forward_context_kwargs", lambda bases: {}
    )
    speculator = _speculator(k=2)
    speculator.vllm_config = None
    speculator.device = "cpu"
    speculator.d2t = None
    speculator.mask_token_id = 5
    speculator.attn_groups = []
    speculator.causal = False
    speculator.model = SimpleNamespace(sliding_layers={})
    speculator.block_tables = SimpleNamespace(gather_block_tables=lambda *args: ())
    speculator.kv_caches = lambda: SimpleNamespace(bases=None)
    speculator._step_padding = lambda num_reqs, query_len: (4, {})
    speculator.input_stager = InputStager(torch.device("cpu"))
    seen: dict[str, list] = {}

    def query_pass(input_ids, positions, token_indices):
        seen.update(
            input_ids=input_ids.tolist(),
            positions=positions.tolist(),
            rows=token_indices.tolist(),
        )
        return torch.arange(len(token_indices))

    speculator.query_pass = query_pass

    drafts = speculator._run_query_pass(
        np.array([0, 1, 2]), np.array([4, 9, 6]), np.array([7, 8, 9]), dummy=False
    )

    assert seen["input_ids"][:3] == [[7, 5, 5], [8, 5, 5], [9, 5, 5]]
    assert seen["positions"][:3] == [[4, 5, 6], [9, 10, 11], [6, 7, 8]]
    assert seen["rows"] == [1, 2, 4, 5, 7, 8, 10, 11]
    assert drafts.tolist() == [0, 1, 2, 3, 4, 5]


def test_a_drafter_with_fused_moe_is_refused(monkeypatch):
    class FakeMoERunner(nn.Module):
        pass

    monkeypatch.setattr(dflash_module, "MoERunner", FakeMoERunner)
    monkeypatch.setattr(
        dflash_module,
        "load_dflash_model",
        lambda target, config: _draft(FakeMoERunner()),
    )
    speculator = _speculator()
    speculator.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=_draft_config(dflash_config={}))
    )
    speculator.vllm_config = None

    with pytest.raises(NotImplementedError, match="fused MoE"):
        speculator.load_draft_model(nn.Module(), set())


def _loader(monkeypatch, *, sink=None, neox=(True, True)):
    """`load_draft_model` over a one-layer draft and a target with one RoPE;
    `neox` is the target's and the draft's style."""

    class FakeRope(nn.Module):
        def __init__(self, is_neox_style):
            super().__init__()
            self.is_neox_style = is_neox_style

    monkeypatch.setattr(dflash_module, "RotaryEmbedding", FakeRope)
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.attention_sink_bias = sink
    layer.self_attn.rotary_emb = FakeRope(neox[1])
    draft = _draft()
    draft.model = nn.Module()
    draft.model.layers = nn.ModuleList([layer])
    monkeypatch.setattr(dflash_module, "load_dflash_model", lambda t, c: draft)
    speculator = _speculator()
    speculator.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=_draft_config(dflash_config={}))
    )
    speculator.vllm_config = None
    target = nn.Sequential(FakeRope(neox[0]))
    return lambda: speculator.load_draft_model(target, set()), draft


@pytest.mark.parametrize(
    ("sink", "neox", "error"),
    [
        (torch.zeros(1), (True, True), "attention sinks"),
        (None, (True, False), "RoPE style"),
    ],
)
def test_a_drafter_the_masked_pass_cannot_read_right_is_refused(
    monkeypatch, sink, neox, error
):
    load, _ = _loader(monkeypatch, sink=sink, neox=neox)
    with pytest.raises((NotImplementedError, ValueError), match=error):
        load()


def test_a_drafter_matching_its_target_loads(monkeypatch):
    load, draft = _loader(monkeypatch)
    assert load() is draft


def test_a_producer_warms_the_projection_but_no_query_pass():
    speculator = _speculator(k=2)
    speculator.strict_kv_producer = True
    speculator.proj_buckets = (3, 32)
    speculator.proj_states = torch.zeros(32, 4)
    speculator.proj_positions = torch.zeros(1, 32, dtype=torch.int64)
    projected = []
    speculator.project_context_kv = lambda states, pos: projected.append(len(states))
    speculator._step_padding = lambda num_reqs, query_len: (num_reqs, {})
    queried = []
    speculator._run_query_pass = lambda *args, **kwargs: queried.append(args)
    batch = SimpleNamespace(num_reqs=1, idx_mapping_np=np.zeros(1, np.int32))

    speculator.dummy_run(batch, {}, torch.zeros(1))

    assert projected == [32, 3]
    assert queried == []


def test_the_graph_count_is_what_warm_up_compiles():
    # The worker reserves a runtime a counted graph. A bucket of 16 requests
    # has 48 query tokens, past the 32-token budget, so warm-up skips its pass.
    speculator = _speculator(k=2)
    speculator.proj_buckets = (3, 32)
    speculator.proj_states = torch.zeros(32, 4)
    speculator.proj_positions = torch.zeros(1, 32, dtype=torch.int64)
    projected = set()
    speculator.project_context_kv = lambda states, pos: projected.add(len(states))
    speculator._step_padding = lambda num_reqs, query_len: (num_reqs, {})
    queried = []
    speculator._run_query_pass = lambda mapping, *args, **kw: queried.append(
        len(mapping)
    )
    shapes = [(bucket, 1, None) for bucket in (1, 4, 8, 16)]

    for bucket, _, _ in shapes:
        batch = SimpleNamespace(
            num_reqs=bucket, idx_mapping_np=np.zeros(bucket, np.int32)
        )
        speculator.dummy_run(batch, {}, torch.zeros(bucket))

    assert queried == [1, 4, 8]
    assert speculator.num_compiled_graphs([], shapes) == len(projected) + len(queried)


def _build_draft(monkeypatch, causal: bool):
    from vllm.model_executor.models import qwen3_dflash

    from vllm_rbln.models.qwen3_dflash.model import DFlashQwen3ForCausalLM

    def layer(name, window):
        attn = nn.Module()
        attn.layer_name = name
        attn.sliding_window = window
        attn.impl = SimpleNamespace(sliding_window=window)
        block = nn.Module()
        block.self_attn = nn.Module()
        block.self_attn.attn = attn
        block.self_attn.causal = causal and window is not None
        return block

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([layer("l0", 8), layer("l1", None)])

    monkeypatch.setattr(qwen3_dflash.DFlashQwen3ForCausalLM, "__init__", upstream_init)
    return DFlashQwen3ForCausalLM(vllm_config=None)


def test_a_sliding_draft_layer_is_declared_full_with_its_window_kept(monkeypatch):
    model = _build_draft(monkeypatch, causal=False)

    assert model.sliding_layers == {"l0": 8}
    attn = model.model.layers[0].self_attn.attn
    assert attn.sliding_window is None and attn.impl.sliding_window is None


def test_a_causal_sliding_draft_layer_keeps_its_window(monkeypatch):
    model = _build_draft(monkeypatch, causal=True)

    assert model.sliding_layers == {}
    attn = model.model.layers[0].self_attn.attn
    assert attn.sliding_window == 8 and attn.impl.sliding_window == 8
