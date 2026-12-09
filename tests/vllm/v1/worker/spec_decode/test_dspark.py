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

# The DSpark drafter over the DFlash one: its query block, its Markov drafting
# in the query pass, and the drafter it refuses.

import contextlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import vllm_rbln.v1.worker.spec_decode.dflash.speculator as dflash_module
from vllm_rbln.v1.worker.input_stager import InputStager
from vllm_rbln.v1.worker.spec_decode.dspark.speculator import DSparkSpeculator


def _speculator(k: int = 2, **hf_config) -> DSparkSpeculator:
    speculator = object.__new__(DSparkSpeculator)
    speculator.num_speculative_steps = k
    speculator.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(**hf_config))
    )
    return speculator


@pytest.mark.parametrize(
    ("hf_config", "query_len"),
    [({}, 3), ({"sample_from_anchor": True}, 3), ({"sample_from_anchor": False}, 4)],
)
def test_an_anchor_block_is_one_token_a_draft(hf_config, query_len):
    assert _speculator(k=3, **hf_config)._query_len() == query_len


def test_an_anchor_block_drafts_at_every_row(monkeypatch):
    # Two requests at bucket 2 with K=3: each block is the sampled token then
    # two mask tokens, and every row predicts.
    monkeypatch.setattr(dflash_module, "build_attn_metadata", lambda *args: {})
    monkeypatch.setattr(dflash_module, "stage_attn_metadata", lambda *args: None)
    monkeypatch.setattr(
        dflash_module, "set_forward_context", lambda *a, **k: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        dflash_module, "build_kv_cache_forward_context_kwargs", lambda bases: {}
    )
    speculator = _speculator(k=3)
    speculator.num_query_per_req = speculator._query_len()
    speculator.max_num_tokens = 32
    speculator.vllm_config = None
    speculator.device = "cpu"
    speculator.d2t = None
    speculator.mask_token_id = 5
    speculator.attn_groups = []
    speculator.causal = True
    speculator.model = SimpleNamespace(sliding_layers={})
    speculator.req_states = SimpleNamespace(num_computed_tokens_np=np.zeros(4))
    speculator.block_tables = SimpleNamespace(gather_block_tables=lambda *args: ())
    speculator.kv_caches = lambda: SimpleNamespace(bases=None)
    speculator._step_padding = lambda num_reqs, query_len: (2, {})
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
        np.array([0, 1]), np.array([4, 9]), np.array([7, 8]), dummy=False
    )

    assert seen["input_ids"] == [[7, 5, 5], [8, 5, 5]]
    assert seen["positions"] == [[4, 5, 6], [9, 10, 11]]
    assert seen["rows"] == [0, 1, 2, 3, 4, 5]
    assert drafts.tolist() == [0, 1, 2, 3, 4, 5]


class _MarkovDraft:
    """Logits that favour token 0 at every step, and a Markov bias that favours
    the token after the previous one. Drafts map to the target vocabulary by
    adding 1, so a draft that read an unmapped one drifts."""

    vocab = 8

    def compute_draft_logits(self, hidden_states):
        logits = torch.zeros(hidden_states.shape[0], self.vocab)
        logits[:, 0] = 1.0
        return logits

    def markov_embed(self, token_ids):
        return token_ids

    def markov_bias(self, prev):
        return 2.0 * nn.functional.one_hot((prev.long() + 1) % self.vocab, self.vocab)

    def map_draft_to_target(self, draft_ids):
        return draft_ids + 1


def test_each_draft_takes_the_bias_of_the_target_id_before_it():
    speculator = _speculator(k=3)
    speculator.model = _MarkovDraft()
    input_ids = torch.tensor([[1, 5, 5], [4, 5, 5]], dtype=torch.int32)

    drafts = speculator._draft_tokens(input_ids, torch.zeros(6, 4))

    # From the anchor `a`: draft a+1 maps to a+2, which the next step follows.
    assert drafts.tolist() == [[3, 5, 7], [6, 8, 2]]


def test_the_query_pass_maps_the_drafts_so_the_host_does_not(monkeypatch):
    monkeypatch.setattr(
        dflash_module.DFlashSpeculator, "compile_graphs", lambda self, compile: None
    )
    speculator = _speculator()
    speculator.d2t = np.arange(4)

    speculator.compile_graphs(lambda fn: fn)

    assert speculator.d2t is None


def test_a_top_k_drafter_is_refused():
    speculator = _speculator(dspark_draft_topk=4)
    with pytest.raises(NotImplementedError, match="dspark_draft_topk"):
        speculator.load_draft_model(nn.Module(), set())


def test_a_causal_sliding_draft_layer_caches_on_the_draft_window(monkeypatch):
    from vllm.model_executor.models import qwen3_dspark
    from vllm.v1.kv_cache_interface import SlidingWindowSpec

    from vllm_rbln.model_executor.layers.attention import RBLNAttention
    from vllm_rbln.models.qwen3_dflash.model import RBLNDraftWindowAttention
    from vllm_rbln.models.qwen3_dspark.model import Qwen3DSparkForCausalLM
    from vllm_rbln.v1.kv_cache import RBLNDraftWindowSpec

    def upstream_init(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        attn = nn.Module()
        attn.layer_name = "l0"
        attn.sliding_window = 8
        layer = nn.Module()
        layer.self_attn = nn.Module()
        layer.self_attn.attn = attn
        layer.self_attn.causal = True
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([layer])

    monkeypatch.setattr(qwen3_dspark.Qwen3DSparkForCausalLM, "__init__", upstream_init)
    spec = SlidingWindowSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=8,
        dtype=torch.bfloat16,
        sliding_window=8,
    )
    monkeypatch.setattr(RBLNAttention, "get_kv_cache_spec", lambda self, c: spec)

    model = Qwen3DSparkForCausalLM(vllm_config=None)

    attn = model.model.layers[0].self_attn.attn
    assert type(attn) is RBLNDraftWindowAttention
    assert attn.sliding_window == 8
    assert model.sliding_layers == {}
    draft = attn.get_kv_cache_spec(None)
    assert type(draft) is RBLNDraftWindowSpec
    assert draft.page_size_bytes == spec.page_size_bytes
    assert draft.sliding_window == 8
