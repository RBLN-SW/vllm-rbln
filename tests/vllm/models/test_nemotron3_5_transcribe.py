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

"""The RBLN Nemotron-3.5-Transcribe audio path (one fixed-shape window a run,
the speaker state carried from run to run) tracks upstream's audio tower on
the same random weights, in float64 so that no speaker decision flips on
rounding."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    init_distributed_environment,
)
from vllm.model_executor.models.nemotron3_5_transcribe_audio import (
    Nemotron3_5TranscribeAudioTower,
)

from tests.vllm.vllm_config import make_vllm_config
from vllm_rbln.compilation.compiler import compile
from vllm_rbln.config import RBLNConfig
from vllm_rbln.models.nemotron_h.model import (
    Nemotron3_5TranscribeForConditionalGeneration as RBLNModel,
)
from vllm_rbln.models.nemotron_h.nemotron3_5_transcribe_audio import (
    compress_spkcache,
)
from vllm_rbln.v1.worker.encoder_graph import RBLNEncoderGraphManager

SAMPLE_RATE = 16000
# vLLM's window defaults: 40 s windows of 500 encoder frames, 50 frames of
# context each side, a speaker cache of 188 frames and a FIFO of 40.
ONLINE = dict(
    window_frames=500,
    left_context_frames=50,
    right_context_frames=50,
    fifo_len=40,
    spkcache_update_period=300,
    spkcache_len=188,
)


def _encoder_config(d_model: int, qk_norm: bool, rotary_fraction: float) -> dict:
    return dict(
        feat_in=128,
        d_model=d_model,
        n_heads=2,
        n_layers=2,
        ff_expansion=4.0,
        qkv_bias=False,
        qk_norm=qk_norm,
        pre_block_norm=True,
        subsampling_factor=8,
        rope_base=10000.0,
        rotary_fraction=rotary_fraction,
        xscaling=False,
    )


def _audio_config() -> dict:
    """The checkpoint's audio config, narrowed: what upstream's
    resolve_audio_config returns."""
    return {
        "preprocessor": dict(
            sample_rate=SAMPLE_RATE,
            win_length=400,
            hop_length=160,
            n_fft=512,
            n_mels=128,
            preemph=0.97,
            log_zero_guard_value=2**-24,
            mag_power=2.0,
            pad_value=0.0,
        ),
        "asr_encoder": _encoder_config(64, qk_norm=True, rotary_fraction=0.5),
        "speaker_encoder": _encoder_config(32, qk_norm=False, rotary_fraction=1.0),
        "sortformer": dict(
            num_speakers=8,
            fc_d_model=32,
            tf_d_model=16,
            spkcache_sil_frames_per_spk=1,
            pred_score_threshold=0.25,
            max_index=99999,
            scores_boost_latest=0.05,
            strong_boost_rate=0.75,
            weak_boost_rate=1.5,
            min_pos_scores_rate=0.5,
        ),
        "online": ONLINE,
        "fusion": dict(
            speaker_feature_mode="thresholded",
            speaker_activity_threshold=0.5,
            spk_kernel_scale=1.0,
        ),
        "projection": dict(input_dim=64, output_dim=48),
    }


@pytest.fixture
def tower(tmp_path):
    vllm_config = make_vllm_config(model="JackFram/llama-68m", max_model_len=2048)
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{tmp_path}/dist",
            local_rank=0,
            backend="gloo",
        )
        ensure_model_parallel_initialized(1, 1)
        try:
            torch.manual_seed(0)
            tower = Nemotron3_5TranscribeAudioTower(_audio_config()).double()
            for name, param in tower.named_parameters():
                # A speaker head strong enough that its activity varies.
                param.data.normal_(0, 1.0 if "sortformer" in name else 0.1)
            featurizer = tower.preprocessor.featurizer
            featurizer.fb.data = torch.rand_like(featurizer.fb) * 0.1
            featurizer.window.data = torch.hann_window(400, dtype=torch.float64)
            yield tower
        finally:
            torch._dynamo.reset()
            destroy_model_parallel()
            destroy_distributed_environment()


def _manager(tower):
    """The RBLN model over `tower` under its encoder graph manager, running the
    window module eagerly and recording each run's outputs."""
    model = RBLNModel.__new__(RBLNModel)
    nn.Module.__init__(model)
    model.audio_tower = tower
    manager = RBLNEncoderGraphManager(model, [ONLINE["window_frames"]], "cpu")
    runs = []

    def record(module):
        def run(*inputs):
            runs.append(module(*inputs))
            return runs[-1]

        return run

    manager.compile(record)
    return manager, runs


def _clip(seconds: float) -> dict:
    num_samples = int(seconds * SAMPLE_RATE)
    return {
        "audio_signal": [torch.randn(num_samples) * 0.1],
        "audio_signal_length": torch.tensor([num_samples]),
    }


# One window, its first only, 40 s exactly, a second window of 43 frames, and
# three windows: the first window's empty cache, a short last core and a
# window whose right context is cut by the clip's end.
@pytest.mark.parametrize("seconds", [0.01, 7.0, 40.0, 43.37, 84.13, 100.0])
def test_the_window_runs_match_upstream_s_audio_tower(tower, seconds):
    manager, runs = _manager(tower)
    clip = _clip(seconds)

    with torch.inference_mode():
        expected = tower.encode(clip["audio_signal"], clip["audio_signal_length"])
        (embeds,) = manager.execute(clip)

    torch.testing.assert_close(embeds, expected[0], rtol=1e-12, atol=1e-12)
    assert len(runs) == -(-embeds.shape[0] // ONLINE["window_frames"])


def test_each_window_hands_the_next_upstream_s_speaker_state(tower):
    speaker = tower.encoder.diarization_model
    step = speaker.step
    states = []

    def recorded_step(*args, **kwargs):
        state, preds = step(*args, **kwargs)
        states.append(state)
        return state, preds

    speaker.step = recorded_step
    manager, runs = _manager(tower)
    clip = _clip(100.0)

    with torch.inference_mode():
        tower.encode(clip["audio_signal"], clip["audio_signal_length"])
        manager.execute(clip)

    # A last window's state is never read.
    assert len(runs) == len(states) == 3
    for state, (_, spkcache, fifo, spkcache_preds) in zip(states[:-1], runs[:-1]):
        assert state.spkcache_compressed
        torch.testing.assert_close(spkcache, state.spkcache, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(fifo, state.fifo, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            spkcache_preds.transpose(1, 2),
            state.spkcache_preds,
            rtol=1e-12,
            atol=1e-12,
        )


# Dense speech; and speech in few frames, so that most picks are -inf.
@pytest.mark.parametrize("speech_frames", [None, 60])
def test_the_compression_picks_upstream_s_frames(tower, speech_frames):
    modules = tower.encoder.diarization_model.sortformer_modules
    torch.manual_seed(0)
    num_frames = ONLINE["spkcache_len"] + ONLINE["window_frames"]
    emb = torch.randn(1, num_frames, 32, dtype=torch.float64)
    preds = torch.rand(1, num_frames, 8, dtype=torch.float64)
    # A cache holds a frame twice once two speakers picked it: tied scores.
    emb[:, 1::2], preds[:, 1::2] = emb[:, ::2], preds[:, ::2]
    # Speakers without positive scores, and one silent throughout.
    preds[..., :3] *= 0.6
    preds[..., 7] = 0.1
    if speech_frames is not None:
        preds[:, speech_frames:] *= 0.4
    emb_got, preds_got = compress_spkcache(modules, emb, preds.transpose(1, 2))
    emb_want, preds_want = modules._compress_spkcache(emb.clone(), preds.clone())
    torch.testing.assert_close(emb_got, emb_want, rtol=0, atol=0)
    torch.testing.assert_close(preds_got.transpose(1, 2), preds_want, rtol=0, atol=0)


def test_the_window_module_traces_as_one_graph(tower):
    model = RBLNModel.__new__(RBLNModel)
    nn.Module.__init__(model)
    model.audio_tower = tower
    module = model.get_rbln_encoder_module().eval()
    specs = model.get_rbln_encoder_input_specs(ONLINE["window_frames"])
    first, second = model.prepare_rbln_encoder_replay_buffers(_clip(43.37))
    state = [torch.zeros(spec.shape, dtype=torch.float64) for spec in specs[-3:]]
    graphs = []

    def capture(graph, inputs, **kwargs):
        graphs.append(graph)
        return graph.forward

    compiled = compile(module, backend=capture, fullgraph=True, use_cache=False)
    with torch.inference_mode():
        for run in (first, second):
            # The short last core, padded as the manager stages it.
            core = run[0].new_zeros(specs[0].shape)
            core[: run[0].shape[0]] = run[0]
            speaker_core = core.clone()
            speaker_core[: run[2].shape[0]] = run[2]
            inputs = [core, run[1], speaker_core, *run[3:], *state]
            for got, want in zip(compiled(*inputs), module(*inputs)):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
    assert len(graphs) == 1


def _token_budgets(budgets=(), audio=1, **online):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_multimodal_config=lambda: SimpleNamespace(
                get_limit_per_prompt=lambda modality: audio
            ),
            hf_config=SimpleNamespace(audio_config={"online": ONLINE | online}),
        ),
        additional_config=RBLNConfig(encoder_token_budgets=list(budgets)),
    )
    return RBLNModel.get_rbln_encoder_token_budgets(vllm_config)


def test_the_encoder_compiles_one_window():
    assert _token_budgets() == [500]
    assert _token_budgets([500]) == [500]
    assert _token_budgets(audio=0) == []
    with pytest.raises(ValueError, match="compiles one window of 500"):
        _token_budgets([256, 500])


@pytest.mark.parametrize(
    "online",
    [
        # The first window's pops do not overflow the cache.
        dict(window_frames=228),
        # The first window pops more than window_frames - fifo_len.
        dict(spkcache_update_period=461),
        # The second window's left context runs past the clip's start.
        dict(window_frames=300, left_context_frames=301),
    ],
)
def test_a_speaker_cache_the_window_graph_cannot_hold_is_refused(online):
    with pytest.raises(ValueError, match="window_frames > spkcache_len"):
        _token_budgets(**online)
