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

# The speculative-decode halves of _prepare_inputs and _bookkeeping_sync: the
# runner builds the query the scheduler assumed, and reads the rejection
# sampler's output back.

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
import torch
from vllm.config import ECTransferConfig, ModelConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sequence import IntermediateTensors
from vllm.v1.outputs import SamplerOutput

import vllm_rbln.v1.worker.rbln_model_runner as mr
from tests.vllm.v1.worker.utils import (
    MAX_MODEL_LEN,
    make_kv_cache_config,
    make_scheduler_output,
    make_speculative_config,
    schedule_cached,
    schedule_new,
)

pytestmark = pytest.mark.use_device


class _InGraphMergeModel(torch.nn.Module):
    merges_mm_embeds_in_graph = True


class TestPreprocessBeforeStaging:
    @pytest.mark.parametrize("is_prefill", [False, True])
    @pytest.mark.parametrize("is_first_rank", [False, True])
    def test_prepared_inputs_remain_cpu_views(
        self, make_model_runner, monkeypatch, is_prefill, is_first_rank
    ):
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=is_first_rank)
        )
        runner = make_model_runner()
        runner.is_prefill = is_prefill
        runner.input_ids[:3] = torch.tensor([1, 2, 3], dtype=runner.input_ids.dtype)
        runner.positions[:3] = torch.tensor([0, 1, 2], dtype=runner.positions.dtype)

        intermediate = IntermediateTensors({"hidden_states": torch.ones(1, 3, 4)})
        prepared = runner._preprocess(
            schedule_new("a"),
            1,
            2,
            3,
            torch.tensor([2], dtype=torch.int32),
            intermediate,
        )[0]
        runner.input_ids[0] = 42

        assert prepared.input_ids.tolist() == [[42, 2, 3]]
        assert prepared.input_ids.device.type == "cpu"
        assert prepared.positions.tolist() == [[0, 1, 2]]
        assert (prepared.token_indices is not None) == is_prefill
        assert prepared.intermediate_tensors is (
            None if is_first_rank else intermediate
        )

    @pytest.mark.parametrize(
        ("num_kv_groups", "use_gdn"), [(1, False), (2, False), (2, True)]
    )
    def test_decode_repairs_cpu_input_before_staging(
        self, make_model_runner, monkeypatch, num_kv_groups, use_gdn
    ):
        """Keep CPU preparation ahead of blocking copies in the current pipeline."""
        from tests.vllm.v1.worker.test_async_output import _async_output

        monkeypatch.setattr(
            mr,
            "get_pp_group",
            lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
        )
        layers = tuple(f"layer.{index}" for index in range(num_kv_groups))
        runner = make_model_runner(layers=layers, init_kv_cache=False)
        runner.initialize_kv_cache(
            make_kv_cache_config(runner, groups=[(layer,) for layer in layers])
        )
        if use_gdn:
            from vllm.v1.kv_cache_interface import MambaSpec

            group = runner.attn_groups[-1][0]
            group.metadata_builders = [
                mr.RBLNGDNAttentionMetadataBuilder(
                    MambaSpec(
                        block_size=MAX_MODEL_LEN,
                        shapes=((4, 128, 128),),
                        dtypes=(torch.bfloat16,),
                    ),
                    group.layer_names,
                    runner.vllm_config,
                    runner.device,
                )
            ]
        runner.use_async_scheduling = True
        runner._update_states(schedule_new("a", block_ids=[tuple([0] for _ in layers)]))
        state = runner.requests["a"]
        n = state.num_prompt_tokens
        state.output_token_ids.append(-1)
        runner.input_batch.token_ids_cpu[0, n] = -1
        runner.input_batch.num_tokens_no_spec[0] = n + 1
        previous = _async_output(
            torch.tensor([[42]], dtype=torch.int32),
            req_ids=["a"],
            placeholder_pos={"a": n},
        )
        runner._prev_async_output = previous
        order = []
        original_kwargs = runner._init_model_kwargs
        original_readback = previous.get_sampled_token_ids_cpu
        original_stage = runner.input_stager.stage
        original_metadata = runner._build_attention_metadata
        original_metadata_stage = mr.RBLNFlashAttentionMetadataBuilder.stage
        original_gdn_stage = mr.RBLNGDNAttentionMetadataBuilder.stage

        def kwargs():
            order.append("cpu_kwargs")
            return original_kwargs()

        def readback():
            order.append("readback")
            return original_readback()

        def stage(**values):
            order.append("stage")
            assert values["input_ids"].tolist() == [[42]]
            return original_stage(**values)

        def metadata(**values):
            order.append("metadata")
            return original_metadata(**values)

        def metadata_stage(builder, values, group_shared):
            order.append("metadata_stage")
            assert group_shared is runner._group_shared_staging
            if isinstance(builder, mr.RBLNGDNAttentionMetadataBuilder):
                return original_gdn_stage(builder, values, group_shared)
            return original_metadata_stage(builder, values, group_shared)

        def forward(**values):
            order.append("forward")
            assert values["input_ids"][0, 0] == 42
            return torch.zeros((1, 1, 4)), torch.zeros((1, 1, 1000)), None

        monkeypatch.setattr(runner, "_init_model_kwargs", kwargs)
        monkeypatch.setattr(previous, "get_sampled_token_ids_cpu", readback)
        monkeypatch.setattr(runner.input_stager, "stage", stage)
        monkeypatch.setattr(runner, "_build_attention_metadata", metadata)
        monkeypatch.setattr(
            mr.RBLNFlashAttentionMetadataBuilder, "stage", metadata_stage
        )
        monkeypatch.setattr(mr.RBLNGDNAttentionMetadataBuilder, "stage", metadata_stage)
        monkeypatch.setattr(runner, "model_executable", forward, raising=False)

        runner.execute_model(
            schedule_cached(
                req_ids=["a"], num_computed_tokens=[n], num_output_tokens=[1]
            )
        )

        readback_index = order.index("readback")
        forward_index = order.index("forward")
        assert order.index("metadata") < readback_index
        assert order.index("cpu_kwargs") < readback_index
        assert readback_index < order.index("stage") < forward_index
        assert order.count("metadata_stage") == num_kv_groups
        assert all(
            readback_index < index < forward_index
            for index, phase in enumerate(order)
            if phase == "metadata_stage"
        )
        assert state.output_token_ids == [42]


class TestResolveMultiModalSupport:
    @staticmethod
    def _multimodal(monkeypatch, value: bool) -> None:
        monkeypatch.setattr(
            ModelConfig, "supports_multimodal_inputs", property(lambda self: value)
        )

    def test_a_text_model_stays_off_the_path(self, make_model_runner, monkeypatch):
        runner = make_model_runner()
        self._multimodal(monkeypatch, False)
        runner.model = _InGraphMergeModel()

        assert runner._resolve_mm_support() is False

    def test_a_model_that_merges_in_graph_opts_in(self, make_model_runner, monkeypatch):
        runner = make_model_runner()
        self._multimodal(monkeypatch, True)
        runner.model = _InGraphMergeModel()

        assert runner._resolve_mm_support() is True

    def test_any_other_multimodal_model_is_refused(
        self, make_model_runner, monkeypatch
    ):
        runner = make_model_runner()
        self._multimodal(monkeypatch, True)
        runner.model = SimpleNamespace(embed_multimodal=lambda **kw: ())

        with pytest.raises(ValueError, match="SupportsRBLNMultiModal"):
            runner._resolve_mm_support()


class TestEncoderCacheReserve:
    @pytest.mark.parametrize("lookahead, doubled", [(0, 1), (1, 2)])
    @pytest.mark.parametrize(
        "dtype, base", [(torch.bfloat16, 2**24), (torch.float32, 2**25)]
    )
    def test_reserves_the_scheduler_capacity_without_tp_division(
        self, monkeypatch, dtype, base, lookahead, doubled
    ):
        runner = mr.RBLNModelRunner.__new__(mr.RBLNModelRunner)
        runner.supports_mm_inputs = True
        runner.device = SimpleNamespace(type="rbln")
        runner.vllm_config = SimpleNamespace(ec_transfer_config=None)
        runner.model_config = SimpleNamespace(get_hidden_size=lambda: 2048)
        runner.dtype = dtype
        runner.parallel_config = SimpleNamespace(tensor_parallel_size=4)
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )
        monkeypatch.setattr(mr, "mm_prefill_lookahead", lambda config: lookahead)
        budget = Mock(return_value=SimpleNamespace(encoder_cache_size=4096))
        monkeypatch.setattr(mr, "MultiModalBudget", budget)

        assert runner.encoder_cache_reserve_bytes == base * doubled
        assert runner.encoder_cache_reserve_bytes == base * doubled
        budget.assert_called_once_with(
            runner.vllm_config, mr.MULTIMODAL_REGISTRY, enable_cache=False
        )

    @pytest.mark.parametrize(
        "ec_role, reserved",
        [("ec_producer", True), ("ec_both", True), ("ec_consumer", False)],
    )
    def test_a_consumer_only_engine_keeps_its_cache_on_the_host(
        self, monkeypatch, ec_role, reserved
    ):
        """The EC connectors load into host memory, so a consumer that never
        encodes holds no cache on the device; a producer or ec_both does."""
        runner = mr.RBLNModelRunner.__new__(mr.RBLNModelRunner)
        runner.supports_mm_inputs = True
        runner.device = SimpleNamespace(type="rbln")
        runner.vllm_config = SimpleNamespace(
            ec_transfer_config=ECTransferConfig(
                ec_connector="RBLNECCPUConnector", ec_role=ec_role
            )
        )
        runner.model_config = SimpleNamespace(get_hidden_size=lambda: 2048)
        runner.dtype = torch.bfloat16
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )
        monkeypatch.setattr(mr, "mm_prefill_lookahead", lambda config: 0)
        budget = Mock(return_value=SimpleNamespace(encoder_cache_size=4096))
        monkeypatch.setattr(mr, "MultiModalBudget", budget)

        assert runner.encoder_cache_reserve_bytes == (2**24 if reserved else 0)
        assert budget.called is reserved

    @pytest.mark.parametrize("draft_accepts_rbln_mm", [False, True])
    def test_matches_the_scheduler_under_multimodal_draft_lookahead(
        self, monkeypatch, draft_accepts_rbln_mm
    ):
        """Qwen3.5 + MTP: RBLNScheduler doubles its manager's capacity for the
        drafter's one-token lookahead, and the reserve must cover those rows,
        not the base `MultiModalBudget.encoder_cache_size` it was rebuilt from."""
        from vllm.multimodal import MULTIMODAL_REGISTRY
        from vllm.multimodal.encoder_budget import MultiModalBudget
        from vllm.utils.torch_utils import get_dtype_size
        from vllm.v1.structured_output import StructuredOutputManager

        from tests.vllm.v1.core.utils import full_attention_spec, make_kv_cache_config
        from tests.vllm.vllm_config import make_vllm_config
        from vllm_rbln.model_executor.models.qwen3_5 import RBLNQwen3_5MTP
        from vllm_rbln.v1.core.rbln_scheduler import RBLNScheduler
        from vllm_rbln.v1.worker.kv_placement import allocation_size

        monkeypatch.setattr(
            RBLNQwen3_5MTP,
            "supports_rbln_multimodal_embeddings",
            draft_accepts_rbln_mm,
            raising=False,
        )
        config = make_vllm_config(
            model="Qwen/Qwen3.5-4B",
            max_model_len=8192,
            max_num_seqs=1,
            max_num_batched_tokens=512,
            enable_prefix_caching=False,
            limit_mm_per_prompt={"image": 2, "video": 0},
            mm_processor_kwargs={"max_pixels": 4194304},
            speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        )
        config.cache_config.num_gpu_blocks = 64
        sched = RBLNScheduler(
            vllm_config=config,
            kv_cache_config=make_kv_cache_config([full_attention_spec(1024)], 64),
            block_size=1024,
            log_stats=True,
            structured_output_manager=StructuredOutputManager(config),
        )
        base = MultiModalBudget(
            config, MULTIMODAL_REGISTRY, enable_cache=False
        ).encoder_cache_size
        rows = sched.encoder_cache_manager.cache_size
        assert rows == (2 * base if draft_accepts_rbln_mm else base)

        runner = mr.RBLNModelRunner.__new__(mr.RBLNModelRunner)
        runner.supports_mm_inputs = True
        runner.device = SimpleNamespace(type="rbln")
        runner.vllm_config = config
        runner.model_config = config.model_config
        runner.dtype = config.model_config.dtype
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )

        assert runner.encoder_cache_reserve_bytes == allocation_size(
            rows
            * config.model_config.get_hidden_size()
            * get_dtype_size(config.model_config.dtype)
        )

    @pytest.mark.parametrize(
        "supports_mm, device, first_rank",
        [(False, "rbln", True), (True, "cpu", True), (True, "rbln", False)],
    )
    def test_no_device_encoder_cache_needs_no_reserve(
        self, monkeypatch, supports_mm, device, first_rank
    ):
        runner = mr.RBLNModelRunner.__new__(mr.RBLNModelRunner)
        runner.supports_mm_inputs = supports_mm
        runner.device = SimpleNamespace(type=device)
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=first_rank)
        )
        budget = Mock()
        monkeypatch.setattr(mr, "MultiModalBudget", budget)

        assert runner.encoder_cache_reserve_bytes == 0
        budget.assert_not_called()


class _MmPrefixModel(_InGraphMergeModel):
    def __init__(self, longest):
        super().__init__()
        self.longest = longest

    def max_mm_prefix_range_len(self, vllm_config):
        return self.longest


class TestResolveMmPrefixSupport:
    """An mm prefix LM is served only when every cap the scheduler puts on a
    prefill chunk holds its longest range."""

    @staticmethod
    def _runner(make_model_runner, monkeypatch, model, **config):
        monkeypatch.setattr(
            ModelConfig, "supports_multimodal_inputs", property(lambda self: True)
        )
        monkeypatch.setattr(ModelConfig, "is_mm_prefix_lm", property(lambda self: True))
        runner = make_model_runner(**config)
        runner.model = model
        return runner

    def test_a_model_naming_no_longest_range_is_refused(
        self, make_model_runner, monkeypatch
    ):
        runner = self._runner(make_model_runner, monkeypatch, _InGraphMergeModel())

        with pytest.raises(ValueError, match="SupportsRBLNMmPrefix"):
            runner._resolve_mm_support()

    @pytest.mark.parametrize(
        "flag", ["long_prefill_token_threshold", "max_num_scheduled_tokens"]
    )
    def test_a_cap_that_would_split_a_range_is_refused(
        self, make_model_runner, monkeypatch, flag
    ):
        runner = self._runner(
            make_model_runner, monkeypatch, _MmPrefixModel(128), **{flag: 64}
        )

        with pytest.raises(ValueError, match=flag) as refused:
            runner._resolve_mm_support()
        assert "--rbln-encoder-token-budgets" in str(refused.value)

    def test_a_threshold_and_chunk_equal_to_the_longest_range_are_taken(
        self, make_model_runner, monkeypatch
    ):
        runner = self._runner(
            make_model_runner,
            monkeypatch,
            _MmPrefixModel(280),
            long_prefill_token_threshold=280,
            max_num_batched_tokens=280,
        )

        assert runner._resolve_mm_support() is True

    @pytest.mark.parametrize("gemma4_mtp", [False, True])
    def test_only_the_gemma4_mtp_assistant_drafts_over_ranges(
        self, make_model_runner, monkeypatch, gemma4_mtp
    ):
        runner = self._runner(make_model_runner, monkeypatch, _MmPrefixModel(128))
        runner.speculative_config = SimpleNamespace(use_gemma4_mtp=lambda: gemma4_mtp)

        if gemma4_mtp:
            assert runner._resolve_mm_support() is True
        else:
            with pytest.raises(ValueError, match="Speculative decoding"):
                runner._resolve_mm_support()

    def test_a_range_longer_than_the_longest_chunk_is_refused_with_a_fix(
        self, make_model_runner, monkeypatch
    ):
        # The step budget holds the range; only the longest chunk does not.
        runner = self._runner(
            make_model_runner,
            monkeypatch,
            _MmPrefixModel(1120),
            max_num_batched_tokens=512,
            block_size=8192,
            additional_config={"prefill_chunk_size": [512]},
        )

        with pytest.raises(ValueError) as refused:
            runner._resolve_mm_support()
        message = str(refused.value)
        # The examples have to parse: the flag takes space-separated sizes.
        assert (
            "--max-num-batched-tokens 2048 --rbln-prefill-chunk-size 512 2048"
            in message
        )
        assert "--rbln-prefill-chunk-size 512 1152" in message
        assert (
            "range of 1120 tokens" in message
            and "divides --block-size (8192)" in message
        )


class TestGatherMultimodalEmbeddings:
    @pytest.mark.parametrize("draft_type", ["mtp", "dflash"])
    def test_proposer_receives_shifted_embeddings_and_both_position_views(
        self, make_model_runner, monkeypatch, draft_type
    ):
        from tests.vllm.v1.spec_decode.utils import make_cad
        from vllm_rbln.v1.spec_decode.dflash import RBLNDFlashProposer
        from vllm_rbln.v1.spec_decode.eagle import RBLNEagleProposer

        monkeypatch.setattr(
            mr,
            "get_pp_group",
            lambda: SimpleNamespace(is_last_rank=True, is_first_rank=True),
        )
        runner = make_model_runner()
        step = schedule_new(
            "image", prompt_token_ids=[[1] * 8], num_scheduled_tokens=[3]
        )
        step.scheduled_new_reqs[0].mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="image",
                mm_position=PlaceholderRange(offset=0, length=3),
            )
        ]
        runner._update_states(step)
        hidden_size = runner.model_config.get_hidden_size()
        runner.encoder_cache["image"] = (
            torch.tensor([11.0, 22.0, 33.0]).view(3, 1).expand(-1, hidden_size)
        )
        runner.is_prefill = True
        runner.supports_mm_inputs = True
        speculative_config = SimpleNamespace(
            method=draft_type,
            use_eagle=lambda: True,
            use_multi_module_mtp=lambda: False,
        )
        runner.speculative_config = speculative_config
        runner.vllm_config.speculative_config = speculative_config
        runner.input_ids[:3] = torch.tensor([10, 11, 12], dtype=runner.input_ids.dtype)
        runner.positions[:3] = torch.arange(3)
        runner.decode_back_pad[:1] = 0
        runner.mrope_positions = torch.tensor([[0, 0, 0], [0, 1, 2], [0, 0, 1]])
        draft_cls = RBLNEagleProposer if draft_type == "mtp" else RBLNDFlashProposer
        drafter = Mock(spec=draft_cls)
        drafter.supports_mm_inputs = draft_type == "mtp"
        drafter.uses_mrope = True
        if draft_type == "dflash":
            drafter.propose = create_autospec(
                RBLNDFlashProposer.propose.__get__(drafter)
            )
        drafter.prepare_next_token_ids_padded.return_value = (
            torch.tensor([13]),
            torch.tensor([1]),
        )
        runner.drafter = drafter
        hidden = torch.zeros(3, hidden_size)
        runner.propose_draft_token_ids(
            step,
            torch.tensor([[13]]),
            runner.input_batch.sampling_metadata,
            hidden,
            hidden,
            None,
            make_cad([0, 3], [3]),
            None,
        )

        inputs = drafter.propose.call_args.kwargs
        torch.testing.assert_close(inputs["target_positions"], torch.arange(3))
        if draft_type == "dflash":
            assert "target_mrope_positions" not in inputs
            return
        torch.testing.assert_close(
            inputs["target_mrope_positions"], runner.mrope_positions
        )
        rows, mask = inputs["mm_embed_inputs"]
        assert mask[:, 0].tolist() == [1, 1, 0]
        assert len(rows) == 1
        torch.testing.assert_close(
            rows[0][:, 0], torch.tensor([22, 33], dtype=runner.dtype)
        )

    def test_scheduled_images_are_encoded_and_cached_by_hash(
        self, make_model_runner, monkeypatch
    ):
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        runner = make_model_runner()
        step = schedule_new("images")
        pixels = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
        elems = MultiModalFieldConfig.batched("image").build_elems(
            "pixel_values", pixels
        )
        step.scheduled_new_reqs[0].mm_features = [
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem({"pixel_values": elem}),
                modality="image",
                identifier=f"image-{i}",
                mm_position=PlaceholderRange(offset=i, length=1),
            )
            for i, elem in enumerate(elems)
        ]
        step.scheduled_encoder_inputs = {"images": [1, 0]}
        runner._update_states(step)
        calls = []

        def embed_multimodal(*, pixel_values):
            calls.append(pixel_values.clone())
            return tuple(pixel_values + 10)

        runner.model = SimpleNamespace(embed_multimodal=embed_multimodal)
        runner._execute_mm_encoder(step)

        assert len(calls) == 1
        torch.testing.assert_close(calls[0], pixels.flip(0))
        for i, pixel_values in enumerate(pixels):
            cached = runner.encoder_cache[f"image-{i}"]
            assert cached.device.type == runner.device.type
            torch.testing.assert_close(cached.cpu(), pixel_values + 10)

    @pytest.mark.parametrize(
        "computed, with_text_holes, shift, values",
        [
            (0, True, 0, [0, 0, 11]),
            (2, True, 0, [11, 0, 22]),
            (3, True, 0, [0, 22, 33]),
            (6, True, 0, [0, 0, 0]),
            (0, False, 0, [0, 0, 11]),
            (3, False, 0, [22, 33, 0]),
            (0, True, 1, [0, 11, 0]),
            (2, True, 1, [0, 22, 33]),
            (3, True, 1, [22, 33, 0]),
            (0, False, 1, [0, 11, 22]),
            (3, False, 1, [33, 0, 0]),
        ],
    )
    def test_chunk_boundaries_preserve_text_holes_and_request_order(
        self, make_model_runner, monkeypatch, computed, with_text_holes, shift, values
    ):
        monkeypatch.setattr(
            mr,
            "get_pp_group",
            lambda: SimpleNamespace(is_last_rank=True, is_first_rank=True),
        )
        runner = make_model_runner()
        step = schedule_new(
            "text",
            "image",
            prompt_token_ids=[[1] * 12, [1] * 12],
            num_computed_tokens=[0, computed],
            num_scheduled_tokens=[3, 3],
        )
        step.scheduled_new_reqs[1].mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="image-hash",
                mm_position=PlaceholderRange(
                    offset=2,
                    length=5 if with_text_holes else 3,
                    is_embed=(
                        torch.tensor([True, False, True, True, False])
                        if with_text_holes
                        else None
                    ),
                ),
            )
        ]
        runner._update_states(step)
        hidden = runner.model_config.get_hidden_size()
        runner.encoder_cache["image-hash"] = (
            torch.tensor([11.0, 22.0, 33.0])
            .unsqueeze(1)
            .expand(-1, hidden)
            .to(runner.device)
        )

        runner.is_prefill = True
        runner.supports_mm_inputs = True
        _, model_kwargs, layout, _ = runner._preprocess(
            step, 2, 2, 6, torch.tensor([2, 5], dtype=torch.int32)
        )
        if shift:
            rows, mask = runner._gather_mm_embeddings(
                step, 6, shift_computed_tokens=shift
            )
            model_kwargs = {"mm_embeds": rows, "mm_mask": mask.view(2, 3, 1)}
        mask = model_kwargs["mm_mask"].reshape(6, 1)
        embeds, _ = runner.input_stager.stage_mm_embeds(
            model_kwargs["mm_embeds"],
            model_kwargs["mm_mask"],
            hidden,
            layout,
        )

        expected = torch.tensor([0, 0, 0] + values, dtype=runner.dtype)
        torch.testing.assert_close(
            embeds.cpu()[:, :3].reshape(6, hidden), expected[:, None].expand(-1, hidden)
        )
        torch.testing.assert_close(mask[:, 0], (expected != 0).to(runner.dtype))

    @pytest.mark.parametrize("offset", [2, 3])
    def test_shifted_gather_requires_cached_embeddings_for_its_whole_window(
        self, make_model_runner, monkeypatch, offset
    ):
        monkeypatch.setattr(
            mr,
            "get_pp_group",
            lambda: SimpleNamespace(is_last_rank=True, is_first_rank=True),
        )
        runner = make_model_runner()
        step = schedule_new(
            "image", prompt_token_ids=[[1] * 8], num_scheduled_tokens=[3]
        )
        step.scheduled_new_reqs[0].mm_features = [
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="missing",
                mm_position=PlaceholderRange(offset=offset, length=1),
            )
        ]
        runner._update_states(step)

        with pytest.raises(AssertionError, match="Encoder cache miss"):
            runner._gather_mm_embeddings(step, 3, shift_computed_tokens=1)


class TestWarmupMultimodalEncoder:
    @pytest.mark.parametrize("limits", [{"image": 1, "video": 0}, {"image": 0}])
    def test_warms_the_models_encoder_graphs(
        self, make_model_runner, monkeypatch, limits
    ):
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True)
        )
        runner = make_model_runner()
        runner.supports_mm_inputs = True
        runner.model_config.multimodal_config = MultiModalConfig(
            limit_per_prompt=limits
        )
        warmup = Mock()
        runner.model = SimpleNamespace(warmup_mm_encoder=warmup)

        runner._warmup_mm_encoder()

        warmup.assert_called_once_with()

    @pytest.mark.parametrize(
        "reason",
        ["text_only_model", "other_pp_rank", "no_image_or_video", "ec_consumer"],
    )
    def test_skips_when_nothing_can_reach_the_encoder(
        self, make_model_runner, monkeypatch, reason
    ):
        monkeypatch.setattr(
            mr,
            "get_pp_group",
            lambda: SimpleNamespace(is_first_rank=reason != "other_pp_rank"),
        )
        runner = make_model_runner()
        runner.supports_mm_inputs = reason != "text_only_model"
        if reason == "ec_consumer":
            monkeypatch.setattr(
                runner.vllm_config,
                "ec_transfer_config",
                ECTransferConfig(
                    ec_connector="RblnECNixlConnector", ec_role="ec_consumer"
                ),
            )
        limit = 0 if reason == "no_image_or_video" else 1
        runner.model_config.multimodal_config = MultiModalConfig(
            limit_per_prompt={"image": limit, "video": limit}
        )
        warmup = Mock()
        runner.model = SimpleNamespace(warmup_mm_encoder=warmup)

        runner._warmup_mm_encoder()

        warmup.assert_not_called()


class TestMRopePositions:
    # A prompt whose T / H / W positions differ per axis, with the negative
    # delta of an image that spans fewer positions than tokens.
    PROMPT = [5, 6, 7, 8]
    TABLE = torch.tensor([[0, 1, 1, 2], [0, 1, 2, 2], [0, 2, 1, 2]])
    DELTA = -1

    def _runner(self, make_model_runner, monkeypatch):
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        runner = make_model_runner()
        runner.model = SimpleNamespace(
            get_mrope_input_positions=lambda ids, features: (
                self.TABLE[:, : len(ids)],
                self.DELTA,
            )
        )
        runner.mrope_positions = torch.zeros(3, runner.max_num_tokens, dtype=torch.long)
        runner._update_states(
            schedule_new("a", prompt_token_ids=[self.PROMPT], num_scheduled_tokens=[3])
        )
        return runner

    def test_a_prompt_chunk_reads_the_requests_table(
        self, make_model_runner, monkeypatch
    ):
        runner = self._runner(make_model_runner, monkeypatch)
        runner._is_prefill_step = True

        runner._prepare_inputs(
            make_scheduler_output(num_scheduled_tokens={"a": 3}),
            np.array([3], dtype=np.int32),
        )

        assert torch.equal(runner.mrope_positions[:, :3], self.TABLE[:, :3])

    def test_a_token_past_the_prompt_takes_its_position_plus_delta(
        self, make_model_runner, monkeypatch
    ):
        runner = self._runner(make_model_runner, monkeypatch)
        num_computed = len(self.PROMPT)
        runner.input_batch.num_computed_tokens_cpu[0] = num_computed
        runner.input_batch.num_tokens_no_spec[0] = num_computed + 1
        runner._is_prefill_step = False

        runner._prepare_inputs(
            make_scheduler_output(num_scheduled_tokens={"a": 1}),
            np.array([1], dtype=np.int32),
        )

        assert runner.mrope_positions[:, 0].tolist() == [num_computed + self.DELTA] * 3

    def test_a_step_across_the_prompt_end_takes_both(
        self, make_model_runner, monkeypatch
    ):
        # A preempted request runs its prompt's tail and its outputs again.
        runner = self._runner(make_model_runner, monkeypatch)
        runner.input_batch.num_computed_tokens_cpu[0] = 2
        runner.input_batch.num_tokens_no_spec[0] = len(self.PROMPT) + 2
        runner._is_prefill_step = True

        runner._prepare_inputs(
            make_scheduler_output(num_scheduled_tokens={"a": 4}),
            np.array([4], dtype=np.int32),
        )

        past_prompt = torch.tensor([4, 5]) + self.DELTA
        expected = torch.cat([self.TABLE[:, 2:], past_prompt.expand(3, -1)], dim=1)
        assert torch.equal(runner.mrope_positions[:, :4], expected)

    def test_a_streaming_update_rebuilds_the_requests_table(
        self, make_model_runner, monkeypatch
    ):
        runner = self._runner(make_model_runner, monkeypatch)
        grown = [*self.PROMPT, 9, 10]
        runner.model.get_mrope_input_positions = lambda ids, features: (
            torch.arange(len(ids)).expand(3, -1),
            len(ids),
        )

        # The same request id again: a streaming session's longer prompt.
        runner._update_states(schedule_new("a", prompt_token_ids=[grown]))

        request = runner.requests["a"]
        assert request.mrope_positions.shape == (3, len(grown))
        assert request.mrope_position_delta == len(grown)


def _decode_ready(
    runner,
    monkeypatch,
    *,
    num_spec_tokens: int,
    num_computed: int = 3,
    fixed_window: bool = True,
) -> None:
    """One request past its prompt in the decode phase, so the spec branch is
    reachable. The phase comes from the scheduler output, so it is set through
    _is_prefill_step rather than derived from input_batch."""
    monkeypatch.setattr(mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    runner._update_states(schedule_new("a"))
    runner.input_batch.num_computed_tokens_cpu[0] = num_computed
    runner.input_batch.num_tokens_no_spec[0] = num_computed
    # Patched rather than configured: a real speculative_config would pull in a
    # drafter, and the only thing the arithmetic reads off it is whether the
    # drafter is model-based, which decides the fixed decode window.
    monkeypatch.setattr(runner, "num_spec_tokens", num_spec_tokens)
    monkeypatch.setattr(
        runner,
        "speculative_config",
        make_speculative_config("mtp" if fixed_window else "ngram"),
    )
    runner._is_prefill_step = False
    assert runner.is_prefill is False


class TestPrepareInputsSpecDecode:
    def test_pads_query_to_full_spec_behind_the_scheduled_tokens(
        self, make_model_runner, monkeypatch
    ):
        # 1 real + 1 draft = 2 logical tokens, but the decode query is fixed at
        # num_spec_tokens + 1 = 3, so one slot is padded. Away from the sequence's
        # end the padding goes behind, leaving the scheduled tokens at the front.
        runner = make_model_runner()
        _decode_ready(runner, monkeypatch, num_spec_tokens=2)

        logits_indices, spec_md, query_lengths, total = runner._prepare_inputs(
            make_scheduler_output(
                num_scheduled_tokens={"a": 2}, spec_decode_tokens={"a": [11]}
            ),
            np.array([2], dtype=np.int32),
        )

        assert query_lengths.tolist() == [3]
        assert total == 3
        # The scheduled tokens land in slots 0 and 1; slot 2 is the back padding.
        assert runner.positions[:3].tolist() == [3, 4, 5]
        # seq_lens follows the logical count (3 + 2), not the padded query
        # length, or attention would read a KV slot this step never wrote.
        assert runner.seq_lens[:1].tolist() == [5]

        assert spec_md is not None
        assert spec_md.num_draft_tokens == [1]
        assert logits_indices.tolist() == spec_md.logits_indices.tolist()

    def test_drafter_runs_the_logical_length(self, make_model_runner, monkeypatch):
        runner = make_model_runner()
        _decode_ready(runner, monkeypatch, num_spec_tokens=2, fixed_window=False)

        logits_indices, spec_md, query_lengths, total = runner._prepare_inputs(
            make_scheduler_output(num_scheduled_tokens={"a": 1}),
            np.array([1], dtype=np.int32),
        )

        assert spec_md is None
        assert query_lengths.tolist() == [1]
        assert total == 1
        assert runner.positions[:1].tolist() == [3]
        assert runner.seq_lens[:1].tolist() == [4]
        assert logits_indices.tolist() == [0]


class TestPrepareInputsReplaysAcceptedDrafts:
    @pytest.mark.parametrize("num_spec_tokens", [2, 3, 5])
    def test_context_end_reports_unsupported_replay_window(
        self, make_model_runner, monkeypatch, num_spec_tokens
    ):
        runner = make_model_runner()
        _decode_ready(
            runner,
            monkeypatch,
            num_spec_tokens=num_spec_tokens,
            num_computed=runner.max_model_len - 2,
        )
        runner.replays_accepted_drafts = True

        with pytest.raises(
            NotImplementedError, match="recurrent-state replay.*max_model_len"
        ) as exc:
            runner._prepare_inputs(
                make_scheduler_output(num_scheduled_tokens={"a": 1}),
                np.array([1], dtype=np.int32),
            )
        assert f"num_speculative_tokens={num_spec_tokens}" in str(exc.value)
        assert f"max_model_len={runner.max_model_len}" in str(exc.value)

    def test_verify_resumes_from_the_previous_steps_state(
        self, make_model_runner, monkeypatch
    ):
        runner = make_model_runner()
        _decode_ready(runner, monkeypatch, num_spec_tokens=2)
        runner.replays_accepted_drafts = True
        verify = make_scheduler_output(
            num_scheduled_tokens={"a": 3}, spec_decode_tokens={"a": [11, 12]}
        )
        runner._prepare_inputs(verify, np.array([3], dtype=np.int32))
        assert runner.state_load_pos[0] == 2

        runner.input_batch.num_computed_tokens_cpu[0] = 5
        runner.input_batch.num_tokens_no_spec[0] = 5
        runner.input_batch.num_accepted_tokens_cpu[0] = 2
        runner._prepare_inputs(verify, np.array([3], dtype=np.int32))
        assert runner.state_load_pos[0] == 5

        attn_metadata, _ = runner._build_attention_metadata(
            num_tokens=3, num_reqs=1, max_query_len=3, num_reqs_padded=2
        )
        assert attn_metadata["layer.0"].num_accepted.view(-1).tolist() == [1, 0]


class TestPrepareInputsFixedWindow:
    # A decode with a model-based drafter always stages num_spec_tokens + 1
    # slots and puts the slack behind the scheduled token, so everything
    # downstream has to follow the token, not the window.
    BLOCK = 1024
    NUM_SPEC = 2

    @pytest.mark.parametrize(
        "num_computed, front_pad",
        [
            # The formula switches on `max_model_len`, not on the block: the
            # window only shifts once it would run past the last KV slot the
            # request will ever own.
            (3, 0),
            (MAX_MODEL_LEN - NUM_SPEC - 1, 0),
            (MAX_MODEL_LEN - NUM_SPEC, 1),
        ],
        ids=["mid_sequence", "last_placement_that_fits", "overshoots_by_one"],
    )
    def test_the_window_is_fixed_and_shifts_only_at_max_model_len(
        self, make_model_runner, monkeypatch, num_computed, front_pad
    ):
        runner = make_model_runner()
        _decode_ready(
            runner,
            monkeypatch,
            num_spec_tokens=self.NUM_SPEC,
            num_computed=num_computed,
        )
        window = self.NUM_SPEC + 1

        logits_indices, _, query_lengths, _ = runner._prepare_inputs(
            make_scheduler_output(num_scheduled_tokens={"a": 1}),
            np.array([1], dtype=np.int32),
        )

        assert query_lengths.tolist() == [window]
        start = num_computed - front_pad
        assert runner.positions[:window].tolist() == list(range(start, start + window))
        assert runner.positions[window - 1] < runner.max_model_len
        assert logits_indices.tolist() == [front_pad]
        assert runner.decode_back_pad_np[0] == self.NUM_SPEC - front_pad
        assert runner.seq_lens[:1].tolist() == [num_computed + 1]

    def test_only_the_request_near_the_end_shifts(self, make_model_runner, monkeypatch):
        """front_pad is per request, so a request at the end of its context must
        not move the rest of the batch."""
        runner = make_model_runner()
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        runner._update_states(schedule_new("a", "b"))
        near_end = MAX_MODEL_LEN - self.NUM_SPEC
        for i, num_computed in enumerate((10, near_end)):
            runner.input_batch.num_computed_tokens_cpu[i] = num_computed
            runner.input_batch.num_tokens_no_spec[i] = num_computed
        monkeypatch.setattr(runner, "num_spec_tokens", self.NUM_SPEC)
        monkeypatch.setattr(
            runner, "speculative_config", make_speculative_config("mtp")
        )
        runner._is_prefill_step = False
        window = self.NUM_SPEC + 1

        _, _, query_lengths, total = runner._prepare_inputs(
            make_scheduler_output(num_scheduled_tokens={"a": 1, "b": 1}),
            np.array([1, 1], dtype=np.int32),
        )

        assert query_lengths.tolist() == [window, window]
        assert runner.positions[:total].tolist() == [10, 11, 12] + list(
            range(near_end - 1, near_end + 2)
        )
        assert runner.decode_back_pad_np[:2].tolist() == [self.NUM_SPEC, 1]

    def test_kept_drafts_sample_before_the_back_padding(
        self, make_model_runner, monkeypatch
    ):
        runner = make_model_runner()
        _decode_ready(
            runner, monkeypatch, num_spec_tokens=self.NUM_SPEC, num_computed=self.BLOCK
        )
        window = self.NUM_SPEC + 1

        logits_indices, spec_md, query_lengths, total = runner._prepare_inputs(
            make_scheduler_output(
                num_scheduled_tokens={"a": 2}, spec_decode_tokens={"a": [11]}
            ),
            np.array([2], dtype=np.int32),
        )

        assert query_lengths.tolist() == [window]
        assert total == window
        positions = runner.positions[:window].tolist()
        assert positions == [self.BLOCK, self.BLOCK + 1, self.BLOCK + 2]
        assert runner.decode_back_pad_np[0] == 1

        assert spec_md is not None
        assert spec_md.num_draft_tokens == [1]
        assert spec_md.logits_indices.tolist() == [0, 1]
        assert logits_indices.tolist() == [0, 1]
        assert runner.seq_lens[:1].tolist() == [self.BLOCK + 2]


class TestBookkeepingSyncSpecDecode:
    def test_parses_accepted_tokens_and_drops_placeholders(
        self, make_model_runner, monkeypatch
    ):
        # The rejection sampler pads rows with -1; only the accepted prefix may
        # be cached, since a surviving -1 would be emitted as a real token id.
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        # This class covers the synchronous bookkeeping path, and vLLM now
        # resolves an unset --async-scheduling to enabled, so pin it -- through
        # EngineArgs, so a rename of the runner attribute cannot silently put
        # this back on the async path.
        runner = make_model_runner(async_scheduling=False)
        runner._update_states(schedule_new("req_0", "req_1"))
        batch = runner.input_batch
        batch.num_tokens_no_spec[:2] = [3, 3]
        runner.discard_request_mask[:2] = False

        sampler_output = SamplerOutput(
            sampled_token_ids=torch.tensor(
                [[101, 102, -1, -1], [201, -1, -1, -1]],
                dtype=torch.int32,
                device=runner.device,
            ),
            logprobs_tensors=None,
        )
        hidden_states = torch.zeros(
            (6, runner.model_config.get_hidden_size()), dtype=runner.dtype
        )

        # The async path added invalid_req_indices to the tail of this tuple.
        _, _, valid_sampled_token_ids, *_ = runner._bookkeeping_sync(
            scheduler_output=make_scheduler_output(
                num_scheduled_tokens={"req_0": 3, "req_1": 3}
            ),
            sampler_output=sampler_output,
            logits=None,
            hidden_states=hidden_states,
            num_scheduled_tokens=6,
        )

        assert valid_sampled_token_ids == [[101, 102], [201]]

        # Accepted tokens are appended from the old cursor and it advances by
        # exactly the accepted count.
        assert batch.token_ids_cpu[0, 3:5].tolist() == [101, 102]
        assert batch.num_tokens_no_spec[0] == 5
        assert batch.token_ids_cpu[1, 3] == 201
        assert batch.num_tokens_no_spec[1] == 4

        assert runner.requests["req_0"].output_token_ids == [101, 102]
        assert runner.requests["req_1"].output_token_ids == [201]

    def test_recounts_the_accepted_tokens_every_step(
        self, make_model_runner, monkeypatch
    ):
        monkeypatch.setattr(
            mr, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True)
        )
        runner = make_model_runner(async_scheduling=False)
        runner.replays_accepted_drafts = True
        runner._update_states(schedule_new("req_0", "req_1"))
        batch = runner.input_batch
        batch.num_tokens_no_spec[:2] = [3, 3]
        runner.discard_request_mask[:2] = False

        def step(sampled_token_ids: list[list[int]]) -> list[int]:
            num_tokens = 2 * len(sampled_token_ids[0])
            runner._bookkeeping_sync(
                scheduler_output=make_scheduler_output(
                    num_scheduled_tokens={"req_0": num_tokens // 2, "req_1": 1}
                ),
                sampler_output=SamplerOutput(
                    sampled_token_ids=torch.tensor(
                        sampled_token_ids, dtype=torch.int32, device=runner.device
                    ),
                    logprobs_tensors=None,
                ),
                logits=None,
                hidden_states=torch.zeros(
                    (num_tokens, runner.model_config.get_hidden_size()),
                    dtype=runner.dtype,
                ),
                num_scheduled_tokens=num_tokens,
            )
            assert [
                runner.num_accepted_tokens_by_req[r] for r in ("req_0", "req_1")
            ] == batch.num_accepted_tokens_cpu[:2].tolist()
            return batch.num_accepted_tokens_cpu[:2].tolist()

        assert step([[101, 102], [201, -1]]) == [2, 1]
        assert step([[103], [202]]) == [1, 1]


@pytest.mark.parametrize(
    ("kv_role", "prefill"), [("kv_producer", True), ("kv_both", False)]
)
def test_a_producer_stages_its_last_prompt_token_as_a_prefill(
    make_model_runner, monkeypatch, kv_role, prefill
):
    # A full prefix hit leaves one prompt token. A producer compiled only the
    # prefill graph, so the step has to reach the model at that graph's width.
    from vllm.config import KVTransferConfig

    monkeypatch.setattr(
        mr,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(mr, "has_kv_transfer_group", lambda: False)
    runner = make_model_runner(
        kv_transfer_config=KVTransferConfig(
            kv_connector="RblnNixlConnector", kv_role=kv_role
        )
    )
    staged = {}

    def model(**kwargs):
        staged.update(kwargs)
        return torch.zeros(1, 1, 8), torch.zeros(1, 8), None

    runner.model_executable = model

    runner.execute_model(
        schedule_new("a", num_computed_tokens=[2], num_scheduled_tokens=[1])
    )

    assert runner.is_prefill is prefill
    assert staged["input_ids"][0, 0].item() == 3
    assert staged["positions"][0, 0].item() == 2
    if prefill:
        assert staged["input_ids"].shape == (1, runner.prefill_chunk_sizes[0])
        assert staged["token_indices"].tolist() == [0]
    else:
        assert staged["input_ids"].shape[1] == 1
