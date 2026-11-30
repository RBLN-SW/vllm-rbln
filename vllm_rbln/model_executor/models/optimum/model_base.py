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
import json
import math
import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import rebel
import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.config import VllmConfig
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
)
from vllm.model_executor.models.interfaces_base import VllmModelForTextGeneration
from vllm.v1.sample.metadata import SamplingMetadata

import optimum.rbln
from optimum.rbln import RBLNAutoConfig
from optimum.rbln.configuration_utils import RBLNModelConfig
from optimum.rbln.transformers.models.decoderonly import (
    decoderonly_runtime_utils as runtime_utils,
)
from optimum.rbln.transformers.models.decoderonly.configuration_decoderonly import (
    RBLNDecoderOnlyModelConfig,
)
from vllm_rbln.config import OptimumRBLNConfig
from vllm_rbln.logger import init_logger
from vllm_rbln.utils.optimum.block_size import get_attn_block_size
from vllm_rbln.utils.optimum.bucket import select_bucket_size
from vllm_rbln.utils.optimum.configuration.rbln_config import (
    LANGUAGE_MODEL_SUBMODULES,
    has_packed_kv_cache,
)
from vllm_rbln.utils.optimum.registry import get_rbln_model_info

from .base import ModelInputForRBLN

logger = init_logger(__name__)


class KVCacheCopyError(RuntimeError):
    """Raised when copying prefix-cached KV blocks fails (e.g. device OOM).

    The copy is a pure optimization: the caller can always recover by
    running a full prefill without the cached-prefix trim, so this error
    must be caught at the copy call site instead of killing the engine.
    """


class KVCacheBlockAdapter:
    """
     KV cache block allocation behavior (v1 vs v0).
    +-------------------+---------------------+------------------+
    | Condition         | v1                  | v0               |
    +-------------------+---------------------+------------------+
    | is_full_block     | n() + 1             | n()              |
    | not is_full_block | n()                 | max(0, n() - 1)  |
    +-------------------+---------------------+------------------+
    n = estimated_num_blocks()

    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        estimated_kvcache_num_blocks: int,
    ):
        self.vllm_config = vllm_config
        self.estimated_kvcache_num_blocks = estimated_kvcache_num_blocks

    @staticmethod
    def _env_int(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None or raw.strip() == "":
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    def _estimated_num_blocks(self) -> int:
        """Override estimated blocks if num_gpu_blocks_override is set."""
        additional_config: OptimumRBLNConfig = self.vllm_config.additional_config
        if additional_config.num_blocks_override is not None:
            return additional_config.num_blocks_override
        return int(self.estimated_kvcache_num_blocks)

    def is_full_block_available(self) -> bool:
        """True if we can allocate a full batch worth of blocks."""
        estimated = self._estimated_num_blocks()
        block_size = get_attn_block_size(self.vllm_config)

        max_model_len = self.vllm_config.model_config.max_model_len
        max_num_seqs = self.vllm_config.scheduler_config.max_num_seqs

        blocks_per_seq = math.ceil(max_model_len / block_size)
        ideal_total = max_num_seqs * blocks_per_seq
        return estimated >= ideal_total

    def get_available_num_blocks(self) -> int:
        if self.vllm_config.cache_config.enable_prefix_caching:
            ob_size = get_attn_block_size(self.vllm_config)
            ib_size = self.vllm_config.cache_config.block_size
            blk_ratio = ob_size // ib_size
        else:
            blk_ratio = 1
        if self.is_full_block_available():
            new_estimated = self._estimated_num_blocks() * blk_ratio
            return new_estimated + 1

        new_estimated = (self._estimated_num_blocks() - 1) * blk_ratio + 1
        return new_estimated


class _ProducerOptimumModelProxy:
    """Lightweight proxy replacing the full optimum model for EC producers.

    Only the visual encoder submodule is loaded; LLM compiled models
    (.rbln files for prefill/decode) are never touched.
    """

    def __init__(self, visual: Any, rbln_config: Any) -> None:
        self.visual = visual
        self.rbln_config = rbln_config

    def get_kvcache_num_blocks(self) -> int:
        return getattr(self.rbln_config, "kvcache_num_blocks", 1)

    def get_attn_impl(self) -> None:
        return None


def _get_ec_submodules(config_cls: type[RBLNModelConfig]) -> tuple[str, str | None]:
    """Return the vision submodule and the text submodule, if the decoder is nested."""
    submodules = config_cls.submodules
    text_submodules = [name for name in submodules if name in LANGUAGE_MODEL_SUBMODULES]
    vision_submodules = [
        name for name in submodules if name not in LANGUAGE_MODEL_SUBMODULES
    ]
    expected_text_submodules = (
        0 if issubclass(config_cls, RBLNDecoderOnlyModelConfig) else 1
    )
    if len(vision_submodules) != 1 or len(text_submodules) != expected_text_submodules:
        raise ValueError(
            f"Unsupported encoder disaggregation layout for "
            f"{config_cls.__name__}: {submodules}."
        )
    return vision_submodules[0], text_submodules[0] if text_submodules else None


class RBLNOptimumModelBase(nn.Module):
    supports_visual_disaggregation = False
    model: Any
    rbln_model_config: Any
    attn_impl: str | None
    kv_block_adapter: "KVCacheBlockAdapter | None"

    def __init__(
        self,
        vllm_config: VllmConfig,
    ) -> None:
        super().__init__()
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.scheduler_config = vllm_config.scheduler_config
        self.cache_config = vllm_config.cache_config
        self.init_model()
        self.batch_size = self.scheduler_config.max_num_seqs
        if self._is_ec_producer_only():
            # Producer has no LLM; KV cache is not meaningful. Worker's
            # determine_available_memory() short-circuits when adapter is None.
            self.kv_block_adapter = None
        else:
            self.kv_block_adapter = KVCacheBlockAdapter(
                vllm_config, self._resolve_kvcache_num_blocks()
            )

    def _resolve_kvcache_num_blocks(self) -> int:
        """Prefer model-provided KV-cache block count;
        else fall back to config."""
        value: Any | None = None

        getter = getattr(self.model, "get_kvcache_num_blocks", None)
        if callable(getter):
            value = getter()
        elif hasattr(self.model.rbln_config, "kvcache_num_blocks"):
            value = self.model.rbln_config.kvcache_num_blocks
        else:
            value = self.scheduler_config.max_num_seqs  # fallback
        try:
            return int(value)
        except (TypeError, ValueError):
            return int(self.scheduler_config.max_num_seqs)

    def init_model(self) -> None:
        additional_config: OptimumRBLNConfig = self.vllm_config.additional_config
        artifact_path = additional_config.artifact_path
        optimum_overrides = additional_config.optimum_overrides

        producer_only = self._is_ec_producer_only()
        consumer_only = self._is_ec_consumer_only()
        disaggregated = producer_only or consumer_only
        if disaggregated:
            if not self.supports_visual_disaggregation:
                raise ValueError(
                    f"Encoder disaggregation is not supported for "
                    f"{type(self).__name__}."
                )
            if not additional_config.precompiled:
                raise ValueError(
                    "Encoder disaggregation requires a pre-compiled model."
                )

        if additional_config.precompiled:
            assert artifact_path is not None
            _, model_cls_name = get_rbln_model_info(self.model_config.hf_config)
            model_cls = getattr(optimum.rbln, model_cls_name)
            vision_submodule = None
            text_submodule = None
            if disaggregated:
                vision_submodule, text_submodule = _get_ec_submodules(
                    model_cls.get_rbln_config_class()
                )

            if producer_only and text_submodule is None:
                assert vision_submodule is not None
                visual_path = Path(artifact_path) / vision_submodule
                visual_config = RBLNAutoConfig.from_pretrained(visual_path)
                # Match optimum-rbln's submodule loader for vision-only HF configs.
                visual = visual_config.rbln_model_cls.from_pretrained(
                    artifact_path,
                    export=False,
                    subfolder=vision_submodule,
                    config=PretrainedConfig.from_json_file(visual_path / "config.json"),
                    rbln_config=optimum_overrides.get(vision_submodule, {}),
                )
                model = _ProducerOptimumModelProxy(visual, visual.rbln_config)
            else:
                if disaggregated:
                    disabled_submodule = (
                        text_submodule if producer_only else vision_submodule
                    )
                    assert disabled_submodule is not None
                    optimum_overrides = {
                        **optimum_overrides,
                        disabled_submodule: {
                            **optimum_overrides.get(disabled_submodule, {}),
                            "create_runtimes": False,
                        },
                    }
                    if consumer_only and text_submodule is not None:
                        # Override the parent setting inherited by submodules.
                        optimum_overrides["create_runtimes"] = False
                        optimum_overrides[text_submodule] = {
                            **optimum_overrides.get(text_submodule, {}),
                            "create_runtimes": True,
                        }
                model = model_cls.from_pretrained(
                    artifact_path,
                    rbln_config=optimum_overrides,
                )
        else:
            # cache miss: compile the model and save it to the cache for reuse.
            compile_config = additional_config.compile_config
            assert compile_config is not None, (
                "compile config must be resolved before loading"
            )
            hf_config = deepcopy(compile_config.hf_config)
            _, model_cls_name = get_rbln_model_info(hf_config)
            model_cls = getattr(optimum.rbln, compile_config.model_cls)
            logger.info(
                "Compiling %s via optimum-rbln (%s) with rbln_config:\n%s",
                compile_config.model,
                compile_config.model_cls,
                json.dumps(compile_config.rbln_config, indent=2, default=str),
            )
            # Transformers configs preserve model-specific state. External config
            # classes may be incompatible with optimum-rbln, so pass layer kwargs.
            # FIXME(optimum-rbln): RBLNGptOssForCausalLM.get_pytorch_model
            # currently discards these config kwargs.
            load_kwargs: dict[str, Any]
            if type(hf_config).__module__.startswith("transformers."):
                load_kwargs = {"config": hf_config}
            else:
                text_config = hf_config.get_text_config()
                layer_override = {"num_hidden_layers": text_config.num_hidden_layers}
                if hasattr(text_config, "layer_types"):
                    layer_override["layer_types"] = text_config.layer_types
                load_kwargs = (
                    layer_override
                    if text_config is hf_config
                    else {"text_config": layer_override}
                )
            weights_identity = compile_config.weights_identity
            if weights_identity is not None and weights_identity.source == "hub":
                commit = weights_identity.value
                load_kwargs.update(revision=commit, token=self.model_config.hf_token)
                if "config" in load_kwargs:
                    # Transformers can resolve weights using the config's commit.
                    hf_config._commit_hash = commit
            model = model_cls.from_pretrained(
                compile_config.model,
                rbln_config=deepcopy(compile_config.rbln_config),
                dtype=compile_config.dtype,
                **load_kwargs,
            )
            model.save_pretrained(artifact_path)  # type: ignore[attr-defined]

        self.supports_transcription_only = (
            model_cls_name == "RBLNOptimumWhisperForConditionalGeneration"
        )

        self.model = model
        self.rbln_model_config = model.rbln_config
        self.attn_impl = (
            model.get_attn_impl()  # type: ignore[func-returns-value]
            if hasattr(model, "get_attn_impl")
            else None
        )

    # ------------------------------------------------------------------
    # EC disaggregation helpers
    # ------------------------------------------------------------------

    def _is_ec_producer_only(self) -> bool:
        ec = getattr(self.vllm_config, "ec_transfer_config", None)
        return ec is not None and ec.is_ec_producer and not ec.is_ec_consumer

    def _is_ec_consumer_only(self) -> bool:
        ec = getattr(self.vllm_config, "ec_transfer_config", None)
        return ec is not None and ec.is_ec_consumer and not ec.is_ec_producer

    @property
    def dtype(self) -> torch.dtype:
        assert self.model.rbln_config.dtype is not None
        return self.model.rbln_config.dtype


class RBLNOptimumPrefixCacheMixin:
    model: Any
    kv_block_adapter: KVCacheBlockAdapter | None

    def get_prefill_decoder(self) -> runtime_utils.RBLNRuntimeModel:
        return self.model.prefill_decoder

    def copy_cached_kv_blocks(
        self,
        cached_block_tables: list[int],
        cached_lengths: list[int],
        block_tables: torch.Tensor,
    ) -> None:
        """Copy prefix-cached KV blocks into this request's destination blocks.

        The model runner calls this before the prefill forward so the copy
        stays an orchestration concern and the model forward remains a pure
        forward pass.

        Args:
            cached_block_tables: Source block IDs to copy from.
            cached_lengths: Cached length for each source block.
            block_tables: Destination block IDs of the request.

        Raises:
            KVCacheCopyError: A block copy failed (e.g. device OOM, or a
                rebel-compiler without the packed KV cache API). The
                destination blocks may be partially written; the caller must
                fall back to a full prefill, which overwrites them all.
        """
        if not cached_block_tables:
            return

        if len(cached_block_tables) != len(cached_lengths):
            raise ValueError(
                "Mismatch between cached_block_tables length "
                f"({len(cached_block_tables)}) and cached_lengths length "
                f"({len(cached_lengths)})"
            )

        runtime = self.get_prefill_decoder().runtime
        packed_kv_cache = has_packed_kv_cache(self.model.rbln_config)
        # Convert to list once for efficiency
        dst_blocks = block_tables.tolist()

        for block_idx, (src_block, dst_block) in enumerate(
            zip(cached_block_tables, dst_blocks)
        ):
            try:
                # A split cache leaves packing out, so that a rebel-compiler
                # from before the packed KV cache still copies it.
                packing = (
                    {"packing": rebel.KVCachePacking.PACKED} if packed_kv_cache else {}
                )
                runtime._copy_kv_cache(
                    src_block, dst_block, cached_lengths[block_idx], **packing
                )
                logger.debug(
                    "Successfully copied KV cache from block %d to block %d",
                    src_block,
                    dst_block,
                )
            except Exception as e:
                raise KVCacheCopyError(
                    f"Failed to copy KV cache from block {src_block} to block "
                    f"{dst_block} at index {block_idx}: {e}"
                ) from e


class RBLNOptimumDecoderMixin(RBLNOptimumPrefixCacheMixin, VllmModelForTextGeneration):
    attn_impl: str | None

    def setup_decoder_mixin(
        self,
        attn_impl: str | None,
        vocab_size: int,
        use_multiple_decoder: bool,
        default_batch_size: int,
        decoder_batch_sizes: list[int],
    ):
        self.attn_impl = attn_impl
        self.use_multiple_decoder = use_multiple_decoder
        # FIXME: self.batch_size != self.decoder_batch_size ?
        self.decoder_batch_size = default_batch_size
        if self.use_multiple_decoder:
            self.decoder_batch_sizes = tuple(reversed(decoder_batch_sizes))

        self.logits_processor = LogitsProcessor(vocab_size, logits_as_input=True)

    def decode_layout(
        self, cache_slot_ids: torch.Tensor, block_tables: torch.Tensor
    ) -> tuple[int, slice | torch.Tensor]:
        """Padded decode batch size and the row of each running request in it.

        By default the requests sit in running order at rows [0, num_reqs) of
        the smallest decoder bucket that fits. A model whose graph keeps
        per-row on-device state overrides this to pin each request to its row
        of the decoder's full batch.
        """
        num_reqs = cache_slot_ids.shape[0]
        padded_batch_size = (
            select_bucket_size(num_reqs, self.decoder_batch_sizes)
            if self.use_multiple_decoder
            else self.decoder_batch_size
        )
        return padded_batch_size, slice(0, num_reqs)

    # It is required for decoder models in openai api server
    def compute_logits(
        self, hidden_states: torch.Tensor, sampling_metadata: SamplingMetadata
    ) -> torch.Tensor:
        return self.logits_processor(None, hidden_states, sampling_metadata)


class RBLNOptimumMultimodalMixin(SupportsMultiModal):
    """
    Shared multimodal interface for optimum models.
    """

    def get_prefill_decoder(self) -> runtime_utils.RBLNRuntimeModel:
        return self.model.language_model.prefill_decoder

    def build_prefill_forward_inputs(
        self, model_input: ModelInputForRBLN
    ) -> ModelInputForRBLN:
        """Scatter the runner's gathered `mm_embeds` over the text embeddings.
        Subclasses add their graph extras (MRoPE positions, deepstack)."""
        inputs_embeds = self.embed_input_ids(
            model_input.input_tokens,
            model_input.mm_embeds,
            is_multimodal=model_input.is_mm_embed,
        )
        return replace(model_input, inputs_embeds=inputs_embeds)

    def build_decode_forward_inputs(
        self, model_input: ModelInputForRBLN
    ) -> ModelInputForRBLN:
        """Decode counterpart: the base graphs take the token ids as they are,
        MRoPE models add `position_embed`."""
        return model_input

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        # One 2D tensor per multimodal item, in the order the items appear in
        # the kwargs (upstream's SupportsMultiModal contract); the runner caches
        # each item's tensor by mm_hash. Models that also take video (Qwen-VL)
        # override this.
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None:
            return []

        return self._process_image_input(image_input)

    def _process_image_input(self, image_input: object) -> list[torch.Tensor]:
        # Encode a validated image input into per-image token embeddings.
        raise NotImplementedError(
            "`_process_image_input` must be implemented for each model."
        )

    def _image_token_id(self) -> int:
        # Token id of the multimodal placeholder. Default reads the HF config's
        # `image_token_index`; subclasses whose config names it differently
        # (e.g. `image_token_id`) override this.
        return self.model.config.image_token_index

    def _embed_text_tokens(
        self, input_ids: torch.Tensor, is_multimodal: torch.Tensor
    ) -> torch.Tensor:
        # Text-token embedding lookup. Default assumes the placeholder is
        # in-vocab, so a plain lookup suffices. Models whose placeholder is OOV
        # override this to PAD-mask the placeholder positions first.
        return self.model.get_input_embeddings()(input_ids)

    def _assert_mm_tokens_match(
        self, num_placeholders: int, num_embed_tokens: int
    ) -> None:
        """
        Guard that the multimodal placeholder count equals the embed-token count.
        """
        if num_placeholders != num_embed_tokens:
            raise ValueError(
                "Multimodal placeholder/embedding count mismatch: "
                f"{num_placeholders} placeholder positions but {num_embed_tokens} "
                "embed tokens. A prefix-cache boundary likely split a multimodal "
                "item; the cached prefix must not fall inside its placeholder range."
            )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Mirrors optimum-rbln's _preprocess_prefill: embed the text tokens,
        # then scatter the per-item multimodal embeddings over the placeholder
        # positions.
        if is_multimodal is None:
            is_multimodal = input_ids == self._image_token_id()

        inputs_embeds = self._embed_text_tokens(input_ids, is_multimodal)

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        # Flatten per-item embeddings into (num_mm_tokens, hidden_size).
        mm_embeds = torch.cat(list(multimodal_embeddings)).to(inputs_embeds.dtype)
        self._assert_mm_tokens_match(int(is_multimodal.sum()), mm_embeds.shape[0])
        scatter_mask = is_multimodal.unsqueeze(-1).expand_as(inputs_embeds)
        return inputs_embeds.masked_scatter(scatter_mask, mm_embeds)
