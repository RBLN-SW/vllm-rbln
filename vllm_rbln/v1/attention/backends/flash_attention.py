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

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import torch
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    CommonAttentionMetadata,
)
from vllm.v1.kv_cache_interface import AttentionSpec, SlidingWindowSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu_input_batch import InputBatch

import vllm_rbln.utils as rbln_utils
from vllm_rbln.config import RBLNConfig, get_rbln_config
from vllm_rbln.logger import init_logger
from vllm_rbln.v1.attention.kv_cache_bindings import (
    KVCacheViewInfo,
    attention_block_axis,
)
from vllm_rbln.v1.kv_cache import (
    RBLNSingleBlockSlidingWindowSpec,
    RBLNSlidingWindowSpec,
)

from ..ops.attention_naive import (
    attention_naive_decode,
    attention_naive_prefill,
)
from ..ops.causal_attention_naive import (
    causal_attention_naive_decode,
    causal_attention_naive_prefill,
)
from ..ops.flash_attention_naive import (
    flash_attention_naive_decode,
    flash_attention_naive_prefill,
)
from ..ops.flash_causal_attention_naive import (
    flash_causal_attention_naive_decode,
    flash_causal_attention_naive_prefill,
)
from ..ops.sliding_window_attention import (
    sliding_window_attention_naive_decode,
    sliding_window_attention_naive_prefill,
    sliding_window_attention_v1,
)

logger = init_logger(__name__)


def _fp8_cache_dtype(kv_cache_dtype: str) -> torch.dtype | None:
    """Real element dtype the uint8 fp8 KV-cache container holds, or None on
    the non-fp8 "auto" path (the cache tensor's own dtype is real). Upstream's
    kv_cache_dtype_str_to_dtype gives the uint8 byte-container dtype instead,
    so it cannot be used here. "fp8" is an alias of e4m3 upstream."""
    return {
        "fp8": torch.float8_e4m3fn,
        "fp8_e4m3": torch.float8_e4m3fn,
        "fp8_e5m2": torch.float8_e5m2,
    }.get(kv_cache_dtype)


@register_backend(AttentionBackendEnum.FLASH_ATTN)
class RBLNFlashAttentionBackend(AttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_name() -> str:
        return "FLASH_ATTN"

    @staticmethod
    def get_impl_cls() -> type["RBLNFlashAttentionImpl"]:
        return RBLNFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["RBLNFlashAttentionMetadataBuilder"]:
        return RBLNFlashAttentionMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
        *,
        head_inner: bool = False,
    ) -> tuple[int, ...]:
        """kv cache shape
        # B - num_blocks == num_partitions
        # S - block_size == partition_size
        # H - num_kv_heads
        # G - num_heads / num_kv_heads = 32/8 = 4
        # D - head_size
        # L - q_len
        list of kv cache = [num_layer]
        kv_cache_shape= [B, kv=2, H, 1, S, D], or [kv=2, B, H, 1, S, D] where
            the kernels reading it are rbln_triton_ops
        query_shape   = [1, H, G, L, D]
        """
        shape = [2, num_kv_heads, 1, block_size, head_size]
        axis = attention_block_axis(get_rbln_config().use_custom_kernel)
        if head_inner:
            assert axis == 0, "head-inner cache requires blocks-first attention"
            return (num_blocks, 2, block_size, num_kv_heads, head_size)
        shape.insert(axis, num_blocks)
        return tuple(shape)

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # Layer-compact only: the runner allocates one layer at a time, sized by
        # `layer_stride`. That is a layer's whole cache only while the layer
        # dimension is outermost; a block-outermost layout scatters a layer
        # across every block and the stride stops meaning one layer.
        return (
            KVCacheLayout.LBNHC,
            KVCacheLayout.LBHNC,
            KVCacheLayout.LHBNC,
        )

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [32, 64, 80, 96, 128, 160, 192, 224, 256, 512]


@dataclass
class RBLNFlashAttentionMetadata:
    seq_lens: torch.Tensor
    block_tables: torch.Tensor

    # For RBLN Attention
    is_prefill: bool
    attn_masks: torch.Tensor | None = None
    mm_prefix_row_ends: torch.Tensor | None = None
    kv_caches: list[torch.Tensor] | None = None
    kv_cache_view_infos: list[KVCacheViewInfo] | None = None
    kv_cache_positions: dict[str, int] = field(default_factory=dict, kw_only=True)

    swa_appends: bool = False
    cache_seq_lens: torch.Tensor | None = None
    cache_offsets: torch.Tensor | None = None
    local_block_tables: torch.Tensor | None = None
    # TODO(RBLN): fold into `attn_masks`. A builder serves one KV cache group,
    # so sliding layers never read `attn_masks`; a sliding group then has to
    # skip the non-causal full-width mask it builds today.
    swa_attn_masks: torch.Tensor | None = None
    # One block per request (RBLNSingleBlockSlidingWindowSpec): the group's
    # `block_tables` is that one column, and a prefill stages its chunk's
    # valid token count, [1, 1], as the kernel's query_lens.
    swa_single_block: bool = False
    swa_query_lens: torch.Tensor | None = None

    use_custom_kernel: bool = False
    is_prompt_sorted: bool = False
    num_accepted: torch.Tensor | None = None

    def __post_init__(self):
        # FIXME(RBLN): to_dynamic_index does not accept int64 inputs.Thus in the
        # --no-rbln-use-custom-kernel path, rebel-compiler automatically converts
        # integer tensor inputs to a supported dtype.
        # However, this preprocessing is somewhat missing in the triton-rbln kernel
        # path(--rbln-use-custom-kernel), so we explicitly cast the input to a
        # supported dtype here. This can be removed when the triton-rbln kernel path
        # performs the same dtype conversion.

        if not self.use_custom_kernel:
            return

        self.seq_lens = self.seq_lens.to(torch.int32)
        self.cache_seq_lens = (
            self.cache_seq_lens.to(torch.int32)
            if self.cache_seq_lens is not None
            else None
        )
        self.cache_offsets = (
            self.cache_offsets.to(torch.int32)
            if self.cache_offsets is not None
            else None
        )


class RBLNFlashAttentionMetadataBuilder(
    AttentionMetadataBuilder[RBLNFlashAttentionMetadata]
):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.scheduler_config = vllm_config.scheduler_config
        rbln_config: RBLNConfig = vllm_config.additional_config
        self.use_custom_kernel = rbln_config.use_custom_kernel

        self.block_size = kv_cache_spec.block_size
        self.chunked_prefill_size = rbln_config.max_prefill_chunk_size
        # Causality is per model, not per process: each model builds its
        # attention under its own config, and upstream sets `use_non_causal` on
        # the draft config only, so a non-causal drafter and a causal target
        # coexist in one process.
        self.is_causal = not vllm_config.attention_config.use_non_causal

        self.swa_appends = isinstance(
            kv_cache_spec, SlidingWindowSpec
        ) and not isinstance(kv_cache_spec, RBLNSlidingWindowSpec)
        self.swa_single_block = isinstance(
            kv_cache_spec, RBLNSingleBlockSlidingWindowSpec
        )
        if self.swa_appends and self.use_custom_kernel:
            raise NotImplementedError(
                "Sliding window attention on REBEL CR13 is not supported with "
                "--rbln-use-custom-kernel: rbln_triton_ops has no "
                "sliding_window_attention_v1 kernel."
            )
        if self.model_config.is_mm_prefix_lm and isinstance(
            kv_cache_spec, RBLNSlidingWindowSpec
        ):
            raise NotImplementedError(
                "Multimodal ranges of an mm prefix LM attend both ways on sliding "
                "layers, which needs the masked sliding_window_attention_v1 of "
                "REBEL CR13; this device's sliding-window kernel is causal only. "
                "Serve it with every --limit-mm-per-prompt modality 0 and without "
                "--enable-mm-embeds."
            )

        self._staged: dict[tuple, torch.Tensor] = {}

    def _stage(
        self,
        t: torch.Tensor | None,
        slot: str,
        shared: dict[tuple, torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Copy a host tensor into this builder's persistent device buffer.

        `slot` must be unique per logical tensor: cache_seq_lens and
        cache_offsets share both shape and dtype, so keying on those alone
        would silently make them share one buffer.

        The returned tensor is overwritten by the next stage() call, so the
        caller must run the forward pass before staging again. `shared` takes
        the buffer instead of this builder, for a slot whose value does not
        depend on the KV cache group: every group stages the same value into it.
        """
        if t is None:
            return None
        key = (slot, t.shape, t.dtype)
        staged = self._staged if shared is None else shared
        if (buf := staged.get(key)) is None:
            buf = torch.empty(t.shape, dtype=t.dtype, device=self.device)
            staged[key] = buf
        buf.copy_(t)
        return buf

    def stage(
        self,
        metadata: RBLNFlashAttentionMetadata,
        group_shared: dict[tuple, torch.Tensor] | None = None,
    ) -> None:
        """`group_shared` is one staging dict the caller hands every KV cache
        group of a step, so the slots that do not depend on the group reach the
        graph as one input each."""
        metadata.seq_lens = self._stage(metadata.seq_lens, "seq_idx", group_shared)
        metadata.block_tables = self._stage(metadata.block_tables, "block_tables")
        metadata.attn_masks = self._stage(metadata.attn_masks, "attn_masks")
        metadata.mm_prefix_row_ends = self._stage(
            metadata.mm_prefix_row_ends, "mm_prefix_row_ends", group_shared
        )
        metadata.cache_seq_lens = self._stage(metadata.cache_seq_lens, "cache_seq_lens")
        metadata.cache_offsets = self._stage(metadata.cache_offsets, "cache_offsets")
        metadata.local_block_tables = self._stage(
            metadata.local_block_tables, "local_block_tables"
        )
        metadata.swa_attn_masks = self._stage(metadata.swa_attn_masks, "swa_attn_masks")
        metadata.swa_query_lens = self._stage(metadata.swa_query_lens, "swa_query_lens")
        metadata.num_accepted = self._stage(
            metadata.num_accepted, "num_accepted", group_shared
        )

    def reorder_batch(
        self, input_batch: "InputBatch", scheduler_output: "SchedulerOutput"
    ) -> bool:
        return False

    def build(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        positions: torch.Tensor,
        batch_pad: int,
        is_prefill: bool,
        skip_attn_masks: bool = False,
        back_pad: torch.Tensor | None = None,
        is_prompt_sorted: bool = False,
        num_accepted: torch.Tensor | None = None,
        state_load_pos: torch.Tensor | None = None,
        mm_prefix_row_ends: torch.Tensor | None = None,
        group_shared: dict[tuple, torch.Tensor] | None = None,
        defer_staging: bool = False,
    ) -> RBLNFlashAttentionMetadata:
        """`mm_prefix_row_ends`, on a prefill of an mm prefix LM, holds for each
        padded row of the step the last step-local row it may read: itself, or
        its range's last position for an mm row. None on any other step."""
        num_reqs = common_attn_metadata.num_reqs
        # The runner can defer staging until its token feedback is ready.
        query_start_loc_cpu = common_attn_metadata.query_start_loc
        seq_lens_cpu = common_attn_metadata.seq_lens
        block_tables_tensor = common_attn_metadata.block_table_tensor

        query_seq_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
        num_computed_tokens = seq_lens_cpu - query_seq_lens_cpu
        seq_idx = positions[query_start_loc_cpu[:num_reqs]].view(-1, 1)
        max_seq_len = self.model_config.max_model_len

        # Masks are host-built at `max_model_len` width and staged every step,
        # so a caller that replaces them opts out with `skip_attn_masks`.
        attn_masks = None
        if is_prefill:
            # NOTE(RBLN): block_tables_tensor for prefill must be a 1D tensor.
            block_tables_tensor = block_tables_tensor[0]
            # NOTE(RBLN): entries beyond num_blocks_per_row must stay 0 -- the
            # padded prefill's multi-block store can address block start_blk+1.
            # See docs/sub_block_prefix_caching.md.
            if not self.is_causal and not skip_attn_masks:
                prefill_chunk_size = self.chunked_prefill_size
                chunked_attention_mask = torch.zeros(
                    1,
                    1,
                    1,
                    prefill_chunk_size,
                    max_seq_len,
                    dtype=torch.float32,
                )
                causal_mask = 1 - torch.triu(
                    torch.ones(1, 1, prefill_chunk_size, prefill_chunk_size),
                    diagonal=1,
                )
                step = seq_idx[0]
                if step >= prefill_chunk_size:
                    chunked_attention_mask[:, :, :, :, :step] = 1
                chunked_attention_mask[:, :, :, :, step : step + prefill_chunk_size] = (
                    causal_mask
                )
                attn_masks = chunked_attention_mask
        else:
            seq_idx = rbln_utils.pad(seq_idx, 0, batch_pad)
            block_tables_tensor = rbln_utils.pad(block_tables_tensor, 0, batch_pad)
            if not self.is_causal and not skip_attn_masks:
                decode_attention_mask = torch.zeros(
                    batch_pad,
                    1,
                    1,
                    1,
                    max_seq_len,
                    dtype=torch.float32,
                )
                for batch_index, batch_step in enumerate(seq_lens_cpu):
                    decode_attention_mask[batch_index, :, :, :, : batch_step + 1] = 1
                attn_masks = decode_attention_mask

        swa_query_lens = None
        if self.swa_single_block:
            # The request's ring block is the table's first column: [1, 1] on a
            # prefill, [B, 1] on a decode. `seq_lens` stays the absolute start
            # position. A decode's pad rows keep block 0 (vLLM's null block) at
            # position 0, which the kernel reads as a live ring; a pad of -L
            # would mask them out.
            block_tables_tensor = block_tables_tensor.reshape(
                -1, block_tables_tensor.shape[-1]
            )[:, :1].contiguous()
            if is_prefill:
                # The ring stores the chunk's valid tokens only: a padded tail
                # would overwrite keys the next chunk still reads.
                swa_query_lens = query_seq_lens_cpu[:1].reshape(1, 1).to(torch.int32)

        cache_seq_lens = None
        cache_offsets = None
        local_block_tables = None
        swa_attn_masks = None
        # RBLNSlidingWindowSpec is the shift kernel's cache layout, so its
        # absence is the append path, which needs none of these.
        if isinstance(self.kv_cache_spec, RBLNSlidingWindowSpec):
            sliding_window = self.kv_cache_spec.sliding_window
            num_computed_tokens = num_computed_tokens[:num_reqs].view(-1, 1)
            if back_pad is not None:
                num_computed_tokens = num_computed_tokens + back_pad[:num_reqs].view(
                    -1, 1
                )
            seq_lens = seq_lens_cpu[:num_reqs].view(-1, 1)
            query_lens = seq_lens - num_computed_tokens
            cache_seq_lens = torch.clamp(num_computed_tokens, max=sliding_window)
            cache_offsets = cache_seq_lens + query_lens
            if not is_prefill:
                cache_seq_lens = rbln_utils.pad(cache_seq_lens, 0, batch_pad)
                cache_offsets = rbln_utils.pad(cache_offsets, 0, batch_pad)
                # Generate sliding window attention mask for decode
                # mask[b, s] = 1.0 if s <= cache_seq_lens[b] else 0.0
                positions = torch.arange(sliding_window)[None, :]
                swa_attn_masks = torch.where(positions - cache_seq_lens > 0, 0.0, 1.0)[
                    :, None, None, :
                ]

            local_block_tables = block_tables_tensor[..., :1]

        attn_metadata = RBLNFlashAttentionMetadata(
            seq_lens=seq_idx,
            block_tables=block_tables_tensor,
            is_prefill=is_prefill,
            attn_masks=attn_masks,
            mm_prefix_row_ends=mm_prefix_row_ends,
            swa_appends=self.swa_appends,
            cache_seq_lens=cache_seq_lens,
            cache_offsets=cache_offsets,
            local_block_tables=local_block_tables,
            swa_attn_masks=swa_attn_masks,
            swa_single_block=self.swa_single_block,
            swa_query_lens=swa_query_lens,
            use_custom_kernel=self.use_custom_kernel,
            is_prompt_sorted=is_prompt_sorted,
            num_accepted=(
                None
                if num_accepted is None
                else rbln_utils.pad(num_accepted.view(-1, 1), 0, batch_pad)
            ),
        )

        if not defer_staging:
            self.stage(attn_metadata, group_shared)
        return attn_metadata

    def use_cascade_attention(self, *args, **kwargs) -> bool:
        return False


class RBLNFlashAttentionImpl(AttentionImpl[RBLNFlashAttentionMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        vllm_config = get_current_vllm_config()
        rbln_config: RBLNConfig = vllm_config.additional_config
        self.use_custom_kernel = rbln_config.use_custom_kernel
        self.device = vllm_config.device_config.device
        self.block_size = vllm_config.cache_config.block_size
        self.max_model_len = vllm_config.model_config.max_model_len

        if logits_soft_cap is not None:
            logger.warning_once(
                "RBLN Attention Backend does not support logits soft cap. "
                "Outputs may be slightly off."
            )
            logits_soft_cap = None

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = torch.tensor(scale, device=self.device)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        assert self.num_heads % self.num_kv_heads == 0
        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        supported_head_sizes = RBLNFlashAttentionBackend.get_supported_head_sizes()
        if head_size not in supported_head_sizes:
            raise ValueError(
                f"Head size {head_size} is not supported by RBLNFlashAttention. "
                f"Supported head sizes are: {supported_head_sizes}."
            )
        # supported_kv_cache_dtypes is not enforced upstream for out-of-tree
        # platforms (validate_configuration is never called), so this is the
        # gate.
        if is_quantized_kv_cache(self.kv_cache_dtype) and (
            self.kv_cache_dtype
            not in RBLNFlashAttentionBackend.supported_kv_cache_dtypes
        ):
            raise NotImplementedError(
                "RBLNFlashAttention does not support "
                f"kv_cache_dtype={self.kv_cache_dtype!r}; supported: "
                f"{RBLNFlashAttentionBackend.supported_kv_cache_dtypes}"
            )
        self.attn_type = attn_type

        # TODO(RBLN): We need to apply sinks attn kernel.
        self.sinks = sinks
        if self.sinks is not None:
            assert self.sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                "heads in the layer"
            )
            if len(self.sinks.size()) == 1:
                self.sinks = self.sinks[:, None]

        self.is_causal = not vllm_config.attention_config.use_non_causal
        self.is_normal = (self.block_size == self.max_model_len) and (
            self.sinks is None
        )

        # forward() dispatches on (sliding_window, is_causal, is_normal), and
        # only the flash causal target hands the fp8 dequant scales and the
        # real cache dtype to the compiled op -- and only on the
        # rbln_custom_ops path (the rbln_triton_ops kernels take neither).
        # Every other target would read the uint8 byte container as raw bytes
        # with no scales, so reject those combinations here rather than
        # producing garbage. All the dispatch inputs are fixed by __init__.
        if self.kv_cache_dtype.startswith("fp8"):
            if self.use_custom_kernel:
                raise NotImplementedError(
                    "fp8 KV cache is not supported with "
                    "--rbln-use-custom-kernel: the rbln_triton_ops "
                    "attention kernels take no dequant scales."
                )
            if self.sliding_window is not None or not self.is_causal or self.is_normal:
                raise NotImplementedError(
                    "fp8 KV cache is only supported by the flash causal "
                    "attention path (causal attention, "
                    "block_size != max_model_len, no sliding window); got "
                    f"sliding_window={self.sliding_window}, "
                    f"is_causal={self.is_causal}, is_normal={self.is_normal}."
                )
            # A KV-shared layer reads with no K/V, and so without the writing
            # layer's dequant scales.
            if kv_sharing_target_layer_name is not None:
                raise NotImplementedError(
                    "fp8 KV cache is not supported on a KV-shared layer."
                )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: RBLNFlashAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> None:
        """Forward pass with RBLNFlashAttention.

        Args:
            query:  shape = [num_tokens, num_heads, head_size]
            key:    shape = [num_tokens, num_kv_heads, head_size]
            value:  shape = [num_tokens, num_kv_heads, head_size]
            kv_cache shape= `get_kv_cache_shape`, whose num_blocks and K/V
                              axes swap with the kernel namespace in use

        Shape that we expect:
            key       = [1, num_kv_heads, 1, block_size, head_size]
            query     = [1, num_kv_heads, 4, query_len, head_size]
            key_t     = [1, num_kv_heads, 1, head_size, block_size]

        Returns:
            attn_out  = [num_tokens, num_heads, head_size]

            hidden_size = num_heads * head_size
        """
        # B - num_blocks == num_partitions
        # S - block_size == partition_size
        # H - num_kv_heads
        # G - num_heads / num_kv_heads = 4
        # D - head_size
        # L - query length
        # C - max_seq_len
        # NB- num batch
        if output_scale is not None or output_block_scale is not None:
            raise RuntimeError(
                "Fused output quantization is not yet supported for RBLNFlashAttention."
            )

        # 1. query reshape for custom operation
        num_tokens = query.shape[0]
        # A KV-shared layer has no K/V: the ops take None for them and read
        # its target's cache without writing it.
        reads_shared_kv = key is None
        b_size = attn_metadata.seq_lens.shape[0]
        q_len = num_tokens // b_size
        query = query.view(b_size, q_len, self.num_heads, self.head_size).transpose(
            1, 2
        )
        query = query.view(
            b_size, self.num_kv_heads, self.num_queries_per_kv, q_len, self.head_size
        )
        if not reads_shared_kv:
            key = key.view(b_size, q_len, self.num_kv_heads, self.head_size)
            key = key.transpose(1, 2).view(
                b_size, self.num_kv_heads, 1, q_len, self.head_size
            )
            value = value.view(b_size, q_len, self.num_kv_heads, self.head_size)
            value = value.transpose(1, 2).view(
                b_size, self.num_kv_heads, 1, q_len, self.head_size
            )

        # NOTE - for cache update,
        # slot mapping will be necessary from sequence index
        # slot_mapping = [block_number, block_offset]

        # flash_attention_naive extended to have cache update
        # cache update is included into flash attention
        # but not within partition loop
        # input = {q, k, v, kv_cache, mask, scalar_scale,
        # seq_lens, block_table, slot_mapping}
        # output = {attn_output}
        # q, k, v = [batch,H,G,L,D]
        # key/value cache = [B,kv=2,H,1,S,D] or [kv=2,B,H,1,S,D]
        # mask  = [1,1,1,L,C]
        # o = [batch,H,G,L,D]

        # build attention mask within [0, 1]
        # - attention mask SHOULD be causal mask based on query length
        # - attention mask is used for masked softmax not actual value
        # if there is not positional embedding,
        # it can be merged into attention mask
        # attn_masks = _make_alibi_bias(alibi_slopes, dtype, seq_lens)
        # seq_lens (B, 1)
        # block_tables tensor (1, num_blocks = 256)
        # ex) tensor[block0 : 0, block1 : 100,
        #  block2: 10, block3: 5, ...]
        # attn_output = [batch,H,4,L,D]
        # TODO(post-GA): the torch custom ops narrow to mla, gqa, swa_v1 and
        # swa_v0. The full-layer path then calls gqa too and this branch folds
        # into it; until then only gqa takes None k / v for a full layer.
        if reads_shared_kv and self.sliding_window is None:
            assert not attn_metadata.is_prefill
            attn_output = torch.ops.rbln_custom_ops.gqa(
                query,
                key,
                value,
                kv_cache,
                attn_metadata.seq_lens,
                self.scale,
                attn_metadata.block_tables,
                sinks=self.sinks,
                is_prompt_sorted=attn_metadata.is_prompt_sorted,
                null_block_id=NULL_BLOCK_ID,
            )
        elif self.sliding_window is not None:
            if attn_metadata.swa_appends:
                # `seq_lens` is the absolute position the chunk starts at, not
                # a length: the op resolves the window's blocks from it and the
                # whole table, or takes a one-column table as the ring. A
                # KV-shared layer stores nothing, so it has no valid tokens.
                if (
                    attn_metadata.swa_single_block
                    and attn_metadata.swa_attn_masks is not None
                ):
                    # The ring's mask spans W + L - 1 keys; any other width
                    # silently takes the kernel's N-block body.
                    assert attn_metadata.swa_attn_masks.size(-1) == (
                        self.sliding_window + query.size(-2) - 1
                    ), attn_metadata.swa_attn_masks.shape
                attn_output = sliding_window_attention_v1(
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata.seq_lens,
                    self.scale,
                    attn_metadata.block_tables,
                    self.sliding_window,
                    self.sinks,
                    attn_mask=attn_metadata.swa_attn_masks,
                    is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    query_lens=None
                    if reads_shared_kv
                    else attn_metadata.swa_query_lens,
                )
            else:
                assert self.sliding_window == kv_cache.size(-2), (
                    "SWA kernel_block_size must match window_size"
                )
                assert attn_metadata.cache_seq_lens is not None
                assert attn_metadata.cache_offsets is not None

                if attn_metadata.is_prefill:
                    attn_output = sliding_window_attention_naive_prefill(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.cache_seq_lens,
                        attn_metadata.cache_offsets,
                        self.scale,
                        attn_metadata.local_block_tables,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
                else:
                    attn_output = sliding_window_attention_naive_decode(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.cache_seq_lens,
                        attn_metadata.cache_offsets,
                        self.scale,
                        attn_metadata.local_block_tables,
                        attn_metadata.swa_attn_masks
                        if attn_metadata.is_prompt_sorted and b_size > 1
                        else None,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )

        elif self.is_causal:
            if self.is_normal:
                if attn_metadata.is_prefill:
                    attn_output = causal_attention_naive_prefill(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.seq_lens,
                        self.scale,
                        attn_metadata.block_tables,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
                else:
                    attn_output = causal_attention_naive_decode(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.seq_lens,
                        self.scale,
                        attn_metadata.block_tables,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
            else:
                # * batched attention - seq_lens[B, 1] == seq_idx,
                #   original sequence index
                # * otherwise         - seq_lens[B, P] == seq_lens_tensor,
                #   dynamic size for each partition
                k_quantize_scale = layer._k_scale
                v_quantize_scale = layer._v_scale
                cache_dtype = _fp8_cache_dtype(self.kv_cache_dtype)
                if attn_metadata.is_prefill:
                    attn_output = flash_causal_attention_naive_prefill(
                        query,
                        key,
                        value,
                        kv_cache,
                        self.scale,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        self.sinks,
                        k_quantize_scale,
                        v_quantize_scale,
                        cache_dtype,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
                else:
                    attn_output = flash_causal_attention_naive_decode(
                        query,
                        key,
                        value,
                        kv_cache,
                        self.scale,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        self.sinks,
                        k_quantize_scale,
                        v_quantize_scale,
                        cache_dtype,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
        else:
            if self.is_normal:
                if attn_metadata.is_prefill:
                    attn_output = attention_naive_prefill(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.attn_masks,
                        attn_metadata.seq_lens,
                        self.scale,
                        attn_metadata.block_tables,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
                else:
                    attn_output = attention_naive_decode(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.attn_masks,
                        attn_metadata.seq_lens,
                        self.scale,
                        attn_metadata.block_tables,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
            else:
                if attn_metadata.is_prefill:
                    attn_output = flash_attention_naive_prefill(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.attn_masks,
                        self.scale,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )
                else:
                    attn_output = flash_attention_naive_decode(
                        query,
                        key,
                        value,
                        kv_cache,
                        attn_metadata.attn_masks,
                        self.scale,
                        attn_metadata.seq_lens,
                        attn_metadata.block_tables,
                        self.sinks,
                        use_custom_kernel=self.use_custom_kernel,
                        is_prompt_sorted=attn_metadata.is_prompt_sorted,
                    )

        # 2. attention output reshape for attention backend return
        # attn_output = [batch,H*4,L,D] -> [batch,L,H*4,D] -> [batch*L,H*4,D]
        attn_output = attn_output.view(
            b_size, self.num_heads, q_len, self.head_size
        ).transpose(1, 2)
        attn_output = attn_output.view(b_size * q_len, self.num_heads, self.head_size)

        output.copy_(attn_output)
