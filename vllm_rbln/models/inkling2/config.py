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

from __future__ import annotations

from typing import Any, ClassVar

from transformers.configuration_utils import PretrainedConfig

INKLING2_ARCHITECTURE = "Inkling2ForConditionalGeneration"
INKLING2_LOOP_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
INKLING2_ARCHITECTURES = frozenset({INKLING2_ARCHITECTURE, INKLING2_LOOP_ARCHITECTURE})


class Inkling2ModelConfig(PretrainedConfig):
    model_type = "inkling2_model"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        *,
        vocab_size: int = 201024,
        unpadded_vocab_size: int | None = None,
        hidden_size: int = 4608,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 48,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        swa_num_attention_heads: int | None = None,
        swa_num_key_value_heads: int | None = None,
        swa_head_dim: int | None = None,
        d_rel: int = 16,
        rel_extent: int = 1024,
        local_layer_ids: list[int] | None = None,
        sliding_window_size: int = 1024,
        sconv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        model_max_length: int = 1048576,
        log_scaling_n_floor: int | None = 128000,
        log_scaling_alpha: float = 0.1,
        use_value_norm_no_gamma: bool = True,
        qk_l2_clip_threshold: float = 22.627416997969522,
        rel_l2_clip_threshold: float = 8.0,
        n_layers_per_attn_res_block: int = 6,
        attn_res_normalize_values: bool = True,
        final_logit_softcapping: float | None = 30.0,
        n_routed_experts: int = 384,
        num_experts_per_tok: int = 8,
        n_shared_experts: int = 0,
        intermediate_size: int = 2304,
        mlp_gate_softcap: float = 0.0,
        mlp_up_softcap: float = 0.0,
        route_scale: float = 8.0,
        use_gate_bias: bool = True,
        loop_config: dict[str, int | bool] | None = None,
        loop_num_passes: int | None = None,
        loop_share_cache: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        self.padded_vocab_size = vocab_size
        self.vocab_size = unpadded_vocab_size or vocab_size
        self.unpadded_vocab_size = self.vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.swa_num_attention_heads = swa_num_attention_heads or num_attention_heads
        self.swa_num_key_value_heads = swa_num_key_value_heads or num_key_value_heads
        self.swa_head_dim = swa_head_dim or head_dim
        self.d_rel = d_rel
        self.rel_extent = rel_extent
        self.local_layer_ids = list(local_layer_ids or [])
        self.sliding_window_size = sliding_window_size
        self.sconv_kernel_size = sconv_kernel_size
        self.rms_norm_eps = rms_norm_eps
        self.model_max_length = model_max_length
        self.max_position_embeddings = model_max_length
        self.log_scaling_n_floor = log_scaling_n_floor
        self.log_scaling_alpha = log_scaling_alpha
        self.use_value_norm_no_gamma = use_value_norm_no_gamma
        self.qk_l2_clip_threshold = qk_l2_clip_threshold
        self.rel_l2_clip_threshold = rel_l2_clip_threshold
        self.n_layers_per_attn_res_block = n_layers_per_attn_res_block
        self.attn_res_normalize_values = attn_res_normalize_values
        self.final_logit_softcapping = final_logit_softcapping
        self.n_routed_experts = n_routed_experts
        self.num_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.n_shared_experts = n_shared_experts
        self.intermediate_size = intermediate_size
        self.mlp_gate_softcap = mlp_gate_softcap
        self.mlp_up_softcap = mlp_up_softcap
        self.route_scale = route_scale
        self.use_gate_bias = use_gate_bias
        if loop_config is not None:
            int_fields = {"core_start", "core_end", "num_passes", "gate_rank"}
            if (
                set(loop_config) != int_fields | {"is_varloop"}
                or any(type(loop_config[name]) is not int for name in int_fields)
                or type(loop_config["is_varloop"]) is not bool
            ):
                raise ValueError(
                    f"loop_config requires integer fields {sorted(int_fields)} "
                    "and a boolean is_varloop"
                )
            start, end = loop_config["core_start"], loop_config["core_end"]
            if not 0 < start < end <= num_hidden_layers:
                raise ValueError("loop_config core layers are out of range")
        self.loop_config = loop_config
        self.loop_num_passes = loop_num_passes
        self.loop_share_cache = loop_share_cache
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def loop_core_layers(self) -> range:
        """The layers that run `num_loop_passes` times (empty without a loop)."""
        loop = self.loop_config
        return range(0) if loop is None else range(loop["core_start"], loop["core_end"])

    @property
    def num_loop_passes(self) -> int:
        if self.loop_config is None:
            return 1
        if self.loop_num_passes is not None:
            return self.loop_num_passes
        return int(self.loop_config["num_passes"])


class Inkling2MMConfig(PretrainedConfig):
    model_type = "inkling2"
    architecture = INKLING2_ARCHITECTURE
    keys_to_ignore_at_inference = ["past_key_values"]
    sub_configs: ClassVar[dict[str, type[PretrainedConfig]]] = {
        "text_config": Inkling2ModelConfig,
    }

    def __init__(
        self,
        *,
        text_config: dict[str, Any] | Inkling2ModelConfig | None = None,
        vision_config: dict[str, Any] | None = None,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        self.text_config = (
            text_config
            if isinstance(text_config, Inkling2ModelConfig)
            else Inkling2ModelConfig(**(text_config or {}))
        )
        if (self.text_config.loop_config is not None) != (
            self.model_type == "inkling2_loop"
        ):
            raise ValueError(
                "Looped Inkling2 checkpoints use model_type inkling2_loop with a "
                "loop_config; model_type inkling2 has none"
            )
        self.vision_config = vision_config
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def get_text_config(self, *args: Any, **kwargs: Any) -> Inkling2ModelConfig:
        return self.text_config


class Inkling2LoopMMConfig(Inkling2MMConfig):
    model_type = "inkling2_loop"
    architecture = INKLING2_LOOP_ARCHITECTURE
    has_no_defaults_at_init = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
