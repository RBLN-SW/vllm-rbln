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

# ruff: noqa: E501 -- one architecture a line.

# Architecture -> "<module>:<class>" of the RBLN model class that serves it.
SUPPORTED_MODELS: dict[str, str] = {
    "AfmoeForCausalLM": "vllm_rbln.models.afmoe.model:AfmoeForCausalLM",
    "AXK2ForCausalLM": "vllm_rbln.models.axk2.model:AXK2ForCausalLM",
    "AXK3ForCausalLM": "vllm_rbln.models.axk3.model:AXK3ForCausalLM",
    "DeepSeekMTPModel": "vllm_rbln.models.deepseek_mtp.model:DeepSeekMTP",
    # Upstream serves V3.2's MTP draft with DeepSeek's off CUDA and ROCm.
    "DeepseekV32MTPModel": "vllm_rbln.models.deepseek_mtp.model:DeepSeekMTP",
    "DeepseekV3ForCausalLM": "vllm_rbln.models.deepseek_v2.model:DeepseekV3ForCausalLM",
    "DeepseekV4ForCausalLM": "vllm_rbln.models.deepseek_v4.model:RBLNDeepseekV4ForCausalLM",
    "DeepSeekV4MTPModel": "vllm_rbln.models.deepseek_v4.model:RBLNDeepseekV4MTP",
    # Upstream serves V3.2 with the V3 class off CUDA and ROCm.
    "DeepseekV32ForCausalLM": "vllm_rbln.models.deepseek_v2.model:DeepseekV3ForCausalLM",
    "DFlashDraftModel": "vllm_rbln.models.qwen3_dflash.model:DFlashQwen3ForCausalLM",
    # Upstream's, unchanged: its one dense MLA layer is built through the RBLN
    # MLA wrapper the plugin registers.
    "Eagle3DeepseekV2ForCausalLM": "vllm.model_executor.models.deepseek_eagle3:Eagle3DeepseekV2ForCausalLM",
    "Eagle3LlamaForCausalLM": "vllm_rbln.models.llama_eagle3.model:Eagle3LlamaForCausalLM",
    # Upstream's other names for its EAGLE3 Llama head.
    "Eagle3MiniMaxM2ForCausalLM": "vllm_rbln.models.llama_eagle3.model:Eagle3LlamaForCausalLM",
    "LlamaForCausalLMEagle3": "vllm_rbln.models.llama_eagle3.model:Eagle3LlamaForCausalLM",
    "EagleLlamaForCausalLM": "vllm_rbln.models.llama_eagle.model:EagleLlamaForCausalLM",
    "ExaoneForCausalLM": "vllm_rbln.models.exaone.model:ExaoneForCausalLM",
    "Exaone4ForCausalLM": "vllm_rbln.models.exaone4.model:Exaone4ForCausalLM",
    "Exaone4_5_ForConditionalGeneration": "vllm_rbln.models.exaone4_5.model:Exaone4_5_ForConditionalGeneration",
    "GemmaForCausalLM": "vllm_rbln.models.gemma.model:GemmaForCausalLM",
    "Gemma2ForCausalLM": "vllm_rbln.models.gemma2.model:Gemma2ForCausalLM",
    "Gemma3ForCausalLM": "vllm_rbln.models.gemma3.model:Gemma3ForCausalLM",
    "Gemma4ForCausalLM": "vllm_rbln.models.gemma4.model:Gemma4ForCausalLM",
    "Gemma4ForConditionalGeneration": "vllm_rbln.models.gemma4.model:Gemma4ForConditionalGeneration",
    "Gemma4MTPModel": "vllm_rbln.models.gemma4.model:Gemma4MTP",
    "Glm5NextForCausalLM": "vllm_rbln.models.glm5_next.model:Glm5NextForCausalLM",
    "Glm5NextForConditionalGeneration": "vllm_rbln.models.glm5_next.model:Glm5NextForConditionalGeneration",
    "Glm5NextMTPModel": "vllm_rbln.models.glm5_next.model:Glm5NextMTP",
    "GptOssForCausalLM": "vllm_rbln.models.gpt_oss.model:GptOssForCausalLM",
    "GraniteForCausalLM": "vllm_rbln.models.granite.model:GraniteForCausalLM",
    "InklingForCausalLM": "vllm_rbln.models.inkling.model:RBLNInklingForCausalLM",
    "InklingForConditionalGeneration": "vllm_rbln.models.inkling.model:RBLNInklingForCausalLM",
    "Inkling2ForConditionalGeneration": "vllm_rbln.models.inkling2.model:RBLNInkling2ForConditionalGeneration",
    "Inkling2LoopForConditionalGeneration": "vllm_rbln.models.inkling2.model:RBLNInkling2ForConditionalGeneration",
    "LlamaForCausalLM": "vllm_rbln.models.llama.model:LlamaForCausalLM",
    "MiniMaxM2ForCausalLM": "vllm_rbln.models.minimax_m2.model:MiniMaxM2ForCausalLM",
    "MiniMaxM3SparseForCausalLM": "vllm_rbln.models.minimax_m3.model:RBLNMiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration": "vllm_rbln.models.minimax_m3.model:MiniMaxM3SparseForConditionalGeneration",
    "MistralForCausalLM": "vllm_rbln.models.mistral.model:MistralForCausalLM",
    "MuseGlimmerForCausalLM": "vllm_rbln.models.muse_glimmer.model:MuseGlimmerForCausalLM",
    "MuseGlimmerForConditionalGeneration": "vllm_rbln.models.muse_glimmer.model:MuseGlimmerForCausalLM",
    # Upstream serves Muse-Glimmer's DFlash assistant with the generic draft.
    "MuseGlimmerAssistantModel": "vllm_rbln.models.qwen3_dflash.model:DFlashQwen3ForCausalLM",
    "DFlashMuseGlimmerAssistantModel": "vllm_rbln.models.qwen3_dflash.model:DFlashQwen3ForCausalLM",
    "NemotronHForCausalLM": "vllm_rbln.models.nemotron_h.model:NemotronHForCausalLM",
    "NemotronHMTPModel": "vllm_rbln.models.nemotron_h.model:NemotronHMTP",
    "Nemotron3_5TranscribeForConditionalGeneration": "vllm_rbln.models.nemotron_h.model:Nemotron3_5TranscribeForConditionalGeneration",
    "Nemotron3_5TranscribeMTPModel": "vllm_rbln.models.nemotron_h.model:Nemotron3_5TranscribeMTP",
    "Olmo2ForCausalLM": "vllm_rbln.models.olmo2.model:Olmo2ForCausalLM",
    "OPTForCausalLM": "vllm_rbln.models.opt.model:OPTForCausalLM",
    "PhiForCausalLM": "vllm_rbln.models.phi.model:PhiForCausalLM",
    "Qwen2ForCausalLM": "vllm_rbln.models.qwen2.model:Qwen2ForCausalLM",
    "Qwen2MoeForCausalLM": "vllm_rbln.models.qwen2_moe.model:Qwen2MoeForCausalLM",
    "Qwen2VLForConditionalGeneration": "vllm_rbln.models.qwen2_vl.model:Qwen2VLForConditionalGeneration",
    "Qwen2_5_VLForConditionalGeneration": "vllm_rbln.models.qwen2_5_vl.model:Qwen2_5_VLForConditionalGeneration",
    "Qwen3ForCausalLM": "vllm_rbln.models.qwen3.model:Qwen3ForCausalLM",
    "Qwen3MoeForCausalLM": "vllm_rbln.models.qwen3_moe.model:Qwen3MoeForCausalLM",
    "Qwen3VLForConditionalGeneration": "vllm_rbln.models.qwen3_vl.model:Qwen3VLForConditionalGeneration",
    "Qwen3VLMoeForConditionalGeneration": "vllm_rbln.models.qwen3_vl_moe.model:Qwen3VLMoeForConditionalGeneration",
    "Qwen3_5ForConditionalGeneration": "vllm_rbln.models.qwen3_5.model:Qwen3_5ForConditionalGeneration",
    "Qwen3_5MoeForConditionalGeneration": "vllm_rbln.models.qwen3_5.model:Qwen3_5MoeForConditionalGeneration",
    "Qwen3_5MTP": "vllm_rbln.models.qwen3_5.model:Qwen3_5MTP",
    "Qwen3_5MoeMTP": "vllm_rbln.models.qwen3_5.model:Qwen3_5MoeMTP",
    "Starcoder2ForCausalLM": "vllm_rbln.models.starcoder2.model:Starcoder2ForCausalLM",
    "SmolLM3ForCausalLM": "vllm_rbln.models.smollm3.model:SmolLM3ForCausalLM",
}
