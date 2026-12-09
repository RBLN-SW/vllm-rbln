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

"""GLM-5.3's config-time answers on RBLN, registered from `patches/models.py`."""

from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)


class Glm5NextMTPConvertor(ModelArchConfigConvertorBase):
    def get_num_hidden_layers(self) -> int:
        return self.hf_text_config.num_nextn_predict_layers
