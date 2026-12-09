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
"""Upstream's `gpu/spec_decode/__init__.py`: `speculative_config` resolves the
method and the draft checkpoint to a speculator config, whose
`speculator_class` names upstream's GPU speculator. The RBLN one is picked by
that config instead, so a variant upstream serves with the same class, such as
ngram_gpu, still needs its own entry here."""

import inspect
from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from vllm_rbln.v1.worker.spec_decode.speculator import BaseSpeculator
    from vllm_rbln.v1.worker.states import RequestState

_UPSTREAM = "vllm.v1.worker.gpu.spec_decode"
_RBLN = "vllm_rbln.v1.worker.spec_decode"
_EAGLE = f"{_RBLN}.eagle.speculator.EagleSpeculator"
# By the exact speculator config class.
_RBLN_SPECULATORS = {
    f"{_UPSTREAM}.eagle.config.EagleSpeculatorConfig": _EAGLE,
    f"{_UPSTREAM}.eagle.config.Eagle3SpeculatorConfig": _EAGLE,
    f"{_UPSTREAM}.mtp.config.MTPSpeculatorConfig": _EAGLE,
    f"{_UPSTREAM}.multi_module_mtp.config.MultiModuleMTPSpeculatorConfig": _EAGLE,
    f"{_UPSTREAM}.gemma4.config.Gemma4MTPSpeculatorConfig": (
        f"{_RBLN}.gemma4.speculator.Gemma4Speculator"
    ),
    f"{_UPSTREAM}.dflash.config.DFlashSpeculatorConfig": (
        f"{_RBLN}.dflash.speculator.DFlashSpeculator"
    ),
    f"{_UPSTREAM}.dspark.config.DSparkSpeculatorConfig": (
        f"{_RBLN}.dspark.speculator.DSparkSpeculator"
    ),
    f"{_UPSTREAM}.ngram.config.NgramSpeculatorConfig": (
        f"{_RBLN}.ngram.speculator.NgramSpeculator"
    ),
    f"{_UPSTREAM}.suffix.config.SuffixSpeculatorConfig": (
        f"{_RBLN}.suffix.speculator.SuffixSpeculator"
    ),
}


def init_speculator(
    vllm_config: VllmConfig, device: torch.device, req_states: "RequestState"
) -> "BaseSpeculator":
    """The RBLN speculator for the speculator config upstream's
    `init_speculator` reads, given `device` if it takes one: the host-side
    drafters do not."""
    spec = vllm_config.speculative_config
    assert spec is not None
    config_cls = type(spec.speculator_config)
    qualname = f"{config_cls.__module__}.{config_cls.__qualname__}"
    rbln = _RBLN_SPECULATORS.get(qualname)
    if rbln is None:
        raise NotImplementedError(
            f"Speculative decoding method {spec.method} ({config_cls.__name__}) "
            "has no RBLN speculator."
        )
    speculator_cls = resolve_obj_by_qualname(rbln)
    if "device" in inspect.signature(speculator_cls).parameters:
        return speculator_cls(vllm_config, req_states=req_states, device=device)
    return speculator_cls(vllm_config, req_states=req_states)
