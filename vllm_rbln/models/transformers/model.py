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

"""Models upstream serves through its Transformers modeling backend: the HF
module with vLLM's linears, embeddings and attention in place of its own.

Upstream hangs a vLLM `Attention` on each HF attention module, so those are
made RBLN's here. Its forward takes one flat request and drops the batch axis
on the way out; the RBLN runner batches [num_reqs, query_len], so the forward
here keeps it. Two things make Dynamo trace HF's modules with their weights
as graph inputs, where the RBLN backend wants constants; `_unsliced` and
`_specialize` undo them, and `tests/vllm/models/test_transformers.py` counts.
"""

import ast
import inspect
import sys
import textwrap

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models import transformers
from vllm.sequence import IntermediateTensors

from vllm_rbln.model_executor.layers.attention import RBLNAttention


class _StripLayerSlice(ast.NodeTransformer):
    """`self.layers[: n]` -> `self.layers`."""

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        value = node.value
        if (
            isinstance(node.slice, ast.Slice)
            and isinstance(value, ast.Attribute)
            and value.attr == "layers"
            and isinstance(value.value, ast.Name)
            and value.value.id == "self"
        ):
            return value
        return node


_UNSLICED: dict[type[nn.Module], type[nn.Module]] = {}


def _unsliced(cls: type[nn.Module]) -> type[nn.Module]:
    """`cls` with the layer-list slice taken out of its forward.

    HF's decoders run `self.layers[: self.config.num_hidden_layers]`, and a
    slice of a ModuleList is a new module each call: Dynamo then traces the
    list and every layer under it unspecialized, their weights as graph
    inputs rather than constants, which the RBLN backend takes as constants."""
    if cls in _UNSLICED:
        return _UNSLICED[cls]
    source = textwrap.dedent(inspect.getsource(cls.forward))
    tree = _StripLayerSlice().visit(ast.parse(source))
    ast.fix_missing_locations(tree)
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    # The docstring decorator refuses a bare function; it adds nothing here.
    function.decorator_list = [
        d
        for d in function.decorator_list
        if getattr(d, "id", getattr(getattr(d, "func", None), "id", None))
        != "auto_docstring"
    ]
    namespace = dict(vars(sys.modules[cls.__module__]))
    exec(compile(tree, inspect.getsourcefile(cls) or "<hf>", "exec"), namespace)
    _UNSLICED[cls] = type(cls.__name__, (cls,), {"forward": namespace["forward"]})
    return _UNSLICED[cls]


def _specialize(model: nn.Module) -> None:
    """Move each forward upstream's fusers bound on an instance onto a class.

    Dynamo takes a module whose instance holds its own `forward` as dynamic
    and lifts its tensors to graph inputs; on a class, the module traces as
    the native models do, with its weights as graph constants."""
    classes: dict[tuple[type, object], type] = {}
    for module in model.modules():
        bound = module.__dict__.get("forward")
        if bound is None:
            continue
        func = bound.__func__
        key = (type(module), func)
        if key not in classes:
            classes[key] = type(
                type(module).__name__, (type(module),), {"forward": func}
            )
        del module.forward
        module.__class__ = classes[key]


class TransformersForCausalLM(transformers.TransformersForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for module in self.model.modules():
            if type(module) is Attention:
                module.__class__ = RBLNAttention
        _specialize(self.model)
        self.model.__class__ = _unsliced(type(self.model))
        # The runner marks the decoder layers of the module naming its range.
        self.model.start_layer, self.model.end_layer = self._pp_indices()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        if not self.pp_group.is_first_rank:
            assert intermediate_tensors is not None
            input_ids = None
            inputs_embeds = intermediate_tensors["hidden_states"]
        if input_ids is not None and inputs_embeds is not None:
            input_ids = None
        outputs = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            use_cache=False,
            position_ids=positions,
            return_dict=False,
            **self._output_aux_hidden_states_kwargs,
            **kwargs,
        )
        hidden_states = outputs[0]
        if not self.pp_group.is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states})
        if self._output_aux_hidden_states_kwargs:
            return hidden_states, [x[0] for x in outputs[1:]]
        return hidden_states
