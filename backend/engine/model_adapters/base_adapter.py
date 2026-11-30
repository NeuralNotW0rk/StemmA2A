from abc import ABC, abstractmethod
import json
import os
import inspect
import torch

from param_graph.elements.base_elements import GraphElement
from param_graph.elements.models.base_model_element import Model
from utils.uid import UIDGenerator, XXH3_64

def operation(name: str, is_standard: bool = True, description: str = "", initiator_types: list = None, context_overrides: dict = None):
    """Decorator to mark and register an adapter method as a supported operation."""
    import functools
    from dataclasses import replace
    from param_graph.elements.base_elements import Artifact

    from ..results import OperationResult

    def with_operation(artifact):
        if not isinstance(artifact, Artifact):
            return artifact
        new_context = dict(artifact.context) if artifact.context is not None else {}
        new_context["operation"] = name
        return replace(artifact, context=new_context)

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            res = func(*args, **kwargs)
            if isinstance(res, OperationResult):
                res = replace(res, outputs=[(with_operation(a), data) for a, data in res.outputs])
            elif isinstance(res, tuple) and len(res) > 0:
                artifact = res[0]
                if isinstance(artifact, Artifact):
                    new_context = dict(artifact.context) if artifact.context is not None else {}
                    new_context["operation"] = name
                    new_artifact = replace(artifact, context=new_context)
                    res = (new_artifact,) + res[1:]
            elif isinstance(res, Artifact):
                new_context = dict(res.context) if res.context is not None else {}
                new_context["operation"] = name
                res = replace(res, context=new_context)
            return res

        wrapper._is_operation = True
        wrapper._op_name = name
        wrapper._op_is_standard = is_standard
        wrapper._op_description = description
        wrapper._op_initiator_types = initiator_types or []
        wrapper._op_context_overrides = context_overrides or {}
        return wrapper
    return decorator

class ModelAdapter(ABC):
    # The layer that maps the model's last hidden state to its output (e.g. a language model's lm_head),
    # which evolution can be told to leave unbent. None when the model has no such separate layer.
    output_layer_address: str | None = None

    def __init__(self, uid_generator: UIDGenerator = None) -> None:
        if uid_generator is None:
            # Set default uid generator (XXH3_64)
            self.uid_generator = XXH3_64()
        else:
            self.uid_generator = uid_generator
        self.name = ""

    def get_form_config(self):
        engine_file = inspect.getfile(self.__class__)
        config_filename = f"{self.name}.json"
        config_path = os.path.join(os.path.dirname(engine_file), config_filename)
        with open(config_path, 'r') as f:
            return json.load(f)

    @abstractmethod
    def register_model(self, **kwargs) -> Model:
        pass
    
    @abstractmethod
    def load_model(self, info: Model, verify: bool = True):
        pass

    @abstractmethod
    def generate(self, **kwargs) -> tuple[GraphElement, torch.Tensor]:
        pass

    @abstractmethod
    def invert(self, **kwargs) -> tuple[GraphElement, torch.Tensor]:
        pass

    def cleanup(self):
        """Called to explicitly clean up resources when the adapter is removed from the cache."""
        pass
