import asyncio
import os
import tempfile
import inspect
import torch
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from param_graph.elements.base_elements import GraphElement, Asset
from param_graph.elements.artifacts.grating_element import Grating as GratingArtifact
from utils.uid import grating_uid
from diffracture.topology.grating import Grating as DiffractureGrating
from diffracture.registry import get_element as get_bending_element_cls

from .model_adapters.stable_audio_adapter import StableAudioAdapter
from .model_adapters.stylegan_adapter import StyleGANAdapter
from .model_adapters.hf_causal_lm_adapter import HFCausalLMAdapter
from .model_cache import ModelCache

ADAPTER_REGISTRY = {
    'stable_audio_tools': StableAudioAdapter,
    'stylegan2': StyleGANAdapter,
    'hf_causal_lm': HFCausalLMAdapter
}

class Engine(ABC):
    def __init__(self, data_root: str = None):
        self.adapter_registry = dict(ADAPTER_REGISTRY)

        if data_root:
            self.data_root = Path(data_root)
        else:
            self.data_root = Path(tempfile.mkdtemp())

        cache_capacity = int(os.environ.get("MODEL_CACHE_CAPACITY", 1))
        self.model_cache = ModelCache(capacity=cache_capacity)

    def _get_adapter_class(self, adapter_name: str):
        adapter_class = self.adapter_registry.get(adapter_name)
        if not adapter_class:
            raise Exception(f"Adapter '{adapter_name}' not found in adapter_registry.")
        return adapter_class

    @staticmethod
    def _has_spatial_output(module) -> bool:
        """
        True when a layer outputs 2D feature maps (B, C, H, W), which the spatial bending kernels (erode,
        dilate, scale, rotate, translate) require. Judged from the first weighted submodule (the layer itself,
        or the convolution inside a wrapper such as StyleGAN's StyledConv): a 2D convolution weight is
        [out, in, kh, kw], and StyleGAN's modulated convolutions keep a leading batch axis, [1, out, in, kh, kw].
        """
        import torch
        if isinstance(module, (torch.nn.Conv3d, torch.nn.ConvTranspose3d)):
            return False
        for submodule in module.modules():
            weight = getattr(submodule, 'weight', None)
            if isinstance(weight, torch.Tensor) and weight.ndim >= 2:
                return weight.ndim == 4 or (weight.ndim == 5 and weight.shape[0] == 1)
        return False

    def _extract_model_layers(self, model) -> list[dict]:
        """Helper to extract model layers locally from a loaded PyTorch model."""
        import torch
        layers = []
        for name, module in model.named_modules():
            if not name:
                continue
            cls_name = module.__class__.__name__
            if cls_name in ["Linear", "Conv1d", "Conv2d", "Conv3d", "ModulatedConv2d", "StyledConv"] or "Conv" in cls_name or "Linear" in cls_name:
                shape = None
                if hasattr(module, 'weight') and isinstance(module.weight, torch.Tensor):
                    shape = list(module.weight.shape)
                elif hasattr(module, 'conv') and hasattr(module.conv, 'weight') and isinstance(module.conv.weight, torch.Tensor):
                    shape = list(module.conv.weight.shape)
                    
                in_features = getattr(module, 'in_features', getattr(module, 'in_channels', getattr(module, 'in_channel', None)))
                out_features = getattr(module, 'out_features', getattr(module, 'out_channels', getattr(module, 'out_channel', None)))
                
                layers.append({
                    "address": name,
                    "type": cls_name,
                    "shape": shape,
                    "in_features": in_features,
                    "out_features": out_features,
                    "spatial_output": self._has_spatial_output(module)
                })
        return layers

    async def get_adapter_config(self, adapter_name: str) -> dict:
        """Get the form configuration for a specific adapter."""
        adapter_class = self._get_adapter_class(adapter_name)
        # Instantiate the adapter just to get the config
        adapter_instance = adapter_class()
        if not hasattr(adapter_instance, 'get_form_config'):
            raise Exception(f"Adapter '{adapter_name}' does not have a form configuration")

        return adapter_instance.get_form_config()

    async def get_supported_operations(self) -> list[dict]:
        """
        Returns the top-level async operations explicitly supported by the engine.
        The full dynamic forms will be resolved via the adapter once a model is linked.
        """
        import inspect
        supported_ops = {}

        for adapter_name, adapter_class in self.adapter_registry.items():
            for attr_name in dir(adapter_class):
                member = getattr(adapter_class, attr_name)
                if getattr(member, "_is_operation", False):
                    op_name = member._op_name
                    is_standard = member._op_is_standard
                    description = member._op_description
                    initiator_types = member._op_initiator_types
                    context_overrides = member._op_context_overrides

                    if is_standard:
                        if op_name not in supported_ops:
                            supported_ops[op_name] = {
                                "name": op_name,
                                "description": description,
                                "category": "generative",
                                "execution": "queued",
                                "execution_mode": "async",  # backward compatibility alias
                                "initiator_types": set(initiator_types),
                                # A standard op is shared across adapters, each implementing it for its own artifact types
                                "adapter_initiator_types": {adapter_name: list(initiator_types)},
                                "context_overrides": dict(context_overrides),
                                "form_config": [
                                    {"name": "model", "type": "node", "label": "Model", "filter": {"type": "model"}, "required": True}
                                ]
                            }
                        else:
                            supported_ops[op_name]["initiator_types"].update(initiator_types)
                            supported_ops[op_name]["adapter_initiator_types"][adapter_name] = list(initiator_types)
                            supported_ops[op_name]["context_overrides"].update(context_overrides)
                    else:
                        namespaced_name = f"{op_name}:{adapter_name}"
                        supported_ops[namespaced_name] = {
                            "name": namespaced_name,
                            "description": description,
                            "category": "generative",
                            "execution": "queued",
                            "execution_mode": "async",
                            "initiator_types": list(initiator_types),
                            "adapter_initiator_types": {adapter_name: list(initiator_types)},
                            "context_overrides": dict(context_overrides),
                            "form_config": [
                                {"name": "model", "type": "node", "label": "Model", "filter": {"type": "model"}, "required": True}
                            ]
                        }
        for op in supported_ops.values():
            if isinstance(op["initiator_types"], set):
                op["initiator_types"] = list(op["initiator_types"])

        return list(supported_ops.values())

    def get_operation_adapters(self, op_name: str) -> dict[str, list[str]]:
        """
        Maps each adapter implementing op_name to the initiator types it accepts. Read from the local
        adapter classes, so it needs no round trip to a remote engine.
        """
        adapters = {}
        for adapter_name, adapter_class in self.adapter_registry.items():
            for attr_name in dir(adapter_class):
                member = getattr(adapter_class, attr_name)
                if getattr(member, "_is_operation", False) and member._op_name == op_name:
                    adapters[adapter_name] = list(member._op_initiator_types)
        return adapters

    @abstractmethod
    async def execute(self, operation_id: str, **kwargs) -> str:
        """Queues an operation and returns a job ID."""
        pass

    @abstractmethod
    async def get_job_status(self, job_id: str) -> dict[str, Any]:
        """Gets the status of a job by its ID."""
        pass

    @abstractmethod
    async def cancel_job(self, job_id: str) -> None:
        """Requests cancellation of a job."""
        pass

    @abstractmethod
    async def register_model(self, adapter_name: str, **kwargs) -> GraphElement:
        pass

    @abstractmethod
    async def get_shared_models(self) -> list[dict]:
        pass

    @abstractmethod
    async def add_shared_model(
        self, entry: dict, local_files: dict[str, str] | None = None, job_id: str | None = None
    ) -> dict:
        """
        Adds a shared model registry entry (see model_store.py) and returns the model as clients see
        it. local_files maps UIDs to files on this machine, for engines that need to upload them, and
        job_id is the job any uploads are reported under.
        """
        pass

    @abstractmethod
    async def remove_shared_model(self, model_id: str) -> None:
        pass

    @abstractmethod
    async def get_model_layers(self, model_element: GraphElement) -> list[dict]:
        pass

    @abstractmethod
    async def cluster_features(self, model_element: GraphElement, address: str, num_clusters: int) -> list[int]:
        pass

    async def check_grating(self, model_element: GraphElement, grating_element: GratingArtifact) -> list[str]:
        """
        Describes every element of the grating that doesn't fit the model; empty when it all fits. Runs as
        an engine job: the check needs the loaded model, which may exist only on a remote engine, and
        going through the queue keeps it from unloading the model a running job is using.
        """
        job_id = await self.execute("check_grating", model_element=model_element, grating_element=grating_element)
        while True:
            status = await self.get_job_status(job_id)
            state = status.get("status")
            if state == "completed":
                problems = status.get("result")
                if not isinstance(problems, list):
                    raise RuntimeError("The engine did not return a list of problems for the grating check.")
                return problems
            if state not in ("pending", "running"):
                raise RuntimeError(f"Could not check the grating against the model: {status.get('error') or state}")
            await asyncio.sleep(0.5)

    async def _cluster_features_logic(self, **kwargs) -> list[int]:
        """Logic wrapper used by the worker queue to execute feature clustering."""
        model_element = kwargs["model_element"]
        address = kwargs["address"]
        num_clusters = kwargs["num_clusters"]
        return await self.cluster_features(model_element, address, num_clusters)

    async def create_grating(self, model_element: GraphElement, name: str, elements: list) -> GraphElement:
        grating = await self.build_grating(model_element, elements)

        # Create output directory for the grating file
        output_dir = self.data_root / "generate"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save Grating safetensors file, content-addressed like other generated assets
        grating_id = grating_uid(grating)
        file_name = f"{grating_id}.safetensors"
        grating_path = output_dir / file_name
        grating.save(str(grating_path))

        # Add Grating Artifact to project graph
        elements_config = [{
            "address": element.address,
            "kernel_type": element.kernel_type,
            "metadata": element.metadata
        } for element in grating._nodes]

        # data_root is the open project's folder (EngineProvider.set_data_root)
        asset = Asset(path=str(grating_path.resolve()), uid=grating_id, extension=".safetensors", project_relative=True)
        grating_artifact = GratingArtifact(
            id=grating_id,
            name=name,
            context={},
            file=asset,
            base_model_id=model_element.id,
            elements=elements_config
        )
        return grating_artifact

    async def build_grating(self, model_element: GraphElement, elements: list) -> DiffractureGrating:
        """Builds a freshly initialized Grating in memory from element configs, without saving it."""
        grating = DiffractureGrating()

        # Build the elements
        for el_data in elements:
            addr = el_data.get("address")
            ktype = el_data.get("kernel_type")
            params = el_data.get("params", {})
            indices = el_data.get("indices") or []
            
            cluster = el_data.get("cluster")
            cluster_map = None
            if el_data.get("perform_clustering"):
                num_clusters = el_data.get("num_clusters", 5)
                # Request atomic feature clustering from the executor (self)
                cluster_map = await self.cluster_features(model_element, addr, num_clusters)
                
            # Lookup element class and instantiate
            el_cls = get_bending_element_cls(ktype)
            metadata = {
                "indices": indices,
                "cluster": cluster,
                "cluster_map": cluster_map,
                **params
            }
            element = el_cls.from_metadata(addr, metadata)
            grating.add_element(element)

        return grating

