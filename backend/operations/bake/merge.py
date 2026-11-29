"""Merges gratings into a model's weights, reproducing what the hook injector applies at generation time."""
from dataclasses import dataclass, field

import torch
from torch import nn
from diffracture.topology.grating import Grating as DiffractureGrating

# How a bend on an output layer that shares its weight with the input embeddings is baked
TIED_OUTPUT_MODES = ("untie", "shared", "drop")


class UnmergeableGratingError(ValueError):
    """A grating holds elements that bend activations, which no change to the weights reproduces."""


@dataclass
class MergeReport:
    # Addresses of the layers whose weights changed
    merged: list[str] = field(default_factory=list)
    # Addresses of tied output layers whose bend was left out ('drop')
    dropped: list[str] = field(default_factory=list)
    # True when the output layer was given its own copy of the shared weight ('untie')
    untied: bool = False


@dataclass
class _Delta:
    address: str
    module: nn.Module
    param_name: str
    delta: torch.Tensor


def _is_expressed(element: object) -> bool:
    """Mirrors the hook injector, which skips switched-off elements and those with a zero multiplier."""
    return bool(getattr(element, "active", True)) and getattr(element, "multiplier", 1.0) != 0.0


def _tied_output_module(model: nn.Module) -> nn.Module | None:
    """The output layer when it shares its weight tensor with the input embeddings, else None."""
    get_output = getattr(model, "get_output_embeddings", None)
    get_input = getattr(model, "get_input_embeddings", None)
    if get_output is None or get_input is None:
        return None
    output_layer, input_layer = get_output(), get_input()
    if output_layer is None or input_layer is None:
        return None
    if output_layer.weight.data_ptr() != input_layer.weight.data_ptr():
        return None
    return output_layer


def merge_gratings(
    model: nn.Module,
    gratings: list[tuple[DiffractureGrating, float]],
    tied_output: str = "untie",
) -> MergeReport:
    """
    Adds the weight change of every element of the given (grating, strength) pairs to the model, in place.

    At generation each hook adds its bend to the output its layer computes from the original weights, so
    stacked gratings add up. Every change is therefore computed against the original weights before any
    is applied. Elements that bend activations (erode, ablate, ...) have no weight equivalent: if any are
    present nothing is changed and UnmergeableGratingError lists them.

    tied_output decides a bend on an output layer that shares its weight with the input embeddings:
    'untie' gives the output layer its own copy, so only it changes (exactly as generation behaves);
    'shared' bends the shared weight, so the input embeddings change too; 'drop' leaves it unbent.
    """
    if tied_output not in TIED_OUTPUT_MODES:
        raise ValueError(f"Unknown tied output mode '{tied_output}' (expected one of {', '.join(TIED_OUTPUT_MODES)}).")

    deltas: list[_Delta] = []
    unmergeable: list[str] = []
    with torch.no_grad():
        for grating, strength in gratings:
            for address, element in grating.nodes.items():
                # Kernels read the strength off the element, as Actant.activate sets it at generation
                element.strength = strength
                if not _is_expressed(element):
                    continue
                try:
                    module = model.get_submodule(address)
                except AttributeError as e:
                    raise ValueError(f"Grating element '{address}' names no layer of this model.") from e

                if element.kernel_type in ("lora", "dora") and "bias" in element.params:
                    # Generation ignores a LoRA bias, so baking one would not reproduce it
                    raise UnmergeableGratingError(f"Element '{address}' has a LoRA bias, which baking doesn't support.")

                kernel = grating.get_kernel(element.kernel_type)
                try:
                    updates = kernel.compute_delta(element, module)
                except NotImplementedError:
                    unmergeable.append(f"{address} [{element.kernel_type}]")
                    continue

                for param_name, delta in updates.items():
                    target = getattr(module, param_name, None)
                    if not isinstance(target, torch.Tensor) or target.shape != delta.shape:
                        raise ValueError(
                            f"Element '{address}' changes '{param_name}' with shape {tuple(delta.shape)}, "
                            "which doesn't match the layer."
                        )
                    deltas.append(_Delta(address, module, param_name, delta.detach().clone()))

    if unmergeable:
        raise UnmergeableGratingError(
            "These elements bend activations rather than weights, so no checkpoint can reproduce them: "
            + ", ".join(unmergeable)
            + ". Keep using them as gratings when generating, or bake without them."
        )

    report = MergeReport()
    tied_layer = _tied_output_module(model)
    if tied_layer is not None and any(d.module is tied_layer for d in deltas):
        if tied_output == "drop":
            report.dropped = sorted({d.address for d in deltas if d.module is tied_layer})
            deltas = [d for d in deltas if d.module is not tied_layer]
        elif tied_output == "untie":
            tied_layer.weight = nn.Parameter(tied_layer.weight.detach().clone(), requires_grad=False)
            config = getattr(model, "config", None)
            if config is not None:
                config.tie_word_embeddings = False
            report.untied = True

    with torch.no_grad():
        for d in deltas:
            target = getattr(d.module, d.param_name)
            target.add_(d.delta.to(device=target.device, dtype=target.dtype))
    report.merged = sorted({d.address for d in deltas})
    return report
