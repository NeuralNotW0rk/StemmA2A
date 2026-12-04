import torch
import torch.nn.functional as F

from ..base import SyncOperation
from ..registry import register
from param_graph.elements.artifacts.audio_element import Audio
from param_graph.elements.base_elements import Asset
from utils.audio import load_audio
from utils.uid import XXH3_64

LENGTH_MODES = ("longest", "shortest")
LEVEL_MODES = ("sum", "average", "sum_safe")


def mix_tensors(
    tensors: list[torch.Tensor], length: str, level: str, gains_db: list[float] | None = None
) -> torch.Tensor:
    """Overlays [channels, time] tensors that start together into one [channels, time] tensor,
    each scaled by its gain in dB first."""
    if len(tensors) < 2:
        raise ValueError(f"Mix needs at least 2 sources, got {len(tensors)}.")
    if gains_db is None:
        gains_db = [0.0] * len(tensors)
    if len(gains_db) != len(tensors):
        raise ValueError(f"Got {len(gains_db)} gains for {len(tensors)} sources.")
    if length not in LENGTH_MODES:
        raise ValueError(f"Unknown length mode '{length}'; expected one of {LENGTH_MODES}.")
    if level not in LEVEL_MODES:
        raise ValueError(f"Unknown level mode '{level}'; expected one of {LEVEL_MODES}.")

    lengths = [t.shape[-1] for t in tensors]
    target = max(lengths) if length == "longest" else min(lengths)
    aligned = [F.pad(t, (0, target - t.shape[-1])) if t.shape[-1] < target else t[..., :target] for t in tensors]
    mixed = sum(t * (10.0 ** (g / 20.0)) for t, g in zip(aligned, gains_db))

    if level == "average":
        mixed = mixed / len(tensors)
    elif level == "sum_safe":
        peak = mixed.abs().max()
        if peak > 1.0:
            mixed = mixed / peak
    return mixed


@register
class MixOperation(SyncOperation):
    @property
    def name(self) -> str:
        return "mix"

    @property
    def description(self) -> str:
        return "Overlays several audio sources into one."

    def execute(self, **kwargs) -> list[tuple[Audio, torch.Tensor]]:
        sources: list[Audio] = kwargs.get("sources_elements") or []
        gains_db: list[float] = kwargs.get("sources_strengths") or [0.0] * len(sources)
        length = kwargs.get("length", "longest")
        level = kwargs.get("level", "sum")
        device = kwargs.get("device", "cpu")
        sample_rate = kwargs.get("sample_rate", 48000)

        for source in sources:
            if not isinstance(source, Audio):
                raise ValueError(f"Node '{source.id}' is not an audio artifact and can't be mixed.")

        tensors = [load_audio(device, source.file.path, sample_rate) for source in sources]
        mixed = mix_tensors(tensors, length, level, gains_db)

        content_uid = XXH3_64().from_tensor(mixed)
        artifact = Audio(
            id=content_uid,
            name=f"mix_{len(sources)}",
            file=Asset(path="", uid=content_uid, extension=".wav"),
            sample_rate=sample_rate,
            duration=float(mixed.shape[-1]) / sample_rate,
            context={
                "operation": self.name,
                "params": {"length": length, "level": level, "gains_db": gains_db},
                "source_ids": [source.id for source in sources],
            },
        )
        return [(artifact, mixed)]
