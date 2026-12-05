# backend/utils/audio.py
import io
from pathlib import Path
from typing import Union
import soundfile as sf
import torch
import torchaudio

def load_audio(device, audio_path: Union[str, Path], sample_rate: int):
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise RuntimeError(f"Audio file not found: {audio_path}")

    audio, file_sample_rate = torchaudio.load(audio_path)
    
    audio = audio.to(device)

    # if mono, convert to stereo
    if audio.shape[0] == 1:
        audio = audio.repeat(2, 1)

    if file_sample_rate != sample_rate:
        resample = torchaudio.transforms.Resample(file_sample_rate, sample_rate).to(device)
        audio = resample(audio)

    return audio


# Audio is written as 32-bit float so that saving between operations is lossless:
# no clipping above full scale and no 16-bit quantization. soundfile's WAV default
# is PCM_16, so the subtype must be passed explicitly.
DEFAULT_SUBTYPE = "FLOAT"


def _require_float(tensor: torch.Tensor) -> None:
    """Integer samples written as FLOAT keep their raw magnitude (e.g. 32767), so reject them."""
    if not tensor.is_floating_point():
        raise TypeError(
            f"Audio tensors must be floating point in [-1, 1]; got {tensor.dtype}. "
            "Convert integer PCM to float before saving."
        )


def save_audio_to_buffer(
    tensor: torch.Tensor, sample_rate: int, format: str = "wav", subtype: str = DEFAULT_SUBTYPE
) -> io.BytesIO:
    """Saves a torch tensor [channels, time] to a BytesIO buffer using soundfile."""
    _require_float(tensor)
    buffer = io.BytesIO()
    # Move to CPU, detach, and convert to numpy
    data = tensor.detach().cpu().numpy()
    # Soundfile expects shape [time, channels]
    if data.ndim == 2:
        data = data.T
    sf.write(buffer, data, sample_rate, format=format.upper(), subtype=subtype)
    buffer.seek(0)
    return buffer


def save_audio(
    tensor: torch.Tensor,
    filepath: Union[str, Path],
    sample_rate: int,
    format: str = "wav",
    subtype: str = DEFAULT_SUBTYPE,
) -> None:
    """Saves a torch tensor [channels, time] directly to a file path using soundfile."""
    _require_float(tensor)
    # Move to CPU, detach, and convert to numpy
    data = tensor.detach().cpu().numpy()
    # Soundfile expects shape [time, channels]
    if data.ndim == 2:
        data = data.T
    with open(filepath, 'wb') as f:
        sf.write(f, data, sample_rate, format=format.upper(), subtype=subtype)

