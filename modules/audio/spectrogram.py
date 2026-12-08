"""Log-Mel spectrogram extraction for AST feature inspection and dashboard visualization."""

from __future__ import annotations

import librosa
import numpy as np


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_mels: int = 128,
    n_fft: int = 400,
    hop_length: int = 160,
    fmin: float = 20.0,
    fmax: float | None = 8000.0,
) -> np.ndarray:
    """Compute a normalized (n_mels, frames) log-Mel spectrogram in dB."""
    if waveform.size == 0:
        return np.zeros((n_mels, 1), dtype=np.float32)
    audio = waveform.astype(np.float32, copy=False)
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.astype(np.float32)
