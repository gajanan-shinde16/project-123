"""Audio capture, log-Mel spectrogram extraction, and AST environmental sound detection."""

from modules.audio.ast_classifier import (
    ASTAudioClassifier,
    AudioClassificationResult,
    AudioEvent,
    AudioMonitor,
    SECURITY_AUDIOSET_MAP,
    compute_acoustic_activity,
)
from modules.audio.audio_capture import (
    AudioCapture,
    AudioChunk,
    AudioSourceConfig,
    list_clean_microphones,
    load_audio_file_chunks,
)
from modules.audio.spectrogram import compute_log_mel_spectrogram

__all__ = [
    "ASTAudioClassifier",
    "AudioCapture",
    "AudioChunk",
    "AudioClassificationResult",
    "AudioEvent",
    "AudioMonitor",
    "AudioSourceConfig",
    "SECURITY_AUDIOSET_MAP",
    "compute_acoustic_activity",
    "compute_log_mel_spectrogram",
    "list_clean_microphones",
    "load_audio_file_chunks",
]
