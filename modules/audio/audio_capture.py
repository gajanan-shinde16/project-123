"""Switchable microphone capture (inbuilt/USB) and audio file windowing."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

from modules.common.device_profiler import enumerate_audio_input_devices
from modules.common.logger import get_logger

logger = get_logger("audio.capture")

_LOOPBACK_KEYWORDS = ("pc speaker", "stereo mix", "what u hear", "loopback", "output")


@dataclass(frozen=True)
class AudioSourceConfig:
    """Configuration for live microphone capture or audio file analysis."""

    mode: str = "microphone"  # microphone | audio_file
    device_index: int | None = None
    device_name: str = ""
    audio_file_path: str = ""
    sample_rate: int = 16000
    channels: int = 1
    window_seconds: float = 3.0
    hop_seconds: float = 1.5
    min_rms_energy: float = 0.005

    @classmethod
    def from_settings(cls, audio_cfg: dict[str, Any]) -> "AudioSourceConfig":
        """Create AudioSourceConfig from config/settings.yaml `audio` mapping."""
        raw_idx = audio_cfg.get("input_device_index", None)
        return cls(
            mode="microphone",
            device_index=int(raw_idx) if raw_idx is not None else None,
            device_name=str(audio_cfg.get("input_device_name", "")),
            sample_rate=int(audio_cfg.get("sample_rate", 16000)),
            channels=int(audio_cfg.get("channels", 1)),
            window_seconds=float(audio_cfg.get("window_seconds", 3.0)),
            hop_seconds=float(audio_cfg.get("hop_seconds", 1.5)),
            min_rms_energy=float(audio_cfg.get("min_rms_energy", 0.005)),
        )


@dataclass
class AudioChunk:
    """Timestamped mono float32 audio window normalized to [-1, 1]."""

    waveform: np.ndarray
    sample_rate: int
    timestamp: float
    rms_energy: float
    source_label: str


def list_clean_microphones(include_loopback: bool = False) -> list[dict[str, Any]]:
    """Return user-friendly microphone entries suitable for switching inbuilt vs USB mics."""
    raw = enumerate_audio_input_devices()
    cleaned: list[dict[str, Any]] = []
    for dev in raw:
        name_low = dev["name"].lower()
        if not include_loopback and any(k in name_low for k in _LOOPBACK_KEYWORDS):
            continue
        cleaned.append(
            {
                **dev,
                "label": f"[{dev['host_api']}] {dev['name']} (idx={dev['index']})",
            }
        )
    return cleaned


def resample_audio(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio accurately using polyphase filtering."""
    if orig_sr == target_sr or len(waveform) == 0:
        return waveform.astype(np.float32, copy=False)
    factor = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // factor
    down = int(orig_sr) // factor
    out = resample_poly(waveform.astype(np.float32), up, down)
    return out.astype(np.float32, copy=False)


def compute_rms(waveform: np.ndarray) -> float:
    """Compute root-mean-square signal energy."""
    if waveform.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))


def load_audio_file_chunks(
    file_path: str | Path,
    target_sr: int = 16000,
    window_seconds: float = 3.0,
    hop_seconds: float = 1.5,
) -> list[AudioChunk]:
    """Load an audio file (WAV/FLAC/OGG/MP3 via soundfile/librosa) into sliding windows."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        audio, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        audio = resample_audio(audio, int(orig_sr), target_sr)
    except Exception:
        import librosa

        audio, _ = librosa.load(str(path), sr=target_sr, mono=True)
        audio = audio.astype(np.float32, copy=False)

    win_len = max(1, int(round(window_seconds * target_sr)))
    hop_len = max(1, int(round(hop_seconds * target_sr)))
    chunks: list[AudioChunk] = []

    if len(audio) <= win_len:
        padded = np.pad(audio, (0, max(0, win_len - len(audio))))
        chunks.append(
            AudioChunk(
                waveform=padded,
                sample_rate=target_sr,
                timestamp=0.0,
                rms_energy=round(compute_rms(padded), 5),
                source_label=path.name,
            )
        )
        return chunks

    for start in range(0, len(audio) - win_len + 1, hop_len):
        segment = audio[start : start + win_len]
        chunks.append(
            AudioChunk(
                waveform=segment.astype(np.float32, copy=False),
                sample_rate=target_sr,
                timestamp=round(start / target_sr, 3),
                rms_energy=round(compute_rms(segment), 5),
                source_label=path.name,
            )
        )
    return chunks


class AudioCapture:
    """Thread-safe rolling microphone capture supporting live inbuilt/USB device switching."""

    def __init__(self, config: AudioSourceConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._stream: sd.InputStream | None = None
        self._active_sr = int(config.sample_rate)
        self._active_label = "uninitialized"
        self._ring_max_samples = max(1, int(round(config.window_seconds * config.sample_rate)))
        self._ring: deque[float] = deque(maxlen=self._ring_max_samples)
        self.status = "initialized"
        self.last_error: str | None = None

    def _resolve_device_index(self) -> tuple[int | None, str]:
        devices = enumerate_audio_input_devices()
        if self.config.device_index is not None:
            for d in devices:
                if d["index"] == self.config.device_index:
                    return d["index"], d["name"]
        if self.config.device_name:
            needle = self.config.device_name.lower()
            for d in devices:
                if needle in d["name"].lower():
                    return d["index"], d["name"]
        for d in devices:
            if d["is_default"]:
                return d["index"], d["name"]
        return (devices[0]["index"], devices[0]["name"]) if devices else (None, "default")

    def start(self) -> bool:
        """Open the selected microphone InputStream with native sample-rate fallback."""
        self.stop()
        dev_idx, dev_name = self._resolve_device_index()
        self._active_label = f"{dev_name} (idx={dev_idx})"
        target_sr = int(self.config.sample_rate)

        candidate_rates = [target_sr]
        if dev_idx is not None:
            try:
                dev_info = sd.query_devices(dev_idx)
                native_sr = int(dev_info.get("default_samplerate", target_sr))
                if native_sr not in candidate_rates:
                    candidate_rates.append(native_sr)
            except Exception:
                pass

        for sr in candidate_rates:
            try:
                self._active_sr = sr
                self._ring_max_samples = max(1, int(round(self.config.window_seconds * sr)))
                with self._lock:
                    self._ring = deque(maxlen=self._ring_max_samples)

                stream = sd.InputStream(
                    device=dev_idx,
                    channels=self.config.channels,
                    samplerate=sr,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                stream.start()
                self._stream = stream
                self.status = "connected"
                self.last_error = None
                logger.info("Opened audio input %s at %d Hz", self._active_label, sr)
                return True
            except Exception as exc:
                self.last_error = str(exc)
                logger.debug("Audio open failed at %d Hz on %s: %s", sr, self._active_label, exc)

        self.status = "disconnected"
        logger.warning("Unable to open microphone %s: %s", self._active_label, self.last_error)
        return False

    def stop(self) -> None:
        """Stop and close the active sounddevice InputStream."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self.status == "connected":
            self.status = "stopped"

    def switch_device(self, device_index: int | None, device_name: str = "") -> bool:
        """Switch between inbuilt and external USB microphones safely."""
        self.config = AudioSourceConfig(
            mode="microphone",
            device_index=device_index,
            device_name=device_name,
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
            window_seconds=self.config.window_seconds,
            hop_seconds=self.config.hop_seconds,
            min_rms_energy=self.config.min_rms_energy,
        )
        return self.start()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        if status:
            logger.debug("Audio callback status: %s", status)
        mono = indata[:, 0] if indata.ndim > 1 else indata
        with self._lock:
            self._ring.extend(mono.tolist())

    def read_window(self, min_fill_ratio: float = 0.5) -> AudioChunk | None:
        """Return latest rolling audio window resampled to `config.sample_rate`."""
        with self._lock:
            if len(self._ring) < int(self._ring_max_samples * min_fill_ratio):
                return None
            raw = np.array(self._ring, dtype=np.float32)

        if len(raw) < self._ring_max_samples:
            raw = np.pad(raw, (self._ring_max_samples - len(raw), 0))
        resampled = resample_audio(raw, self._active_sr, self.config.sample_rate)
        target_len = int(round(self.config.window_seconds * self.config.sample_rate))
        if len(resampled) > target_len:
            resampled = resampled[-target_len:]
        elif len(resampled) < target_len:
            resampled = np.pad(resampled, (target_len - len(resampled), 0))

        return AudioChunk(
            waveform=resampled,
            sample_rate=self.config.sample_rate,
            timestamp=time.time(),
            rms_energy=round(compute_rms(resampled), 5),
            source_label=self._active_label,
        )
