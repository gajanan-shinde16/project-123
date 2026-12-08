"""Pretrained Audio Spectrogram Transformer (AST) classifier and background audio monitor."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from modules.audio.audio_capture import AudioCapture, AudioChunk, AudioSourceConfig, compute_rms
from modules.common.config import AppConfig
from modules.common.device_profiler import EdgeProfiler, detect_compute_device
from modules.common.logger import get_logger

logger = get_logger("audio.ast_classifier")

# Explicit mapping from AudioSet (527-class ontology) to residential security sound categories.
# Categories not strongly supported or absent in a test dataset are never fabricated.
SECURITY_AUDIOSET_MAP: dict[str, tuple[str, ...]] = {
    "screaming": ("Screaming",),
    "shouting": ("Shout", "Yell", "Bellow", "Battle cry"),
    "glass_breaking": ("Glass", "Shatter", "Breaking"),
    "siren": (
        "Siren",
        "Civil defense siren",
        "Police car (siren)",
        "Ambulance (siren)",
        "Fire engine, fire truck (siren)",
    ),
    "alarm": (
        "Alarm",
        "Alarm clock",
        "Smoke detector, smoke alarm",
        "Fire alarm",
        "Buzzer",
        "Vehicle horn, car horn, honking",
    ),
    "gunshot": ("Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire", "Cap gun"),
}


@dataclass(frozen=True)
class AudioEvent:
    """Detected abnormal or notable environmental audio event."""

    timestamp: float
    category: str
    raw_label: str
    confidence: float
    rms_energy: float
    is_alert: bool


@dataclass
class AudioClassificationResult:
    """Output from classifying one audio window with AST."""

    timestamp: float
    top_predictions: list[dict[str, float | str]]
    detected_category: str
    raw_label: str
    confidence: float
    is_alert: bool
    rms_energy: float
    inference_ms: float
    runtime_backend: str
    source_label: str


class ASTAudioClassifier:
    """Pretrained Audio Spectrogram Transformer wrapper with security label mapping."""

    def __init__(
        self,
        model_id: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        runtime: str = "auto",
        device_preference: str = "auto",
        top_k: int = 5,
        default_threshold: float = 0.18,
        per_category_thresholds: dict[str, float] | None = None,
        min_rms_energy: float = 0.005,
    ) -> None:
        self.model_id = model_id
        self.requested_runtime = runtime.strip().lower()
        self.device = detect_compute_device(device_preference)
        self.top_k = max(1, int(top_k))
        self.default_threshold = float(default_threshold)
        self.per_category_thresholds = {
            k: float(v) for k, v in (per_category_thresholds or {}).items()
        }
        self.min_rms_energy = float(min_rms_energy)

        self._feature_extractor: Any = None
        self._model: Any = None
        self._id2label: dict[int, str] = {}
        self._label_to_category: dict[str, str] = {}
        for cat, labels in SECURITY_AUDIOSET_MAP.items():
            for lbl in labels:
                self._label_to_category[lbl.lower()] = cat
        self.active_runtime = "unloaded"

    @classmethod
    def from_config(cls, settings: dict[str, Any], model_cfg: dict[str, Any]) -> "ASTAudioClassifier":
        """Construct ASTAudioClassifier from YAML configs."""
        ast_cfg = model_cfg.get("audio_ast", {})
        audio_cfg = settings.get("audio", {})
        edge = settings.get("edge", {})
        return cls(
            model_id=str(ast_cfg.get("model_id", "MIT/ast-finetuned-audioset-10-10-0.4593")),
            runtime=str(ast_cfg.get("runtime", "auto")),
            device_preference=str(edge.get("device_preference", "auto")),
            top_k=int(ast_cfg.get("top_k", 5)),
            default_threshold=float(ast_cfg.get("default_confidence_threshold", 0.18)),
            per_category_thresholds=dict(ast_cfg.get("per_category_thresholds", {})),
            min_rms_energy=float(audio_cfg.get("min_rms_energy", 0.005)),
        )

    def load(self) -> None:
        """Load pretrained ASTFeatureExtractor and ASTForAudioClassification once."""
        if self._model is not None and self._feature_extractor is not None:
            return
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        logger.info("Loading AST model '%s' on device=%s ...", self.model_id, self.device)
        self._feature_extractor = ASTFeatureExtractor.from_pretrained(self.model_id)
        model = ASTForAudioClassification.from_pretrained(self.model_id)
        model.to(self.device)
        model.eval()

        if self.requested_runtime == "quantized_int8" and self.device == "cpu":
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
            self.active_runtime = "pytorch_int8"
        else:
            self.active_runtime = f"pytorch_{self.device}"

        self._model = model
        self._id2label = {int(k): str(v) for k, v in getattr(model.config, "id2label", {}).items()}
        logger.info("Loaded AST model (%d AudioSet classes, runtime=%s)", len(self._id2label), self.active_runtime)

    def map_label_to_category(self, raw_label: str) -> str:
        """Map an AudioSet class label to a security category or 'normal_environment'."""
        low = raw_label.strip().lower()
        if low in self._label_to_category:
            return self._label_to_category[low]
        for key, cat in self._label_to_category.items():
            if key in low:
                return cat
        return "normal_environment"

    def classify_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        timestamp: float | None = None,
        source_label: str = "audio",
        skip_silence_gate: bool = False,
    ) -> AudioClassificationResult:
        """Extract log-Mel AST inputs and classify environmental & security audio events."""
        ts = timestamp if timestamp is not None else time.time()
        audio = waveform.astype(np.float32, copy=False)
        rms = compute_rms(audio)

        if not skip_silence_gate and rms < self.min_rms_energy:
            return AudioClassificationResult(
                timestamp=ts,
                top_predictions=[{"label": "Silence / Low Ambient", "category": "normal_environment", "confidence": 1.0}],
                detected_category="normal_environment",
                raw_label="Silence / Low Ambient",
                confidence=1.0,
                is_alert=False,
                rms_energy=round(rms, 5),
                inference_ms=0.0,
                runtime_backend=self.active_runtime,
                source_label=source_label,
            )

        self.load()
        t0 = time.perf_counter()
        inputs = self._feature_extractor(
            audio,
            sampling_rate=sample_rate,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(self.device)
        with torch.no_grad():
            logits = self._model(input_values).logits[0]
            # AudioSet AST uses multi-label BCE logits; sigmoid preserves independent sound probs
            probs = torch.sigmoid(logits).cpu().numpy()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        top_indices = np.argsort(probs)[::-1][: max(self.top_k, 10)]
        top_preds: list[dict[str, float | str]] = []
        best_alert: tuple[str, str, float] | None = None

        for idx in top_indices:
            lbl = self._id2label.get(int(idx), f"class_{idx}")
            cat = self.map_label_to_category(lbl)
            prob = float(probs[int(idx)])
            if len(top_preds) < self.top_k:
                top_preds.append({"label": lbl, "category": cat, "confidence": round(prob, 4)})
            if cat != "normal_environment":
                thresh = self.per_category_thresholds.get(cat, self.default_threshold)
                if prob >= thresh and (best_alert is None or prob > best_alert[2]):
                    best_alert = (cat, lbl, prob)

        if best_alert is not None:
            det_cat, raw_lbl, conf = best_alert
            is_alert = True
        else:
            det_cat = "normal_environment"
            raw_lbl = str(top_preds[0]["label"]) if top_preds else "Unknown"
            conf = float(top_preds[0]["confidence"]) if top_preds else 0.0
            is_alert = False

        return AudioClassificationResult(
            timestamp=ts,
            top_predictions=top_preds,
            detected_category=det_cat,
            raw_label=raw_lbl,
            confidence=round(conf, 4),
            is_alert=is_alert,
            rms_energy=round(rms, 5),
            inference_ms=round(inference_ms, 2),
            runtime_backend=self.active_runtime,
            source_label=source_label,
        )

    def classify_chunk(self, chunk: AudioChunk, skip_silence_gate: bool = False) -> AudioClassificationResult:
        """Convenience wrapper around classify_waveform for AudioChunk objects."""
        return self.classify_waveform(
            waveform=chunk.waveform,
            sample_rate=chunk.sample_rate,
            timestamp=chunk.timestamp,
            source_label=chunk.source_label,
            skip_silence_gate=skip_silence_gate,
        )


class AudioMonitor:
    """Non-blocking background audio pipeline polling microphone windows into AST."""

    def __init__(
        self,
        capture: AudioCapture,
        classifier: ASTAudioClassifier,
        max_history: int = 200,
    ) -> None:
        self.capture = capture
        self.classifier = classifier
        self._profiler = EdgeProfiler()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_result: AudioClassificationResult | None = None
        self._latest_chunk: AudioChunk | None = None
        self._history: deque[AudioClassificationResult] = deque(maxlen=max_history)
        self._events: deque[AudioEvent] = deque(maxlen=max_history)

    @classmethod
    def from_app_config(cls, config: AppConfig) -> "AudioMonitor":
        """Build AudioMonitor directly from AppConfig."""
        src = AudioSourceConfig.from_settings(config.settings.get("audio", {}))
        cap = AudioCapture(src)
        clf = ASTAudioClassifier.from_config(config.settings, config.models)
        return cls(capture=cap, classifier=clf)

    def start(self) -> bool:
        """Load AST model, start microphone capture, and start inference loop."""
        if self._thread is not None and self._thread.is_alive():
            return True
        self.classifier.load()
        ok = self.capture.start()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="AudioMonitorThread", daemon=True)
        self._thread.start()
        return ok

    def stop(self) -> None:
        """Stop background audio monitoring and close microphone."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.capture.stop()

    def switch_microphone(self, device_index: int | None, device_name: str = "") -> bool:
        """Hot-swap inbuilt/external USB microphone while running."""
        return self.capture.switch_device(device_index=device_index, device_name=device_name)

    def get_latest(self) -> AudioClassificationResult | None:
        """Return latest audio classification result."""
        with self._lock:
            return self._latest_result

    def get_latest_waveform(self) -> np.ndarray | None:
        """Return latest raw mono waveform for spectrogram/waveform visualization."""
        with self._lock:
            return None if self._latest_chunk is None else self._latest_chunk.waveform.copy()

    def get_history(self, limit: int = 50) -> list[AudioClassificationResult]:
        """Return recent classification history."""
        with self._lock:
            return list(self._history)[-limit:]

    def get_events(self, limit: int = 50) -> list[AudioEvent]:
        """Return recent alert-worthy audio events."""
        with self._lock:
            return list(self._events)[-limit:]

    def get_status(self) -> dict[str, Any]:
        """Return microphone connection status, runtime, and peak memory."""
        with self._lock:
            hist = list(self._history)
        lats = [h.inference_ms for h in hist if h.inference_ms > 0]
        return {
            "status": self.capture.status,
            "error": self.capture.last_error,
            "runtime_backend": self.classifier.active_runtime,
            "windows_processed": len(hist),
            "avg_inference_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
            "peak_rss_mb": self._profiler.peak_rss_mb,
        }

    def _loop(self) -> None:
        hop = max(0.3, float(self.capture.config.hop_seconds))
        while not self._stop_event.is_set():
            chunk = self.capture.read_window()
            if chunk is not None:
                res = self.classifier.classify_chunk(chunk)
                self._profiler.sample()
                with self._lock:
                    self._latest_chunk = chunk
                    self._latest_result = res
                    self._history.append(res)
                    if res.is_alert:
                        self._events.append(
                            AudioEvent(
                                timestamp=res.timestamp,
                                category=res.detected_category,
                                raw_label=res.raw_label,
                                confidence=res.confidence,
                                rms_energy=res.rms_energy,
                                is_alert=True,
                            )
                        )
            self._stop_event.wait(hop)
