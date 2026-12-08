"""Pretrained Audio Spectrogram Transformer (AST) classifier and background audio monitor."""

from __future__ import annotations

import multiprocessing
import os
import queue as py_queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil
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


def compute_acoustic_activity(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    frame_samples: int = 512,
    hop_samples: int = 256,
) -> dict[str, float]:
    """Compute <1ms time/spectral transient descriptors to gate steady ambient noise before AST."""
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.size == 0:
        return {"rms": 0.0, "peak": 0.0, "crest": 0.0, "burst": 0.0, "hf_ratio": 0.0}
    rms = compute_rms(audio)
    peak = float(np.max(np.abs(audio)))
    crest = peak / max(rms, 1e-6)
    if audio.size < frame_samples:
        return {"rms": rms, "peak": peak, "crest": crest, "burst": 1.0 if rms > 0 else 0.0, "hf_ratio": 0.0}

    n_frames = 1 + (audio.size - frame_samples) // hop_samples
    stride = audio.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        audio,
        shape=(n_frames, frame_samples),
        strides=(hop_samples * stride, stride),
    )
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    med_rms = max(float(np.median(frame_rms)), 1e-6)
    burst = float(np.max(frame_rms)) / med_rms

    window = np.hanning(frame_samples).astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * window, axis=1))
    freqs = np.fft.rfftfreq(frame_samples, d=1.0 / max(1, sample_rate))
    hf_mask = freqs >= 1500.0
    total_e = float(np.sum(np.square(mag))) + 1e-9
    hf_e = float(np.sum(np.square(mag[:, hf_mask]))) if np.any(hf_mask) else 0.0
    return {
        "rms": rms,
        "peak": peak,
        "crest": crest,
        "burst": burst,
        "hf_ratio": hf_e / total_e,
    }


def _ast_worker_main(
    clf_kwargs: dict[str, Any],
    req_queue: Any,
    res_queue: Any,
    ready_event: Any,
    stop_event: Any,
) -> None:
    """Isolated child process hosting AST weights with 1 CPU thread so live video avoids GIL stalls."""
    for env_key, env_val in (
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
        ("KMP_BLOCKTIME", "0"),
    ):
        os.environ[env_key] = env_val
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    clf = ASTAudioClassifier(**clf_kwargs)
    try:
        clf.load()
    except Exception as exc:
        res_queue.put(("__init_error__", str(exc)))
        ready_event.set()
        return
    ready_event.set()

    while not stop_event.is_set():
        try:
            item = req_queue.get(timeout=0.2)
        except py_queue.Empty:
            continue
        if item is None:
            break
        job_id, waveform, sample_rate, timestamp, source_label, skip_silence, skip_prefilter = item
        try:
            out = clf.classify_waveform(
                waveform=waveform,
                sample_rate=sample_rate,
                timestamp=timestamp,
                source_label=source_label,
                skip_silence_gate=skip_silence,
                skip_acoustic_prefilter=skip_prefilter,
            )
            res_queue.put((job_id, out))
        except Exception as exc:
            res_queue.put((job_id, exc))


class _AudioProcessWorker:
    """Lifecycle manager for the spawned AST inference worker process."""

    def __init__(self, clf: "ASTAudioClassifier") -> None:
        self._clf_kwargs: dict[str, Any] = {
            "model_id": clf.model_id,
            "runtime": clf.requested_runtime,
            "device_preference": clf.device,
            "top_k": clf.top_k,
            "default_threshold": clf.default_threshold,
            "per_category_thresholds": dict(clf.per_category_thresholds),
            "min_rms_energy": clf.min_rms_energy,
            "acoustic_prefilter": clf.acoustic_prefilter,
            "prefilter_high_rms": clf.prefilter_high_rms,
            "prefilter_min_peak": clf.prefilter_min_peak,
            "prefilter_min_crest": clf.prefilter_min_crest,
            "prefilter_min_burst": clf.prefilter_min_burst,
            "prefilter_min_hf_ratio": clf.prefilter_min_hf_ratio,
        }
        self._ctx = multiprocessing.get_context("spawn")
        self._req_q: Any = None
        self._res_q: Any = None
        self._ready_ev: Any = None
        self._stop_ev: Any = None
        self._proc: Any = None
        self._job_counter = 0
        self._rpc_lock = threading.Lock()
        self.init_error: str | None = None

    @property
    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def start(self) -> None:
        if self.is_alive:
            return
        self._req_q = self._ctx.Queue(maxsize=2)
        self._res_q = self._ctx.Queue(maxsize=4)
        self._ready_ev = self._ctx.Event()
        self._stop_ev = self._ctx.Event()
        self.init_error = None
        self._proc = self._ctx.Process(
            target=_ast_worker_main,
            args=(self._clf_kwargs, self._req_q, self._res_q, self._ready_ev, self._stop_ev),
            name="ASTAudioWorker",
            daemon=True,
        )
        self._proc.start()

    def classify(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        timestamp: float,
        source_label: str,
        skip_silence_gate: bool = False,
        skip_acoustic_prefilter: bool = False,
        timeout_sec: float = 20.0,
    ) -> AudioClassificationResult:
        with self._rpc_lock:
            if not self.is_alive:
                raise RuntimeError("Audio worker process is not running.")
            self._ready_ev.wait(timeout=timeout_sec)
            while True:
                try:
                    old = self._res_q.get_nowait()
                    if isinstance(old, tuple) and old[0] == "__init_error__":
                        self.init_error = str(old[1])
                except py_queue.Empty:
                    break
            if self.init_error:
                raise RuntimeError(self.init_error)

            self._job_counter += 1
            job_id = self._job_counter
            self._req_q.put((job_id, waveform, sample_rate, timestamp, source_label, skip_silence_gate, skip_acoustic_prefilter))
            deadline = time.perf_counter() + timeout_sec
            while time.perf_counter() < deadline:
                if self._stop_ev is not None and self._stop_ev.is_set():
                    raise RuntimeError("Audio worker stopped during inference.")
                try:
                    rid, payload = self._res_q.get(timeout=0.2)
                except py_queue.Empty:
                    if not self.is_alive:
                        raise RuntimeError("Audio worker terminated unexpectedly.")
                    continue
                if rid == "__init_error__":
                    self.init_error = str(payload)
                    raise RuntimeError(self.init_error)
                if rid != job_id:
                    continue
                if isinstance(payload, Exception):
                    raise payload
                return payload
            raise TimeoutError("Timed out waiting for AST worker response.")

    def stop(self) -> None:
        if self._stop_ev is not None:
            self._stop_ev.set()
        if self._req_q is not None:
            try:
                self._req_q.put_nowait(None)
            except Exception:
                pass
        if self._proc is not None:
            self._proc.join(timeout=2.5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
            self._proc = None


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
        acoustic_prefilter: bool = True,
        prefilter_high_rms: float = 0.030,
        prefilter_min_peak: float = 0.12,
        prefilter_min_crest: float = 5.0,
        prefilter_min_burst: float = 2.2,
        prefilter_min_hf_ratio: float = 0.45,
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
        self.acoustic_prefilter = bool(acoustic_prefilter)
        self.prefilter_high_rms = float(prefilter_high_rms)
        self.prefilter_min_peak = float(prefilter_min_peak)
        self.prefilter_min_crest = float(prefilter_min_crest)
        self.prefilter_min_burst = float(prefilter_min_burst)
        self.prefilter_min_hf_ratio = float(prefilter_min_hf_ratio)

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
            acoustic_prefilter=bool(ast_cfg.get("acoustic_prefilter", True)),
            prefilter_high_rms=float(ast_cfg.get("prefilter_high_rms", 0.030)),
            prefilter_min_peak=float(ast_cfg.get("prefilter_min_peak", 0.12)),
            prefilter_min_crest=float(ast_cfg.get("prefilter_min_crest", 5.0)),
            prefilter_min_burst=float(ast_cfg.get("prefilter_min_burst", 2.2)),
            prefilter_min_hf_ratio=float(ast_cfg.get("prefilter_min_hf_ratio", 0.45)),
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

    def passes_acoustic_prefilter(self, waveform: np.ndarray, sample_rate: int = 16000) -> tuple[bool, float, str]:
        """Return (should_run_ast, rms, reason) in <1ms using RMS + burst/crest/high-band cues."""
        stats = compute_acoustic_activity(waveform, sample_rate=sample_rate)
        rms = stats["rms"]
        if rms < self.min_rms_energy:
            return False, rms, "Silence / Low Ambient"
        if not self.acoustic_prefilter:
            return True, rms, "active"
        if (
            rms >= self.prefilter_high_rms
            or stats["peak"] >= self.prefilter_min_peak
            or stats["crest"] >= self.prefilter_min_crest
            or stats["burst"] >= self.prefilter_min_burst
            or stats["hf_ratio"] >= self.prefilter_min_hf_ratio
        ):
            return True, rms, "transient_or_loud"
        return False, rms, "Steady Ambient (Pre-Filtered)"

    def classify_waveform(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16000,
        timestamp: float | None = None,
        source_label: str = "audio",
        skip_silence_gate: bool = False,
        skip_acoustic_prefilter: bool = False,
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

        if not skip_silence_gate and not skip_acoustic_prefilter and self.acoustic_prefilter:
            should_run, rms, reason = self.passes_acoustic_prefilter(audio, sample_rate=sample_rate)
            if not should_run:
                return AudioClassificationResult(
                    timestamp=ts,
                    top_predictions=[{"label": reason, "category": "normal_environment", "confidence": 1.0}],
                    detected_category="normal_environment",
                    raw_label=reason,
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

    def classify_chunk(
        self,
        chunk: AudioChunk,
        skip_silence_gate: bool = False,
        skip_acoustic_prefilter: bool = False,
    ) -> AudioClassificationResult:
        """Convenience wrapper around classify_waveform for AudioChunk objects."""
        return self.classify_waveform(
            waveform=chunk.waveform,
            sample_rate=chunk.sample_rate,
            timestamp=chunk.timestamp,
            source_label=chunk.source_label,
            skip_silence_gate=skip_silence_gate,
            skip_acoustic_prefilter=skip_acoustic_prefilter,
        )


class AudioMonitor:
    """Non-blocking background audio pipeline polling microphone windows into AST."""

    def __init__(
        self,
        capture: AudioCapture,
        classifier: ASTAudioClassifier,
        max_history: int = 200,
        execution_mode: str = "auto",
    ) -> None:
        self.capture = capture
        self.classifier = classifier
        self.requested_execution_mode = execution_mode.strip().lower()
        self.active_execution_mode = "thread"
        self._worker: _AudioProcessWorker | None = None
        self._profiler = EdgeProfiler()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_result: AudioClassificationResult | None = None
        self._latest_chunk: AudioChunk | None = None
        self._history: deque[AudioClassificationResult] = deque(maxlen=max_history)
        self._events: deque[AudioEvent] = deque(maxlen=max_history)
        self._prefilter_skipped_count = 0

    @classmethod
    def from_app_config(cls, config: AppConfig) -> "AudioMonitor":
        """Build AudioMonitor directly from AppConfig."""
        src = AudioSourceConfig.from_settings(config.settings.get("audio", {}))
        clf = ASTAudioClassifier.from_config(config.settings, config.models)
        exec_mode = str(config.models.get("audio_ast", {}).get("execution_mode", "auto"))
        return cls(capture=AudioCapture(src), classifier=clf, execution_mode=exec_mode)

    def _resolve_execution_mode(self) -> str:
        req = self.requested_execution_mode
        if req in {"thread", "multiprocess"}:
            return req
        total_gb = psutil.virtual_memory().total / (1024**3)
        return "multiprocess" if total_gb >= 10.0 else "thread"

    def start(self) -> bool:
        """Start microphone capture and AST inference loop (thread or isolated child process)."""
        if self._thread is not None and self._thread.is_alive():
            return True
        self.active_execution_mode = self._resolve_execution_mode()
        if self.active_execution_mode == "multiprocess":
            try:
                self._worker = _AudioProcessWorker(self.classifier)
                self._worker.start()
                logger.info("Started isolated AST worker process (PID avoiding main GIL contention).")
            except Exception as exc:
                logger.warning("Multiprocess audio worker unavailable (%s); falling back to thread mode.", exc)
                self._worker = None
                self.active_execution_mode = "thread"
        if self.active_execution_mode == "thread":
            self.classifier.load()

        ok = self.capture.start()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="AudioMonitorThread", daemon=True)
        self._thread.start()
        return ok

    def stop(self) -> None:
        """Stop background audio monitoring, isolated worker, and close microphone."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self.capture.stop()

    def classify_chunk(
        self,
        chunk: AudioChunk,
        skip_silence_gate: bool = False,
        skip_acoustic_prefilter: bool = False,
    ) -> AudioClassificationResult:
        """Route classification through isolated worker if active, otherwise in-process classifier."""
        if not skip_silence_gate and not skip_acoustic_prefilter:
            should_run, rms, reason = self.classifier.passes_acoustic_prefilter(chunk.waveform, chunk.sample_rate)
            if not should_run:
                self._prefilter_skipped_count += 1
                backend_label = (
                    f"{self.classifier.requested_runtime}_worker"
                    if self.active_execution_mode == "multiprocess"
                    else self.classifier.active_runtime
                )
                return AudioClassificationResult(
                    timestamp=chunk.timestamp,
                    top_predictions=[{"label": reason, "category": "normal_environment", "confidence": 1.0}],
                    detected_category="normal_environment",
                    raw_label=reason,
                    confidence=1.0,
                    is_alert=False,
                    rms_energy=round(rms, 5),
                    inference_ms=0.0,
                    runtime_backend=backend_label,
                    source_label=chunk.source_label,
                )

        if self._worker is not None and self._worker.is_alive:
            return self._worker.classify(
                waveform=chunk.waveform,
                sample_rate=chunk.sample_rate,
                timestamp=chunk.timestamp,
                source_label=chunk.source_label,
                skip_silence_gate=skip_silence_gate,
                skip_acoustic_prefilter=skip_acoustic_prefilter,
            )
        return self.classifier.classify_chunk(
            chunk,
            skip_silence_gate=skip_silence_gate,
            skip_acoustic_prefilter=skip_acoustic_prefilter,
        )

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
        """Return microphone connection status, execution mode, runtime, and peak memory."""
        with self._lock:
            hist = list(self._history)
        lats = [h.inference_ms for h in hist if h.inference_ms > 0]
        backend = (
            hist[-1].runtime_backend
            if hist
            else (f"{self.classifier.requested_runtime}_worker" if self.active_execution_mode == "multiprocess" else self.classifier.active_runtime)
        )
        return {
            "status": self.capture.status,
            "error": self.capture.last_error,
            "execution_mode": self.active_execution_mode,
            "runtime_backend": backend,
            "windows_processed": len(hist),
            "prefilter_skipped": self._prefilter_skipped_count,
            "avg_inference_ms": round(float(np.mean(lats)), 2) if lats else 0.0,
            "peak_rss_mb": self._profiler.peak_rss_mb,
        }

    def _loop(self) -> None:
        hop = max(0.3, float(self.capture.config.hop_seconds))
        while not self._stop_event.is_set():
            chunk = self.capture.read_window()
            if chunk is not None:
                try:
                    res = self.classify_chunk(chunk)
                except Exception as exc:
                    logger.warning("AST worker classification failed (%s); falling back in-thread.", exc)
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
