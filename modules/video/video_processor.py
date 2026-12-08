"""Threaded video processing orchestrator combining capture, YOLO tracking, and profiling."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from modules.common.config import AppConfig
from modules.common.device_profiler import DeviceTelemetry, EdgeProfiler
from modules.common.logger import get_logger
from modules.video.camera import ThreadedVideoCapture, VideoSourceConfig
from modules.video.object_detection import DetectionResult, YoloObjectDetector, ZoneIntrusionEvent

if TYPE_CHECKING:
    from modules.temporal.anomaly_detector import TemporalAnalysisResult, TemporalAnomalyDetector

logger = get_logger("video.processor")


@dataclass
class ProcessedFrameResult:
    """Latest processed frame bundle exposed to downstream modules and dashboard."""

    timestamp: float
    frame_id: int
    raw_frame: np.ndarray
    annotated_frame: np.ndarray
    detection_result: DetectionResult
    fps: float
    pipeline_ms: float
    telemetry: DeviceTelemetry | None
    stream_status: str
    stream_error: str | None = None
    temporal_result: TemporalAnalysisResult | None = None


class VideoProcessor:
    """Non-blocking background video pipeline with switchable inputs and edge metrics."""

    def __init__(
        self,
        source_config: VideoSourceConfig,
        detector: YoloObjectDetector,
        frame_skip: int = 1,
        max_history: int = 200,
        temporal_detector: TemporalAnomalyDetector | None = None,
    ) -> None:
        self._capture = ThreadedVideoCapture(source_config)
        self.detector = detector
        self.temporal_detector = temporal_detector
        self.frame_skip = max(1, int(frame_skip))
        self._profiler = EdgeProfiler()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_result: ProcessedFrameResult | None = None
        self._recent_zone_events: deque[ZoneIntrusionEvent] = deque(maxlen=max_history)
        self._fps_timestamps: deque[float] = deque(maxlen=30)
        self._latency_history_ms: deque[float] = deque(maxlen=max_history)
        self._last_processed_frame_id = -1

    @classmethod
    def from_app_config(cls, config: AppConfig, enable_temporal: bool = False) -> "VideoProcessor":
        """Create a VideoProcessor directly from loaded AppConfig."""
        src_cfg = VideoSourceConfig.from_settings(config.settings.get("video", {}))
        detector = YoloObjectDetector.from_config(config.settings, config.models, config.project_root)
        frame_skip = int(config.settings.get("video", {}).get("frame_skip", 1))
        temporal = None
        if enable_temporal:
            from modules.temporal.anomaly_detector import TemporalAnomalyDetector

            temporal = TemporalAnomalyDetector.from_config(config.settings, config.models, config.project_root)
            temporal.convlstm_enabled = bool(config.models.get("temporal", {}).get("convlstm_live_enabled", False))
        return cls(
            source_config=src_cfg,
            detector=detector,
            frame_skip=frame_skip,
            temporal_detector=temporal,
        )

    def start(self) -> None:
        """Load YOLO model and start capture + inference threads."""
        if self._thread is not None and self._thread.is_alive():
            return
        self.detector.load()
        if self.temporal_detector is not None:
            self.temporal_detector.load_convlstm()
            if self.temporal_detector.pose_analyzer is not None and self.temporal_detector.pose_analyzer.enabled:
                self.temporal_detector.pose_analyzer.load()
        self._stop_event.clear()
        self._capture.start()
        self._thread = threading.Thread(target=self._process_loop, name="VideoProcessorThread", daemon=True)
        self._thread.start()
        logger.info("VideoProcessor started (frame_skip=%d)", self.frame_skip)

    def stop(self) -> None:
        """Stop capture and processing threads cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._capture.stop()
        logger.info("VideoProcessor stopped.")

    def switch_source(self, new_config: VideoSourceConfig) -> None:
        """Switch between inbuilt/USB webcams, video files, or RTSP streams on the fly."""
        self.detector.reset_tracking_state()
        if self.temporal_detector is not None:
            self.temporal_detector.reset()
        with self._lock:
            self._last_processed_frame_id = -1
            self._fps_timestamps.clear()
        self._capture.switch_source(new_config)
        logger.info("Switched video source to type=%s index=%s", new_config.source_type, new_config.camera_index)

    def set_frame_skip(self, frame_skip: int) -> None:
        """Update YOLO frame skip factor dynamically without restarting camera capture."""
        self.frame_skip = max(1, int(frame_skip))

    def get_latest(self) -> ProcessedFrameResult | None:
        """Return the latest processed frame snapshot in a thread-safe manner."""
        with self._lock:
            return self._latest_result

    def get_status(self) -> dict[str, Any]:
        """Return capture status, rolling FPS, and latency statistics."""
        with self._lock:
            lat = list(self._latency_history_ms)
            fps = self._compute_fps_unlocked()
            zone_events = list(self._recent_zone_events)
        avg_lat = float(np.mean(lat)) if lat else 0.0
        return {
            "stream_status": self._capture.status,
            "stream_error": self._capture.last_error,
            "runtime_backend": self.detector.active_runtime,
            "fps": round(fps, 2),
            "avg_inference_ms": round(avg_lat, 2),
            "recent_zone_events": len(zone_events),
            "peak_rss_mb": self._profiler.peak_rss_mb,
        }

    def get_recent_zone_events(self, limit: int = 50) -> list[ZoneIntrusionEvent]:
        """Return the most recent restricted-zone intrusion events."""
        with self._lock:
            items = list(self._recent_zone_events)
        return items[-limit:]

    def process_single_frame(self, frame: np.ndarray, timestamp: float | None = None) -> ProcessedFrameResult:
        """Synchronously process a single frame (used for offline evaluation and tests)."""
        ts = timestamp if timestamp is not None else time.time()
        t0 = time.perf_counter()
        det_res = self.detector.detect_and_track(frame, timestamp=ts, persist_track=True)
        temp_res = (
            self.temporal_detector.analyze(
                frame=frame,
                detections=det_res.detections,
                zone_events=det_res.zone_events,
                timestamp=ts,
            )
            if self.temporal_detector is not None
            else None
        )
        pipeline_ms = (time.perf_counter() - t0) * 1000.0
        now = time.perf_counter()
        with self._lock:
            self._fps_timestamps.append(now)
            self._latency_history_ms.append(det_res.inference_ms)
            self._recent_zone_events.extend(det_res.zone_events)
            fps = self._compute_fps_unlocked()
        status_note = f"Anomaly:{temp_res.combined_score:.2f}" if temp_res is not None else ""
        if temp_res is not None and temp_res.pose_result is not None and temp_res.pose_result.persons_analyzed > 0:
            status_note = f"{status_note} | Pose:{temp_res.pose_result.posture_summary}"
        annotated = self.detector.draw_annotations(frame, det_res, fps=fps, status_text=status_note)
        if temp_res is not None and temp_res.pose_result is not None:
            from modules.temporal.pose_analyzer import PoseAnomalyAnalyzer

            annotated = PoseAnomalyAnalyzer.draw_pose_overlay(annotated, temp_res.pose_result)
        telemetry = self._profiler.sample()
        return ProcessedFrameResult(
            timestamp=ts,
            frame_id=0,
            raw_frame=frame,
            annotated_frame=annotated,
            detection_result=det_res,
            fps=round(fps, 2),
            pipeline_ms=round(pipeline_ms, 2),
            telemetry=telemetry,
            stream_status="offline",
            temporal_result=temp_res,
        )

    def _compute_fps_unlocked(self) -> float:
        if len(self._fps_timestamps) < 2:
            return 0.0
        span = self._fps_timestamps[-1] - self._fps_timestamps[0]
        if span <= 0.0:
            return 0.0
        return (len(self._fps_timestamps) - 1) / span

    def _process_loop(self) -> None:
        while not self._stop_event.is_set():
            pkt = self._capture.read_latest(after_frame_id=self._last_processed_frame_id)
            if pkt is None:
                time.sleep(0.01)
                continue

            if pkt.frame_id % self.frame_skip != 0:
                with self._lock:
                    prev_res = self._latest_result
                    self._last_processed_frame_id = pkt.frame_id
                if prev_res is not None:
                    now = time.perf_counter()
                    carried_det = DetectionResult(
                        timestamp=pkt.timestamp,
                        detections=prev_res.detection_result.detections,
                        zone_events=[],
                        inference_ms=prev_res.detection_result.inference_ms,
                        runtime_backend=prev_res.detection_result.runtime_backend,
                    )
                    with self._lock:
                        self._fps_timestamps.append(now)
                        fps = self._compute_fps_unlocked()
                    status_note = (
                        f"{self._capture.status} | Anomaly:{prev_res.temporal_result.combined_score:.2f}"
                        if prev_res.temporal_result is not None
                        else self._capture.status
                    )
                    annotated = self.detector.draw_annotations(
                        pkt.frame,
                        carried_det,
                        fps=fps,
                        status_text=status_note,
                    )
                    bundle = ProcessedFrameResult(
                        timestamp=pkt.timestamp,
                        frame_id=pkt.frame_id,
                        raw_frame=pkt.frame,
                        annotated_frame=annotated,
                        detection_result=carried_det,
                        fps=round(fps, 2),
                        pipeline_ms=prev_res.pipeline_ms,
                        telemetry=prev_res.telemetry,
                        stream_status=self._capture.status,
                        stream_error=self._capture.last_error,
                        temporal_result=prev_res.temporal_result,
                    )
                    with self._lock:
                        self._latest_result = bundle
                time.sleep(0.002)
                continue

            t0 = time.perf_counter()
            det_res = self.detector.detect_and_track(pkt.frame, timestamp=pkt.timestamp, persist_track=True)
            temp_res = (
                self.temporal_detector.analyze(
                    frame=pkt.frame,
                    detections=det_res.detections,
                    zone_events=det_res.zone_events,
                    timestamp=pkt.timestamp,
                )
                if self.temporal_detector is not None
                else None
            )
            pipeline_ms = (time.perf_counter() - t0) * 1000.0
            now = time.perf_counter()

            with self._lock:
                self._fps_timestamps.append(now)
                self._latency_history_ms.append(det_res.inference_ms)
                fps = self._compute_fps_unlocked()
                self._recent_zone_events.extend(det_res.zone_events)

            status_note = (
                f"{self._capture.status} | Anomaly:{temp_res.combined_score:.2f}"
                if temp_res is not None
                else self._capture.status
            )
            if temp_res is not None and temp_res.pose_result is not None and temp_res.pose_result.persons_analyzed > 0:
                status_note = f"{status_note} | Pose:{temp_res.pose_result.posture_summary}"
            annotated = self.detector.draw_annotations(
                pkt.frame,
                det_res,
                fps=fps,
                status_text=status_note,
            )
            if temp_res is not None and temp_res.pose_result is not None:
                from modules.temporal.pose_analyzer import PoseAnomalyAnalyzer

                annotated = PoseAnomalyAnalyzer.draw_pose_overlay(annotated, temp_res.pose_result)
            telemetry = self._profiler.sample()
            bundle = ProcessedFrameResult(
                timestamp=pkt.timestamp,
                frame_id=pkt.frame_id,
                raw_frame=pkt.frame,
                annotated_frame=annotated,
                detection_result=det_res,
                fps=round(fps, 2),
                pipeline_ms=round(pipeline_ms, 2),
                telemetry=telemetry,
                stream_status=self._capture.status,
                stream_error=self._capture.last_error,
                temporal_result=temp_res,
            )
            with self._lock:
                self._latest_result = bundle
                self._last_processed_frame_id = pkt.frame_id
            time.sleep(0.002)
