"""Unified background surveillance orchestrator connecting video, temporal, audio, IoT, fusion, LLM, alerts, and SQLite."""

from __future__ import annotations

import threading
import time
from typing import Any

import torch

from modules.alerts import AlertManager
from modules.audio import AudioMonitor, list_clean_microphones
from modules.common.config import AppConfig
from modules.common.device_profiler import EdgeProfiler, detect_compute_device, enumerate_camera_devices
from modules.common.logger import get_logger
from modules.database import SurveillanceDB
from modules.fusion import (
    AdaptiveMultimodalFusion,
    FusedIncident,
    extract_audio_observations,
    extract_iot_observations,
    extract_visual_observations,
)
from modules.iot import IoTMQTTSerialHub
from modules.llm import IncidentReasoner, ReasoningResult
from modules.video import VideoProcessor, VideoSourceConfig
from modules.video.mjpeg_server import MJPEGStreamServer

logger = get_logger("engine")


class SurveillanceEngine:
    """Thread-safe edge coordinator running multimodal acquisition, fusion, reasoning, and persistence."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        if detect_compute_device(config.settings["edge"]["device_preference"]) == "cpu":
            # Balance PyTorch worker threads so AST audio does not starve live YOLO video on laptop CPUs
            torch.set_num_threads(2)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        self.db = SurveillanceDB(config.resolve_path(config.settings["paths"]["database"]))
        self.video = VideoProcessor.from_app_config(config, enable_temporal=True)
        self.audio = AudioMonitor.from_app_config(config)
        self.iot = IoTMQTTSerialHub.from_app_config(config)
        self.fusion = AdaptiveMultimodalFusion.from_config(config.settings, config.models)
        self.reasoner = IncidentReasoner.from_app_config(config)
        self.alerts = AlertManager.from_app_config(config)
        self._profiler = EdgeProfiler()
        self.mjpeg_server = MJPEGStreamServer(self._get_latest_annotated_frame, max_fps=30.0)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._fusion_thread: threading.Thread | None = None
        self._running = False
        self._audio_enabled = bool(config.settings.get("audio", {}).get("enabled", True))
        self._iot_enabled = bool(config.settings.get("iot", {}).get("enabled", True))

        self._latest_incident: FusedIncident | None = None
        self._latest_reasoning: ReasoningResult | None = None
        self._last_video_frame_id = -1
        self._last_audio_ts = -1.0
        self._last_db_perf_ts = 0.0
        self._last_db_det_ts = 0.0
        self._last_db_iot_ts = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self, enable_audio: bool | None = None, enable_iot: bool | None = None) -> None:
        """Start video, optional audio, optional IoT, and fusion background threads."""
        if self._running:
            return
        if enable_audio is not None:
            self._audio_enabled = bool(enable_audio)
        if enable_iot is not None:
            self._iot_enabled = bool(enable_iot)

        self.video.start()
        self.mjpeg_server.start()
        if self._audio_enabled:
            self.audio.start()
        if self._iot_enabled:
            self.iot.start()

        self._stop_event.clear()
        self._running = True
        self._fusion_thread = threading.Thread(
            target=self._fusion_loop,
            name="MultimodalFusionThread",
            daemon=True,
        )
        self._fusion_thread.start()
        logger.info("SurveillanceEngine started (audio=%s, iot=%s)", self._audio_enabled, self._iot_enabled)

    def stop(self) -> None:
        """Stop all background pipelines cleanly."""
        self._running = False
        self._stop_event.set()
        if self._fusion_thread is not None:
            self._fusion_thread.join(timeout=3.0)
            self._fusion_thread = None
        self.video.stop()
        self.mjpeg_server.stop()
        self.audio.stop()
        self.iot.stop()
        logger.info("SurveillanceEngine stopped.")

    def _get_latest_annotated_frame(self):
        vr = self.video.get_latest()
        return None if vr is None else vr.annotated_frame

    def shutdown(self) -> None:
        """Stop pipelines and close SQLite connection."""
        self.stop()
        self.db.close()

    def switch_video_source(self, source_config: VideoSourceConfig) -> None:
        """Hot-swap inbuilt/USB webcam, uploaded video file, or RTSP stream."""
        self.video.switch_source(source_config)

    def switch_microphone(self, device_index: int | None, device_name: str = "") -> bool:
        """Hot-swap inbuilt/USB microphone."""
        return self.audio.switch_microphone(device_index=device_index, device_name=device_name)

    def set_iot_scenario(self, scenario: str) -> None:
        """Set simulated IoT preset."""
        self.iot.simulator.set_scenario(scenario)

    def trigger_iot_sensor(self, sensor_type: str, triggered: bool, value: float | None = None) -> None:
        """Manually trigger/clear a simulated sensor."""
        self.iot.simulator.trigger_sensor(sensor_type, triggered=triggered, value=value)

    def list_devices(self) -> dict[str, Any]:
        """Return currently discovered local cameras and microphones."""
        return {
            "cameras": enumerate_camera_devices(max_index=5, backend=self.config.settings["video"].get("camera_backend", "auto")),
            "microphones": list_clean_microphones(include_loopback=False),
        }

    def get_live_snapshot(self) -> dict[str, Any]:
        """Return non-blocking snapshot of all live streams, telemetry, incidents, and alerts."""
        vid_res = self.video.get_latest()
        vid_status = self.video.get_status()
        aud_res = self.audio.get_latest() if self._audio_enabled else None
        aud_wave = self.audio.get_latest_waveform() if self._audio_enabled else None
        aud_status = self.audio.get_status() if self._audio_enabled else {"status": "disabled"}
        iot_readings = self.iot.get_latest_readings() if self._iot_enabled else []
        iot_status = self.iot.get_status() if self._iot_enabled else {"connection_status": "disabled"}
        telemetry = self._profiler.sample()

        with self._lock:
            inc = self._latest_incident
            reason = self._latest_reasoning

        return {
            "running": self._running,
            "video_result": vid_res,
            "video_status": vid_status,
            "audio_result": aud_res,
            "audio_waveform": aud_wave,
            "audio_status": aud_status,
            "iot_readings": iot_readings,
            "iot_status": iot_status,
            "latest_incident": inc,
            "latest_reasoning": reason,
            "recent_alerts": self.alerts.get_recent_alerts(limit=25),
            "telemetry": telemetry,
        }

    def _fusion_loop(self) -> None:
        started_at = time.time()
        while not self._stop_event.is_set():
            loop_t0 = time.perf_counter()
            now = time.time()
            obs = []

            vid_res = self.video.get_latest()
            if vid_res is None and (now - started_at) < 1.5:
                # Allow camera/video capture ~1.5s to deliver frame #1 before evaluating initial fusion
                self._stop_event.wait(0.2)
                continue
            if vid_res is not None and vid_res.frame_id != self._last_video_frame_id:
                self._last_video_frame_id = vid_res.frame_id
                stream_ok = vid_res.stream_status == "connected"
                obs.extend(
                    extract_visual_observations(
                        vid_res.detection_result,
                        vid_res.temporal_result,
                        stream_connected=stream_ok,
                    )
                )
                if vid_res.detection_result.detections and (now - self._last_db_det_ts) >= 1.0:
                    self._last_db_det_ts = now
                    self.db.log_detected_objects(
                        vid_res.detection_result.detections,
                        vid_res.detection_result.inference_ms,
                    )

            if self._audio_enabled:
                aud_res = self.audio.get_latest()
                if aud_res is not None and aud_res.timestamp != self._last_audio_ts:
                    self._last_audio_ts = aud_res.timestamp
                    mic_ok = self.audio.capture.status == "connected"
                    obs.extend(extract_audio_observations(aud_res, mic_connected=mic_ok))
                    if aud_res.is_alert or aud_res.inference_ms > 0:
                        self.db.log_audio_event(aud_res)

            if self._iot_enabled:
                readings = self.iot.get_latest_readings()
                if readings:
                    obs.extend(extract_iot_observations(readings))
                    if (now - self._last_db_iot_ts) >= 2.0 or any(r.is_triggered for r in readings):
                        if (now - self._last_db_iot_ts) >= 1.0:
                            self._last_db_iot_ts = now
                            self.db.log_sensor_events(readings)

            if obs:
                incident = self.fusion.update_and_fuse(obs, timestamp=now)
                with self._lock:
                    self._latest_incident = incident

                if incident.is_incident and self.alerts.should_emit(incident.category, incident.timestamp):
                    reasoning = self.reasoner.reason(incident)
                    proc_ms = round((time.perf_counter() - loop_t0) * 1000.0, 2)
                    frame_img = vid_res.annotated_frame if vid_res is not None else None
                    alert = self.alerts.dispatch(incident, reasoning, annotated_frame=frame_img)
                    shot_path = alert.screenshot_path if alert else None
                    self.db.log_incident(
                        incident,
                        reasoning,
                        screenshot_path=shot_path,
                        processing_latency_ms=proc_ms,
                    )
                    with self._lock:
                        self._latest_reasoning = reasoning

            # Record edge telemetry every ~1.5 seconds
            if (now - self._last_db_perf_ts) >= 1.5:
                self._last_db_perf_ts = now
                telem = self._profiler.sample()
                fps = vid_res.fps if vid_res is not None else 0.0
                yolo_ms = vid_res.detection_result.inference_ms if vid_res is not None else 0.0
                temp_ms = (
                    vid_res.temporal_result.inference_ms
                    if (vid_res is not None and vid_res.temporal_result is not None)
                    else 0.0
                )
                aud_ms = self.audio.get_status().get("avg_inference_ms", 0.0) if self._audio_enabled else 0.0
                self.db.log_performance_metric(
                    timestamp=now,
                    fps=fps,
                    yolo_latency_ms=yolo_ms,
                    temporal_latency_ms=temp_ms,
                    audio_latency_ms=aud_ms,
                    cpu_percent=telem.cpu_percent,
                    ram_percent=telem.system_ram_percent,
                    process_rss_mb=telem.process_rss_mb,
                )

            self._stop_event.wait(0.4)
