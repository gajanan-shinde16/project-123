"""Camera, video file, and RTSP capture with graceful disconnection recovery."""

from __future__ import annotations

import platform
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.common.logger import get_logger

logger = get_logger("video.camera")


@dataclass(frozen=True)
class VideoSourceConfig:
    """Configuration for webcam, uploaded video file, or RTSP CCTV stream."""

    source_type: str = "webcam"  # webcam | video_file | rtsp
    camera_index: int = 0
    camera_backend: str = "auto"  # auto | dshow | msmf | any
    video_file_path: str = ""
    rtsp_url: str = ""
    frame_width: int = 640
    frame_height: int = 480
    target_fps: int = 15
    reconnect_delay_sec: float = 2.0
    loop_video: bool = True

    @classmethod
    def from_settings(cls, video_cfg: dict[str, Any]) -> "VideoSourceConfig":
        """Build a VideoSourceConfig from config/settings.yaml `video` mapping."""
        return cls(
            source_type=str(video_cfg.get("source_type", "webcam")).lower(),
            camera_index=int(video_cfg.get("camera_index", 0)),
            camera_backend=str(video_cfg.get("camera_backend", "auto")).lower(),
            video_file_path=str(video_cfg.get("video_file_path", "")),
            rtsp_url=str(video_cfg.get("rtsp_url", "")),
            frame_width=int(video_cfg.get("frame_width", 640)),
            frame_height=int(video_cfg.get("frame_height", 480)),
            target_fps=int(video_cfg.get("target_fps", 15)),
            reconnect_delay_sec=float(video_cfg.get("reconnect_delay_sec", 2.0)),
            loop_video=bool(video_cfg.get("loop_video", True)),
        )


@dataclass
class FramePacket:
    """Timestamped video frame captured from a stream."""

    frame: np.ndarray
    timestamp: float
    frame_id: int
    source_fps: float


def _resolve_backend_flag(backend: str) -> int:
    name = backend.strip().lower()
    if name == "auto":
        return cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    if name == "dshow":
        return getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY)
    if name == "msmf":
        return getattr(cv2, "CAP_MSMF", cv2.CAP_ANY)
    return cv2.CAP_ANY


class VideoStreamReader:
    """Synchronous OpenCV video source reader with reconnect and source-switching support."""

    def __init__(self, config: VideoSourceConfig) -> None:
        self.config = config
        self._cap: cv2.VideoCapture | None = None
        self._frame_id = 0
        self._source_fps = float(config.target_fps)
        self.status = "initialized"
        self.last_error: str | None = None

    def open(self) -> bool:
        """Open the configured webcam, video file, or RTSP stream."""
        self.release()
        src_type = self.config.source_type
        try:
            if src_type == "webcam":
                api = _resolve_backend_flag(self.config.camera_backend)
                cap = cv2.VideoCapture(self.config.camera_index, api)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
                    cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            elif src_type == "video_file":
                path = Path(self.config.video_file_path)
                if not self.config.video_file_path or not path.exists():
                    self.status = "disconnected"
                    self.last_error = f"Video file not found: {self.config.video_file_path}"
                    logger.warning(self.last_error)
                    return False
                cap = cv2.VideoCapture(str(path))
            elif src_type == "rtsp":
                if not self.config.rtsp_url:
                    self.status = "disconnected"
                    self.last_error = "RTSP URL is empty."
                    logger.warning(self.last_error)
                    return False
                cap = cv2.VideoCapture(self.config.rtsp_url, cv2.CAP_FFMPEG)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            else:
                self.status = "disconnected"
                self.last_error = f"Unsupported source_type: {src_type}"
                logger.error(self.last_error)
                return False

            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self.status = "disconnected"
                self.last_error = f"Unable to open {src_type} video source."
                logger.warning(self.last_error)
                return False

            reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self._source_fps = reported_fps if 1.0 <= reported_fps <= 120.0 else float(self.config.target_fps)
            self._cap = cap
            self.status = "connected"
            self.last_error = None
            logger.info("Opened %s video source (fps=%.1f)", src_type, self._source_fps)
            return True
        except Exception as exc:
            self.status = "disconnected"
            self.last_error = str(exc)
            logger.exception("Error opening video source: %s", exc)
            return False

    def read_frame(self) -> FramePacket | None:
        """Read the next frame, handling EOF looping or disconnection gracefully."""
        if self._cap is None or not self._cap.isOpened():
            self.status = "disconnected"
            return None

        ok, frame = self._cap.read()
        if (not ok or frame is None) and self.config.source_type in {"webcam", "rtsp"}:
            # Allow brief sensor/stream warmup before declaring a disconnect
            for _ in range(4):
                time.sleep(0.04)
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    break

        if not ok or frame is None:
            if self.config.source_type == "video_file" and self.config.loop_video:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    self._frame_id += 1
                    return FramePacket(
                        frame=frame,
                        timestamp=time.time(),
                        frame_id=self._frame_id,
                        source_fps=self._source_fps,
                    )
            self.status = "ended" if self.config.source_type == "video_file" else "disconnected"
            self.last_error = "Failed to read frame from stream."
            return None

        # Normalize resolution if camera ignored CAP_PROP_FRAME_WIDTH/HEIGHT
        h, w = frame.shape[:2]
        if w != self.config.frame_width or h != self.config.frame_height:
            if self.config.source_type == "webcam":
                frame = cv2.resize(
                    frame,
                    (self.config.frame_width, self.config.frame_height),
                    interpolation=cv2.INTER_LINEAR,
                )

        self._frame_id += 1
        self.status = "connected"
        return FramePacket(
            frame=frame,
            timestamp=time.time(),
            frame_id=self._frame_id,
            source_fps=self._source_fps,
        )

    def switch_source(self, new_config: VideoSourceConfig) -> bool:
        """Switch to another camera index, video file, or RTSP URL."""
        self.config = new_config
        self._frame_id = 0
        return self.open()

    def release(self) -> None:
        """Release underlying OpenCV capture resource."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class ThreadedVideoCapture:
    """Background capture loop storing only the latest frame to avoid queue lag."""

    def __init__(self, config: VideoSourceConfig) -> None:
        self._reader = VideoStreamReader(config)
        self._lock = threading.Lock()
        self._latest_packet: FramePacket | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._switch_requested: VideoSourceConfig | None = None

    @property
    def status(self) -> str:
        """Return current capture status string."""
        return self._reader.status

    @property
    def last_error(self) -> str | None:
        """Return the most recent capture error message, if any."""
        return self._reader.last_error

    @property
    def config(self) -> VideoSourceConfig:
        """Return active VideoSourceConfig."""
        return self._reader.config

    def start(self) -> None:
        """Start background frame capture thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="VideoCaptureThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop background capture thread and release camera."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._reader.release()

    def switch_source(self, new_config: VideoSourceConfig) -> None:
        """Request hot-swap of camera index, video file, or RTSP stream."""
        with self._lock:
            self._latest_packet = None
            if self._thread is None or not self._thread.is_alive():
                self._reader.config = new_config
                self._switch_requested = None
            else:
                self._switch_requested = new_config

    def read_latest(self, after_frame_id: int = -1) -> FramePacket | None:
        """Return the latest frame if newer than `after_frame_id`."""
        with self._lock:
            pkt = self._latest_packet
            if pkt is None or pkt.frame_id <= after_frame_id:
                return None
            return FramePacket(
                frame=pkt.frame.copy(),
                timestamp=pkt.timestamp,
                frame_id=pkt.frame_id,
                source_fps=pkt.source_fps,
            )

    def _capture_loop(self) -> None:
        self._reader.open()
        while not self._stop_event.is_set():
            with self._lock:
                pending_switch = self._switch_requested
                self._switch_requested = None

            if pending_switch is not None:
                self._reader.switch_source(pending_switch)

            if self._reader.status in {"disconnected", "initialized"}:
                time.sleep(min(0.25, max(0.05, self._reader.config.reconnect_delay_sec)))
                if not self._stop_event.is_set() and self._reader.status != "connected":
                    self._reader.status = "reconnecting"
                    self._reader.open()
                continue

            pkt = self._reader.read_frame()
            if pkt is None:
                if self._reader.config.source_type == "video_file" and not self._reader.config.loop_video:
                    time.sleep(0.05)
                    continue
                self._reader.release()
                self._reader.status = "reconnecting"
                time.sleep(self._reader.config.reconnect_delay_sec)
                continue

            with self._lock:
                self._latest_packet = pkt

            # Pace file playback or cap webcam polling cleanly without spinning the Python GIL
            target_fps = max(1.0, float(self._reader.config.target_fps))
            if self._reader.config.source_type == "video_file":
                pace_fps = min(target_fps, pkt.source_fps or target_fps)
                time.sleep(1.0 / pace_fps)
            else:
                time.sleep(0.015)
