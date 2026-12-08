"""Real-time optical-flow/kinematic motion features and sequence clip builder."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np
import torch

if TYPE_CHECKING:
    from modules.video.object_detection import Detection, ZoneIntrusionEvent


@dataclass(frozen=True)
class MotionMetrics:
    """Interpretable frame-level and track-level motion descriptors."""

    timestamp: float
    mean_flow: float
    p95_flow: float
    motion_energy: float
    sudden_motion_zscore: float
    max_track_speed_norm: float
    fastest_track_id: int | None
    max_zone_dwell_sec: float
    unusual_zone_motion: bool


class TemporalMotionFeatures:
    """Fast CPU optical-flow and ByteTrack-kinematic temporal feature extractor."""

    def __init__(
        self,
        flow_size: tuple[int, int] = (160, 120),
        energy_history_len: int = 60,
        track_stale_sec: float = 5.0,
    ) -> None:
        self.flow_size = flow_size
        self.track_stale_sec = float(track_stale_sec)
        self._prev_gray: np.ndarray | None = None
        self._energy_history: deque[float] = deque(maxlen=max(10, energy_history_len))
        self._track_history: dict[int, deque[tuple[float, float, float, float]]] = {}

    def reset(self) -> None:
        """Clear previous frame and track trajectory history."""
        self._prev_gray = None
        self._energy_history.clear()
        self._track_history.clear()

    def extract(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection] = (),
        zone_events: Sequence[ZoneIntrusionEvent] = (),
        timestamp: float = 0.0,
    ) -> MotionMetrics:
        """Extract optical flow energy, sudden motion z-score, and normalized track speeds."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small_gray = cv2.resize(gray, self.flow_size, interpolation=cv2.INTER_AREA)

        mean_flow = 0.0
        p95_flow = 0.0
        motion_energy = 0.0
        zscore = 0.0

        if self._prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray,
                small_gray,
                None,
                pyr_scale=0.5,
                levels=2,
                winsize=9,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
            mean_flow = float(np.mean(mag))
            p95_flow = float(np.percentile(mag, 95))
            # Compress flow tail smoothly into [0, 1] energy score
            motion_energy = float(min(1.0, (0.6 * mean_flow + 0.4 * p95_flow) / 6.0))

            if len(self._energy_history) >= 8:
                hist = np.array(self._energy_history, dtype=np.float32)
                std = max(float(np.std(hist)), 0.015)
                zscore = (motion_energy - float(np.mean(hist))) / std
            self._energy_history.append(motion_energy)

        self._prev_gray = small_gray

        # Compute body-height normalized track speed (body-heights per second)
        max_speed_norm = 0.0
        fastest_track_id: int | None = None
        for det in detections:
            if det.track_id is None:
                continue
            x1, y1, x2, y2 = det.bbox_xyxy
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            box_h = max(float(y2 - y1), 24.0)
            hist = self._track_history.setdefault(det.track_id, deque(maxlen=15))
            hist.append((timestamp, cx, cy, box_h))

            if len(hist) >= 2:
                prev_t, prev_x, prev_y, prev_h = hist[-2]
                dt = timestamp - prev_t
                if dt > 1e-3:
                    dist = math.hypot(cx - prev_x, cy - prev_y)
                    mean_h = 0.5 * (box_h + prev_h)
                    speed_norm = (dist / mean_h) / dt
                    # Guard against spurious single-frame ID jumps or dt micro-glitches
                    speed_norm = min(speed_norm, 12.0)
                    if speed_norm > max_speed_norm:
                        max_speed_norm = speed_norm
                        fastest_track_id = det.track_id

        # Prune stale tracks
        stale = [
            tid for tid, hist in self._track_history.items()
            if hist and (timestamp - hist[-1][0]) > self.track_stale_sec
        ]
        for tid in stale:
            del self._track_history[tid]

        max_dwell = max((ev.dwell_sec for ev in zone_events), default=0.0)
        zone_track_ids = {ev.track_id for ev in zone_events if ev.track_id is not None}
        unusual_zone_motion = bool(
            zone_events and (max_dwell >= 5.0 or (fastest_track_id in zone_track_ids and max_speed_norm >= 0.9))
        )

        return MotionMetrics(
            timestamp=timestamp,
            mean_flow=round(mean_flow, 4),
            p95_flow=round(p95_flow, 4),
            motion_energy=round(motion_energy, 4),
            sudden_motion_zscore=round(zscore, 3),
            max_track_speed_norm=round(max_speed_norm, 3),
            fastest_track_id=fastest_track_id,
            max_zone_dwell_sec=round(max_dwell, 2),
            unusual_zone_motion=unusual_zone_motion,
        )


class SequenceClipBuilder:
    """Sliding-window RGB clip buffer producing (1, T, C, H, W) tensors for CNN-ConvLSTM."""

    def __init__(self, sequence_length: int = 16, frame_size: tuple[int, int] = (112, 112)) -> None:
        self.sequence_length = max(2, int(sequence_length))
        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        self._buffer: deque[np.ndarray] = deque(maxlen=self.sequence_length)

    def reset(self) -> None:
        """Clear buffered frames."""
        self._buffer.clear()

    def push(self, frame_bgr: np.ndarray) -> torch.Tensor | None:
        """Append one BGR frame and return a (1, T, 3, H, W) float tensor once buffer is full."""
        resized = cv2.resize(frame_bgr, self.frame_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        self._buffer.append(chw)

        if len(self._buffer) < self.sequence_length:
            return None
        clip = np.stack(list(self._buffer), axis=0)  # (T, 3, H, W)
        return torch.from_numpy(clip).unsqueeze(0)  # (1, T, 3, H, W)
