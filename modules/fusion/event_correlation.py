"""Sliding-window timestamp correlation across visual, audio, and IoT modalities."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModalityObservation:
    """Normalized observation emitted by visual, audio, or IoT subsystems."""

    modality: str  # visual | audio | iot
    timestamp: float
    category: str
    confidence: float
    is_alert: bool
    description: str
    reliability: float = 1.0
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CorrelatedWindow:
    """Temporally synchronized set of observations inside `correlation_window_sec`."""

    anchor_timestamp: float
    window_sec: float
    observations: list[ModalityObservation]
    by_modality: dict[str, list[ModalityObservation]]
    span_sec: float


class EventCorrelator:
    """Maintains timestamped observation buffers and aligns events within a time window."""

    MODALITIES = ("visual", "audio", "iot")

    def __init__(self, correlation_window_sec: float = 5.0, max_buffer: int = 300) -> None:
        self.correlation_window_sec = max(0.5, float(correlation_window_sec))
        self._lock = threading.Lock()
        self._buffers: dict[str, deque[ModalityObservation]] = {
            m: deque(maxlen=max_buffer) for m in self.MODALITIES
        }

    def push(self, obs: ModalityObservation) -> None:
        """Add one modality observation to its rolling timeline buffer."""
        if obs.modality not in self._buffers:
            raise ValueError(f"Unsupported modality '{obs.modality}'")
        with self._lock:
            self._buffers[obs.modality].append(obs)

    def push_many(self, observations: list[ModalityObservation]) -> None:
        """Push multiple observations atomically."""
        for obs in observations:
            self.push(obs)

    def clear(self) -> None:
        """Reset all observation buffers."""
        with self._lock:
            for buf in self._buffers.values():
                buf.clear()

    def collect_window(self, anchor_timestamp: float | None = None) -> CorrelatedWindow:
        """Return observations within [anchor - window, anchor + small slack]."""
        anchor = anchor_timestamp if anchor_timestamp is not None else time.time()
        min_ts = anchor - self.correlation_window_sec
        max_ts = anchor + 0.5

        by_mod: dict[str, list[ModalityObservation]] = {m: [] for m in self.MODALITIES}
        all_obs: list[ModalityObservation] = []

        with self._lock:
            for mod, buf in self._buffers.items():
                # Prune very old items beyond 4x window to keep memory minimal
                cutoff = anchor - 4.0 * self.correlation_window_sec
                while buf and buf[0].timestamp < cutoff:
                    buf.popleft()
                matched = [o for o in buf if min_ts <= o.timestamp <= max_ts]
                by_mod[mod] = matched
                all_obs.extend(matched)

        all_obs.sort(key=lambda o: o.timestamp)
        alert_ts = [o.timestamp for o in all_obs if o.is_alert]
        span = (max(alert_ts) - min(alert_ts)) if len(alert_ts) >= 2 else 0.0
        return CorrelatedWindow(
            anchor_timestamp=anchor,
            window_sec=self.correlation_window_sec,
            observations=all_obs,
            by_modality=by_mod,
            span_sec=round(span, 3),
        )
