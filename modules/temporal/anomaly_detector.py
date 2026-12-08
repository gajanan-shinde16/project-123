"""Unified temporal anomaly detector combining fast kinematic baseline and CNN-ConvLSTM."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch

from modules.common.device_profiler import detect_compute_device
from modules.common.logger import get_logger
from modules.temporal.convlstm import CNNConvLSTMAnomalyNet
from modules.temporal.feature_extractor import (
    MotionMetrics,
    SequenceClipBuilder,
    TemporalMotionFeatures,
)
from modules.temporal.pose_analyzer import PoseAnalysisResult, PoseAnomalyAnalyzer

if TYPE_CHECKING:
    from modules.video.object_detection import Detection, ZoneIntrusionEvent

logger = get_logger("temporal.anomaly_detector")


@dataclass(frozen=True)
class TemporalEvent:
    """Detected unusual movement or temporal anomaly event."""

    timestamp: float
    event_type: str
    score: float
    confidence: float
    description: str
    track_id: int | None
    source: str  # kinematic_baseline | convlstm


@dataclass
class TemporalAnalysisResult:
    """Frame-level temporal anomaly output and rolling score history."""

    timestamp: float
    baseline_score: float
    convlstm_score: float | None
    combined_score: float
    is_anomaly: bool
    events: list[TemporalEvent]
    motion_metrics: MotionMetrics
    inference_ms: float
    convlstm_trained: bool
    score_history: list[dict[str, float | None]]
    pose_result: PoseAnalysisResult | None = None


class TemporalAnomalyDetector:
    """Dual-tier temporal detector: real-time kinematic/flow baseline + trained CNN-ConvLSTM."""

    def __init__(
        self,
        baseline_enabled: bool = True,
        convlstm_enabled: bool = True,
        convlstm_checkpoint: str | Path = "models/convlstm_anomaly.pt",
        device_preference: str = "auto",
        sequence_length: int = 16,
        frame_size: tuple[int, int] = (112, 112),
        convlstm_stride: int = 4,
        running_speed_norm_threshold: float = 1.35,
        sudden_motion_zscore: float = 2.5,
        dwell_time_threshold_sec: float = 8.0,
        anomaly_threshold: float = 0.55,
        history_len: int = 300,
        calibration_warmup_sec: float = 0.0,
        pose_analyzer: PoseAnomalyAnalyzer | None = None,
    ) -> None:
        self.baseline_enabled = bool(baseline_enabled)
        self.convlstm_enabled = bool(convlstm_enabled)
        self.convlstm_checkpoint = Path(convlstm_checkpoint)
        self.device = detect_compute_device(device_preference)
        self.convlstm_stride = max(1, int(convlstm_stride))
        self.running_speed_norm_threshold = float(running_speed_norm_threshold)
        self.sudden_motion_zscore = float(sudden_motion_zscore)
        self.dwell_time_threshold_sec = float(dwell_time_threshold_sec)
        self.anomaly_threshold = float(anomaly_threshold)
        self.calibration_warmup_sec = max(0.0, float(calibration_warmup_sec))
        self.pose_analyzer = pose_analyzer

        self._motion_extractor = TemporalMotionFeatures()
        self._clip_builder = SequenceClipBuilder(sequence_length=sequence_length, frame_size=frame_size)
        self._convlstm_model: CNNConvLSTMAnomalyNet | None = None
        self.convlstm_trained = False
        self.convlstm_metadata: dict[str, Any] = {}

        self._running_streaks: dict[int, int] = {}
        self._frame_counter = 0
        self._warmup_start_ts: float | None = None
        self._last_convlstm_score: float | None = None
        self._warned_untrained = False
        self._score_history: deque[dict[str, float | None]] = deque(maxlen=max(20, history_len))

    @classmethod
    def from_config(cls, settings: dict[str, Any], model_cfg: dict[str, Any], project_root: Path) -> "TemporalAnomalyDetector":
        """Construct TemporalAnomalyDetector from YAML settings and model config."""
        t_cfg = model_cfg.get("temporal", {})
        edge = settings.get("edge", {})
        ckpt_rel = Path(str(t_cfg.get("convlstm_checkpoint", "models/convlstm_anomaly.pt")))
        ckpt_path = ckpt_rel if ckpt_rel.is_absolute() else (project_root / ckpt_rel).resolve()
        frame_size = tuple(int(v) for v in t_cfg.get("frame_size", [112, 112]))
        return cls(
            baseline_enabled=bool(t_cfg.get("baseline_enabled", True)),
            convlstm_enabled=bool(t_cfg.get("convlstm_enabled", True)),
            convlstm_checkpoint=ckpt_path,
            device_preference=str(edge.get("device_preference", "auto")),
            sequence_length=int(t_cfg.get("sequence_length", 16)),
            frame_size=(frame_size[0], frame_size[1]),
            convlstm_stride=int(t_cfg.get("convlstm_stride", 4)),
            running_speed_norm_threshold=float(t_cfg.get("running_speed_norm_threshold", 1.35)),
            sudden_motion_zscore=float(t_cfg.get("sudden_motion_zscore", 2.5)),
            dwell_time_threshold_sec=float(t_cfg.get("dwell_time_threshold_sec", 8.0)),
            anomaly_threshold=float(t_cfg.get("anomaly_threshold", 0.55)),
            calibration_warmup_sec=float(t_cfg.get("calibration_warmup_sec", 4.0)),
            pose_analyzer=PoseAnomalyAnalyzer.from_config(settings, model_cfg, project_root),
        )

    def load_convlstm(self) -> bool:
        """Load trained CNN-ConvLSTM weights if available; return True only if trained."""
        if not self.convlstm_enabled:
            return False
        if self._convlstm_model is not None:
            return self.convlstm_trained

        if self.convlstm_checkpoint.exists():
            try:
                model, meta = CNNConvLSTMAnomalyNet.load_checkpoint(
                    self.convlstm_checkpoint,
                    device=self.device,
                )
                self._convlstm_model = model
                self.convlstm_metadata = meta
                self.convlstm_trained = bool(meta.get("trained", False))
                ckpt_seq = meta.get("sequence_length")
                ckpt_size = meta.get("frame_size")
                if ckpt_seq and ckpt_size:
                    self._clip_builder = SequenceClipBuilder(
                        sequence_length=int(ckpt_seq),
                        frame_size=(int(ckpt_size[0]), int(ckpt_size[1])),
                    )
                logger.info(
                    "Loaded CNN-ConvLSTM checkpoint %s (trained=%s)",
                    self.convlstm_checkpoint,
                    self.convlstm_trained,
                )
                return self.convlstm_trained
            except Exception as exc:
                logger.warning("Failed loading ConvLSTM checkpoint %s: %s", self.convlstm_checkpoint, exc)

        if not self._warned_untrained:
            logger.warning(
                "No trained ConvLSTM checkpoint at %s; running kinematic baseline only (convlstm_trained=False).",
                self.convlstm_checkpoint,
            )
            self._warned_untrained = True
        self.convlstm_trained = False
        return False

    def reset(self) -> None:
        """Reset sliding buffers, streaks, and score history."""
        self._motion_extractor.reset()
        self._clip_builder.reset()
        if self.pose_analyzer is not None:
            self.pose_analyzer.reset()
        self._running_streaks.clear()
        self._frame_counter = 0
        self._warmup_start_ts = None
        self._last_convlstm_score = None
        self._score_history.clear()

    def analyze(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection] = (),
        zone_events: Sequence[ZoneIntrusionEvent] = (),
        timestamp: float | None = None,
    ) -> TemporalAnalysisResult:
        """Analyze one frame + tracked objects and return temporal anomaly score & events."""
        ts = timestamp if timestamp is not None else time.time()
        t0 = time.perf_counter()
        self._frame_counter += 1
        if self._warmup_start_ts is None:
            self._warmup_start_ts = ts
        is_warming_up = self.calibration_warmup_sec > 0.0 and (ts - self._warmup_start_ts) < self.calibration_warmup_sec

        metrics = self._motion_extractor.extract(
            frame=frame,
            detections=detections,
            zone_events=zone_events,
            timestamp=ts,
        )

        events: list[TemporalEvent] = []
        baseline_score = 0.0

        if self.baseline_enabled:
            speed_ratio = min(1.0, metrics.max_track_speed_norm / max(self.running_speed_norm_threshold, 1e-3))
            z_ratio = min(1.0, max(0.0, metrics.sudden_motion_zscore) / max(self.sudden_motion_zscore, 1e-3))
            dwell_ratio = min(1.0, metrics.max_zone_dwell_sec / max(self.dwell_time_threshold_sec, 1e-3))
            baseline_score = round(
                min(1.0, 0.40 * speed_ratio + 0.30 * z_ratio + 0.20 * dwell_ratio + 0.10 * metrics.motion_energy),
                4,
            )

            # Update per-track running streak
            active_tids = set()
            if metrics.fastest_track_id is not None and metrics.max_track_speed_norm >= self.running_speed_norm_threshold:
                tid = metrics.fastest_track_id
                active_tids.add(tid)
                self._running_streaks[tid] = self._running_streaks.get(tid, 0) + 1
                if self._running_streaks[tid] >= 3:
                    conf = min(0.95, 0.55 + 0.2 * speed_ratio)
                    events.append(
                        TemporalEvent(
                            timestamp=ts,
                            event_type="prolonged_running",
                            score=baseline_score,
                            confidence=round(conf, 4),
                            description=(
                                f"Prolonged fast movement on track #{tid} "
                                f"({metrics.max_track_speed_norm:.2f} body-heights/s)"
                            ),
                            track_id=tid,
                            source="kinematic_baseline",
                        )
                    )
            for tid in list(self._running_streaks):
                if tid not in active_tids:
                    self._running_streaks[tid] = max(0, self._running_streaks[tid] - 1)
                    if self._running_streaks[tid] == 0:
                        del self._running_streaks[tid]

            if not is_warming_up and metrics.sudden_motion_zscore >= self.sudden_motion_zscore and metrics.motion_energy >= 0.08:
                conf = min(0.92, 0.50 + 0.15 * min(3.0, metrics.sudden_motion_zscore - self.sudden_motion_zscore + 1.0))
                events.append(
                    TemporalEvent(
                        timestamp=ts,
                        event_type="sudden_movement",
                        score=baseline_score,
                        confidence=round(conf, 4),
                        description=(
                            f"Sudden motion surge detected (z={metrics.sudden_motion_zscore:.2f}, "
                            f"energy={metrics.motion_energy:.2f})"
                        ),
                        track_id=metrics.fastest_track_id,
                        source="kinematic_baseline",
                    )
                )

            if zone_events and (metrics.max_zone_dwell_sec >= self.dwell_time_threshold_sec or metrics.unusual_zone_motion):
                ev0 = zone_events[0]
                conf = min(0.95, 0.60 + 0.25 * dwell_ratio)
                events.append(
                    TemporalEvent(
                        timestamp=ts,
                        event_type="unusual_zone_movement",
                        score=max(baseline_score, 0.65),
                        confidence=round(conf, 4),
                        description=(
                            f"Unusual movement/dwell in '{ev0.zone_name}' "
                            f"(track #{ev0.track_id}, dwell={metrics.max_zone_dwell_sec:.1f}s)"
                        ),
                        track_id=ev0.track_id,
                        source="kinematic_baseline",
                    )
                )

        pose_res: PoseAnalysisResult | None = None
        if self.pose_analyzer is not None and self.pose_analyzer.enabled:
            pose_res = self.pose_analyzer.analyze(frame=frame, detections=detections, timestamp=ts)
            if pose_res is not None:
                baseline_score = round(max(baseline_score, pose_res.pose_score), 4)
                for p_obs in pose_res.poses:
                    if p_obs.is_fall:
                        events.append(
                            TemporalEvent(
                                timestamp=ts,
                                event_type="pose_fall_detected",
                                score=max(pose_res.pose_score, 0.72),
                                confidence=round(min(0.95, 0.70 + (p_obs.torso_angle_deg or 60.0) / 360.0), 4),
                                description=(
                                    f"Human fall / horizontal collapse detected (track #{p_obs.track_id}, "
                                    f"torso={p_obs.torso_angle_deg or 0.0:.0f}deg)"
                                ),
                                track_id=p_obs.track_id,
                                source="yolo_pose",
                            )
                        )
                    elif p_obs.is_surge:
                        events.append(
                            TemporalEvent(
                                timestamp=ts,
                                event_type="pose_aggression_surge",
                                score=max(pose_res.pose_score, 0.62),
                                confidence=round(min(0.90, 0.58 + 0.06 * p_obs.wrist_speed_norm), 4),
                                description=(
                                    f"Rapid arm/upper-body surge detected (track #{p_obs.track_id}, "
                                    f"wrist_speed={p_obs.wrist_speed_norm:.1f}/s)"
                                ),
                                track_id=p_obs.track_id,
                                source="yolo_pose",
                            )
                        )

        # Tier 2: Trained CNN-ConvLSTM inference (never run untrained weights as fake anomaly score)
        convlstm_score: float | None = None
        if self.convlstm_enabled and self.load_convlstm() and self._convlstm_model is not None:
            clip = self._clip_builder.push(frame)
            if clip is not None and (self._frame_counter % self.convlstm_stride == 0 or self._last_convlstm_score is None):
                with torch.no_grad():
                    prob = float(self._convlstm_model.predict_proba(clip.to(self.device))[0].item())
                self._last_convlstm_score = round(prob, 4)
            convlstm_score = self._last_convlstm_score

            if convlstm_score is not None and convlstm_score >= self.anomaly_threshold:
                events.append(
                    TemporalEvent(
                        timestamp=ts,
                        event_type="convlstm_temporal_anomaly",
                        score=convlstm_score,
                        confidence=convlstm_score,
                        description=f"CNN-ConvLSTM sequence anomaly detected (score={convlstm_score:.2f})",
                        track_id=None,
                        source="convlstm",
                    )
                )

        if convlstm_score is not None and self.baseline_enabled:
            combined_score = round(0.45 * baseline_score + 0.55 * convlstm_score, 4)
        elif convlstm_score is not None:
            combined_score = convlstm_score
        else:
            combined_score = baseline_score

        is_anomaly = bool(combined_score >= self.anomaly_threshold or len(events) > 0)
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self._score_history.append(
            {
                "timestamp": ts,
                "baseline_score": baseline_score,
                "pose_score": pose_res.pose_score if pose_res is not None else None,
                "convlstm_score": convlstm_score,
                "combined_score": combined_score,
            }
        )

        return TemporalAnalysisResult(
            timestamp=ts,
            baseline_score=baseline_score,
            convlstm_score=convlstm_score,
            combined_score=combined_score,
            is_anomaly=is_anomaly,
            events=events,
            motion_metrics=metrics,
            inference_ms=inference_ms,
            convlstm_trained=self.convlstm_trained,
            score_history=list(self._score_history),
            pose_result=pose_res,
        )
