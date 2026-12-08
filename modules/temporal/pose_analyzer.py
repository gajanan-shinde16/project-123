"""Lightweight YOLO11n-pose analyzer for live fall, crouching, and rapid arm-surge detection."""

from __future__ import annotations

import math
import shutil
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import cv2
import numpy as np

from modules.common.device_profiler import detect_compute_device
from modules.common.logger import get_logger

if TYPE_CHECKING:
    from modules.temporal.anomaly_detector import TemporalEvent
    from modules.video.object_detection import Detection

logger = get_logger("temporal.pose_analyzer")

# Standard COCO-17 skeleton pairs for lightweight overlay drawing
_SKELETON_EDGES: tuple[tuple[int, int], ...] = (
    (5, 6),   # shoulders
    (5, 7), (7, 9),   # left arm
    (6, 8), (8, 10),  # right arm
    (5, 11), (6, 12), (11, 12),  # torso
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
)


@dataclass(frozen=True)
class PoseObservation:
    """Per-person pose classification and kinematic posture descriptors."""

    track_id: int | None
    bbox_xyxy: tuple[int, int, int, int]
    posture: str  # upright | upper_body | crouching | fallen
    torso_angle_deg: float | None
    wrist_speed_norm: float
    is_fall: bool
    is_surge: bool
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray


@dataclass
class PoseAnalysisResult:
    """Frame-level (or stride-cached) pose anomaly output."""

    timestamp: float
    persons_analyzed: int
    posture_summary: str
    pose_score: float
    fall_detected: bool
    surge_detected: bool
    inference_ms: float
    runtime_backend: str
    poses: list[PoseObservation] = field(default_factory=list)


def _mid_point(
    kp_xy: np.ndarray,
    kp_conf: np.ndarray,
    i1: int,
    i2: int,
    min_conf: float = 0.35,
) -> tuple[float, float] | None:
    c1 = float(kp_conf[i1]) >= min_conf and kp_xy[i1][0] > 0 and kp_xy[i1][1] > 0
    c2 = float(kp_conf[i2]) >= min_conf and kp_xy[i2][0] > 0 and kp_xy[i2][1] > 0
    if c1 and c2:
        return (
            0.5 * (float(kp_xy[i1][0]) + float(kp_xy[i2][0])),
            0.5 * (float(kp_xy[i1][1]) + float(kp_xy[i2][1])),
        )
    if c1:
        return (float(kp_xy[i1][0]), float(kp_xy[i1][1]))
    if c2:
        return (float(kp_xy[i2][0]), float(kp_xy[i2][1]))
    return None


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(1.0, area_a + area_b - inter)


class PoseAnomalyAnalyzer:
    """Selective YOLO11n-pose evaluator detecting human falls, crouching, and rapid wrist surges."""

    def __init__(
        self,
        enabled: bool = True,
        model_path: str | Path = "models/yolo11n-pose.pt",
        onnx_path: str | Path = "models/yolo11n-pose.onnx",
        runtime: str = "auto",
        device_preference: str = "auto",
        imgsz: int = 320,
        confidence_threshold: float = 0.35,
        pose_stride: int = 4,
        fall_torso_angle_deg: float = 52.0,
        fall_aspect_ratio: float = 1.10,
        wrist_surge_norm: float = 2.6,
    ) -> None:
        self.enabled = bool(enabled)
        self.model_path = Path(model_path)
        self.onnx_path = Path(onnx_path)
        self.requested_runtime = runtime.strip().lower()
        self.device = detect_compute_device(device_preference)
        self.imgsz = int(imgsz)
        self.confidence_threshold = float(confidence_threshold)
        self.pose_stride = max(1, int(pose_stride))
        self.fall_torso_angle_deg = float(fall_torso_angle_deg)
        self.fall_aspect_ratio = float(fall_aspect_ratio)
        self.wrist_surge_norm = float(wrist_surge_norm)

        self._lock = threading.Lock()
        self._model: Any = None
        self.active_runtime = "unloaded"
        self._frame_counter = 0
        self._last_result: PoseAnalysisResult | None = None
        # Track/slot state: ts, hip_y_norm, torso_len, l_wrist, r_wrist
        self._pose_history: dict[int, deque[tuple[float, float | None, float, tuple[float, float] | None, tuple[float, float] | None]]] = {}
        self._fall_streaks: dict[int, int] = {}
        self._surge_streaks: dict[int, int] = {}

    @classmethod
    def from_config(cls, settings: dict[str, Any], model_cfg: dict[str, Any], project_root: Path) -> "PoseAnomalyAnalyzer":
        """Build PoseAnomalyAnalyzer from YAML configuration."""
        p_cfg = model_cfg.get("pose", {})
        edge = settings.get("edge", {})

        def _resolve(rel: str) -> Path:
            p = Path(rel)
            return p if p.is_absolute() else (project_root / p).resolve()

        return cls(
            enabled=bool(p_cfg.get("enabled", True)),
            model_path=_resolve(str(p_cfg.get("model_path", "models/yolo11n-pose.pt"))),
            onnx_path=_resolve(str(p_cfg.get("onnx_path", "models/yolo11n-pose.onnx"))),
            runtime=str(p_cfg.get("runtime", "auto")),
            device_preference=str(edge.get("device_preference", "auto")),
            imgsz=int(p_cfg.get("imgsz", 320)),
            confidence_threshold=float(p_cfg.get("confidence_threshold", 0.35)),
            pose_stride=int(p_cfg.get("pose_stride", 4)),
            fall_torso_angle_deg=float(p_cfg.get("fall_torso_angle_deg", 52.0)),
            fall_aspect_ratio=float(p_cfg.get("fall_aspect_ratio", 1.10)),
            wrist_surge_norm=float(p_cfg.get("wrist_surge_norm", 2.6)),
        )

    def reset(self) -> None:
        """Reset pose streak and trajectory buffers."""
        self._frame_counter = 0
        self._last_result = None
        self._pose_history.clear()
        self._fall_streaks.clear()
        self._surge_streaks.clear()

    def _select_model_source(self) -> tuple[str, str]:
        req = self.requested_runtime
        # Use ONNX pose only when explicitly requested; keeping pose on PyTorch prevents dual-ORT thread contention with yolo11n.onnx
        if req == "onnx" and self.device == "cpu":
            if not self.onnx_path.exists():
                try:
                    import onnx  # noqa: F401
                    from ultralytics import YOLO

                    self.model_path.parent.mkdir(parents=True, exist_ok=True)
                    if not self.model_path.exists():
                        YOLO(self.model_path.name)
                        downloaded = Path(self.model_path.name)
                        if downloaded.exists() and not self.model_path.exists():
                            downloaded.replace(self.model_path)
                    pt_model = YOLO(str(self.model_path), task="pose")
                    exported = Path(pt_model.export(format="onnx", imgsz=self.imgsz, dynamic=False, simplify=True))
                    if exported != self.onnx_path and exported.exists():
                        shutil.move(str(exported), str(self.onnx_path))
                except Exception as exc:
                    logger.info("Skipping ONNX pose export (%s); continuing with PyTorch.", exc)
            if self.onnx_path.exists():
                return str(self.onnx_path), "onnx"
        return str(self.model_path), "pytorch"

    def load(self) -> None:
        """Load YOLO11n-pose once into memory."""
        with self._lock:
            if self._model is not None:
                return
            from ultralytics import YOLO

            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            artifact, runtime_name = self._select_model_source()
            if runtime_name == "pytorch" and not Path(artifact).exists():
                tmp = YOLO(self.model_path.name)
                downloaded = Path(self.model_path.name)
                if downloaded.exists() and not self.model_path.exists():
                    downloaded.replace(self.model_path)
                    self._model = YOLO(str(self.model_path), task="pose")
                else:
                    self._model = tmp
            else:
                self._model = YOLO(artifact, task="pose")
            self.active_runtime = runtime_name
            warmup = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            self._model.predict(
                source=warmup,
                imgsz=self.imgsz,
                conf=self.confidence_threshold,
                device=self.device if self.active_runtime == "pytorch" else "cpu",
                verbose=False,
            )
            logger.info("Loaded YOLO pose analyzer (%s) runtime=%s imgsz=%d", artifact, self.active_runtime, self.imgsz)

    def evaluate_keypoints(
        self,
        boxes_xyxy: Sequence[tuple[int, int, int, int]],
        keypoints_xy: np.ndarray,
        keypoints_conf: np.ndarray,
        frame_shape: tuple[int, int],
        timestamp: float,
        detections: Sequence[Detection] = (),
        inference_ms: float = 0.0,
    ) -> PoseAnalysisResult:
        """Analyze raw (N, 17, 2) COCO keypoints and (N, 17) confidences into pose anomalies."""
        frame_h = max(1, int(frame_shape[0]))
        person_dets = [d for d in detections if d.label.lower() == "person"]

        observations: list[PoseObservation] = []
        active_keys: set[int] = set()
        fall_any = False
        surge_any = False
        max_pose_score = 0.0
        postures: list[str] = []

        for idx in range(len(boxes_xyxy)):
            bbox = tuple(int(v) for v in boxes_xyxy[idx])
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            kp_xy = np.asarray(keypoints_xy[idx], dtype=np.float32)
            kp_cf = np.asarray(keypoints_conf[idx], dtype=np.float32)

            # Associate pose box to ByteTrack person ID when available
            best_tid: int | None = None
            best_iou = 0.25
            for pd in person_dets:
                iou = _bbox_iou((x1, y1, x2, y2), pd.bbox_xyxy)
                if iou > best_iou and pd.track_id is not None:
                    best_iou = iou
                    best_tid = pd.track_id
            state_key = best_tid if best_tid is not None else -(idx + 1)
            active_keys.add(state_key)

            sh_mid = _mid_point(kp_xy, kp_cf, 5, 6, min_conf=0.35)
            hip_mid = _mid_point(kp_xy, kp_cf, 11, 12, min_conf=0.35)
            knee_mid = _mid_point(kp_xy, kp_cf, 13, 14, min_conf=0.35)
            ankle_mid = _mid_point(kp_xy, kp_cf, 15, 16, min_conf=0.35)
            l_wrist = (float(kp_xy[9][0]), float(kp_xy[9][1])) if kp_cf[9] >= 0.40 else None
            r_wrist = (float(kp_xy[10][0]), float(kp_xy[10][1])) if kp_cf[10] >= 0.40 else None

            torso_angle: float | None = None
            torso_len = max(30.0, 0.35 * max(20, y2 - y1))
            if sh_mid is not None and hip_mid is not None:
                dx = abs(hip_mid[0] - sh_mid[0])
                dy = abs(hip_mid[1] - sh_mid[1])
                span = math.hypot(dx, dy)
                if span >= 12.0:
                    torso_len = max(span, 24.0)
                    torso_angle = math.degrees(math.atan2(dx, max(1.0, dy)))
            elif (
                kp_cf[5] >= 0.35 and kp_cf[6] >= 0.35
                and kp_xy[5][0] > 0 and kp_xy[6][0] > 0
            ):
                sh_w = math.hypot(float(kp_xy[6][0] - kp_xy[5][0]), float(kp_xy[6][1] - kp_xy[5][1]))
                torso_len = max(30.0, 1.8 * sh_w)

            hip_y_norm = (hip_mid[1] / float(frame_h)) if hip_mid is not None else None
            hist = self._pose_history.setdefault(state_key, deque(maxlen=12))

            wrist_speed_norm = 0.0
            rapid_drop = False
            if hist:
                prev_t, prev_hip_y, prev_tlen, prev_lw, prev_rw = hist[-1]
                dt = timestamp - prev_t
                if 0.04 <= dt <= 1.5:
                    ref_scale = max(30.0, 0.5 * (torso_len + prev_tlen))
                    for cur_w, prv_w in ((l_wrist, prev_lw), (r_wrist, prev_rw)):
                        if cur_w is not None and prv_w is not None:
                            sp = math.hypot(cur_w[0] - prv_w[0], cur_w[1] - prv_w[1]) / (ref_scale * dt)
                            wrist_speed_norm = max(wrist_speed_norm, min(sp, 12.0))
                    if hip_y_norm is not None and prev_hip_y is not None:
                        if (hip_y_norm - prev_hip_y) >= 0.14:
                            rapid_drop = True

            hist.append((timestamp, hip_y_norm, torso_len, l_wrist, r_wrist))

            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            aspect = bw / float(bh)

            # Evaluate horizontal fall posture ONLY when full torso (shoulders+hips) is visible
            fall_candidate = bool(
                torso_angle is not None
                and torso_angle >= self.fall_torso_angle_deg
                and (aspect >= self.fall_aspect_ratio or rapid_drop or torso_angle >= 65.0)
            )
            if fall_candidate:
                self._fall_streaks[state_key] = self._fall_streaks.get(state_key, 0) + 1
            else:
                self._fall_streaks[state_key] = max(0, self._fall_streaks.get(state_key, 0) - 1)
            is_fall = self._fall_streaks[state_key] >= 2 or (fall_candidate and rapid_drop and aspect >= self.fall_aspect_ratio)

            surge_candidate = wrist_speed_norm >= self.wrist_surge_norm
            if surge_candidate:
                self._surge_streaks[state_key] = self._surge_streaks.get(state_key, 0) + 1
            else:
                self._surge_streaks[state_key] = max(0, self._surge_streaks.get(state_key, 0) - 1)
            is_surge = self._surge_streaks[state_key] >= 2

            if is_fall:
                posture = "fallen"
                pose_score_i = min(0.95, 0.65 + (torso_angle or 60.0) / 300.0)
            elif hip_mid is None:
                posture = "upper_body"
                pose_score_i = min(0.75, 0.35 * (wrist_speed_norm / max(self.wrist_surge_norm, 0.1))) if is_surge else 0.0
            elif ankle_mid is not None and abs(ankle_mid[1] - hip_mid[1]) < 0.70 * torso_len:
                posture = "crouching"
                pose_score_i = 0.42
            elif knee_mid is not None and abs(knee_mid[1] - hip_mid[1]) < 0.45 * torso_len:
                posture = "crouching"
                pose_score_i = 0.38
            else:
                posture = "upright"
                pose_score_i = min(0.75, 0.55 + 0.1 * (wrist_speed_norm / max(self.wrist_surge_norm, 0.1))) if is_surge else 0.0

            if is_fall:
                fall_any = True
            if is_surge:
                surge_any = True
                pose_score_i = max(pose_score_i, 0.62)

            max_pose_score = max(max_pose_score, pose_score_i)
            postures.append(posture)
            observations.append(
                PoseObservation(
                    track_id=best_tid,
                    bbox_xyxy=(x1, y1, x2, y2),
                    posture=posture,
                    torso_angle_deg=round(torso_angle, 1) if torso_angle is not None else None,
                    wrist_speed_norm=round(wrist_speed_norm, 2),
                    is_fall=is_fall,
                    is_surge=is_surge,
                    keypoints_xy=kp_xy,
                    keypoints_conf=kp_cf,
                )
            )

        # Prune inactive person keys
        for k in list(self._pose_history):
            if k not in active_keys:
                del self._pose_history[k]
                self._fall_streaks.pop(k, None)
                self._surge_streaks.pop(k, None)

        summary = ", ".join(sorted(set(postures))) if postures else "none"
        return PoseAnalysisResult(
            timestamp=timestamp,
            persons_analyzed=len(observations),
            posture_summary=summary,
            pose_score=round(max_pose_score, 4),
            fall_detected=fall_any,
            surge_detected=surge_any,
            inference_ms=round(inference_ms, 2),
            runtime_backend=self.active_runtime,
            poses=observations,
        )

    def analyze(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection] = (),
        timestamp: float | None = None,
    ) -> PoseAnalysisResult | None:
        """Run selective strided YOLO11n-pose only when a person is present in the frame."""
        if not self.enabled:
            return None
        ts = timestamp if timestamp is not None else time.time()
        self._frame_counter += 1

        person_present = any(d.label.lower() == "person" for d in detections)
        if not person_present:
            self._last_result = None
            return PoseAnalysisResult(
                timestamp=ts,
                persons_analyzed=0,
                posture_summary="none",
                pose_score=0.0,
                fall_detected=False,
                surge_detected=False,
                inference_ms=0.0,
                runtime_backend=self.active_runtime,
                poses=[],
            )

        if self._last_result is not None and (self._frame_counter % self.pose_stride != 0):
            return PoseAnalysisResult(
                timestamp=ts,
                persons_analyzed=self._last_result.persons_analyzed,
                posture_summary=self._last_result.posture_summary,
                pose_score=self._last_result.pose_score,
                fall_detected=self._last_result.fall_detected,
                surge_detected=self._last_result.surge_detected,
                inference_ms=0.0,
                runtime_backend=self._last_result.runtime_backend,
                poses=self._last_result.poses,
            )

        self.load()
        with self._lock:
            t0 = time.perf_counter()
            results = self._model.predict(
                source=frame,
                imgsz=self.imgsz,
                conf=self.confidence_threshold,
                device=self.device if self.active_runtime == "pytorch" else "cpu",
                verbose=False,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0

        boxes_xyxy: list[tuple[int, int, int, int]] = []
        kp_xy = np.empty((0, 17, 2), dtype=np.float32)
        kp_cf = np.empty((0, 17), dtype=np.float32)

        if results:
            res = results[0]
            if res.keypoints is not None and res.boxes is not None and len(res.boxes) > 0:
                boxes_arr = res.boxes.xyxy.cpu().numpy()
                kp_xy = res.keypoints.xy.cpu().numpy()
                kp_cf = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(kp_xy.shape[:2], dtype=np.float32)
                boxes_xyxy = [tuple(int(round(v)) for v in row) for row in boxes_arr]

        out = self.evaluate_keypoints(
            boxes_xyxy=boxes_xyxy,
            keypoints_xy=kp_xy,
            keypoints_conf=kp_cf,
            frame_shape=frame.shape[:2],
            timestamp=ts,
            detections=detections,
            inference_ms=infer_ms,
        )
        self._last_result = out
        return out

    @staticmethod
    def draw_pose_overlay(frame: np.ndarray, pose_result: PoseAnalysisResult | None) -> np.ndarray:
        """Draw crisp skeleton keypoints & fall/surge posture tags onto an already-copied frame."""
        if pose_result is None or not pose_result.poses:
            return frame
        for p in pose_result.poses:
            color = (0, 60, 255) if (p.is_fall or p.is_surge) else (255, 210, 60)
            xy = p.keypoints_xy
            cf = p.keypoints_conf
            for i1, i2 in _SKELETON_EDGES:
                if i1 < len(xy) and i2 < len(xy) and cf[i1] >= 0.35 and cf[i2] >= 0.35:
                    pt1 = (int(round(xy[i1][0])), int(round(xy[i1][1])))
                    pt2 = (int(round(xy[i2][0])), int(round(xy[i2][1])))
                    if pt1[0] > 0 and pt1[1] > 0 and pt2[0] > 0 and pt2[1] > 0:
                        cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)
            for k in range(min(17, len(xy))):
                if cf[k] >= 0.35 and xy[k][0] > 0 and xy[k][1] > 0:
                    cv2.circle(frame, (int(round(xy[k][0])), int(round(xy[k][1]))), 3, color, -1)
            x1, y1, _, _ = p.bbox_xyxy
            tag = f"Pose: {p.posture}" + (f" ({p.torso_angle_deg:.0f}deg)" if p.torso_angle_deg is not None else "")
            cv2.putText(frame, tag, (x1 + 4, max(44, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
        return frame
