"""YOLO11n object detection, ByteTrack tracking, and configurable restricted-zone analysis."""

from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.common.device_profiler import detect_compute_device
from modules.common.logger import get_logger

logger = get_logger("video.object_detection")


@dataclass(frozen=True)
class Detection:
    """Single tracked or detected object in a video frame."""

    track_id: int | None
    class_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    footpoint: tuple[int, int]
    in_zones: list[str]
    timestamp: float


@dataclass(frozen=True)
class ZoneIntrusionEvent:
    """Observable event triggered when a tracked entity enters or dwells in a restricted zone."""

    timestamp: float
    zone_name: str
    track_id: int | None
    label: str
    confidence: float
    dwell_sec: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass
class DetectionResult:
    """Complete detection output for one processed frame."""

    timestamp: float
    detections: list[Detection]
    zone_events: list[ZoneIntrusionEvent]
    inference_ms: float
    runtime_backend: str


@dataclass
class RestrictedZone:
    """Normalized polygon zone converted to frame pixel checks."""

    name: str
    polygon: list[tuple[float, float]]
    enabled: bool = True

    def pixel_polygon(self, frame_w: int, frame_h: int) -> np.ndarray:
        """Convert normalized [0, 1] polygon coordinates into int32 pixel coordinates."""
        pts = [[int(round(x * frame_w)), int(round(y * frame_h))] for x, y in self.polygon]
        return np.array(pts, dtype=np.int32)

    def contains_point(self, x: int, y: int, frame_w: int, frame_h: int) -> bool:
        """Return True if pixel point (x, y) lies inside or on the zone polygon."""
        if not self.enabled or len(self.polygon) < 3:
            return False
        poly = self.pixel_polygon(frame_w, frame_h)
        return cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0

    def bbox_overlap_ratio(self, bbox_xyxy: tuple[int, int, int, int], frame_w: int, frame_h: int) -> float:
        """Return fraction of detection bbox area overlapping this zone in [0, 1]."""
        if not self.enabled or len(self.polygon) < 3 or frame_w <= 0 or frame_h <= 0:
            return 0.0
        x1, y1, x2, y2 = bbox_xyxy
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        if box_area <= 0:
            return 0.0

        poly = self.pixel_polygon(frame_w, frame_h)
        px_min, py_min = int(np.min(poly[:, 0])), int(np.min(poly[:, 1]))
        px_max, py_max = int(np.max(poly[:, 0])), int(np.max(poly[:, 1]))
        ix1, iy1 = max(x1, px_min), max(y1, py_min)
        ix2, iy2 = min(x2, px_max), min(y2, py_max)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0

        if len(poly) == 4 and len(set(poly[:, 0].tolist())) == 2 and len(set(poly[:, 1].tolist())) == 2:
            return float((ix2 - ix1) * (iy2 - iy1)) / float(box_area)

        rw = max(1, min(64, x2 - x1))
        rh = max(1, min(64, y2 - y1))
        sx = rw / float(max(1, x2 - x1))
        sy = rh / float(max(1, y2 - y1))
        scaled_poly = np.round((poly - np.array([x1, y1], dtype=np.float32)) * np.array([sx, sy], dtype=np.float32)).astype(np.int32)
        mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.fillPoly(mask, [scaled_poly], 1)
        return float(mask.sum()) / float(rw * rh)

    def contains_detection(
        self,
        bbox_xyxy: tuple[int, int, int, int],
        footpoint: tuple[int, int],
        frame_w: int,
        frame_h: int,
        mode: str = "overlap",
        min_overlap: float = 0.20,
    ) -> bool:
        """Evaluate intrusion using bbox overlap (plus footpoint/center) or legacy footpoint-only."""
        if not self.enabled or len(self.polygon) < 3:
            return False
        if mode.strip().lower() == "footpoint":
            return self.contains_point(footpoint[0], footpoint[1], frame_w, frame_h)
        cx = int((bbox_xyxy[0] + bbox_xyxy[2]) * 0.5)
        cy = int((bbox_xyxy[1] + bbox_xyxy[3]) * 0.5)
        if self.contains_point(footpoint[0], footpoint[1], frame_w, frame_h) or self.contains_point(cx, cy, frame_w, frame_h):
            return True
        return self.bbox_overlap_ratio(bbox_xyxy, frame_w, frame_h) >= float(min_overlap)


class YoloObjectDetector:
    """YOLO11n detector with PyTorch/ONNX/OpenVINO support, tracking, and zone rules."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n.pt",
        onnx_path: str | Path = "models/yolo11n.onnx",
        openvino_dir: str | Path = "models/yolo11n_openvino_model",
        runtime: str = "auto",
        device_preference: str = "auto",
        imgsz: int = 416,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        tracker: str = "bytetrack.yaml",
        min_track_frames: int = 2,
        target_classes: list[str] | None = None,
        restricted_zones: list[RestrictedZone] | None = None,
        zone_check_mode: str = "overlap",
        zone_overlap_threshold: float = 0.20,
    ) -> None:
        self.model_path = Path(model_path)
        self.onnx_path = Path(onnx_path)
        self.openvino_dir = Path(openvino_dir)
        self._default_imgsz = int(imgsz)
        self._default_onnx_path = Path(onnx_path)
        self._default_model_stem = self.model_path.stem
        self.requested_runtime = runtime.strip().lower()
        self.device = detect_compute_device(device_preference)
        self.imgsz = int(imgsz)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.tracker = tracker
        self.min_track_frames = max(1, int(min_track_frames))
        self.target_classes = {c.strip().lower() for c in target_classes} if target_classes else set()
        self.restricted_zones = restricted_zones or []
        self.zone_check_mode = zone_check_mode.strip().lower()
        self.zone_overlap_threshold = max(0.01, min(1.0, float(zone_overlap_threshold)))

        self._infer_lock = threading.Lock()
        self._model: Any = None
        self.active_runtime = "unloaded"
        self.active_model_artifact = str(self.model_path)
        self._track_seen_counts: dict[int, int] = {}
        self._zone_entry_times: dict[tuple[int, str], float] = {}
        self._class_names: dict[int, str] = {}

    @classmethod
    def from_config(cls, settings: dict[str, Any], model_cfg: dict[str, Any], project_root: Path) -> "YoloObjectDetector":
        """Construct YoloObjectDetector from loaded AppConfig dictionaries."""
        yolo = model_cfg.get("yolo", {})
        video = settings.get("video", {})
        edge = settings.get("edge", {})

        zones: list[RestrictedZone] = []
        for z in video.get("restricted_zones", []):
            zones.append(
                RestrictedZone(
                    name=str(z.get("name", "Restricted Zone")),
                    polygon=[(float(p[0]), float(p[1])) for p in z.get("polygon", [])],
                    enabled=bool(z.get("enabled", True)),
                )
            )

        def _resolve(rel: str) -> Path:
            p = Path(rel)
            return p if p.is_absolute() else (project_root / p).resolve()

        return cls(
            model_path=_resolve(str(yolo.get("model_path", "models/yolo11n.pt"))),
            onnx_path=_resolve(str(yolo.get("onnx_path", "models/yolo11n.onnx"))),
            openvino_dir=_resolve(str(yolo.get("openvino_dir", "models/yolo11n_openvino_model"))),
            runtime=str(yolo.get("runtime", "auto")),
            device_preference=str(edge.get("device_preference", "auto")),
            imgsz=int(yolo.get("imgsz", 416)),
            confidence_threshold=float(yolo.get("confidence_threshold", 0.35)),
            iou_threshold=float(yolo.get("iou_threshold", 0.45)),
            tracker=str(yolo.get("tracker", "bytetrack.yaml")),
            min_track_frames=int(yolo.get("min_track_frames", 2)),
            target_classes=list(yolo.get("target_classes", [])),
            restricted_zones=zones,
            zone_check_mode=str(video.get("zone_check_mode", yolo.get("zone_check_mode", "overlap"))),
            zone_overlap_threshold=float(video.get("zone_overlap_threshold", yolo.get("zone_overlap_threshold", 0.20))),
        )

    def _target_onnx_path(self) -> Path:
        """Resolve per-(model, imgsz) ONNX cache path so live resolution switches keep static ONNX shapes valid."""
        if self.model_path.stem == self._default_model_stem and self.imgsz == self._default_imgsz:
            return self._default_onnx_path
        return self.model_path.parent / f"{self.model_path.stem}_{self.imgsz}.onnx"

    def set_restricted_zones(self, zones: list[RestrictedZone]) -> None:
        """Update restricted zones live in a thread-safe manner."""
        with self._infer_lock:
            self.restricted_zones = list(zones)
            self._zone_entry_times.clear()

    def reconfigure(
        self,
        model_name: str | None = None,
        imgsz: int | None = None,
        confidence_threshold: float | None = None,
        zone_check_mode: str | None = None,
        zone_overlap_threshold: float | None = None,
    ) -> None:
        """Hot-swap YOLO model variant, input size, confidence, or zone check mode safely."""
        with self._infer_lock:
            reload_needed = False
            if model_name is not None:
                stem = Path(model_name.strip()).stem
                new_pt = self.model_path.parent / f"{stem}.pt"
                if new_pt != self.model_path:
                    self.model_path = new_pt
                    self.openvino_dir = self.model_path.parent / f"{stem}_openvino_model"
                    reload_needed = True
            if imgsz is not None and int(imgsz) != self.imgsz:
                self.imgsz = int(imgsz)
                if self.active_runtime == "onnx":
                    reload_needed = True
            self.onnx_path = self._target_onnx_path()
            if confidence_threshold is not None:
                self.confidence_threshold = float(confidence_threshold)
            if zone_check_mode is not None:
                self.zone_check_mode = zone_check_mode.strip().lower()
            if zone_overlap_threshold is not None:
                self.zone_overlap_threshold = max(0.01, min(1.0, float(zone_overlap_threshold)))
            if reload_needed and self._model is not None:
                self._model = None
                self.active_runtime = "unloaded"
                self._load_unlocked()

    def _select_model_source(self) -> tuple[str, str]:
        """Choose the fastest available model artifact according to runtime setting."""
        req = self.requested_runtime
        onnx_target = self._target_onnx_path()
        self.onnx_path = onnx_target
        if req == "auto" and self.device == "cpu" and not onnx_target.exists():
            # Auto-export ONNX once on fresh CPU deployments if onnx is installed
            try:
                import onnx  # noqa: F401

                logger.info("ONNX model missing on CPU host; exporting %s once for faster inference...", onnx_target.name)
                exported = self.export_optimized(fmt="onnx", imgsz=self.imgsz)
                if exported != onnx_target and exported.exists():
                    shutil.move(str(exported), str(onnx_target))
            except Exception as exc:
                logger.info("Skipping auto-ONNX export (%s); continuing with PyTorch.", exc)

        if req == "onnx" or (req == "auto" and self.device == "cpu" and onnx_target.exists()):
            if onnx_target.exists():
                return str(onnx_target), "onnx"
        if req == "openvino" or (req == "auto" and self.device == "cpu" and self.openvino_dir.exists()):
            if self.openvino_dir.exists():
                return str(self.openvino_dir), "openvino"
        return str(self.model_path), "pytorch"

    def load(self) -> None:
        """Load the YOLO model once into memory (downloads yolo11n.pt into models/ if missing)."""
        with self._infer_lock:
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        artifact, runtime_name = self._select_model_source()

        # If PyTorch artifact doesn't exist locally yet, let Ultralytics fetch by basename into models_dir
        if runtime_name == "pytorch" and not Path(artifact).exists():
            logger.info("Downloading pretrained YOLO weights to %s ...", artifact)
            tmp_model = YOLO(self.model_path.name)
            downloaded = Path(self.model_path.name)
            if downloaded.exists() and not self.model_path.exists():
                downloaded.replace(self.model_path)
                self._model = YOLO(str(self.model_path), task="detect")
            else:
                self._model = tmp_model
        else:
            self._model = YOLO(artifact, task="detect")

        self.active_runtime = runtime_name
        self.active_model_artifact = artifact
        self._class_names = {int(k): str(v) for k, v in getattr(self._model, "names", {}).items()}
        # Warm up tracking predictor once so ONNX/OpenVINO session loads only once
        warmup_frame = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self._model.track(
            source=warmup_frame,
            imgsz=self.imgsz,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            device=self.device if self.active_runtime == "pytorch" else "cpu",
            persist=True,
            tracker=self.tracker,
            verbose=False,
        )
        self.reset_tracking_state()
        logger.info(
            "Loaded YOLO detector (%s) using runtime=%s device=%s imgsz=%d",
            artifact,
            self.active_runtime,
            self.device,
            self.imgsz,
        )

    def export_optimized(self, fmt: str = "openvino", imgsz: int | None = None) -> Path:
        """Export the PyTorch YOLO weights to OpenVINO or ONNX for faster CPU inference."""
        from ultralytics import YOLO

        target_fmt = fmt.strip().lower()
        if target_fmt not in {"openvino", "onnx"}:
            raise ValueError(f"Unsupported export format: {fmt}")

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.model_path.exists():
            logger.info("Downloading pretrained YOLO weights to %s ...", self.model_path)
            YOLO(self.model_path.name)
            downloaded = Path(self.model_path.name)
            if downloaded.exists() and not self.model_path.exists():
                downloaded.replace(self.model_path)

        export_size = int(imgsz or self.imgsz)
        default_onnx = self.model_path.with_suffix(".onnx")
        backup_onnx = self.model_path.with_suffix(".onnx.bak")
        swapped = False
        if target_fmt == "onnx" and default_onnx.exists() and self._target_onnx_path() != default_onnx:
            shutil.move(str(default_onnx), str(backup_onnx))
            swapped = True
        try:
            pt_model = YOLO(str(self.model_path), task="detect")
            exported = Path(pt_model.export(format=target_fmt, imgsz=export_size, dynamic=False, simplify=True))
            if target_fmt == "onnx" and self._target_onnx_path() != default_onnx and exported.exists():
                dest = self._target_onnx_path()
                shutil.move(str(exported), str(dest))
                exported = dest
        finally:
            if swapped and backup_onnx.exists() and not default_onnx.exists():
                shutil.move(str(backup_onnx), str(default_onnx))
        logger.info("Exported YOLO %s model to %s", target_fmt, exported)
        return exported

    def reset_tracking_state(self) -> None:
        """Reset per-track persistence, tracker state, and zone dwell timers."""
        self._track_seen_counts.clear()
        self._zone_entry_times.clear()
        predictor = getattr(self._model, "predictor", None)
        trackers = getattr(predictor, "trackers", None) if predictor is not None else None
        if trackers:
            for trk in trackers:
                if hasattr(trk, "reset"):
                    trk.reset()

    def detect_and_track(
        self,
        frame: np.ndarray,
        timestamp: float | None = None,
        persist_track: bool = True,
    ) -> DetectionResult:
        """Run YOLO inference (and ByteTrack when `persist_track=True`) and evaluate zone rules."""
        ts = timestamp if timestamp is not None else time.time()
        h, w = frame.shape[:2]

        with self._infer_lock:
            self._load_unlocked()
            t0 = time.perf_counter()
            if persist_track:
                results = self._model.track(
                    source=frame,
                    imgsz=self.imgsz,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    device=self.device if self.active_runtime == "pytorch" else "cpu",
                    persist=True,
                    tracker=self.tracker,
                    verbose=False,
                )
            else:
                results = self._model.predict(
                    source=frame,
                    imgsz=self.imgsz,
                    conf=self.confidence_threshold,
                    iou=self.iou_threshold,
                    device=self.device if self.active_runtime == "pytorch" else "cpu",
                    verbose=False,
                )
            inference_ms = (time.perf_counter() - t0) * 1000.0

            detections: list[Detection] = []
            zone_events: list[ZoneIntrusionEvent] = []
            active_zone_keys: set[tuple[int, str]] = set()
            zones_snapshot = list(self.restricted_zones)
            check_mode = self.zone_check_mode
            overlap_thresh = self.zone_overlap_threshold

            if results:
                res = results[0]
                names = getattr(res, "names", None) or self._class_names
                boxes = res.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy_arr = boxes.xyxy.cpu().numpy()
                    conf_arr = boxes.conf.cpu().numpy()
                    cls_arr = boxes.cls.cpu().numpy().astype(int)
                    id_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                    for i in range(len(xyxy_arr)):
                        cls_id = int(cls_arr[i])
                        label = str(names.get(cls_id, cls_id))
                        if self.target_classes and label.lower() not in self.target_classes:
                            continue

                        track_id = int(id_arr[i]) if id_arr is not None else None
                        if persist_track and track_id is not None:
                            seen = self._track_seen_counts.get(track_id, 0) + 1
                            self._track_seen_counts[track_id] = seen
                            if seen < self.min_track_frames:
                                continue

                        x1, y1, x2, y2 = [int(round(v)) for v in xyxy_arr[i]]
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w - 1, x2), min(h - 1, y2)
                        foot_x = int((x1 + x2) / 2)
                        foot_y = y2
                        conf = float(conf_arr[i])

                        in_zones: list[str] = []
                        for zone in zones_snapshot:
                            if zone.contains_detection(
                                (x1, y1, x2, y2),
                                (foot_x, foot_y),
                                w,
                                h,
                                mode=check_mode,
                                min_overlap=overlap_thresh,
                            ):
                                in_zones.append(zone.name)
                                if label.lower() == "person" or not self.target_classes:
                                    key = (track_id if track_id is not None else -1, zone.name)
                                    active_zone_keys.add(key)
                                    entry_ts = self._zone_entry_times.setdefault(key, ts)
                                    dwell = max(0.0, ts - entry_ts)
                                    zone_events.append(
                                        ZoneIntrusionEvent(
                                            timestamp=ts,
                                            zone_name=zone.name,
                                            track_id=track_id,
                                            label=label,
                                            confidence=round(conf, 4),
                                            dwell_sec=round(dwell, 2),
                                            bbox_xyxy=(x1, y1, x2, y2),
                                        )
                                    )

                        detections.append(
                            Detection(
                                track_id=track_id,
                                class_id=cls_id,
                                label=label,
                                confidence=round(conf, 4),
                                bbox_xyxy=(x1, y1, x2, y2),
                                footpoint=(foot_x, foot_y),
                                in_zones=in_zones,
                                timestamp=ts,
                            )
                        )

            # Clean up zone timers for tracks that exited the zone
            stale_keys = [k for k in self._zone_entry_times if k not in active_zone_keys]
            for k in stale_keys:
                del self._zone_entry_times[k]

        return DetectionResult(
            timestamp=ts,
            detections=detections,
            zone_events=zone_events,
            inference_ms=round(inference_ms, 2),
            runtime_backend=self.active_runtime,
        )

    def draw_annotations(
        self,
        frame: np.ndarray,
        result: DetectionResult,
        fps: float = 0.0,
        status_text: str = "",
    ) -> np.ndarray:
        """Render restricted zones, tracked bounding boxes, IDs, and edge HUD onto a frame copy."""
        canvas = frame.copy()
        h, w = canvas.shape[:2]
        triggered_zones = {ev.zone_name for ev in result.zone_events}

        for zone in self.restricted_zones:
            if not zone.enabled:
                continue
            poly = zone.pixel_polygon(w, h)
            is_alert = zone.name in triggered_zones
            color = (0, 0, 255) if is_alert else (0, 190, 255)
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly], color)
            alpha = 0.22 if is_alert else 0.08
            cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
            cv2.polylines(canvas, [poly], isClosed=True, color=color, thickness=2)
            zx, zy = int(poly[0][0]), max(18, int(poly[0][1]) - 6)
            cv2.putText(canvas, zone.name, (zx, zy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        for det in result.detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            in_restricted = len(det.in_zones) > 0
            box_color = (0, 0, 255) if in_restricted else (40, 220, 90)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(canvas, det.footpoint, 4, box_color, -1)

            id_part = f"#{det.track_id} " if det.track_id is not None else ""
            text = f"{id_part}{det.label} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(canvas, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), box_color, -1)
            cv2.putText(canvas, text, (x1 + 4, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        hud = f"FPS: {fps:.1f} | YOLO({result.runtime_backend}): {result.inference_ms:.1f}ms | Objects: {len(result.detections)}"
        if status_text:
            hud = f"{hud} | {status_text}"
        cv2.rectangle(canvas, (0, 0), (w, 28), (20, 20, 20), -1)
        cv2.putText(canvas, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
        return canvas
