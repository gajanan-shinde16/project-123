"""Unit and integration tests for Phase 2 video capture, YOLO detection, tracking, and zones."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from modules.common import load_config
from modules.video import (
    RestrictedZone,
    VideoProcessor,
    VideoSourceConfig,
    VideoStreamReader,
    YoloObjectDetector,
)


def test_restricted_zone_polygon_checks() -> None:
    zone = RestrictedZone(
        name="Entryway",
        polygon=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        enabled=True,
    )
    assert zone.contains_point(320, 240, 640, 480) is True
    assert zone.contains_point(20, 20, 640, 480) is False

    disabled = RestrictedZone(name="Off", polygon=zone.polygon, enabled=False)
    assert disabled.contains_point(320, 240, 640, 480) is False


def test_video_stream_disconnect_graceful(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.mp4"
    reader = VideoStreamReader(
        VideoSourceConfig(source_type="video_file", video_file_path=str(missing_file))
    )
    assert reader.open() is False
    assert reader.status == "disconnected"
    assert reader.read_frame() is None


def test_video_file_read_and_loop(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    for idx in range(3):
        frame = np.full((240, 320, 3), idx * 40, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    reader = VideoStreamReader(
        VideoSourceConfig(
            source_type="video_file",
            video_file_path=str(clip),
            frame_width=320,
            frame_height=240,
            loop_video=True,
        )
    )
    assert reader.open() is True
    frames = [reader.read_frame() for _ in range(5)]
    reader.release()
    assert all(pkt is not None for pkt in frames)
    assert frames[-1].frame_id == 5


class _DummyBoxes:
    """Minimal mock mimicking Ultralytics Boxes container."""

    def __init__(self, track_id: int) -> None:
        self.xyxy = torch.tensor([[250.0, 140.0, 350.0, 360.0]])
        self.conf = torch.tensor([0.89])
        self.cls = torch.tensor([0.0])
        self.id = torch.tensor([float(track_id)])

    def __len__(self) -> int:
        return len(self.xyxy)


class _DummyYoloModel:
    """Minimal mock mimicking Ultralytics Results for deterministic tracking and zone unit tests."""

    names = {0: "person", 2: "car"}

    def __init__(self, track_id: int = 7) -> None:
        self.track_id = track_id

    def track(self, **kwargs):
        return [SimpleNamespace(boxes=_DummyBoxes(self.track_id), names=self.names)]


def test_track_persistence_and_zone_intrusion_event() -> None:
    zone = RestrictedZone(
        name="Entryway",
        polygon=[(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        enabled=True,
    )
    detector = YoloObjectDetector(
        min_track_frames=2,
        target_classes=["person"],
        restricted_zones=[zone],
    )
    detector._model = _DummyYoloModel(track_id=12)
    detector.active_runtime = "mock"
    detector._class_names = {0: "person"}

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # First sighting is filtered by min_track_frames=2
    r1 = detector.detect_and_track(frame, timestamp=100.0, persist_track=True)
    assert len(r1.detections) == 0
    assert len(r1.zone_events) == 0

    # Second sighting passes persistence filter and fires restricted zone event
    r2 = detector.detect_and_track(frame, timestamp=101.5, persist_track=True)
    assert len(r2.detections) == 1
    assert r2.detections[0].track_id == 12
    assert r2.detections[0].in_zones == ["Entryway"]
    assert len(r2.zone_events) == 1
    assert r2.zone_events[0].dwell_sec == 0.0

    # Third sighting updates dwell time
    r3 = detector.detect_and_track(frame, timestamp=104.0, persist_track=True)
    assert len(r3.zone_events) == 1
    assert r3.zone_events[0].dwell_sec == 2.5

    annotated = detector.draw_annotations(frame, r3, fps=20.0)
    assert annotated.shape == frame.shape


def test_real_yolo_single_frame_pipeline() -> None:
    import ultralytics

    cfg = load_config()
    processor = VideoProcessor.from_app_config(cfg)
    bus_img = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    frame = cv2.imread(str(bus_img))
    assert frame is not None

    # First frame passes with persistence=2 after second tracking call on same scene
    res1 = processor.process_single_frame(frame, timestamp=10.0)
    res2 = processor.process_single_frame(frame, timestamp=10.1)
    assert res2.annotated_frame.shape == frame.shape
    assert res2.detection_result.inference_ms > 0.0
    assert res2.telemetry is not None
    labels = {d.label for d in res2.detection_result.detections}
    assert "person" in labels or "bus" in labels
    assert res1.detection_result.runtime_backend in {"onnx", "openvino", "pytorch"}


def test_restricted_zone_overlap_vs_footpoint() -> None:
    zone = RestrictedZone(
        name="Entryway",
        polygon=[(0.15, 0.25), (0.85, 0.25), (0.85, 0.90), (0.15, 0.90)],
        enabled=True,
    )
    # Close-up webcam subject whose bottom y2=478 extends below zone bottom (432), yet overlaps box strongly
    closeup_bbox = (140, 150, 480, 478)
    footpoint = (310, 478)
    ratio = zone.bbox_overlap_ratio(closeup_bbox, 640, 480)
    assert ratio > 0.60
    assert zone.contains_detection(closeup_bbox, footpoint, 640, 480, mode="overlap", min_overlap=0.20) is True
    assert zone.contains_detection(closeup_bbox, footpoint, 640, 480, mode="footpoint") is False

    # Detector with default overlap mode marks closeup person inside Entryway
    detector = YoloObjectDetector(
        min_track_frames=1,
        target_classes=["person"],
        restricted_zones=[zone],
        zone_check_mode="overlap",
    )
    assert detector._target_onnx_path().name == "yolo11n.onnx"
    detector.imgsz = 320
    assert detector._target_onnx_path().name == "yolo11n_320.onnx"
