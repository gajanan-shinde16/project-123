"""Unit and integration tests for Phase 3 temporal feature extraction, CNN-ConvLSTM, and detector."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from modules.common import load_config
from modules.temporal import (
    CNNConvLSTMAnomalyNet,
    PoseAnomalyAnalyzer,
    SequenceClipBuilder,
    TemporalAnomalyDetector,
    TemporalMotionFeatures,
)
from modules.video import Detection, VideoProcessor, ZoneIntrusionEvent


def test_motion_features_static_vs_running_and_sudden_burst() -> None:
    extractor = TemporalMotionFeatures()
    static = np.full((240, 320, 3), 40, dtype=np.uint8)

    # Establish low-motion baseline across 12 static frames
    for idx in range(12):
        det = Detection(
            track_id=1,
            class_id=0,
            label="person",
            confidence=0.9,
            bbox_xyxy=(40, 60, 90, 160),  # height = 100
            footpoint=(65, 160),
            in_zones=[],
            timestamp=idx * 0.1,
        )
        metrics = extractor.extract(static, detections=[det], timestamp=idx * 0.1)
    assert metrics.motion_energy < 0.05
    assert metrics.max_track_speed_norm == 0.0

    # Inject rapid horizontal runner + large optical flow surge
    burst = np.full((240, 320, 3), 40, dtype=np.uint8)
    cv2.rectangle(burst, (160, 60), (210, 160), (230, 230, 230), -1)
    fast_det = Detection(
        track_id=1,
        class_id=0,
        label="person",
        confidence=0.9,
        bbox_xyxy=(160, 60, 210, 160),
        footpoint=(185, 160),
        in_zones=[],
        timestamp=1.2,
    )
    surge = extractor.extract(burst, detections=[fast_det], timestamp=1.2)
    assert surge.max_track_speed_norm > 2.0
    assert surge.sudden_motion_zscore > 2.0


def test_convlstm_forward_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    net = CNNConvLSTMAnomalyNet(in_channels=3, feat_channels=32, hidden_channels=32)
    net.eval()
    clips = torch.rand((2, 12, 3, 64, 64), dtype=torch.float32)
    with torch.no_grad():
        probs = net.predict_proba(clips)
    assert probs.shape == (2,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    ckpt_path = tmp_path / "convlstm_test.pt"
    net.save_checkpoint(
        ckpt_path,
        metadata={"dataset": "unit_test", "sequence_length": 12, "frame_size": [64, 64]},
    )
    loaded, meta = CNNConvLSTMAnomalyNet.load_checkpoint(ckpt_path, device="cpu")
    assert meta["trained"] is True
    assert meta["dataset"] == "unit_test"
    with torch.no_grad():
        probs2 = loaded.predict_proba(clips)
    assert torch.allclose(probs, probs2, atol=1e-5)


def test_detector_untrained_vs_trained_and_zone_loitering(tmp_path: Path) -> None:
    missing_ckpt = tmp_path / "does_not_exist.pt"
    detector = TemporalAnomalyDetector(
        convlstm_enabled=True,
        convlstm_checkpoint=missing_ckpt,
        dwell_time_threshold_sec=5.0,
    )
    frame = np.full((240, 320, 3), 80, dtype=np.uint8)
    zone_ev = ZoneIntrusionEvent(
        timestamp=10.0,
        zone_name="Entryway",
        track_id=3,
        label="person",
        confidence=0.9,
        dwell_sec=6.5,
        bbox_xyxy=(100, 80, 150, 200),
    )
    res = detector.analyze(frame, detections=[], zone_events=[zone_ev], timestamp=10.0)
    assert res.convlstm_trained is False
    assert res.convlstm_score is None
    assert any(ev.event_type == "unusual_zone_movement" for ev in res.events)
    assert len(res.score_history) == 1

    # Save a trained checkpoint and verify ConvLSTM scoring activates once clip fills
    ckpt = tmp_path / "convlstm_ready.pt"
    CNNConvLSTMAnomalyNet(in_channels=3, feat_channels=32, hidden_channels=32).save_checkpoint(
        ckpt,
        metadata={"sequence_length": 4, "frame_size": [64, 64]},
    )
    trained_detector = TemporalAnomalyDetector(
        convlstm_enabled=True,
        convlstm_checkpoint=ckpt,
        sequence_length=4,
        frame_size=(64, 64),
        convlstm_stride=1,
    )
    for i in range(4):
        out = trained_detector.analyze(frame, timestamp=float(i))
    assert out.convlstm_trained is True
    assert out.convlstm_score is not None
    assert 0.0 <= out.convlstm_score <= 1.0


def test_video_processor_with_temporal_enabled() -> None:
    cfg = load_config()
    processor = VideoProcessor.from_app_config(cfg, enable_temporal=True)
    frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    res = processor.process_single_frame(frame, timestamp=1.0)
    assert res.temporal_result is not None
    assert 0.0 <= res.temporal_result.combined_score <= 1.0


def _make_coco17(points: dict[int, tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    xy = np.zeros((1, 17, 2), dtype=np.float32)
    cf = np.zeros((1, 17), dtype=np.float32)
    for k, (x, y) in points.items():
        xy[0, k] = [x, y]
        cf[0, k] = 0.90
    return xy, cf


def test_pose_analyzer_fall_upper_body_and_wrist_surge() -> None:
    pose = PoseAnomalyAnalyzer(enabled=True, pose_stride=1, fall_torso_angle_deg=52.0, wrist_surge_norm=2.5)

    # 1. Close-up webcam upper-body only (no hips visible) must NOT trigger fall
    xy_ub, cf_ub = _make_coco17({5: (220, 260), 6: (340, 260), 9: (210, 380), 10: (350, 380)})
    r_ub = pose.evaluate_keypoints([(150, 120, 420, 470)], xy_ub, cf_ub, (480, 640), timestamp=1.0)
    assert r_ub.posture_summary == "upper_body"
    assert r_ub.fall_detected is False

    # 2. Rapid wrist surge on upper-body webcam across 2 pose ticks
    xy_s1, cf_s1 = _make_coco17({5: (220, 260), 6: (340, 260), 9: (210, 380), 10: (350, 120)})
    pose.evaluate_keypoints([(150, 120, 420, 470)], xy_s1, cf_s1, (480, 640), timestamp=1.2)
    xy_s2, cf_s2 = _make_coco17({5: (220, 260), 6: (340, 260), 9: (210, 380), 10: (560, 40)})
    r_s2 = pose.evaluate_keypoints([(150, 120, 420, 470)], xy_s2, cf_s2, (480, 640), timestamp=1.4)
    assert r_s2.surge_detected is True

    # 3. Upright full body -> upright, then horizontal collapse -> fall_detected
    pose.reset()
    xy_up, cf_up = _make_coco17({
        5: (290, 120), 6: (330, 120),
        11: (292, 230), 12: (328, 230),
        15: (292, 380), 16: (328, 380),
    })
    r_up = pose.evaluate_keypoints([(260, 80, 360, 400)], xy_up, cf_up, (480, 640), timestamp=2.0)
    assert r_up.posture_summary == "upright"
    assert r_up.fall_detected is False

    xy_fall, cf_fall = _make_coco17({
        5: (180, 355), 6: (185, 375),
        11: (305, 365), 12: (308, 382),
        15: (420, 370), 16: (425, 385),
    })
    pose.evaluate_keypoints([(150, 320, 440, 420)], xy_fall, cf_fall, (480, 640), timestamp=2.3)
    r_fall = pose.evaluate_keypoints([(150, 320, 440, 420)], xy_fall, cf_fall, (480, 640), timestamp=2.6)
    assert r_fall.fall_detected is True
    assert r_fall.posture_summary == "fallen"


def test_temporal_detector_warmup_suppresses_early_sudden_motion() -> None:
    detector = TemporalAnomalyDetector(convlstm_enabled=False, calibration_warmup_sec=5.0)
    static = np.full((240, 320, 3), 40, dtype=np.uint8)
    for i in range(10):
        detector.analyze(static, timestamp=i * 0.2)
    burst = np.full((240, 320, 3), 220, dtype=np.uint8)
    res = detector.analyze(burst, timestamp=2.2)
    assert not any(ev.event_type == "sudden_movement" for ev in res.events)
