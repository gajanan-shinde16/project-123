"""Unit and integration tests for Phase 3 temporal feature extraction, CNN-ConvLSTM, and detector."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from modules.common import load_config
from modules.temporal import (
    CNNConvLSTMAnomalyNet,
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
