"""Phase 9 end-to-end integration and graceful failure-mode tests."""

from __future__ import annotations

import copy
import time
from pathlib import Path

import cv2
import numpy as np

from modules.common import load_config
from modules.engine import SurveillanceEngine
from modules.video import VideoSourceConfig


def _create_person_zone_video(path: Path) -> Path:
    """Create a synthetic video containing Ultralytics' bus.jpg (real person inside center zone)."""
    import ultralytics

    bus_img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    assert bus_img is not None
    frame = cv2.resize(bus_img, (640, 480))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 480))
    for _ in range(25):
        writer.write(frame)
    writer.release()
    return path


def test_end_to_end_engine_without_audio_or_ollama(tmp_path: Path) -> None:
    """Verify full SurveillanceEngine operates end-to-end when audio and Ollama are offline."""
    cfg = load_config()
    settings = copy.deepcopy(cfg.settings)
    models = copy.deepcopy(cfg.models)

    clip_path = _create_person_zone_video(tmp_path / "entryway.mp4")
    settings["paths"]["database"] = str(tmp_path / "e2e.db")
    settings["paths"]["screenshots_dir"] = str(tmp_path / "shots")
    settings["video"]["source_type"] = "video_file"
    settings["video"]["video_file_path"] = str(clip_path)
    settings["video"]["frame_skip"] = 1
    models["llm"]["host"] = "http://127.0.0.1:59999"  # Force Ollama offline fallback
    models["llm"]["timeout_sec"] = 0.2

    from modules.common.config import AppConfig

    test_cfg = AppConfig(project_root=cfg.project_root, settings=settings, models=models)
    engine = SurveillanceEngine(test_cfg)
    try:
        engine.set_iot_scenario("intrusion_door_pir")
        engine.start(enable_audio=False, enable_iot=True)

        deadline = time.time() + 10.0
        while time.time() < deadline:
            alerts = engine.alerts.get_recent_alerts(limit=5)
            if alerts:
                break
            time.sleep(0.25)

        snap = engine.get_live_snapshot()
        assert snap["running"] is True
        assert snap["video_result"] is not None
        assert snap["latest_incident"] is not None
        assert "audio" in snap["latest_incident"].missing_modalities

        alerts = engine.alerts.get_recent_alerts(limit=5)
        assert len(alerts) >= 1
        assert alerts[0].severity in {"Medium", "High", "Critical"}

        incidents = engine.db.query_incidents(limit=10)
        assert len(incidents) >= 1
        assert incidents[0]["provider"] == "deterministic_fallback"
        assert incidents[0]["screenshot_path"] is not None
        assert Path(incidents[0]["screenshot_path"]).exists()
    finally:
        engine.shutdown()


def test_engine_graceful_camera_disconnect(tmp_path: Path) -> None:
    """Verify engine stays responsive and runs IoT + fusion even when video source fails."""
    cfg = load_config()
    settings = copy.deepcopy(cfg.settings)
    models = copy.deepcopy(cfg.models)

    settings["paths"]["database"] = str(tmp_path / "disconnect.db")
    settings["paths"]["screenshots_dir"] = str(tmp_path / "shots")
    settings["video"]["source_type"] = "video_file"
    settings["video"]["video_file_path"] = str(tmp_path / "nonexistent.mp4")

    from modules.common.config import AppConfig

    test_cfg = AppConfig(project_root=cfg.project_root, settings=settings, models=models)
    engine = SurveillanceEngine(test_cfg)
    try:
        engine.set_iot_scenario("fire_smoke_hazard")
        engine.start(enable_audio=False, enable_iot=True)
        time.sleep(2.2)
        snap = engine.get_live_snapshot()
        assert snap["video_status"]["stream_status"] in {"disconnected", "reconnecting"}
        assert snap["iot_status"]["triggered_count"] == 2
        assert snap["latest_incident"] is not None
    finally:
        engine.shutdown()
