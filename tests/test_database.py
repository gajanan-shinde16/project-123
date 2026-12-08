"""Unit tests for SQLite database, alert manager cooldown/screenshots, and analytics helpers."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from modules.alerts import AlertManager
from modules.analytics import compute_live_analytics, generate_markdown_report, load_saved_evaluations
from modules.audio import AudioClassificationResult
from modules.common import get_project_root
from modules.database import SurveillanceDB
from modules.fusion import FusedIncident, ModalityObservation
from modules.iot import IoTSensorSimulator
from modules.llm import ReasoningResult
from modules.video import Detection


def test_sqlite_crud_and_filtering(tmp_path: Path) -> None:
    db = SurveillanceDB(tmp_path / "test_surv.db")
    try:
        ts = 1700000100.0
        db.log_detected_objects(
            [Detection(1, 0, "person", 0.91, (10, 20, 110, 220), (60, 220), ["Entryway"], ts)],
            inference_ms=21.5,
        )
        db.log_audio_event(
            AudioClassificationResult(ts, [], "glass_breaking", "Shatter", 0.41, True, 0.05, 1900.0, "pytorch_int8", "mic")
        )
        sim = IoTSensorSimulator()
        sim.set_scenario("break_in_scenario")
        db.log_sensor_events(sim.step(ts))
        db.log_performance_metric(ts, 18.5, 21.5, 8.2, 1920.0, 42.0, 74.0, 580.0)

        inc = FusedIncident(
            incident_id="inc_db_1",
            timestamp=ts,
            category="break_in_intrusion",
            severity="Critical",
            is_incident=True,
            fused_confidence=0.92,
            modality_scores={"visual": 0.9, "audio": 0.8, "iot": 0.95},
            modality_weights={"visual": 0.45, "audio": 0.30, "iot": 0.25},
            active_modalities=["visual", "audio", "iot"],
            missing_modalities=[],
            observations=[ModalityObservation("visual", ts, "restricted_zone_entry", 0.9, True, "person in Entryway")],
            evidence_summary="person in Entryway",
            correlation_span_sec=0.5,
        )
        reason = ReasoningResult(
            incident_id="inc_db_1",
            summary="Critical break-in detected at Entryway.",
            explanation="Multimodal evidence corroborated.",
            recommended_action="Verify live feed.",
            used_llm=False,
            provider="deterministic_fallback",
            model_name="template_grounded",
            response_latency_ms=0.2,
            generation_time_ms=0.2,
            model_memory_mb=0.0,
            grounded_evidence_count=1,
        )
        db.log_incident(inc, reason, screenshot_path="shot.jpg", processing_latency_ms=25.0)

        counts = db.get_summary_counts()
        assert counts["detected_objects"] == 1
        assert counts["audio_events"] == 1
        assert counts["sensor_events"] == 4
        assert counts["fused_incidents"] == 1
        assert counts["performance_metrics"] == 1

        crit = db.query_incidents(severity="Critical", keyword="Entryway")
        assert len(crit) == 1
        assert crit[0]["incident_id"] == "inc_db_1"
        assert crit[0]["modality_scores"]["visual"] == 0.9
        assert db.query_incidents(severity="Low") == []

        analytics = compute_live_analytics(db)
        assert analytics["severity_dist"]["Critical"] == 1
        assert analytics["object_dist"]["person"] == 1
    finally:
        db.close()


def test_alert_manager_cooldown_and_screenshot(tmp_path: Path) -> None:
    mgr = AlertManager(screenshots_dir=tmp_path / "shots", cooldown_sec=10.0, save_screenshots=True)
    ts = time.time()
    inc = FusedIncident(
        incident_id="a1",
        timestamp=ts,
        category="break_in_intrusion",
        severity="Critical",
        is_incident=True,
        fused_confidence=0.9,
        modality_scores={"visual": 0.9},
        modality_weights={"visual": 1.0},
        active_modalities=["visual"],
        missing_modalities=["audio", "iot"],
        observations=[],
        evidence_summary="test",
        correlation_span_sec=0.0,
    )
    reason = ReasoningResult("a1", "sum", "exp", "act", False, "deterministic_fallback", "t", 0.1, 0.1, 0.0, 0)
    frame = np.zeros((120, 160, 3), dtype=np.uint8)

    first = mgr.dispatch(inc, reason, annotated_frame=frame)
    assert first is not None
    assert first.screenshot_path is not None and Path(first.screenshot_path).exists()

    # Cooldown suppresses duplicate category alert within 10s
    inc2 = FusedIncident(**{**inc.__dict__, "incident_id": "a2", "timestamp": ts + 2.0})
    second = mgr.dispatch(inc2, reason, annotated_frame=frame)
    assert second is None

    # After cooldown expires, new alert emits cleanly
    inc3 = FusedIncident(**{**inc.__dict__, "incident_id": "a3", "timestamp": ts + 12.0})
    third = mgr.dispatch(inc3, reason, annotated_frame=frame)
    assert third is not None
    assert len(mgr.get_recent_alerts()) == 2


def test_analytics_artifacts_and_report(tmp_path: Path) -> None:
    results_dir = get_project_root() / "results"
    artifacts = load_saved_evaluations(results_dir)
    assert "csvs" in artifacts
    report_path = generate_markdown_report(results_dir, out_path=tmp_path / "eval.md")
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "| " in content


def test_engine_and_dashboard_imports(tmp_path: Path) -> None:
    from dashboard import (
        render_analytics_page,
        render_audio_page,
        render_evaluation_page,
        render_incidents_page,
        render_iot_page,
        render_live_monitoring_page,
    )
    from modules.common import load_config
    from modules.engine import SurveillanceEngine

    assert callable(render_live_monitoring_page)
    assert callable(render_audio_page)
    assert callable(render_iot_page)
    assert callable(render_incidents_page)
    assert callable(render_analytics_page)
    assert callable(render_evaluation_page)

    cfg = load_config()
    cfg.settings["paths"]["database"] = str(tmp_path / "engine_test.db")
    engine = SurveillanceEngine(cfg)
    try:
        engine.set_iot_scenario("break_in_scenario")
        snap = engine.get_live_snapshot()
        assert snap["running"] is False
        assert snap["iot_status"]["scenario"] == "break_in_scenario"
    finally:
        engine.shutdown()
