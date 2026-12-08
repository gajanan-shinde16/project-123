"""Unit and integration tests for Phase 5 IoT simulation, MQTT/Serial parsing, and adaptive fusion."""

from __future__ import annotations

import pytest

from modules.audio import AudioClassificationResult
from modules.common import load_config
from modules.fusion import (
    AdaptiveMultimodalFusion,
    ModalityObservation,
    extract_audio_observations,
    extract_iot_observations,
    extract_visual_observations,
)
from modules.iot import IoTMQTTSerialHub, IoTSensorSimulator
from modules.video import Detection, DetectionResult, ZoneIntrusionEvent


def test_iot_simulator_scenarios_and_manual_override() -> None:
    sim = IoTSensorSimulator(seed=42)
    base = sim.step(timestamp=10.0)
    assert len(base) == 4
    assert all(not r.is_triggered for r in base)

    sim.set_scenario("fire_smoke_hazard")
    fire = sim.step(timestamp=11.0)
    triggered_types = {r.sensor_type for r in fire if r.is_triggered}
    assert triggered_types == {"smoke_gas", "temperature"}

    sim.trigger_sensor("door_contact", triggered=True)
    manual = sim.step(timestamp=12.0)
    door = [r for r in manual if r.sensor_type == "door_contact"][0]
    assert door.is_triggered is True
    assert door.state == "OPEN"

    sim.reset()
    restored = sim.step(timestamp=13.0)
    assert all(not r.is_triggered for r in restored)


def test_iot_hub_serial_json_ingestion() -> None:
    hub = IoTMQTTSerialHub(mode="simulated")
    readings = hub.ingest_payload(
        {"timestamp": 50.0, "pir": 1, "door": 1, "smoke_ppm": 25.0, "temp_c": 24.5},
        source="serial",
    )
    assert len(readings) == 4
    by_type = {r.sensor_type: r for r in readings}
    assert by_type["pir"].is_triggered is True
    assert by_type["door_contact"].is_triggered is True
    assert by_type["smoke_gas"].is_triggered is False
    assert by_type["pir"].source == "serial"


def test_adaptive_fusion_multimodal_corroboration_and_missing_modality() -> None:
    cfg = load_config()
    fusion = AdaptiveMultimodalFusion.from_config(cfg.settings, cfg.models)

    t0 = 100.0
    det_res = DetectionResult(
        timestamp=t0,
        detections=[
            Detection(
                track_id=1,
                class_id=0,
                label="person",
                confidence=0.88,
                bbox_xyxy=(150, 120, 260, 400),
                footpoint=(205, 400),
                in_zones=["Entryway Restricted Zone"],
                timestamp=t0,
            )
        ],
        zone_events=[
            ZoneIntrusionEvent(
                timestamp=t0,
                zone_name="Entryway Restricted Zone",
                track_id=1,
                label="person",
                confidence=0.88,
                dwell_sec=3.5,
                bbox_xyxy=(150, 120, 260, 400),
            )
        ],
        inference_ms=20.0,
        runtime_backend="onnx",
    )
    audio_res = AudioClassificationResult(
        timestamp=t0 + 1.0,
        top_predictions=[{"label": "Shatter", "category": "glass_breaking", "confidence": 0.42}],
        detected_category="glass_breaking",
        raw_label="Shatter",
        confidence=0.42,
        is_alert=True,
        rms_energy=0.05,
        inference_ms=1900.0,
        runtime_backend="pytorch_int8",
        source_label="mic",
    )
    sim = IoTSensorSimulator()
    sim.set_scenario("break_in_scenario")
    iot_readings = sim.step(timestamp=t0 + 1.5)

    obs = (
        extract_visual_observations(det_res)
        + extract_audio_observations(audio_res)
        + extract_iot_observations(iot_readings)
    )
    incident = fusion.update_and_fuse(obs, timestamp=t0 + 1.5)
    assert incident.is_incident is True
    assert incident.severity == "Critical"
    assert incident.category == "break_in_intrusion"
    assert incident.fused_confidence >= 0.84
    assert incident.missing_modalities == []
    assert abs(sum(incident.modality_weights.values()) - 1.0) < 1e-3

    # Test missing-modality weight renormalization (only visual & iot active)
    fusion2 = AdaptiveMultimodalFusion.from_config(cfg.settings, cfg.models)
    obs_no_audio = extract_visual_observations(det_res) + extract_iot_observations(iot_readings)
    inc_no_audio = fusion2.update_and_fuse(obs_no_audio, timestamp=t0 + 1.5)
    assert inc_no_audio.missing_modalities == ["audio"]
    assert inc_no_audio.modality_weights["audio"] == 0.0
    assert abs(sum(inc_no_audio.modality_weights.values()) - 1.0) < 1e-3
    assert inc_no_audio.is_incident is True


def test_single_modality_false_alert_suppression() -> None:
    fusion = AdaptiveMultimodalFusion()
    t0 = 200.0
    # Weak isolated single-modality trigger should stay capped and not become Critical
    obs = [
        ModalityObservation("visual", t0, "normal_visual", 0.0, False, "clear", 1.0),
        ModalityObservation("audio", t0, "normal_environment", 0.0, False, "quiet", 1.0),
        ModalityObservation("iot", t0, "iot_pir", 0.55, True, "PIR momentary flicker", 0.9),
    ]
    inc = fusion.update_and_fuse(obs, timestamp=t0)
    assert inc.fused_confidence <= 0.72
    assert inc.severity != "Critical"
    assert inc.is_incident is False
