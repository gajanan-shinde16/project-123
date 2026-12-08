"""Modality feature adapters converting raw module outputs into normalized observations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from modules.fusion.event_correlation import ModalityObservation

if TYPE_CHECKING:
    from modules.audio.ast_classifier import AudioClassificationResult
    from modules.iot.sensor_simulator import SensorReading
    from modules.temporal.anomaly_detector import TemporalAnalysisResult
    from modules.video.object_detection import DetectionResult


_HIGH_RISK_OBJECTS = {"knife", "scissors"}


def extract_visual_observations(
    det_result: DetectionResult | None,
    temporal_result: TemporalAnalysisResult | None = None,
    stream_connected: bool = True,
) -> list[ModalityObservation]:
    """Convert YOLO detections, zone intrusions, and temporal scores into visual observations."""
    if det_result is None or not stream_connected:
        return []

    observations: list[ModalityObservation] = []
    ts = det_result.timestamp
    reliability = 1.0 if det_result.runtime_backend in {"onnx", "pytorch", "openvino"} else 0.9

    for ev in det_result.zone_events:
        dwell_boost = min(0.15, ev.dwell_sec / 40.0)
        conf = round(min(0.98, max(0.55, ev.confidence) + dwell_boost), 4)
        observations.append(
            ModalityObservation(
                modality="visual",
                timestamp=ev.timestamp,
                category="restricted_zone_entry",
                confidence=conf,
                is_alert=True,
                description=f"{ev.label} (#{ev.track_id}) inside {ev.zone_name} (dwell={ev.dwell_sec:.1f}s)",
                reliability=reliability,
                evidence={
                    "track_id": ev.track_id,
                    "label": ev.label,
                    "zone_name": ev.zone_name,
                    "dwell_sec": ev.dwell_sec,
                    "bbox_xyxy": list(ev.bbox_xyxy),
                },
            )
        )

    for det in det_result.detections:
        if det.label.lower() in _HIGH_RISK_OBJECTS:
            observations.append(
                ModalityObservation(
                    modality="visual",
                    timestamp=det.timestamp,
                    category="suspicious_object",
                    confidence=round(min(0.98, det.confidence + 0.1), 4),
                    is_alert=True,
                    description=f"Detected {det.label} (conf={det.confidence:.2f})",
                    reliability=reliability,
                    evidence={"track_id": det.track_id, "label": det.label, "bbox_xyxy": list(det.bbox_xyxy)},
                )
            )

    if temporal_result is not None:
        if temporal_result.events:
            top_ev = max(temporal_result.events, key=lambda e: e.confidence)
            observations.append(
                ModalityObservation(
                    modality="visual",
                    timestamp=temporal_result.timestamp,
                    category=top_ev.event_type,
                    confidence=round(float(top_ev.confidence), 4),
                    is_alert=True,
                    description=top_ev.description,
                    reliability=reliability,
                    evidence={
                        "baseline_score": temporal_result.baseline_score,
                        "convlstm_score": temporal_result.convlstm_score,
                        "combined_score": temporal_result.combined_score,
                    },
                )
            )
        elif temporal_result.is_anomaly:
            observations.append(
                ModalityObservation(
                    modality="visual",
                    timestamp=temporal_result.timestamp,
                    category="temporal_anomaly",
                    confidence=round(float(temporal_result.combined_score), 4),
                    is_alert=True,
                    description=f"Temporal motion anomaly score={temporal_result.combined_score:.2f}",
                    reliability=reliability,
                    evidence={"combined_score": temporal_result.combined_score},
                )
            )

    if not observations:
        # Emit non-alert heartbeat so fusion knows visual modality is actively online
        person_count = sum(1 for d in det_result.detections if d.label.lower() == "person")
        observations.append(
            ModalityObservation(
                modality="visual",
                timestamp=ts,
                category="normal_visual",
                confidence=0.0,
                is_alert=False,
                description=f"Visual stream active (objects={len(det_result.detections)}, persons={person_count})",
                reliability=reliability,
                evidence={"object_count": len(det_result.detections), "person_count": person_count},
            )
        )
    return observations


def extract_audio_observations(
    audio_result: AudioClassificationResult | None,
    mic_connected: bool = True,
) -> list[ModalityObservation]:
    """Convert AST classification output into a normalized audio ModalityObservation."""
    if audio_result is None or not mic_connected:
        return []

    if audio_result.is_alert:
        # Scale AST sigmoid probabilities (calibrated thresholds ~0.15-0.20) smoothly into [0.55, 0.98]
        scaled_conf = min(0.98, 0.45 + 1.15 * float(audio_result.confidence))
        return [
            ModalityObservation(
                modality="audio",
                timestamp=audio_result.timestamp,
                category=audio_result.detected_category,
                confidence=round(scaled_conf, 4),
                is_alert=True,
                description=f"Audio '{audio_result.detected_category}' ({audio_result.raw_label}, raw_prob={audio_result.confidence:.2f})",
                reliability=0.95 if audio_result.rms_energy >= 0.01 else 0.75,
                evidence={
                    "raw_label": audio_result.raw_label,
                    "raw_confidence": audio_result.confidence,
                    "rms_energy": audio_result.rms_energy,
                    "runtime": audio_result.runtime_backend,
                },
            )
        ]

    return [
        ModalityObservation(
            modality="audio",
            timestamp=audio_result.timestamp,
            category="normal_environment",
            confidence=0.0,
            is_alert=False,
            description=f"Normal audio ({audio_result.raw_label})",
            reliability=0.9,
            evidence={"raw_label": audio_result.raw_label, "rms_energy": audio_result.rms_energy},
        )
    ]


def extract_iot_observations(readings: Sequence[SensorReading]) -> list[ModalityObservation]:
    """Convert latest IoT sensor readings into normalized IoT ModalityObservations."""
    if not readings:
        return []

    observations: list[ModalityObservation] = []
    for r in readings:
        if r.is_triggered:
            observations.append(
                ModalityObservation(
                    modality="iot",
                    timestamp=r.timestamp,
                    category=f"iot_{r.sensor_type}",
                    confidence=round(float(r.confidence), 4),
                    is_alert=True,
                    description=f"{r.sensor_id} ({r.location}) {r.state}: {r.value} {r.unit}",
                    reliability=1.0 if r.source in {"mqtt", "serial"} else 0.9,
                    evidence=r.to_dict(),
                )
            )

    if not observations:
        observations.append(
            ModalityObservation(
                modality="iot",
                timestamp=max(r.timestamp for r in readings),
                category="iot_normal",
                confidence=0.0,
                is_alert=False,
                description="All IoT sensors normal",
                reliability=0.95,
                evidence={"sensor_count": len(readings)},
            )
        )
    return observations
