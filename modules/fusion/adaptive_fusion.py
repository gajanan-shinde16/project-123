"""Adaptive confidence-weighted multimodal fusion with missing-modality handling and baselines."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any

from modules.fusion.event_correlation import CorrelatedWindow, EventCorrelator, ModalityObservation


@dataclass
class FusedIncident:
    """Combined multimodal incident decision with modality attribution and severity."""

    incident_id: str
    timestamp: float
    category: str
    severity: str  # Normal | Low | Medium | High | Critical
    is_incident: bool
    fused_confidence: float
    modality_scores: dict[str, float]
    modality_weights: dict[str, float]
    active_modalities: list[str]
    missing_modalities: list[str]
    observations: list[ModalityObservation]
    evidence_summary: str
    correlation_span_sec: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize incident into JSON-friendly dictionary for LLM, DB, and dashboard."""
        data = asdict(self)
        data["observations"] = [o.to_dict() for o in self.observations]
        return data


class AdaptiveMultimodalFusion:
    """Combines visual, audio, and IoT modalities via adaptive reliability weighting."""

    def __init__(
        self,
        base_weights: dict[str, float] | None = None,
        adaptive_weighting: bool = True,
        single_modality_cap: float = 0.72,
        incident_threshold: float = 0.45,
        severity_thresholds: dict[str, float] | None = None,
        correlation_window_sec: float = 5.0,
    ) -> None:
        self.base_weights = dict(base_weights or {"visual": 0.45, "audio": 0.30, "iot": 0.25})
        self.adaptive_weighting = bool(adaptive_weighting)
        self.single_modality_cap = float(single_modality_cap)
        self.incident_threshold = float(incident_threshold)
        self.severity_thresholds = dict(
            severity_thresholds or {"low": 0.30, "medium": 0.48, "high": 0.68, "critical": 0.84}
        )
        self.correlator = EventCorrelator(correlation_window_sec=correlation_window_sec)

    @classmethod
    def from_config(cls, settings: dict[str, Any], model_cfg: dict[str, Any]) -> "AdaptiveMultimodalFusion":
        """Build AdaptiveMultimodalFusion from settings.yaml and model_config.yaml."""
        f_cfg = model_cfg.get("fusion", {})
        s_fusion = settings.get("fusion", {})
        return cls(
            base_weights=dict(f_cfg.get("base_weights", {"visual": 0.45, "audio": 0.30, "iot": 0.25})),
            adaptive_weighting=bool(f_cfg.get("adaptive_weighting", True)),
            single_modality_cap=float(f_cfg.get("single_modality_cap", 0.72)),
            incident_threshold=float(f_cfg.get("incident_threshold", 0.45)),
            severity_thresholds=dict(
                f_cfg.get("severity_thresholds", {"low": 0.30, "medium": 0.48, "high": 0.68, "critical": 0.84})
            ),
            correlation_window_sec=float(s_fusion.get("correlation_window_sec", 5.0)),
        )

    def _modality_score(self, obs_list: list[ModalityObservation]) -> tuple[float, float]:
        """Compute per-modality alert score and effective reliability within a window."""
        if not obs_list:
            return 0.0, 0.0
        alerts = [o for o in obs_list if o.is_alert]
        if not alerts:
            mean_rel = sum(o.reliability for o in obs_list) / len(obs_list)
            return 0.0, mean_rel

        peak_obs = max(alerts, key=lambda o: o.confidence)
        # Small bonus when multiple distinct alert types occur inside the same modality
        distinct_cats = len({a.category for a in alerts})
        multi_cat_bonus = min(0.10, 0.05 * max(0, distinct_cats - 1))
        score = min(0.99, peak_obs.confidence + multi_cat_bonus)
        return round(score, 4), round(peak_obs.reliability, 4)

    def _classify_category(self, alerts: list[ModalityObservation]) -> str:
        """Infer high-level security incident category from corroborating alerts."""
        if not alerts:
            return "normal"
        cats = {a.category for a in alerts}
        if "iot_smoke_gas" in cats or "iot_temperature" in cats:
            if "siren" in cats or "alarm" in cats or "restricted_zone_entry" in cats:
                return "fire_smoke_emergency"
            return "fire_smoke_hazard"
        if "glass_breaking" in cats and ("restricted_zone_entry" in cats or "iot_door_contact" in cats or "iot_pir" in cats):
            return "break_in_intrusion"
        if "restricted_zone_entry" in cats and ("iot_door_contact" in cats or "iot_pir" in cats):
            return "unauthorized_entry"
        if "pose_fall_detected" in cats:
            return "human_fall_emergency"
        if "gunshot" in cats or "screaming" in cats or "shouting" in cats:
            return "distress_or_acoustic_emergency"
        if "restricted_zone_entry" in cats:
            return "restricted_zone_entry"
        if "pose_aggression_surge" in cats:
            return "suspicious_physical_activity"
        if "prolonged_running" in cats or "sudden_movement" in cats or "unusual_zone_movement" in cats:
            return "unusual_movement_anomaly"
        if any(a.modality == "audio" for a in alerts):
            return next(a.category for a in alerts if a.modality == "audio")
        return alerts[0].category

    def _map_severity(self, score: float) -> str:
        if score >= self.severity_thresholds["critical"]:
            return "Critical"
        if score >= self.severity_thresholds["high"]:
            return "High"
        if score >= self.severity_thresholds["medium"]:
            return "Medium"
        if score >= self.severity_thresholds["low"]:
            return "Low"
        return "Normal"

    def fuse_window(self, window: CorrelatedWindow) -> FusedIncident:
        """Compute adaptive weighted fusion over a synchronized observation window."""
        scores: dict[str, float] = {}
        reliabilities: dict[str, float] = {}
        active_modalities: list[str] = []
        missing_modalities: list[str] = []

        for mod in EventCorrelator.MODALITIES:
            obs = window.by_modality.get(mod, [])
            if not obs:
                scores[mod] = 0.0
                reliabilities[mod] = 0.0
                missing_modalities.append(mod)
            else:
                s, rel = self._modality_score(obs)
                scores[mod] = s
                reliabilities[mod] = rel
                active_modalities.append(mod)

        # Renormalize weights across available modalities with optional adaptive reliability boost
        raw_weights: dict[str, float] = {}
        for mod in active_modalities:
            base_w = float(self.base_weights.get(mod, 0.0))
            rel = reliabilities[mod] if self.adaptive_weighting else 1.0
            # Adaptive emphasis: active alerting modality gets higher influence than silent passive ones
            activity_boost = 1.25 if (self.adaptive_weighting and scores[mod] > 0.0) else 1.0
            raw_weights[mod] = base_w * max(0.1, rel) * activity_boost

        weight_sum = sum(raw_weights.values())
        norm_weights: dict[str, float] = {m: 0.0 for m in EventCorrelator.MODALITIES}
        if weight_sum > 0.0:
            for mod, rw in raw_weights.items():
                norm_weights[mod] = round(rw / weight_sum, 4)

        weighted_sum = sum(norm_weights[m] * scores[m] for m in active_modalities)

        triggered_mods = [m for m in active_modalities if scores[m] >= 0.35]
        if len(triggered_mods) == 0:
            fused_conf = round(weighted_sum, 4)
        elif len(triggered_mods) == 1:
            # False-alert suppression: moderate uncorroborated spikes stay Low (< incident_threshold),
            # while strong isolated detections (>= 0.82) can still raise a capped Medium/High alert.
            only_mod = triggered_mods[0]
            blended = max(weighted_sum, 0.56 * scores[only_mod])
            fused_conf = round(min(self.single_modality_cap, blended), 4)
        elif len(triggered_mods) == 2:
            fused_conf = round(min(0.95, weighted_sum + 0.14 + 0.25 * max(scores[m] for m in triggered_mods)), 4)
        else:
            fused_conf = round(min(0.99, weighted_sum + 0.24 + 0.25 * max(scores[m] for m in triggered_mods)), 4)

        alerts = [o for o in window.observations if o.is_alert]
        category = self._classify_category(alerts)
        severity = self._map_severity(fused_conf)
        is_incident = bool(fused_conf >= self.incident_threshold and len(alerts) > 0)

        if alerts:
            summary_parts = [f"[{a.modality.upper()}] {a.description}" for a in alerts[:6]]
            evidence_summary = " | ".join(summary_parts)
        else:
            evidence_summary = "No security anomalies detected across active modalities."

        return FusedIncident(
            incident_id=uuid.uuid4().hex[:12],
            timestamp=window.anchor_timestamp,
            category=category,
            severity=severity,
            is_incident=is_incident,
            fused_confidence=fused_conf,
            modality_scores=scores,
            modality_weights=norm_weights,
            active_modalities=active_modalities,
            missing_modalities=missing_modalities,
            observations=alerts,
            evidence_summary=evidence_summary,
            correlation_span_sec=window.span_sec,
        )

    def update_and_fuse(
        self,
        observations: list[ModalityObservation],
        timestamp: float | None = None,
    ) -> FusedIncident:
        """Push new observations into the temporal correlator and fuse current window."""
        ts = timestamp if timestamp is not None else time.time()
        self.correlator.push_many(observations)
        window = self.correlator.collect_window(anchor_timestamp=ts)
        return self.fuse_window(window)

    @staticmethod
    def evaluate_unimodal_decision(
        window: CorrelatedWindow,
        modality: str,
        threshold: float = 0.50,
    ) -> tuple[bool, float]:
        """Unimodal baseline helper for ablation against multimodal fusion."""
        obs = [o for o in window.by_modality.get(modality, []) if o.is_alert]
        if not obs:
            return False, 0.0
        peak = max(o.confidence for o in obs)
        return peak >= threshold, round(peak, 4)
