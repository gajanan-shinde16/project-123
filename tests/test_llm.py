"""Unit tests for Phase 6 Ollama incident reasoner and deterministic grounded fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace

from modules.fusion import FusedIncident, ModalityObservation
from modules.llm import IncidentReasoner


def _sample_incident() -> FusedIncident:
    t0 = 1700000000.0
    obs = [
        ModalityObservation(
            modality="visual",
            timestamp=t0,
            category="restricted_zone_entry",
            confidence=0.88,
            is_alert=True,
            description="person (#1) inside Entryway Restricted Zone (dwell=3.0s)",
            reliability=1.0,
        ),
        ModalityObservation(
            modality="audio",
            timestamp=t0 + 0.8,
            category="glass_breaking",
            confidence=0.82,
            is_alert=True,
            description="Audio 'glass_breaking' (Shatter, raw_prob=0.35)",
            reliability=0.95,
        ),
        ModalityObservation(
            modality="iot",
            timestamp=t0 + 1.2,
            category="iot_door_contact",
            confidence=0.95,
            is_alert=True,
            description="door_front (Front Door) OPEN: 1.0 bool",
            reliability=0.9,
        ),
    ]
    return FusedIncident(
        incident_id="inc_001",
        timestamp=t0 + 1.2,
        category="break_in_intrusion",
        severity="Critical",
        is_incident=True,
        fused_confidence=0.94,
        modality_scores={"visual": 0.88, "audio": 0.82, "iot": 0.95},
        modality_weights={"visual": 0.46, "audio": 0.29, "iot": 0.25},
        active_modalities=["visual", "audio", "iot"],
        missing_modalities=[],
        observations=obs,
        evidence_summary=" | ".join(o.description for o in obs),
        correlation_span_sec=1.2,
    )


def test_deterministic_fallback_when_ollama_unreachable() -> None:
    inc = _sample_incident()
    reasoner = IncidentReasoner(enabled=True, host="http://127.0.0.1:59999", timeout_sec=0.5)
    res = reasoner.reason(inc)
    assert res.used_llm is False
    assert res.provider == "deterministic_fallback"
    assert "break in intrusion" in res.summary.lower()
    assert "0.94" in res.summary
    assert "glass_breaking" in res.summary or "Shatter" in res.summary
    assert res.grounded_evidence_count == 3
    assert res.fallback_reason is not None


def test_evidence_prompt_contains_only_verified_observations() -> None:
    inc = _sample_incident()
    payload = IncidentReasoner.build_evidence_payload(inc)
    prompt = IncidentReasoner.build_prompt(payload)
    assert "Do NOT invent" in prompt
    assert "Entryway Restricted Zone" in prompt
    assert "glass_breaking" in prompt
    assert "door_front" in prompt


def test_mocked_ollama_response_parsing_and_memory(monkeypatch) -> None:
    inc = _sample_incident()
    reasoner = IncidentReasoner(enabled=True, host="http://127.0.0.1:11434", model="qwen2.5:1.5b")

    def fake_post(url, json=None, timeout=None):
        body = {
            "response": (
                '{"summary": "Critical break-in intrusion detected with person in restricted zone, '
                'glass breaking sound, and front door open.", '
                '"explanation": "Visual (0.88), audio (0.82), and IoT (0.95) corroborated within 1.2s for 0.94 fused confidence.", '
                '"recommended_action": "Verify live camera feed immediately and dispatch security response."}'
            ),
            "eval_duration": 420_000_000,
        }
        return SimpleNamespace(ok=True, raise_for_status=lambda: None, json=lambda: body)

    def fake_get(url, timeout=None):
        if url.endswith("/api/ps"):
            return SimpleNamespace(ok=True, json=lambda: {"models": [{"size": 1024 * 1024 * 980}]})
        return SimpleNamespace(ok=True, raise_for_status=lambda: None, json=lambda: {"models": []})

    monkeypatch.setattr("modules.llm.incident_reasoner.requests.post", fake_post)
    monkeypatch.setattr("modules.llm.incident_reasoner.requests.get", fake_get)

    res = reasoner.reason(inc)
    assert res.used_llm is True
    assert res.provider == "ollama"
    assert res.generation_time_ms == 420.0
    assert res.model_memory_mb == 980.0
    assert "break-in intrusion" in res.summary.lower()
