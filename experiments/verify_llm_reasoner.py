"""Phase 6 verification script for local Ollama LLM reasoning and deterministic fallback."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common import get_logger, load_config, setup_logging  # noqa: E402
from modules.fusion import FusedIncident, ModalityObservation  # noqa: E402
from modules.llm import IncidentReasoner  # noqa: E402


def main() -> int:
    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("verify_llm_reasoner")

    reasoner = IncidentReasoner.from_app_config(config)
    avail = reasoner.check_availability()
    print("\n=== Phase 6 LLM Availability ===")
    print(f"Host: {reasoner.host} | Target Model: {reasoner.model} | Status: {avail}")

    now = time.time()
    test_incident = FusedIncident(
        incident_id="demo_break_in",
        timestamp=now,
        category="break_in_intrusion",
        severity="Critical",
        is_incident=True,
        fused_confidence=0.93,
        modality_scores={"visual": 0.88, "audio": 0.81, "iot": 0.95},
        modality_weights={"visual": 0.46, "audio": 0.29, "iot": 0.25},
        active_modalities=["visual", "audio", "iot"],
        missing_modalities=[],
        observations=[
            ModalityObservation("visual", now - 1.0, "restricted_zone_entry", 0.88, True, "person (#1) inside Entryway Restricted Zone (dwell=2.5s)"),
            ModalityObservation("audio", now - 0.5, "glass_breaking", 0.81, True, "Audio 'glass_breaking' (Shatter, raw_prob=0.31)"),
            ModalityObservation("iot", now, "iot_door_contact", 0.95, True, "door_front (Front Door) OPEN: 1.0 bool"),
        ],
        evidence_summary="Correlated break-in evidence",
        correlation_span_sec=1.0,
    )

    res = reasoner.reason(test_incident)
    logger.info("Phase 6 reasoner result: used_llm=%s latency=%.2fms", res.used_llm, res.response_latency_ms)

    metrics_dir = config.resolve_path(config.settings["paths"]["results_dir"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "phase6_llm_verification.json"
    out_path.write_text(json.dumps({"ollama_availability": avail, "sample_output": res.to_dict()}, indent=2), encoding="utf-8")

    print("\n=== Phase 6 Incident Reasoner Output ===")
    print(f"Provider: {res.provider} | Used LLM: {res.used_llm} | Model: {res.model_name}")
    print(f"Response Latency: {res.response_latency_ms:.2f} ms | Generation Time: {res.generation_time_ms:.2f} ms | Memory: {res.model_memory_mb:.1f} MB")
    print(f"Summary: {res.summary}")
    print(f"Explanation: {res.explanation}")
    print(f"Recommended Action: {res.recommended_action}")
    print(f"Saved report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
