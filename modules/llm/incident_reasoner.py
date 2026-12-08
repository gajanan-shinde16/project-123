"""Evidence-grounded local Ollama incident reasoner with deterministic fallback."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import psutil
import requests

from modules.common.config import AppConfig
from modules.common.logger import get_logger
from modules.fusion.adaptive_fusion import FusedIncident

logger = get_logger("llm.incident_reasoner")


@dataclass(frozen=True)
class ReasoningResult:
    """Structured explanation and recommended operator action for one fused incident."""

    incident_id: str
    summary: str
    explanation: str
    recommended_action: str
    used_llm: bool
    provider: str
    model_name: str
    response_latency_ms: float
    generation_time_ms: float
    model_memory_mb: float
    grounded_evidence_count: int
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IncidentReasoner:
    """Generates concise incident narratives strictly from structured fusion evidence."""

    def __init__(
        self,
        enabled: bool = True,
        host: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:1.5b",
        timeout_sec: float = 20.0,
        keep_alive: str = "60s",
        temperature: float = 0.1,
        max_tokens: int = 180,
    ) -> None:
        self.enabled = bool(enabled)
        self.host = host.rstrip("/")
        self.model = model
        self.timeout_sec = float(timeout_sec)
        self.keep_alive = keep_alive
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self._offline_until_ts = 0.0

    @classmethod
    def from_app_config(cls, config: AppConfig) -> "IncidentReasoner":
        """Build IncidentReasoner from model_config.yaml `llm` section."""
        llm_cfg = config.models.get("llm", {})
        return cls(
            enabled=bool(llm_cfg.get("enabled", True)),
            host=str(llm_cfg.get("host", "http://127.0.0.1:11434")),
            model=str(llm_cfg.get("model", "qwen2.5:1.5b")),
            timeout_sec=float(llm_cfg.get("timeout_sec", 20.0)),
            keep_alive=str(llm_cfg.get("keep_alive", "60s")),
            temperature=float(llm_cfg.get("temperature", 0.1)),
            max_tokens=int(llm_cfg.get("max_tokens", 180)),
        )

    def check_availability(self) -> dict[str, Any]:
        """Probe local Ollama `/api/tags` and verify whether target model is available."""
        if not self.enabled:
            return {"available": False, "reason": "LLM disabled in config", "models": []}
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=2.0)
            resp.raise_for_status()
            models = [str(m.get("name", "")) for m in resp.json().get("models", [])]
            has_target = any(m == self.model or m.startswith(self.model.split(":")[0]) for m in models)
            return {"available": True, "models": models, "target_model_ready": has_target}
        except Exception as exc:
            return {"available": False, "reason": str(exc), "models": [], "target_model_ready": False}

    def measure_ollama_memory_mb(self) -> float:
        """Estimate resident memory consumed by Ollama runner processes or `/api/ps`."""
        try:
            resp = requests.get(f"{self.host}/api/ps", timeout=1.5)
            if resp.ok:
                models = resp.json().get("models", [])
                total_bytes = sum(int(m.get("size", 0)) for m in models)
                if total_bytes > 0:
                    return round(total_bytes / (1024**2), 2)
        except Exception:
            pass

        rss = 0.0
        for proc in psutil.process_iter(["name", "memory_info"]):
            try:
                name = (proc.info.get("name") or "").lower()
                if "ollama" in name and proc.info.get("memory_info") is not None:
                    rss += proc.info["memory_info"].rss / (1024**2)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return round(rss, 2)

    @staticmethod
    def build_evidence_payload(incident: FusedIncident) -> dict[str, Any]:
        """Build strictly structured, minimal JSON evidence passed to the LLM."""
        iso_time = datetime.fromtimestamp(incident.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        obs_items = [
            {
                "modality": o.modality,
                "time": datetime.fromtimestamp(o.timestamp).strftime("%H:%M:%S"),
                "category": o.category,
                "confidence": round(float(o.confidence), 3),
                "detail": o.description,
            }
            for o in incident.observations
        ]
        return {
            "incident_id": incident.incident_id,
            "timestamp": iso_time,
            "category": incident.category,
            "severity": incident.severity,
            "fused_confidence": round(float(incident.fused_confidence), 3),
            "modality_scores": incident.modality_scores,
            "modality_weights": incident.modality_weights,
            "active_modalities": incident.active_modalities,
            "missing_modalities": incident.missing_modalities,
            "evidence": obs_items,
        }

    @staticmethod
    def build_prompt(evidence_payload: dict[str, Any]) -> str:
        """Construct a tightly grounded prompt forbidding invented facts."""
        evidence_json = json.dumps(evidence_payload, indent=2)
        return (
            "You are a residential security analyst assistant. "
            "Use ONLY the structured JSON evidence below. "
            "Do NOT invent any person identities, objects, sounds, sensor readings, rooms, or timestamps "
            "that are not explicitly in the JSON.\n\n"
            "Return valid JSON with exactly three string keys:\n"
            '- "summary": 1-2 concise sentences summarizing what was detected.\n'
            '- "explanation": 1-2 sentences explaining why the incident was flagged, citing modality scores, timestamps, and confidence.\n'
            '- "recommended_action": 1 concise operator action matching the severity.\n\n'
            f"EVIDENCE JSON:\n{evidence_json}\n"
        )

    @staticmethod
    def _recommended_action_for_incident(incident: FusedIncident) -> str:
        cat = incident.category
        sev = incident.severity
        if "fire" in cat or "smoke" in cat:
            return "Immediately inspect the monitored area for smoke or fire, verify sensor readings, and initiate emergency safety protocol if confirmed."
        if sev == "Critical" or cat == "break_in_intrusion":
            return "Immediate live camera verification and operator intervention recommended; trigger audible alarm and prepare security dispatch if intrusion is confirmed."
        if sev == "High" or cat == "unauthorized_entry":
            return "Verify live video feed and entryway status immediately and log operator acknowledgement."
        if sev == "Medium":
            return "Review live feed and recent multimodal timeline to confirm whether activity is authorized."
        return "Continue passive monitoring and review event log if activity persists."

    def generate_deterministic_reasoning(
        self,
        incident: FusedIncident,
        fallback_reason: str | None = None,
    ) -> ReasoningResult:
        """Produce strictly evidence-grounded explanation without requiring an LLM."""
        t0 = time.perf_counter()
        iso_time = datetime.fromtimestamp(incident.timestamp).strftime("%Y-%m-%d %H:%M:%S")
        obs_descriptions = [o.description for o in incident.observations[:5]]
        evidence_text = "; ".join(obs_descriptions) if obs_descriptions else "no abnormal evidence recorded"

        if incident.is_incident:
            summary = (
                f"{incident.severity} security incident ({incident.category.replace('_', ' ')}) "
                f"detected at {iso_time} with fused confidence {incident.fused_confidence:.2f}. "
                f"Observed evidence: {evidence_text}."
            )
        else:
            summary = (
                f"Low-priority monitoring update at {iso_time} (confidence {incident.fused_confidence:.2f}): "
                f"{evidence_text}."
            )

        score_parts = [
            f"{m}={incident.modality_scores.get(m, 0.0):.2f} (w={incident.modality_weights.get(m, 0.0):.2f})"
            for m in incident.active_modalities
        ]
        missing_note = (
            f" Unavailable modalities renormalized out: {', '.join(incident.missing_modalities)}."
            if incident.missing_modalities
            else ""
        )
        explanation = (
            f"Flagged via adaptive multimodal fusion across {', '.join(incident.active_modalities)} "
            f"[{', '.join(score_parts)}] within a {incident.correlation_span_sec:.2f}s correlation span.{missing_note}"
        )
        action = self._recommended_action_for_incident(incident)
        gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return ReasoningResult(
            incident_id=incident.incident_id,
            summary=summary,
            explanation=explanation,
            recommended_action=action,
            used_llm=False,
            provider="deterministic_fallback",
            model_name="template_grounded",
            response_latency_ms=gen_ms,
            generation_time_ms=gen_ms,
            model_memory_mb=0.0,
            grounded_evidence_count=len(incident.observations),
            fallback_reason=fallback_reason,
        )

    @staticmethod
    def _parse_llm_json(raw_text: str) -> dict[str, str] | None:
        text = raw_text.strip()
        if "```" in text:
            text = text.replace("```json", "").replace("```", "").strip()
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
        if not isinstance(parsed, dict):
            return None
        summary = str(parsed.get("summary", "")).strip()
        explanation = str(parsed.get("explanation", "")).strip()
        action = str(parsed.get("recommended_action", "")).strip()
        if not summary or not explanation or not action:
            return None
        return {"summary": summary, "explanation": explanation, "recommended_action": action}

    def reason(self, incident: FusedIncident) -> ReasoningResult:
        """Generate grounded incident explanation via Ollama, falling back gracefully on error."""
        if not self.enabled:
            return self.generate_deterministic_reasoning(incident, fallback_reason="LLM disabled in configuration")
        now_ts = time.time()
        if now_ts < self._offline_until_ts:
            return self.generate_deterministic_reasoning(incident, fallback_reason="Ollama offline cooldown")

        payload = self.build_evidence_payload(incident)
        prompt = self.build_prompt(payload)
        req_body = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

        t0 = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.host}/api/generate",
                json=req_body,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            eval_ns = float(data.get("eval_duration", 0.0))
            gen_ms = round(eval_ns / 1e6, 2) if eval_ns > 0 else total_ms

            parsed = self._parse_llm_json(str(data.get("response", "")))
            if parsed is None:
                logger.warning("Ollama returned non-JSON or incomplete fields; using deterministic fallback.")
                return self.generate_deterministic_reasoning(incident, fallback_reason="Malformed LLM JSON output")

            mem_mb = self.measure_ollama_memory_mb()
            return ReasoningResult(
                incident_id=incident.incident_id,
                summary=parsed["summary"],
                explanation=parsed["explanation"],
                recommended_action=parsed["recommended_action"],
                used_llm=True,
                provider="ollama",
                model_name=self.model,
                response_latency_ms=total_ms,
                generation_time_ms=gen_ms,
                model_memory_mb=mem_mb,
                grounded_evidence_count=len(incident.observations),
                fallback_reason=None,
            )
        except Exception as exc:
            self._offline_until_ts = time.time() + 60.0
            logger.info("Ollama unavailable (%s); continuing with deterministic grounded explanation.", exc)
            return self.generate_deterministic_reasoning(incident, fallback_reason=str(exc))
