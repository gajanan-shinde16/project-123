"""Local Ollama LLM contextual reasoning with deterministic evidence-grounded fallback."""

from modules.llm.incident_reasoner import IncidentReasoner, ReasoningResult

__all__ = [
    "IncidentReasoner",
    "ReasoningResult",
]
