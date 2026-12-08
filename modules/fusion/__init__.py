"""Adaptive multimodal fusion and temporal event correlation."""

from modules.fusion.adaptive_fusion import AdaptiveMultimodalFusion, FusedIncident
from modules.fusion.event_correlation import CorrelatedWindow, EventCorrelator, ModalityObservation
from modules.fusion.feature_fusion import extract_audio_observations, extract_iot_observations, extract_visual_observations

__all__ = [
    "AdaptiveMultimodalFusion",
    "CorrelatedWindow",
    "EventCorrelator",
    "FusedIncident",
    "ModalityObservation",
    "extract_audio_observations",
    "extract_iot_observations",
    "extract_visual_observations",
]
