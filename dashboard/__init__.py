"""Streamlit 6-page surveillance dashboard package."""

from dashboard.analytics import render_analytics_page
from dashboard.audio import render_audio_page
from dashboard.evaluation import render_evaluation_page
from dashboard.incidents import render_incidents_page
from dashboard.iot import render_iot_page
from dashboard.monitoring import render_live_monitoring_page

__all__ = [
    "render_analytics_page",
    "render_audio_page",
    "render_evaluation_page",
    "render_incidents_page",
    "render_iot_page",
    "render_live_monitoring_page",
]
