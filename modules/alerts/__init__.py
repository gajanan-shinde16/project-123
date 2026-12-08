"""Dashboard alert dispatching, screenshot capture, and optional SMTP notifications."""

from __future__ import annotations

from modules.alerts.alert_manager import AlertManager, AlertRecord

__all__ = [
    "AlertManager",
    "AlertRecord",
]
