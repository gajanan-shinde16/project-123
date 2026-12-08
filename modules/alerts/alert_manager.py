"""Real-time dashboard alert dispatch, cooldown filtering, and screenshot persistence."""

from __future__ import annotations

import os
import smtplib
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.common.logger import get_logger
from modules.fusion.adaptive_fusion import FusedIncident
from modules.llm.incident_reasoner import ReasoningResult

logger = get_logger("alerts.manager")


@dataclass(frozen=True)
class AlertRecord:
    """Published incident alert displayed on the dashboard and stored in history."""

    alert_id: str
    incident_id: str
    timestamp: float
    severity: str
    category: str
    confidence: float
    summary: str
    explanation: str
    recommended_action: str
    screenshot_path: str | None
    acknowledged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlertManager:
    """Manages alert cooldowns, dashboard notifications, screenshots, and optional SMTP."""

    def __init__(
        self,
        screenshots_dir: str | Path = "results/screenshots",
        cooldown_sec: float = 10.0,
        save_screenshots: bool = True,
        email_enabled: bool = False,
        max_in_memory: int = 200,
    ) -> None:
        self.screenshots_dir = Path(screenshots_dir)
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self.cooldown_sec = max(1.0, float(cooldown_sec))
        self.save_screenshots = bool(save_screenshots)
        self.email_enabled = bool(email_enabled)

        self._lock = threading.Lock()
        self._alerts: deque[AlertRecord] = deque(maxlen=max_in_memory)
        self._last_alert_ts_by_category: dict[str, float] = {}

    @classmethod
    def from_app_config(cls, config: Any) -> "AlertManager":
        alerts_cfg = config.settings.get("alerts", {})
        fusion_cfg = config.settings.get("fusion", {})
        return cls(
            screenshots_dir=config.resolve_path(config.settings["paths"]["screenshots_dir"]),
            cooldown_sec=float(fusion_cfg.get("alert_cooldown_sec", 10.0)),
            save_screenshots=bool(alerts_cfg.get("save_screenshots", True)),
            email_enabled=bool(alerts_cfg.get("email_enabled", False)),
            max_in_memory=int(alerts_cfg.get("max_in_memory_alerts", 200)),
        )

    def should_emit(self, category: str, timestamp: float) -> bool:
        """Return True if cooldown has elapsed for `category`."""
        with self._lock:
            last_ts = self._last_alert_ts_by_category.get(category, -1e9)
            return (timestamp - last_ts) >= self.cooldown_sec

    def _save_screenshot(self, frame: np.ndarray | None, incident_id: str, timestamp: float) -> str | None:
        if not self.save_screenshots or frame is None:
            return None
        fname = f"{int(timestamp)}_{incident_id}.jpg"
        out_path = self.screenshots_dir / fname
        try:
            cv2.imwrite(str(out_path), frame)
            return str(out_path)
        except Exception as exc:
            logger.warning("Failed to save incident screenshot %s: %s", out_path, exc)
            return None

    def _send_email_async(self, alert: AlertRecord) -> None:
        host = os.environ.get("SMTP_HOST", "").strip()
        port = int(os.environ.get("SMTP_PORT", "587") or 587)
        user = os.environ.get("SMTP_USERNAME", "").strip()
        pwd = os.environ.get("SMTP_PASSWORD", "").strip()
        recipient = os.environ.get("ALERT_RECIPIENT_EMAIL", "").strip()
        if not (host and user and pwd and recipient):
            return

        def _worker() -> None:
            try:
                msg = EmailMessage()
                msg["Subject"] = f"[{alert.severity}] Surveillance Alert: {alert.category}"
                msg["From"] = user
                msg["To"] = recipient
                msg.set_content(
                    f"Severity: {alert.severity}\n"
                    f"Confidence: {alert.confidence:.2f}\n\n"
                    f"Summary:\n{alert.summary}\n\n"
                    f"Explanation:\n{alert.explanation}\n\n"
                    f"Recommended Action:\n{alert.recommended_action}\n"
                )
                with smtplib.SMTP(host, port, timeout=10) as smtp:
                    smtp.starttls()
                    smtp.login(user, pwd)
                    smtp.send_message(msg)
            except Exception as exc:
                logger.warning("Optional SMTP alert failed: %s", exc)

        threading.Thread(target=_worker, name="SMTPAlertThread", daemon=True).start()

    def dispatch(
        self,
        incident: FusedIncident,
        reasoning: ReasoningResult,
        annotated_frame: np.ndarray | None = None,
        force: bool = False,
    ) -> AlertRecord | None:
        """Create and record an alert if incident passes cooldown."""
        if not incident.is_incident and not force:
            return None
        if not force and not self.should_emit(incident.category, incident.timestamp):
            return None

        screenshot_path = self._save_screenshot(annotated_frame, incident.incident_id, incident.timestamp)
        alert = AlertRecord(
            alert_id=uuid.uuid4().hex[:10],
            incident_id=incident.incident_id,
            timestamp=incident.timestamp,
            severity=incident.severity,
            category=incident.category,
            confidence=incident.fused_confidence,
            summary=reasoning.summary,
            explanation=reasoning.explanation,
            recommended_action=reasoning.recommended_action,
            screenshot_path=screenshot_path,
        )
        with self._lock:
            self._last_alert_ts_by_category[incident.category] = incident.timestamp
            self._alerts.append(alert)

        if self.email_enabled:
            self._send_email_async(alert)
        logger.info("Alert [%s] %s (conf=%.2f)", alert.severity, alert.category, alert.confidence)
        return alert

    def get_recent_alerts(self, limit: int = 50) -> list[AlertRecord]:
        """Return recent alerts newest-first."""
        with self._lock:
            return list(reversed(list(self._alerts)))[:limit]
