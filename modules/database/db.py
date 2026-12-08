"""Thread-safe SQLite database repository for surveillance logs, incidents, and metrics."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from modules.common.logger import get_logger
from modules.database.models import SCHEMA_SQL

logger = get_logger("database.db")


class SurveillanceDB:
    """Thread-safe SQLite storage manager using WAL journaling."""

    def __init__(self, db_path: str | Path = "data/surveillance.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            # Ensure default local operator record exists
            self._conn.execute(
                "INSERT OR IGNORE INTO operators (username, role, created_at) VALUES (?, ?, ?)",
                ("operator", "admin", time.time()),
            )
            self._conn.commit()
        logger.info("Initialized SQLite database at %s", self.db_path)

    def close(self) -> None:
        """Close the SQLite connection cleanly."""
        with self._lock:
            self._conn.close()

    def log_detected_objects(self, detections: list[Any], inference_ms: float) -> None:
        if not detections:
            return
        rows = [
            (
                float(d.timestamp),
                d.track_id,
                str(d.label),
                float(d.confidence),
                ",".join(d.in_zones) if d.in_zones else "",
                json.dumps(list(d.bbox_xyxy)),
                float(inference_ms),
            )
            for d in detections
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO detected_objects
                (timestamp, track_id, label, confidence, zone_name, bbox_json, inference_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def log_audio_event(self, audio_res: Any) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audio_events
                (timestamp, category, raw_label, confidence, rms_energy, is_alert, inference_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(audio_res.timestamp),
                    str(audio_res.detected_category),
                    str(audio_res.raw_label),
                    float(audio_res.confidence),
                    float(audio_res.rms_energy),
                    1 if audio_res.is_alert else 0,
                    float(audio_res.inference_ms),
                ),
            )
            self._conn.commit()

    def log_sensor_events(self, readings: list[Any]) -> None:
        if not readings:
            return
        rows = [
            (
                float(r.timestamp),
                str(r.sensor_id),
                str(r.sensor_type),
                str(r.location),
                str(r.state),
                float(r.value),
                str(r.unit),
                1 if r.is_triggered else 0,
                str(r.source),
            )
            for r in readings
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO sensor_events
                (timestamp, sensor_id, sensor_type, location, state, value, unit, is_triggered, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def log_incident(
        self,
        incident: Any,
        reasoning: Any,
        screenshot_path: str | None = None,
        processing_latency_ms: float = 0.0,
    ) -> None:
        """Persist a fused incident and its grounded summary atomically."""
        evidence_refs = [o.to_dict() for o in incident.observations]
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO fused_incidents
                (incident_id, timestamp, category, severity, confidence,
                 modality_scores_json, modality_weights_json, evidence_refs_json,
                 screenshot_path, processing_latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(incident.incident_id),
                    float(incident.timestamp),
                    str(incident.category),
                    str(incident.severity),
                    float(incident.fused_confidence),
                    json.dumps(incident.modality_scores),
                    json.dumps(incident.modality_weights),
                    json.dumps(evidence_refs),
                    screenshot_path,
                    float(processing_latency_ms),
                ),
            )
            self._conn.execute(
                """
                INSERT INTO incident_summaries
                (incident_id, timestamp, summary, explanation, recommended_action,
                 provider, model_name, used_llm, response_latency_ms, model_memory_mb)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(incident.incident_id),
                    float(incident.timestamp),
                    str(reasoning.summary),
                    str(reasoning.explanation),
                    str(reasoning.recommended_action),
                    str(reasoning.provider),
                    str(reasoning.model_name),
                    1 if reasoning.used_llm else 0,
                    float(reasoning.response_latency_ms),
                    float(reasoning.model_memory_mb),
                ),
            )
            self._conn.commit()

    def log_performance_metric(
        self,
        timestamp: float,
        fps: float,
        yolo_latency_ms: float,
        temporal_latency_ms: float,
        audio_latency_ms: float,
        cpu_percent: float,
        ram_percent: float,
        process_rss_mb: float,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO performance_metrics
                (timestamp, fps, yolo_latency_ms, temporal_latency_ms, audio_latency_ms,
                 cpu_percent, ram_percent, process_rss_mb)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(timestamp),
                    float(fps),
                    float(yolo_latency_ms),
                    float(temporal_latency_ms),
                    float(audio_latency_ms),
                    float(cpu_percent),
                    float(ram_percent),
                    float(process_rss_mb),
                ),
            )
            self._conn.commit()

    def query_incidents(
        self,
        severity: str | None = None,
        category: str | None = None,
        keyword: str | None = None,
        start_ts: float | None = None,
        end_ts: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Query joined incidents + LLM/fallback summaries with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if severity and severity != "All":
            clauses.append("f.severity = ?")
            params.append(severity)
        if category and category != "All":
            clauses.append("f.category = ?")
            params.append(category)
        if start_ts is not None:
            clauses.append("f.timestamp >= ?")
            params.append(float(start_ts))
        if end_ts is not None:
            clauses.append("f.timestamp <= ?")
            params.append(float(end_ts))
        if keyword:
            clauses.append("(s.summary LIKE ? OR s.explanation LIKE ? OR f.category LIKE ?)")
            like = f"%{keyword}%"
            params.extend([like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT f.*, s.summary, s.explanation, s.recommended_action,
                   s.provider, s.model_name, s.used_llm, s.response_latency_ms, s.model_memory_mb
            FROM fused_incidents f
            LEFT JOIN incident_summaries s
              ON s.id = (
                  SELECT MAX(id) FROM incident_summaries s2 WHERE s2.incident_id = f.incident_id
              )
            {where_sql}
            ORDER BY f.timestamp DESC
            LIMIT ?
        """
        params.append(int(limit))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["modality_scores"] = json.loads(d.pop("modality_scores_json", "{}"))
            d["modality_weights"] = json.loads(d.pop("modality_weights_json", "{}"))
            d["evidence_refs"] = json.loads(d.pop("evidence_refs_json", "[]"))
            results.append(d)
        return results

    def query_recent_table(self, table_name: str, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent rows from an allowed event/telemetry table."""
        allowed = {"detected_objects", "audio_events", "sensor_events", "performance_metrics"}
        if table_name not in allowed:
            raise ValueError(f"Unsupported table: {table_name}")
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM {table_name} ORDER BY timestamp DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_summary_counts(self) -> dict[str, int]:
        """Return row counts across main surveillance tables."""
        tables = ["detected_objects", "audio_events", "sensor_events", "fused_incidents", "performance_metrics"]
        counts: dict[str, int] = {}
        with self._lock:
            for tbl in tables:
                counts[tbl] = int(self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        return counts
