"""SQLite schema definitions for events, incidents, LLM summaries, and edge telemetry."""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS operators (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL DEFAULT 'operator',
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS detected_objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    track_id INTEGER,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    zone_name TEXT,
    bbox_json TEXT NOT NULL,
    inference_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_det_ts ON detected_objects(timestamp DESC);

CREATE TABLE IF NOT EXISTS audio_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    category TEXT NOT NULL,
    raw_label TEXT NOT NULL,
    confidence REAL NOT NULL,
    rms_energy REAL NOT NULL,
    is_alert INTEGER NOT NULL,
    inference_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audio_ts ON audio_events(timestamp DESC);

CREATE TABLE IF NOT EXISTS sensor_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    sensor_id TEXT NOT NULL,
    sensor_type TEXT NOT NULL,
    location TEXT NOT NULL,
    state TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    is_triggered INTEGER NOT NULL,
    source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sensor_ts ON sensor_events(timestamp DESC);

CREATE TABLE IF NOT EXISTS fused_incidents (
    incident_id TEXT PRIMARY KEY,
    timestamp REAL NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    confidence REAL NOT NULL,
    modality_scores_json TEXT NOT NULL,
    modality_weights_json TEXT NOT NULL,
    evidence_refs_json TEXT NOT NULL,
    screenshot_path TEXT,
    processing_latency_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inc_ts ON fused_incidents(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_inc_sev ON fused_incidents(severity);

CREATE TABLE IF NOT EXISTS incident_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incident_id TEXT NOT NULL,
    timestamp REAL NOT NULL,
    summary TEXT NOT NULL,
    explanation TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    used_llm INTEGER NOT NULL,
    response_latency_ms REAL NOT NULL,
    model_memory_mb REAL NOT NULL,
    FOREIGN KEY (incident_id) REFERENCES fused_incidents(incident_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_sum_inc ON incident_summaries(incident_id);

CREATE TABLE IF NOT EXISTS performance_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    fps REAL NOT NULL,
    yolo_latency_ms REAL NOT NULL,
    temporal_latency_ms REAL NOT NULL,
    audio_latency_ms REAL NOT NULL,
    cpu_percent REAL NOT NULL,
    ram_percent REAL NOT NULL,
    process_rss_mb REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_perf_ts ON performance_metrics(timestamp DESC);
"""
