"""Live database analytics and experimental artifact loaders for the dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from modules.database.db import SurveillanceDB


def compute_live_analytics(db: SurveillanceDB) -> dict[str, Any]:
    """Compute live summary tables and distributions from SQLite."""
    counts = db.get_summary_counts()
    incidents = db.query_incidents(limit=500)
    perf_rows = db.query_recent_table("performance_metrics", limit=300)
    det_rows = db.query_recent_table("detected_objects", limit=500)

    inc_df = pd.DataFrame(incidents) if incidents else pd.DataFrame()
    perf_df = pd.DataFrame(perf_rows) if perf_rows else pd.DataFrame()
    det_df = pd.DataFrame(det_rows) if det_rows else pd.DataFrame()

    severity_dist = (
        inc_df["severity"].value_counts().to_dict() if not inc_df.empty else {}
    )
    category_dist = (
        inc_df["category"].value_counts().to_dict() if not inc_df.empty else {}
    )
    object_dist = (
        det_df["label"].value_counts().to_dict() if not det_df.empty else {}
    )

    return {
        "counts": counts,
        "incidents_df": inc_df,
        "perf_df": perf_df,
        "det_df": det_df,
        "severity_dist": severity_dist,
        "category_dist": category_dist,
        "object_dist": object_dist,
    }


def load_saved_evaluations(results_dir: Path) -> dict[str, Any]:
    """Load saved Phase 1-8 JSON/CSV artifacts when present without fabricating missing data."""
    metrics_dir = results_dir / "metrics"
    graphs_dir = results_dir / "graphs"
    artifacts: dict[str, Any] = {"metrics": {}, "csvs": {}, "graphs": {}}

    for fname in [
        "phase1_environment_report.json",
        "phase2_yolo_runtime_benchmark.json",
        "phase3_temporal_eval.json",
        "phase4_audio_eval.json",
        "phase5_fusion_eval.json",
        "phase6_llm_verification.json",
        "phase8_coco_eval.json",
        "phase8_edge_benchmark.json",
    ]:
        p = metrics_dir / fname
        if p.exists():
            try:
                artifacts["metrics"][fname] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                pass

    for csv_file in sorted(metrics_dir.glob("*.csv")) if metrics_dir.exists() else []:
        try:
            artifacts["csvs"][csv_file.name] = pd.read_csv(csv_file)
        except Exception:
            pass

    for img_file in sorted(graphs_dir.glob("*.png")) if graphs_dir.exists() else []:
        artifacts["graphs"][img_file.name] = str(img_file)

    return artifacts
