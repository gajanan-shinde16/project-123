"""Page 5: Analytics (Event Distributions, FPS/Latency Curves, Modality Comparison & Confusion Matrices)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from modules.analytics import compute_live_analytics, load_saved_evaluations


def render_analytics_page(engine: Any) -> None:
    """Render Page 5: Live SQLite event/performance distributions + saved model evaluation charts."""
    st.header("Surveillance Analytics & Edge Telemetry")

    live = compute_live_analytics(engine.db)
    counts = live["counts"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Detected Objects", counts.get("detected_objects", 0))
    k2.metric("Audio Events", counts.get("audio_events", 0))
    k3.metric("Sensor Events", counts.get("sensor_events", 0))
    k4.metric("Fused Incidents", counts.get("fused_incidents", 0))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Incidents by Severity")
        if live["severity_dist"]:
            st.bar_chart(pd.Series(live["severity_dist"], name="Count"))
        else:
            st.caption("No fused incidents recorded yet.")

        st.subheader("Detected Object Classes")
        if live["object_dist"]:
            st.bar_chart(pd.Series(live["object_dist"], name="Detections"))
        else:
            st.caption("No object detections logged yet.")

    with c2:
        st.subheader("Incidents by Category")
        if live["category_dist"]:
            st.bar_chart(pd.Series(live["category_dist"], name="Count"))
        else:
            st.caption("No incident categories logged yet.")

        st.subheader("Incident Confidence Distribution")
        inc_df = live["incidents_df"]
        if not inc_df.empty and "confidence" in inc_df:
            st.bar_chart(inc_df["confidence"].round(2).value_counts().sort_index())
        else:
            st.caption("No incident confidence samples yet.")

    st.subheader("Real-Time FPS & Inference Latency Over Time")
    perf_df = live["perf_df"]
    if not perf_df.empty:
        ordered = perf_df.sort_values("timestamp").copy()
        ordered["Time"] = ordered["timestamp"].apply(lambda t: datetime.fromtimestamp(t).strftime("%H:%M:%S"))
        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.caption("Live FPS & CPU %")
            st.line_chart(ordered.set_index("Time")[["fps", "cpu_percent"]], height=230)
        with p_col2:
            st.caption("Average Inference Latency (ms)")
            st.line_chart(ordered.set_index("Time")[["yolo_latency_ms", "temporal_latency_ms"]], height=230)
    else:
        st.caption("Performance telemetry populates while the live engine is running.")

    st.divider()
    st.subheader("Evaluated Model Benchmarks & Confusion Matrices")
    artifacts = load_saved_evaluations(engine.config.resolve_path(engine.config.settings["paths"]["results_dir"]))
    graphs = artifacts.get("graphs", {})
    if graphs:
        gcols = st.columns(min(2, len(graphs)))
        for idx, (name, path) in enumerate(graphs.items()):
            gcols[idx % len(gcols)].image(path, caption=name, width="stretch")
    else:
        st.caption("Run evaluation scripts to generate confusion matrices and comparison graphs.")
