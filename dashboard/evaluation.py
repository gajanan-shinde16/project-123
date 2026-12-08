"""Page 6: Experimental Evaluation (Datasets, Execution, Measured Results, CSV Export & Graphs)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import streamlit as st

from modules.analytics import generate_markdown_report, load_saved_evaluations


def render_evaluation_page(engine: Any) -> None:
    """Render Page 6: Inspect, export, and execute reproducible research evaluations."""
    st.header("Experimental Validation & Research Benchmarks")

    results_dir = engine.config.resolve_path(engine.config.settings["paths"]["results_dir"])
    artifacts = load_saved_evaluations(results_dir)
    csvs = artifacts.get("csvs", {})
    graphs = artifacts.get("graphs", {})
    metrics_json = artifacts.get("metrics", {})

    experiments = {
        "Phase 2: YOLO11n CPU Runtime Benchmark": {
            "script": "experiments/benchmark_yolo_runtime.py",
            "csv": "phase2_yolo_runtime_benchmark.csv",
            "desc": "Benchmarks PyTorch vs. ONNX Runtime vs. OpenVINO CPU inference latency, p95 latency, FPS, and RSS memory.",
        },
        "Phase 3: Temporal Anomaly Evaluation (UCSD Ped2)": {
            "script": "experiments/temporal_eval.py",
            "csv": "phase3_temporal_eval.csv",
            "desc": "Compares Optical-Flow Baseline vs. trained CNN-ConvLSTM vs. Hybrid Temporal on 2,010 unseen UCSD Ped2 frames.",
        },
        "Phase 4: AST Audio Classification (ESC-50)": {
            "script": "experiments/audio_eval.py",
            "csv": "phase4_audio_eval.csv",
            "desc": "Evaluates pretrained AST (FP32 vs. Dynamic INT8) on 160 balanced ESC-50 clips and exports confusion matrix.",
        },
        "Phase 5: Multimodal Fusion Ablation": {
            "script": "experiments/fusion_eval.py",
            "csv": "phase5_fusion_eval.csv",
            "desc": "Compares Video-Only, Audio-Only, IoT-Only, Degraded No-IoT, and Adaptive Multimodal Fusion across 120 synchronized episodes.",
        },
        "Phase 8: COCO Object Detection Evaluation": {
            "script": "experiments/object_detection_eval.py",
            "csv": "phase8_coco_eval.csv",
            "desc": "Evaluates YOLO11n Precision, Recall, mAP50, mAP50-95, latency, and FPS on a reproducible COCO validation subset.",
        },
        "Phase 8: End-to-End Edge System Benchmark": {
            "script": "experiments/benchmark.py",
            "csv": "phase8_edge_benchmark.csv",
            "desc": "Measures laptop specs, model footprint sizes, per-stage edge inference vs. full pipeline latency, and peak RAM.",
        },
    }

    selected = st.selectbox("Select Evaluation Experiment", list(experiments.keys()))
    info = experiments[selected]
    st.markdown(f"**Protocol**: {info['desc']}")
    script_path = engine.config.project_root / info["script"]

    c_run, c_rep = st.columns([1, 1])
    if c_run.button(f"Run `{info['script']}`", disabled=not script_path.exists()):
        with st.spinner(f"Executing {info['script']}..."):
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(engine.config.project_root),
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                st.success("Experiment completed successfully.")
                st.code(proc.stdout[-2500:] if proc.stdout else "Completed.")
                artifacts = load_saved_evaluations(results_dir)
                csvs = artifacts.get("csvs", {})
                graphs = artifacts.get("graphs", {})
            else:
                st.error(f"Experiment exited with code {proc.returncode}")
                st.code((proc.stderr or proc.stdout)[-2500:])

    if c_rep.button("Generate Consolidated Markdown Report"):
        rep_path = generate_markdown_report(results_dir)
        st.success(f"Report saved to `{rep_path}`")

    st.subheader("Measured Results & CSV Export")
    csv_name = info["csv"]
    if csv_name in csvs:
        df = csvs[csv_name]
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button(
            label=f"Download {csv_name}",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=csv_name,
            mime="text/csv",
        )
    else:
        st.warning(f"`{csv_name}` has not been generated yet (not evaluated).")

    if "phase1_environment_report.json" in metrics_json:
        with st.expander("Edge Hardware & Software Configuration Table", expanded=False):
            st.json(metrics_json["phase1_environment_report.json"].get("hardware", {}))

    if graphs:
        st.subheader("Generated Experimental Plots & Confusion Matrices")
        cols = st.columns(2)
        for idx, (gname, gpath) in enumerate(graphs.items()):
            cols[idx % 2].image(gpath, caption=gname, width="stretch")
