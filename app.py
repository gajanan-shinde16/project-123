"""Main Streamlit dashboard entrypoint for the Intelligent Multimodal Surveillance System."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Prevent OpenMP / MKL / PyTorch / ONNX Runtime thread oversubscription and busy-spinning BEFORE ML imports
for _env_key, _env_val in (
    ("OMP_NUM_THREADS", "2"),
    ("MKL_NUM_THREADS", "2"),
    ("OPENBLAS_NUM_THREADS", "2"),
    ("NUMEXPR_NUM_THREADS", "2"),
    ("KMP_BLOCKTIME", "0"),
):
    os.environ.setdefault(_env_key, _env_val)

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard import (  # noqa: E402
    render_analytics_page,
    render_audio_page,
    render_evaluation_page,
    render_incidents_page,
    render_iot_page,
    render_live_monitoring_page,
)
from modules.common import load_config, setup_logging  # noqa: E402
from modules.engine import SurveillanceEngine  # noqa: E402

st.set_page_config(
    page_title="Intelligent Multimodal Surveillance",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_engine() -> SurveillanceEngine:
    """Create and cache a single SurveillanceEngine instance across Streamlit reruns."""
    cfg = load_config()
    setup_logging(cfg.resolve_path(cfg.settings["paths"]["logs_dir"]))
    return SurveillanceEngine(cfg)


def main() -> None:
    engine = get_engine()

    with st.sidebar:
        st.title("Smart Residential AI")
        st.caption("Edge Multimodal Surveillance Prototype")

        page = st.radio(
            "Navigation",
            options=[
                "1. Live Monitoring",
                "2. Audio Monitoring",
                "3. IoT Monitoring",
                "4. Incident Analysis",
                "5. Analytics",
                "6. Experimental Evaluation",
            ],
        )

        st.divider()
        st.subheader("Pipeline Controls")
        enable_audio = st.checkbox("Enable AST Audio", value=bool(engine.config.settings["audio"].get("enabled", True)))
        enable_iot = st.checkbox("Enable IoT Sensors", value=bool(engine.config.settings["iot"].get("enabled", True)))
        pose_default = bool(engine.config.models.get("pose", {}).get("enabled", True))
        enable_pose = st.checkbox(
            "Enable Pose Anomaly (YOLO11n-pose)",
            value=pose_default,
            help="Runs strided ONNX pose estimation every 4th person frame for fall and rapid arm-surge detection.",
        )
        enable_convlstm_live = st.checkbox(
            "Use UCSD ConvLSTM (Live)",
            value=bool(engine.config.models["temporal"].get("convlstm_live_enabled", False)),
            help="Off by default for indoor webcam to prevent UCSD Ped2 domain-shift false alerts; uses fast kinematic/zone temporal detector.",
        )
        if engine.video.temporal_detector is not None:
            engine.video.temporal_detector.convlstm_enabled = bool(enable_convlstm_live)
            if engine.video.temporal_detector.pose_analyzer is not None:
                engine.video.temporal_detector.pose_analyzer.enabled = bool(enable_pose)

        c_start, c_stop = st.columns(2)
        if c_start.button("Start", type="primary", width="stretch", disabled=engine.is_running):
            engine.start(enable_audio=enable_audio, enable_iot=enable_iot)
            st.rerun()
        if c_stop.button("Stop", width="stretch", disabled=not engine.is_running):
            engine.stop()
            st.rerun()

        status_text = "RUNNING" if engine.is_running else "STOPPED"
        st.markdown(f"**Status**: `{status_text}`")
        alerts = engine.alerts.get_recent_alerts(limit=5)
        st.markdown(f"**Active Session Alerts**: `{len(alerts)}`")

        telem = engine._profiler.sample()
        st.caption(
            f"CPU: {telem.cpu_percent:.1f}% | RAM: {telem.system_ram_percent:.0f}% | "
            f"RSS: {telem.process_rss_mb:.0f} MB"
        )

    if page.startswith("1."):
        render_live_monitoring_page(engine)
    elif page.startswith("2."):
        render_audio_page(engine)
    elif page.startswith("3."):
        render_iot_page(engine)
    elif page.startswith("4."):
        render_incidents_page(engine)
    elif page.startswith("5."):
        render_analytics_page(engine)
    else:
        render_evaluation_page(engine)


if __name__ == "__main__":
    main()
