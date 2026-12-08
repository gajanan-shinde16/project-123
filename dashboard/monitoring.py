"""Page 1: Live Monitoring (switchable camera/video/RTSP, YOLO11n + ByteTrack, temporal scores, live alerts)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st

from modules.video import VideoSourceConfig


def _render_live_stream_body(engine: Any, render_video: bool = True) -> None:
    snap = engine.get_live_snapshot()
    vid_res = snap["video_result"]
    vid_status = snap["video_status"]
    telem = snap["telemetry"]
    alerts = snap["recent_alerts"]

    # Top KPI strip
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("FPS", f"{vid_res.fps:.1f}" if vid_res else "0.0")
    c2.metric("YOLO Latency", f"{vid_res.detection_result.inference_ms:.1f} ms" if vid_res else "0.0 ms")
    temp_score = (
        f"{vid_res.temporal_result.combined_score:.2f}"
        if (vid_res and vid_res.temporal_result is not None)
        else "0.00"
    )
    c3.metric("Temporal Score", temp_score)
    c4.metric("CPU Usage", f"{telem.cpu_percent:.1f}%" if telem else "0.0%")
    c5.metric("RAM / RSS", f"{telem.system_ram_percent:.0f}% ({telem.process_rss_mb:.0f} MB)" if telem else "—")

    # Live Alert Banner
    if alerts:
        latest_alert = alerts[0]
        age_sec = max(0.0, datetime.now().timestamp() - latest_alert.timestamp)
        if age_sec <= 60.0:
            msg = (
                f"**[{latest_alert.severity}] {latest_alert.category.replace('_', ' ').title()}** "
                f"(conf={latest_alert.confidence:.2f}): {latest_alert.summary}"
            )
            if latest_alert.severity in {"Critical", "High"}:
                st.error(msg)
            else:
                st.warning(msg)

    left, right = st.columns([1.65, 1.0])
    with left:
        if render_video:
            if vid_res is not None:
                ok_jpg, jpg_buf = cv2.imencode(
                    ".jpg",
                    vid_res.annotated_frame,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 78],
                )
                frame_payload = jpg_buf.tobytes() if ok_jpg else cv2.cvtColor(vid_res.annotated_frame, cv2.COLOR_BGR2RGB)
                st.image(
                    frame_payload,
                    caption=f"Backend: {vid_status.get('runtime_backend', 'onnx')} | Stream: {vid_res.stream_status}",
                    width="stretch",
                )
            else:
                st.info(
                    f"Video stream status: `{vid_status.get('stream_status', 'stopped')}`. "
                    "Click **Start Surveillance** in the sidebar to begin live monitoring."
                )
                if vid_status.get("stream_error"):
                    st.warning(f"Stream note: {vid_status['stream_error']}")

    with right:
        st.subheader("Active Object Detections")
        if vid_res is not None and vid_res.detection_result.detections:
            det_rows = [
                {
                    "Track ID": d.track_id if d.track_id is not None else "—",
                    "Class": d.label,
                    "Conf": round(d.confidence, 2),
                    "Zones": ", ".join(d.in_zones) if d.in_zones else "Outside",
                }
                for d in vid_res.detection_result.detections
            ]
            st.dataframe(pd.DataFrame(det_rows), width="stretch", hide_index=True)
        else:
            st.caption("No active tracked objects above confidence threshold.")

        st.subheader("Temporal Anomaly Timeline")
        if vid_res is not None and vid_res.temporal_result is not None and vid_res.temporal_result.score_history:
            hist_df = pd.DataFrame(vid_res.temporal_result.score_history[-35:])
            cols = [c for c in ["baseline_score", "convlstm_score", "combined_score"] if c in hist_df and hist_df[c].notna().any()]
            if cols:
                st.line_chart(hist_df[cols], height=190)
        else:
            st.caption("Temporal anomaly curve populates once video frames stream.")


def render_live_monitoring_page(engine: Any) -> None:
    """Render Page 1: Switchable video sources, live feed, and notifications."""
    st.header("Live Surveillance Monitoring")

    with st.expander("Video Source Controls (Switch Built-in / External USB Webcam, File, or RTSP)", expanded=False):
        if "cached_cameras" not in st.session_state:
            st.session_state["cached_cameras"] = engine.list_devices().get("cameras", [])
        if st.button("Refresh Camera List", key="btn_refresh_cams"):
            st.session_state["cached_cameras"] = engine.list_devices().get("cameras", [])
        cams = st.session_state["cached_cameras"]
        cam_options = {c["label"]: c["index"] for c in cams} if cams else {"Camera 0 (default)": 0, "External Camera 1": 1}
        # Always allow manual USB index 1/2 even if unplugged before selection
        if 1 not in cam_options.values():
            cam_options["External USB Camera (Index 1)"] = 1

        src_mode = st.radio(
            "Source Type",
            options=["webcam", "video_file", "rtsp"],
            horizontal=True,
            key="live_src_mode",
        )
        col_a, col_b = st.columns([2, 1])
        if src_mode == "webcam":
            with col_a:
                chosen_label = st.selectbox("Select Camera Device", list(cam_options.keys()), key="live_cam_select")
                cam_idx = int(cam_options[chosen_label])
            with col_b:
                backend = st.selectbox("Backend", ["auto", "dshow", "msmf"], key="live_cam_backend")
            if st.button("Apply Camera Source", key="btn_apply_cam"):
                base = engine.config.settings["video"]
                engine.switch_video_source(
                    VideoSourceConfig(
                        source_type="webcam",
                        camera_index=cam_idx,
                        camera_backend=backend,
                        frame_width=int(base["frame_width"]),
                        frame_height=int(base["frame_height"]),
                        target_fps=int(base["target_fps"]),
                    )
                )
                st.success(f"Switched video source to {chosen_label}")
        elif src_mode == "video_file":
            uploaded = st.file_uploader("Upload Surveillance Video", type=["mp4", "avi", "mov", "mkv"])
            local_path = st.text_input("Or enter local video path", value="")
            if st.button("Load Video File", key="btn_apply_vidfile"):
                target_path = local_path.strip()
                if uploaded is not None:
                    tmp_dir = engine.config.project_root / "tmp"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    dest = tmp_dir / uploaded.name
                    dest.write_bytes(uploaded.read())
                    target_path = str(dest)
                if target_path and Path(target_path).exists():
                    base = engine.config.settings["video"]
                    engine.switch_video_source(
                        VideoSourceConfig(
                            source_type="video_file",
                            video_file_path=target_path,
                            frame_width=int(base["frame_width"]),
                            frame_height=int(base["frame_height"]),
                            target_fps=int(base["target_fps"]),
                            loop_video=True,
                        )
                    )
                    st.success(f"Loaded video file: {Path(target_path).name}")
                else:
                    st.error("Please upload a video or enter an existing file path.")
        else:
            rtsp_url = st.text_input("RTSP Stream URL", placeholder="rtsp://user:pass@192.168.1.50:554/stream1")
            if st.button("Connect RTSP Stream", key="btn_apply_rtsp"):
                if rtsp_url.strip():
                    base = engine.config.settings["video"]
                    engine.switch_video_source(
                        VideoSourceConfig(
                            source_type="rtsp",
                            rtsp_url=rtsp_url.strip(),
                            frame_width=int(base["frame_width"]),
                            frame_height=int(base["frame_height"]),
                            target_fps=int(base["target_fps"]),
                        )
                    )
                    st.success("Connecting to RTSP stream...")
                else:
                    st.error("RTSP URL cannot be empty.")

    if engine.is_running:
        mjpeg_port = engine.mjpeg_server.port
        if mjpeg_port is not None:
            # Left column renders continuous MJPEG stream outside fragment; right column refreshes metrics every 1.0s
            vid_col, side_col = st.columns([1.55, 1.1])
            with vid_col:
                st.markdown(
                    f'<img src="http://127.0.0.1:{mjpeg_port}/stream.mjpg" '
                    'style="width:100%; border-radius:8px; border:1px solid rgba(128,128,128,0.25);" />',
                    unsafe_allow_html=True,
                )
                st.caption(f"Live MJPEG Stream (Backend: {engine.video.detector.active_runtime})")

            with side_col:
                @st.fragment(run_every=1.0)
                def _auto_refresh_metrics() -> None:
                    snap = engine.get_live_snapshot()
                    vid_res = snap["video_result"]
                    telem = snap["telemetry"]
                    alerts = snap["recent_alerts"]

                    k1, k2, k3 = st.columns(3)
                    k1.metric("FPS", f"{vid_res.fps:.1f}" if vid_res else "0.0")
                    k2.metric("YOLO Latency", f"{vid_res.detection_result.inference_ms:.1f} ms" if vid_res else "0.0 ms")
                    temp_score = (
                        f"{vid_res.temporal_result.combined_score:.2f}"
                        if (vid_res and vid_res.temporal_result is not None)
                        else "0.00"
                    )
                    k3.metric("Temporal Score", temp_score)

                    k4, k5 = st.columns(2)
                    k4.metric("CPU Usage", f"{telem.cpu_percent:.1f}%" if telem else "0.0%")
                    k5.metric("RAM / RSS", f"{telem.system_ram_percent:.0f}% ({telem.process_rss_mb:.0f} MB)" if telem else "—")

                    if alerts:
                        latest_alert = alerts[0]
                        age_sec = max(0.0, datetime.now().timestamp() - latest_alert.timestamp)
                        if age_sec <= 60.0:
                            msg = (
                                f"**[{latest_alert.severity}] {latest_alert.category.replace('_', ' ').title()}** "
                                f"(conf={latest_alert.confidence:.2f}): {latest_alert.summary}"
                            )
                            if latest_alert.severity in {"Critical", "High"}:
                                st.error(msg)
                            else:
                                st.warning(msg)

                    st.subheader("Active Object Detections")
                    if vid_res is not None and vid_res.detection_result.detections:
                        det_rows = [
                            {
                                "Track ID": d.track_id if d.track_id is not None else "—",
                                "Class": d.label,
                                "Conf": round(d.confidence, 2),
                                "Zones": ", ".join(d.in_zones) if d.in_zones else "Outside",
                            }
                            for d in vid_res.detection_result.detections
                        ]
                        st.dataframe(pd.DataFrame(det_rows), width="stretch", hide_index=True)
                    else:
                        st.caption("No active tracked objects above confidence threshold.")

                    st.subheader("Temporal Anomaly Timeline")
                    if vid_res is not None and vid_res.temporal_result is not None and vid_res.temporal_result.score_history:
                        hist_df = pd.DataFrame(vid_res.temporal_result.score_history[-35:])
                        cols = [c for c in ["baseline_score", "convlstm_score", "combined_score"] if c in hist_df and hist_df[c].notna().any()]
                        if cols:
                            st.line_chart(hist_df[cols], height=180)
                    else:
                        st.caption("Temporal anomaly curve populates once video frames stream.")

                _auto_refresh_metrics()
        else:
            @st.fragment(run_every=0.5)
            def _auto_refresh_live() -> None:
                _render_live_stream_body(engine, render_video=True)

            _auto_refresh_live()
    else:
        _render_live_stream_body(engine, render_video=True)
