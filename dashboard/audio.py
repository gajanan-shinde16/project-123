"""Page 2: Audio Monitoring (switchable inbuilt/USB mic, AST classification, spectrograms, audio upload)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from modules.audio import compute_log_mel_spectrogram, list_clean_microphones, load_audio_file_chunks


def _render_live_audio_body(engine: Any) -> None:
    snap = engine.get_live_snapshot()
    aud_status = snap["audio_status"]
    aud_res = snap["audio_result"]
    wave = snap["audio_waveform"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Microphone Status", str(aud_status.get("status", "stopped")).upper())
    c2.metric("Detected Sound", aud_res.detected_category.replace("_", " ").title() if aud_res else "—")
    c3.metric("Confidence", f"{aud_res.confidence:.2f}" if aud_res else "0.00")
    c4.metric("AST Latency", f"{aud_res.inference_ms:.0f} ms" if aud_res else "0 ms")

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.subheader("Live Log-Mel Spectrogram")
        if wave is not None and wave.size > 0:
            mel = compute_log_mel_spectrogram(wave, sample_rate=16000)
            fig, ax = plt.subplots(figsize=(7, 3.2))
            img = ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
            ax.set_xlabel("Frame")
            ax.set_ylabel("Mel Bin")
            ax.set_title(f"Window RMS: {aud_res.rms_energy:.4f}" if aud_res else "Audio Window")
            fig.colorbar(img, ax=ax, format="%+2.0f dB")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        else:
            st.info("Waiting for active audio buffer (start surveillance with Audio enabled).")

    with col_right:
        st.subheader("Top AudioSet Predictions")
        if aud_res is not None and aud_res.top_predictions:
            st.dataframe(pd.DataFrame(aud_res.top_predictions), width="stretch", hide_index=True)
        else:
            st.caption("No AST predictions recorded yet.")

    st.subheader("Recent Audio Event History (SQLite)")
    rows = engine.db.query_recent_table("audio_events", limit=30)
    if rows:
        df = pd.DataFrame(rows)
        df["time"] = df["timestamp"].apply(lambda t: datetime.fromtimestamp(t).strftime("%H:%M:%S"))
        st.dataframe(
            df[["time", "category", "raw_label", "confidence", "rms_energy", "is_alert", "inference_ms"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No audio events stored in database yet.")


def render_audio_page(engine: Any) -> None:
    """Render Page 2: Switchable microphone selector, live AST view, and audio file analyzer."""
    st.header("Audio Event Detection (Audio Spectrogram Transformer)")

    mics = list_clean_microphones(include_loopback=False)
    if mics:
        mic_map = {m["label"]: m["index"] for m in mics}
        c1, c2 = st.columns([3, 1])
        with c1:
            selected_mic = st.selectbox("Select Microphone (Inbuilt / External USB / Bluetooth)", list(mic_map.keys()))
        with c2:
            st.write("")
            st.write("")
            if st.button("Switch Microphone"):
                ok = engine.switch_microphone(device_index=int(mic_map[selected_mic]))
                if ok:
                    st.success(f"Active microphone switched to {selected_mic}")
                else:
                    st.error("Unable to open selected microphone.")
    else:
        st.warning("No audio input microphones detected.")

    with st.expander("Analyze Uploaded Audio File (WAV / FLAC / OGG / MP3)", expanded=False):
        audio_upload = st.file_uploader("Upload audio clip for AST evaluation", type=["wav", "flac", "ogg", "mp3"])
        if audio_upload is not None and st.button("Classify Uploaded Audio"):
            tmp_dir = engine.config.project_root / "tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            dest = tmp_dir / audio_upload.name
            dest.write_bytes(audio_upload.read())
            chunks = load_audio_file_chunks(dest, target_sr=16000)
            results = []
            for ch in chunks:
                r = engine.audio.classify_chunk(ch, skip_silence_gate=True, skip_acoustic_prefilter=True)
                engine.db.log_audio_event(r)
                results.append(
                    {
                        "Offset (s)": ch.timestamp,
                        "Category": r.detected_category,
                        "Raw AudioSet Label": r.raw_label,
                        "Confidence": r.confidence,
                        "Alert": r.is_alert,
                        "Latency (ms)": r.inference_ms,
                    }
                )
            st.dataframe(pd.DataFrame(results), width="stretch", hide_index=True)

    if engine.is_running:
        @st.fragment(run_every=2.5)
        def _auto_refresh_audio() -> None:
            _render_live_audio_body(engine)

        _auto_refresh_audio()
    else:
        _render_live_audio_body(engine)
