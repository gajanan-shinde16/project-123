"""Page 3: IoT Sensor Monitoring & Simulation / Arduino-ESP32 Ready Interface."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st


def render_iot_page(engine: Any) -> None:
    """Render Page 3: Real-time IoT statuses, simulation controls, and sensor logs."""
    st.header("IoT Smart-Home Sensor Integration")

    snap = engine.get_live_snapshot()
    iot_status = snap["iot_status"]
    readings = snap["iot_readings"]

    st.info(
        f"IoT Hub Mode: `{iot_status.get('mode', 'simulated')}` | "
        f"Connection: `{iot_status.get('connection_status', 'ready')}` | "
        f"Scenario: `{iot_status.get('scenario', 'normal_baseline')}` "
        "(Note: Physical ESP32/Arduino hardware attaches at the final deployment stage via MQTT or Serial JSON)."
    )

    if readings:
        cols = st.columns(len(readings))
        for col, r in zip(cols, readings):
            badge = "ALERT" if r.is_triggered else "NORMAL"
            col.metric(
                label=f"{r.location} ({r.sensor_type.upper()})",
                value=f"{r.state}",
                delta=f"{r.value} {r.unit} [{badge}]",
                delta_color="inverse" if r.is_triggered else "normal",
            )

    st.subheader("Scenario & Manual Sensor Simulator Controls")
    s1, s2, s3, s4 = st.columns(4)
    if s1.button("Normal Baseline", width="stretch"):
        engine.set_iot_scenario("normal_baseline")
        st.rerun()
    if s2.button("Intrusion (PIR + Door)", width="stretch"):
        engine.set_iot_scenario("intrusion_door_pir")
        st.rerun()
    if s3.button("Break-In Scenario", width="stretch"):
        engine.set_iot_scenario("break_in_scenario")
        st.rerun()
    if s4.button("Fire / Smoke Hazard", width="stretch"):
        engine.set_iot_scenario("fire_smoke_hazard")
        st.rerun()

    st.caption("Manual Sensor Overrides:")
    m1, m2, m3, m4, m5 = st.columns(5)
    if m1.button("Trigger PIR"):
        engine.trigger_iot_sensor("pir", True)
    if m2.button("Open Front Door"):
        engine.trigger_iot_sensor("door_contact", True)
    if m3.button("Spike Smoke (320 ppm)"):
        engine.trigger_iot_sensor("smoke_gas", True, value=320.0)
    if m4.button("High Temp (62 C)"):
        engine.trigger_iot_sensor("temperature", True, value=62.0)
    if m5.button("Reset All Sensors"):
        engine.iot.simulator.reset()

    st.subheader("Sensor Event History (SQLite)")
    rows = engine.db.query_recent_table("sensor_events", limit=50)
    if rows:
        df = pd.DataFrame(rows)
        df["time"] = df["timestamp"].apply(lambda t: datetime.fromtimestamp(t).strftime("%H:%M:%S"))
        st.dataframe(
            df[["time", "sensor_id", "sensor_type", "location", "state", "value", "unit", "is_triggered", "source"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.caption("No sensor readings logged yet.")
