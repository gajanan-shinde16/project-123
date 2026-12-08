"""Page 4: Incident Analysis (Timeline, Modality Contribution, LLM Explanation, Screenshots)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


def render_incidents_page(engine: Any) -> None:
    """Render Page 4: Filterable incident records with multimodal evidence & grounded LLM summaries."""
    st.header("Multimodal Incident Analysis & Grounded Explanations")

    f1, f2, f3 = st.columns([1, 1, 2])
    severity = f1.selectbox("Severity Filter", ["All", "Critical", "High", "Medium", "Low"])
    category = f2.text_input("Category Filter (blank = All)", value="All")
    keyword = f3.text_input("Search Summary / Explanation", value="")

    incidents = engine.db.query_incidents(
        severity=severity,
        category=category.strip() or "All",
        keyword=keyword.strip() or None,
        limit=100,
    )

    if not incidents:
        st.info("No fused security incidents recorded yet. Trigger a multimodal event or run surveillance to populate records.")
        return

    table_rows = [
        {
            "Incident ID": inc["incident_id"],
            "Time": datetime.fromtimestamp(inc["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
            "Severity": inc["severity"],
            "Category": inc["category"],
            "Confidence": round(inc["confidence"], 3),
            "Reasoner": inc.get("provider", "—"),
            "Summary": inc.get("summary", ""),
        }
        for inc in incidents
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.subheader("Detailed Incident Inspector")
    labels = [f"{r['Time']} | [{r['Severity']}] {r['Category']} ({r['Incident ID']})" for r in table_rows]
    selected_idx = st.selectbox("Select Incident", range(len(incidents)), format_func=lambda i: labels[i])
    sel = incidents[selected_idx]

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.markdown(f"**Summary**: {sel.get('summary', 'N/A')}")
        st.markdown(f"**Explanation**: {sel.get('explanation', 'N/A')}")
        st.markdown(f"**Recommended Action**: {sel.get('recommended_action', 'N/A')}")
        st.caption(
            f"Reasoner: `{sel.get('provider', '—')}` (`{sel.get('model_name', '—')}`) | "
            f"Response Latency: `{sel.get('response_latency_ms', 0.0):.2f} ms` | "
            f"LLM RAM: `{sel.get('model_memory_mb', 0.0):.1f} MB`"
        )

        st.markdown("**Modality Contributions**")
        scores = sel.get("modality_scores", {})
        weights = sel.get("modality_weights", {})
        contrib_df = pd.DataFrame(
            [
                {"Modality": m, "Score": scores.get(m, 0.0), "Adaptive Weight": weights.get(m, 0.0)}
                for m in ["visual", "audio", "iot"]
            ]
        ).set_index("Modality")
        st.bar_chart(contrib_df, height=220)

        if sel.get("evidence_refs"):
            st.markdown("**Raw Evidence Observations**")
            st.dataframe(pd.DataFrame(sel["evidence_refs"])[["modality", "category", "confidence", "description"]], width="stretch", hide_index=True)

    with c2:
        shot = sel.get("screenshot_path")
        if shot and Path(shot).exists():
            st.image(shot, caption=f"Incident Screenshot ({sel['incident_id']})", width="stretch")
        else:
            st.caption("No screenshot saved for this incident.")
