"""Generate reproducible Markdown summary reports from measured experimental metrics."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from modules.analytics.metrics import load_saved_evaluations


def _df_to_markdown(df) -> str:
    """Render a pandas DataFrame as a GitHub-flavored Markdown table without extra dependencies."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def generate_markdown_report(results_dir: Path, out_path: Path | None = None) -> Path:
    """Compile genuinely observed evaluation metrics into a Markdown research report."""
    artifacts = load_saved_evaluations(results_dir)
    target = out_path or (results_dir / "reports" / "evaluation_report.md")
    target.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Experimental Evaluation Report",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    csvs = artifacts.get("csvs", {})
    if not csvs:
        lines.append("No experimental CSV metrics have been generated yet.")
    else:
        for name, df in csvs.items():
            lines.append(f"## {name}")
            lines.append("")
            lines.append(_df_to_markdown(df))
            lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    return target
