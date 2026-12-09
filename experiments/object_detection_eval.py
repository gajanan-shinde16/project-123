"""Phase 8 COCO object detection validation (Precision, Recall, F1, mAP50, mAP50-95, latency, FPS)."""

from __future__ import annotations

import os

for _env_k, _env_v in (
    ("OMP_NUM_THREADS", "2"),
    ("MKL_NUM_THREADS", "2"),
    ("OPENBLAS_NUM_THREADS", "2"),
    ("NUMEXPR_NUM_THREADS", "2"),
    ("KMP_BLOCKTIME", "0"),
):
    os.environ.setdefault(_env_k, _env_v)

import csv
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import requests
import yaml
from ultralytics import YOLO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common import EdgeProfiler, get_logger, load_config, setup_logging  # noqa: E402


COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def ensure_coco128_yaml(datasets_dir: Path, logger) -> Path:
    """Ensure COCO128 exists inside workspace `datasets/raw/coco128` and return local YAML path."""
    raw_dir = datasets_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    coco_dir = raw_dir / "coco128"
    if not (coco_dir / "images" / "train2017").exists():
        dl_dir = datasets_dir / "downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        zip_path = dl_dir / "coco128.zip"
        if not zip_path.exists():
            logger.info("Downloading coco128.zip (~6.7 MB) into workspace...")
            resp = requests.get(COCO128_URL, timeout=60)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
        zip_path.unlink(missing_ok=True)

    # Read Ultralytics coco128 class names and write a self-contained YAML pointing inside workspace
    import ultralytics

    orig_yaml = Path(ultralytics.__file__).parent / "cfg" / "datasets" / "coco128.yaml"
    data_cfg = yaml.safe_load(orig_yaml.read_text(encoding="utf-8"))
    data_cfg["path"] = str(coco_dir.resolve())
    data_cfg["train"] = "images/train2017"
    data_cfg["val"] = "images/train2017"
    data_cfg.pop("download", None)
    local_yaml = raw_dir / "coco128_local.yaml"
    local_yaml.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    return local_yaml


def _eval_config(
    model_path: Path,
    runtime_label: str,
    imgsz: int,
    data_yaml: Path,
    project_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    profiler = EdgeProfiler()
    model = YOLO(str(model_path), task="detect")
    val_res = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        device="cpu",
        batch=1,
        plots=False,
        verbose=False,
        project=str(project_dir),
        name=f"{runtime_label}_{imgsz}",
        exist_ok=True,
    )
    profiler.sample()

    mp = float(val_res.box.mp)
    mr = float(val_res.box.mr)
    f1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)
    inf_ms = float(val_res.speed.get("inference", 0.0))
    total_ms = float(sum(val_res.speed.values()))
    fps = 1000.0 / max(inf_ms, 1e-6)

    summary = {
        "runtime": runtime_label,
        "imgsz": imgsz,
        "dataset": "coco128",
        "precision": round(mp, 4),
        "recall": round(mr, 4),
        "f1_score": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "inference_ms": round(inf_ms, 2),
        "total_pipeline_ms": round(total_ms, 2),
        "fps": round(fps, 2),
        "peak_rss_mb": profiler.peak_rss_mb,
    }

    # Extract per-class metrics for core surveillance classes when present
    per_class: list[dict[str, Any]] = []
    names = getattr(val_res, "names", {}) or {}
    ap_class_idx = list(getattr(val_res.box, "ap_class_index", []))
    target_names = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "backpack", "suitcase", "knife"}
    for idx_pos, cls_id in enumerate(ap_class_idx):
        cname = str(names.get(int(cls_id), cls_id))
        if cname.lower() in target_names:
            cp, cr, cap50, cap = val_res.box.class_result(idx_pos)
            cf1 = (2.0 * cp * cr / (cp + cr)) if (cp + cr) > 0 else 0.0
            per_class.append(
                {
                    "runtime": runtime_label,
                    "imgsz": imgsz,
                    "class_name": cname,
                    "precision": round(float(cp), 4),
                    "recall": round(float(cr), 4),
                    "f1_score": round(float(cf1), 4),
                    "mAP50": round(float(cap50), 4),
                    "mAP50_95": round(float(cap), 4),
                }
            )
    return summary, per_class


def main() -> int:
    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("object_detection_eval")

    datasets_dir = config.resolve_path(config.settings["paths"]["datasets_dir"])
    local_yaml = ensure_coco128_yaml(datasets_dir, logger)

    pt_path = config.resolve_path(config.models["yolo"]["model_path"])
    onnx_path = config.resolve_path(config.models["yolo"]["onnx_path"])
    onnx_320_path = onnx_path.parent / "yolo11n_320.onnx"
    runs_dir = config.resolve_path(config.settings["paths"]["results_dir"]) / "runs"

    configs: list[tuple[Path, str, int]] = [
        (pt_path, "pytorch", 416),
        (pt_path, "pytorch", 640),
    ]
    if onnx_path.exists():
        configs.insert(1, (onnx_path, "onnx", 416))
    if onnx_320_path.exists():
        configs.insert(0, (onnx_320_path, "onnx", 320))

    summary_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    for mpath, rt, sz in configs:
        logger.info("Evaluating YOLO11n (%s, imgsz=%d) on coco128 ...", rt, sz)
        s_row, c_rows = _eval_config(mpath, rt, sz, local_yaml, runs_dir)
        summary_rows.append(s_row)
        class_rows.extend(c_rows)

    results_dir = config.resolve_path(config.settings["paths"]["results_dir"])
    metrics_dir = results_dir / "metrics"
    graphs_dir = results_dir / "graphs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    csv_path = metrics_dir / "phase8_coco_eval.csv"
    json_path = metrics_dir / "phase8_coco_eval.json"
    graph_path = graphs_dir / "phase8_coco_tradeoff.png"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path.write_text(
        json.dumps({"summary": summary_rows, "surveillance_classes": class_rows}, indent=2),
        encoding="utf-8",
    )

    fig, ax1 = plt.subplots(figsize=(9.5, 5.2))
    labels = [f"{r['runtime']}-{r['imgsz']}" for r in summary_rows]
    x = np.arange(len(labels))
    w = 0.24
    b1 = ax1.bar(x - w, [r["mAP50"] for r in summary_rows], w, label="mAP50", color="#1f77b4")
    b2 = ax1.bar(x, [r["mAP50_95"] for r in summary_rows], w, label="mAP50-95", color="#2ca02c")
    b3 = ax1.bar(x + w, [r["f1_score"] for r in summary_rows], w, label="F1-Score", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Detection Score")
    ax1.set_title("YOLO11n Accuracy vs. Throughput on COCO128 (CPU, Thread-Pinned)", pad=26)
    ax1.grid(axis="y", alpha=0.25)

    for bar in b1:
        val = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    ax2 = ax1.twinx()
    fps_vals = [r["fps"] for r in summary_rows]
    ax2.plot(x, fps_vals, color="#d62728", marker="o", linewidth=2.2, label="FPS")
    ax2.set_ylabel("Throughput (FPS)", color="#d62728")
    ax2.set_ylim(0, max(fps_vals) * 1.32)
    for xi, fv in zip(x, fps_vals):
        ax2.annotate(
            f"{fv:.1f} FPS",
            (xi, fv),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#b22222",
        )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=4, frameon=False)
    plt.tight_layout()
    plt.savefig(graph_path, dpi=180)
    plt.close(fig)

    print("\n=== Phase 8 COCO128 Object Detection Evaluation ===")
    for r in summary_rows:
        print(
            f"{r['runtime']:8s} imgsz={r['imgsz']} | P={r['precision']:.4f} | R={r['recall']:.4f} | "
            f"F1={r['f1_score']:.4f} | mAP50={r['mAP50']:.4f} | mAP50-95={r['mAP50_95']:.4f} | "
            f"inf={r['inference_ms']:.2f}ms ({r['fps']:.1f} FPS)"
        )
    print(f"Saved metrics to {csv_path} and graph to {graph_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
