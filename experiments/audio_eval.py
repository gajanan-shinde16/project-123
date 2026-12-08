"""Phase 4 benchmark & evaluation of pretrained AST (FP32 vs INT8) on ESC-50 subset."""

from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import requests
import soundfile as sf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.audio import ASTAudioClassifier  # noqa: E402
from modules.audio.audio_capture import resample_audio  # noqa: E402
from modules.common import EdgeProfiler, get_logger, load_config, setup_logging  # noqa: E402

ESC50_RAW_BASE = "https://raw.githubusercontent.com/karoldvl/ESC-50/master"

# Mapping ESC-50 target labels cleanly onto security evaluation categories.
# Note: screaming, shouting, and gunshot are NOT included in ESC-50 and are documented as absent.
ESC50_EVAL_MAP: dict[str, str] = {
    "glass_breaking": "glass_breaking",
    "siren": "siren",
    "clock_alarm": "alarm",
    "car_horn": "alarm",
    "rain": "normal_environment",
    "wind": "normal_environment",
    "footsteps": "normal_environment",
    "door_wood_knock": "normal_environment",
    "dog": "normal_environment",
    "laughing": "normal_environment",
    "chirping_birds": "normal_environment",
    "vacuum_cleaner": "normal_environment",
}


def download_esc50_metadata(datasets_dir: Path, logger) -> tuple[Path, pd.DataFrame]:
    """Download ESC-50 metadata CSV cleanly without pulling unnecessary classes."""
    esc_dir = datasets_dir / "raw" / "ESC-50-master"
    meta_path = esc_dir / "meta" / "esc50.csv"
    (esc_dir / "meta").mkdir(parents=True, exist_ok=True)
    (esc_dir / "audio").mkdir(parents=True, exist_ok=True)

    if not meta_path.exists():
        url = f"{ESC50_RAW_BASE}/meta/esc50.csv"
        logger.info("Downloading ESC-50 metadata from %s ...", url)
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        meta_path.write_bytes(resp.content)
    return esc_dir, pd.read_csv(meta_path)


def download_selected_esc50_clips(esc_dir: Path, filenames: list[str], logger) -> None:
    """Download only the selected ESC-50 WAV files concurrently if not already cached."""
    audio_dir = esc_dir / "audio"
    missing = [fn for fn in filenames if not (audio_dir / fn).exists()]
    if not missing:
        logger.info("All %d selected ESC-50 clips already cached locally.", len(filenames))
        return

    logger.info("Downloading %d ESC-50 WAV clips into %s ...", len(missing), audio_dir)
    session = requests.Session()

    def _fetch(fname: str) -> str:
        url = f"{ESC50_RAW_BASE}/audio/{fname}"
        r = session.get(url, timeout=30)
        r.raise_for_status()
        (audio_dir / fname).write_bytes(r.content)
        return fname

    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_fetch, fn) for fn in missing]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 40 == 0 or done == len(missing):
                logger.info("Downloaded %d/%d ESC-50 clips", done, len(missing))


def _load_wav_16k(path: Path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    return resample_audio(audio, int(sr), 16000)


def evaluate_ast_runtime(
    esc_dir: Path,
    eval_df: pd.DataFrame,
    runtime: str,
    config,
    logger,
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    """Evaluate one AST runtime (pytorch_cpu or quantized_int8) on selected ESC-50 clips."""
    ast_cfg = config.models["audio_ast"]
    clf = ASTAudioClassifier(
        model_id=str(ast_cfg["model_id"]),
        runtime=runtime,
        device_preference="cpu",
        top_k=int(ast_cfg["top_k"]),
        default_threshold=float(ast_cfg["default_confidence_threshold"]),
        per_category_thresholds=dict(ast_cfg["per_category_thresholds"]),
    )
    profiler = EdgeProfiler()
    clf.load()

    y_true: list[str] = []
    y_pred: list[str] = []
    latencies: list[float] = []
    supported_labels = ["glass_breaking", "siren", "alarm", "normal_environment"]

    # Warmup on first sample (excluded from latency stats)
    first_wave = _load_wav_16k(esc_dir / "audio" / str(eval_df.iloc[0]["filename"]))
    clf.classify_waveform(first_wave, sample_rate=16000, skip_silence_gate=True)

    for i, (_, row) in enumerate(eval_df.iterrows(), start=1):
        wav_path = esc_dir / "audio" / str(row["filename"])
        wave = _load_wav_16k(wav_path)
        res = clf.classify_waveform(wave, sample_rate=16000, skip_silence_gate=True)
        true_cat = ESC50_EVAL_MAP[str(row["category"])]
        pred_cat = res.detected_category if res.detected_category in supported_labels else "normal_environment"

        y_true.append(true_cat)
        y_pred.append(pred_cat)
        latencies.append(res.inference_ms)
        profiler.sample()
        if i % 20 == 0 or i == len(eval_df):
            logger.info("AST [%s] progress: %d/%d clips", clf.active_runtime, i, len(eval_df))

    y_bin_true = [0 if lbl == "normal_environment" else 1 for lbl in y_true]
    y_bin_pred = [0 if lbl == "normal_environment" else 1 for lbl in y_pred]

    lat_arr = np.array(latencies, dtype=np.float64)
    metrics = {
        "runtime": clf.active_runtime,
        "clips_evaluated": len(y_true),
        "multiclass_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "multiclass_macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "multiclass_macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "multiclass_macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "binary_alert_accuracy": round(float(accuracy_score(y_bin_true, y_bin_pred)), 4),
        "binary_alert_precision": round(float(precision_score(y_bin_true, y_bin_pred, zero_division=0)), 4),
        "binary_alert_recall": round(float(recall_score(y_bin_true, y_bin_pred, zero_division=0)), 4),
        "binary_alert_f1": round(float(f1_score(y_bin_true, y_bin_pred, zero_division=0)), 4),
        "avg_latency_ms": round(float(np.mean(lat_arr)), 2),
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "peak_rss_mb": profiler.peak_rss_mb,
    }
    logger.info("AST eval summary (%s): %s", clf.active_runtime, metrics)
    return metrics, y_true, y_pred, supported_labels


def save_confusion_matrix_plot(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    title: str,
    out_path: Path,
) -> np.ndarray:
    """Plot and save normalized + count confusion matrix."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Ground Truth Category")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm


def main() -> int:
    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("audio_eval")

    datasets_dir = config.resolve_path(config.settings["paths"]["datasets_dir"])
    esc_dir, meta_df = download_esc50_metadata(datasets_dir, logger)

    # Select balanced 160-clip evaluation set: 20 clips per security class (80) + 10 clips per normal class (80)
    sec_cats = ["glass_breaking", "siren", "clock_alarm", "car_horn"]
    norm_cats = [
        "rain",
        "wind",
        "footsteps",
        "door_wood_knock",
        "dog",
        "laughing",
        "chirping_birds",
        "vacuum_cleaner",
    ]
    sec_df = meta_df[meta_df["category"].isin(sec_cats)].groupby("category", group_keys=False).head(20)
    norm_df = meta_df[meta_df["category"].isin(norm_cats)].groupby("category", group_keys=False).head(10)
    eval_df = pd.concat([sec_df, norm_df], ignore_index=True)
    download_selected_esc50_clips(esc_dir, eval_df["filename"].astype(str).tolist(), logger)

    # First compare FP32 vs Dynamic INT8 latency & accuracy on a fast 24-clip benchmark slice
    bench_slice = pd.concat(
        [
            sec_df.groupby("category", group_keys=False).head(3),
            norm_df.groupby("category", group_keys=False).head(2).head(12),
        ],
        ignore_index=True,
    )
    runtime_rows: list[dict[str, Any]] = []
    for rt in ["auto", "quantized_int8"]:
        row, _, _, _ = evaluate_ast_runtime(esc_dir, bench_slice, runtime=rt, config=config, logger=logger)
        runtime_rows.append(row)

    # Full 320-clip ESC-50 evaluation using the faster accurate runtime
    best_rt = "quantized_int8" if runtime_rows[1]["multiclass_macro_f1"] >= runtime_rows[0]["multiclass_macro_f1"] - 0.03 else "auto"
    full_metrics, y_true, y_pred, labels = evaluate_ast_runtime(esc_dir, eval_df, runtime=best_rt, config=config, logger=logger)

    results_dir = config.resolve_path(config.settings["paths"]["results_dir"])
    metrics_dir = results_dir / "metrics"
    graphs_dir = results_dir / "graphs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    cm_path = graphs_dir / "phase4_ast_esc50_confusion_matrix.png"
    cm = save_confusion_matrix_plot(
        y_true,
        y_pred,
        labels,
        title=f"Pretrained AST ({full_metrics['runtime']}) on ESC-50 Subset (n={len(y_true)})",
        out_path=cm_path,
    )

    csv_path = metrics_dir / "phase4_audio_eval.csv"
    all_rows = runtime_rows + [full_metrics]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    json_path = metrics_dir / "phase4_audio_eval.json"
    json_payload = {
        "dataset": "ESC-50 (zero-shot AudioSet AST mapping)",
        "model_id": config.models["audio_ast"]["model_id"],
        "documented_limitations": (
            "ESC-50 contains glass_breaking, siren, clock_alarm, car_horn, and normal environmental "
            "classes, but lacks dedicated screaming, shouting, and gunshot classes; those AudioSet "
            "categories are supported by the pretrained AST head but excluded from ESC-50 ground-truth scoring."
        ),
        "runtime_comparison_slice": runtime_rows,
        "full_evaluation": full_metrics,
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    print("\n=== Phase 4 AST Audio Evaluation (ESC-50 Zero-Shot Subset) ===")
    for r in all_rows:
        print(
            f"Runtime={r['runtime']:14s} | n={r['clips_evaluated']:3d} | "
            f"Macro-F1={r['multiclass_macro_f1']:.4f} | Acc={r['multiclass_accuracy']:.4f} | "
            f"Alert-F1={r['binary_alert_f1']:.4f} | avg={r['avg_latency_ms']:.1f}ms | RSS={r['peak_rss_mb']:.1f}MB"
        )
    print(f"Saved metrics to {csv_path} and confusion matrix to {cm_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
