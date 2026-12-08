"""Phase 3 training and evaluation on UCSD Pedestrian (Ped2) with zero test leakage."""

from __future__ import annotations

import csv
import json
import random
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import requests
import scipy.io as sio
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common import EdgeProfiler, get_logger, load_config, setup_logging  # noqa: E402
from modules.temporal import (  # noqa: E402
    CNNConvLSTMAnomalyNet,
    SequenceClipBuilder,
    TemporalMotionFeatures,
)

PED2_HF_URL = "https://huggingface.co/datasets/123zdm/ped2_datasets/resolve/main/ped2.tar.gz"


def download_and_extract_ucsd_ped2(datasets_dir: Path, logger) -> Path:
    """Download and extract UCSD Ped2 (training/testing frames + ped2.mat) if missing."""
    ped2_dir = datasets_dir / "raw" / "ped2"
    if (ped2_dir / "training" / "frames").exists() and (ped2_dir / "testing" / "frames").exists():
        logger.info("Found existing UCSD Ped2 dataset at %s", ped2_dir)
        return ped2_dir

    downloads_dir = datasets_dir / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    archive_path = downloads_dir / "ped2.tar.gz"

    if not archive_path.exists():
        logger.info("Downloading ped2.tar.gz (~101.6 MB) from %s ...", PED2_HF_URL)
        with requests.get(PED2_HF_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with archive_path.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)

    raw_dir = datasets_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting ped2 into %s ...", ped2_dir)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(raw_dir, filter="data")

    if (ped2_dir / "training" / "frames").exists() and archive_path.exists():
        archive_path.unlink()
        logger.info("Removed temporary archive %s", archive_path)
    return ped2_dir


def _load_sequence_frames(seq_dir: Path) -> list[np.ndarray]:
    """Load sorted frame images from one Ped2 sequence directory."""
    frame_files = sorted(
        p for p in seq_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".jpg", ".png", ".tif", ".tiff", ".bmp"}
    )
    frames: list[np.ndarray] = []
    for fpath in frame_files:
        img = cv2.imread(str(fpath))
        if img is not None:
            frames.append(img)
    return frames


def parse_ped2_ground_truth(ped2_dir: Path, test_seq_names: list[str], seq_lengths: dict[str, int]) -> dict[str, np.ndarray]:
    """Load frame-level ground-truth anomaly labels from ped2.mat (`gt` field)."""
    mat_path = ped2_dir / "ped2.mat"
    if not mat_path.exists():
        raise FileNotFoundError(f"Ground truth file not found: {mat_path}")
    mat = sio.loadmat(str(mat_path))
    gt_cells = mat["gt"][0]
    if len(gt_cells) < len(test_seq_names):
        raise ValueError(f"gt length {len(gt_cells)} < test sequences {len(test_seq_names)}")

    gt_map: dict[str, np.ndarray] = {}
    for idx, name in enumerate(test_seq_names):
        n_frames = seq_lengths[name]
        labels = np.zeros(n_frames, dtype=np.int32)
        intervals = np.asarray(gt_cells[idx], dtype=np.int32)
        # MATLAB 2xK [start_1based; end_1based] intervals
        if intervals.ndim == 2 and intervals.shape[0] == 2:
            for col in range(intervals.shape[1]):
                s_1b = int(intervals[0, col])
                e_1b = int(intervals[1, col])
                labels[max(0, s_1b - 1) : min(n_frames, e_1b)] = 1
        gt_map[name] = labels
    return gt_map


def _to_clip_tensor(frames: list[np.ndarray], frame_size: tuple[int, int]) -> np.ndarray:
    """Convert a list of BGR frames into normalized (T, 3, H, W) float32 array."""
    arrs: list[np.ndarray] = []
    for f in frames:
        r = cv2.resize(f, frame_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(r, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        arrs.append(np.transpose(rgb, (2, 0, 1)))
    return np.stack(arrs, axis=0)


def _synthesize_train_anomaly_clip(
    seq_frames: list[np.ndarray],
    start_idx: int,
    seq_len: int,
    frame_size: tuple[int, int],
    rng: random.Random,
) -> np.ndarray | None:
    """Create self-supervised anomalous clip strictly from Train normal frames (zero Test leakage)."""
    mode = rng.choice(["fast_stride", "jump_reversal", "fast_patch_mover"])
    if mode == "fast_stride":
        stride = rng.choice([3, 4, 5])
        if start_idx + seq_len * stride >= len(seq_frames):
            return None
        chosen = [seq_frames[start_idx + i * stride] for i in range(seq_len)]
        return _to_clip_tensor(chosen, frame_size)

    if start_idx + seq_len >= len(seq_frames):
        return None
    base = [seq_frames[start_idx + i].copy() for i in range(seq_len)]

    if mode == "jump_reversal":
        half = seq_len // 2
        perturbed = base[:half] + list(reversed(base[:half]))
        return _to_clip_tensor(perturbed, frame_size)

    # Copy a bright/dark region from another Train frame and translate it rapidly along the walkway
    h, w = base[0].shape[:2]
    donor = seq_frames[rng.randrange(len(seq_frames))]
    py = rng.randint(int(0.25 * h), int(0.65 * h))
    px = rng.randint(int(0.15 * w), int(0.75 * w))
    box_w = rng.randint(24, 38)
    box_h = rng.randint(24, 42)
    patch = donor[py : min(h, py + box_h), px : min(w, px + box_w)].copy()
    patch = cv2.convertScaleAbs(patch, alpha=1.25, beta=25)
    y_pos = rng.randint(int(0.25 * h), int(0.70 * h))
    x0 = rng.randint(10, max(20, w // 3))
    vx = rng.choice([-16, 16])
    ph, pw = patch.shape[:2]
    for i, fr in enumerate(base):
        cx = int((x0 + i * vx) % max(w - pw - 2, 1))
        y1 = max(0, min(h - ph, y_pos))
        fr[y1 : y1 + ph, cx : cx + pw] = patch
    return _to_clip_tensor(base, frame_size)


def build_train_val_datasets(
    ped2_dir: Path,
    seq_len: int,
    frame_size: tuple[int, int],
    seed: int = 42,
) -> tuple[TensorDataset, TensorDataset]:
    """Build video-disjoint Train/Val datasets strictly from ped2/training/frames."""
    rng = random.Random(seed)
    train_root = ped2_dir / "training" / "frames"
    all_train_seqs = sorted(p for p in train_root.iterdir() if p.is_dir())
    split_idx = max(1, len(all_train_seqs) - 3)
    seq_splits = {"train": all_train_seqs[:split_idx], "val": all_train_seqs[split_idx:]}

    datasets: dict[str, TensorDataset] = {}
    for split_name, seq_dirs in seq_splits.items():
        clips_x: list[np.ndarray] = []
        clips_y: list[float] = []
        for sdir in seq_dirs:
            frames = _load_sequence_frames(sdir)
            for idx in range(0, len(frames) - seq_len, 4):
                clips_x.append(_to_clip_tensor(frames[idx : idx + seq_len], frame_size))
                clips_y.append(0.0)
                aug = _synthesize_train_anomaly_clip(frames, idx, seq_len, frame_size, rng)
                if aug is not None:
                    clips_x.append(aug)
                    clips_y.append(1.0)
        x_tensor = torch.from_numpy(np.stack(clips_x, axis=0))
        y_tensor = torch.tensor(clips_y, dtype=torch.float32)
        datasets[split_name] = TensorDataset(x_tensor, y_tensor)
    return datasets["train"], datasets["val"]


def _calibrate_normal_thresholds(
    ped2_dir: Path,
    model: CNNConvLSTMAnomalyNet,
    seq_len: int,
    frame_size: tuple[int, int],
) -> dict[str, float]:
    """Calibrate decision thresholds using ONLY validation normal sequences (zero Test leakage)."""
    val_seqs = sorted((ped2_dir / "training" / "frames").iterdir())[-3:]
    base_scores: list[float] = []
    conv_scores: list[float] = []

    model.eval()
    for sdir in val_seqs:
        frames = _load_sequence_frames(sdir)
        flow_extractor = TemporalMotionFeatures()
        clip_builder = SequenceClipBuilder(sequence_length=seq_len, frame_size=frame_size)
        for idx, frame in enumerate(frames):
            m = flow_extractor.extract(frame, timestamp=idx / 15.0)
            z_part = min(1.0, max(0.0, m.sudden_motion_zscore) / 2.5)
            base_scores.append(float(min(1.0, 0.65 * m.motion_energy + 0.35 * z_part)))
            clip = clip_builder.push(frame)
            if clip is not None and idx % 2 == 0:
                with torch.no_grad():
                    conv_scores.append(float(model.predict_proba(clip)[0].item()))

    b_arr = np.array(base_scores, dtype=np.float32)
    c_arr = np.array(conv_scores, dtype=np.float32)
    b_thr = float(np.percentile(b_arr, 85))
    c_thr = float(np.percentile(c_arr, 85))
    h_thr = float(0.45 * b_thr + 0.55 * c_thr)
    return {
        "baseline_threshold": round(b_thr, 4),
        "convlstm_threshold": round(c_thr, 4),
        "hybrid_threshold": round(h_thr, 4),
    }


def train_convlstm_model(
    ped2_dir: Path,
    checkpoint_path: Path,
    seq_len: int,
    frame_size: tuple[int, int],
    epochs: int = 6,
    batch_size: int = 16,
    lr: float = 1.5e-3,
    logger=None,
) -> tuple[CNNConvLSTMAnomalyNet, dict[str, Any]]:
    """Train CNNConvLSTMAnomalyNet strictly on Train-only normal & self-supervised clips."""
    torch.manual_seed(42)
    train_ds, val_ds = build_train_val_datasets(ped2_dir, seq_len=seq_len, frame_size=frame_size)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = CNNConvLSTMAnomalyNet(
        in_channels=3,
        feat_channels=48,
        hidden_channels=48,
        dropout=0.25,
        use_motion_channel=True,
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state = None
    best_val_acc = 0.0
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx).squeeze(-1)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for vx, vy in val_loader:
                v_logits = model(vx).squeeze(-1)
                val_loss += float(criterion(v_logits, vy).item()) * len(vx)
                preds = (torch.sigmoid(v_logits) >= 0.5).float()
                val_correct += int((preds == vy).sum().item())
                val_total += len(vy)

        mean_tr = total_loss / max(len(train_ds), 1)
        mean_val = val_loss / max(len(val_ds), 1)
        val_acc = val_correct / max(val_total, 1)
        if logger:
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.3f",
                epoch,
                epochs,
                mean_tr,
                mean_val,
                val_acc,
            )
        if mean_val < best_val_loss:
            best_val_loss = mean_val
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    train_sec = round(time.perf_counter() - train_start, 2)
    thresholds = _calibrate_normal_thresholds(ped2_dir, model, seq_len=seq_len, frame_size=frame_size)
    meta = {
        "dataset": "UCSD_Ped2_TrainOnly_SelfSupervised",
        "sequence_length": seq_len,
        "frame_size": list(frame_size),
        "use_motion_channel": True,
        "train_clips": len(train_ds),
        "val_clips": len(val_ds),
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "train_time_sec": train_sec,
        "epochs": epochs,
        "calibrated_thresholds": thresholds,
    }
    model.save_checkpoint(checkpoint_path, metadata=meta)
    return model, meta


def _compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_score >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_on_ucsd_ped2(
    ped2_dir: Path,
    model: CNNConvLSTMAnomalyNet,
    seq_len: int,
    frame_size: tuple[int, int],
    thresholds: dict[str, float],
    logger,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate optical-flow baseline, trained CNN-ConvLSTM, and hybrid on unseen testing frames."""
    test_root = ped2_dir / "testing" / "frames"
    test_seqs = sorted(p for p in test_root.iterdir() if p.is_dir())
    seq_frames_map: dict[str, list[np.ndarray]] = {}
    seq_lengths: dict[str, int] = {}
    for sdir in test_seqs:
        frames = _load_sequence_frames(sdir)
        seq_frames_map[sdir.name] = frames
        seq_lengths[sdir.name] = len(frames)

    gt_map = parse_ped2_ground_truth(ped2_dir, [p.name for p in test_seqs], seq_lengths)

    all_gt: list[int] = []
    all_base_scores: list[float] = []
    all_conv_scores: list[float] = []
    base_lat_ms: list[float] = []
    conv_lat_ms: list[float] = []
    per_video_series: dict[str, dict[str, list[float]]] = {}

    model.eval()
    profiler = EdgeProfiler()

    for sdir in test_seqs:
        name = sdir.name
        frames = seq_frames_map[name]
        gt = gt_map[name]

        flow_extractor = TemporalMotionFeatures()
        clip_builder = SequenceClipBuilder(sequence_length=seq_len, frame_size=frame_size)

        v_base: list[float] = []
        v_conv: list[float] = []
        last_conv = 0.0

        for idx, frame in enumerate(frames):
            t0 = time.perf_counter()
            m = flow_extractor.extract(frame, timestamp=idx / 15.0)
            z_part = min(1.0, max(0.0, m.sudden_motion_zscore) / 2.5)
            b_score = float(min(1.0, 0.65 * m.motion_energy + 0.35 * z_part))
            base_lat_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            clip = clip_builder.push(frame)
            if clip is not None:
                if idx % 2 == 0 or last_conv == 0.0:
                    with torch.no_grad():
                        last_conv = float(model.predict_proba(clip)[0].item())
                c_score = last_conv
            else:
                c_score = 0.0
            conv_lat_ms.append((time.perf_counter() - t1) * 1000.0)

            v_base.append(b_score)
            v_conv.append(c_score)
            all_gt.append(int(gt[idx]))
            all_base_scores.append(b_score)
            all_conv_scores.append(c_score)
            profiler.sample()

        per_video_series[name] = {
            "gt": gt.tolist(),
            "baseline": v_base,
            "convlstm": v_conv,
        }
        logger.info("Evaluated seq %s (%d frames, anomaly_frames=%d)", name, len(frames), int(gt.sum()))

    y_true = np.array(all_gt, dtype=np.int32)
    y_base = np.array(all_base_scores, dtype=np.float32)
    y_conv = np.array(all_conv_scores, dtype=np.float32)
    y_hybrid = 0.45 * y_base + 0.55 * y_conv

    rows: list[dict[str, Any]] = []
    for method, scores, thresh, lat_arr in [
        ("OpticalFlow_Baseline", y_base, thresholds["baseline_threshold"], base_lat_ms),
        ("CNN_ConvLSTM", y_conv, thresholds["convlstm_threshold"], conv_lat_ms),
        ("Hybrid_Temporal", y_hybrid, thresholds["hybrid_threshold"], [b + c for b, c in zip(base_lat_ms, conv_lat_ms)]),
    ]:
        metrics = _compute_metrics(y_true, scores, threshold=thresh)
        lat_np = np.array(lat_arr, dtype=np.float64)
        rows.append(
            {
                "method": method,
                "frames": int(len(y_true)),
                **metrics,
                "avg_latency_ms": round(float(np.mean(lat_np)), 2),
                "p95_latency_ms": round(float(np.percentile(lat_np, 95)), 2),
                "peak_rss_mb": profiler.peak_rss_mb,
            }
        )

    return rows, per_video_series


def save_plots(
    per_video_series: dict[str, dict[str, list[float]]],
    rows: list[dict[str, Any]],
    graph_path: Path,
) -> None:
    """Save temporal anomaly scores over time and method comparison bar plot."""
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), gridspec_kw={"height_ratios": [1.3, 1.0]})

    sample_names = [k for k in ["01", "04"] if k in per_video_series]
    if not sample_names:
        sample_names = list(per_video_series.keys())[:2]

    gt_cat: list[float] = []
    base_cat: list[float] = []
    conv_cat: list[float] = []
    boundaries: list[int] = []
    offset = 0
    for name in sample_names:
        s = per_video_series[name]
        gt_cat.extend(s["gt"])
        base_cat.extend(s["baseline"])
        conv_cat.extend(s["convlstm"])
        offset += len(s["gt"])
        boundaries.append(offset)

    xs = np.arange(len(gt_cat))
    axes[0].fill_between(xs, 0, gt_cat, color="#ffcccc", alpha=0.65, label="Ground Truth Anomaly")
    axes[0].plot(xs, base_cat, label="Optical-Flow Baseline Score", color="#1f77b4", linewidth=1.3)
    axes[0].plot(xs, conv_cat, label="CNN-ConvLSTM Score", color="#d62728", linewidth=1.5)
    for b in boundaries[:-1]:
        axes[0].axvline(b, color="gray", linestyle="--", linewidth=1.0)
    axes[0].set_title(f"UCSD Ped2 Frame-Level Anomaly Scores (Test Seq {', '.join(sample_names)})")
    axes[0].set_xlabel("Frame Index")
    axes[0].set_ylabel("Anomaly Score")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.25)

    methods = [r["method"] for r in rows]
    aucs = [r["roc_auc"] for r in rows]
    f1s = [r["f1_score"] for r in rows]
    x = np.arange(len(methods))
    width = 0.35
    axes[1].bar(x - width / 2, aucs, width, label="ROC-AUC", color="#2ca02c")
    axes[1].bar(x + width / 2, f1s, width, label="F1-Score", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Score")
    axes[1].set_title("UCSD Ped2 Unseen Test Evaluation Comparison")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(graph_path, dpi=150)
    plt.close(fig)


def main() -> int:
    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("temporal_eval")

    t_cfg = config.models["temporal"]
    seq_len = int(t_cfg["sequence_length"])
    frame_size = (int(t_cfg["frame_size"][0]), int(t_cfg["frame_size"][1]))
    ckpt_path = config.resolve_path(t_cfg["convlstm_checkpoint"])
    datasets_dir = config.resolve_path(config.settings["paths"]["datasets_dir"])

    ped2_dir = download_and_extract_ucsd_ped2(datasets_dir, logger)
    if ckpt_path.exists():
        model, meta = CNNConvLSTMAnomalyNet.load_checkpoint(ckpt_path, device="cpu")
        if (
            meta.get("sequence_length") != seq_len
            or tuple(meta.get("frame_size", [])) != frame_size
            or not meta.get("use_motion_channel", False)
            or "calibrated_thresholds" not in meta
        ):
            model, meta = train_convlstm_model(ped2_dir, ckpt_path, seq_len=seq_len, frame_size=frame_size, logger=logger)
    else:
        model, meta = train_convlstm_model(ped2_dir, ckpt_path, seq_len=seq_len, frame_size=frame_size, logger=logger)

    thresholds = meta["calibrated_thresholds"]
    rows, series = evaluate_on_ucsd_ped2(
        ped2_dir=ped2_dir,
        model=model,
        seq_len=seq_len,
        frame_size=frame_size,
        thresholds=thresholds,
        logger=logger,
    )

    results_dir = config.resolve_path(config.settings["paths"]["results_dir"])
    metrics_dir = results_dir / "metrics"
    graphs_dir = results_dir / "graphs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    csv_path = metrics_dir / "phase3_temporal_eval.csv"
    json_path = metrics_dir / "phase3_temporal_eval.json"
    graph_path = graphs_dir / "phase3_ucsd_ped2_scores.png"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path.write_text(
        json.dumps({"training_metadata": meta, "evaluation": rows}, indent=2),
        encoding="utf-8",
    )
    save_plots(series, rows, graph_path)

    print("\n=== Phase 3 UCSD Ped2 Temporal Evaluation (Unseen Test Split) ===")
    for r in rows:
        print(
            f"{r['method']:22s} | AUC={r['roc_auc']:.4f} | Acc={r['accuracy']:.4f} | "
            f"P={r['precision']:.4f} | R={r['recall']:.4f} | F1={r['f1_score']:.4f} | "
            f"avg={r['avg_latency_ms']:.2f}ms"
        )
    print(f"Saved metrics to {csv_path} and plot to {graph_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
