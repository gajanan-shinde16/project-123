"""Benchmark YOLO11n CPU inference speed and memory across PyTorch, ONNX Runtime, and OpenVINO."""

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
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common import EdgeProfiler, get_logger, load_config, setup_logging  # noqa: E402
from modules.video import YoloObjectDetector  # noqa: E402


def _build_benchmark_frames(count: int = 30, width: int = 640, height: int = 480) -> list[np.ndarray]:
    """Capture a short real webcam clip if available, or synthesize realistic moving-frame inputs."""
    frames: list[np.ndarray] = []
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if cap is not None and cap.isOpened():
        for _ in range(min(15, count)):
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(cv2.resize(frame, (width, height)))
        cap.release()

    if not frames:
        base = np.full((height, width, 3), 120, dtype=np.uint8)
        frames = [base]

    # Tile/augment slightly so every benchmark frame has variation
    rng = np.random.default_rng(42)
    while len(frames) < count:
        f = frames[len(frames) % len(frames)].copy()
        noise = rng.integers(0, 8, size=f.shape, dtype=np.uint8)
        frames.append(cv2.add(f, noise))
    return frames


def benchmark_runtime(
    runtime: str,
    imgsz: int,
    frames: list[np.ndarray],
    config,
) -> dict[str, object]:
    """Measure warmup, mean/p95 latency, FPS, and RSS memory for one YOLO runtime."""
    yolo_cfg = config.models["yolo"]
    detector = YoloObjectDetector(
        model_path=config.resolve_path(yolo_cfg["model_path"]),
        onnx_path=config.resolve_path(yolo_cfg["onnx_path"]),
        openvino_dir=config.resolve_path(yolo_cfg["openvino_dir"]),
        runtime=runtime,
        device_preference="cpu",
        imgsz=int(yolo_cfg["imgsz"]),
        confidence_threshold=float(yolo_cfg["confidence_threshold"]),
        iou_threshold=float(yolo_cfg["iou_threshold"]),
        tracker=str(yolo_cfg["tracker"]),
        min_track_frames=1,
        target_classes=list(yolo_cfg["target_classes"]),
    )
    if imgsz != int(yolo_cfg["imgsz"]):
        detector.reconfigure(imgsz=imgsz)
    profiler = EdgeProfiler()
    detector.load()

    # Warmup runs excluded from latency statistics
    for wf in frames[:3]:
        detector.detect_and_track(wf, persist_track=True)

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    t_start = time.perf_counter()
    for frame in frames:
        res = detector.detect_and_track(frame, persist_track=True)
        latencies_ms.append(res.inference_ms)
        det_counts.append(len(res.detections))
        profiler.sample()
    total_sec = time.perf_counter() - t_start

    arr = np.array(latencies_ms, dtype=np.float64)
    return {
        "runtime": detector.active_runtime,
        "imgsz": imgsz,
        "frames": len(frames),
        "avg_inference_ms": round(float(np.mean(arr)), 2),
        "p95_inference_ms": round(float(np.percentile(arr, 95)), 2),
        "effective_fps": round(len(frames) / max(total_sec, 1e-6), 2),
        "avg_detections": round(float(np.mean(det_counts)), 2),
        "peak_rss_mb": profiler.peak_rss_mb,
    }


def main() -> int:
    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("benchmark_yolo_runtime")

    yolo_cfg = config.models["yolo"]
    imgsz = int(yolo_cfg["imgsz"])
    base_detector = YoloObjectDetector.from_config(config.settings, config.models, config.project_root)
    base_detector.requested_runtime = "pytorch"
    base_detector.load()

    # Export ONNX & OpenVINO models if missing so we can benchmark all CPU runtimes
    for fmt, target in [("onnx", base_detector.onnx_path), ("openvino", base_detector.openvino_dir)]:
        if not target.exists():
            try:
                logger.info("Exporting YOLO11n to %s (imgsz=%d)...", fmt, imgsz)
                base_detector.export_optimized(fmt=fmt, imgsz=imgsz)
            except Exception as exc:
                logger.warning("Skipping %s export due to error: %s", fmt, exc)

    frames = _build_benchmark_frames(count=25)
    rows: list[dict[str, object]] = []
    targets: list[tuple[str, int]] = [("pytorch", imgsz), ("onnx", imgsz), ("openvino", imgsz)]
    onnx_320 = base_detector.onnx_path.parent / "yolo11n_320.onnx"
    if onnx_320.exists() and imgsz != 320:
        targets.append(("onnx", 320))
    for runtime, sz in targets:
        if runtime == "onnx" and sz == imgsz and not base_detector.onnx_path.exists():
            continue
        if runtime == "openvino" and not base_detector.openvino_dir.exists():
            continue
        try:
            row = benchmark_runtime(runtime=runtime, imgsz=sz, frames=frames, config=config)
            rows.append(row)
            logger.info("Benchmark result: %s", row)
        except Exception as exc:
            logger.warning("Benchmark failed for runtime=%s imgsz=%d: %s", runtime, sz, exc)

    metrics_dir = config.resolve_path(config.settings["paths"]["results_dir"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "phase2_yolo_runtime_benchmark.csv"
    json_path = metrics_dir / "phase2_yolo_runtime_benchmark.json"

    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print("\n=== Phase 2 YOLO11n CPU Runtime Benchmark ===")
    for r in rows:
        print(
            f"Runtime={r['runtime']:8s} | imgsz={r['imgsz']} | "
            f"avg={r['avg_inference_ms']:6.2f} ms | p95={r['p95_inference_ms']:6.2f} ms | "
            f"FPS={r['effective_fps']:5.2f} | peak_RSS={r['peak_rss_mb']:.1f} MB"
        )
    print(f"Saved results to {csv_path}")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
