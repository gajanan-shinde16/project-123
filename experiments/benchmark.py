"""Phase 8 end-to-end edge system benchmark measuring hardware, model sizes, per-stage vs total latency, and memory."""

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
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import soundfile as sf
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.alerts import AlertManager  # noqa: E402
from modules.analytics import generate_markdown_report  # noqa: E402
from modules.audio import ASTAudioClassifier  # noqa: E402
from modules.audio.audio_capture import resample_audio  # noqa: E402
from modules.common import EdgeProfiler, get_hardware_spec, get_logger, load_config, setup_logging  # noqa: E402
from modules.database import SurveillanceDB  # noqa: E402
from modules.fusion import (  # noqa: E402
    AdaptiveMultimodalFusion,
    extract_audio_observations,
    extract_iot_observations,
    extract_visual_observations,
)
from modules.iot import IoTSensorSimulator  # noqa: E402
from modules.llm import IncidentReasoner  # noqa: E402
from modules.temporal import TemporalAnomalyDetector  # noqa: E402
from modules.video import YoloObjectDetector  # noqa: E402


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024**2), 2)
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024**2), 2)


def main() -> int:
    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("edge_benchmark")
    torch.set_num_threads(2)

    profiler = EdgeProfiler()
    spec = get_hardware_spec(
        project_path=str(config.project_root),
        device_preference=config.settings["edge"]["device_preference"],
    )

    # Measure artifact footprints
    hf_ast_dir = (
        config.project_root / "models" / "hf_cache" / "hub" / "models--MIT--ast-finetuned-audioset-10-10-0.4593"
    )
    onnx_416_path = config.resolve_path(config.models["yolo"]["onnx_path"])
    onnx_320_path = onnx_416_path.parent / "yolo11n_320.onnx"
    pose_pt_path = config.resolve_path(config.models.get("pose", {}).get("model_path", "models/yolo11n-pose.pt"))
    model_sizes_mb = {
        "yolo11n_pt_mb": _dir_size_mb(config.resolve_path(config.models["yolo"]["model_path"])),
        "yolo11n_onnx_416_mb": _dir_size_mb(onnx_416_path),
        "yolo11n_onnx_320_mb": _dir_size_mb(onnx_320_path),
        "yolo11n_openvino_mb": _dir_size_mb(config.resolve_path(config.models["yolo"]["openvino_dir"])),
        "yolo11n_pose_pt_mb": _dir_size_mb(pose_pt_path),
        "convlstm_ckpt_mb": _dir_size_mb(config.resolve_path(config.models["temporal"]["convlstm_checkpoint"])),
        "ast_hf_cache_mb": _dir_size_mb(hf_ast_dir),
    }

    yolo = YoloObjectDetector.from_config(config.settings, config.models, config.project_root)
    yolo.load()
    # Temporal without ConvLSTM + with Pose (matches live webcam edge configuration)
    temporal_live = TemporalAnomalyDetector.from_config(config.settings, config.models, config.project_root)
    temporal_live.convlstm_enabled = False
    if temporal_live.pose_analyzer is not None and temporal_live.pose_analyzer.enabled:
        temporal_live.pose_analyzer.load()

    # Standalone Temporal with ConvLSTM for sequence benchmark comparison
    temporal_convlstm = TemporalAnomalyDetector.from_config(config.settings, config.models, config.project_root)
    temporal_convlstm.pose_analyzer = None
    temporal_convlstm.convlstm_enabled = True
    temporal_convlstm.load_convlstm()

    ast = ASTAudioClassifier.from_config(config.settings, config.models)
    ast.load()
    sim = IoTSensorSimulator()
    fusion = AdaptiveMultimodalFusion.from_config(config.settings, config.models)
    reasoner = IncidentReasoner.from_app_config(config)

    import ultralytics

    bus_img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    frame = cv2.resize(bus_img, (640, 480)) if bus_img is not None else np.full((480, 640, 3), 120, dtype=np.uint8)

    # Load one real ESC-50 sample + synthesize steady ambient hum for acoustic pre-filter measurement
    esc_audio_dir = config.resolve_path(config.settings["paths"]["datasets_dir"]) / "raw" / "ESC-50-master" / "audio"
    wavs = sorted(esc_audio_dir.glob("*.wav")) if esc_audio_dir.exists() else []
    if wavs:
        w_raw, sr = sf.read(str(wavs[0]), dtype="float32", always_2d=False)
        if w_raw.ndim == 2:
            w_raw = np.mean(w_raw, axis=1)
        wave16 = resample_audio(w_raw, int(sr), 16000)
    else:
        wave16 = (0.2 * np.sin(2 * np.pi * 880 * np.linspace(0, 3, 48000, dtype=np.float32))).astype(np.float32)
    steady_hum = (0.018 * np.sin(2 * np.pi * 120.0 * np.linspace(0, 3.0, 48000, endpoint=False, dtype=np.float32))).astype(np.float32)

    yolo416_ms: list[float] = []
    yolo320_ms: list[float] = []
    flow_ms: list[float] = []
    pose_amortized_ms: list[float] = []
    pose_active_ms: list[float] = []
    convlstm_temp_ms: list[float] = []
    prefilter_ms_list: list[float] = []
    ast_ms_list: list[float] = []
    e2e_416_ms: list[float] = []
    e2e_320_ms: list[float] = []
    cpu_samples: list[float] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        db = SurveillanceDB(Path(tmp_dir) / "bench.db")
        alerts = AlertManager(screenshots_dir=Path(tmp_dir) / "shots", cooldown_sec=0.1)
        try:
            # Warmup pipelines
            ast.classify_waveform(wave16, 16000, skip_silence_gate=True)
            for w in range(3):
                ts_w = 100.0 + w * 0.1
                dr = yolo.detect_and_track(frame, timestamp=ts_w, persist_track=True)
                temporal_live.analyze(frame, detections=dr.detections, zone_events=dr.zone_events, timestamp=ts_w)
                temporal_convlstm.analyze(frame, detections=dr.detections, zone_events=dr.zone_events, timestamp=ts_w)

            n_frames = 32
            sim.set_scenario("break_in_scenario")
            temporal_live.reset()
            for i in range(n_frames):
                ts = 5000.0 + i * 0.05
                e2e_t0 = time.perf_counter()
                det_res = yolo.detect_and_track(frame, timestamp=ts, persist_track=True)
                yolo416_ms.append(det_res.inference_ms)

                # Measure Optical Flow + Pose inside live temporal detector
                t_res = temporal_live.analyze(frame, detections=det_res.detections, zone_events=det_res.zone_events, timestamp=ts)
                p_ms = t_res.pose_result.inference_ms if (t_res.pose_result is not None) else 0.0
                pose_amortized_ms.append(p_ms)
                if p_ms > 0.0:
                    pose_active_ms.append(p_ms)
                flow_ms.append(max(0.1, t_res.inference_ms - p_ms))

                iot_read = sim.step(ts)
                obs = extract_visual_observations(det_res, t_res) + extract_iot_observations(iot_read)
                inc = fusion.update_and_fuse(obs, timestamp=ts)
                e2e_416_ms.append((time.perf_counter() - e2e_t0) * 1000.0)

                # Separate ConvLSTM temporal sequence measurement
                tc_res = temporal_convlstm.analyze(frame, detections=det_res.detections, zone_events=det_res.zone_events, timestamp=ts)
                convlstm_temp_ms.append(tc_res.inference_ms)

                if i == n_frames - 1:
                    rsn = reasoner.reason(inc)
                    alerts.dispatch(inc, rsn, annotated_frame=frame, force=True)
                    db.log_incident(inc, rsn)

                # Acoustic pre-filter micro-benchmark + periodic full AST INT8 window
                pf_t0 = time.perf_counter()
                ast.classify_waveform(steady_hum, 16000, timestamp=ts)
                prefilter_ms_list.append((time.perf_counter() - pf_t0) * 1000.0)
                if i % 10 == 0:
                    aud_res = ast.classify_waveform(wave16, 16000, timestamp=ts, skip_silence_gate=True)
                    ast_ms_list.append(aud_res.inference_ms)

                telem = profiler.sample()
                cpu_samples.append(telem.cpu_percent)

            # Fast 320px ONNX live pipeline sweep
            yolo.reconfigure(imgsz=320)
            yolo.load()
            for _ in range(3):
                dr = yolo.detect_and_track(frame, timestamp=6000.0, persist_track=True)
                temporal_live.analyze(frame, detections=dr.detections, zone_events=dr.zone_events, timestamp=6000.0)
            temporal_live.reset()
            for i in range(n_frames):
                ts = 6100.0 + i * 0.05
                e2e_t0 = time.perf_counter()
                det320 = yolo.detect_and_track(frame, timestamp=ts, persist_track=True)
                t320 = temporal_live.analyze(frame, detections=det320.detections, zone_events=det320.zone_events, timestamp=ts)
                iot_read = sim.step(ts)
                fusion.update_and_fuse(
                    extract_visual_observations(det320, t320) + extract_iot_observations(iot_read),
                    timestamp=ts,
                )
                e2e_320_ms.append((time.perf_counter() - e2e_t0) * 1000.0)
                yolo320_ms.append(det320.inference_ms)
        finally:
            db.close()

    def _row(name: str, vals: list[float]) -> dict[str, Any]:
        arr = np.array(vals if vals else [0.0], dtype=np.float64)
        avg = float(np.mean(arr))
        return {
            "component": name,
            "avg_ms": round(avg, 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "effective_fps": round(1000.0 / max(avg, 1e-6), 2),
        }

    rows = [
        _row("YOLO11n_ONNX_320", yolo320_ms),
        _row("YOLO11n_ONNX_416", yolo416_ms),
        _row("Temporal_OpticalFlow_Baseline", flow_ms),
        _row("YOLO11n_Pose_Stride4_Amortized", pose_amortized_ms),
        _row("YOLO11n_Pose_ActiveCall", pose_active_ms),
        _row("CNN_ConvLSTM_Temporal", convlstm_temp_ms),
        _row("Acoustic_Prefilter_Gate", prefilter_ms_list),
        _row("AST_INT8_Audio_Window", ast_ms_list),
        _row("EndToEnd_Live_320_Pose_Fusion", e2e_320_ms),
        _row("EndToEnd_Live_416_Pose_Fusion", e2e_416_ms),
    ]

    results_dir = config.resolve_path(config.settings["paths"]["results_dir"])
    metrics_dir = results_dir / "metrics"
    graphs_dir = results_dir / "graphs"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    csv_path = metrics_dir / "phase8_edge_benchmark.csv"
    json_path = metrics_dir / "phase8_edge_benchmark.json"
    graph_path = graphs_dir / "phase8_edge_latency_breakdown.png"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_payload = {
        "hardware": EdgeProfiler.to_dict(spec),
        "model_sizes_mb": model_sizes_mb,
        "peak_process_rss_mb": profiler.peak_rss_mb,
        "avg_cpu_percent": round(float(np.mean(cpu_samples)), 1),
        "stage_benchmarks": rows,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # 2-panel publication-grade chart: Component Latencies (log scale) + Live Edge Throughput (FPS)
    fig, (ax_lat, ax_fps) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    lat_rows = [
        r for r in rows
        if r["component"] not in {"YOLO11n_Pose_ActiveCall"}
    ]
    y_pos = np.arange(len(lat_rows))
    h = 0.36
    avgs = [r["avg_ms"] for r in lat_rows]
    p95s = [r["p95_ms"] for r in lat_rows]
    ax_lat.barh(y_pos + h / 2, avgs, h, label="Avg Latency (ms)", color="#1f77b4")
    ax_lat.barh(y_pos - h / 2, p95s, h, label="P95 Latency (ms)", color="#ff7f0e")
    ax_lat.set_xscale("log")
    ax_lat.set_xlim(0.05, max(p95s) * 4.5)
    ax_lat.set_yticks(y_pos)
    ax_lat.set_yticklabels([r["component"] for r in lat_rows], fontsize=8.8)
    ax_lat.invert_yaxis()
    ax_lat.set_xlabel("Latency (ms, log scale)")
    ax_lat.set_title("Per-Component Edge Latency (Avg vs. P95)")
    ax_lat.legend(loc="lower right", fontsize=8.5)
    ax_lat.grid(axis="x", alpha=0.25)
    for yi, avg_v in zip(y_pos, avgs):
        ax_lat.text(avg_v * 1.15, yi + h / 2, f"{avg_v:.1f} ms", va="center", fontsize=8, color="#124e78")

    fps_names = [
        "EndToEnd_Live_416_Pose_Fusion",
        "EndToEnd_Live_320_Pose_Fusion",
        "YOLO11n_ONNX_416",
        "YOLO11n_ONNX_320",
    ]
    row_map = {r["component"]: r for r in rows}
    fps_vals = [row_map[k]["effective_fps"] for k in fps_names]
    fps_labels = ["E2E Live\n416px+Pose", "E2E Live\n320px+Pose", "YOLO ONNX\n416px", "YOLO ONNX\n320px"]
    fx = np.arange(len(fps_names))
    colors = ["#2ca02c", "#17becf", "#1f77b4", "#6baed6"]
    bars = ax_fps.bar(fx, fps_vals, 0.55, color=colors)
    ax_fps.axhline(15.0, linestyle="--", color="#888888", linewidth=1.1, label="15 FPS Target")
    ax_fps.axhline(30.0, linestyle=":", color="#d62728", linewidth=1.2, label="30 FPS Real-Time")
    ax_fps.set_xticks(fx)
    ax_fps.set_xticklabels(fps_labels, fontsize=8.8)
    ax_fps.set_ylim(0, max(fps_vals) * 1.25)
    ax_fps.set_ylabel("Throughput (FPS)")
    ax_fps.set_title("Optimized Edge Vision + Pose + Fusion FPS")
    ax_fps.legend(loc="upper left", fontsize=8.2)
    ax_fps.grid(axis="y", alpha=0.25)
    for bar, fv in zip(bars, fps_vals):
        ax_fps.text(
            bar.get_x() + bar.get_width() / 2.0,
            fv + 1.0,
            f"{fv:.1f} FPS",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(
        f"Edge System Benchmark on {spec.processor} | OMP=2/ONNX+Pose | Peak RSS: {profiler.peak_rss_mb:.1f} MB",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(graph_path, dpi=180)
    plt.close(fig)

    report_path = generate_markdown_report(results_dir)
    logger.info("Generated consolidated evaluation report at %s", report_path)

    print("\n=== Phase 8 End-to-End Edge System Benchmark ===")
    print(f"Device: {spec.processor} | RAM: {spec.total_ram_gb} GB | Peak RSS: {profiler.peak_rss_mb:.1f} MB | Avg CPU: {np.mean(cpu_samples):.1f}%")
    print(f"Model footprints (MB): {model_sizes_mb}")
    for r in rows:
        print(f"  {r['component']:35s} | avg={r['avg_ms']:7.2f}ms | p95={r['p95_ms']:7.2f}ms | rate={r['effective_fps']:6.2f}/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
