"""Phase 8 end-to-end edge system benchmark measuring hardware, model sizes, per-stage vs total latency, and memory."""

from __future__ import annotations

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

    profiler = EdgeProfiler()
    spec = get_hardware_spec(
        project_path=str(config.project_root),
        device_preference=config.settings["edge"]["device_preference"],
    )

    # Measure artifact footprints
    hf_ast_dir = (
        config.project_root / "models" / "hf_cache" / "hub" / "models--MIT--ast-finetuned-audioset-10-10-0.4593"
    )
    model_sizes_mb = {
        "yolo11n_pt_mb": _dir_size_mb(config.resolve_path(config.models["yolo"]["model_path"])),
        "yolo11n_onnx_mb": _dir_size_mb(config.resolve_path(config.models["yolo"]["onnx_path"])),
        "yolo11n_openvino_mb": _dir_size_mb(config.resolve_path(config.models["yolo"]["openvino_dir"])),
        "convlstm_ckpt_mb": _dir_size_mb(config.resolve_path(config.models["temporal"]["convlstm_checkpoint"])),
        "ast_hf_cache_mb": _dir_size_mb(hf_ast_dir),
    }

    yolo = YoloObjectDetector.from_config(config.settings, config.models, config.project_root)
    yolo.load()
    temporal = TemporalAnomalyDetector.from_config(config.settings, config.models, config.project_root)
    temporal.load_convlstm()
    ast = ASTAudioClassifier.from_config(config.settings, config.models)
    ast.load()
    sim = IoTSensorSimulator()
    fusion = AdaptiveMultimodalFusion.from_config(config.settings, config.models)
    reasoner = IncidentReasoner.from_app_config(config)

    import ultralytics

    bus_img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    frame = cv2.resize(bus_img, (640, 480)) if bus_img is not None else np.full((480, 640, 3), 120, dtype=np.uint8)

    # Load one real ESC-50 glass_breaking sample if present, else synthetic tone
    esc_audio_dir = config.resolve_path(config.settings["paths"]["datasets_dir"]) / "raw" / "ESC-50-master" / "audio"
    wavs = sorted(esc_audio_dir.glob("*.wav")) if esc_audio_dir.exists() else []
    if wavs:
        w_raw, sr = sf.read(str(wavs[0]), dtype="float32", always_2d=False)
        if w_raw.ndim == 2:
            w_raw = np.mean(w_raw, axis=1)
        wave16 = resample_audio(w_raw, int(sr), 16000)
    else:
        wave16 = (0.2 * np.sin(2 * np.pi * 880 * np.linspace(0, 3, 48000, dtype=np.float32))).astype(np.float32)

    yolo_ms_list: list[float] = []
    temp_ms_list: list[float] = []
    ast_ms_list: list[float] = []
    fusion_e2e_ms_list: list[float] = []
    cpu_samples: list[float] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        db = SurveillanceDB(Path(tmp_dir) / "bench.db")
        alerts = AlertManager(screenshots_dir=Path(tmp_dir) / "shots", cooldown_sec=0.1)
        try:
            # Warmup audio once
            ast.classify_waveform(wave16, 16000, skip_silence_gate=True)

            n_frames = 30
            sim.set_scenario("break_in_scenario")
            for i in range(n_frames):
                ts = 5000.0 + i * 0.1
                e2e_t0 = time.perf_counter()

                det_res = yolo.detect_and_track(frame, timestamp=ts, persist_track=True)
                yolo_ms_list.append(det_res.inference_ms)

                t_res = temporal.analyze(frame, detections=det_res.detections, zone_events=det_res.zone_events, timestamp=ts)
                temp_ms_list.append(t_res.inference_ms)

                # Run AST every 10 frames (simulating ~2.5s hop)
                aud_obs = []
                if i % 10 == 0:
                    aud_res = ast.classify_waveform(wave16, 16000, timestamp=ts, skip_silence_gate=True)
                    ast_ms_list.append(aud_res.inference_ms)
                    aud_obs = extract_audio_observations(aud_res)

                iot_read = sim.step(ts)
                obs = extract_visual_observations(det_res, t_res) + aud_obs + extract_iot_observations(iot_read)
                inc = fusion.update_and_fuse(obs, timestamp=ts)
                if i == n_frames - 1:
                    rsn = reasoner.reason(inc)
                    alerts.dispatch(inc, rsn, annotated_frame=frame, force=True)
                    db.log_incident(inc, rsn)

                e2e_ms = (time.perf_counter() - e2e_t0) * 1000.0
                # Record non-AST frame end-to-end vs AST-triggered ticks separately; here record frame-level e2e without AST blocking
                if i % 10 != 0:
                    fusion_e2e_ms_list.append(e2e_ms)

                telem = profiler.sample()
                cpu_samples.append(telem.cpu_percent)
        finally:
            db.close()

    rows = [
        {
            "component": "YOLO11n_ONNX_Vision",
            "avg_ms": round(float(np.mean(yolo_ms_list)), 2),
            "p95_ms": round(float(np.percentile(yolo_ms_list, 95)), 2),
            "effective_fps": round(1000.0 / max(float(np.mean(yolo_ms_list)), 1e-6), 2),
        },
        {
            "component": "Temporal_Baseline_ConvLSTM",
            "avg_ms": round(float(np.mean(temp_ms_list)), 2),
            "p95_ms": round(float(np.percentile(temp_ms_list, 95)), 2),
            "effective_fps": round(1000.0 / max(float(np.mean(temp_ms_list)), 1e-6), 2),
        },
        {
            "component": "AST_INT8_Audio_Window",
            "avg_ms": round(float(np.mean(ast_ms_list)), 2),
            "p95_ms": round(float(np.percentile(ast_ms_list, 95)), 2),
            "effective_fps": round(1000.0 / max(float(np.mean(ast_ms_list)), 1e-6), 2),
        },
        {
            "component": "EndToEnd_Video_Temporal_Fusion_PerFrame",
            "avg_ms": round(float(np.mean(fusion_e2e_ms_list)), 2),
            "p95_ms": round(float(np.percentile(fusion_e2e_ms_list, 95)), 2),
            "effective_fps": round(1000.0 / max(float(np.mean(fusion_e2e_ms_list)), 1e-6), 2),
        },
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

    # Latency bar chart (exclude 2-second AST from ms axis or show side-by-side)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    comps = [r["component"] for r in rows]
    avgs = [r["avg_ms"] for r in rows]
    p95s = [r["p95_ms"] for r in rows]
    x = np.arange(len(comps))
    w = 0.35
    ax.bar(x - w / 2, avgs, w, label="Avg Latency (ms)", color="#1f77b4")
    ax.bar(x + w / 2, p95s, w, label="P95 Latency (ms)", color="#ff7f0e")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(comps, rotation=12, ha="right")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title(f"Edge Latency Breakdown on {spec.processor} (Peak RSS: {profiler.peak_rss_mb:.1f} MB)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(graph_path, dpi=150)
    plt.close(fig)

    report_path = generate_markdown_report(results_dir)
    logger.info("Generated consolidated evaluation report at %s", report_path)

    print("\n=== Phase 8 End-to-End Edge System Benchmark ===")
    print(f"Device: {spec.processor} | RAM: {spec.total_ram_gb} GB | Peak RSS: {profiler.peak_rss_mb:.1f} MB | Avg CPU: {np.mean(cpu_samples):.1f}%")
    print(f"Model footprints (MB): {model_sizes_mb}")
    for r in rows:
        print(f"  {r['component']:40s} | avg={r['avg_ms']:7.2f}ms | p95={r['p95_ms']:7.2f}ms | rate={r['effective_fps']:6.2f}/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
