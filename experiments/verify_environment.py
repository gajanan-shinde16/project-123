"""Phase 1 environment, dependency, camera, and microphone verification script."""

from __future__ import annotations

import importlib
import json
import sqlite3
import sys
from pathlib import Path

# Allow running directly as `python experiments/verify_environment.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common import (  # noqa: E402
    EdgeProfiler,
    enumerate_audio_input_devices,
    enumerate_camera_devices,
    get_hardware_spec,
    get_logger,
    load_config,
    setup_logging,
)


REQUIRED_PACKAGES = [
    ("torch", "PyTorch"),
    ("torchvision", "TorchVision"),
    ("torchaudio", "TorchAudio"),
    ("ultralytics", "Ultralytics YOLO"),
    ("cv2", "OpenCV"),
    ("transformers", "HuggingFace Transformers"),
    ("onnxruntime", "ONNX Runtime"),
    ("openvino", "OpenVINO"),
    ("sounddevice", "SoundDevice"),
    ("soundfile", "SoundFile"),
    ("librosa", "Librosa"),
    ("scipy", "SciPy"),
    ("sklearn", "scikit-learn"),
    ("streamlit", "Streamlit"),
    ("paho.mqtt.client", "Paho MQTT"),
    ("serial", "PySerial"),
    ("psutil", "psutil"),
    ("yaml", "PyYAML"),
]


def check_packages() -> dict[str, dict[str, str | bool]]:
    """Import each required package and capture its installed version."""
    results: dict[str, dict[str, str | bool]] = {}
    for module_name, label in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(module_name)
            version = getattr(mod, "__version__", "installed")
            results[label] = {"module": module_name, "available": True, "version": str(version)}
        except Exception as exc:
            results[label] = {"module": module_name, "available": False, "error": str(exc)}
    results["SQLite3 (stdlib)"] = {
        "module": "sqlite3",
        "available": True,
        "version": sqlite3.sqlite_version,
    }
    return results


def check_ollama(host: str) -> dict[str, str | bool | list[str]]:
    """Check whether a local Ollama server is running without failing Phase 1."""
    try:
        import requests

        resp = requests.get(f"{host.rstrip('/')}/api/tags", timeout=2.0)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return {"available": True, "models": models}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def main() -> int:
    """Run hardware, dependency, camera, and audio device checks and persist JSON report."""
    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("verify_environment")

    profiler = EdgeProfiler()
    spec = get_hardware_spec(
        project_path=str(config.project_root),
        device_preference=config.settings["edge"]["device_preference"],
    )
    packages = check_packages()
    cameras = enumerate_camera_devices(
        max_index=5,
        backend=config.settings["video"].get("camera_backend", "auto"),
    )
    microphones = enumerate_audio_input_devices()
    ollama_status = check_ollama(config.models["llm"]["host"])
    telemetry = profiler.sample()

    report = {
        "hardware": EdgeProfiler.to_dict(spec),
        "packages": packages,
        "cameras": cameras,
        "microphones": microphones,
        "ollama": ollama_status,
        "telemetry": {
            "cpu_percent": telemetry.cpu_percent,
            "system_ram_percent": telemetry.system_ram_percent,
            "system_ram_used_gb": telemetry.system_ram_used_gb,
            "process_rss_mb": telemetry.process_rss_mb,
        },
    }

    metrics_dir = config.resolve_path(config.settings["paths"]["results_dir"]) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "phase1_environment_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    missing = [name for name, info in packages.items() if not info["available"]]
    logger.info("CPU: %s (%s logical cores)", spec.processor, spec.logical_cores)
    logger.info(
        "RAM: %.2f GB total / %.2f GB available | Compute device: %s (CUDA=%s)",
        spec.total_ram_gb,
        spec.available_ram_gb,
        spec.compute_device,
        spec.cuda_available,
    )
    logger.info("Cameras detected: %d | Audio input devices detected: %d", len(cameras), len(microphones))
    logger.info("Saved Phase 1 environment report to %s", out_path)

    print("\n=== Phase 1 Environment Summary ===")
    print(f"Python: {spec.python_version} | Device: {spec.compute_device} | CUDA: {spec.cuda_available}")
    print(f"CPU: {spec.processor} ({spec.logical_cores} logical cores)")
    print(f"RAM: {spec.total_ram_gb} GB total, {spec.available_ram_gb} GB available")
    print(f"ONNX Providers: {spec.onnxruntime_providers} | OpenVINO: {spec.openvino_available}")
    print(f"Cameras found: {len(cameras)} -> {[c['label'] for c in cameras]}")
    print(f"Microphones found: {len(microphones)} -> {[m['name'] for m in microphones[:6]]}")
    print(f"Ollama reachable: {ollama_status.get('available', False)}")
    if missing:
        print(f"Missing packages ({len(missing)}): {missing}")
        return 1
    print("All required Python packages imported successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
