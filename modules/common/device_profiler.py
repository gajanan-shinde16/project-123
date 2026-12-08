"""Hardware inspection, compute backend detection, camera/mic enumeration, and edge telemetry."""

from __future__ import annotations

import os
import platform
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import psutil

_CPU_CACHE_LOCK = threading.Lock()
_CPU_LAST_TS = 0.0
_CPU_LAST_PCT = 0.0
psutil.cpu_percent(interval=None)


@dataclass(frozen=True)
class HardwareSpec:
    """Static specifications of the edge laptop running surveillance inference."""

    os_name: str
    os_version: str
    architecture: str
    processor: str
    physical_cores: int | None
    logical_cores: int | None
    total_ram_gb: float
    available_ram_gb: float
    project_disk_free_gb: float
    python_version: str
    compute_device: str
    cuda_available: bool
    cuda_device_name: str | None
    onnxruntime_providers: list[str]
    openvino_available: bool


@dataclass(frozen=True)
class DeviceTelemetry:
    """Point-in-time CPU and memory utilization snapshot."""

    timestamp: float
    cpu_percent: float
    system_ram_percent: float
    system_ram_used_gb: float
    process_rss_mb: float


def detect_compute_device(preference: str = "auto") -> str:
    """Select the active compute device ('cuda' or 'cpu') based on hardware and preference."""
    pref = preference.strip().lower()
    if pref == "cpu":
        return "cpu"

    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
    except ImportError:
        has_cuda = False

    if pref == "cuda":
        return "cuda" if has_cuda else "cpu"
    return "cuda" if has_cuda else "cpu"


def _get_processor_name() -> str:
    """Read a friendly CPU brand name on Windows, falling back to platform.processor()."""
    if platform.system() == "Windows":
        try:
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if value:
                    return str(value).strip()
        except OSError:
            pass
    return platform.processor() or "Unknown CPU"


def get_hardware_spec(project_path: str = ".", device_preference: str = "auto") -> HardwareSpec:
    """Collect verified edge device hardware and runtime backend capabilities."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(project_path)

    cuda_available = False
    cuda_device_name: str | None = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            cuda_device_name = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    ort_providers: list[str] = []
    try:
        import onnxruntime as ort

        ort_providers = list(ort.get_available_providers())
    except ImportError:
        pass

    openvino_available = False
    try:
        import openvino  # noqa: F401

        openvino_available = True
    except ImportError:
        pass

    return HardwareSpec(
        os_name=platform.system(),
        os_version=platform.version(),
        architecture=platform.machine(),
        processor=_get_processor_name(),
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True),
        total_ram_gb=round(vm.total / (1024**3), 2),
        available_ram_gb=round(vm.available / (1024**3), 2),
        project_disk_free_gb=round(disk.free / (1024**3), 2),
        python_version=platform.python_version(),
        compute_device=detect_compute_device(device_preference),
        cuda_available=cuda_available,
        cuda_device_name=cuda_device_name,
        onnxruntime_providers=ort_providers,
        openvino_available=openvino_available,
    )


def enumerate_camera_devices(max_index: int = 5, backend: str = "auto") -> list[dict[str, Any]]:
    """Probe available local webcam indices (supports switching inbuilt vs external USB cameras)."""
    try:
        import cv2
    except ImportError:
        return []

    backend_map = {
        "auto": cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY,
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "any": cv2.CAP_ANY,
    }
    api_pref = backend_map.get(backend.lower(), cv2.CAP_ANY)

    devices: list[dict[str, Any]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, api_pref)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            continue

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        ok, _ = cap.read()
        cap.release()

        devices.append(
            {
                "index": idx,
                "label": f"Camera {idx} ({width}x{height})",
                "width": width,
                "height": height,
                "reported_fps": round(fps, 1),
                "frame_readable": bool(ok),
                "backend": backend,
            }
        )
    return devices


def enumerate_audio_input_devices() -> list[dict[str, Any]]:
    """Enumerate available microphone/audio input devices (inbuilt and external USB)."""
    try:
        import sounddevice as sd
    except ImportError:
        return []

    devices: list[dict[str, Any]] = []
    try:
        default_in = sd.default.device[0] if sd.default.device else None
        hostapis = sd.query_hostapis()
        all_devs = sd.query_devices()
    except Exception:
        return []

    for idx, dev in enumerate(all_devs):
        max_in = int(dev.get("max_input_channels", 0))
        if max_in <= 0:
            continue
        host_idx = int(dev.get("hostapi", 0))
        host_name = (
            hostapis[host_idx].get("name", "") if 0 <= host_idx < len(hostapis) else ""
        )
        devices.append(
            {
                "index": idx,
                "name": str(dev.get("name", f"Mic {idx}")),
                "host_api": host_name,
                "max_input_channels": max_in,
                "default_samplerate": int(dev.get("default_samplerate", 16000)),
                "is_default": idx == default_in,
            }
        )
    return devices


class EdgeProfiler:
    """Lightweight process-level resource sampler for real-time edge benchmarking."""

    def __init__(self) -> None:
        self._process = psutil.Process(os.getpid())
        self._process.cpu_percent(interval=None)
        self._peak_rss_mb = 0.0

    def sample(self) -> DeviceTelemetry:
        """Capture current system CPU/RAM and process RSS footprint without cross-instance timer reset."""
        global _CPU_LAST_TS, _CPU_LAST_PCT
        now = time.time()
        with _CPU_CACHE_LOCK:
            if (now - _CPU_LAST_TS) >= 0.8:
                _CPU_LAST_PCT = round(psutil.cpu_percent(interval=None), 1)
                _CPU_LAST_TS = now
            cpu_pct = _CPU_LAST_PCT
        vm = psutil.virtual_memory()
        rss_mb = self._process.memory_info().rss / (1024**2)
        if rss_mb > self._peak_rss_mb:
            self._peak_rss_mb = rss_mb
        return DeviceTelemetry(
            timestamp=now,
            cpu_percent=cpu_pct,
            system_ram_percent=round(vm.percent, 1),
            system_ram_used_gb=round(vm.used / (1024**3), 2),
            process_rss_mb=round(rss_mb, 2),
        )

    @property
    def peak_rss_mb(self) -> float:
        """Peak RSS memory observed by this profiler instance in MB."""
        return round(self._peak_rss_mb, 2)

    @staticmethod
    def to_dict(spec: HardwareSpec) -> dict[str, Any]:
        """Convert HardwareSpec dataclass into a JSON-serializable dictionary."""
        return asdict(spec)
