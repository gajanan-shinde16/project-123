"""Shared configuration, logging, and edge hardware profiling utilities."""

from modules.common.config import AppConfig, load_config, get_project_root
from modules.common.logger import setup_logging, get_logger
from modules.common.device_profiler import (
    DeviceTelemetry,
    EdgeProfiler,
    HardwareSpec,
    detect_compute_device,
    enumerate_audio_input_devices,
    enumerate_camera_devices,
    get_hardware_spec,
)

__all__ = [
    "AppConfig",
    "DeviceTelemetry",
    "EdgeProfiler",
    "HardwareSpec",
    "detect_compute_device",
    "enumerate_audio_input_devices",
    "enumerate_camera_devices",
    "get_hardware_spec",
    "get_logger",
    "load_config",
    "get_project_root",
    "setup_logging",
]
