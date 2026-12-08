"""Unit tests for Phase 1 configuration, logging, and edge hardware profiling."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from modules.common import (
    EdgeProfiler,
    detect_compute_device,
    enumerate_audio_input_devices,
    enumerate_camera_devices,
    get_hardware_spec,
    load_config,
)
from modules.common.config import _validate_models, _validate_settings


def test_load_config_success() -> None:
    cfg = load_config()
    assert cfg.project_root.exists()
    assert cfg.settings["video"]["frame_width"] > 0
    assert cfg.models["yolo"]["model_name"] == "yolo11n"
    assert abs(sum(cfg.models["fusion"]["base_weights"].values()) - 1.0) < 1e-6


def test_invalid_frame_skip_raises() -> None:
    cfg = load_config()
    bad_settings = copy.deepcopy(cfg.settings)
    bad_settings["video"]["frame_skip"] = 0
    with pytest.raises(ValueError, match="frame_skip"):
        _validate_settings(bad_settings)


def test_invalid_zone_bounds_raises() -> None:
    cfg = load_config()
    bad_settings = copy.deepcopy(cfg.settings)
    bad_settings["video"]["restricted_zones"][0]["polygon"][0] = [1.5, 0.2]
    with pytest.raises(ValueError, match="normalized"):
        _validate_settings(bad_settings)


def test_invalid_yolo_threshold_raises() -> None:
    cfg = load_config()
    bad_models = copy.deepcopy(cfg.models)
    bad_models["yolo"]["confidence_threshold"] = 1.5
    with pytest.raises(ValueError, match="confidence_threshold"):
        _validate_models(bad_models)


def test_hardware_spec_and_profiler() -> None:
    spec = get_hardware_spec(project_path=str(Path(".").resolve()), device_preference="auto")
    assert spec.total_ram_gb > 0
    assert spec.logical_cores is not None and spec.logical_cores >= 1
    assert spec.compute_device in {"cpu", "cuda"}
    assert detect_compute_device("cpu") == "cpu"

    profiler = EdgeProfiler()
    sample = profiler.sample()
    assert sample.process_rss_mb > 0
    assert 0.0 <= sample.system_ram_percent <= 100.0
    assert profiler.peak_rss_mb >= sample.process_rss_mb


def test_device_enumeration_safe() -> None:
    mics = enumerate_audio_input_devices()
    assert isinstance(mics, list)
    cams = enumerate_camera_devices(max_index=1)
    assert isinstance(cams, list)
