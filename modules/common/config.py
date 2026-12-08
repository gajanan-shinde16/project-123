"""Configuration loader and validator with project-relative cache setup."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional before dependencies install
    load_dotenv = None


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    """Container for validated application and model configurations."""

    project_root: Path
    settings: dict[str, Any]
    models: dict[str, Any]

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        """Resolve a path relative to the project root."""
        path = Path(relative_or_abs)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()


def _configure_local_caches(project_root: Path) -> None:
    """Keep ML framework caches inside the project directory and cap CPU thread oversubscription."""
    defaults = {
        "HF_HOME": project_root / "models" / "hf_cache",
        "TORCH_HOME": project_root / "models" / "torch_cache",
        "YOLO_CONFIG_DIR": project_root / "models" / "ultralytics_config",
    }
    for env_key, default_dir in defaults.items():
        if not os.environ.get(env_key):
            os.environ[env_key] = str(default_dir.resolve())
        Path(os.environ[env_key]).mkdir(parents=True, exist_ok=True)

    # Prevent PyTorch / ONNX / OpenBLAS thread pools from saturating all laptop CPU cores simultaneously
    for thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(thread_env, "2")


def _validate_settings(settings: dict[str, Any]) -> None:
    """Validate critical runtime settings."""
    video = settings.get("video", {})
    if int(video.get("frame_width", 0)) <= 0 or int(video.get("frame_height", 0)) <= 0:
        raise ValueError("video.frame_width and video.frame_height must be positive integers.")
    if int(video.get("frame_skip", 1)) < 1:
        raise ValueError("video.frame_skip must be >= 1.")
    if int(video.get("target_fps", 1)) < 1:
        raise ValueError("video.target_fps must be >= 1.")

    for zone in video.get("restricted_zones", []):
        polygon = zone.get("polygon", [])
        if len(polygon) < 3:
            raise ValueError(f"Restricted zone '{zone.get('name', 'unnamed')}' needs >= 3 points.")
        for point in polygon:
            if len(point) != 2:
                raise ValueError("Zone polygon vertices must be [x, y] pairs.")
            x, y = float(point[0]), float(point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("Zone polygon coordinates must be normalized in [0.0, 1.0].")

    audio = settings.get("audio", {})
    if int(audio.get("sample_rate", 0)) <= 0:
        raise ValueError("audio.sample_rate must be positive.")
    if float(audio.get("window_seconds", 0.0)) <= 0.0:
        raise ValueError("audio.window_seconds must be positive.")
    if float(audio.get("hop_seconds", 0.0)) <= 0.0:
        raise ValueError("audio.hop_seconds must be positive.")

    fusion = settings.get("fusion", {})
    if float(fusion.get("correlation_window_sec", 0.0)) <= 0.0:
        raise ValueError("fusion.correlation_window_sec must be positive.")


def _validate_models(models: dict[str, Any]) -> None:
    """Validate model configuration parameters."""
    yolo = models.get("yolo", {})
    conf = float(yolo.get("confidence_threshold", 0.35))
    iou = float(yolo.get("iou_threshold", 0.45))
    if not (0.0 < conf <= 1.0):
        raise ValueError("yolo.confidence_threshold must be in (0.0, 1.0].")
    if not (0.0 < iou <= 1.0):
        raise ValueError("yolo.iou_threshold must be in (0.0, 1.0].")

    weights = models.get("fusion", {}).get("base_weights", {})
    if any(float(v) < 0.0 for v in weights.values()):
        raise ValueError("fusion.base_weights must be non-negative.")
    if sum(float(v) for v in weights.values()) <= 0.0:
        raise ValueError("fusion.base_weights sum must be > 0.")


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_config(
    settings_path: str | Path | None = None,
    model_config_path: str | Path | None = None,
    project_root: Path | None = None,
) -> AppConfig:
    """Load `.env`, `settings.yaml`, and `model_config.yaml`, then validate."""
    root = (project_root or get_project_root()).resolve()
    env_file = root / ".env"
    if load_dotenv is not None and env_file.exists():
        load_dotenv(env_file, override=False)

    _configure_local_caches(root)

    s_path = Path(settings_path) if settings_path else root / "config" / "settings.yaml"
    m_path = Path(model_config_path) if model_config_path else root / "config" / "model_config.yaml"
    if not s_path.is_absolute():
        s_path = root / s_path
    if not m_path.is_absolute():
        m_path = root / m_path

    settings = _load_yaml(s_path)
    models = _load_yaml(m_path)

    _validate_settings(settings)
    _validate_models(models)

    # Allow environment overrides for Ollama without hardcoding secrets/hosts in code
    ollama_host = os.environ.get("OLLAMA_HOST")
    ollama_model = os.environ.get("OLLAMA_MODEL")
    if ollama_host:
        models.setdefault("llm", {})["host"] = ollama_host
    if ollama_model:
        models.setdefault("llm", {})["model"] = ollama_model

    return AppConfig(project_root=root, settings=settings, models=models)
