"""Configurable residential IoT sensor simulator (PIR, door/window, smoke/gas, temperature)."""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SensorReading:
    """Normalized timestamped reading from either simulated or physical IoT sensors."""

    timestamp: float
    sensor_id: str
    sensor_type: str  # pir | door_contact | smoke_gas | temperature
    location: str
    state: str
    value: float
    unit: str
    is_triggered: bool
    confidence: float
    source: str = "simulated"  # simulated | mqtt | serial

    def to_dict(self) -> dict[str, Any]:
        """Serialize reading to a JSON-compatible dict."""
        return asdict(self)


class IoTSensorSimulator:
    """Thread-safe smart-home sensor simulator with scenario presets and manual overrides."""

    SCENARIOS = (
        "normal_baseline",
        "intrusion_door_pir",
        "break_in_scenario",
        "fire_smoke_hazard",
        "manual",
    )

    def __init__(self, seed: int = 42, max_history: int = 300) -> None:
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._scenario = "normal_baseline"
        self._history: deque[SensorReading] = deque(maxlen=max_history)
        self._manual_overrides: dict[str, dict[str, Any]] = {}
        self._latest: dict[str, SensorReading] = {}
        self.step()  # Populate initial clean readings

    @property
    def scenario(self) -> str:
        """Return currently active simulation scenario."""
        with self._lock:
            return self._scenario

    def set_scenario(self, scenario: str) -> None:
        """Switch simulation scenario preset."""
        name = scenario.strip().lower()
        if name not in self.SCENARIOS:
            raise ValueError(f"Unsupported IoT scenario '{scenario}'. Valid: {self.SCENARIOS}")
        with self._lock:
            self._scenario = name
            if name != "manual":
                self._manual_overrides.clear()

    def trigger_sensor(
        self,
        sensor_type: str,
        triggered: bool = True,
        value: float | None = None,
    ) -> None:
        """Manually override a sensor (used in interactive UI testing and unit tests)."""
        stype = sensor_type.strip().lower()
        with self._lock:
            self._scenario = "manual"
            self._manual_overrides[stype] = {"triggered": bool(triggered), "value": value}

    def reset(self) -> None:
        """Restore normal residential baseline across all simulated sensors."""
        with self._lock:
            self._scenario = "normal_baseline"
            self._manual_overrides.clear()

    def step(self, timestamp: float | None = None) -> list[SensorReading]:
        """Generate one synchronized batch of readings for all four residential sensors."""
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            scenario = self._scenario
            overrides = dict(self._manual_overrides)

        pir_trig = scenario in {"intrusion_door_pir", "break_in_scenario"}
        door_trig = scenario in {"intrusion_door_pir", "break_in_scenario"}
        smoke_trig = scenario == "fire_smoke_hazard"
        temp_trig = scenario == "fire_smoke_hazard"

        pir_val = 1.0 if pir_trig else 0.0
        door_val = 1.0 if door_trig else 0.0
        smoke_val = round(self._rng.uniform(220.0, 420.0) if smoke_trig else self._rng.uniform(12.0, 35.0), 1)
        temp_val = round(self._rng.uniform(54.0, 68.0) if temp_trig else self._rng.uniform(23.5, 26.5), 1)

        if "pir" in overrides:
            pir_trig = bool(overrides["pir"]["triggered"])
            pir_val = float(overrides["pir"]["value"] if overrides["pir"]["value"] is not None else (1.0 if pir_trig else 0.0))
        if "door_contact" in overrides:
            door_trig = bool(overrides["door_contact"]["triggered"])
            door_val = float(overrides["door_contact"]["value"] if overrides["door_contact"]["value"] is not None else (1.0 if door_trig else 0.0))
        if "smoke_gas" in overrides:
            smoke_trig = bool(overrides["smoke_gas"]["triggered"])
            smoke_val = float(overrides["smoke_gas"]["value"] if overrides["smoke_gas"]["value"] is not None else (310.0 if smoke_trig else 22.0))
        if "temperature" in overrides:
            temp_trig = bool(overrides["temperature"]["triggered"])
            temp_val = float(overrides["temperature"]["value"] if overrides["temperature"]["value"] is not None else (60.0 if temp_trig else 25.0))

        readings = [
            SensorReading(
                timestamp=ts,
                sensor_id="pir_entryway",
                sensor_type="pir",
                location="Entryway",
                state="MOTION" if pir_trig else "CLEAR",
                value=pir_val,
                unit="bool",
                is_triggered=pir_trig,
                confidence=0.88 if pir_trig else 0.95,
                source="simulated",
            ),
            SensorReading(
                timestamp=ts,
                sensor_id="door_front",
                sensor_type="door_contact",
                location="Front Door",
                state="OPEN" if door_trig else "CLOSED",
                value=door_val,
                unit="bool",
                is_triggered=door_trig,
                confidence=0.95 if door_trig else 0.98,
                source="simulated",
            ),
            SensorReading(
                timestamp=ts,
                sensor_id="smoke_kitchen",
                sensor_type="smoke_gas",
                location="Kitchen",
                state="HAZARD" if smoke_trig else "NORMAL",
                value=smoke_val,
                unit="ppm",
                is_triggered=smoke_trig,
                confidence=min(0.99, 0.65 + (smoke_val - 150.0) / 500.0) if smoke_trig else 0.96,
                source="simulated",
            ),
            SensorReading(
                timestamp=ts,
                sensor_id="temp_living",
                sensor_type="temperature",
                location="Living Room",
                state="HIGH_TEMP" if temp_trig else "NORMAL",
                value=temp_val,
                unit="C",
                is_triggered=temp_trig,
                confidence=min(0.98, 0.60 + (temp_val - 45.0) / 40.0) if temp_trig else 0.96,
                source="simulated",
            ),
        ]

        with self._lock:
            for r in readings:
                self._latest[r.sensor_id] = r
                self._history.append(r)
        return readings

    def get_latest(self) -> dict[str, SensorReading]:
        """Return latest reading keyed by sensor_id."""
        with self._lock:
            return dict(self._latest)

    def get_history(self, limit: int = 100) -> list[SensorReading]:
        """Return chronological simulated sensor history."""
        with self._lock:
            return list(self._history)[-limit:]
