"""Unified IoT hub supporting software simulation, MQTT, and Arduino/ESP32 Serial."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from typing import Any

from modules.common.config import AppConfig
from modules.common.logger import get_logger
from modules.iot.sensor_simulator import IoTSensorSimulator, SensorReading

logger = get_logger("iot.hub")


class IoTMQTTSerialHub:
    """Background IoT ingestion hub extensible from simulator to physical ESP32/Arduino."""

    def __init__(
        self,
        mode: str = "simulated",
        mqtt_host: str = "127.0.0.1",
        mqtt_port: int = 1883,
        topic_prefix: str = "surveillance/home/sensors",
        serial_port: str = "",
        serial_baud: int = 115200,
        poll_interval_sec: float = 1.0,
        max_history: int = 300,
    ) -> None:
        self.mode = mode.strip().lower()
        self.mqtt_host = mqtt_host
        self.mqtt_port = int(mqtt_port)
        self.topic_prefix = topic_prefix.rstrip("/")
        self.serial_port = serial_port
        self.serial_baud = int(serial_baud)
        self.poll_interval_sec = max(0.2, float(poll_interval_sec))

        self.simulator = IoTSensorSimulator(max_history=max_history)
        self._lock = threading.Lock()
        self._latest: dict[str, SensorReading] = dict(self.simulator.get_latest())
        self._history: deque[SensorReading] = deque(maxlen=max_history)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._mqtt_client: Any = None
        self._serial_conn: Any = None
        self.connection_status = "ready"
        self.last_error: str | None = None

    @classmethod
    def from_app_config(cls, config: AppConfig) -> "IoTMQTTSerialHub":
        """Construct IoTMQTTSerialHub from settings.yaml and environment variables."""
        iot = config.settings.get("iot", {})
        return cls(
            mode=str(iot.get("mode", "simulated")),
            mqtt_host=os.environ.get("MQTT_BROKER_HOST", "127.0.0.1"),
            mqtt_port=int(os.environ.get("MQTT_BROKER_PORT", "1883")),
            topic_prefix=str(iot.get("mqtt_topic_prefix", "surveillance/home/sensors")),
            serial_port=str(iot.get("serial_port", "")),
            serial_baud=int(iot.get("serial_baud", 115200)),
            poll_interval_sec=float(iot.get("poll_interval_sec", 1.0)),
        )

    def start(self) -> None:
        """Start background IoT polling/subscription thread without failing if broker is offline."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        if self.mode == "mqtt":
            self._init_mqtt()
        elif self.mode == "serial":
            self._init_serial()
        else:
            self.connection_status = "simulated"

        self._thread = threading.Thread(target=self._run_loop, name="IoTSensorHubThread", daemon=True)
        self._thread.start()
        logger.info("IoT hub started (mode=%s, status=%s)", self.mode, self.connection_status)

    def stop(self) -> None:
        """Stop IoT polling thread and close any MQTT/Serial connections."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._mqtt_client is not None:
            try:
                self._mqtt_client.loop_stop()
                self._mqtt_client.disconnect()
            except Exception:
                pass
            self._mqtt_client = None
        if self._serial_conn is not None:
            try:
                self._serial_conn.close()
            except Exception:
                pass
            self._serial_conn = None

    def _init_mqtt(self) -> None:
        try:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            user = os.environ.get("MQTT_USERNAME", "")
            pwd = os.environ.get("MQTT_PASSWORD", "")
            if user:
                client.username_pw_set(user, pwd)
            client.on_message = self._on_mqtt_message
            client.connect(self.mqtt_host, self.mqtt_port, keepalive=30)
            client.subscribe(f"{self.topic_prefix}/#")
            client.loop_start()
            self._mqtt_client = client
            self.connection_status = "mqtt_connected"
            self.last_error = None
        except Exception as exc:
            self.last_error = f"MQTT unavailable ({exc}); falling back to simulated sensors."
            self.connection_status = "simulated_fallback"
            logger.warning(self.last_error)

    def _init_serial(self) -> None:
        if not self.serial_port:
            self.last_error = "Serial port not configured; using simulated fallback."
            self.connection_status = "simulated_fallback"
            logger.warning(self.last_error)
            return
        try:
            import serial

            self._serial_conn = serial.Serial(self.serial_port, self.serial_baud, timeout=1.0)
            self.connection_status = "serial_connected"
            self.last_error = None
        except Exception as exc:
            self.last_error = f"Serial unavailable ({exc}); falling back to simulated sensors."
            self.connection_status = "simulated_fallback"
            logger.warning(self.last_error)

    def ingest_payload(self, payload: dict[str, Any], source: str = "mqtt") -> list[SensorReading]:
        """Parse normalized JSON telemetry from MQTT or ESP32/Arduino Serial into SensorReadings."""
        ts = float(payload.get("timestamp", time.time()))
        readings: list[SensorReading] = []
        mapping = [
            ("pir", "pir_entryway", "Entryway", "bool", lambda v: bool(int(float(v))), lambda b: "MOTION" if b else "CLEAR", 0.90),
            ("door", "door_front", "Front Door", "bool", lambda v: bool(int(float(v))), lambda b: "OPEN" if b else "CLOSED", 0.95),
            ("smoke_ppm", "smoke_kitchen", "Kitchen", "ppm", lambda v: float(v) >= 150.0, lambda b: "HAZARD" if b else "NORMAL", 0.92),
            ("temp_c", "temp_living", "Living Room", "C", lambda v: float(v) >= 52.0, lambda b: "HIGH_TEMP" if b else "NORMAL", 0.90),
        ]
        for key, sid, loc, unit, trig_fn, state_fn, conf in mapping:
            if key not in payload:
                continue
            val = float(payload[key])
            is_trig = trig_fn(val)
            stype = "door_contact" if key == "door" else ("smoke_gas" if key == "smoke_ppm" else ("temperature" if key == "temp_c" else "pir"))
            readings.append(
                SensorReading(
                    timestamp=ts,
                    sensor_id=sid,
                    sensor_type=stype,
                    location=loc,
                    state=state_fn(is_trig),
                    value=round(val, 2),
                    unit=unit,
                    is_triggered=is_trig,
                    confidence=conf if is_trig else 0.95,
                    source=source,
                )
            )
        if readings:
            with self._lock:
                for r in readings:
                    self._latest[r.sensor_id] = r
                    self._history.append(r)
        return readings

    def _on_mqtt_message(self, client: Any, userdata: Any, msg: Any) -> None:
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            if isinstance(payload, dict):
                self.ingest_payload(payload, source="mqtt")
        except Exception as exc:
            logger.debug("Ignored malformed MQTT payload: %s", exc)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self.mode == "serial" and self._serial_conn is not None:
                try:
                    line = self._serial_conn.readline().decode("utf-8", errors="ignore").strip()
                    if line.startswith("{"):
                        self.ingest_payload(json.loads(line), source="serial")
                except Exception as exc:
                    self.last_error = str(exc)
            elif self.mode == "simulated" or self.connection_status == "simulated_fallback":
                readings = self.simulator.step()
                with self._lock:
                    for r in readings:
                        self._latest[r.sensor_id] = r
                        self._history.append(r)
            self._stop_event.wait(self.poll_interval_sec)

    def get_latest_readings(self) -> list[SensorReading]:
        """Return latest sensor state across all tracked sensors."""
        with self._lock:
            return list(self._latest.values())

    def get_history(self, limit: int = 100) -> list[SensorReading]:
        """Return recent chronological sensor readings."""
        with self._lock:
            return list(self._history)[-limit:]

    def get_status(self) -> dict[str, Any]:
        """Return IoT hub status summary."""
        latest = self.get_latest_readings()
        return {
            "mode": self.mode,
            "connection_status": self.connection_status,
            "scenario": self.simulator.scenario,
            "triggered_count": sum(1 for r in latest if r.is_triggered),
            "last_error": self.last_error,
        }
