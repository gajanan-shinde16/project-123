# Implementation Documentation

## 1. End-to-End Execution Pipeline

1. **Video Thread (`modules/video/camera.py`, `video_processor.py`)**:
   - `ThreadedVideoCapture` maintains a single-slot latest-frame buffer (`FramePacket`) for switchable inbuilt/USB webcams, local video files, or RTSP CCTV streams, eliminating queue backlog on CPU hardware.
   - `YoloObjectDetector` loads `YOLO11n` via ONNX Runtime (`yolo11n.onnx`, single-session warmup), executes `ByteTrack` tracking with `min_track_frames = 2`, projects bounding-box footpoints against normalized restricted-zone polygons, and outputs `ZoneIntrusionEvent` records.
2. **Temporal Analysis (`modules/temporal/`)**:
   - **Tier 1 (`TemporalMotionFeatures`)**: Extracts `160×120` Farneback optical flow energy, sudden motion z-score, height-normalized track speed (`body-heights/s`), and restricted-zone dwell times (`prolonged_running`, `sudden_movement`, `unusual_zone_movement`).
   - **Tier 2 (`CNNConvLSTMAnomalyNet`)**: Computes an amplified temporal frame-difference channel (`|I_t - I_{t-1}|`) alongside RGB inside a 4-channel `SpatialCNNEncoder -> ConvLSTM -> Classifier` trained on `UCSD Ped2` (`models/convlstm_anomaly.pt`).
3. **Audio Event Detection (`modules/audio/`)**:
   - `AudioCapture` maintains a rolling mono buffer with native sample-rate fallback and polyphase resampling to `16 kHz` across switchable inbuilt, external USB, or Bluetooth microphones.
   - `ASTAudioClassifier` runs dynamic INT8 quantized `MIT/ast-finetuned-audioset-10-10-0.4593` (`2.5 s` hop, RMS energy silence gate `0.005`) and maps AudioSet multi-label sigmoid probabilities to residential categories (`screaming`, `shouting`, `glass_breaking`, `siren`, `alarm`, `gunshot`, `normal_environment`).
4. **IoT Integration (`modules/iot/`)**:
   - `IoTSensorSimulator` models PIR motion, magnetic door contact, smoke/gas (`ppm`), and temperature (`°C`) across normal and hazard presets.
   - `IoTMQTTSerialHub` supports switching seamlessly to MQTT (`paho-mqtt`) or USB Serial (`pyserial`) JSON telemetry when physical **ESP32** or **Arduino** hardware is attached at the final deployment stage.
5. **Adaptive Multimodal Fusion (`modules/fusion/`)**:
   - `EventCorrelator` aligns visual, audio, and IoT observations within a `5.0 s` sliding window.
   - `AdaptiveMultimodalFusion` applies reliability-weighted fusion across active modalities, automatically renormalizes weights when any modality is offline, suppresses moderate single-modality noise (`0.56×` scaling, `single_modality_cap = 0.72`), and boosts multi-modal corroborations into `Low`/`Medium`/`High`/`Critical` incidents.
6. **Grounded Contextual Reasoning (`modules/llm/incident_reasoner.py`)**:
   - Sends only structured evidence JSON to local **Ollama** (`qwen2.5:1.5b`, `keep_alive=60s`), enforcing strict grounding with zero fabricated facts.
   - Automatically falls back to deterministic evidence-grounded templates whenever Ollama is unavailable (`0.15 ms`).
7. **Alerts, SQLite & Dashboard (`modules/alerts/`, `modules/database/`, `modules/engine.py`, `dashboard/`, `app.py`)**:
   - `AlertManager` enforces per-category cooldowns (`10 s`) and saves annotated event screenshots (`results/screenshots/`).
   - `SurveillanceDB` logs detections, audio events, sensor events, fused incidents, summaries, and edge telemetry in SQLite (`WAL` mode).
   - `app.py` launches the 6-page Streamlit dashboard (`Live Monitoring`, `Audio Monitoring`, `IoT Monitoring`, `Incident Analysis`, `Analytics`, `Experimental Evaluation`).

## 2. Optional Local Ollama Setup (Module 7)

The system runs cleanly without Ollama using deterministic fallback. To enable live local LLM reasoning on this 7.70 GB RAM laptop:

```powershell
# Install Ollama (Windows)
winget install Ollama.Ollama

# Pull compact 1.5B quantized model (~1.0 GB RAM footprint)
ollama pull qwen2.5:1.5b
```

## 3. Connecting Physical Arduino / ESP32 Sensors (Final Hardware Step)

1. Flash your Arduino/ESP32 to emit newline-delimited JSON at `115200` baud (or publish the same JSON to MQTT topic `surveillance/home/sensors/telemetry`):

```json
{"pir": 1, "door": 1, "smoke_ppm": 28.4, "temp_c": 26.1}
```

2. Update `config/settings.yaml`:
   - For USB Serial: set `iot.mode: "serial"` and `iot.serial_port: "COM3"` (match your Windows COM port).
   - For Wi-Fi MQTT: set `iot.mode: "mqtt"` and configure `MQTT_BROKER_HOST` in `.env`.
