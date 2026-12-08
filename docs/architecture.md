# System Architecture Specification

## 1. Design Philosophy & Edge Constraints

This implementation translates the conceptual smart residential security architecture from *"A Comprehensive Survey of Real-Time Surveillance Architectures Using Computer Vision and IoT for Smart Residential Security"* into an executable, laptop-hosted edge AI prototype.

Verified target edge platform:
- **CPU**: 12th Gen Intel Core i3-1215U (8 logical cores)
- **Memory**: 7.70 GB physical RAM
- **Accelerator**: Integrated Intel UHD Graphics (CPU-only PyTorch / ONNX Runtime / OpenVINO execution; automatic CUDA selection if deployed on a CUDA host)
- **Live Peripherals**: Switchable built-in and external USB webcam + microphone

To guarantee high real-time responsiveness and detection reliability on CPU-constrained edge hardware, the design adheres to four core principles:
1. **Asynchronous Decoupled Pipelines**: Video capture, object detection/tracking, temporal analysis, audio inference, and IoT polling run in background worker threads using latest-frame queues so the Streamlit UI never stalls and stale frames do not accumulate latency.
2. **Accelerated Lightweight Models**: `YOLO11n` with configurable ONNX Runtime / OpenVINO export on Intel CPU, ByteTrack persistence filtering to eliminate single-frame false positives, and sliding-window Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`) inference.
3. **Dual-Tier Temporal Analysis**: Fast kinematic/optical-flow anomaly scoring for real-time edge alerts alongside a separate PyTorch CNN + ConvLSTM sequence classifier trained and evaluated on public surveillance anomaly benchmarks.
4. **Graceful Degradation & Grounded Reasoning**: Core surveillance, fusion, alerts, and SQLite logging continue deterministically even if Ollama or optional modalities (audio, IoT) are offline.

## 2. Modular Pipeline Overview

1. **Module 1 (`modules/video/camera.py`, `video_processor.py`)**: OpenCV webcam (switchable index/backend), uploaded video playback, RTSP stream capture, frame-skipping, timestamping, and automatic reconnect.
2. **Module 2 (`modules/video/object_detection.py`)**: Configurable `YOLO11n` inference (PyTorch / ONNX / OpenVINO), ByteTrack ID tracking, track persistence filtering, and polygon restricted-zone intrusion detection.
3. **Module 3 (`modules/temporal/`)**:
   - Heuristic real-time baseline (optical flow energy, track velocity, restricted-zone dwell time)
   - Research architecture (`MobileNetV3-Small` / compact CNN feature extractor + `ConvLSTM` + anomaly classifier)
4. **Module 4 (`modules/audio/`)**: Switchable `sounddevice` microphone capture / file ingestion, 16 kHz sliding log-Mel buffering, pretrained Audio Spectrogram Transformer classification, and calibrated security-category mapping.
5. **Module 5 (`modules/fusion/`)**: Timestamp-window correlation across `(visual, audio, IoT)`, adaptive reliability weighting, missing-modality weight renormalization, and multi-modal confirmation thresholds.
6. **Module 6 (`modules/iot/`)**: Simulated residential sensors (PIR, door/window magnetic contact, smoke/gas, temperature) with an MQTT and Serial interface ready for external Arduino/ESP32 integration.
7. **Module 7 (`modules/llm/`)**: Local Ollama quantized LLM (`qwen2.5:1.5b`) receiving strictly structured evidence JSON, with memory-conscious `keep_alive` management and deterministic fallback templates.
8. **Module 8 & 9 (`modules/alerts/`, `modules/database/`)**: Severity-ranked dashboard alerts (`Low`, `Medium`, `High`, `Critical`), event screenshots, and SQLite persistence (`objects`, `audio_events`, `sensor_events`, `incidents`, `summaries`, `performance_metrics`).
9. **Module 10 (`app.py`, `dashboard/`)**: 6-page Streamlit interface (`Live Monitoring`, `Audio Monitoring`, `IoT Monitoring`, `Incident Analysis`, `Analytics`, `Experimental Evaluation`).
