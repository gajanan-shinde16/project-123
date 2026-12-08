# AI-Powered Intelligent Multimodal Surveillance System

Research implementation of *"A Comprehensive Survey of Real-Time Surveillance Architectures Using Computer Vision and IoT for Smart Residential Security"*, engineered for **fast, accurate CPU-first edge inference** on a standard laptop.

## Architecture Highlights

- **Selectable Live Inputs**: Switch between built-in and external USB webcams and microphones, video files, or RTSP streams.
- **Fast Vision Pipeline**: `YOLO11n` with automatic ONNX Runtime CPU acceleration + ByteTrack object tracking, smooth `frame_skip` detection carry-forward, bbox-overlap restricted-zone rules (`overlap` or `footpoint`), and live `yolo11n`/`yolo11s` + `320`/`416`/`640` + interactive zone boundary controls.
- **Pose + Dual-Tier Temporal Analysis**: Fast optical-flow/kinematic baseline (with `4.0 s` live calibration warmup), strided `YOLO11n-pose` (`imgsz=320`, PyTorch backend to avoid dual-ORT thread contention) for fall collapse and rapid wrist-surge detection, plus optional UCSD Ped2 CNN-ConvLSTM (`convlstm_live_enabled: false` by default).
- **Audio Event Detection**: Pretrained Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`, Dynamic INT8) with `<1 ms` RMS + burst/crest/high-band acoustic pre-filter and auto-selected subprocess worker isolation (`>=10 GB` RAM hosts) or low-footprint threaded mode.
- **IoT & Adaptive Multimodal Fusion**: Simulated + Arduino/ESP32-ready (MQTT / Serial) IoT integration combined via adaptive reliability-weighted timestamp fusion.
- **Grounded Local LLM + Dashboard**: Local Ollama contextual reasoning (with deterministic fallback), SQLite incident logging, and a 6-page Streamlit dashboard.

## Setup & Verification

```powershell
# 1. Clone and enter project
git clone https://github.com/gajanan-shinde16/project-123.git
cd project-123

# 2. Create and activate virtual environment (Python 3.13)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Recommended on CPU-only laptops) Export YOLO11n ONNX for fastest CPU FPS
python experiments\benchmark_yolo_runtime.py

# 5. Launch 6-page interactive Streamlit dashboard
streamlit run app.py
```

### Verification & Experiment Commands

```powershell
# Verify hardware, cameras, and microphones
python experiments\verify_environment.py

# Smoke-test live webcam + ByteTrack + zone rules
python experiments\verify_video_pipeline.py --source webcam --duration-sec 4.0

# Train CNN-ConvLSTM on UCSD Ped2 (Train only) & evaluate on unseen Test
python experiments\temporal_eval.py

# Verify live microphone capture + AST inference & evaluate on ESC-50
python experiments\verify_audio_pipeline.py --mode mic --duration-sec 4.0
python experiments\audio_eval.py

# Evaluate unimodal baselines vs adaptive multimodal fusion
python experiments\fusion_eval.py

# Test local Ollama reasoner & grounded deterministic fallback
python experiments\verify_llm_reasoner.py

# Run COCO128 object detection eval & full edge system benchmark
python experiments\object_detection_eval.py
python experiments\benchmark.py

# Run full unit & end-to-end failure-mode test suite
pytest tests\ -v
```

## Development Progress

- [x] **Phase 1**: Environment setup, `.venv`, dependency & hardware verification (`Python 3.13.7`, `12th Gen Intel Core i3-1215U`, `7.70 GB RAM`, CPU + ONNX Runtime + OpenVINO, `Camera 0 (640x480)`, audio inputs verified, `6/6` tests passing)
- [x] **Phase 2**: Video acquisition, YOLO11n detection, tracking & restricted zones (`ONNX Runtime` fastest on `i3-1215U` at `20.58 ms` / `46.58 FPS` vs PyTorch `29.94 FPS` and OpenVINO `22.09 FPS`; switchable camera/video/RTSP, ByteTrack persistence filter, polygon zone intrusion)
- [x] **Phase 3**: Temporal feature extraction, baseline & CNN-ConvLSTM anomaly detection (unseen `UCSD Ped2` `2,010` test frames: Optical-Flow Baseline `AUC=0.8018 / F1=0.6208 / 9.46ms`, CNN-ConvLSTM `AUC=0.8188 / F1=0.8829 / 9.18ms`, Hybrid `AUC=0.8450 / F1=0.8786`)
- [x] **Phase 4**: Microphone/file audio capture & AST environmental sound detection (`MIT/ast-finetuned-audioset-10-10-0.4593`, switchable inbuilt/USB/BT mic, Dynamic INT8 verified on `160` ESC-50 clips: `90.0%` acc, `0.9111` Macro-F1, `100%` alert precision, `1,922.8 ms` avg vs `3,296.4 ms` FP32)
- [x] **Phase 5**: IoT sensor integration (simulated + MQTT/Serial ready) & adaptive multimodal fusion (`120` synchronized episodes: Adaptive Fusion `F1=1.0000 / FPR=0.0000` vs Video-Only `F1=0.7500`, Audio-Only `F1=0.6486`, IoT-Only `F1=0.7500`, `FPR=0.2500` each)
- [x] **Phase 6**: Local Ollama contextual reasoning & deterministic fallback (`modules/llm/incident_reasoner.py`, `27/27` tests passing; strict evidence-grounded prompt, `0.15 ms` deterministic fallback verified when Ollama is offline, live Ollama memory/latency profiling ready)
- [x] **Phase 7**: SQLite database, dashboard alerts & 6-page Streamlit UI (`modules/database/`, `modules/alerts/`, `modules/analytics/`, `modules/engine.py`, `app.py`, `dashboard/`, `31/31` tests + all 6 Streamlit pages verified via `AppTest`)
- [x] **Phase 8**: Experimental evaluation, ablation benchmarks & graphs (`COCO128` ONNX `mAP50=0.5926` at `32.09 FPS` vs PyTorch-640 `mAP50=0.6777` at `9.93 FPS`; full edge pipeline peak RSS `1,107.4 MB`, report at `results/reports/evaluation_report.md`)
- [x] **Phase 9**: End-to-end validation, failure-mode testing & final IEEE documentation (`docs/architecture.md`, `docs/implementation.md`, `docs/experimental_setup.md`, `33/33` tests + all 6 Streamlit pages verified)
- [x] **Phase 10 (Live Speed, Zone & Pose Upgrade)**: Added bbox-overlap restricted-zone detection + interactive UI bounds/variant/resolution controls, `<1 ms` acoustic transient pre-filter + RAM-aware AST worker process isolation, `4.0 s` live baseline calibration warmup, and strided `YOLO11n-pose` fall/wrist-surge detection (`37/37` tests passing; verified live on `i3-1215U` at `21.1 FPS / 22.4 ms` video+pose and `11.2–21.0 FPS / 25.8–27.0 ms` multimodal vs prior `14.1 FPS / 34.7 ms` and `8.9 FPS / 75.7 ms`)
