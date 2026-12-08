# Experimental Setup & Measured Results

## 1. Edge Hardware & Software Configuration

Verified from `results/metrics/phase1_environment_report.json` and `requirements.txt`:

| Parameter | Verified Value |
| :--- | :--- |
| Operating System | Windows 11 (`10.0.26340`, 64-bit AMD64) |
| Processor | 12th Gen Intel Core i3-1215U (6 physical / 8 logical cores) |
| Memory (RAM) | 7.70 GB total physical RAM |
| GPU / Accelerator | Integrated Intel UHD Graphics (CPU-only; CUDA unavailable) |
| Python Environment | Python 3.13.7 (`.venv`) |
| Key Libraries | `torch==2.15.0+cpu`, `ultralytics==8.4.225`, `onnxruntime==1.32.0`, `openvino==2026.5.0`, `transformers==5.25.0`, `opencv-python==5.1.0`, `streamlit==1.68.0`, `sqlite3==3.50.4` |

## 2. Dataset Provenance & Zero-Leakage Protocol

1. **Object Detection (`COCO128`)**: 128 real COCO images (`929` labeled instances) evaluated directly via Ultralytics `val()` without fine-tuning (`experiments/object_detection_eval.py`).
2. **Temporal Anomaly Detection (`UCSD Ped2`)**: `16` normal training sequences (`ped2/training/frames`) used exclusively for training (`Train01..13`) and validation threshold calibration (`Train14..16`) via self-supervised temporal perturbations (`fast_stride`, `jump_reversal`, `fast_patch_mover`). All `12` test sequences (`2,010` frames, `ped2.mat` labels) remained strictly unseen until final evaluation (`experiments/temporal_eval.py`).
3. **Audio Classification (`ESC-50`)**: `160` balanced 5-second clips (`20` each from `glass_breaking`, `siren`, `clock_alarm`, `car_horn`; `10` each across `8` normal environmental classes) evaluated zero-shot with pretrained AudioSet AST (`experiments/audio_eval.py`). **Limitation**: `ESC-50` lacks dedicated `screaming`, `shouting`, and `gunshot` classes; those categories are supported by the pretrained AudioSet head (`527` classes) and excluded from `ESC-50` scoring rather than fabricated.
4. **Multimodal Fusion Ablation**: `120` synchronized episodes (`60` genuine multi-category security incidents, `60` normal/single-modality nuisance disturbances) combining real `YOLO11n ONNX`, `CNN-ConvLSTM`, and `AST INT8` predictions with simulated IoT sensor events (`experiments/fusion_eval.py`).

## 3. Summary of Measured Prototype Results

### A. Object Detection (`COCO128`, CPU)
- `YOLO11n PyTorch (416×416)`: `Precision=0.6326`, `Recall=0.5590`, `F1=0.5935`, `mAP50=0.5943`, `mAP50-95=0.4438`, `58.86 ms` (`16.99 FPS`)
- `YOLO11n ONNX (416×416)`: `Precision=0.7595`, `Recall=0.4775`, `F1=0.5863`, `mAP50=0.5926`, `mAP50-95=0.4414`, **`31.16 ms` (`32.09 FPS`)** (plus `20.58 ms` / `46.58 FPS` in standalone `25`-frame streaming runtime benchmark)
- `YOLO11n PyTorch (640×640)`: `Precision=0.6677`, `Recall=0.5982`, `F1=0.6311`, `mAP50=0.6777`, `mAP50-95=0.5108`, `100.66 ms` (`9.93 FPS`)

### B. Temporal Anomaly Detection (`UCSD Ped2`, `2,010` Unseen Test Frames)
- `OpticalFlow_Baseline`: `ROC-AUC=0.8018`, `Accuracy=0.5363`, `Precision=0.9420`, `Recall=0.4630`, `F1=0.6208`, `9.46 ms/frame`
- `CNN_ConvLSTM` (with motion-difference channel): `ROC-AUC=0.8188`, `Accuracy=0.7965`, `Precision=0.8358`, `Recall=0.9357`, `F1=0.8829`, `9.18 ms/frame`
- `Hybrid_Temporal`: **`ROC-AUC=0.8450`**, **`Accuracy=0.8065`**, **`Precision=0.9048`**, `Recall=0.8538`, `F1=0.8786`, `18.64 ms/frame`

### C. Audio Event Classification (`ESC-50`, Pretrained AST)
- Slice comparison (`n=24`): `pytorch_cpu` `3,296.39 ms` (`Macro-F1=0.9308`) vs. `pytorch_int8` **`1,991.15 ms`** (`Macro-F1=0.9308` — ~40% speedup with zero F1 loss).
- Full subset (`n=160`, `pytorch_int8`): `Accuracy=0.9000`, `Macro-Precision=0.9583`, `Macro-Recall=0.8875`, **`Macro-F1=0.9111`**, `Binary Alert Precision=1.0000` (`0` false positives across `80` normal clips), `1,922.82 ms` avg latency.

### D. Unimodal vs. Adaptive Multimodal Fusion (`n=120` Episodes, Hybrid Real+Simulated)
- `Video_Only`: `F1=0.7500`, `FPR=0.2500`
- `Audio_Only`: `F1=0.6486`, `FPR=0.2500`
- `IoT_Sensor_Only` *(simulated)*: `F1=0.7500`, `FPR=0.2500`
- `Multimodal_No_IoT` *(missing-modality degraded)*: `F1=0.9565`, `FPR=0.0000`
- `Multimodal_Adaptive_Fusion`: **`F1=1.0000`**, **`FPR=0.0000`**

### E. End-to-End Edge Benchmark (`experiments/benchmark.py`)
- Artifact footprints: `yolo11n.pt` (`5.35 MB`), `yolo11n.onnx` (`10.15 MB`), `convlstm_anomaly.pt` (`0.76 MB`), `AST cache` (`330.38 MB`).
- Peak combined RSS memory during multimodal execution: `1,107.4 MB`, Avg CPU: `80.7%`.

## 4. Honest Separation & Known Limitations

1. **Literature vs. Implementation vs. Simulation**: Vision (`YOLO11n`, `UCSD Ped2` `CNN-ConvLSTM`) and Audio (`ESC-50` `AST INT8`) metrics were measured on actual public datasets; IoT readings and multimodal fusion episode combinations used simulated residential sensors (`source="simulated"`), as physical ESP32/Arduino hardware integration is deferred to the final deployment step.
2. **Ollama Status**: Local Ollama was not installed on the test laptop during evaluation; live LLM response latency and runner memory were tested with mocked HTTP responses (`tests/test_llm.py`), while live pipeline execution used the `0.15 ms` deterministic evidence-grounded fallback.
3. **CPU-Only Audio Latency**: `AST INT8` requires ~`1.9–2.5 s` per window on an i3-1215U CPU, requiring `hop_seconds >= 2.5 s` and RMS silence gating so video FPS remains responsive.
