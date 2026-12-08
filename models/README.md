# Models Directory

Downloaded pretrained weights and local ONNX/OpenVINO exports are stored here and excluded from Git via `.gitignore`:

- `yolo11n.pt` / `yolo11n.onnx` / `yolo11n_openvino_model/` — Object detection & tracking (Module 2)
- `convlstm_anomaly.pt` — Temporal CNN-ConvLSTM anomaly model weights (Module 3)
- `hf_cache/` — Pretrained Hugging Face Audio Spectrogram Transformer (`MIT/ast-finetuned-audioset-10-10-0.4593`) cache (Module 4)
- `torch_cache/` — PyTorch hub cache
