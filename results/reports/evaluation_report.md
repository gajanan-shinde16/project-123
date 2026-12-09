# Experimental Evaluation Report

Generated: 2026-12-09 16:22:51

## phase2_yolo_runtime_benchmark.csv

| runtime | imgsz | frames | avg_inference_ms | p95_inference_ms | effective_fps | avg_detections | peak_rss_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pytorch | 416 | 25 | 31.83 | 34.59 | 31.21 | 1.0 | 499.7 |
| onnx | 416 | 25 | 20.75 | 21.81 | 47.41 | 1.0 | 559.41 |
| openvino | 416 | 25 | 26.48 | 28.37 | 37.44 | 1.0 | 621.7 |
| onnx | 320 | 25 | 13.99 | 14.96 | 69.83 | 1.0 | 524.71 |

## phase3_temporal_eval.csv

| method | frames | threshold | roc_auc | accuracy | precision | recall | f1_score | tn | fp | fn | tp | avg_latency_ms | p95_latency_ms | peak_rss_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OpticalFlow_Baseline | 2010 | 0.042 | 0.8018 | 0.5363 | 0.942 | 0.463 | 0.6208 | 315 | 47 | 885 | 763 | 9.46 | 12.04 | 634.54 |
| CNN_ConvLSTM | 2010 | 0.238 | 0.8188 | 0.7965 | 0.8358 | 0.9357 | 0.8829 | 59 | 303 | 106 | 1542 | 9.18 | 20.78 | 634.54 |
| Hybrid_Temporal | 2010 | 0.15 | 0.845 | 0.8065 | 0.9048 | 0.8538 | 0.8786 | 214 | 148 | 241 | 1407 | 18.64 | 31.63 | 634.54 |

## phase4_audio_eval.csv

| runtime | clips_evaluated | multiclass_accuracy | multiclass_macro_precision | multiclass_macro_recall | multiclass_macro_f1 | binary_alert_accuracy | binary_alert_precision | binary_alert_recall | binary_alert_f1 | avg_latency_ms | p95_latency_ms | peak_rss_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pytorch_cpu | 24 | 0.9167 | 0.9643 | 0.9167 | 0.9308 | 0.9167 | 1.0 | 0.8333 | 0.9091 | 3296.39 | 3388.75 | 767.17 |
| pytorch_int8 | 24 | 0.9167 | 0.9643 | 0.9167 | 0.9308 | 0.9167 | 1.0 | 0.8333 | 0.9091 | 1991.15 | 2128.9 | 965.19 |
| pytorch_int8 | 160 | 0.9 | 0.9583 | 0.8875 | 0.9111 | 0.9 | 1.0 | 0.8 | 0.8889 | 1922.82 | 2126.28 | 1176.41 |

## phase5_fusion_eval.csv

| detector | episodes | accuracy | precision | recall | f1_score | false_positive_rate | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Video_Only | 120 | 0.75 | 0.75 | 0.75 | 0.75 | 0.25 | 45 | 15 | 15 | 45 |
| Audio_Only | 120 | 0.675 | 0.7059 | 0.6 | 0.6486 | 0.25 | 45 | 15 | 24 | 36 |
| IoT_Sensor_Only | 120 | 0.75 | 0.75 | 0.75 | 0.75 | 0.25 | 45 | 15 | 15 | 45 |
| Multimodal_No_IoT | 120 | 0.9583 | 1.0 | 0.9167 | 0.9565 | 0.0 | 60 | 0 | 5 | 55 |
| Multimodal_Adaptive_Fusion | 120 | 1.0 | 1.0 | 1.0 | 1.0 | 0.0 | 60 | 0 | 0 | 60 |

## phase8_coco_eval.csv

| runtime | imgsz | dataset | precision | recall | f1_score | mAP50 | mAP50_95 | inference_ms | total_pipeline_ms | fps | peak_rss_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| onnx | 320 | coco128 | 0.5588 | 0.4811 | 0.517 | 0.5329 | 0.3887 | 11.1 | 12.96 | 90.11 | 376.23 |
| pytorch | 416 | coco128 | 0.6326 | 0.559 | 0.5935 | 0.5943 | 0.4438 | 52.96 | 55.09 | 18.88 | 493.79 |
| onnx | 416 | coco128 | 0.7595 | 0.4775 | 0.5863 | 0.5926 | 0.4414 | 28.41 | 32.04 | 35.2 | 497.96 |
| pytorch | 640 | coco128 | 0.6677 | 0.5982 | 0.6311 | 0.6777 | 0.5108 | 95.08 | 98.87 | 10.52 | 565.8 |

## phase8_edge_benchmark.csv

| component | avg_ms | p95_ms | effective_fps |
| --- | --- | --- | --- |
| YOLO11n_ONNX_320 | 13.63 | 14.94 | 73.34 |
| YOLO11n_ONNX_416 | 31.72 | 36.35 | 31.53 |
| Temporal_OpticalFlow_Baseline | 5.3 | 7.41 | 188.81 |
| YOLO11n_Pose_Stride4_Amortized | 15.72 | 58.7 | 63.62 |
| YOLO11n_Pose_ActiveCall | 55.89 | 59.6 | 17.89 |
| CNN_ConvLSTM_Temporal | 10.08 | 25.13 | 99.24 |
| Acoustic_Prefilter_Gate | 1.85 | 2.9 | 541.58 |
| AST_INT8_Audio_Window | 1393.02 | 1436.48 | 0.72 |
| EndToEnd_Live_320_Pose_Fusion | 26.59 | 56.12 | 37.61 |
| EndToEnd_Live_416_Pose_Fusion | 53.48 | 98.94 | 18.7 |
