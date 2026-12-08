# Experimental Evaluation Report

Generated: 2026-12-08 17:30:18

## phase2_yolo_runtime_benchmark.csv

| runtime | imgsz | frames | avg_inference_ms | p95_inference_ms | effective_fps | avg_detections | peak_rss_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pytorch | 416 | 25 | 32.87 | 55.26 | 29.94 | 0.0 | 604.54 |
| onnx | 416 | 25 | 20.58 | 21.83 | 46.58 | 0.0 | 646.02 |
| openvino | 416 | 25 | 44.71 | 83.67 | 22.09 | 0.0 | 706.41 |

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
| pytorch | 416 | coco128 | 0.6326 | 0.559 | 0.5935 | 0.5943 | 0.4438 | 58.86 | 61.4 | 16.99 | 466.15 |
| onnx | 416 | coco128 | 0.7595 | 0.4775 | 0.5863 | 0.5926 | 0.4414 | 31.16 | 37.54 | 32.09 | 489.95 |
| pytorch | 640 | coco128 | 0.6677 | 0.5982 | 0.6311 | 0.6777 | 0.5108 | 100.66 | 104.74 | 9.93 | 564.18 |

## phase8_edge_benchmark.csv

| component | avg_ms | p95_ms | effective_fps |
| --- | --- | --- | --- |
| YOLO11n_ONNX_Vision | 52.64 | 58.81 | 19.0 |
| Temporal_Baseline_ConvLSTM | 23.17 | 55.89 | 43.17 |
| AST_INT8_Audio_Window | 2466.32 | 2685.77 | 0.41 |
| EndToEnd_Video_Temporal_Fusion_PerFrame | 155.25 | 154.46 | 6.44 |
