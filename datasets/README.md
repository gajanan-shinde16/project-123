# Datasets Directory

Raw datasets downloaded for reproducible evaluation are excluded from Git via `.gitignore` (`datasets/raw/`, `datasets/downloads/`), while lightweight curated samples and manifest scripts live under `datasets/sample/`.

Planned evaluation datasets:
- **Object Detection (Module 2)**: COCO val2017 surveillance subset (person, bicycle, car, motorcycle, bus, truck, backpack, suitcase)
- **Audio Classification (Module 4)**: ESC-50 environmental sound benchmark (and custom mapped AudioSet evaluation)
- **Temporal Anomaly (Module 3)**: UCSD Pedestrian / Avenue subset (plus labeled synthetic/controlled motion scenarios)
