"""Phase 2 end-to-end smoke test for live webcam / synthetic surveillance video + ByteTrack + zones."""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common import get_logger, load_config, setup_logging  # noqa: E402
from modules.video import VideoProcessor, VideoSourceConfig  # noqa: E402


def _create_synthetic_video(path: Path, frames: int = 30) -> Path:
    """Create a short local MP4 clip for deterministic offline pipeline verification."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (640, 480))
    for idx in range(frames):
        frame = np.full((480, 640, 3), 35, dtype=np.uint8)
        cx = 100 + idx * 14
        cv2.rectangle(frame, (cx - 30, 140), (cx + 30, 340), (200, 200, 220), -1)
        cv2.circle(frame, (cx, 120), 22, (200, 200, 220), -1)
        writer.write(frame)
    writer.release()
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 2 VideoProcessor pipeline.")
    parser.add_argument("--source", choices=["webcam", "synthetic"], default="webcam")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--duration-sec", type=float, default=3.5)
    args = parser.parse_args()

    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("verify_video_pipeline")

    processor = VideoProcessor.from_app_config(config)
    temp_dir = None

    try:
        if args.source == "synthetic":
            temp_dir = tempfile.TemporaryDirectory()
            clip_path = _create_synthetic_video(Path(temp_dir.name) / "synthetic_test.mp4")
            processor.switch_source(
                VideoSourceConfig(
                    source_type="video_file",
                    video_file_path=str(clip_path),
                    frame_width=640,
                    frame_height=480,
                    target_fps=15,
                    loop_video=True,
                )
            )
        else:
            processor.switch_source(
                VideoSourceConfig(
                    source_type="webcam",
                    camera_index=args.camera_index,
                    camera_backend=config.settings["video"].get("camera_backend", "auto"),
                    frame_width=640,
                    frame_height=480,
                    target_fps=15,
                )
            )

        processor.start()
        deadline = time.time() + args.duration_sec
        seen_frames = 0
        last_id = -1
        total_detections = 0
        total_zone_events = 0

        while time.time() < deadline:
            latest = processor.get_latest()
            if latest is not None and latest.frame_id != last_id:
                last_id = latest.frame_id
                seen_frames += 1
                total_detections += len(latest.detection_result.detections)
                total_zone_events += len(latest.detection_result.zone_events)
            time.sleep(0.03)

        status = processor.get_status()
        logger.info("Phase 2 smoke summary: frames=%d status=%s", seen_frames, status)
        print("\n=== Phase 2 Video Pipeline Smoke Result ===")
        print(f"Source: {args.source} | Processed frames: {seen_frames}")
        print(f"Status: {status}")
        print(f"Detections observed: {total_detections} | Zone events: {total_zone_events}")
        return 0 if seen_frames > 0 else 1
    finally:
        processor.stop()
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
