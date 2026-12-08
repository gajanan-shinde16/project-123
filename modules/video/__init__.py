"""Video acquisition, YOLO11n detection/tracking, and real-time processing pipeline."""

from modules.video.camera import (
    FramePacket,
    ThreadedVideoCapture,
    VideoSourceConfig,
    VideoStreamReader,
)
from modules.video.object_detection import (
    Detection,
    DetectionResult,
    RestrictedZone,
    YoloObjectDetector,
    ZoneIntrusionEvent,
)
from modules.video.video_processor import ProcessedFrameResult, VideoProcessor

__all__ = [
    "Detection",
    "DetectionResult",
    "FramePacket",
    "ProcessedFrameResult",
    "RestrictedZone",
    "ThreadedVideoCapture",
    "VideoProcessor",
    "VideoSourceConfig",
    "VideoStreamReader",
    "YoloObjectDetector",
    "ZoneIntrusionEvent",
]
