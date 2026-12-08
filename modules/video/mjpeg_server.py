"""Lightweight local MJPEG HTTP streamer so live video renders smoothly without Streamlit reruns."""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

import cv2
import numpy as np

from modules.common.logger import get_logger

logger = get_logger("video.mjpeg_server")


class MJPEGStreamServer:
    """Serves latest annotated frames as multipart/x-mixed-replace MJPEG over localhost."""

    def __init__(self, frame_provider: Callable[[], np.ndarray | None], max_fps: float = 20.0) -> None:
        self._frame_provider = frame_provider
        self._frame_interval = 1.0 / max(1.0, float(max_fps))
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    def start(self) -> int:
        """Start daemon MJPEG server on an available localhost port and return port."""
        if self._server is not None and self.port is not None:
            return self.port

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                if not self.path.startswith("/stream"):
                    self.send_response(404)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()

                last_sent = 0.0
                try:
                    while parent._server is not None:
                        now = time.perf_counter()
                        wait = parent._frame_interval - (now - last_sent)
                        if wait > 0:
                            time.sleep(wait)

                        frame = parent._frame_provider()
                        if frame is None:
                            time.sleep(0.05)
                            continue

                        ok, buf = cv2.imencode(
                            ".jpg",
                            frame,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 80],
                        )
                        if not ok:
                            continue

                        jpg_bytes = buf.tobytes()
                        last_sent = time.perf_counter()
                        self.wfile.write(b"--FRAME\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg_bytes)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass

        ThreadingHTTPServer.allow_reuse_address = True
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="MJPEGStreamServer", daemon=True)
        self._thread.start()
        logger.info("Started local MJPEG preview stream at http://127.0.0.1:%d/stream.mjpg", self.port)
        return self.port

    def stop(self) -> None:
        """Shut down the MJPEG HTTP server cleanly."""
        if self._server is not None:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        self._thread = None
        self.port = None
