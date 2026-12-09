import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from edge.plate_detector import PlateDetection
from edge.plate_registry import PlateRegistry

_latest_jpeg: bytes | None = None
_frame_condition = threading.Condition()


class _StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                b'<html><body style="margin:0;background:#111;display:flex;justify-content:center;">'
                b'<img src="/stream" style="max-width:100vw;max-height:100vh;" />'
                b"</body></html>"
            )
            return

        if self.path != "/stream":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        try:
            while True:
                with _frame_condition:
                    _frame_condition.wait(timeout=1.0)
                    frame_bytes = _latest_jpeg

                if frame_bytes is None:
                    continue

                self.wfile.write(
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    + f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode()
                    + frame_bytes
                    + b"\r\n"
                )
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format: str, *args: object) -> None:
        pass


def start_server(host: str = "0.0.0.0", port: int = 8080) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), _StreamHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _annotate_frame(
        frame: np.ndarray,
        detections: list[PlateDetection],
        registry: PlateRegistry,
) -> np.ndarray:
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        track = (
            registry._active_tracks.get(det.track_id)
            if det.track_id is not None
            else None
        )
        is_promoted = track.promoted if track is not None else False
        hits = track.hits if track is not None else 0

        # Green once promoted, yellow while still stabilizing
        color = (0, 255, 0) if is_promoted else (0, 215, 255)
        status = "PROMOTED" if is_promoted else "tracking"
        label = f"id:{det.track_id} {det.confidence:.2f} hits:{hits} [{status}]"

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    return annotated


def push_debug_frame(
        frame: np.ndarray,
        detections: list[PlateDetection],
        registry: PlateRegistry,
        jpeg_quality: int = 75,
) -> None:
    global _latest_jpeg

    annotated = _annotate_frame(frame, detections, registry)
    ok, encoded = cv2.imencode(
        ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    )
    if not ok:
        return

    with _frame_condition:
        _latest_jpeg = encoded.tobytes()
        _frame_condition.notify_all()
