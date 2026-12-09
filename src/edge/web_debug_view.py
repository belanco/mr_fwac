import html
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shared.config import Config

import cv2
import numpy as np

from edge.plate_detector import PlateDetection
from edge.plate_registry import PlateRegistry

config = Config()

# Update this if plates.db lives elsewhere (e.g., Path("data/plates.db"))
DB_PATH = config.database.path

_latest_jpeg: bytes | None = None
_frame_condition = threading.Condition()


def _read_db_html() -> str:
    if not DB_PATH.exists():
        return f"<p>Waiting for {html.escape(str(DB_PATH))} to be created...</p>"

    try:
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=1.0) as conn:
            tables = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            if not tables:
                return "<p>Database is empty (no tables yet).</p>"

            parts = []
            for table in tables:
                cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid DESC LIMIT 50')
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()

                headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in cols)
                body_rows = []
                for row in rows:
                    cells = "".join(
                        f"<td>{html.escape(str(v))[:80]}</td>" for v in row
                    )
                    body_rows.append(f"<tr>{cells}</tr>")

                parts.append(
                    f"<h3>{html.escape(table)} ({len(rows)} latest)</h3>"
                    f"<table><thead><tr>{headers}</tr></thead>"
                    f"<tbody>{''.join(body_rows) or '<tr><td colspan=\"99\">No rows</td></tr>'}</tbody></table>"
                )
            return "".join(parts)
    except sqlite3.Error as exc:
        return f"<p style='color:#f66'>DB read error: {html.escape(str(exc))}</p>"


_INDEX_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Debug View + Plates DB</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: monospace; display: flex; height: 100vh; }
    .left { flex: 1; display: flex; align-items: center; justify-content: center; background: #000; }
    .left img { max-width: 100%; max-height: 100vh; }
    .right { flex: 1; padding: 16px; overflow-y: auto; border-left: 1px solid #333; }
    table { border-collapse: collapse; width: 100%; margin-bottom: 20px; font-size: 12px; }
    th, td { border: 1px solid #444; padding: 6px 8px; text-align: left; }
    th { background: #222; position: sticky; top: 0; }
    tr:nth-child(even) { background: #181818; }
  </style>
</head>
<body>
  <div class="left"><img src="/stream" /></div>
  <div class="right">
    <h2 style="margin-top:0">plates.db (auto-refresh 2s)</h2>
    <div id="db">Loading...</div>
  </div>
  <script>
    async function refreshDB() {
      try {
        const res = await fetch('/plates');
        document.getElementById('db').innerHTML = await res.text();
      } catch (e) {}
    }
    refreshDB();
    setInterval(refreshDB, 2000);
  </script>
</body>
</html>"""


class _StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_INDEX_HTML.encode("utf-8"))
            return

        if self.path == "/plates":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(_read_db_html().encode("utf-8"))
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
