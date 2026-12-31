"""Local web app.  python src/server.py  ->  http://127.0.0.1:8770   (images never leave this PC)"""
import argparse
import io
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image, ImageOps

from pipeline import RPSPipeline

PAGE = Path(__file__).resolve().parents[1] / "web" / "index.html"
MAX_BODY = 12 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 40_000_000


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        if self.path != "/api/predict" or not 0 < n <= MAX_BODY:
            return self.reply(400, {"error": "bad request"})
        try:
            im = ImageOps.exif_transpose(Image.open(io.BytesIO(self.rfile.read(n)))).convert("RGB")
        except Exception:
            return self.reply(400, {"error": "ไฟล์นี้ไม่ใช่รูปภาพที่เปิดได้"})
        im.thumbnail((960, 960))
        t = time.perf_counter()
        with self.server.lock:
            r = self.server.pipe.predict(im)
        r.update(ms=round((time.perf_counter() - t) * 1000, 1), width=im.width, height=im.height)
        self.reply(200, r)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--open", action="store_true", help="open the page in the browser")
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.pipe, srv.lock = RPSPipeline(), threading.Lock()
    print(f"open http://127.0.0.1:{a.port}   (Ctrl+C to stop)", flush=True)
    if a.open:
        webbrowser.open(f"http://127.0.0.1:{a.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
