#!/usr/bin/env python3
"""Tiny local web server: static Three.js page + one inference endpoint.

It runs the same YOLO11n model and the same 25%-of-image + centre rule as the
command-line prototype.  No web framework is required.

Start it with:
    python3 server.py
Then open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

SIM_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SIM_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_DIR / ".ultralytics"))

from PIL import Image  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from obstacle_logic import analyze_detections  # noqa: E402

MAX_BODY_BYTES = 8 * 1024 * 1024
STATE: dict = {}


def send_json(handler: SimpleHTTPRequestHandler, payload: dict, status: int = 200) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(data)


class Handler(SimpleHTTPRequestHandler):
    """Serve the page and expose GET /api/health and POST /api/infer."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "text/javascript",
        ".mjs": "text/javascript",
    }

    def end_headers(self) -> None:
        # Local dev server: never let the browser reuse a stale page, JS, CSS
        # or JSON after the files or API change.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/health":
            send_json(
                self,
                {
                    "status": "ok",
                    "model": STATE.get("model_name", "yolo11n.pt"),
                    "device": STATE.get("device", "cpu"),
                    "confidence_threshold": STATE.get("conf", 0.35),
                    "min_obstacle_area_ratio": STATE.get("min_area", 0.25),
                },
            )
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/infer":
            send_json(self, {"error": "not found"}, 404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                send_json(self, {"error": "image too large or missing"}, 413)
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            data_url = payload["image"]
            if data_url.startswith("data:"):
                _, data_url = data_url.split(",", 1)
            image = Image.open(io.BytesIO(base64.b64decode(data_url))).convert("RGB")
            width, height = image.size

            started = time.perf_counter()
            with STATE["lock"]:
                result = STATE["model"].predict(
                    image,
                    conf=STATE["conf"],
                    imgsz=640,
                    device=STATE["device"],
                    verbose=False,
                )[0]
            elapsed_ms = (time.perf_counter() - started) * 1000.0

            detections = [
                {
                    "label": STATE["model"].names[int(cls)],
                    "confidence": float(conf),
                    "box_xyxy": box,
                }
                for box, conf, cls in zip(
                    result.boxes.xyxy.cpu().tolist(),
                    result.boxes.conf.cpu().tolist(),
                    result.boxes.cls.cpu().tolist(),
                )
            ]
            analysis = analyze_detections(
                detections, (width, height), STATE["conf"], STATE["min_area"]
            )
            response = {
                "decision": analysis["suggested_action"],
                "reason": analysis["reason"],
                "min_obstacle_area_ratio": analysis["min_obstacle_area_ratio"],
                "blocking_obstacle": analysis["blocking_obstacle"],
                "obstacles": analysis["obstacles"],
                "number_of_obstacles": analysis["number_of_obstacles"],
                "total_detections": len(detections),
                "image_size": {"width": width, "height": height},
                "inference_ms": round(elapsed_ms, 1),
            }
            send_json(self, response)
        except Exception as exc:  # keep the local UI responsive on JSON mistakes
            send_json(self, {"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def log_message(self, format: str, *args) -> None:
        # Polling would otherwise fill the terminal with one line per request.
        if not urlsplit(self.path).path.startswith("/api/"):
            super().log_message(format, *args)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    # A page load pulls several model files at once; the default backlog (5)
    # drops connections when the browser opens its parallel fetches.
    request_queue_size = 64


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--min-area", type=float, default=0.25)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    args = parser.parse_args()

    device = resolve_device(args.device)
    model_path = PROJECT_DIR / "yolo11n.pt"
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")
    print("Loading YOLO11n ...", flush=True)
    model = YOLO(str(model_path))
    STATE.update(
        model=model,
        model_name=model_path.name,
        device=device,
        conf=args.conf,
        min_area=args.min_area,
        lock=threading.Lock(),
    )

    handler = partial(Handler, directory=str(SIM_DIR))
    server = Server((args.host, args.port), handler)
    print(f"Simulation: http://{args.host}:{args.port}/", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
