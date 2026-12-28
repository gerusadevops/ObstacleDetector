#!/usr/bin/env python3
"""Minimum viable obstacle detector for an indoor mobile agent.

One YOLO11n object-detection network (pre-trained on COCO) is the only learned
model.  Its detections are filtered to indoor obstacle classes, assigned to a
left / centre / right image sector, and converted to a binary advance decision.

The decision is "DO NOT ADVANCE" only when an obstacle candidate is in the
centre sector and covers at least 25% of the image by default; otherwise
"ADVANCE".

Usage:
    python detect.py --source samples --output outputs
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import torch  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from obstacle_logic import analyze_detections  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
SECTOR_COLORS = {
    "left": (234, 88, 12),
    "centre": (220, 38, 38),
    "right": (2, 132, 199),
}


def get_font(size: int):
    """Pick a readable system font with a fallback that works on any machine."""

    for name in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def collect_images(sources: list[str]) -> list[Path]:
    """Return image paths from files and directories, in stable order."""

    images: list[Path] = []
    for source in sources:
        path = Path(source).expanduser()
        if path.is_dir():
            images.extend(
                sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            )
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
    return images


def resolve_device(choice: str) -> str:
    if choice != "auto":
        return choice
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def annotate_image(image_path: Path, report: dict, output_path: Path) -> None:
    """Draw obstacle boxes, sector labels and the advance decision."""

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    font = get_font(max(14, width // 45))
    title_font = get_font(max(18, width // 32))

    # Dark title strip with the toy action.
    banner_h = max(42, height // 12)
    draw.rectangle((0, 0, width, banner_h), fill=(15, 23, 42))
    draw.text(
        (10, max(4, (banner_h - title_font.size) // 2 - 4)),
        f"Decision: {report['suggested_action']}",
        fill=(255, 255, 255),
        font=title_font,
    )

    # Draw lower-confidence boxes first, so reliable labels stay visible on top.
    for obstacle in reversed(report["obstacles"]):
        x1, y1, x2, y2 = obstacle["box_xyxy"]
        color = SECTOR_COLORS[obstacle["sector"]]
        draw.rectangle((x1 + 1, y1 + 1, x2 - 1, y2 - 1), outline=color, width=4)
        label = f"{obstacle['label']} {obstacle['confidence']:.2f} · {obstacle['sector']}"
        text_box = draw.textbbox((0, 0), label, font=font)
        tw, th = text_box[2] - text_box[0], text_box[3] - text_box[1]
        ty = y1 - th - 8
        if ty < banner_h + 4:
            ty = max(y1 + 6, banner_h + 4)
        tx = max(2, min(x1, width - tw - 12))
        draw.rectangle((tx, ty - 2, min(width - 1, tx + tw + 10), ty + th + 6), fill=color)
        draw.text((tx + 5, ty), label, fill=(255, 255, 255), font=font)

    image.save(output_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs="+", default=[str(ROOT / "samples")])
    parser.add_argument("--model", default=str(ROOT / "yolo11n.pt"))
    parser.add_argument("--output", default=str(ROOT / "outputs"))
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument(
        "--min-area",
        type=float,
        default=0.25,
        help="minimum fraction of the image covered by a central obstacle (default 0.25 = 25%%)",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    args = parser.parse_args()

    images = collect_images(args.source)
    if not images:
        raise SystemExit("No images found. Pass an image or a folder with --source.")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    model = YOLO(args.model)

    for image_path in images:
        started = time.perf_counter()
        result = model.predict(
            str(image_path), conf=args.conf, imgsz=args.imgsz,
            device=device, verbose=False,
        )[0]
        elapsed = time.perf_counter() - started

        height, width = result.orig_shape
        detections = [
            {
                "label": model.names[int(cls)],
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
            detections, (width, height), args.conf, args.min_area
        )
        payload = {
            "image": image_path.name,
            "model": Path(args.model).name,
            "confidence_threshold": args.conf,
            "image_size": {"width": width, "height": height},
            "inference_time_s": round(elapsed, 3),
            **analysis,
        }

        stem = image_path.stem
        (out_dir / f"{stem}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        annotate_image(image_path, analysis, out_dir / f"{stem}_pred.jpg")

        print(
            f"{image_path.name}: {analysis['suggested_action']} "
            f"| {analysis['number_of_obstacles']} obstacle(s) | {elapsed:.2f}s"
        )
        for obstacle in analysis["obstacles"]:
            print(
                f"  - {obstacle['label']:<20} {obstacle['confidence']:.2f}  "
                f"{obstacle['sector']}"
            )


if __name__ == "__main__":
    main()
