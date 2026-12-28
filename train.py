#!/usr/bin/env python3
"""Optional fine-tuning entry point for a YOLO-format obstacle dataset.

The MVP in detect.py uses COCO-pretrained YOLO11n directly.  When you have a
labelled dataset with a YOLO data.yaml file, this script fine-tunes the same
single detector.  It is intentionally a thin wrapper around Ultralytics.

Example (after preparing data/obstacles/data.yaml):
    python train.py --data data/obstacles/data.yaml --epochs 20
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="YOLO data.yaml file")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="obstacle_finetune")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = YOLO(args.weights)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
