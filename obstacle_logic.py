"""Small, testable helper functions for the obstacle-detection MVP.

The neural network answers "what is where?" in the image.  This module turns
those detections into a coarse "left / centre / right" report and a binary
advance decision.  The rule is deliberately simple and is NOT a robot
controller.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

# COCO classes that are plausible obstacles for a small indoor mobile agent.
# This list is a design choice; edit it freely.
OBSTACLE_CLASSES = frozenset(
    {
        "person",
        "cat",
        "dog",
        "bench",
        "chair",
        "couch",
        "bed",
        "dining table",
        "toilet",
        "potted plant",
        "suitcase",
        "backpack",
        "tv",
        "microwave",
        "oven",
        "sink",
        "refrigerator",
    }
)


@dataclass(frozen=True)
class Obstacle:
    """One filtered detection, in image-pixel coordinates."""

    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]
    sector: str
    area_ratio: float


# Horizontal sector limits as fractions of the image width.  The centre sector
# is the middle half (25 %..75 %) so boxes slightly off-centre still count;
# the side sectors are the outer quarters.  Keep the UI overlay in
# simulation/style.css in sync if you change these values.
CENTRE_START_RATIO = 0.25
CENTRE_END_RATIO = 0.75


def sector_for_box(box_xyxy: Iterable[float], image_width: int) -> str:
    """Return left, centre or right according to the box-centre x coordinate.

    The centre sector covers the middle half of the image width.
    """

    x1, _, x2, _ = box_xyxy
    centre_x = (float(x1) + float(x2)) / 2.0
    if centre_x < image_width * CENTRE_START_RATIO:
        return "left"
    if centre_x <= image_width * CENTRE_END_RATIO:
        return "centre"
    return "right"


def decide_action(
    obstacles: list[dict], min_area_ratio: float = 0.25
) -> tuple[str, str, dict | None]:
    """Return a binary advance decision from the central obstacles' screen area.

    The agent does not advance only when a detection in the centre sector
    covers at least ``min_area_ratio`` of the whole image.  Objects outside
    the centre sector are ignored by this deliberately small rule.
    """

    central = [
        o
        for o in obstacles
        if o["sector"] == "centre" and o["area_ratio"] >= min_area_ratio
    ]
    if central:
        blocking = max(central, key=lambda o: o["area_ratio"])
        return (
            "DO NOT ADVANCE",
            f"{blocking['label']} covers {blocking['area_ratio'] * 100:.2f}% of "
            f"the image in the centre sector (threshold "
            f"{min_area_ratio * 100:.2f}%)",
            blocking,
        )
    return (
        "ADVANCE",
        "no obstacle candidate in the centre reaches the size threshold",
        None,
    )


def analyze_detections(
    detections: Iterable[dict],
    image_size: tuple[int, int],
    confidence_threshold: float = 0.35,
    min_area_ratio: float = 0.25,
) -> dict:
    """Filter a list of raw detections and produce the small obstacle report.

    Parameters
    ----------
    detections:
        Dicts with ``label``, ``confidence`` and ``box_xyxy`` keys.
    image_size:
        ``(width, height)`` in pixels.
    confidence_threshold:
        Detections below this value are ignored.
    min_area_ratio:
        A centre-sector object blocks the agent only if its bounding box covers
        at least this fraction of the image (0.25 = 25% by default).
    """

    width, height = image_size
    image_area = float(width * height)
    obstacles: list[dict] = []

    for det in detections:
        label = str(det["label"])
        confidence = float(det["confidence"])
        if label not in OBSTACLE_CLASSES or confidence < confidence_threshold:
            continue

        x1, y1, x2, y2 = (float(v) for v in det["box_xyxy"])
        x1 = max(0.0, min(float(width), x1))
        x2 = max(0.0, min(float(width), x2))
        y1 = max(0.0, min(float(height), y1))
        y2 = max(0.0, min(float(height), y2))
        if x2 <= x1 or y2 <= y1:
            continue

        obstacle = Obstacle(
            label=label,
            confidence=round(confidence, 3),
            box_xyxy=tuple(round(v, 1) for v in (x1, y1, x2, y2)),
            sector=sector_for_box((x1, y1, x2, y2), width),
            area_ratio=round((x2 - x1) * (y2 - y1) / image_area, 4),
        )
        obstacles.append(asdict(obstacle))

    obstacles.sort(key=lambda o: o["confidence"], reverse=True)
    action, reason, blocking_obstacle = decide_action(obstacles, min_area_ratio)
    return {
        "suggested_action": action,
        "reason": reason,
        "min_obstacle_area_ratio": min_area_ratio,
        "blocking_obstacle": blocking_obstacle,
        "obstacles": obstacles,
        "number_of_obstacles": len(obstacles),
    }


__all__ = [
    "OBSTACLE_CLASSES",
    "CENTRE_START_RATIO",
    "CENTRE_END_RATIO",
    "Obstacle",
    "analyze_detections",
    "decide_action",
    "sector_for_box",
]
