"""Sector assignment, filtering and the size+centre advance decision rule."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

# COCO classes treated as plausible indoor obstacles (edit freely).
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


# Centre sector limits as fractions of the image width (25 %..75 %, i.e. the
# middle half); keep the overlay in simulation/style.css in sync.
CENTRE_START_RATIO = 0.25
CENTRE_END_RATIO = 0.75


def sector_for_box(box_xyxy: Iterable[float], image_width: int) -> str:
    """Return left, centre or right from the box-centre x coordinate."""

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
    """Return (action, reason, blocking) for the centre-sector boxes over min_area_ratio."""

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
    """Filter raw detections, assign sectors and build the obstacle report.

    Detections need label, confidence and box_xyxy; image_size is (width, height).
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
