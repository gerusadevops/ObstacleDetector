# Obstacle detector for an indoor mobile agent — MVP

One COCO-pretrained **YOLO11n** detector plus a deterministic rule: if an
obstacle box whose centre falls in the middle half of the image width (25 %–75 %)
covers at least 25 % of the frame, the agent **DOES NOT ADVANCE**; otherwise it
**ADVANCES**. Obstacle classes are listed in `OBSTACLE_CLASSES` in
[`obstacle_logic.py`](obstacle_logic.py).

## Run

```bash
python3 -m pip install -r requirements.txt

# CLI on the demo images (writes annotated JPG + JSON to outputs/)
python3 detect.py --source samples --output outputs

# Interactive 3-D simulation: http://127.0.0.1:8000/
cd simulation && python3 server.py --port 8000
```

Useful options: `--min-area 0.02` (area threshold), `--conf 0.25`,
`--device cpu`, `--model path`. `yolo11n.pt` is downloaded automatically if
missing. `train.py` is an optional fine-tuning wrapper (needs a YOLO-format
dataset). See [`simulation/README.md`](simulation/README.md) for the simulation
details (glTF models, arrows control, sector overlay, REST API).

## Files

| File | Purpose |
|---|---|
| `detect.py` | CLI detector: filter classes, decide, write JPG + JSON. |
| `obstacle_logic.py` | Sectors (left/centre/right), area threshold, decision. |
| `train.py` | Optional YOLO11n fine-tuning wrapper. |
| `simulation/` | Three.js scene (4 glTF models) + local REST API. |
| `samples/`, `outputs/`, `outputs_2pct/` | Demo inputs and generated reports. |

Demo results: living room → `ADVANCE` (central chair 2.24 %), cats on couch →
`DO NOT ADVANCE` (couch 97.5 %). Simulation: couch at 1.1 m covers ~61 % →
`DO NOT ADVANCE`; chair, potted plant and tv stay below 25 % → `ADVANCE`.

Limitations: no fine-tuning or detection metrics; screen-area heuristic, not
real depth; no tracking between frames. Tested with Python 3.9.6, PyTorch 2.8.0,
torchvision 0.23.0 and Ultralytics 8.4.264. Samples from COCO 2017 val
(<https://cocodataset.org/>); model: Ultralytics YOLO11n
(<https://docs.ultralytics.com/models/yolo11/>).
