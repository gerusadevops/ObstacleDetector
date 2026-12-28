# Obstacle detector for an indoor mobile agent — minimum viable prototype

## Problem

Can one neural network find objects in an indoor image and decide, from their
screen size and position, whether a mobile agent should advance?

This is a perception-for-embodied-AI project: detection is the "eyes" of the
agent. The prototype turns detections into a coarse left / centre / right report
and a binary action decision. It does not control a real robot.

## What is implemented

The only learned component is **one YOLO11n object detector**, pre-trained on
COCO. No new network is added around it. A short deterministic post-processing
step:

1. keeps detections whose class is in `OBSTACLE_CLASSES`;
2. splits the image width into `left` / `centre` / `right` sectors (the centre
   covers the middle half, 25 %–75 % of the width);
3. writes the boxes, confidence and sector as JSON;
4. answers only one question: **is there a large enough object in the centre?**

The decision rule is:

- **`DO NOT ADVANCE`** if an obstacle candidate in the centre sector covers at
  least 25% of the image (`area_ratio >= 0.25`);
- **`ADVANCE`** otherwise.

An object outside the centre sector does not block the agent in this simple
model, even if it is large. The threshold is the fraction of the image taken
by the rectangle around the object, not a physical distance. You can change it
with `--min-area`.

`OBSTACLE_CLASSES` is a design choice defined in [`obstacle_logic.py`](obstacle_logic.py).
It contains furniture, people, large appliances, potted plants, backpacks and
pets. Edit the set if you want a stricter definition of "obstacle".

This is a **minimum viable** prototype. The detector has not been fine-tuned on
a special indoor-obstacle dataset and there is no separate accuracy evaluation
yet. That is the natural next step for a final experiment.

## Run

Requirements: Python 3.9+, PyTorch and torchvision. Tested with Python 3.9.6,
PyTorch 2.8.0, torchvision 0.23.0 and Ultralytics 8.4.264.

```bash
python3 -m pip install -r requirements.txt
python3 detect.py --source samples --output outputs
```

On this Mac the dependencies are already available in the workspace Python
package folder, so this shortcut also works:

```bash
./run_demo.sh --source samples --output outputs
```

Other useful commands:

```bash
# One image
python3 detect.py --source samples/living_room_000000000139.jpg

# Lower the confidence threshold
python3 detect.py --conf 0.25 --output outputs_conf025

# Lower the area threshold to 2% of the image
python3 detect.py --min-area 0.02 --output outputs_2pct

# Force a device (on this Mac the default is MPS when available)
python3 detect.py --device cpu
```

If `--model` is omitted, the script uses `yolo11n.pt` in this folder. If that
file is missing, Ultralytics downloads it automatically. The model file is
about 5.4 MB.

## Interactive Three.js simulation

The `simulation/` folder contains an interactive version: a camera at the
centre of a 3-D room turns clockwise at a constant speed, with one 3-D object
(a couch, a chair, a potted plant and a tv, loaded from glTF models) at each
cardinal point and at a different distance. The page sends the current view to
a small local REST API (also supplied) and displays the model's `ADVANCE` /
`DO NOT ADVANCE` decision.

```bash
cd simulation
./run.sh --port 8000
# open http://127.0.0.1:8000/
```

See `simulation/README.md` for the scene, API contract and limitations.

## Outputs

For every input image, `detect.py` writes:

- `<image-name>_pred.jpg` — boxes, confidence, sector and the decision;
- `<image-name>.json` — the same information in machine-readable form.

Each JSON file contains:

- the image name and size;
- the model and confidence threshold;
- the minimum obstacle area ratio and the decision;
- the blocking obstacle, if any, and the reason for the decision;
- the number of obstacle candidates;
- a list of obstacles with `label`, `confidence`, `box_xyxy`, `sector` and
  `area_ratio`.

`sector` is based on the centre x-coordinate of the bounding box: the outer
quarters are `left` (left of 25 % of the width) and `right` (right of 75 %),
and the middle half is `centre` (25 %–75 %). The
`area_ratio` is the fraction of the image occupied by the box. It is only a
rough size cue; the MVP does not estimate metric distance. With the default
threshold of 0.25, the high-confidence chair in the living-room sample covers
2.24% of the image and is in the centre, which is below 25%, so the decision is
`ADVANCE`. With `--min-area 0.02` that same image returns `DO NOT ADVANCE`.

## Demo used here

The `samples/` folder contains two images from the COCO 2017 validation split,
used only as illustrative examples (see `samples/SOURCES.txt` for the URLs):

- a living room with chairs, a person, a dining table and a TV;
- two cats on a couch.

The expected outputs are already generated in `outputs/`. On this Mac, after
loading the model, inference took about 0.2–0.4 s per image on MPS. This is
only a rough measurement on two images, not a benchmark. With the default
threshold, the living room returns `ADVANCE` (its central chair covers only
2.24% of the image), while the couch image returns `DO NOT ADVANCE` (the couch
is in the centre and covers 97.5% of the image).

## What is still missing for a strong final report

1. **Fine-tune** the detector on a small indoor obstacle dataset or generate
   training data in a simulator such as PyBullet. A labelled dataset with a
   `train`/`val` split would allow a proper experiment.
2. Report **detection metrics**: mAP@0.5, mAP@0.5:0.95, precision, recall and
   inference speed. The current two demo images do not support these claims.
3. Compare a small detector with a larger one, or a zero-shot baseline with a
   fine-tuned model.
4. Add a depth sensor or a monocular depth estimate to distinguish a nearby
   obstacle from an object on the wall. Both sector and `area_ratio` are
   screen-relative; the area threshold is not a calibrated physical distance.
5. Track boxes between frames so that the action does not flicker.

## Files

| File | Purpose |
|---|---|
| `detect.py` | Run the detector, filter classes, write annotated images and JSON. |
| `obstacle_logic.py` | Sector assignment, filtering and the size+centre decision. |
| `requirements.txt` | Python dependencies. |
| `yolo11n.pt` | Pre-trained YOLO11n weights. |
| `samples/` | Two COCO validation images used for the demo. |
| `outputs/` | Generated annotated images and JSON reports. |
| `simulation/` | Interactive Three.js simulation with its local REST API. |

## Dataset and model notes

- The example images come from COCO 2017 validation:
  <https://cocodataset.org/>.
- The detector is Ultralytics YOLO11n: <https://docs.ultralytics.com/models/yolo11/>.
- If you prefer another public dataset for the final experiment: COCO, PASCAL
  VOC, SUN RGB-D, NYUv2, YCB-Video or Cornell Grasp Dataset.
