# Three.js simulation — obstacle-aware rotating camera

This folder contains the interactive visual prototype for the same problem as
the command-line detector: should a small indoor agent advance or not?

Open it after starting the local API server:

```bash
cd "/Users/gerusa/Documents/Maestria - NUIST/Reportes Primer Semestre/Neural Networks/NNFinalExperiment/simulation"
./run.sh --port 8000
# in a browser: http://127.0.0.1:8000/
```

`run.sh` is a local helper for this Mac and reuses the Python packages already
installed in the workspace. The equivalent standard command is
`python3 server.py --port 8000` after installing the dependencies from the
parent project.

## What happens in the browser

- A first-person camera is fixed at the centre of a spare 3-D room, at
  **0.55 m** above the floor (the eye height of a small indoor agent).
- It turns **clockwise at 18°/s** (one turn every 20 seconds), indefinitely.
  This is a constant angular speed; pausing stops the automatic turn and
  freezes the display.
- Holding the **← / →** arrow keys rotates the camera manually in either
  direction (60°/s), also while paused. When no arrow key is held the automatic
  clockwise turn resumes.
- Four real 3-D furniture models (glTF, from Poly Haven, CC0) are placed at
  the cardinal points **N, E, S, W** at different distances from the camera:

  | Direction | Object | Model | Distance |
  |---|---|---|---:|
  | N | couch | Sofa_01 | 1.1 m |
  | E | chair | dining_chair_02 | 1.6 m |
  | S | potted plant | potted_plant_02 | 2.2 m |
  | W | tv | Television_01 | 2.0 m |

  The models keep their real-world scale (they are modelled in metres) and are
  loaded with the Three.js `GLTFLoader`, lit with a hemisphere light and a
  shadow-casting directional light.

- The scene overlays the three horizontal sectors used by the rule
  (`left` / `centre` / `right`); the centre band covers the middle half of the
  width (25 %–75 %) and is highlighted because a detection counts as `centre`
  when the centre of its box falls inside it. This overlay is DOM only and is
  NOT part of the 640-wide canvas frame sent to the API.
- Every 700 ms the page takes a 640-wide screenshot of the WebGL canvas and
  sends it to `POST /api/infer`.
- The response updates the large **AI decision** card, the list of obstacle
  detections and the small map. The bottom-right map is a top view: the camera
  is the dot at the centre, the blue cone is its field of view and the four
  object dots show the cardinal layout.
- The **Pause rotation / Resume rotation** button lets you inspect a view.
  The current heading is shown in a small pill above the scene.

This is not a fake result: the detector is called on each current view sent by
the browser's WebGL canvas. The models are browser renders of 3-D scans, not
photographs, so their detection confidence depends on distance and pose (see
the distances above, chosen so the detector recognises them).

## The decision shown by the API

The detection model is YOLO11n (COCO-pretrained). Its output is filtered to
`OBSTACLE_CLASSES`. Each surviving detection is assigned to `left`, `centre`
or `right` using the x-coordinate of its box centre. The centre sector is the
middle half of the image width (25 %–75 %); the outer quarters are `left` and
`right` (`CENTRE_START_RATIO` / `CENTRE_END_RATIO` in `obstacle_logic.py`).

```text
DO NOT ADVANCE  if  sector == "centre"  and  area_ratio >= 0.25
ADVANCE         otherwise
```

`area_ratio = (box width × box height) / (image width × image height)`, and the
comparison is inclusive. Obstacles on the left or right do not block the agent.
The threshold is a screen-space heuristic, not a physical distance.

In this scene, the couch at 1.1 m is the near, central obstacle: facing it, the
box covers about **61 %** of the image (`couch`, about 0.79 confidence) and
produces `DO NOT ADVANCE`. With the 25 % threshold and the 25 %–75 % centre
band, the decision stays `DO NOT ADVANCE` for roughly ±40° around north (the
angled couch is sometimes detected as `bed`, which is an obstacle class too),
and switches to `ADVANCE` for the rest of the turn. The chair at 1.6 m
(~9–13 %), the potted plant at 2.2 m (~6–9 %) and the tv at 2.0 m (~4–5 %) are
detected but stay far below 25 %.

## API

The API is in `server.py` and uses only the Python standard library HTTP
server. It is local and has no authentication; it is meant to be opened only
on this machine (`127.0.0.1`).

### `GET /api/health`

```json
{
  "status": "ok",
  "model": "yolo11n.pt",
  "device": "mps",
  "confidence_threshold": 0.35,
  "min_obstacle_area_ratio": 0.25
}
```

### `POST /api/infer`

Request body:

```json
{"image": "data:image/jpeg;base64,..."}
```

Response (abridged):

```json
{
  "decision": "DO NOT ADVANCE",
  "reason": "couch covers 60.77% of the image in the centre sector (threshold 25.00%)",
  "min_obstacle_area_ratio": 0.25,
  "blocking_obstacle": {
    "label": "couch",
    "confidence": 0.794,
    "box_xyxy": [9.9, 128.5, 627.3, 355.2],
    "sector": "centre",
    "area_ratio": 0.6077
  },
  "obstacles": [ ... ],
  "number_of_obstacles": 1,
  "inference_ms": 31.6,
  "image_size": {"width": 640, "height": 360}
}
```

The boxes in `obstacles` are in the pixel coordinates of the image that was
sent to the API. The page only uses the top six boxes for the small pill list
in the decision card.

## Files

| File | Purpose |
|---|---|
| `index.html`, `style.css` | Layout and appearance of the page. |
| `main.js` | Three.js scene, 3D models, clockwise camera, minimap and API polling. |
| `server.py` | Static file server plus `/api/health` and `/api/infer`. |
| `vendor/three.module.js` | Local copy of Three.js r160 (MIT). |
| `vendor/GLTFLoader.js`, `vendor/BufferGeometryUtils.js` | Three.js r160 glTF loader (MIT). |
| `assets/models/` | Four Poly Haven glTF models (CC0) with 1k textures. |
| `assets/SOURCES.txt` | Model pages, authors and licenses. |
| `run.sh` | Local launcher that sets the same Python environment as the CLI demo. |

## Limitations / next steps

- The objects are real 3-D scans with 1k textures rendered by the browser, not
  photographs. Detection confidence depends on pose and distance (the
  distances above were tuned so YOLO recognises every object), and the
  decision is still based on the screen area of a bounding box, not real depth.
- The room is still a spare scene with no walls or ceiling, and the camera
  height is fixed at 0.55 m.
- The 25 % threshold was chosen for this demo. It could be calibrated with real
  images or a depth camera.
- The camera only turns; there is no collision geometry or robot controller.
- A natural extension is to fine-tune YOLO on an indoor obstacle dataset and
  compare the simulated decision with real camera frames.
