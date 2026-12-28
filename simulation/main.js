import * as THREE from "./vendor/three.module.js";
import { GLTFLoader } from "./vendor/GLTFLoader.js";

const DEG = Math.PI / 180;
const SPEED_DEG_PER_SEC = 18; // automatic clockwise, constant
const MANUAL_SPEED_DEG_PER_SEC = 60; // while the ← / → arrow keys are held
const POLL_MS = 700;
const CAPTURE_WIDTH = 640;
const VERTICAL_FOV = 60;
const CAMERA_HEIGHT = 0.55; // viewpoint of a small indoor agent

// Real CC0 3D models from Poly Haven (see assets/SOURCES.txt).  The models are
// already in metres, so the distances below use their real-world scale.
const OBJECTS = [
  {
    direction: "N", angleDeg: 0, label: "couch", distance: 1.1, scale: 1,
    model: "assets/models/Sofa_01/Sofa_01_1k.gltf", yawDeg: 0, color: "#c084fc",
  },
  {
    direction: "E", angleDeg: 90, label: "chair", distance: 1.6, scale: 1,
    model: "assets/models/dining_chair_02/dining_chair_02_1k.gltf", yawDeg: 0, color: "#f59e0b",
  },
  {
    direction: "S", angleDeg: 180, label: "potted plant", distance: 2.2, scale: 1,
    model: "assets/models/potted_plant_02/potted_plant_02_1k.gltf", yawDeg: 0, color: "#34d399",
  },
  {
    direction: "W", angleDeg: 270, label: "tv", distance: 2.0, scale: 1,
    model: "assets/models/Television_01/Television_01_1k.gltf", yawDeg: 0, color: "#38bdf8",
  },
];

const MODEL_LOADER = new GLTFLoader();

const COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

const stage = document.getElementById("stage");
const sceneCanvas = document.getElementById("scene");
const minimap = document.getElementById("minimap");
const mapCtx = minimap.getContext("2d");
const decisionCard = document.getElementById("decisionCard");
const decisionEl = document.getElementById("decision");
const reasonEl = document.getElementById("reason");
const detectionList = document.getElementById("detectionList");
const headingText = document.getElementById("headingText");
const thresholdLabel = document.getElementById("thresholdLabel");
const modelLabel = document.getElementById("modelLabel");
const latencyLabel = document.getElementById("latencyLabel");
const pauseButton = document.getElementById("pauseButton");
const loading = document.getElementById("loading");

let headingDeg = 0;
let paused = false;
let manualDirection = 0; // -1 = left, +1 = right, 0 = no arrow held
let lastFrame = null;
let lastHeadingText = "";
let latestResult = null;
let resultCount = 0;
let inflight = null;
let sceneReady = false;

const renderer = new THREE.WebGLRenderer({
  canvas: sceneCanvas,
  antialias: true,
  preserveDrawingBuffer: true,
});
renderer.setPixelRatio(1);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color("#bfd7ee");
scene.fog = new THREE.Fog("#bfd7ee", 11, 23);

const camera = new THREE.PerspectiveCamera(VERTICAL_FOV, 16 / 9, 0.05, 80);
camera.position.set(0, CAMERA_HEIGHT, 0);
camera.rotation.order = "YXZ";

// A simple lit floor.  The floor is only decoration around the 3D objects.
const floor = new THREE.Mesh(
  new THREE.PlaneGeometry(60, 60),
  new THREE.MeshStandardMaterial({ color: "#d8e5f3", roughness: 1, metalness: 0 }),
);
floor.rotation.x = -Math.PI / 2;
floor.receiveShadow = true;
scene.add(floor);

const grid = new THREE.GridHelper(30, 30, 0x93b4d2, 0xb9d0e6);
grid.position.y = 0.008;
scene.add(grid);

scene.add(new THREE.HemisphereLight(0xffffff, 0x64748b, 2.2));
const sun = new THREE.DirectionalLight(0xffffff, 2.4);
sun.position.set(4, 8, 5);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.camera.left = -6;
sun.shadow.camera.right = 6;
sun.shadow.camera.top = 6;
sun.shadow.camera.bottom = -6;
sun.shadow.camera.near = 0.5;
sun.shadow.camera.far = 30;
sun.shadow.bias = -0.001;
scene.add(sun);

// A small ring marks the fixed centre point (where the camera is located).
const originRing = new THREE.Mesh(
  new THREE.RingGeometry(0.33, 0.39, 48),
  new THREE.MeshBasicMaterial({ color: "#0284c7", side: THREE.DoubleSide }),
);
originRing.rotation.x = -Math.PI / 2;
originRing.position.y = 0.012;
scene.add(originRing);

let cameraAspect = 16 / 9;

function applyCamera() {
  camera.rotation.y = -headingDeg * DEG;
}

function resize() {
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  if (!width || !height) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  cameraAspect = camera.aspect;
  camera.updateProjectionMatrix();
}

async function loadObject(definition) {
  const gltf = await MODEL_LOADER.loadAsync(definition.model);
  const model = gltf.scene;
  model.traverse((node) => {
    if (node.isMesh) {
      node.castShadow = true;
      node.receiveShadow = true;
    }
  });

  model.scale.setScalar(definition.scale ?? 1);
  model.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(model);
  const center = box.getCenter(new THREE.Vector3());
  // Put the object's footprint centre at the local origin and rest it on the floor.
  model.position.x -= center.x;
  model.position.z -= center.z;
  model.position.y -= box.min.y;

  const angle = definition.angleDeg * DEG;
  const group = new THREE.Group();
  group.add(model);
  group.position.set(
    Math.sin(angle) * definition.distance,
    0.012,
    -Math.cos(angle) * definition.distance,
  );
  group.rotation.y = -angle + (definition.yawDeg ?? 0) * DEG;
  scene.add(group);
}

function currentHeadingText() {
  const rounded = Math.round(headingDeg) % 360;
  const name = COMPASS[Math.round(rounded / 45) % COMPASS.length];
  return `${name} · ${String(rounded).padStart(3, "0")}°`;
}

function mapPoint(angleRad, distance) {
  const center = minimap.width / 2;
  const radius = minimap.width * 0.39;
  const maxDistance = 5.2;
  return [
    center + Math.sin(angleRad) * (distance / maxDistance) * radius,
    center - Math.cos(angleRad) * (distance / maxDistance) * radius,
  ];
}

function drawMinimap() {
  const size = minimap.width;
  const center = size / 2;
  const radius = size * 0.39;
  const heading = headingDeg * DEG;
  mapCtx.clearRect(0, 0, size, size);

  mapCtx.fillStyle = "rgba(15,23,42,0.86)";
  mapCtx.fillRect(0, 0, size, size);

  mapCtx.lineWidth = 1;
  mapCtx.strokeStyle = "rgba(148,163,184,0.25)";
  for (const d of [2, 4]) {
    mapCtx.beginPath();
    mapCtx.arc(center, center, (d / 5.2) * radius, 0, Math.PI * 2);
    mapCtx.stroke();
  }

  // Horizontal field of view of the current camera, drawn as a light cone.
  const hFov = 2 * Math.atan(Math.tan((VERTICAL_FOV / 2) * DEG) * cameraAspect);
  const leftPoint = mapPoint(heading - hFov / 2, 5.2);
  const rightPoint = mapPoint(heading + hFov / 2, 5.2);
  mapCtx.beginPath();
  mapCtx.moveTo(center, center);
  mapCtx.lineTo(leftPoint[0], leftPoint[1]);
  mapCtx.lineTo(rightPoint[0], rightPoint[1]);
  mapCtx.closePath();
  mapCtx.fillStyle = "rgba(56,189,248,0.16)";
  mapCtx.fill();

  mapCtx.font = "11px system-ui, sans-serif";
  mapCtx.fillStyle = "#cbd5e1";
  mapCtx.textAlign = "center";
  mapCtx.textBaseline = "middle";
  const labels = [
    ["N", 0], ["E", 90], ["S", 180], ["W", 270],
  ];
  for (const [label, deg] of labels) {
    const p = mapPoint(deg * DEG, 5.9);
    mapCtx.fillText(label, p[0], p[1]);
  }

  for (const object of OBJECTS) {
    const p = mapPoint(object.angleDeg * DEG, object.distance);
    mapCtx.beginPath();
    mapCtx.arc(p[0], p[1], 5.5, 0, Math.PI * 2);
    mapCtx.fillStyle = object.color;
    mapCtx.fill();
    mapCtx.lineWidth = 1.5;
    mapCtx.strokeStyle = "#f8fafc";
    mapCtx.stroke();
    mapCtx.fillStyle = "#e2e8f0";
    mapCtx.font = "10px system-ui, sans-serif";
    mapCtx.textAlign = "left";
    mapCtx.fillText(object.label, p[0] + 7, p[1] - 5);
  }

  // Camera/agent at the centre of the map, with its heading.
  const direction = mapPoint(heading, 1.5);
  mapCtx.strokeStyle = "#38bdf8";
  mapCtx.lineWidth = 2.5;
  mapCtx.beginPath();
  mapCtx.moveTo(center, center);
  mapCtx.lineTo(direction[0], direction[1]);
  mapCtx.stroke();
  mapCtx.beginPath();
  mapCtx.arc(center, center, 5, 0, Math.PI * 2);
  mapCtx.fillStyle = "#38bdf8";
  mapCtx.fill();
  mapCtx.lineWidth = 1.5;
  mapCtx.strokeStyle = "#f8fafc";
  mapCtx.stroke();
}

function animate(now) {
  if (lastFrame === null) lastFrame = now;
  const dt = Math.min((now - lastFrame) / 1000, 0.1);
  lastFrame = now;

  if (manualDirection !== 0) {
    headingDeg =
      (headingDeg + manualDirection * MANUAL_SPEED_DEG_PER_SEC * dt + 360) % 360;
    applyCamera();
  } else if (!paused) {
    headingDeg = (headingDeg + SPEED_DEG_PER_SEC * dt) % 360;
    applyCamera();
  }

  renderer.render(scene, camera);
  const nextHeading = currentHeadingText();
  if (nextHeading !== lastHeadingText) {
    headingText.textContent = nextHeading;
    lastHeadingText = nextHeading;
  }
  drawMinimap();
  requestAnimationFrame(animate);
}

function setDecisionState(state, decision, reason) {
  decisionCard.dataset.state = state;
  decisionEl.textContent = decision;
  reasonEl.textContent = reason;
}

function renderResult(result) {
  latestResult = result;
  resultCount += 1;

  const noAdvance = result.decision === "DO NOT ADVANCE";
  setDecisionState(noAdvance ? "stop" : "go", result.decision, result.reason || "");

  thresholdLabel.textContent = `${Math.round(result.min_obstacle_area_ratio * 100)}%`;
  latencyLabel.textContent = `${Math.round(result.inference_ms)} ms`;
  detectionList.replaceChildren();

  for (const obstacle of (result.obstacles || []).slice(0, 6)) {
    const li = document.createElement("li");
    li.textContent =
      `${obstacle.label} ${obstacle.confidence.toFixed(2)} · ` +
      `${obstacle.sector} · ${(obstacle.area_ratio * 100).toFixed(2)}%`;
    detectionList.append(li);
  }
  if (!result.obstacles?.length) {
    const li = document.createElement("li");
    li.textContent = "no obstacle candidates in this view";
    detectionList.append(li);
  }
}

function renderError(error) {
  setDecisionState("error", "API error", String(error.message || error));
  latencyLabel.textContent = "–";
}

function captureForInference() {
  // Send a small 16:9 frame to the model; the full scene stays on screen.
  const source = renderer.domElement;
  const width = CAPTURE_WIDTH;
  const height = Math.round(width * source.height / source.width);
  const capture = document.createElement("canvas");
  capture.width = width;
  capture.height = height;
  capture.getContext("2d").drawImage(source, 0, 0, width, height);
  return capture.toDataURL("image/jpeg", 0.86);
}

async function runInference() {
  if (inflight) return inflight;
  inflight = (async () => {
    try {
      renderer.render(scene, camera);
      const response = await fetch("/api/infer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: captureForInference() }),
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || `HTTP ${response.status}`);
      }
      renderResult(payload);
      return payload;
    } catch (error) {
      renderError(error);
      return null;
    } finally {
      inflight = null;
    }
  })();
  return inflight;
}

function pause() {
  paused = true;
  pauseButton.textContent = "Resume rotation";
}

function resume() {
  paused = false;
  lastFrame = null;
  pauseButton.textContent = "Pause rotation";
}

function setHeading(deg) {
  headingDeg = ((deg % 360) + 360) % 360;
  applyCamera();
  renderer.render(scene, camera);
  const nextHeading = currentHeadingText();
  headingText.textContent = nextHeading;
  lastHeadingText = nextHeading;
  drawMinimap();
}

function getState() {
  return {
    headingDeg,
    paused,
    manualDirection,
    resultCount,
    lastResult: latestResult,
  };
}

pauseButton.addEventListener("click", () => {
  if (paused) resume();
  else pause();
});

const heldArrows = new Set();

function updateManualDirection() {
  manualDirection =
    (heldArrows.has("ArrowRight") ? 1 : 0) - (heldArrows.has("ArrowLeft") ? 1 : 0);
}

window.addEventListener("keydown", (event) => {
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
  event.preventDefault();
  heldArrows.add(event.key);
  updateManualDirection();
  runInference();
});

window.addEventListener("keyup", (event) => {
  if (!heldArrows.delete(event.key)) return;
  updateManualDirection();
  runInference();
});

// A window switch can swallow the keyup event; never leave a key stuck.
window.addEventListener("blur", () => {
  heldArrows.clear();
  updateManualDirection();
});

async function init() {
  resize();
  new ResizeObserver(resize).observe(stage);
  applyCamera();

  await Promise.all(OBJECTS.map(loadObject));
  sceneReady = true;

  try {
    const health = await fetch("/api/health").then((response) => response.json());
    if (health.model) modelLabel.textContent = health.model.replace(".pt", "");
    if (health.min_obstacle_area_ratio) {
      thresholdLabel.textContent = `${Math.round(health.min_obstacle_area_ratio * 100)}%`;
    }
  } catch {
    // The inference request will show a useful error if the API is unavailable.
  }

  window.sim = {
    pause,
    resume,
    setHeading,
    infer: runInference,
    getState,
  };

  loading.classList.add("is-hidden");
  requestAnimationFrame(animate);
  await runInference();
  setInterval(() => {
    if ((!paused || manualDirection !== 0) && !document.hidden) runInference();
  }, POLL_MS);
  window.__simReady = true;
}

init().catch((error) => {
  loading.textContent = `Could not start the simulation: ${error.message}`;
  console.error(error);
});
