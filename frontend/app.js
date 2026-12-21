/**
 * Fraud Arena — Three.js 3D Frontend (pure primitives, zero external 3D assets)
 *
 * Viva-friendly modular structure:
 *   initScene -> buildDustParticles -> buildConveyorBelt -> buildPillar
 *   -> buildGuardA -> buildGuardB -> buildCard -> updateCardTexture
 *   -> buildScanBeams -> buildStampSprite -> buildSplitSparks
 *   -> setVerdict -> throwCard -> runHeistBelt / stopHeistBelt
 *   -> setupRaycasterTooltip -> renderComparisonTable -> animate
 */

import * as THREE from "three";
import { TrackballControls } from "three/addons/controls/TrackballControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { API_MODE, API_URL, getApiState, getSamples, predict } from "./api.js";

// =============================================================================
// Constants & Shared State
// =============================================================================
const MAX_PILLAR_HEIGHT = 4.2;
const MIN_PILLAR_HEIGHT = 0.25;
const GUARD_X = 3.1;
const DEFAULT_CAM_POS = new THREE.Vector3(0, 5.1, 11.4);
const DEFAULT_CAM_TARGET = new THREE.Vector3(0, 2.1, 0);
const DEPLOYED_IDS = new Set([
  "PaperA_RandomForest_SMOTE",
  "PaperB_Ensemble_SMOTEENN",
]);

const prefersReducedMotion =
  window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// DOM references
const arenaContainer = document.getElementById("arena-container");
const apiBadge = document.getElementById("api-badge");
const fallbackBadge = document.getElementById("fallback-badge");
const splitBanner = document.getElementById("split-banner");
const inspectBanner = document.getElementById("inspect-banner");
const loadingOverlay = document.getElementById("loading-overlay");
const loadingText = document.getElementById("loading-text");
const errorBanner = document.getElementById("error-banner");
const errorText = document.getElementById("error-text");
const btnRetry = document.getElementById("btn-retry");
const tooltipEl = document.getElementById("arena-tooltip");

const btnThrowFraud = document.getElementById("btn-throw-fraud");
const btnThrowNormal = document.getElementById("btn-throw-normal");
const btnTogglePaste = document.getElementById("btn-toggle-paste");
const pasteDrawer = document.getElementById("paste-drawer");
const featuresTextarea = document.getElementById("features-textarea");
const btnAnalyze = document.getElementById("btn-analyze");
const btnHeistStart = document.getElementById("btn-heist-start");
const btnHeistStop = document.getElementById("btn-heist-stop");
const btnResetView = document.getElementById("btn-reset-view");
const btnAutoRotate = document.getElementById("btn-auto-rotate");
const strictnessSlider = document.getElementById("strictness-slider");
const strictnessValue = document.getElementById("strictness-value");
const cardStatus = document.getElementById("card-status");

const scoreboardEl = document.getElementById("scoreboard");
const beltProgressEl = document.getElementById("belt-progress");
const scoreATp = document.getElementById("score-a-tp");
const scoreAFn = document.getElementById("score-a-fn");
const scoreAFp = document.getElementById("score-a-fp");
const scoreBTp = document.getElementById("score-b-tp");
const scoreBFn = document.getElementById("score-b-fn");
const scoreBFp = document.getElementById("score-b-fp");

const metricsTbody = document.getElementById("metrics-tbody");
const metricsSubtitle = document.getElementById("metrics-subtitle");
const chkShowAll = document.getElementById("chk-show-all");

// Runtime state (NO hard-coded predictions anywhere)
const appState = {
  threshold: 0.5,
  scanning: false,
  beltRunning: false,
  beltStopRequested: false,
  samplesCache: null,
  lastCard: null, // { id, true_label, amount, time, features }
  lastRetryAction: null,
  allMetrics: [],
  cameraShake: 0,
  splitActive: false,
  sparkLife: 0,
  hoveredKey: null,
  autoRotate: !prefersReducedMotion,
  inspectGuard: null, // null | "a" | "b"
  cameraGoal: null, // { pos: Vector3, target: Vector3, resetUp?: boolean }
  cardAnim: {
    mode: "idle", // "idle" | "throw" | "belt"
    progress: 1,
    rollZ: 0,
  },
  guards: {
    a: {
      key: "a",
      name: "The Bank Guard (Paper A)",
      paper: "Jemai et al., IEEE Access 2024",
      modelName: "RandomForest (SMOTE)",
      probability: null,
      label: null,
      inferenceMs: null,
      baseProbs: null,
      targetHeight: MIN_PILLAR_HEIGHT,
      currentHeight: MIN_PILLAR_HEIGHT,
      targetColor: new THREE.Color("#f59e0b"),
      currentColor: new THREE.Color("#f59e0b"),
      verdict: "idle", // "idle" | "fraud" | "normal"
      wobble: 0,
    },
    b: {
      key: "b",
      name: "The Neural Sentinel (Paper B)",
      paper: "Mienye & Sun, IEEE Access 2023",
      modelName: "LSTM + GRU Stacking (SMOTE-ENN)",
      probability: null,
      label: null,
      inferenceMs: null,
      baseProbs: null,
      targetHeight: MIN_PILLAR_HEIGHT,
      currentHeight: MIN_PILLAR_HEIGHT,
      targetColor: new THREE.Color("#22d3ee"),
      currentColor: new THREE.Color("#22d3ee"),
      verdict: "idle",
      wobble: 0,
    },
  },
};

// Scene handles
let scene, camera, renderer, labelRenderer, controls, arenaGroup;
let dustPoints, conveyorGroup, conveyorStripes = [];
let guardAObj, guardBObj, pillarA, pillarB;
let cardGroup, cardCanvas, cardCtx, cardTexture;
let scanBeamA, scanBeamB, splitSparks;
const hoverTargets = [];
const baseCameraTarget = DEFAULT_CAM_TARGET.clone();

// =============================================================================
// 1. Scene Initialization
// =============================================================================
function initScene() {
  scene = new THREE.Scene();
  scene.background = new THREE.Color("#050811");
  scene.fog = new THREE.FogExp2("#050811", 0.036);

  const w = Math.max(arenaContainer.clientWidth, 1);
  const h = Math.max(arenaContainer.clientHeight, 1);

  camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 100);
  camera.position.copy(DEFAULT_CAM_POS);

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.style.touchAction = "none";
  arenaContainer.appendChild(renderer.domElement);

  labelRenderer = new CSS2DRenderer();
  labelRenderer.setSize(w, h);
  labelRenderer.domElement.style.position = "absolute";
  labelRenderer.domElement.style.top = "0";
  labelRenderer.domElement.style.left = "0";
  labelRenderer.domElement.style.pointerEvents = "none";
  arenaContainer.appendChild(labelRenderer.domElement);

  // TrackballControls: full 360° rotation on every axis (no polar/azimuth limits),
  // zoom (wheel/pinch), pan (right mouse), damping, 1-finger rotate on touch.
  controls = new TrackballControls(camera, renderer.domElement);
  controls.rotateSpeed = 2.6;
  controls.zoomSpeed = 1.2;
  controls.panSpeed = 0.8;
  controls.noZoom = false;
  controls.noPan = false;
  controls.staticMoving = false;
  controls.dynamicDampingFactor = 0.12;
  controls.minDistance = 2.6;
  controls.maxDistance = 26;
  controls.target.copy(DEFAULT_CAM_TARGET);
  controls.addEventListener("start", () => {
    // Let the user take immediate control without fighting a smooth fly-to transition
    appState.cameraGoal = null;
  });
  controls.update();

  // Parent group containing the whole arena so Auto-rotate spins everything cleanly
  arenaGroup = new THREE.Group();
  scene.add(arenaGroup);

  // Soft arena lighting (includes bottom fill so underside inspection is lit)
  scene.add(new THREE.HemisphereLight("#cbd5e1", "#1e293b", 0.95));

  const keyLight = new THREE.DirectionalLight("#f8fafc", 1.5);
  keyLight.position.set(6, 12, 8);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  scene.add(keyLight);

  const bottomLight = new THREE.DirectionalLight("#64748b", 0.7);
  bottomLight.position.set(-4, -10, -5);
  scene.add(bottomLight);

  const fillAmber = new THREE.PointLight("#f59e0b", 12, 16);
  fillAmber.position.set(-5.5, 4.5, 2.5);
  scene.add(fillAmber);

  const fillCyan = new THREE.PointLight("#22d3ee", 12, 16);
  fillCyan.position.set(5.5, 4.5, 2.5);
  scene.add(fillCyan);

  // Double-sided translucent floor + GridHelper visible from both above and below
  const floorGeo = new THREE.CircleGeometry(13, 64);
  const floorMat = new THREE.MeshStandardMaterial({
    color: "#090f1d",
    roughness: 0.78,
    metalness: 0.2,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.42,
    depthWrite: false,
  });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.015;
  floor.receiveShadow = true;
  arenaGroup.add(floor);

  const grid = new THREE.GridHelper(22, 22, "#2a4f7c", "#162944");
  grid.position.y = 0.0;
  arenaGroup.add(grid);

  // Resize observer keeps WebGL, CSS2D, and TrackballControls synced on desktop & mobile
  const ro = new ResizeObserver(() => {
    const rw = Math.max(arenaContainer.clientWidth, 1);
    const rh = Math.max(arenaContainer.clientHeight, 1);
    camera.aspect = rw / rh;
    camera.updateProjectionMatrix();
    renderer.setSize(rw, rh);
    labelRenderer.setSize(rw, rh);
    controls.handleResize();
  });
  ro.observe(arenaContainer);
}

// =============================================================================
// 2. Ambient Dust & Heist Belt Conveyor
// =============================================================================
function buildDustParticles() {
  const count = 200;
  const pos = new Float32Array(count * 3);
  const vel = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    pos[i * 3] = (Math.random() - 0.5) * 18;
    pos[i * 3 + 1] = Math.random() * 8 + 0.3;
    pos[i * 3 + 2] = (Math.random() - 0.5) * 14;
    vel[i] = 0.002 + Math.random() * 0.006;
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({
    color: "#93c5fd",
    size: 0.055,
    transparent: true,
    opacity: 0.45,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  dustPoints = new THREE.Points(geo, mat);
  dustPoints.userData.speeds = vel;
  scene.add(dustPoints);
}

function buildConveyorBelt() {
  conveyorGroup = new THREE.Group();
  const track = new THREE.Mesh(
    new THREE.BoxGeometry(1.75, 0.14, 12.5),
    new THREE.MeshStandardMaterial({ color: "#111827", roughness: 0.65, metalness: 0.45 })
  );
  track.position.y = 0.07;
  track.receiveShadow = true;
  conveyorGroup.add(track);

  // Side rails
  const railGeo = new THREE.BoxGeometry(0.1, 0.24, 12.6);
  const railMat = new THREE.MeshStandardMaterial({ color: "#334155", metalness: 0.7, roughness: 0.35 });
  for (const sx of [-0.9, 0.9]) {
    const rail = new THREE.Mesh(railGeo, railMat);
    rail.position.set(sx, 0.14, 0);
    conveyorGroup.add(rail);
  }

  // Rolling chevron slats
  const slatGeo = new THREE.BoxGeometry(1.48, 0.03, 0.12);
  const slatMat = new THREE.MeshBasicMaterial({ color: "#38bdf8", transparent: true, opacity: 0.32 });
  for (let i = 0; i < 14; i++) {
    const slat = new THREE.Mesh(slatGeo, slatMat);
    slat.position.set(0, 0.15, -6 + i * 0.92);
    conveyorGroup.add(slat);
    conveyorStripes.push(slat);
  }

  conveyorGroup.visible = false;
  arenaGroup.add(conveyorGroup);
}

// =============================================================================
// 3. Probability Pillars & CSS2D Labels
// =============================================================================
function buildPillar(x, accentHex, guardState) {
  const group = new THREE.Group();
  group.position.set(x, 0, 0);
  arenaGroup.add(group);

  // Pedestal disc
  const base = new THREE.Mesh(
    new THREE.CylinderGeometry(1.22, 1.38, 0.22, 32),
    new THREE.MeshStandardMaterial({ color: "#0f172a", metalness: 0.6, roughness: 0.35 })
  );
  base.position.y = 0.11;
  base.receiveShadow = true;
  group.add(base);

  // Dynamic cylinder pillar (unit height = 1.0, scaled on Y)
  const mat = new THREE.MeshStandardMaterial({
    color: accentHex,
    emissive: accentHex,
    emissiveIntensity: 0.25,
    metalness: 0.35,
    roughness: 0.3,
  });
  const cylinder = new THREE.Mesh(new THREE.CylinderGeometry(0.86, 0.96, 1.0, 32), mat);
  cylinder.castShadow = true;
  cylinder.receiveShadow = true;
  cylinder.userData.guardKey = guardState.key;
  group.add(cylinder);
  hoverTargets.push(cylinder);

  // Threshold marker ring around pillar base region
  const threshRing = new THREE.Mesh(
    new THREE.TorusGeometry(1.03, 0.032, 10, 48),
    new THREE.MeshBasicMaterial({ color: "#fde047", transparent: true, opacity: 0.72 })
  );
  threshRing.rotation.x = Math.PI / 2;
  threshRing.position.y = 0.22 + appState.threshold * MAX_PILLAR_HEIGHT;
  group.add(threshRing);

  // CSS2D numeric label hovering in front of the pillar
  const div = document.createElement("div");
  div.className = `guard-label ${guardState.key === "a" ? "amber" : "cyan"}`;
  div.innerHTML = `<span class="label-main">—</span><span class="label-sub">${
    guardState.key === "a" ? "Bank Guard (A)" : "Neural Sentinel (B)"
  }</span>`;
  const cssLabel = new CSS2DObject(div);
  cssLabel.position.set(0, 0.55, 1.2);
  group.add(cssLabel);

  return { group, cylinder, mat, threshRing, cssLabel, labelDiv: div };
}

function updatePillarLabel(pillarObj, guardState) {
  const main = pillarObj.labelDiv.querySelector(".label-main");
  const sub = pillarObj.labelDiv.querySelector(".label-sub");
  const baseClass = guardState.key === "a" ? "amber" : "cyan";
  if (guardState.probability === null) {
    main.textContent = "—";
    sub.textContent = guardState.key === "a" ? "Bank Guard (A)" : "Neural Sentinel (B)";
    pillarObj.labelDiv.className = `guard-label ${baseClass}`;
    return;
  }
  const pct = (guardState.probability * 100).toFixed(1);
  const verdictText = guardState.label === "Fraud" ? "⚠ FRAUD" : "✓ CLEARED";
  main.textContent = `${pct}% · ${verdictText}`;
  sub.textContent =
    guardState.inferenceMs !== null ? `${guardState.inferenceMs.toFixed(1)} ms` : "";
  pillarObj.labelDiv.className = `guard-label ${
    guardState.label === "Fraud" ? "fraud" : "normal"
  }`;
}

// =============================================================================
// 4. Stamp Sprites (Shape + Text for Accessibility)
// =============================================================================
function buildStampSprite(kind) {
  const canvas = document.createElement("canvas");
  canvas.width = 360;
  canvas.height = 140;
  const ctx = canvas.getContext("2d");
  const cx = canvas.width / 2;
  const cy = canvas.height / 2;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (kind === "fraud") {
    // Octagon warning badge + FRAUD text
    const r = 56;
    ctx.fillStyle = "rgba(185, 28, 28, 0.94)";
    ctx.strokeStyle = "#fef08a";
    ctx.lineWidth = 7;
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const ang = (Math.PI / 4) * i + Math.PI / 8;
      const px = cx - 95 + Math.cos(ang) * r;
      const py = cy + Math.sin(ang) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#fef08a";
    ctx.font = "900 58px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("!", cx - 95, cy + 3);

    ctx.fillStyle = "#fee2e2";
    ctx.strokeStyle = "#7f1d1d";
    ctx.lineWidth = 8;
    ctx.font = "900 56px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.strokeText("FRAUD", cx - 26, cy + 3);
    ctx.fillText("FRAUD", cx - 26, cy + 3);
  } else {
    // Shield/check badge + CLEARED text
    ctx.fillStyle = "rgba(12, 74, 110, 0.94)";
    ctx.strokeStyle = "#e0f2fe";
    ctx.lineWidth = 7;
    ctx.beginPath();
    ctx.arc(cx - 102, cy, 48, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#7dd3fc";
    ctx.font = "900 56px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("✓", cx - 102, cy + 3);

    ctx.fillStyle = "#e0f2fe";
    ctx.strokeStyle = "#082f49";
    ctx.lineWidth = 7;
    ctx.font = "900 48px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.strokeText("CLEARED", cx - 42, cy + 3);
    ctx.fillText("CLEARED", cx - 42, cy + 3);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false })
  );
  sprite.scale.set(2.4, 0.94, 1);
  sprite.visible = false;
  return sprite;
}

// =============================================================================
// 5. Guard A ("The Bank Guard", amber, Random Forest + SMOTE)
// =============================================================================
function buildGuardA() {
  const root = new THREE.Group();
  root.position.set(-GUARD_X, MIN_PILLAR_HEIGHT + 0.22, 0);
  // Face right toward the center arena
  root.rotation.y = Math.PI / 2;
  arenaGroup.add(root);

  const bodyMat = new THREE.MeshStandardMaterial({
    color: "#d97706",
    emissive: "#92400e",
    emissiveIntensity: 0.18,
    metalness: 0.45,
    roughness: 0.4,
  });

  // Torso box
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.95, 1.1, 0.72), bodyMat);
  body.position.y = 0.58;
  body.castShadow = true;
  root.add(body);

  // Underside armored base plate (solid when viewed from below)
  const underPlate = new THREE.Mesh(
    new THREE.BoxGeometry(0.9, 0.08, 0.68),
    new THREE.MeshStandardMaterial({ color: "#1e293b", metalness: 0.65, roughness: 0.35 })
  );
  underPlate.position.y = 0.02;
  root.add(underPlate);

  // Rear back panel + amber status bars (full 360° detail)
  const backPanelMat = new THREE.MeshStandardMaterial({
    color: "#1e293b",
    metalness: 0.6,
    roughness: 0.35,
  });
  const backPanel = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.94, 0.08), backPanelMat);
  backPanel.position.set(0, 0.58, -0.37);
  root.add(backPanel);

  const stripMat = new THREE.MeshBasicMaterial({ color: "#fbbf24" });
  for (let i = 0; i < 3; i++) {
    const bar = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.05, 0.03), stripMat);
    bar.position.set(0, 0.88 - i * 0.12, -0.415);
    root.add(bar);
  }

  // Sculpted backpack with dual canisters and shoulder straps
  const packGroup = new THREE.Group();
  const packBody = new THREE.Mesh(
    new THREE.BoxGeometry(0.66, 0.72, 0.28),
    new THREE.MeshStandardMaterial({ color: "#334155", metalness: 0.55, roughness: 0.4 })
  );
  packBody.position.set(0, 0.6, -0.52);
  packBody.castShadow = true;
  packGroup.add(packBody);

  const canisterMat = new THREE.MeshStandardMaterial({
    color: "#f59e0b",
    emissive: "#b45309",
    emissiveIntensity: 0.22,
    metalness: 0.65,
    roughness: 0.25,
  });
  for (const cx of [-0.2, 0.2]) {
    const tank = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.64, 16), canisterMat);
    tank.position.set(cx, 0.6, -0.68);
    packGroup.add(tank);

    const cap = new THREE.Mesh(
      new THREE.CylinderGeometry(0.08, 0.11, 0.08, 16),
      backPanelMat
    );
    cap.position.set(cx, 0.96, -0.68);
    packGroup.add(cap);
  }

  const coreStrip = new THREE.Mesh(
    new THREE.BoxGeometry(0.1, 0.44, 0.04),
    new THREE.MeshBasicMaterial({ color: "#fde68a" })
  );
  coreStrip.position.set(0, 0.6, -0.68);
  packGroup.add(coreStrip);

  for (const sx of [-0.26, 0.26]) {
    const strap = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.12, 0.34), backPanelMat);
    strap.position.set(sx, 1.06, -0.26);
    packGroup.add(strap);
  }
  root.add(packGroup);

  // Head box
  const head = new THREE.Mesh(
    new THREE.BoxGeometry(0.66, 0.58, 0.58),
    new THREE.MeshStandardMaterial({ color: "#b45309", metalness: 0.45, roughness: 0.35 })
  );
  head.position.y = 1.42;
  head.castShadow = true;
  root.add(head);

  // Dark visor + two glowing eyes
  const visor = new THREE.Mesh(
    new THREE.BoxGeometry(0.56, 0.18, 0.08),
    new THREE.MeshStandardMaterial({ color: "#0f172a", roughness: 0.15, metalness: 0.85 })
  );
  visor.position.set(0, 1.45, 0.29);
  root.add(visor);

  const eyeMat = new THREE.MeshBasicMaterial({ color: "#fde68a" });
  for (const ex of [-0.14, 0.14]) {
    const eye = new THREE.Mesh(new THREE.SphereGeometry(0.055, 12, 12), eyeMat);
    eye.position.set(ex, 1.45, 0.335);
    root.add(eye);
  }

  // Guard hat (brim + crown cylinders)
  const hatMat = new THREE.MeshStandardMaterial({ color: "#1e293b", roughness: 0.45, metalness: 0.5 });
  const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.52, 0.56, 0.08, 24), hatMat);
  brim.position.y = 1.72;
  root.add(brim);

  const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.36, 0.28, 24), hatMat);
  crown.position.y = 1.88;
  root.add(crown);

  // Tree glyph on chest made of thin cylinders (symbolizing Random Forest)
  const glyphMat = new THREE.MeshStandardMaterial({
    color: "#fef08a",
    emissive: "#f59e0b",
    emissiveIntensity: 0.45,
  });
  const glyph = new THREE.Group();
  glyph.position.set(0, 0.62, 0.38);

  const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.52, 10), glyphMat);
  glyph.add(trunk);

  const branchSpecs = [
    { x: -0.14, y: 0.05, zRot: 0.72, len: 0.32 },
    { x: 0.14, y: 0.05, zRot: -0.72, len: 0.32 },
    { x: -0.12, y: 0.2, zRot: 0.85, len: 0.24 },
    { x: 0.12, y: 0.2, zRot: -0.85, len: 0.24 },
  ];
  for (const b of branchSpecs) {
    const br = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, b.len, 8), glyphMat);
    br.position.set(b.x, b.y, 0);
    br.rotation.z = b.zRot;
    glyph.add(br);
  }
  root.add(glyph);

  // Siren light dome on top of hat
  const sirenMat = new THREE.MeshStandardMaterial({
    color: "#fde68a",
    emissive: "#f59e0b",
    emissiveIntensity: 0.25,
    roughness: 0.2,
  });
  const siren = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 16), sirenMat);
  siren.position.y = 2.1;
  root.add(siren);

  const sirenLight = new THREE.PointLight("#ef4444", 0, 8);
  sirenLight.position.set(0, 2.35, 0.3);
  root.add(sirenLight);

  const fraudStamp = buildStampSprite("fraud");
  fraudStamp.position.set(0, 2.85, 0);
  root.add(fraudStamp);

  const clearedStamp = buildStampSprite("normal");
  clearedStamp.position.set(0, 2.85, 0);
  root.add(clearedStamp);

  // Register meshes for Raycaster hover
  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.userData.guardKey = "a";
      hoverTargets.push(obj);
    }
  });

  return {
    root,
    bodyMat,
    eyeMat,
    sirenMat,
    sirenLight,
    fraudStamp,
    clearedStamp,
    anchorLocal: new THREE.Vector3(0, 1.1, 0.5),
  };
}

// =============================================================================
// 6. Guard B ("The Neural Sentinel", cyan, LSTM + GRU stacking)
// =============================================================================
function buildGuardB() {
  const root = new THREE.Group();
  root.position.set(GUARD_X, MIN_PILLAR_HEIGHT + 0.22, 0);
  root.rotation.y = -Math.PI / 2;
  arenaGroup.add(root);

  // Glowing central core sphere (symmetric from every angle)
  const coreMat = new THREE.MeshStandardMaterial({
    color: "#22d3ee",
    emissive: "#06b6d4",
    emissiveIntensity: 0.55,
    metalness: 0.5,
    roughness: 0.2,
  });
  const core = new THREE.Mesh(new THREE.SphereGeometry(0.56, 32, 32), coreMat);
  core.position.y = 1.08;
  core.castShadow = true;
  root.add(core);

  // Equatorial accent ring + symmetric bottom emitter for full 360° silhouette
  const equatorRing = new THREE.Mesh(
    new THREE.TorusGeometry(0.72, 0.025, 12, 48),
    new THREE.MeshBasicMaterial({ color: "#a5f3fc", transparent: true, opacity: 0.65 })
  );
  equatorRing.rotation.x = Math.PI / 2;
  equatorRing.position.y = 1.08;
  root.add(equatorRing);

  const lowerNode = new THREE.Mesh(
    new THREE.SphereGeometry(0.14, 16, 16),
    new THREE.MeshStandardMaterial({
      color: "#cffafe",
      emissive: "#06b6d4",
      emissiveIntensity: 0.5,
      roughness: 0.2,
    })
  );
  lowerNode.position.y = 0.14;
  root.add(lowerNode);

  // Ring 1 (LSTM representation) + small node spheres
  const ringMat1 = new THREE.MeshStandardMaterial({
    color: "#67e8f9",
    emissive: "#0891b2",
    emissiveIntensity: 0.5,
    metalness: 0.7,
    roughness: 0.2,
  });
  const ring1 = new THREE.Group();
  ring1.position.y = 1.08;
  ring1.add(new THREE.Mesh(new THREE.TorusGeometry(0.88, 0.048, 16, 48), ringMat1));
  const nodeMat = new THREE.MeshBasicMaterial({ color: "#e0f2fe" });
  for (let i = 0; i < 4; i++) {
    const a = (i * Math.PI) / 2;
    const node = new THREE.Mesh(new THREE.SphereGeometry(0.085, 14, 14), nodeMat);
    node.position.set(Math.cos(a) * 0.88, Math.sin(a) * 0.88, 0);
    ring1.add(node);
  }
  root.add(ring1);

  // Ring 2 (GRU representation) tilted orthogonally + node spheres
  const ringMat2 = new THREE.MeshStandardMaterial({
    color: "#38bdf8",
    emissive: "#0284c7",
    emissiveIntensity: 0.45,
    metalness: 0.7,
    roughness: 0.2,
  });
  const ring2 = new THREE.Group();
  ring2.position.y = 1.08;
  ring2.rotation.x = Math.PI / 2.2;
  ring2.add(new THREE.Mesh(new THREE.TorusGeometry(1.06, 0.04, 16, 48), ringMat2));
  for (let i = 0; i < 4; i++) {
    const a = (i * Math.PI) / 2 + Math.PI / 4;
    const node = new THREE.Mesh(new THREE.SphereGeometry(0.075, 14, 14), nodeMat);
    node.position.set(Math.cos(a) * 1.06, Math.sin(a) * 1.06, 0);
    ring2.add(node);
  }
  root.add(ring2);

  // Siren beacon atop sentinel
  const sirenMat = new THREE.MeshStandardMaterial({
    color: "#cffafe",
    emissive: "#06b6d4",
    emissiveIntensity: 0.3,
    roughness: 0.2,
  });
  const siren = new THREE.Mesh(new THREE.SphereGeometry(0.14, 16, 16), sirenMat);
  siren.position.y = 2.08;
  root.add(siren);

  const sirenLight = new THREE.PointLight("#ef4444", 0, 8);
  sirenLight.position.set(0, 2.35, 0.3);
  root.add(sirenLight);

  const fraudStamp = buildStampSprite("fraud");
  fraudStamp.position.set(0, 2.85, 0);
  root.add(fraudStamp);

  const clearedStamp = buildStampSprite("normal");
  clearedStamp.position.set(0, 2.85, 0);
  root.add(clearedStamp);

  root.traverse((obj) => {
    if (obj.isMesh) {
      obj.userData.guardKey = "b";
      hoverTargets.push(obj);
    }
  });

  return {
    root,
    coreMat,
    ring1,
    ring2,
    ringMat1,
    ringMat2,
    sirenMat,
    sirenLight,
    fraudStamp,
    clearedStamp,
    anchorLocal: new THREE.Vector3(0, 1.08, 0.4),
  };
}

// =============================================================================
// 7. Credit Card with Dynamic CanvasTexture
// =============================================================================
function makeRoundedRectShape(w, h, r) {
  const s = new THREE.Shape();
  const x = -w / 2;
  const y = -h / 2;
  s.moveTo(x + r, y);
  s.lineTo(x + w - r, y);
  s.quadraticCurveTo(x + w, y, x + w, y + r);
  s.lineTo(x + w, y + h - r);
  s.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  s.lineTo(x + r, y + h);
  s.quadraticCurveTo(x, y + h, x, y + h - r);
  s.lineTo(x, y + r);
  s.quadraticCurveTo(x, y, x + r, y);
  return s;
}

function updateCardTexture({ amount = null, masked = "•••• •••• •••• 4242", tag = "READY" } = {}) {
  const ctx = cardCtx;
  const w = cardCanvas.width;
  const h = cardCanvas.height;
  const grad = ctx.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, "#1e293b");
  grad.addColorStop(0.55, "#0f172a");
  grad.addColorStop(1, "#1e1b4b");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Subtle decorative wave stripe
  ctx.strokeStyle = "rgba(56, 189, 248, 0.25)";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.arc(w * 0.85, h * 0.25, 130, 0, Math.PI * 2);
  ctx.stroke();

  // EMV gold chip
  ctx.fillStyle = "#eab308";
  ctx.strokeStyle = "#854d0e";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(42, 88, 76, 56, 10);
  ctx.fill();
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(42, 116);
  ctx.lineTo(118, 116);
  ctx.moveTo(80, 88);
  ctx.lineTo(80, 144);
  ctx.stroke();

  // Header & badge
  ctx.fillStyle = "#94a3b8";
  ctx.font = "700 22px Inter, Segoe UI, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText("ARENA PAY", 42, 52);

  ctx.textAlign = "right";
  ctx.fillStyle = tag === "FRAUD TEST" ? "#fca5a5" : tag === "NORMAL TEST" ? "#bae6fd" : "#cbd5e1";
  ctx.font = "700 20px ui-monospace, monospace";
  ctx.fillText(tag, w - 38, 52);

  // Masked card number
  ctx.textAlign = "left";
  ctx.fillStyle = "#f8fafc";
  ctx.font = "700 34px ui-monospace, Consolas, monospace";
  ctx.fillText(masked, 42, 198);

  // Amount readout
  ctx.fillStyle = "#94a3b8";
  ctx.font = "600 18px Inter, Segoe UI, sans-serif";
  ctx.fillText("TRANSACTION AMOUNT", 42, 248);

  ctx.fillStyle = "#38bdf8";
  ctx.font = "800 42px Inter, Segoe UI, sans-serif";
  ctx.fillText(amount === null ? "$—" : `$${Number(amount).toFixed(2)}`, 42, 294);

  cardTexture.needsUpdate = true;
}

function buildCard() {
  cardGroup = new THREE.Group();
  cardGroup.position.set(0, 1.95, 0);

  cardCanvas = document.createElement("canvas");
  cardCanvas.width = 512;
  cardCanvas.height = 324;
  cardCtx = cardCanvas.getContext("2d");
  cardTexture = new THREE.CanvasTexture(cardCanvas);
  cardTexture.colorSpace = THREE.SRGBColorSpace;
  updateCardTexture();

  // Rounded box body extruded from a rounded rectangle shape
  const shape = makeRoundedRectShape(1.85, 1.16, 0.1);
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: 0.06,
    bevelEnabled: true,
    bevelThickness: 0.015,
    bevelSize: 0.015,
    bevelSegments: 3,
  });
  geo.center();

  const bodyMat = new THREE.MeshStandardMaterial({
    color: "#334155",
    metalness: 0.72,
    roughness: 0.25,
  });
  const cardMesh = new THREE.Mesh(geo, bodyMat);
  cardMesh.castShadow = true;
  cardGroup.add(cardMesh);

  // Front & back face planes with CanvasTexture
  const faceGeo = new THREE.PlaneGeometry(1.78, 1.1);
  const faceMat = new THREE.MeshBasicMaterial({ map: cardTexture });
  const frontFace = new THREE.Mesh(faceGeo, faceMat);
  frontFace.position.z = 0.048;
  cardGroup.add(frontFace);

  const backFace = new THREE.Mesh(faceGeo, faceMat);
  backFace.position.z = -0.048;
  backFace.rotation.y = Math.PI;
  cardGroup.add(backFace);

  arenaGroup.add(cardGroup);
}

// =============================================================================
// 8. Scan Beams & Disagreement Sparks
// =============================================================================
function buildScanBeams() {
  const makeBeam = (hex) => {
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(),
      new THREE.Vector3(),
    ]);
    const mat = new THREE.LineBasicMaterial({
      color: hex,
      transparent: true,
      opacity: 0.9,
    });
    const line = new THREE.Line(geo, mat);
    line.visible = false;
    arenaGroup.add(line);
    return line;
  };
  scanBeamA = makeBeam("#f59e0b");
  scanBeamB = makeBeam("#22d3ee");
}

function updateBeamPositions() {
  if (!scanBeamA.visible && !scanBeamB.visible) return;
  const cardPos = cardGroup.position.clone();
  const posA = arenaGroup.worldToLocal(
    guardAObj.anchorLocal.clone().applyMatrix4(guardAObj.root.matrixWorld)
  );
  const posB = arenaGroup.worldToLocal(
    guardBObj.anchorLocal.clone().applyMatrix4(guardBObj.root.matrixWorld)
  );
  scanBeamA.geometry.setFromPoints([cardPos, posA]);
  scanBeamB.geometry.setFromPoints([cardPos, posB]);
}

function buildSplitSparks() {
  const count = 90;
  const pos = new Float32Array(count * 3);
  const vel = new Float32Array(count * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const mat = new THREE.PointsMaterial({
    color: "#fde047",
    size: 0.14,
    transparent: true,
    opacity: 0,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  splitSparks = new THREE.Points(geo, mat);
  splitSparks.userData.vel = vel;
  arenaGroup.add(splitSparks);
}

function triggerSplitSparks() {
  const pos = splitSparks.geometry.attributes.position.array;
  const vel = splitSparks.userData.vel;
  for (let i = 0; i < pos.length / 3; i++) {
    // Spawn sparks along the arc between Guard A and Guard B
    pos[i * 3] = (Math.random() - 0.5) * 4.2;
    pos[i * 3 + 1] = 2.0 + (Math.random() - 0.5) * 1.4;
    pos[i * 3 + 2] = (Math.random() - 0.5) * 1.2;
    vel[i * 3] = (Math.random() - 0.5) * 2.8;
    vel[i * 3 + 1] = Math.random() * 2.4 + 0.3;
    vel[i * 3 + 2] = (Math.random() - 0.5) * 2.4;
  }
  splitSparks.geometry.attributes.position.needsUpdate = true;
  appState.sparkLife = 1.6;
}

// =============================================================================
// 9. Verdict State Machine & Visual Feedback
// =============================================================================
function colorForProb(prob, idleHex) {
  if (prob === null) return new THREE.Color(idleHex);
  const t = Math.max(0, Math.min(1, prob));
  const cLow = new THREE.Color("#38bdf8");
  const cMid = new THREE.Color("#f59e0b");
  const cHigh = new THREE.Color("#ef4444");
  if (t < 0.5) return cLow.clone().lerp(cMid, t * 2);
  return cMid.clone().lerp(cHigh, (t - 0.5) * 2);
}

function setVerdict(apiResult, trueLabel = null) {
  const { model_a: ma, model_b: mb } = apiResult;

  const updateOne = (gState, gObj, pObj, data, idleHex) => {
    const isFraud = data.label === "Fraud";
    gState.probability = data.fraud_probability;
    gState.label = data.label;
    gState.inferenceMs = data.inference_ms;
    gState.baseProbs = data.base_probabilities || null;
    gState.targetHeight = Math.max(MIN_PILLAR_HEIGHT, data.fraud_probability * MAX_PILLAR_HEIGHT);
    gState.targetColor = colorForProb(data.fraud_probability, idleHex);
    gState.verdict = isFraud ? "fraud" : "normal";

    gObj.fraudStamp.visible = isFraud;
    gObj.clearedStamp.visible = !isFraud;
    if (!isFraud) {
      gObj.sirenLight.intensity = 0;
    }
    updatePillarLabel(pObj, gState);
  };

  updateOne(appState.guards.a, guardAObj, pillarA, ma, "#f59e0b");
  updateOne(appState.guards.b, guardBObj, pillarB, mb, "#22d3ee");

  // Trigger camera shake if either guard yells FRAUD (respecting prefers-reduced-motion)
  if (!prefersReducedMotion && (ma.label === "Fraud" || mb.label === "Fraud")) {
    appState.cameraShake = 0.24;
  }

  // Detect disagreement between guards ("Split verdict")
  const split = ma.label !== mb.label;
  appState.splitActive = split;
  splitBanner.classList.toggle("hidden", !split);
  if (split) {
    triggerSplitSparks();
    if (trueLabel === 0 || trueLabel === 1) {
      const aCorrect = (ma.label === "Fraud" ? 1 : 0) === trueLabel;
      const bCorrect = (mb.label === "Fraud" ? 1 : 0) === trueLabel;
      if (!aCorrect) appState.guards.a.wobble = 2.0;
      if (!bCorrect) appState.guards.b.wobble = 2.0;
    } else {
      appState.guards.a.wobble = 1.4;
      appState.guards.b.wobble = 1.4;
    }
  } else {
    appState.guards.a.wobble = 0;
    appState.guards.b.wobble = 0;
  }

  // Update API badges
  updateApiBadge();
}

function updateApiBadge() {
  const st = getApiState();
  if (st.mode === "browser") {
    apiBadge.textContent = "Models: Live (CPU)";
  } else if (st.mode === "worker") {
    apiBadge.textContent = "API: Live";
  } else {
    apiBadge.textContent = "API: Local Gradio";
  }
  apiBadge.classList.toggle("ok", !st.lastError && !st.usingFallback);
  apiBadge.classList.toggle("err", Boolean(st.lastError) && !st.usingFallback && !st.samplesFallback);
  fallbackBadge.classList.toggle("hidden", !st.usingFallback);
  if (st.usingFallback) {
    fallbackBadge.textContent = "Fallback mode";
  }
}

function setLoading(active, msg = "Scanning transaction…") {
  appState.scanning = active;
  scanBeamA.visible = active;
  scanBeamB.visible = active;
  loadingOverlay.classList.toggle("hidden", !active);
  loadingText.textContent = msg;
  btnThrowFraud.disabled = active && !appState.beltRunning;
  btnThrowNormal.disabled = active && !appState.beltRunning;
  btnAnalyze.disabled = active && !appState.beltRunning;
}

function showError(msg, retryFn = null) {
  errorText.textContent = msg;
  appState.lastRetryAction = retryFn;
  errorBanner.classList.remove("hidden");
  updateApiBadge();
}

function clearError() {
  errorBanner.classList.add("hidden");
  errorText.textContent = "";
  appState.lastRetryAction = null;
}

// =============================================================================
// 10. Card Throwing, Paste Analysis & Heist Belt Mode
// =============================================================================
async function ensureSamples() {
  if (!appState.samplesCache) {
    appState.samplesCache = await getSamples({
      onStatus: (m) => {
        loadingText.textContent = m;
      },
    });
    updateApiBadge();
  }
  return appState.samplesCache;
}

function maskedNumberFromId(idStr) {
  let hash = 1000;
  for (let i = 0; i < idStr.length; i++) hash = (hash * 31 + idStr.charCodeAt(i)) % 9000 + 1000;
  return `•••• •••• •••• ${String(hash).slice(0, 4)}`;
}

async function scoreCard(cardObj, animMode = "throw") {
  clearError();
  appState.lastCard = cardObj;
  appState.cardAnim.mode = animMode;
  appState.cardAnim.progress = 0;

  const tag =
    cardObj.true_label === 1
      ? "FRAUD TEST"
      : cardObj.true_label === 0
      ? "NORMAL TEST"
      : "CUSTOM";
  updateCardTexture({
    amount: cardObj.amount,
    masked: maskedNumberFromId(cardObj.id || "custom"),
    tag,
  });

  cardStatus.textContent =
    `${cardObj.id} | Amount=$${Number(cardObj.amount).toFixed(2)} | ` +
    `True: ${cardObj.true_label === 1 ? "Fraud" : cardObj.true_label === 0 ? "Normal" : "Unknown"} | ` +
    `Threshold: ${appState.threshold.toFixed(2)}`;

  setLoading(true, "Scanning card with both models…");
  try {
    const res = await predict(cardObj.features, appState.threshold, {
      onStatus: (m) => {
        loadingText.textContent = m;
      },
    });
    setVerdict(res, cardObj.true_label);
    return res;
  } catch (err) {
    showError(err.message, () => scoreCard(cardObj, animMode));
    return null;
  } finally {
    setLoading(false);
  }
}

async function throwCard(kind) {
  if (appState.beltRunning) return;
  clearError();
  setLoading(true, `Loading random ${kind} card…`);
  try {
    const samples = await ensureSamples();
    const list = kind === "fraud" ? samples.fraud : samples.normal;
    if (!list || !list.length) throw new Error(`No ${kind} samples available.`);
    const pick = list[Math.floor(Math.random() * list.length)];
    await scoreCard(pick, "throw");
  } catch (err) {
    setLoading(false);
    showError(err.message, () => throwCard(kind));
  }
}

function parseCustomFeatures(text) {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("Paste 30 raw numeric values first.");
  let values;
  if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
    const parsed = JSON.parse(trimmed);
    values = Array.isArray(parsed) ? parsed : parsed.features;
  } else {
    values = trimmed
      .split(/[\s,;]+/)
      .filter(Boolean)
      .map(Number);
  }
  if (!Array.isArray(values) || values.length !== 30) {
    throw new Error(`Expected 30 numbers, got ${Array.isArray(values) ? values.length : 0}.`);
  }
  const nums = values.map(Number);
  if (nums.some((n) => !Number.isFinite(n))) {
    throw new Error("All 30 entries must be finite numbers.");
  }
  return nums;
}

function shuffle(arr) {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

async function runHeistBelt() {
  if (appState.beltRunning) return;
  clearError();
  appState.beltRunning = true;
  appState.beltStopRequested = false;

  btnHeistStart.classList.add("hidden");
  btnHeistStop.classList.remove("hidden");
  btnThrowFraud.disabled = true;
  btnThrowNormal.disabled = true;
  btnAnalyze.disabled = true;
  scoreboardEl.classList.remove("hidden");
  conveyorGroup.visible = true;

  const scores = {
    a: { tp: 0, fn: 0, fp: 0 },
    b: { tp: 0, fn: 0, fp: 0 },
  };
  const renderScores = (idx, total) => {
    beltProgressEl.textContent = `${idx} / ${total}`;
    scoreATp.textContent = scores.a.tp;
    scoreAFn.textContent = scores.a.fn;
    scoreAFp.textContent = scores.a.fp;
    scoreBTp.textContent = scores.b.tp;
    scoreBFn.textContent = scores.b.fn;
    scoreBFp.textContent = scores.b.fp;
  };
  renderScores(0, 20);

  try {
    const samples = await ensureSamples();
    const mixed = shuffle([...samples.fraud, ...samples.normal]).slice(0, 20);
    for (let i = 0; i < mixed.length; i++) {
      if (appState.beltStopRequested) break;
      const item = mixed[i];
      const res = await scoreCard(item, "belt");
      if (!res) break; // Stop belt cleanly on API error so user can hit Retry

      const truth = item.true_label;
      for (const [key, m] of [
        ["a", res.model_a],
        ["b", res.model_b],
      ]) {
        const pred = m.label === "Fraud" ? 1 : 0;
        if (truth === 1 && pred === 1) scores[key].tp++;
        else if (truth === 1 && pred === 0) scores[key].fn++;
        else if (truth === 0 && pred === 1) scores[key].fp++;
      }
      renderScores(i + 1, mixed.length);

      // Brief pause between conveyor cards so verdicts are readable
      await new Promise((r) => setTimeout(r, prefersReducedMotion ? 550 : 950));
    }
  } catch (err) {
    showError(err.message, runHeistBelt);
  } finally {
    stopHeistBelt();
  }
}

function stopHeistBelt() {
  appState.beltStopRequested = true;
  appState.beltRunning = false;
  btnHeistStop.classList.add("hidden");
  btnHeistStart.classList.remove("hidden");
  btnThrowFraud.disabled = false;
  btnThrowNormal.disabled = false;
  btnAnalyze.disabled = false;
  conveyorGroup.visible = false;
  appState.cardAnim.mode = "idle";
}

// =============================================================================
// 11. Inspect Mode, Reset View & Raycaster Hover Tooltip
// =============================================================================
function getGuardWorldCenter(key) {
  const gObj = key === "a" ? guardAObj : guardBObj;
  return new THREE.Vector3(0, 1.05, 0).applyMatrix4(gObj.root.matrixWorld);
}

function enterInspectMode(key) {
  appState.inspectGuard = key;
  const g = appState.guards[key];
  const center = getGuardWorldCenter(key);

  // Place camera ~4.2 units away from guard along the current viewing direction
  const offset = camera.position.clone().sub(center);
  if (offset.lengthSq() < 0.01) offset.set(0, 0.8, 1);
  offset.normalize().multiplyScalar(4.2);
  offset.y = Math.max(offset.y, 0.4);

  appState.cameraGoal = {
    target: center,
    pos: center.clone().add(offset),
    resetUp: false,
  };
  inspectBanner.textContent = `Inspecting: ${g.name} — Drag to spin 360° · Esc or click empty space to exit`;
  inspectBanner.classList.remove("hidden");
}

function exitInspectMode() {
  if (!appState.inspectGuard) return;
  appState.inspectGuard = null;
  inspectBanner.classList.add("hidden");
  appState.cameraGoal = {
    target: DEFAULT_CAM_TARGET.clone(),
    pos: DEFAULT_CAM_POS.clone(),
    resetUp: true,
  };
}

function resetView() {
  appState.inspectGuard = null;
  inspectBanner.classList.add("hidden");
  arenaGroup.rotation.y = 0;
  appState.cameraGoal = {
    target: DEFAULT_CAM_TARGET.clone(),
    pos: DEFAULT_CAM_POS.clone(),
    resetUp: true,
  };
}

function syncAutoRotateButton() {
  btnAutoRotate.textContent = `Auto-rotate: ${appState.autoRotate ? "On" : "Off"}`;
  btnAutoRotate.setAttribute("aria-pressed", String(appState.autoRotate));
  btnAutoRotate.classList.toggle("btn-toggle-on", appState.autoRotate);
}

function setupRaycasterTooltip() {
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let downX = 0;
  let downY = 0;

  renderer.domElement.addEventListener("pointerdown", (ev) => {
    if (ev.button === 0) {
      downX = ev.clientX;
      downY = ev.clientY;
    }
  });

  renderer.domElement.addEventListener("pointerup", (ev) => {
    if (ev.button !== 0) return;
    // Ignore drags (camera rotation/pan) — only treat short clicks as inspect selection
    if (Math.hypot(ev.clientX - downX, ev.clientY - downY) >= 6) return;

    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    const hits = raycaster.intersectObjects(hoverTargets, false);
    if (hits.length > 0) {
      enterInspectMode(hits[0].object.userData.guardKey);
    } else if (appState.inspectGuard) {
      exitInspectMode();
    }
  });

  arenaContainer.addEventListener("pointermove", (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    if (ev.clientY < rect.top || ev.clientY > rect.bottom) {
      tooltipEl.classList.add("hidden");
      appState.hoveredKey = null;
      return;
    }
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    const hits = raycaster.intersectObjects(hoverTargets, false);
    if (!hits.length) {
      tooltipEl.classList.add("hidden");
      appState.hoveredKey = null;
      renderer.domElement.style.cursor = "grab";
      return;
    }

    const key = hits[0].object.userData.guardKey;
    appState.hoveredKey = key;
    const g = appState.guards[key];
    const probText = g.probability === null ? "—" : `${(g.probability * 100).toFixed(2)}%`;
    const msText = g.inferenceMs === null ? "—" : `${g.inferenceMs.toFixed(2)} ms`;
    const baseLine =
      key === "b" && g.baseProbs
        ? `<div>LSTM: <strong>${(g.baseProbs.lstm * 100).toFixed(2)}%</strong> · GRU: <strong>${(
            g.baseProbs.gru * 100
          ).toFixed(2)}%</strong></div>`
        : "";

    tooltipEl.innerHTML =
      `<strong>${g.name}</strong>` +
      `<div>${g.paper}</div>` +
      `<div>Model: ${g.modelName}</div>` +
      `<div>Fraud Prob: <strong>${probText}</strong> (${g.label || "Not scanned"})</div>` +
      `<div>Inference: <strong>${msText}</strong></div>` +
      baseLine +
      `<div style="opacity:0.7;margin-top:2px;">Click to inspect 360°</div>`;

    const containerRect = arenaContainer.getBoundingClientRect();
    const x = Math.min(Math.max(ev.clientX - containerRect.left + 14, 10), containerRect.width - 270);
    const y = Math.min(Math.max(ev.clientY - containerRect.top + 14, 10), containerRect.height - 150);
    tooltipEl.style.left = `${x}px`;
    tooltipEl.style.top = `${y}px`;
    tooltipEl.classList.remove("hidden");
    renderer.domElement.style.cursor = "pointer";
  });

  arenaContainer.addEventListener("pointerleave", () => {
    tooltipEl.classList.add("hidden");
    appState.hoveredKey = null;
  });
}

// =============================================================================
// 12. Comparison Table from metrics.json
// =============================================================================
function fmt(val, d = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(d);
}

function renderComparisonTable() {
  const showAll = chkShowAll.checked;
  const rows = showAll
    ? appState.allMetrics
    : appState.allMetrics.filter((r) => DEPLOYED_IDS.has(r.id));

  metricsTbody.innerHTML = rows
    .map((r) => {
      const isDep = DEPLOYED_IDS.has(r.id);
      const badge = isDep ? `<span class="deployed-tag">DEPLOYED</span>` : "";
      return `<tr class="${isDep ? "deployed-row" : ""}">
        <td><strong>${r.model}</strong>${badge}</td>
        <td>Paper ${r.paper}</td>
        <td>${r.strategy}</td>
        <td class="num">${fmt(r.precision)}</td>
        <td class="num">${fmt(r.recall)}</td>
        <td class="num"><strong>${fmt(r.f1)}</strong></td>
        <td class="num">${fmt(r.specificity)}</td>
        <td class="num">${fmt(r.roc_auc)}</td>
        <td class="num">${fmt(r.pr_auc)}</td>
        <td class="num">${fmt(r.inference_ms_cpu, 4)}</td>
        <td class="num">${r.inference_ms_gpu === null ? "—" : fmt(r.inference_ms_gpu, 4)}</td>
        <td class="num">${fmt(r.model_size_mb, 4)}</td>
      </tr>`;
    })
    .join("");
}

async function loadMetrics() {
  try {
    const resp = await fetch("./metrics.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    appState.allMetrics = data.models || [];
    const meta = data.metadata || {};
    const cfg = meta.paper_b_run_config || {};
    metricsSubtitle.textContent =
      `Untouched 15% test split: ${Number(meta.test_rows || 0).toLocaleString()} rows ` +
      `(${meta.test_fraud || 0} fraud) at threshold ${meta.threshold ?? 0.5} · ` +
      `Paper B trained ${cfg.n_folds ?? "?"} folds × ${cfg.epochs ?? "?"} epochs on ${cfg.device_name || "CUDA"}.`;
    renderComparisonTable();
  } catch (err) {
    metricsSubtitle.textContent = `Could not load metrics.json: ${err.message}`;
  }
}

// =============================================================================
// 13. Animation Loop
// =============================================================================
let prevTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min((now - prevTime) / 1000, 0.08);
  prevTime = now;
  const ease = 1 - Math.exp(-5.0 * dt);
  const speedScale = prefersReducedMotion ? 0.25 : 1.0;

  // Smooth pillar height, color, guard elevation & optional wobble
  const updateGuardVisuals = (gState, gObj, pObj, xBase) => {
    gState.currentHeight = THREE.MathUtils.lerp(gState.currentHeight, gState.targetHeight, ease);
    gState.currentColor.lerp(gState.targetColor, ease);

    pObj.cylinder.scale.y = gState.currentHeight;
    pObj.cylinder.position.y = 0.22 + gState.currentHeight / 2;
    pObj.mat.color.copy(gState.currentColor);
    pObj.mat.emissive.copy(gState.currentColor);
    pObj.mat.emissiveIntensity = appState.hoveredKey === gState.key ? 0.55 : 0.28;

    pObj.threshRing.position.y = 0.22 + appState.threshold * MAX_PILLAR_HEIGHT;
    pObj.cssLabel.position.y = 0.22 + gState.currentHeight * 0.55;

    let wobbleX = 0;
    if (gState.wobble > 0 && !prefersReducedMotion) {
      gState.wobble = Math.max(0, gState.wobble - dt);
      wobbleX = Math.sin(now * 0.04) * 0.14 * gState.wobble;
    }
    pObj.group.position.x = xBase + wobbleX;
    gObj.root.position.set(xBase + wobbleX, 0.22 + gState.currentHeight, 0);

    // Siren blink on FRAUD vs calm blue-white glow on CLEARED
    if (gState.verdict === "fraud") {
      const blink = Math.sin(now * 0.014) > 0;
      gObj.sirenMat.emissive.set(blink ? "#ef4444" : "#7f1d1d");
      gObj.sirenMat.emissiveIntensity = blink ? 1.8 : 0.2;
      gObj.sirenLight.intensity = blink ? 16 : 2;
    } else if (gState.verdict === "normal") {
      gObj.sirenMat.emissive.set("#bae6fd");
      gObj.sirenMat.emissiveIntensity = 0.7;
      gObj.sirenLight.color.set("#bae6fd");
      gObj.sirenLight.intensity = 3;
    } else {
      gObj.sirenLight.intensity = 0;
    }
  };

  updateGuardVisuals(appState.guards.a, guardAObj, pillarA, -GUARD_X);
  updateGuardVisuals(appState.guards.b, guardBObj, pillarB, GUARD_X);

  // Rotate Neural Sentinel rings
  guardBObj.ring1.rotation.z += dt * 0.8 * speedScale;
  guardBObj.ring1.rotation.x = Math.sin(now * 0.0008 * speedScale) * 0.45;
  guardBObj.ring2.rotation.y -= dt * 1.05 * speedScale;

  // Card hover, throw arc, and Heist Belt roll
  if (appState.cardAnim.mode === "throw" && appState.cardAnim.progress < 1) {
    appState.cardAnim.progress = Math.min(1, appState.cardAnim.progress + dt * 2.2);
    const t = appState.cardAnim.progress;
    const easeOut = 1 - Math.pow(1 - t, 3);
    cardGroup.position.set(0, 1.95 + Math.sin(t * Math.PI) * 1.65, THREE.MathUtils.lerp(5.8, 0, easeOut));
    cardGroup.rotation.y = (1 - easeOut) * Math.PI * 2;
  } else if (appState.cardAnim.mode === "belt") {
    appState.cardAnim.progress = Math.min(1, appState.cardAnim.progress + dt * 1.4);
    const t = appState.cardAnim.progress;
    cardGroup.position.set(0, 0.95 + Math.sin(now * 0.004) * 0.06, THREE.MathUtils.lerp(-5.2, 0, t));
    cardGroup.rotation.y += dt * 0.9 * speedScale;
    for (const slat of conveyorStripes) {
      slat.position.z += dt * 2.2 * speedScale;
      if (slat.position.z > 6.0) slat.position.z = -6.0;
    }
  } else {
    cardGroup.position.set(0, 1.95 + Math.sin(now * 0.0022 * speedScale) * 0.14, 0);
    cardGroup.rotation.y += dt * 0.45 * speedScale;
  }

  // Pulsing scan beams while loading
  if (appState.scanning) {
    const pulse = 0.35 + 0.65 * Math.abs(Math.sin(now * 0.012));
    scanBeamA.material.opacity = pulse;
    scanBeamB.material.opacity = pulse;
    updateBeamPositions();
  }

  // Disagreement sparks between guards
  if (appState.sparkLife > 0) {
    appState.sparkLife = Math.max(0, appState.sparkLife - dt);
    splitSparks.material.opacity = Math.min(1, appState.sparkLife);
    const pos = splitSparks.geometry.attributes.position.array;
    const vel = splitSparks.userData.vel;
    for (let i = 0; i < pos.length / 3; i++) {
      pos[i * 3] += vel[i * 3] * dt;
      pos[i * 3 + 1] += vel[i * 3 + 1] * dt;
      pos[i * 3 + 2] += vel[i * 3 + 2] * dt;
      vel[i * 3 + 1] -= 4.2 * dt; // subtle gravity
    }
    splitSparks.geometry.attributes.position.needsUpdate = true;
  } else {
    splitSparks.material.opacity = 0;
  }

  // Ambient dust drift
  const dPos = dustPoints.geometry.attributes.position.array;
  const dVel = dustPoints.userData.speeds;
  for (let i = 0; i < dVel.length; i++) {
    dPos[i * 3 + 1] += dVel[i] * speedScale;
    if (dPos[i * 3 + 1] > 8.4) dPos[i * 3 + 1] = 0.3;
  }
  dustPoints.geometry.attributes.position.needsUpdate = true;

  // Auto-rotate the whole arena group when enabled (paused during Inspect Mode)
  if (appState.autoRotate && !appState.inspectGuard && !prefersReducedMotion) {
    arenaGroup.rotation.y += dt * 0.22;
  }

  // Smooth fly-to transition for Inspect Mode / Reset view
  if (appState.cameraGoal) {
    const camEase = 1 - Math.exp(-6.0 * dt);
    camera.position.lerp(appState.cameraGoal.pos, camEase);
    controls.target.lerp(appState.cameraGoal.target, camEase);
    if (appState.cameraGoal.resetUp) {
      camera.up.lerp(new THREE.Vector3(0, 1, 0), camEase);
    }
    if (
      camera.position.distanceTo(appState.cameraGoal.pos) < 0.04 &&
      controls.target.distanceTo(appState.cameraGoal.target) < 0.04
    ) {
      appState.cameraGoal = null;
    }
  } else if (appState.cameraShake > 0 && !prefersReducedMotion) {
    // Brief camera shake on fraud verdict (disabled when prefers-reduced-motion)
    appState.cameraShake = Math.max(0, appState.cameraShake - dt);
    const baseT = appState.inspectGuard
      ? getGuardWorldCenter(appState.inspectGuard)
      : baseCameraTarget;
    controls.target.set(
      baseT.x + (Math.random() - 0.5) * appState.cameraShake * 0.6,
      baseT.y + (Math.random() - 0.5) * appState.cameraShake * 0.4,
      baseT.z
    );
  }

  controls.update();
  renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}

// =============================================================================
// Event Bindings & Bootstrap
// =============================================================================
function bindUI() {
  btnThrowFraud.addEventListener("click", () => throwCard("fraud"));
  btnThrowNormal.addEventListener("click", () => throwCard("normal"));

  btnTogglePaste.addEventListener("click", () => {
    const isHidden = pasteDrawer.classList.toggle("hidden");
    btnTogglePaste.setAttribute("aria-expanded", String(!isHidden));
    if (!isHidden) featuresTextarea.focus();
  });

  btnAnalyze.addEventListener("click", async () => {
    clearError();
    try {
      const features = parseCustomFeatures(featuresTextarea.value);
      await scoreCard(
        { id: "custom_tx", true_label: null, amount: features[29], time: features[0], features },
        "throw"
      );
    } catch (err) {
      showError(err.message);
    }
  });

  btnHeistStart.addEventListener("click", runHeistBelt);
  btnHeistStop.addEventListener("click", stopHeistBelt);

  btnResetView.addEventListener("click", resetView);
  btnAutoRotate.addEventListener("click", () => {
    appState.autoRotate = !appState.autoRotate;
    syncAutoRotateButton();
  });
  syncAutoRotateButton();

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && appState.inspectGuard) {
      exitInspectMode();
    }
  });

  btnRetry.addEventListener("click", () => {
    const fn = appState.lastRetryAction;
    clearError();
    if (fn) fn();
  });

  let sliderTimer = null;
  strictnessSlider.addEventListener("input", () => {
    appState.threshold = Number(strictnessSlider.value);
    strictnessValue.textContent = appState.threshold.toFixed(2);
    if (appState.lastCard && !appState.beltRunning) {
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(() => scoreCard(appState.lastCard, "idle"), 200);
    }
  });

  chkShowAll.addEventListener("change", renderComparisonTable);
}

updateApiBadge();
bindUI();
loadMetrics();
try {
  initScene();
  buildDustParticles();
  buildConveyorBelt();
  pillarA = buildPillar(-GUARD_X, "#f59e0b", appState.guards.a);
  pillarB = buildPillar(GUARD_X, "#22d3ee", appState.guards.b);
  guardAObj = buildGuardA();
  guardBObj = buildGuardB();
  buildCard();
  buildScanBeams();
  buildSplitSparks();
  setupRaycasterTooltip();
  requestAnimationFrame(animate);
} catch (err) {
  showError(`3D WebGL init failed: ${err.message}`);
}
