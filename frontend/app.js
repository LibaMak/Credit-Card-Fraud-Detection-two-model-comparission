/**
 * Banque Européenne 3D — 100% Human Staff & Walking Customer Transactions
 *
 * Refinements:
 *   1. ZERO robots & ZERO cloned GLB T-pose bugs — 100% articulated diverse
 *      3D human staff & customers built with unique painted human faces,
 *      6 distinct hairstyles, tailored European bank outfits, and smooth
 *      seated / idle / walk / run limb animation.
 *   2. NO "Enter Bank Lobby" button — click the brass-and-glass entrance doors
 *      directly to swing them wide open and glide inside the marble lobby!
 *   3. 3 SEATED Human Receptionists in mahogany & leather executive chairs
 *      behind the marble counter (Officer A · Head Manager · Analyst B).
 *   4. WALKING Human Customers represent transactions (NOT floating cards!):
 *      each customer walks down one of 3 velvet-roped lanes with a credit card
 *      in hand + live overhead $Amount badge, queues politely without overlap!
 *   5. STRICT Collision-Free Waypoint Floorplan:
 *      - Counter footprint  : x ∈ [-4.6, +4.6], z ∈ [-2.0, -0.70]
 *      - Velvet stanchions  : x = -4.25,-1.42,+1.42,+4.25, z ∈ [1.8, 4.8]
 *      - Front cross-aisle  : z ∈ [0.1, 1.5]
 *      - Left exit/review   : x = -5.7 (clear of ropes & counter!)
 *      - Right security lane: x = +5.7 (clear to Security Detention Door!)
 */

import * as THREE from "three";
import { TrackballControls } from "three/addons/controls/TrackballControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { getApiState, getSamples, predict } from "./api.js";

// =============================================================================
// Constants & Collision-Free Floorplan Coordinates
// =============================================================================
const LANE_X = [-2.85, 0.0, 2.85];
const COUNTER_Z = -1.35;          // Counter depth z ∈ [-2.0, -0.70]
const CHAIR_Z = -2.62;
const STAFF_Z = -2.42;            // Seated well behind counter back edge (-2.0)
const COUNTER_STOP_Z = 0.25;      // Customer politely stops in front of counter
const CROSS_AISLE_Z = 1.05;       // Open walkway between stanchions (1.8) & counter
const LEFT_CORRIDOR_X = -5.45;    // Exit & Manager Review corridor (clear of ropes)
const RIGHT_CORRIDOR_X = 5.7;     // Security Holding corridor (clear of ropes)
const CUSTOMER_SPAWN_Z = 11.4;    // Spawns outside on cobblestone plaza
const QUEUE_SPACING = 1.15;
const REAR_WALL_Z = -6.62;
const FACADE_Z = 9.2;

const EXTERIOR_CAM_POS = new THREE.Vector3(0, 3.85, 22.8);
const EXTERIOR_CAM_TARGET = new THREE.Vector3(0, 3.25, 9.2);
const LOBBY_CAM_POS = new THREE.Vector3(0, 4.2, 7.7);
const LOBBY_CAM_TARGET = new THREE.Vector3(0, 1.45, -2.0);

const GUARD_HOME = new THREE.Vector3(RIGHT_CORRIDOR_X, 0, -4.3);
const GUARD_SPLIT = new THREE.Vector3(RIGHT_CORRIDOR_X, 0, -1.2);
const DETENTION_DOOR_POS = new THREE.Vector3(RIGHT_CORRIDOR_X, 0, -5.55);
const REVIEW_DOOR_POS = new THREE.Vector3(LEFT_CORRIDOR_X, 0, -5.55);

// Physical AABB Obstacles so NO human ever clips through desks, stanchions, or columns
const LOBBY_OBSTACLES = [
  { minX: -4.85, maxX: 4.85, minZ: -2.2, maxZ: -0.45 }, // Reception counter
  ...[-4.25, -1.42, 1.42, 4.25].map((rx) => ({ minX: rx - 0.24, maxX: rx + 0.24, minZ: 1.62, maxZ: 4.98 })), // Velvet stanchions
  ...[[-7.6, -3.5], [7.6, -3.5], [-7.6, 3.2], [7.6, 3.2]].map(([cx, cz]) => ({ minX: cx - 0.52, maxX: cx + 0.52, minZ: cz - 0.52, maxZ: cz + 0.52 })), // Marble columns
];

const DEPLOYED_IDS = new Set([
  "PaperA_RandomForest_SMOTE",
  "PaperB_Ensemble_SMOTEENN",
]);

const NORMAL_MEDIAN_V1_28 = [
  0.0195, 0.0631, 0.1827, -0.023, -0.054, -0.273, 0.0414,
  0.0226, -0.0489, -0.092, -0.0355, 0.1424, -0.0146, 0.0503,
  0.0496, 0.0657, -0.0645, -0.0028, 0.0037, -0.0629, -0.0294,
  0.0064, -0.0106, 0.0413, 0.0162, -0.0522, 0.0013, 0.0112,
];

const TOP_PCA_SLIDERS = [
  { idx: 17, sliderId: "slider-v17", valueId: "val-v17" },
  { idx: 14, sliderId: "slider-v14", valueId: "val-v14" },
  { idx: 12, sliderId: "slider-v12", valueId: "val-v12" },
  { idx: 10, sliderId: "slider-v10", valueId: "val-v10" },
  { idx: 16, sliderId: "slider-v16", valueId: "val-v16" },
  { idx: 3, sliderId: "slider-v3", valueId: "val-v3" },
];

const BUILDER_PRESETS = {
  normal: { tag: "preset_normal", amount: 45.0, hours: 12.0, v: { 17: -0.06, 14: 0.05, 12: 0.14, 10: -0.09, 16: 0.07, 3: 0.18 } },
  borderline: { tag: "preset_borderline", amount: 220.0, hours: 2.0, v: { 17: -2.2, 14: -3.2, 12: -2.4, 10: -1.8, 16: -1.5, 3: -2.0 } },
  highrisk: { tag: "preset_highrisk", amount: 480.0, hours: 3.5, v: { 17: -5.6, 14: -6.7, 12: -5.7, 10: -4.7, 16: -3.6, 3: -5.3 } },
};

const prefersReducedMotion =
  window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

// DOM refs
const arenaContainer = document.getElementById("arena-container");
const doorHint = document.getElementById("door-hint");
const btnViewToggle = document.getElementById("btn-view-toggle");
const verdictStrip = document.getElementById("verdict-strip");
const liveFeedPanel = document.getElementById("live-feed-panel");

const pillA = document.getElementById("pill-a");
const pillVault = document.getElementById("pill-vault");
const pillB = document.getElementById("pill-b");
const pillFlight = document.getElementById("pill-flight");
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
const btnBurst5 = document.getElementById("btn-burst-5");
const btnStreamToggle = document.getElementById("btn-stream-toggle");
const btnToggleBuilder = document.getElementById("btn-toggle-builder");
const builderDrawer = document.getElementById("builder-drawer");
const btnCloseBuilder = document.getElementById("btn-close-builder");
const btnPresetNormal = document.getElementById("btn-preset-normal");
const btnPresetBorderline = document.getElementById("btn-preset-borderline");
const btnPresetHighRisk = document.getElementById("btn-preset-highrisk");
const btnPresetFromCard = document.getElementById("btn-preset-from-card");
const txAmountInput = document.getElementById("tx-amount");
const txHourSelect = document.getElementById("tx-hour");
const txMinuteInput = document.getElementById("tx-minute");
const txAmPmSelect = document.getElementById("tx-ampm");
const txTimeReadout = document.getElementById("tx-time-readout");
const btnScoreCustom = document.getElementById("btn-score-custom");
const btnTogglePaste = document.getElementById("btn-toggle-paste");
const pasteDrawer = document.getElementById("paste-drawer");
const btnClosePaste = document.getElementById("btn-close-paste");
const featuresTextarea = document.getElementById("features-textarea");
const btnAnalyze = document.getElementById("btn-analyze");
const btnResetView = document.getElementById("btn-reset-view");
const btnAutoRotate = document.getElementById("btn-auto-rotate");
const btnSoundToggle = document.getElementById("btn-sound-toggle");
const btnVoiceToggle = document.getElementById("btn-voice-toggle");
const btnClearStats = document.getElementById("btn-clear-stats");
const strictnessSlider = document.getElementById("strictness-slider");
const strictnessValue = document.getElementById("strictness-value");
const cardStatus = document.getElementById("card-status");

const totalScannedEl = document.getElementById("total-scanned");
const txFeedList = document.getElementById("tx-feed-list");
const scoreATp = document.getElementById("score-a-tp");
const scoreAFn = document.getElementById("score-a-fn");
const scoreAFp = document.getElementById("score-a-fp");
const scoreBTp = document.getElementById("score-b-tp");
const scoreBFn = document.getElementById("score-b-fn");
const scoreBFp = document.getElementById("score-b-fp");

const metricsTbody = document.getElementById("metrics-tbody");
const chkShowAll = document.getElementById("chk-show-all");

// Runtime state
const appState = {
  threshold: 0.5,
  inLobby: false,
  doorsOpenTarget: 0,
  userEntryDoorTimer: 0,
  detentionDoorTarget: 0,
  reviewDoorTarget: 0,
  doorHovered: false,
  streamTimer: null,
  streaming: false,
  samplesCache: null,
  lastCard: null,
  builderBaseV: [...NORMAL_MEDIAN_V1_28],
  lastRetryAction: null,
  allMetrics: [],
  cameraShake: 0,
  fraudFlash: 0,
  clearedFlash: 0,
  splitFlash: 0,
  shutterTargetScale: 0.001,
  autoRotate: false,
  soundEnabled: true,
  voiceEnabled: true,
  inspectKey: null,
  cameraGoal: null,
  nextLane: 0,
  lastSoundAt: 0,
  lastVoiceAt: 0,
  lastVoiceRole: null,
  lastStepSoundAt: 0,
  lastClockSec: -1,
  clockOverrideSec: null,
  clockLastDrawnKey: "",
  wasEntranceOpen: false,
  wasDetentionOpen: false,
  wasReviewOpen: false,
  guardState: "idle", // "idle" | "intercepting" | "arresting" | "escorting_to_door" | "opening_door" | "putting_inside" | "returning" | "patrol"
  guardWaypoints: [],
  guardSpeedMode: "idle", // "idle" | "walk" | "run"
  guardHoldTimer: 0,
  fraudQueue: [],
  activeEscort: null,
  escortHoldTimer: 0,
  stats: { total: 0, a: { tp: 0, fn: 0, fp: 0 }, b: { tp: 0, fn: 0, fp: 0 } },
  feedRows: [],
  staff: {
    model_a: { key: "model_a", name: "Model A", paper: "Jemai et al., IEEE Access 2024", modelName: "RandomForest (SMOTE)", probability: null, displayProb: 0, label: null, inferenceMs: null, baseProbs: null },
    model_b: { key: "model_b", name: "Model B", paper: "Mienye & Sun, IEEE Access 2023", modelName: "LSTM + GRU Stacking (SMOTE-ENN)", probability: null, displayProb: 0, label: null, inferenceMs: null, baseProbs: null },
    a: { key: "a", name: "Arthur", paper: "Desk 1", modelName: "Bank Receptionist", probability: null, label: null, inferenceMs: null, baseProbs: null },
    m: { key: "m", name: "Daniel", paper: "Desk 2", modelName: "Bank Receptionist", probability: null, label: null, inferenceMs: null, baseProbs: null },
    b: { key: "b", name: "Lucas", paper: "Desk 3", modelName: "Bank Receptionist", probability: null, label: null, inferenceMs: null, baseProbs: null },
    g: { key: "g", name: "Marcus", paper: "Security", modelName: "Bank Security Officer", probability: null, label: null, inferenceMs: null, baseProbs: null },
  },
};

// Scene handles
let scene, camera, renderer, composer, labelRenderer, controls, worldGroup;
let useComposer = false;
let doorLeftPivot, doorRightPivot, doorHandleMats = [], entranceHitbox;
let detentionDoorPivot, reviewDoorPivot;
let statusSignCanvas, statusSignCtx, statusSignTex;
let digitalClockCanvas, digitalClockCtx, digitalClockTex;
let alarmBeacons = [], panicBtnMat, counterShieldGroup, counterShieldMat;
let monitorA, monitorB, splitSparks;
const lobbyLabels = [];
const hoverTargets = [];
const deskAnchors = {
  a: new THREE.Vector3(-4.08, 1.50, COUNTER_Z + 0.18),
  b: new THREE.Vector3(4.08, 1.50, COUNTER_Z + 0.18),
};

// Diverse Articulated Human Staff Handles (ZERO robots, ZERO identical clones!)
let guardRoot = null, guardController = null;
const receptionistControllers = [];

// Active walking human customers & VFX pools
const activeCustomers = [];
const activeEffects = [];
const SHARED_CARD_PROP_GEO = new THREE.BoxGeometry(0.12, 0.075, 0.01);
const SHARED_CARD_PROP_MAT = new THREE.MeshStandardMaterial({ color: "#38bdf8", emissive: "#0284c7", emissiveIntensity: 0.4, metalness: 0.65, roughness: 0.25 });
const SHARED_BEAM_GEO = new THREE.CylinderGeometry(0.02, 0.02, 1.0, 8);
const SHARED_RING_GEO = new THREE.TorusGeometry(0.55, 0.04, 10, 32);
const SHARED_SPARK_GEO = new THREE.SphereGeometry(0.055, 6, 6);

// 4 Distinct Male Bank Staff Profiles (Arthur, Daniel, Lucas + Marcus Security)
const STAFF_PROFILES = {
  a: { skin: "#f1c29b", hairColor: "#4a2e1b", hairStyle: "parted", suitColor: "#334155", tieColor: "#d97706", eyeColor: "#2563eb", lipColor: "#c27d70", glasses: true, heightScale: 1.03 },
  m: { skin: "#e0ac82", hairColor: "#1f1916", hairStyle: "pompadour", suitColor: "#3f2e3e", tieColor: "#991b1b", eyeColor: "#3f2a1d", lipColor: "#b57468", facialHair: "stubble", glasses: false, heightScale: 1.01 },
  b: { skin: "#c98f66", hairColor: "#18181b", hairStyle: "short", suitColor: "#1e3a5f", tieColor: "#0891b2", eyeColor: "#29180d", lipColor: "#9c6256", glasses: true, heightScale: 1.02 },
  g: { skin: "#8d5b3c", hairColor: "#141414", hairStyle: "short", suitColor: "#172554", tieColor: "#1e293b", eyeColor: "#1f1714", lipColor: "#75443a", facialHair: "beard", isSecurity: true, heightScale: 1.06 },
};

// 8 Distinct Walking Customer Profiles (cycled so consecutive customers look unique)
const CUSTOMER_PROFILES = [
  { skin: "#f3c9a6", hairColor: "#7c4a21", hairStyle: "wavy", suitColor: "#0f766e", necklace: true, eyeColor: "#3b82f6", lipColor: "#c46d6d", glasses: false, heightScale: 0.97 },
  { skin: "#c68e63", hairColor: "#1c1917", hairStyle: "pompadour", suitColor: "#3f3f46", tieColor: "#0ea5e9", eyeColor: "#27272a", lipColor: "#9a5a4a", facialHair: "stubble", glasses: false, heightScale: 1.04 },
  { skin: "#f5d0b5", hairColor: "#b45309", hairStyle: "bob", suitColor: "#7c2d12", necklace: true, eyeColor: "#15803d", lipColor: "#be636c", glasses: true, heightScale: 0.95 },
  { skin: "#784c32", hairColor: "#111827", hairStyle: "short", suitColor: "#1d4ed8", tieColor: "#f59e0b", eyeColor: "#1f2937", lipColor: "#63382e", glasses: true, heightScale: 1.05 },
  { skin: "#e2b18d", hairColor: "#312018", hairStyle: "bun", suitColor: "#4c1d95", necklace: true, eyeColor: "#4b2e1e", lipColor: "#b55d69", glasses: false, heightScale: 0.96 },
  { skin: "#d69e74", hairColor: "#271c19", hairStyle: "parted", suitColor: "#166534", tieColor: "#e2e8f0", eyeColor: "#362216", lipColor: "#9f5e53", facialHair: "stubble", glasses: false, heightScale: 1.02 },
  { skin: "#f2c6a0", hairColor: "#57534e", hairStyle: "short", suitColor: "#52525b", tieColor: "#991b1b", eyeColor: "#475569", lipColor: "#b8746a", glasses: true, heightScale: 1.01 },
  { skin: "#9c6644", hairColor: "#171717", hairStyle: "wavy", suitColor: "#9d174d", necklace: true, eyeColor: "#29180d", lipColor: "#854549", glasses: false, heightScale: 0.98 },
];

// Audio handles
let audioCtx = null, activeSoundNodes = [], sparkNoiseBuffer = null;
let ambienceSource = null, ambienceGain = null;
let cachedVoices = [];
let speechSeqId = 0, speechDelayTimer = null, activeUtterance = null, activeVoiceOnDone = null;

if ("speechSynthesis" in window) {
  try { window.speechSynthesis.cancel(); } catch { /* ignore */ }
  const refreshVoices = () => {
    try { cachedVoices = window.speechSynthesis.getVoices() || []; } catch { cachedVoices = []; }
  };
  refreshVoices();
  window.speechSynthesis.addEventListener("voiceschanged", refreshVoices);
  window.addEventListener("beforeunload", () => {
    try { window.speechSynthesis.cancel(); } catch { /* ignore */ }
  });
}

// =============================================================================
// Verdict Sound Synthesizer (Web Audio API, zero external assets)
// =============================================================================
function unlockAudio() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!audioCtx) audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    return audioCtx;
  } catch { return null; }
}

function getSparkNoiseBuffer(ctx) {
  if (sparkNoiseBuffer && sparkNoiseBuffer.sampleRate === ctx.sampleRate) return sparkNoiseBuffer;
  const len = Math.floor(ctx.sampleRate * 0.6);
  const buf = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
  sparkNoiseBuffer = buf;
  return buf;
}

function stopVerdictSound() {
  if (!activeSoundNodes.length) return;
  const nodes = activeSoundNodes;
  activeSoundNodes = [];
  for (const e of nodes) {
    try {
      if (e.osc) { e.osc.onended = null; e.osc.stop(); e.osc.disconnect(); }
      if (e.source) { e.source.onended = null; e.source.stop(); e.source.disconnect(); }
      if (e.gain) e.gain.disconnect();
      if (e.filter) e.filter.disconnect();
      if (e.comp) e.comp.disconnect();
      if (e.master) e.master.disconnect();
    } catch { /* ignore */ }
  }
}

function createOutputBus(ctx, now) {
  const comp = ctx.createDynamicsCompressor();
  comp.threshold.setValueAtTime(-12, now);
  comp.knee.setValueAtTime(10, now);
  comp.ratio.setValueAtTime(6, now);
  comp.attack.setValueAtTime(0.003, now);
  comp.release.setValueAtTime(0.12, now);
  const master = ctx.createGain();
  master.gain.setValueAtTime(1.0, now);
  comp.connect(master);
  master.connect(ctx.destination);
  const busEntry = { comp, master };
  activeSoundNodes.push(busEntry);
  return { comp, master, busEntry };
}

function untrack(entry, fn) {
  try { fn(); } catch { /* ignore */ }
  const idx = activeSoundNodes.indexOf(entry);
  if (idx >= 0) activeSoundNodes.splice(idx, 1);
}

function canPlaySound(minGapMs = 240) {
  const now = performance.now();
  if (now - appState.lastSoundAt < minGapMs) return false;
  appState.lastSoundAt = now;
  return true;
}

function playFireAlarm({ compact = false } = {}) {
  if (!appState.soundEnabled || !canPlaySound(compact ? 380 : 120)) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  stopVerdictSound();
  try {
    const now = ctx.currentTime;
    const { comp, master, busEntry } = createOutputBus(ctx, now);
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(5600, now);
    filter.connect(comp);
    const fEntry = { filter };
    activeSoundNodes.push(fEntry);
    const blasts = compact ? [[0.0, 0.16], [0.22, 0.42]] : [[0.0, 0.24], [0.32, 0.56], [0.64, 0.88], [1.02, 1.58]];
    const peakGain = compact ? 0.15 : 0.24;
    const lfo = ctx.createOscillator(), lfoGain = ctx.createGain();
    lfo.type = "sine"; lfo.frequency.setValueAtTime(24, now); lfoGain.gain.setValueAtTime(65, now);
    lfo.connect(lfoGain);
    const lfoEntry = { osc: lfo, gain: lfoGain };
    activeSoundNodes.push(lfoEntry);
    blasts.forEach(([t0, t1], bIdx) => {
      const start = now + t0, end = now + t1, isLast = bIdx === blasts.length - 1;
      const env = ctx.createGain();
      env.gain.setValueAtTime(0.0001, start);
      env.gain.linearRampToValueAtTime(peakGain, start + 0.008);
      env.gain.setValueAtTime(peakGain, end - 0.018);
      env.gain.exponentialRampToValueAtTime(0.0001, end);
      env.connect(filter);
      const ee = { gain: env }; activeSoundNodes.push(ee);
      const layers = [
        { type: "square", f0: 2850, f1: 3050, mix: 0.42, vib: true },
        { type: "sawtooth", f0: 3150, f1: 3150, mix: 0.26, vib: true },
        { type: "sawtooth", f0: 920, f1: 920, mix: 0.32, vib: false },
      ];
      layers.forEach((sp, lIdx) => {
        const osc = ctx.createOscillator(), og = ctx.createGain();
        osc.type = sp.type; osc.frequency.setValueAtTime(sp.f0, start);
        if (sp.f1 !== sp.f0) osc.frequency.linearRampToValueAtTime(sp.f1, end);
        if (sp.vib) lfoGain.connect(osc.frequency);
        og.gain.setValueAtTime(sp.mix, start);
        osc.connect(og); og.connect(env);
        const ne = { osc, gain: og }; activeSoundNodes.push(ne);
        osc.onended = () => {
          untrack(ne, () => { osc.disconnect(); og.disconnect(); });
          if (lIdx === layers.length - 1) untrack(ee, () => env.disconnect());
          if (isLast && lIdx === layers.length - 1) {
            untrack(fEntry, () => filter.disconnect());
            untrack(busEntry, () => { comp.disconnect(); master.disconnect(); });
          }
        };
        osc.start(start); osc.stop(end + 0.02);
      });
    });
    lfo.onended = () => untrack(lfoEntry, () => { lfo.disconnect(); lfoGain.disconnect(); });
    lfo.start(now); lfo.stop(now + blasts[blasts.length - 1][1] + 0.04);
  } catch { /* ignore */ }
}

function playClearedTick({ compact = false } = {}) {
  if (!appState.soundEnabled || !canPlaySound(compact ? 180 : 90)) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    const { comp, master, busEntry } = createOutputBus(ctx, now);
    const pg = compact ? 0.11 : 0.18;
    const notes = [
      { type: "sine", freq: 1046.5, t0: 0.0, t1: 0.08, gain: pg, att: 0.005 },
      { type: "sine", freq: 1568.0, t0: 0.06, t1: 0.28, gain: pg * 0.9, att: 0.007 },
      { type: "triangle", freq: 3136.0, t0: 0.06, t1: 0.22, gain: pg * 0.2, att: 0.005 },
    ];
    notes.forEach((n, i) => {
      const start = now + n.t0, end = now + n.t1;
      const osc = ctx.createOscillator(), env = ctx.createGain();
      osc.type = n.type; osc.frequency.setValueAtTime(n.freq, start);
      env.gain.setValueAtTime(0.0001, start);
      env.gain.linearRampToValueAtTime(n.gain, start + n.att);
      env.gain.exponentialRampToValueAtTime(0.0001, end);
      osc.connect(env); env.connect(comp);
      const entry = { osc, gain: env }; activeSoundNodes.push(entry);
      osc.onended = () => {
        untrack(entry, () => { osc.disconnect(); env.disconnect(); });
        if (i === notes.length - 1) untrack(busEntry, () => { comp.disconnect(); master.disconnect(); });
      };
      osc.start(start); osc.stop(end + 0.02);
    });
  } catch { /* ignore */ }
}

function playClashSound({ compact = false } = {}) {
  if (!appState.soundEnabled || !canPlaySound(compact ? 320 : 120)) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  stopVerdictSound();
  try {
    const now = ctx.currentTime;
    const { comp, master, busEntry } = createOutputBus(ctx, now);
    const cf = ctx.createBiquadFilter(); cf.type = "bandpass"; cf.frequency.setValueAtTime(1200, now); cf.Q.setValueAtTime(1.6, now); cf.connect(comp);
    const cfEntry = { filter: cf }; activeSoundNodes.push(cfEntry);
    const stabs = compact ? [[0.0, 0.25]] : [[0.0, 0.25], [0.28, 0.6]];
    const freqs = [{ type: "sawtooth", f: 440, m: 0.4 }, { type: "square", f: 622.25, m: 0.34 }, { type: "sawtooth", f: 466.16, m: 0.32 }];
    stabs.forEach(([t0, t1]) => {
      const start = now + t0, end = now + t1;
      const env = ctx.createGain(); env.gain.setValueAtTime(0.0001, start); env.gain.linearRampToValueAtTime(compact ? 0.13 : 0.2, start + 0.01); env.gain.exponentialRampToValueAtTime(0.0001, end); env.connect(cf);
      const ee = { gain: env }; activeSoundNodes.push(ee);
      freqs.forEach((sp, i) => {
        const osc = ctx.createOscillator(), og = ctx.createGain();
        osc.type = sp.type; osc.frequency.setValueAtTime(sp.f, start); osc.frequency.exponentialRampToValueAtTime(sp.f * 0.88, end);
        og.gain.setValueAtTime(sp.m, start); osc.connect(og); og.connect(env);
        const ne = { osc, gain: og }; activeSoundNodes.push(ne);
        osc.onended = () => { untrack(ne, () => { osc.disconnect(); og.disconnect(); }); if (i === freqs.length - 1) untrack(ee, () => env.disconnect()); };
        osc.start(start); osc.stop(end + 0.02);
      });
    });
    const sf = ctx.createBiquadFilter(); sf.type = "highpass"; sf.frequency.setValueAtTime(2600, now); sf.connect(comp);
    const sfEntry = { filter: sf }; activeSoundNodes.push(sfEntry);
    const crackles = compact ? [[0.02, 0.1], [0.16, 0.25]] : [[0.02, 0.1], [0.17, 0.26], [0.34, 0.46], [0.52, 0.68]];
    const buf = getSparkNoiseBuffer(ctx);
    crackles.forEach(([t0, t1], idx) => {
      const start = now + t0, dur = t1 - t0;
      const src = ctx.createBufferSource(); src.buffer = buf;
      const se = ctx.createGain(); se.gain.setValueAtTime(0.0001, start); se.gain.linearRampToValueAtTime(compact ? 0.15 : 0.22, start + 0.006); se.gain.exponentialRampToValueAtTime(0.0001, start + dur);
      src.connect(se); se.connect(sf);
      const entry = { source: src, gain: se }; activeSoundNodes.push(entry);
      src.onended = () => {
        untrack(entry, () => { src.disconnect(); se.disconnect(); });
        if (idx === crackles.length - 1) { untrack(cfEntry, () => cf.disconnect()); untrack(sfEntry, () => sf.disconnect()); untrack(busEntry, () => { comp.disconnect(); master.disconnect(); }); }
      };
      src.start(start, Math.random() * Math.max(0.05, buf.duration - dur - 0.05), dur + 0.02);
    });
  } catch { /* ignore */ }
}

function syncSoundButton() {
  btnSoundToggle.textContent = appState.soundEnabled ? "🔊 Sound: On" : "🔇 Sound: Off";
  btnSoundToggle.setAttribute("aria-pressed", String(appState.soundEnabled));
  btnSoundToggle.classList.toggle("btn-toggle-on", appState.soundEnabled);
}

function syncVoiceButton() {
  btnVoiceToggle.textContent = appState.voiceEnabled ? "🗣 Voice: On" : "🔇 Voice: Off";
  btnVoiceToggle.setAttribute("aria-pressed", String(appState.voiceEnabled));
  btnVoiceToggle.classList.toggle("btn-toggle-on", appState.voiceEnabled);
}

// =============================================================================
// 0b. Bank Ambience, Foley SFX & 3-Persona Voice Engine (Zero external assets)
// =============================================================================
function startLobbyAmbience() {
  if (!appState.soundEnabled || !appState.inLobby || ambienceSource) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  try {
    const len = ctx.sampleRate * 2;
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    let last = 0;
    for (let i = 0; i < len; i++) {
      const white = Math.random() * 2 - 1;
      last = (last + 0.04 * white) / 1.04; // warm gentle brown-ish room tone
      data[i] = last * 1.8;
    }
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.loop = true;
    const lp = ctx.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = 340;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, ctx.currentTime);
    gain.gain.linearRampToValueAtTime(0.012, ctx.currentTime + 0.8);
    src.connect(lp); lp.connect(gain); gain.connect(ctx.destination);
    src.start();
    ambienceSource = src;
    ambienceGain = gain;
  } catch { /* ignore */ }
}

function stopLobbyAmbience() {
  if (!ambienceSource) return;
  try {
    const src = ambienceSource, gain = ambienceGain;
    ambienceSource = null; ambienceGain = null;
    if (gain && audioCtx) {
      gain.gain.cancelScheduledValues(audioCtx.currentTime);
      gain.gain.setValueAtTime(gain.gain.value, audioCtx.currentTime);
      gain.gain.linearRampToValueAtTime(0.0001, audioCtx.currentTime + 0.25);
    }
    setTimeout(() => {
      try { src.stop(); src.disconnect(); } catch { /* ignore */ }
      try { if (gain) gain.disconnect(); } catch { /* ignore */ }
    }, 280);
  } catch { ambienceSource = null; ambienceGain = null; }
}

function playClockTick(isTock = false) {
  if (!appState.soundEnabled || !appState.inLobby) return;
  const ctx = audioCtx;
  if (!ctx || ctx.state !== "running") return;
  try {
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(isTock ? 690 : 880, now);
    osc.frequency.exponentialRampToValueAtTime(220, now + 0.025);
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(0.026, now + 0.002);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.032);
    osc.connect(g); g.connect(ctx.destination);
    osc.start(now); osc.stop(now + 0.04);
  } catch { /* ignore */ }
}

function playDoorSound(kind, opening = true) {
  if (!appState.soundEnabled) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    if (kind === "entrance" && opening) {
      // Classic 2-tone brass European bank entrance chime (E6 -> C6)
      [[1318.5, 0.0, 0.26, 0.09], [1046.5, 0.14, 0.56, 0.10]].forEach(([f, t0, t1, amp]) => {
        const osc = ctx.createOscillator(), g = ctx.createGain();
        osc.type = "sine"; osc.frequency.setValueAtTime(f, now + t0);
        g.gain.setValueAtTime(0.0001, now + t0);
        g.gain.linearRampToValueAtTime(amp, now + t0 + 0.008);
        g.gain.exponentialRampToValueAtTime(0.0001, now + t1);
        osc.connect(g); g.connect(ctx.destination);
        osc.start(now + t0); osc.stop(now + t1 + 0.03);
      });
      // Soft glass swoosh
      const buf = getSparkNoiseBuffer(ctx);
      const src = ctx.createBufferSource(); src.buffer = buf;
      const bp = ctx.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.setValueAtTime(420, now); bp.Q.value = 1.2;
      const sg = ctx.createGain(); sg.gain.setValueAtTime(0.0001, now); sg.gain.linearRampToValueAtTime(0.035, now + 0.1); sg.gain.exponentialRampToValueAtTime(0.0001, now + 0.36);
      src.connect(bp); bp.connect(sg); sg.connect(ctx.destination);
      src.start(now, 0, 0.38);
    } else if (kind === "detention") {
      if (opening) {
        // Security buzzer + metallic unlock click
        const buz = ctx.createOscillator(), bg = ctx.createGain();
        buz.type = "sawtooth"; buz.frequency.setValueAtTime(240, now);
        bg.gain.setValueAtTime(0.0001, now); bg.gain.linearRampToValueAtTime(0.045, now + 0.01); bg.gain.exponentialRampToValueAtTime(0.0001, now + 0.16);
        buz.connect(bg); bg.connect(ctx.destination);
        buz.start(now); buz.stop(now + 0.18);
      } else {
        // Heavy steel magnetic lock clunk
        const thud = ctx.createOscillator(), tg = ctx.createGain();
        thud.type = "triangle"; thud.frequency.setValueAtTime(145, now); thud.frequency.exponentialRampToValueAtTime(42, now + 0.14);
        tg.gain.setValueAtTime(0.0001, now); tg.gain.linearRampToValueAtTime(0.14, now + 0.005); tg.gain.exponentialRampToValueAtTime(0.0001, now + 0.18);
        thud.connect(tg); tg.connect(ctx.destination);
        thud.start(now); thud.stop(now + 0.2);
      }
    } else if (kind === "review") {
      // Crisp mahogany door latch click
      const latch = ctx.createOscillator(), lg = ctx.createGain();
      latch.type = "square"; latch.frequency.setValueAtTime(opening ? 520 : 380, now);
      latch.frequency.exponentialRampToValueAtTime(140, now + 0.045);
      lg.gain.setValueAtTime(0.0001, now); lg.gain.linearRampToValueAtTime(0.032, now + 0.003); lg.gain.exponentialRampToValueAtTime(0.0001, now + 0.06);
      latch.connect(lg); lg.connect(ctx.destination);
      latch.start(now); latch.stop(now + 0.07);
    }
  } catch { /* ignore */ }
}

function playFootstep(running = false) {
  if (!appState.soundEnabled || !appState.inLobby) return;
  const minGap = running ? 210 : 360;
  const nowMs = performance.now();
  if (nowMs - appState.lastStepSoundAt < minGap) return;
  appState.lastStepSoundAt = nowMs;
  const ctx = audioCtx;
  if (!ctx || ctx.state !== "running") return;
  try {
    const now = ctx.currentTime;
    const buf = getSparkNoiseBuffer(ctx);
    const src = ctx.createBufferSource(); src.buffer = buf;
    const bp = ctx.createBiquadFilter(); bp.type = "bandpass";
    bp.frequency.setValueAtTime(1400 + Math.random() * 800, now); bp.Q.value = 3.2;
    const g = ctx.createGain();
    const vol = running ? 0.05 : 0.028;
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(vol, now + 0.004);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.045);
    src.connect(bp); bp.connect(g); g.connect(ctx.destination);
    src.start(now, Math.random() * 0.4, 0.055);
    // Low subtle heel thump
    const th = ctx.createOscillator(), tg = ctx.createGain();
    th.type = "sine"; th.frequency.setValueAtTime(145, now); th.frequency.exponentialRampToValueAtTime(65, now + 0.04);
    tg.gain.setValueAtTime(vol * 0.85, now); tg.gain.exponentialRampToValueAtTime(0.0001, now + 0.048);
    th.connect(tg); tg.connect(ctx.destination);
    th.start(now); th.stop(now + 0.055);
  } catch { /* ignore */ }
}

function playScanBeep() {
  if (!appState.soundEnabled) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    [[1760, 0.0, 0.06], [2093, 0.07, 0.13]].forEach(([f, t0, t1]) => {
      const osc = ctx.createOscillator(), g = ctx.createGain();
      osc.type = "sine"; osc.frequency.setValueAtTime(f, now + t0);
      g.gain.setValueAtTime(0.0001, now + t0);
      g.gain.linearRampToValueAtTime(0.055, now + t0 + 0.004);
      g.gain.exponentialRampToValueAtTime(0.0001, now + t1);
      osc.connect(g); g.connect(ctx.destination);
      osc.start(now + t0); osc.stop(now + t1 + 0.015);
    });
  } catch { /* ignore */ }
}

function playCashDispenseSound() {
  if (!appState.soundEnabled) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    const buf = getSparkNoiseBuffer(ctx);
    // 4 crisp paper banknote-counting flicks
    for (let i = 0; i < 4; i++) {
      const t0 = now + i * 0.075;
      const src = ctx.createBufferSource(); src.buffer = buf;
      const hp = ctx.createBiquadFilter(); hp.type = "highpass"; hp.frequency.setValueAtTime(3200, t0);
      const g = ctx.createGain();
      g.gain.setValueAtTime(0.0001, t0);
      g.gain.linearRampToValueAtTime(0.075, t0 + 0.004);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.048);
      src.connect(hp); hp.connect(g); g.connect(ctx.destination);
      src.start(t0, Math.random() * 0.4, 0.055);
    }
    // Subtle brass cash drawer chime
    const chime = ctx.createOscillator(), cg = ctx.createGain();
    chime.type = "triangle"; chime.frequency.setValueAtTime(2093, now + 0.34);
    cg.gain.setValueAtTime(0.0001, now + 0.34);
    cg.gain.linearRampToValueAtTime(0.065, now + 0.348);
    cg.gain.exponentialRampToValueAtTime(0.0001, now + 0.62);
    chime.connect(cg); cg.connect(ctx.destination);
    chime.start(now + 0.34); chime.stop(now + 0.65);
  } catch { /* ignore */ }
}

function playSecurityRadioChirp() {
  if (!appState.soundEnabled) return;
  const ctx = unlockAudio();
  if (!ctx) return;
  try {
    const now = ctx.currentTime;
    const osc = ctx.createOscillator(), g = ctx.createGain();
    osc.type = "square";
    osc.frequency.setValueAtTime(1950, now);
    osc.frequency.linearRampToValueAtTime(2400, now + 0.065);
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(0.05, now + 0.005);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.075);
    osc.connect(g); g.connect(ctx.destination);
    osc.start(now); osc.stop(now + 0.085);
    // Brief squelch static tail
    const buf = getSparkNoiseBuffer(ctx);
    const src = ctx.createBufferSource(); src.buffer = buf;
    const bp = ctx.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.setValueAtTime(2200, now + 0.07); bp.Q.value = 1.8;
    const sg = ctx.createGain(); sg.gain.setValueAtTime(0.04, now + 0.07); sg.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);
    src.connect(bp); bp.connect(sg); sg.connect(ctx.destination);
    src.start(now + 0.07, 0.1, 0.08);
  } catch { /* ignore */ }
}

function playArrestClick() {
  if (!appState.soundEnabled) return;
  const ctx = audioCtx;
  if (!ctx || ctx.state !== "running") return;
  try {
    const now = ctx.currentTime;
    [0, 0.06].forEach((dtOff, idx) => {
      const osc = ctx.createOscillator(), g = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(idx === 0 ? 3100 : 2500, now + dtOff);
      osc.frequency.exponentialRampToValueAtTime(900, now + dtOff + 0.025);
      g.gain.setValueAtTime(0.065, now + dtOff);
      g.gain.exponentialRampToValueAtTime(0.0001, now + dtOff + 0.032);
      osc.connect(g); g.connect(ctx.destination);
      osc.start(now + dtOff); osc.stop(now + dtOff + 0.04);
    });
  } catch { /* ignore */ }
}

function stopBankVoice() {
  try {
    speechSeqId++;
    if (speechDelayTimer) { clearTimeout(speechDelayTimer); speechDelayTimer = null; }
    const doneCb = activeVoiceOnDone;
    activeVoiceOnDone = null;
    activeUtterance = null;
    appState.lastVoiceRole = null;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    if (doneCb) doneCb();
  } catch { /* ignore */ }
}

function pickEnglishVoice(role) {
  const en = cachedVoices.filter((v) => v.lang && v.lang.toLowerCase().startsWith("en"));
  if (!en.length) return null;
  if (role === "receptionist") {
    return en.find((v) => /david|mark|george|daniel|guy|male|alex/i.test(v.name)) || en[0];
  }
  if (role === "security") {
    return en.find((v) => /david|mark|george|daniel|guy|male|alex/i.test(v.name)) || en[Math.min(1, en.length - 1)];
  }
  return en.find((v) => /libby|sonia|natasha|aria|google uk english/i.test(v.name)) || en[0];
}

function speakBankVoice(text, role = "pa", { priority = "normal", onDone = null } = {}) {
  let called = false;
  const finish = () => {
    if (called) return;
    called = true;
    if (activeVoiceOnDone === finish) activeVoiceOnDone = null;
    if (onDone) onDone();
  };

  if (!appState.voiceEnabled || !("speechSynthesis" in window)) {
    finish();
    return;
  }
  try {
    const nowMs = performance.now();
    const minGap = appState.streaming || activeCustomers.length > 2 ? 4200 : 1800;
    if (priority !== "high" && nowMs - appState.lastVoiceAt < minGap) {
      finish();
      return;
    }
    const prevDone = activeVoiceOnDone;
    activeVoiceOnDone = null;
    if (prevDone) prevDone();

    const mySeq = ++speechSeqId;
    if (speechDelayTimer) { clearTimeout(speechDelayTimer); speechDelayTimer = null; }
    appState.lastVoiceAt = nowMs;
    appState.lastVoiceRole = role;
    activeVoiceOnDone = finish;

    const synth = window.speechSynthesis;
    const wasBusy = Boolean(synth.speaking || synth.pending);
    if (wasBusy) synth.cancel();

    const fire = () => {
      if (mySeq !== speechSeqId || !appState.voiceEnabled) { finish(); return; }
      const utter = new SpeechSynthesisUtterance(text);
      const voice = pickEnglishVoice(role);
      if (voice) utter.voice = voice;
      if (role === "receptionist") { utter.pitch = 1.00; utter.rate = 1.10; utter.volume = 0.88; }
      else if (role === "security") { utter.pitch = 0.84; utter.rate = 1.10; utter.volume = 0.92; }
      else { utter.pitch = 0.96; utter.rate = 1.04; utter.volume = 0.85; }
      utter.onend = () => {
        if (mySeq === speechSeqId) { activeUtterance = null; appState.lastVoiceRole = null; }
        finish();
      };
      utter.onerror = () => {
        if (mySeq === speechSeqId) { activeUtterance = null; appState.lastVoiceRole = null; }
        finish();
      };
      activeUtterance = utter;
      synth.speak(utter);
    };

    // Short delay after cancel() avoids Windows Chrome synchronous cancel+speak bug
    if (wasBusy) speechDelayTimer = setTimeout(fire, 45);
    else fire();
  } catch { /* ignore */ }
}

// =============================================================================
// 1. Procedural Textures
// =============================================================================
function makeMarbleTexture() {
  const c = document.createElement("canvas"); c.width = 512; c.height = 512;
  const ctx = c.getContext("2d");
  for (let y = 0; y < 4; y++) {
    for (let x = 0; x < 4; x++) {
      ctx.fillStyle = (x + y) % 2 === 0 ? "#ebe3d3" : "#d4c6ae";
      ctx.fillRect(x * 128, y * 128, 128, 128);
      ctx.strokeStyle = "rgba(180, 152, 108, 0.25)"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x * 128, y * 128 + 30);
      ctx.bezierCurveTo(x * 128 + 40, y * 128 + 10, x * 128 + 80, y * 128 + 110, (x + 1) * 128, y * 128 + 85);
      ctx.stroke();
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace; tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(5, 5);
  return tex;
}

function makeCobbleTexture() {
  const c = document.createElement("canvas"); c.width = 256; c.height = 256;
  const ctx = c.getContext("2d"); ctx.fillStyle = "#2b303a"; ctx.fillRect(0, 0, 256, 256);
  for (let r = 0; r < 8; r++) {
    const off = (r % 2) * 16;
    for (let col = -1; col < 8; col++) {
      const sh = 64 + Math.floor(Math.random() * 24);
      ctx.fillStyle = `rgb(${sh},${sh + 2},${sh + 6})`;
      ctx.fillRect(col * 32 + off + 2, r * 32 + 2, 28, 28);
    }
  }
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace; tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(10, 6);
  return tex;
}

function makeSignTexture(line1, line2, fg = "#fde68a", bg = "#1c1f26", border = "#d4af37", w = 1024, h = 180) {
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = bg; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = border; ctx.lineWidth = 10; ctx.strokeRect(10, 10, w - 20, h - 20);
  ctx.fillStyle = fg; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.font = `700 ${Math.round(h * 0.38)}px Georgia, Times New Roman, serif`;
  ctx.fillText(line1, w / 2, line2 ? h * 0.40 : h * 0.52);
  if (line2) {
    ctx.fillStyle = "#e2d4b7"; ctx.font = `600 ${Math.round(h * 0.16)}px Georgia, Times New Roman, serif`;
    ctx.fillText(line2, w / 2, h * 0.74);
  }
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// =============================================================================
// 2. Scene Init
// =============================================================================
function initScene() {
  scene = new THREE.Scene();
  scene.background = new THREE.Color("#1a2438");
  scene.fog = new THREE.FogExp2("#1a2438", 0.014);

  const w = Math.max(arenaContainer.clientWidth, 1);
  const h = Math.max(arenaContainer.clientHeight, 1);

  camera = new THREE.PerspectiveCamera(44, w / h, 0.1, 140);
  camera.position.copy(EXTERIOR_CAM_POS);

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.style.touchAction = "none";
  arenaContainer.appendChild(renderer.domElement);

  try {
    composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    composer.addPass(new UnrealBloomPass(new THREE.Vector2(w, h), 0.20, 0.30, 0.84));
    composer.addPass(new OutputPass());
    useComposer = true;
  } catch { useComposer = false; }

  labelRenderer = new CSS2DRenderer();
  labelRenderer.setSize(w, h);
  labelRenderer.domElement.style.position = "absolute";
  labelRenderer.domElement.style.top = "0";
  labelRenderer.domElement.style.left = "0";
  labelRenderer.domElement.style.pointerEvents = "none";
  arenaContainer.appendChild(labelRenderer.domElement);

  controls = new TrackballControls(camera, renderer.domElement);
  controls.rotateSpeed = 2.2;
  controls.zoomSpeed = 1.2;
  controls.panSpeed = 0.8;
  controls.staticMoving = false;
  controls.dynamicDampingFactor = 0.12;
  controls.minDistance = 2.0;
  controls.maxDistance = 38;
  controls.target.copy(EXTERIOR_CAM_TARGET);
  controls.addEventListener("start", () => { appState.cameraGoal = null; });
  controls.update();

  worldGroup = new THREE.Group();
  scene.add(worldGroup);

  scene.add(new THREE.HemisphereLight("#fef3c7", "#334155", 1.18));
  const sun = new THREE.DirectionalLight("#fff1d6", 1.65);
  sun.position.set(14, 18, 22);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  worldGroup.add(sun);

  new ResizeObserver(() => {
    const rw = Math.max(arenaContainer.clientWidth, 1);
    const rh = Math.max(arenaContainer.clientHeight, 1);
    camera.aspect = rw / rh; camera.updateProjectionMatrix();
    renderer.setSize(rw, rh);
    if (composer) composer.setSize(rw, rh);
    labelRenderer.setSize(rw, rh);
    controls.handleResize();
  }).observe(arenaContainer);
}

// =============================================================================
// 3. ACT 1 — European Bank Exterior (Clickable Brass Double Entrance Doors!)
// =============================================================================
function buildBankExterior() {
  const ext = new THREE.Group();
  worldGroup.add(ext);

  const limestoneMat = new THREE.MeshStandardMaterial({ color: "#e6dcc8", roughness: 0.72, metalness: 0.05 });
  const trimStoneMat = new THREE.MeshStandardMaterial({ color: "#cfc1a6", roughness: 0.68, metalness: 0.08 });
  const brassMat = new THREE.MeshStandardMaterial({ color: "#d4af37", metalness: 0.88, roughness: 0.24 });
  const windowGlowMat = new THREE.MeshBasicMaterial({ color: "#fde68a", transparent: true, opacity: 0.78 });

  const plaza = new THREE.Mesh(
    new THREE.PlaneGeometry(36, 20),
    new THREE.MeshStandardMaterial({ map: makeCobbleTexture(), roughness: 0.86, side: THREE.DoubleSide })
  );
  plaza.rotation.x = -Math.PI / 2; plaza.position.set(0, -0.02, FACADE_Z + 9.8); plaza.receiveShadow = true;
  ext.add(plaza);

  for (let i = 0; i < 3; i++) {
    const step = new THREE.Mesh(new THREE.BoxGeometry(11.4 - i * 0.8, 0.16, 2.2 - i * 0.45), trimStoneMat);
    step.position.set(0, 0.08 + i * 0.16 - 0.48, FACADE_Z + 1.1 - i * 0.2);
    ext.add(step);
  }

  for (const sx of [-6.4, 6.4]) {
    const wall = new THREE.Mesh(new THREE.BoxGeometry(8.2, 7.6, 0.85), limestoneMat);
    wall.position.set(sx, 3.8, FACADE_Z); wall.castShadow = true; wall.receiveShadow = true;
    ext.add(wall);
  }
  const lintel = new THREE.Mesh(new THREE.BoxGeometry(4.8, 3.5, 0.85), limestoneMat);
  lintel.position.set(0, 5.85, FACADE_Z);
  ext.add(lintel);

  for (const wx of [-7.8, -5.2, 5.2, 7.8]) {
    const frame = new THREE.Mesh(new THREE.BoxGeometry(1.5, 3.1, 0.16), trimStoneMat);
    frame.position.set(wx, 3.2, FACADE_Z + 0.45); ext.add(frame);
    const glass = new THREE.Mesh(new THREE.PlaneGeometry(1.18, 2.75), windowGlowMat);
    glass.position.set(wx, 3.2, FACADE_Z + 0.54); ext.add(glass);
  }

  for (const cx of [-8.9, -6.5, -3.1, 3.1, 6.5, 8.9]) {
    const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.48, 6.6, 20), limestoneMat);
    shaft.position.set(cx, 3.5, FACADE_Z + 1.05); shaft.castShadow = true; ext.add(shaft);
    const cap = new THREE.Mesh(new THREE.BoxGeometry(1.18, 0.36, 1.18), trimStoneMat);
    cap.position.set(cx, 6.95, FACADE_Z + 1.05); ext.add(cap);
    const base = new THREE.Mesh(new THREE.BoxGeometry(1.22, 0.38, 1.22), trimStoneMat);
    base.position.set(cx, 0.19, FACADE_Z + 1.05); ext.add(base);
  }

  const ent = new THREE.Mesh(new THREE.BoxGeometry(20.6, 0.95, 2.9), trimStoneMat);
  ent.position.set(0, 7.55, FACADE_Z + 0.55); ext.add(ent);

  const pedShape = new THREE.Shape();
  pedShape.moveTo(-10.5, 0); pedShape.lineTo(10.5, 0); pedShape.lineTo(0, 2.85); pedShape.closePath();
  const ped = new THREE.Mesh(new THREE.ExtrudeGeometry(pedShape, { depth: 2.5, bevelEnabled: false }), limestoneMat);
  ped.position.set(0, 8.0, FACADE_Z - 0.8); ext.add(ped);

  const emblem = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.72, 0.14, 32), brassMat);
  emblem.rotation.x = Math.PI / 2; emblem.position.set(0, 9.15, FACADE_Z + 1.78); ext.add(emblem);

  const signMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(10.2, 1.55),
    new THREE.MeshBasicMaterial({ map: makeSignTexture("BANQUE EUROPÉENNE", "EST. 1892 · CREDIT FRAUD SECURITY") })
  );
  signMesh.position.set(0, 5.75, FACADE_Z + 0.5); ext.add(signMesh);

  // Brass-and-Glass Double Doors (click directly to enter!)
  const glassDoorMat = new THREE.MeshStandardMaterial({ color: "#38bdf8", transparent: true, opacity: 0.34, metalness: 0.5, roughness: 0.1 });
  const makeDoor = (side) => {
    const pivot = new THREE.Group();
    pivot.position.set(side * 2.22, 2.0, FACADE_Z + 0.1);
    const frame = new THREE.Mesh(new THREE.BoxGeometry(2.18, 4.0, 0.14), brassMat);
    frame.position.x = -side * 1.1; pivot.add(frame);
    const pane = new THREE.Mesh(new THREE.BoxGeometry(1.78, 3.4, 0.18), glassDoorMat);
    pane.position.x = -side * 1.1; pivot.add(pane);
    const hMat = new THREE.MeshStandardMaterial({ color: "#fef08a", emissive: "#f59e0b", emissiveIntensity: 0.35, metalness: 0.9, roughness: 0.18 });
    const handle = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.85, 10), hMat);
    handle.position.set(-side * 1.9, 0, 0.16); pivot.add(handle);
    doorHandleMats.push(hMat);
    ext.add(pivot);
    return pivot;
  };
  doorLeftPivot = makeDoor(-1);
  doorRightPivot = makeDoor(1);

  // Generous invisible click hitbox spanning the entrance archway
  entranceHitbox = new THREE.Mesh(
    new THREE.BoxGeometry(4.8, 4.3, 1.1),
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
  );
  entranceHitbox.position.set(0, 2.15, FACADE_Z + 0.25);
  entranceHitbox.userData.isEntranceDoor = true;
  ext.add(entranceHitbox);

  // Warm European street lamps
  const ironMat = new THREE.MeshStandardMaterial({ color: "#1e293b", metalness: 0.65, roughness: 0.4 });
  for (const lx of [-5.2, 5.2]) {
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.13, 4.2, 12), ironMat);
    pole.position.set(lx, 2.1, FACADE_Z + 4.4); ext.add(pole);
    const globe = new THREE.Mesh(new THREE.SphereGeometry(0.32, 16, 16), new THREE.MeshBasicMaterial({ color: "#fde68a" }));
    globe.position.set(lx, 4.35, FACADE_Z + 4.4); ext.add(globe);
    const lpt = new THREE.PointLight("#fbbf24", 16, 15);
    lpt.position.set(lx, 4.35, FACADE_Z + 4.8); ext.add(lpt);
  }
}

// =============================================================================
// 4. ACT 2 — Grand Marble Bank Lobby, Chairs, Velvet Lanes & Hinged Doors (NO Vault!)
// =============================================================================
function drawStatusSign(text, fg, bg, border) {
  if (!statusSignCtx) return;
  const ctx = statusSignCtx;
  ctx.fillStyle = bg; ctx.fillRect(0, 0, statusSignCanvas.width, statusSignCanvas.height);
  ctx.strokeStyle = border; ctx.lineWidth = 8; ctx.strokeRect(8, 8, statusSignCanvas.width - 16, statusSignCanvas.height - 16);
  ctx.fillStyle = fg; ctx.font = "900 34px Georgia, Segoe UI, serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  ctx.fillText(text, statusSignCanvas.width / 2, statusSignCanvas.height / 2 + 2);
  statusSignTex.needsUpdate = true;
}

function makeCashStackMesh() {
  const stack = new THREE.Group();
  const billMat = new THREE.MeshStandardMaterial({ color: "#16a34a", roughness: 0.72, metalness: 0.05 });
  const bandMat = new THREE.MeshStandardMaterial({ color: "#fbbf24", roughness: 0.4, metalness: 0.35 });
  const notes = new THREE.Mesh(new THREE.BoxGeometry(0.145, 0.036, 0.078), billMat);
  notes.castShadow = true;
  stack.add(notes);
  const band = new THREE.Mesh(new THREE.BoxGeometry(0.034, 0.04, 0.082), bandMat);
  stack.add(band);
  return stack;
}

function buildExecutiveChair(parent, x, z, rotY = 0) {
  const chair = new THREE.Group();
  chair.position.set(x, 0, z);
  chair.rotation.y = rotY;
  const leather = new THREE.MeshStandardMaterial({ color: "#1e1b18", roughness: 0.45, metalness: 0.18 });
  const mahogany = new THREE.MeshStandardMaterial({ color: "#4a2518", roughness: 0.36, metalness: 0.12 });
  const brass = new THREE.MeshStandardMaterial({ color: "#d4af37", metalness: 0.85, roughness: 0.25 });

  // Pedestal base & chrome star feet
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.06, 0.46, 10), brass);
  stem.position.y = 0.23; chair.add(stem);
  for (let i = 0; i < 4; i++) {
    const leg = new THREE.Mesh(new THREE.BoxGeometry(0.58, 0.05, 0.07), brass);
    leg.position.y = 0.03; leg.rotation.y = (i * Math.PI) / 4; chair.add(leg);
  }
  // Cushion seat (top at y = 0.53)
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.64, 0.1, 0.60), leather);
  seat.position.set(0, 0.48, 0.04); chair.add(seat);
  // Tailored mid-high backrest behind seated receptionist
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.76, 0.09), leather);
  back.position.set(0, 0.88, -0.25); chair.add(back);
  const backTrim = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.82, 0.045), mahogany);
  backTrim.position.set(0, 0.88, -0.30); chair.add(backTrim);
  // Armrests
  for (const ax of [-0.33, 0.33]) {
    const arm = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.055, 0.44), mahogany);
    arm.position.set(ax, 0.68, 0.0); chair.add(arm);
  }
  parent.add(chair);
}

function buildBankLobby() {
  const lobby = new THREE.Group();
  worldGroup.add(lobby);

  const creamWall = new THREE.MeshStandardMaterial({ color: "#e8dfd0", roughness: 0.75, metalness: 0.05 });
  const mahogany = new THREE.MeshStandardMaterial({ color: "#4a2518", roughness: 0.36, metalness: 0.12 });
  const whiteMarble = new THREE.MeshStandardMaterial({ color: "#e2d6c1", roughness: 0.40, metalness: 0.08 });
  const brassMat = new THREE.MeshStandardMaterial({ color: "#d4af37", metalness: 0.88, roughness: 0.22 });
  const velvetRed = new THREE.MeshStandardMaterial({ color: "#991b1b", roughness: 0.65 });

  // Grand checkered marble floor
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(19.5, 17.5),
    new THREE.MeshStandardMaterial({ map: makeMarbleTexture(), roughness: 0.22, metalness: 0.18, side: THREE.DoubleSide })
  );
  floor.rotation.x = -Math.PI / 2; floor.position.set(0, 0, 0.5); floor.receiveShadow = true;
  lobby.add(floor);

  const medallion = new THREE.Mesh(new THREE.RingGeometry(1.1, 1.35, 48), brassMat);
  medallion.rotation.x = -Math.PI / 2; medallion.position.set(0, 0.012, 2.5);
  lobby.add(medallion);

  for (const sx of [-9.4, 9.4]) {
    const sw = new THREE.Mesh(new THREE.BoxGeometry(0.5, 7.6, 17.5), creamWall);
    sw.position.set(sx, 3.8, 0.5); lobby.add(sw);
  }
  const ceiling = new THREE.Mesh(new THREE.PlaneGeometry(19.5, 17.5), new THREE.MeshStandardMaterial({ color: "#f1ebe0", roughness: 0.8, side: THREE.DoubleSide }));
  ceiling.rotation.x = Math.PI / 2; ceiling.position.set(0, 7.55, 0.5); lobby.add(ceiling);

  // Brass & Crystal Chandelier
  const chand = new THREE.Group(); chand.position.set(0, 5.75, 1.2);
  const chain = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 1.9, 10), brassMat); chain.position.y = 0.9; chand.add(chain);
  const chRing = new THREE.Mesh(new THREE.TorusGeometry(1.65, 0.075, 12, 36), brassMat); chRing.rotation.x = Math.PI / 2; chand.add(chRing);
  const bulbMat = new THREE.MeshBasicMaterial({ color: "#fff7cc" });
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2;
    const bulb = new THREE.Mesh(new THREE.SphereGeometry(0.11, 10, 10), bulbMat);
    bulb.position.set(Math.cos(a) * 1.65, 0.16, Math.sin(a) * 1.65); chand.add(bulb);
  }
  const chLight = new THREE.PointLight("#ffedd5", 32, 24); chLight.position.y = -0.3; chand.add(chLight);
  lobby.add(chand);

  const deskLight = new THREE.PointLight("#fff8eb", 18, 16);
  deskLight.position.set(0, 3.9, -1.2); lobby.add(deskLight);

  // Interior columns kept clear of corridors
  for (const [cx, cz] of [[-7.6, -3.5], [7.6, -3.5], [-7.6, 3.2], [7.6, 3.2]]) {
    const c = new THREE.Mesh(new THREE.CylinderGeometry(0.36, 0.42, 7.5, 18), whiteMarble);
    c.position.set(cx, 3.75, cz); lobby.add(c);
  }

  // Red velvet stanchions z ∈ [1.8, 4.8] (leaves open cross-aisle at z ∈ [0.1, 1.5]!)
  for (const rx of [-4.25, -1.42, 1.42, 4.25]) {
    for (const rz of [1.8, 4.8]) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.05, 0.92, 10), brassMat);
      post.position.set(rx, 0.46, rz); lobby.add(post);
      const base = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.06, 14), brassMat);
      base.position.set(rx, 0.03, rz); lobby.add(base);
    }
    const rope = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 3.0, 8), velvetRed);
    rope.rotation.x = Math.PI / 2; rope.position.set(rx, 0.78, 3.3); lobby.add(rope);
  }

  // Mahogany & Warm Crema Marble Counter (seated-banker height, top surface = 0.94m)
  const cBase = new THREE.Mesh(new THREE.BoxGeometry(9.2, 0.86, 1.1), mahogany);
  cBase.position.set(0, 0.43, COUNTER_Z); cBase.castShadow = true; cBase.receiveShadow = true; lobby.add(cBase);
  const cTop = new THREE.Mesh(new THREE.BoxGeometry(9.5, 0.08, 1.3), whiteMarble);
  cTop.position.set(0, 0.90, COUNTER_Z); cTop.receiveShadow = true; lobby.add(cTop);
  const cTrim = new THREE.Mesh(new THREE.BoxGeometry(9.3, 0.06, 1.14), brassMat);
  cTrim.position.set(0, 0.08, COUNTER_Z); lobby.add(cTrim);

  // 3 Executive Leather Chairs behind the counter (naturally staggered & angled)
  buildExecutiveChair(lobby, -2.85, CHAIR_Z + 0.05, 0.14);
  buildExecutiveChair(lobby, 0.0, CHAIR_Z - 0.08, 0.0);
  buildExecutiveChair(lobby, 2.85, CHAIR_Z + 0.05, -0.14);

  // Desk Laptops + Brass Nameplates for the 3 Seated Receptionists
  const laptopMat = new THREE.MeshStandardMaterial({ color: "#cbd5e1", metalness: 0.72, roughness: 0.28 });
  const laptopDark = new THREE.MeshStandardMaterial({ color: "#1e293b", roughness: 0.55 });
  const deskPlates = [
    { x: -2.85, l1: "ARTHUR", l2: "DESK 1" },
    { x: 0.0, l1: "DANIEL", l2: "DESK 2" },
    { x: 2.85, l1: "LUCAS", l2: "DESK 3" },
  ];
  for (const dp of deskPlates) {
    // Sleek silver laptop facing the seated receptionist (-Z)
    const lp = new THREE.Group();
    lp.position.set(dp.x, 0.95, COUNTER_Z - 0.16);
    lp.rotation.y = Math.PI;
    const base = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.02, 0.28), laptopMat);
    lp.add(base);
    const kb = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.008, 0.18), laptopDark);
    kb.position.set(0, 0.012, -0.02); lp.add(kb);
    const lid = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.26, 0.016), laptopMat);
    lid.position.set(0, 0.13, 0.14); lid.rotation.x = -0.18; lp.add(lid);
    lobby.add(lp);

    // Brass Desk Nameplate facing customers (+Z)
    const npTex = makeSignTexture(dp.l1, dp.l2, "#fde68a", "#291c12", "#d4af37", 512, 128);
    const np = new THREE.Mesh(
      new THREE.BoxGeometry(0.86, 0.17, 0.06),
      [brassMat, brassMat, brassMat, brassMat, new THREE.MeshBasicMaterial({ map: npTex }), brassMat]
    );
    np.position.set(dp.x, 1.02, COUNTER_Z + 0.44);
    np.rotation.x = -0.22;
    lobby.add(np);
  }

  // 2 Banker's Desk Lamps placed between the 3 desks (keeping outer counter clear for Model A & B stands)
  for (const [lx, hex] of [[-1.50, "#f59e0b"], [1.50, "#22d3ee"]]) {
    const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.04, 0.34, 8), brassMat);
    stem.position.set(lx, 1.11, COUNTER_Z + 0.15); lobby.add(stem);
    const shade = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.16, 0.12, 12), new THREE.MeshBasicMaterial({ color: hex }));
    shade.position.set(lx, 1.29, COUNTER_Z + 0.15); lobby.add(shade);
  }

  // Center Desk Red Panic Button
  panicBtnMat = new THREE.MeshStandardMaterial({ color: "#dc2626", emissive: "#991b1b", emissiveIntensity: 0.3, roughness: 0.2 });
  const pHouse = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.18, 0.06, 16), brassMat);
  pHouse.position.set(-0.78, 0.97, COUNTER_Z - 0.1); lobby.add(pHouse);
  const pBtn = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.12, 0.07, 16), panicBtnMat);
  pBtn.position.set(-0.78, 1.02, COUNTER_Z - 0.1); lobby.add(pBtn);

  // Retractable Red Laser Counter Security Bars (snap UP on FRAUD, auto-retract after alert)
  counterShieldGroup = new THREE.Group();
  counterShieldGroup.position.set(0, 0.96, COUNTER_Z + 0.56);
  counterShieldGroup.scale.y = 0.001;
  counterShieldMat = new THREE.MeshBasicMaterial({ color: "#ef4444", transparent: true, opacity: 0.55, blending: THREE.AdditiveBlending, depthWrite: false });
  for (let i = -8; i <= 8; i++) {
    const bar = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 2.2, 8), counterShieldMat);
    bar.position.set(i * 0.54, 1.1, 0); counterShieldGroup.add(bar);
  }
  const topLaser = new THREE.Mesh(new THREE.BoxGeometry(9.0, 0.045, 0.04), counterShieldMat);
  topLaser.position.set(0, 2.2, 0); counterShieldGroup.add(topLaser);
  lobby.add(counterShieldGroup);

  // Rear Architectural Wall with TWO Real Hinged Doors (NO Vault!)
  const wallMat = new THREE.MeshStandardMaterial({ color: "#dfd3be", roughness: 0.76, metalness: 0.05 });
  const trimWood = new THREE.MeshStandardMaterial({ color: "#3d2015", roughness: 0.42, metalness: 0.12 });
  const detSteelMat = new THREE.MeshStandardMaterial({ color: "#4b1f24", metalness: 0.58, roughness: 0.36 });
  const revWoodMat = new THREE.MeshStandardMaterial({ color: "#5c301c", roughness: 0.40, metalness: 0.12 });

  // Wall segments leaving real openings for Manager Review (x ∈ [-6.31,-4.59]) & Security Holding (x ∈ [4.84,6.56])
  const rearSegs = [
    { x: -7.955, y: 3.8, w: 3.29, h: 7.6 },
    { x: 0.125, y: 3.8, w: 9.43, h: 7.6 },
    { x: 8.08, y: 3.8, w: 3.04, h: 7.6 },
    { x: LEFT_CORRIDOR_X, y: 5.26, w: 1.72, h: 4.68 },
    { x: RIGHT_CORRIDOR_X, y: 5.26, w: 1.72, h: 4.68 },
  ];
  for (const s of rearSegs) {
    const seg = new THREE.Mesh(new THREE.BoxGeometry(s.w, s.h, 0.55), wallMat);
    seg.position.set(s.x, s.y, REAR_WALL_Z);
    seg.receiveShadow = true;
    lobby.add(seg);
  }

  // Center mahogany wainscoting & marble pilasters
  const wainscot = new THREE.Mesh(new THREE.BoxGeometry(9.2, 1.35, 0.10), trimWood);
  wainscot.position.set(0.125, 0.68, REAR_WALL_Z + 0.32); lobby.add(wainscot);
  for (const px of [-3.9, 4.15]) {
    const pil = new THREE.Mesh(new THREE.BoxGeometry(0.45, 7.2, 0.18), whiteMarble);
    pil.position.set(px, 3.6, REAR_WALL_Z + 0.32); lobby.add(pil);
  }

  // Brass-Framed 3D Digital Wall Clock (syncs live with transaction/bank time + AM/PM)
  const clockGroup = new THREE.Group();
  clockGroup.position.set(0.125, 4.95, REAR_WALL_Z + 0.34);
  const clockCase = new THREE.Mesh(new THREE.BoxGeometry(3.35, 1.08, 0.16), brassMat);
  clockGroup.add(clockCase);
  const clockBezel = new THREE.Mesh(
    new THREE.BoxGeometry(3.20, 0.94, 0.18),
    new THREE.MeshStandardMaterial({ color: "#0b1120", roughness: 0.4, metalness: 0.2 })
  );
  clockGroup.add(clockBezel);

  digitalClockCanvas = document.createElement("canvas");
  digitalClockCanvas.width = 768;
  digitalClockCanvas.height = 220;
  digitalClockCtx = digitalClockCanvas.getContext("2d");
  digitalClockTex = new THREE.CanvasTexture(digitalClockCanvas);
  digitalClockTex.colorSpace = THREE.SRGBColorSpace;
  drawDigitalClock("12", "00", "PM", "LIVE BANK TIME", true);

  const clockScreen = new THREE.Mesh(
    new THREE.PlaneGeometry(3.10, 0.84),
    new THREE.MeshBasicMaterial({ map: digitalClockTex })
  );
  clockScreen.position.z = 0.095;
  clockGroup.add(clockScreen);
  lobby.add(clockGroup);

  // Elegant Bank Desk Status Board (replaces Vault sign)
  statusSignCanvas = document.createElement("canvas"); statusSignCanvas.width = 960; statusSignCanvas.height = 128;
  statusSignCtx = statusSignCanvas.getContext("2d");
  statusSignTex = new THREE.CanvasTexture(statusSignCanvas); statusSignTex.colorSpace = THREE.SRGBColorSpace;
  drawStatusSign("BANQUE EUROPÉENNE · DESK READY", "#fde68a", "#1e293b", "#d4af37");
  const statusBoard = new THREE.Mesh(new THREE.PlaneGeometry(5.6, 0.78), new THREE.MeshBasicMaterial({ map: statusSignTex }));
  statusBoard.position.set(0.125, 3.25, REAR_WALL_Z + 0.33); lobby.add(statusBoard);

  // Two subtle brass alarm sconces flanking Status Board
  for (const bx of [-3.15, 3.4]) {
    const dMat = new THREE.MeshBasicMaterial({ color: "#ef4444", transparent: true, opacity: 0.16 });
    const dome = new THREE.Mesh(new THREE.SphereGeometry(0.18, 16, 16), dMat);
    dome.position.set(bx, 3.25, REAR_WALL_Z + 0.36); lobby.add(dome);
    const lpt = new THREE.PointLight("#ef4444", 0, 14);
    lpt.position.set(bx, 3.25, REAR_WALL_Z + 0.85); lobby.add(lpt);
    alarmBeacons.push({ domeMat: dMat, light: lpt });
  }

  // Helper to build a real recessed room + hinged door swinging inward (-Z)
  const buildHingedRoom = (centerX, labelText, fg, bg, border, doorMat, roomColor, roomLightHex) => {
    const room = new THREE.Mesh(
      new THREE.BoxGeometry(2.6, 3.1, 2.9),
      new THREE.MeshStandardMaterial({ color: roomColor, side: THREE.BackSide, roughness: 0.75 })
    );
    room.position.set(centerX, 1.55, REAR_WALL_Z - 1.45);
    lobby.add(room);
    const rFloor = new THREE.Mesh(
      new THREE.PlaneGeometry(2.6, 2.9),
      new THREE.MeshStandardMaterial({ color: "#3b352f", roughness: 0.8 })
    );
    rFloor.rotation.x = -Math.PI / 2; rFloor.position.set(centerX, 0.01, REAR_WALL_Z - 1.45); lobby.add(rFloor);
    const rLight = new THREE.PointLight(roomLightHex, 8, 6);
    rLight.position.set(centerX, 2.5, REAR_WALL_Z - 1.2); lobby.add(rLight);

    // Door trim frame
    const fTop = new THREE.Mesh(new THREE.BoxGeometry(1.94, 0.14, 0.62), brassMat);
    fTop.position.set(centerX, 2.96, REAR_WALL_Z); lobby.add(fTop);
    for (const sx of [-0.90, 0.90]) {
      const jamb = new THREE.Mesh(new THREE.BoxGeometry(0.12, 2.96, 0.62), brassMat);
      jamb.position.set(centerX + sx, 1.48, REAR_WALL_Z); lobby.add(jamb);
    }

    // Hinged door pivot on left jamb (swings inward into room via rotation.y: 0 -> +1.48)
    const pivot = new THREE.Group();
    pivot.position.set(centerX - 0.86, 1.46, REAR_WALL_Z + 0.06);
    const leaf = new THREE.Mesh(new THREE.BoxGeometry(1.72, 2.90, 0.11), doorMat);
    leaf.position.x = 0.86;
    leaf.castShadow = true;
    pivot.add(leaf);
    const handle = new THREE.Mesh(new THREE.SphereGeometry(0.055, 10, 10), brassMat);
    handle.position.set(1.52, -0.08, 0.10);
    pivot.add(handle);
    lobby.add(pivot);

    // Plaque above doorway
    const plaque = new THREE.Mesh(
      new THREE.PlaneGeometry(2.05, 0.42),
      new THREE.MeshBasicMaterial({ map: makeSignTexture(labelText, null, fg, bg, border, 512, 112) })
    );
    plaque.position.set(centerX, 3.36, REAR_WALL_Z + 0.33);
    lobby.add(plaque);

    return pivot;
  };

  reviewDoorPivot = buildHingedRoom(LEFT_CORRIDOR_X, "MANAGER REVIEW", "#fef3c7", "#451a03", "#f59e0b", revWoodMat, "#2b2118", "#fde68a");
  detentionDoorPivot = buildHingedRoom(RIGHT_CORRIDOR_X, "SECURITY HOLDING", "#fee2e2", "#450a0a", "#ef4444", detSteelMat, "#1c1518", "#f87171");
}

// =============================================================================
// 5. Grounded Side Monitor Stands for Model A & Model B
// =============================================================================
function drawMonitor(mon, st) {
  const ctx = mon.ctx, w = mon.canvas.width, h = mon.canvas.height;
  ctx.clearRect(0, 0, w, h);
  const isFraud = st.label === "Fraud", isNorm = st.label === "Normal";
  const accent = st.key === "model_a" ? "#f59e0b" : "#22d3ee";
  const col = isFraud ? "#ef4444" : isNorm ? "#10b981" : accent;
  if (mon.ledMat) mon.ledMat.color.set(col);
  ctx.fillStyle = "rgba(8, 13, 24, 0.96)"; ctx.strokeStyle = col; ctx.lineWidth = 6;
  ctx.beginPath(); ctx.roundRect(6, 6, w - 12, h - 12, 18); ctx.fill(); ctx.stroke();
  ctx.fillStyle = accent; ctx.font = "800 20px ui-monospace, Consolas, sans-serif"; ctx.textAlign = "left";
  ctx.fillText(st.key === "model_a" ? "MODEL A · PAPER A (RF)" : "MODEL B · PAPER B (DL)", 24, 38);
  ctx.fillStyle = "#94a3b8"; ctx.textAlign = "right";
  ctx.fillText(st.inferenceMs !== null ? `${st.inferenceMs.toFixed(1)} ms` : "READY", w - 24, 38);
  const cx = w / 2, cy = 200, r = 110;
  ctx.lineWidth = 18; ctx.lineCap = "round"; ctx.strokeStyle = "rgba(71,85,105,0.55)";
  ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, Math.PI * 2); ctx.stroke();
  const prob = Math.max(0, Math.min(1, st.displayProb));
  if (st.probability !== null) { ctx.strokeStyle = col; ctx.beginPath(); ctx.arc(cx, cy, r, Math.PI, Math.PI + prob * Math.PI); ctx.stroke(); }
  const thAng = Math.PI + appState.threshold * Math.PI;
  ctx.strokeStyle = "#fde047"; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.moveTo(cx + Math.cos(thAng) * (r - 18), cy + Math.sin(thAng) * (r - 18)); ctx.lineTo(cx + Math.cos(thAng) * (r + 18), cy + Math.sin(thAng) * (r + 18)); ctx.stroke();
  const nAng = Math.PI + prob * Math.PI;
  ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(nAng) * (r - 24), cy + Math.sin(nAng) * (r - 24)); ctx.stroke();
  ctx.fillStyle = "#f8fafc"; ctx.font = "900 44px ui-monospace, Consolas, sans-serif"; ctx.textAlign = "center";
  ctx.fillText(st.probability === null ? "—%" : `${(prob * 100).toFixed(1)}%`, cx, cy - 22);
  ctx.fillStyle = col; ctx.font = "900 22px Inter, Segoe UI, sans-serif";
  ctx.fillText(isFraud ? "FRAUD ⚠" : isNorm ? "APPROVED ✓" : "MONITORING", cx, 248);
  if (st.key === "model_b" && st.baseProbs) {
    ctx.fillStyle = "#cbd5e1"; ctx.font = "700 17px ui-monospace, Consolas, sans-serif";
    ctx.textAlign = "left"; ctx.fillText(`LSTM ${(st.baseProbs.lstm * 100).toFixed(0)}%`, 30, 290);
    ctx.textAlign = "right"; ctx.fillText(`GRU ${(st.baseProbs.gru * 100).toFixed(0)}%`, w - 30, 290);
  }
  mon.tex.needsUpdate = true;
}

function buildDeskMonitor(x, rotY, st) {
  const stand = new THREE.Group();
  stand.position.set(x, 0.94, COUNTER_Z + 0.16);
  stand.rotation.y = rotY;

  const brassMat = new THREE.MeshStandardMaterial({ color: "#d4af37", metalness: 0.86, roughness: 0.24 });
  const bodyMat = new THREE.MeshStandardMaterial({ color: "#111827", metalness: 0.65, roughness: 0.34 });
  const accentHex = st.key === "model_a" ? "#f59e0b" : "#22d3ee";
  const ledMat = new THREE.MeshBasicMaterial({ color: accentHex });

  // Grounded brass pedestal base & neck
  const base = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 0.04, 20), brassMat);
  base.position.y = 0.02;
  stand.add(base);
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.055, 0.34, 12), brassMat);
  neck.position.y = 0.19;
  stand.add(neck);

  // Dark aluminum monitor casing & glowing LED accent rim
  const casing = new THREE.Mesh(new THREE.BoxGeometry(1.30, 0.86, 0.07), bodyMat);
  casing.position.y = 0.56;
  casing.castShadow = true;
  casing.userData.staffKey = st.key;
  stand.add(casing);
  hoverTargets.push(casing);

  const ledFrame = new THREE.Mesh(new THREE.BoxGeometry(1.34, 0.90, 0.04), ledMat);
  ledFrame.position.set(0, 0.56, -0.01);
  stand.add(ledFrame);

  // Front canvas readout screen
  const canvas = document.createElement("canvas"); canvas.width = 480; canvas.height = 316;
  const ctx = canvas.getContext("2d");
  const tex = new THREE.CanvasTexture(canvas); tex.colorSpace = THREE.SRGBColorSpace;
  const screen = new THREE.Mesh(
    new THREE.PlaneGeometry(1.22, 0.78),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, side: THREE.DoubleSide })
  );
  screen.position.set(0, 0.56, 0.039);
  screen.userData.staffKey = st.key;
  stand.add(screen);
  hoverTargets.push(screen);

  // Top crown badge clearly naming MODEL A / MODEL B
  const crownTex = makeSignTexture(
    st.key === "model_a" ? "MODEL A" : "MODEL B",
    null,
    st.key === "model_a" ? "#fde68a" : "#bae6fd",
    "#0f172a",
    accentHex,
    512,
    112
  );
  const crownBack = new THREE.Mesh(new THREE.BoxGeometry(0.88, 0.21, 0.05), bodyMat);
  crownBack.position.set(0, 1.09, 0.0);
  stand.add(crownBack);
  const crownFace = new THREE.Mesh(
    new THREE.PlaneGeometry(0.84, 0.17),
    new THREE.MeshBasicMaterial({ map: crownTex })
  );
  crownFace.position.set(0, 1.09, 0.028);
  crownFace.userData.staffKey = st.key;
  stand.add(crownFace);
  hoverTargets.push(crownFace);

  worldGroup.add(stand);
  const mon = { canvas, ctx, tex, ledMat, lastProb: -1, lastThresh: -1 };
  drawMonitor(mon, st);
  return mon;
}

// =============================================================================
// 6. Diverse Articulated 3D Humans (Unique Faces, 6 Hairstyles, ZERO T-Pose!)
// =============================================================================
function makeHumanFaceTexture(profile) {
  const c = document.createElement("canvas");
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext("2d");

  // Warm skin base with soft forehead-to-jaw gradient
  const skinGrad = ctx.createRadialGradient(128, 118, 18, 128, 128, 132);
  skinGrad.addColorStop(0, profile.skin);
  skinGrad.addColorStop(1, profile.skin);
  ctx.fillStyle = skinGrad;
  ctx.fillRect(0, 0, 256, 256);

  // Subtle soft cheek warmth
  ctx.fillStyle = "rgba(215, 110, 105, 0.17)";
  ctx.beginPath(); ctx.ellipse(98, 146, 15, 9, 0, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.ellipse(158, 146, 15, 9, 0, 0, Math.PI * 2); ctx.fill();

  // Gentle nose bridge shading
  ctx.fillStyle = "rgba(255, 245, 235, 0.22)";
  ctx.beginPath(); ctx.ellipse(128, 132, 4, 16, 0, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = "rgba(90, 50, 35, 0.16)";
  ctx.beginPath(); ctx.ellipse(128, 149, 8, 3.2, 0, 0, Math.PI * 2); ctx.fill();

  // Optional neat beard or stubble
  if (profile.facialHair === "beard") {
    ctx.fillStyle = profile.hairColor;
    ctx.globalAlpha = 0.9;
    ctx.beginPath();
    ctx.moveTo(96, 164);
    ctx.quadraticCurveTo(128, 214, 160, 164);
    ctx.quadraticCurveTo(154, 188, 128, 192);
    ctx.quadraticCurveTo(102, 188, 96, 164);
    ctx.fill();
    // Mustache
    ctx.beginPath();
    ctx.ellipse(128, 160, 16, 4.5, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
  } else if (profile.facialHair === "stubble") {
    ctx.fillStyle = profile.hairColor;
    ctx.globalAlpha = 0.22;
    ctx.beginPath();
    ctx.ellipse(128, 174, 29, 19, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  // Expressive almond eyes
  for (const ex of [109, 147]) {
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath(); ctx.ellipse(ex, 118, 9.5, 5.5, 0, 0, Math.PI * 2); ctx.fill();
    // Colored iris
    ctx.fillStyle = profile.eyeColor || "#3f2a1d";
    ctx.beginPath(); ctx.arc(ex, 118, 4.4, 0, Math.PI * 2); ctx.fill();
    // Dark pupil
    ctx.fillStyle = "#09090b";
    ctx.beginPath(); ctx.arc(ex, 118, 2.2, 0, Math.PI * 2); ctx.fill();
    // Catchlight sparkle
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(ex + 1.5, 116.4, 1.3, 0, Math.PI * 2); ctx.fill();
    // Upper lash line
    ctx.strokeStyle = "#18181b";
    ctx.lineWidth = 2.4;
    ctx.beginPath(); ctx.ellipse(ex, 117.5, 10, 5.2, 0, Math.PI * 1.08, Math.PI * 1.92); ctx.stroke();
  }

  // Natural eyebrows matching hair color
  ctx.strokeStyle = profile.hairColor;
  ctx.lineWidth = 3.2;
  ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(97, 107); ctx.quadraticCurveTo(109, 101, 120, 106); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(136, 106); ctx.quadraticCurveTo(147, 101, 159, 107); ctx.stroke();

  // Warm natural mouth / gentle smile
  ctx.strokeStyle = profile.lipColor || "#a85a5e";
  ctx.lineWidth = 3.6;
  ctx.beginPath();
  ctx.moveTo(114, 165);
  ctx.quadraticCurveTo(128, 173, 142, 165);
  ctx.stroke();
  ctx.fillStyle = profile.lipColor || "#a85a5e";
  ctx.globalAlpha = 0.35;
  ctx.beginPath(); ctx.ellipse(128, 167, 11, 3.2, 0, 0, Math.PI * 2); ctx.fill();
  ctx.globalAlpha = 1;

  // Hairline cap on upper back & forehead edges
  ctx.fillStyle = profile.hairColor;
  ctx.beginPath(); ctx.rect(0, 0, 256, 72); ctx.fill();
  ctx.beginPath(); ctx.rect(0, 0, 74, 158); ctx.fill();
  ctx.beginPath(); ctx.rect(182, 0, 74, 158); ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function addHairStyle(headGroup, profile, hairMat) {
  const cap = new THREE.Mesh(new THREE.SphereGeometry(0.128, 22, 16, 0, Math.PI * 2, 0, Math.PI * 0.56), hairMat);
  cap.scale.set(0.95, 1.08, 1.0);
  cap.position.set(0, 0.132, -0.012);
  headGroup.add(cap);

  const back = new THREE.Mesh(new THREE.SphereGeometry(0.118, 18, 14), hairMat);
  back.scale.set(0.94, 0.96, 0.72);
  back.position.set(0, 0.115, -0.068);
  headGroup.add(back);

  const style = profile.hairStyle || "short";
  if (style === "bun") {
    const bun = new THREE.Mesh(new THREE.SphereGeometry(0.068, 16, 14), hairMat);
    bun.position.set(0, 0.185, -0.125);
    headGroup.add(bun);
  } else if (style === "bob") {
    for (const sx of [-0.105, 0.105]) {
      const side = new THREE.Mesh(new THREE.CapsuleGeometry(0.044, 0.11, 8, 12), hairMat);
      side.position.set(sx, 0.08, -0.025);
      headGroup.add(side);
    }
    const rearBob = new THREE.Mesh(new THREE.BoxGeometry(0.21, 0.13, 0.08), hairMat);
    rearBob.position.set(0, 0.06, -0.085);
    headGroup.add(rearBob);
  } else if (style === "wavy") {
    for (const sx of [-0.108, 0.108]) {
      const wave = new THREE.Mesh(new THREE.CapsuleGeometry(0.042, 0.20, 8, 12), hairMat);
      wave.position.set(sx, 0.04, -0.045);
      wave.rotation.z = sx > 0 ? 0.12 : -0.12;
      headGroup.add(wave);
    }
    const longBack = new THREE.Mesh(new THREE.CapsuleGeometry(0.088, 0.18, 8, 12), hairMat);
    longBack.scale.set(1.15, 1.0, 0.55);
    longBack.position.set(0, 0.03, -0.095);
    headGroup.add(longBack);
  } else if (style === "parted") {
    const wave = new THREE.Mesh(new THREE.SphereGeometry(0.092, 16, 12), hairMat);
    wave.scale.set(1.12, 0.5, 0.9);
    wave.position.set(0.025, 0.232, 0.022);
    wave.rotation.z = -0.14;
    headGroup.add(wave);
  } else if (style === "pompadour") {
    const puff = new THREE.Mesh(new THREE.CapsuleGeometry(0.056, 0.09, 8, 12), hairMat);
    puff.rotation.z = Math.PI / 2;
    puff.position.set(0, 0.242, 0.035);
    headGroup.add(puff);
  }
}

function buildHumanCharacter(profile) {
  const group = new THREE.Group();
  const bodyGroup = new THREE.Group();
  group.add(bodyGroup);

  const skinMat = new THREE.MeshStandardMaterial({ color: profile.skin, roughness: 0.72, metalness: 0.02 });
  const suitMat = new THREE.MeshStandardMaterial({ color: profile.suitColor, roughness: 0.66, metalness: 0.08 });
  const hairMat = new THREE.MeshStandardMaterial({ color: profile.hairColor, roughness: 0.78, metalness: 0.04 });
  const shirtMat = new THREE.MeshStandardMaterial({ color: "#f8fafc", roughness: 0.65 });
  const pantMat = new THREE.MeshStandardMaterial({ color: profile.isSecurity ? "#0f172a" : "#1f2937", roughness: 0.76 });
  const shoeMat = new THREE.MeshStandardMaterial({ color: "#18181b", roughness: 0.35, metalness: 0.25 });
  const brassMat = new THREE.MeshStandardMaterial({ color: "#d4af37", metalness: 0.85, roughness: 0.25 });

  // Hips / Pelvis
  const hips = new THREE.Group();
  hips.position.set(0, 0.90, 0);
  bodyGroup.add(hips);
  const pelvis = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.148, 0.12, 16), pantMat);
  pelvis.scale.set(1.06, 1.0, 0.74);
  hips.add(pelvis);

  // Spine & Tailored Blazer Torso
  const spine = new THREE.Group();
  spine.position.set(0, 0.06, 0);
  hips.add(spine);

  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.185, 0.145, 0.44, 18), suitMat);
  torso.scale.set(1.08, 1.0, 0.68);
  torso.position.set(0, 0.24, 0);
  spine.add(torso);

  // Crisp white shirt V-front & collar
  const shirtFront = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.025, 0.28, 10), shirtMat);
  shirtFront.position.set(0, 0.31, 0.095);
  shirtFront.scale.set(1.15, 1.0, 0.45);
  spine.add(shirtFront);

  // Tailored blazer lapels
  for (const sx of [-1, 1]) {
    const lapel = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.24, 0.025), suitMat);
    lapel.position.set(sx * 0.068, 0.32, 0.105);
    lapel.rotation.z = sx * 0.24;
    lapel.rotation.y = -sx * 0.18;
    spine.add(lapel);
  }

  // Tie OR Pearl Necklace + Pin / Security Shield & Epaulettes
  if (profile.tieColor) {
    const tieMat = new THREE.MeshStandardMaterial({ color: profile.tieColor, roughness: 0.45, metalness: 0.12 });
    const tie = new THREE.Mesh(new THREE.BoxGeometry(0.042, 0.22, 0.02), tieMat);
    tie.position.set(0, 0.29, 0.118);
    spine.add(tie);
  } else if (profile.necklace) {
    const pearlMat = new THREE.MeshStandardMaterial({ color: "#fef9e7", roughness: 0.22, metalness: 0.35 });
    for (let i = -3; i <= 3; i++) {
      const a = i * 0.24;
      const bead = new THREE.Mesh(new THREE.SphereGeometry(0.013, 8, 8), pearlMat);
      bead.position.set(Math.sin(a) * 0.075, 0.42 - Math.cos(a) * 0.025, 0.088 + Math.cos(a) * 0.02);
      spine.add(bead);
    }
  }
  if (profile.isSecurity) {
    const shield = new THREE.Mesh(new THREE.BoxGeometry(0.048, 0.058, 0.014), brassMat);
    shield.position.set(0.095, 0.34, 0.122);
    spine.add(shield);
    for (const sx of [-0.18, 0.18]) {
      const ep = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.022, 0.065), brassMat);
      ep.position.set(sx, 0.46, 0);
      spine.add(ep);
    }
  } else {
    const pin = new THREE.Mesh(new THREE.SphereGeometry(0.012, 8, 8), brassMat);
    pin.position.set(0.095, 0.36, 0.122);
    spine.add(pin);
  }

  // Smooth Neck & Head with Unique Painted Face Texture
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.054, 0.10, 12), skinMat);
  neck.position.set(0, 0.49, 0);
  spine.add(neck);

  const headGroup = new THREE.Group();
  headGroup.position.set(0, 0.54, 0);
  spine.add(headGroup);

  const faceTex = makeHumanFaceTexture(profile);
  const headMat = new THREE.MeshStandardMaterial({ map: faceTex, roughness: 0.68, metalness: 0.02 });
  const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.125, 24, 20), headMat);
  headMesh.scale.set(0.92, 1.08, 0.96);
  headMesh.rotation.y = -Math.PI / 2; // Maps canvas center (128,128) cleanly to +Z!
  headMesh.position.set(0, 0.12, 0);
  headGroup.add(headMesh);

  // Subtle 3D Nose & Ears
  const nose = new THREE.Mesh(new THREE.SphereGeometry(0.017, 10, 10), skinMat);
  nose.scale.set(0.85, 1.15, 1.25);
  nose.position.set(0, 0.11, 0.116);
  headGroup.add(nose);
  for (const sx of [-0.112, 0.112]) {
    const ear = new THREE.Mesh(new THREE.SphereGeometry(0.026, 10, 10), skinMat);
    ear.scale.set(0.55, 1.05, 0.8);
    ear.position.set(sx, 0.12, 0.0);
    headGroup.add(ear);
  }

  // Optional Sleek Dark-Rimmed Eyeglasses
  if (profile.glasses) {
    const frameMat = new THREE.MeshStandardMaterial({ color: "#111827", metalness: 0.65, roughness: 0.25 });
    for (const sx of [-0.044, 0.044]) {
      const rim = new THREE.Mesh(new THREE.TorusGeometry(0.026, 0.004, 8, 18), frameMat);
      rim.position.set(sx, 0.132, 0.116);
      headGroup.add(rim);
    }
    const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.032, 0.006, 0.006), frameMat);
    bridge.position.set(0, 0.132, 0.116);
    headGroup.add(bridge);
    for (const sx of [-0.072, 0.072]) {
      const temple = new THREE.Mesh(new THREE.BoxGeometry(0.005, 0.005, 0.11), frameMat);
      temple.position.set(sx * 1.18, 0.132, 0.062);
      headGroup.add(temple);
    }
  }

  // Hair & Optional Peaked Security Cap
  addHairStyle(headGroup, profile, hairMat);
  if (profile.isSecurity) {
    const capMat = new THREE.MeshStandardMaterial({ color: "#0f172a", roughness: 0.45, metalness: 0.25 });
    const crown = new THREE.Mesh(new THREE.CylinderGeometry(0.126, 0.132, 0.078, 18), capMat);
    crown.position.set(0, 0.228, 0); headGroup.add(crown);
    const brim = new THREE.Mesh(new THREE.CylinderGeometry(0.134, 0.146, 0.018, 18), capMat);
    brim.position.set(0, 0.194, 0.052); headGroup.add(brim);
    const badge = new THREE.Mesh(new THREE.BoxGeometry(0.046, 0.032, 0.012), new THREE.MeshBasicMaterial({ color: "#fbbf24" }));
    badge.position.set(0, 0.228, 0.128); headGroup.add(badge);
  }

  // Articulated Arms (shoulders -> upper arm -> elbow -> forearm -> cuff -> hand)
  const makeArm = (side) => {
    const armPivot = new THREE.Group();
    armPivot.position.set(side * 0.22, 0.42, 0);
    const shoulder = new THREE.Mesh(new THREE.SphereGeometry(0.056, 12, 12), suitMat);
    armPivot.add(shoulder);
    const upperArm = new THREE.Mesh(new THREE.CapsuleGeometry(0.046, 0.19, 8, 12), suitMat);
    upperArm.position.set(0, -0.14, 0);
    armPivot.add(upperArm);

    const foreArmPivot = new THREE.Group();
    foreArmPivot.position.set(0, -0.28, 0);
    armPivot.add(foreArmPivot);
    const elbow = new THREE.Mesh(new THREE.SphereGeometry(0.042, 10, 10), suitMat);
    foreArmPivot.add(elbow);
    const foreArm = new THREE.Mesh(new THREE.CapsuleGeometry(0.039, 0.17, 8, 12), suitMat);
    foreArm.position.set(0, -0.12, 0);
    foreArmPivot.add(foreArm);
    const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.038, 0.036, 0.032, 10), shirtMat);
    cuff.position.set(0, -0.23, 0);
    foreArmPivot.add(cuff);
    const hand = new THREE.Mesh(new THREE.SphereGeometry(0.038, 12, 10), skinMat);
    hand.scale.set(0.85, 1.15, 0.65);
    hand.position.set(0, -0.275, 0);
    foreArmPivot.add(hand);

    spine.add(armPivot);
    return { armPivot, foreArmPivot, hand };
  };
  const leftArm = makeArm(1);
  const rightArm = makeArm(-1);

  // Articulated Legs (thigh -> knee -> shin -> leather dress shoe resting at y = 0)
  const makeLeg = (side) => {
    const legPivot = new THREE.Group();
    legPivot.position.set(side * 0.095, -0.02, 0);
    const thigh = new THREE.Mesh(new THREE.CapsuleGeometry(0.064, 0.30, 8, 12), pantMat);
    thigh.position.set(0, -0.21, 0);
    legPivot.add(thigh);

    const kneePivot = new THREE.Group();
    kneePivot.position.set(0, -0.42, 0);
    legPivot.add(kneePivot);
    const shin = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.31, 8, 12), pantMat);
    shin.position.set(0, -0.205, 0);
    kneePivot.add(shin);
    const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.088, 0.06, 0.19), shoeMat);
    shoe.position.set(0, -0.43, 0.045);
    kneePivot.add(shoe);

    hips.add(legPivot);
    return { legPivot, kneePivot };
  };
  const leftLeg = makeLeg(1);
  const rightLeg = makeLeg(-1);

  group.scale.setScalar(profile.heightScale || 1.0);
  group.traverse((o) => {
    if (o.isMesh) {
      o.castShadow = true;
      o.frustumCulled = false;
    }
  });

  return {
    group,
    faceTex,
    parts: {
      bodyGroup, hips, spine, headGroup,
      leftArmPivot: leftArm.armPivot, leftForeArmPivot: leftArm.foreArmPivot,
      rightArmPivot: rightArm.armPivot, rightForeArmPivot: rightArm.foreArmPivot,
      rightHandAnchor: rightArm.foreArmPivot,
      leftLegPivot: leftLeg.legPivot, leftKneePivot: leftLeg.kneePivot,
      rightLegPivot: rightLeg.legPivot, rightKneePivot: rightLeg.kneePivot,
    },
  };
}

function createHumanRigController(charObj, { mode = "idle", holdsCard = false, phaseOffset = 0, seatStyle = "typing" } = {}) {
  const p = charObj.parts;
  let currentMode = mode;
  let phase = phaseOffset;
  let cashHandoffTimer = 0;

  const updatePose = (dt, now) => {
    const t = now * 0.001 + phaseOffset;

    if (currentMode === "seated") {
      p.bodyGroup.position.y = 0;
      p.hips.position.y = 0.56;
      p.leftLegPivot.rotation.set(-1.48, 0, 0);
      p.rightLegPivot.rotation.set(-1.48, 0, 0);
      p.leftKneePivot.rotation.set(1.46, 0, 0);
      p.rightKneePivot.rotation.set(1.46, 0, 0);

      if (cashHandoffTimer > 0) {
        cashHandoffTimer = Math.max(0, cashHandoffTimer - dt);
        const reach = Math.sin(Math.min(1, cashHandoffTimer / 1.35) * Math.PI);
        p.leftArmPivot.rotation.set(-0.62, 0, 0.10);
        p.leftForeArmPivot.rotation.x = -0.82;
        p.rightArmPivot.rotation.set(-0.62 - reach * 0.56, 0, -0.10 + reach * 0.05);
        p.rightForeArmPivot.rotation.x = -0.82 + reach * 0.47;
        p.spine.rotation.set(reach * 0.16, 0, 0);
        p.headGroup.rotation.set(0.06, 0, 0);
        return;
      }

      const breath = Math.sin(t * 2.1) * 0.025;
      if (seatStyle === "manager") {
        // Composed upright manager: left arm on armrest, right hand poised on desk, wide calm scan
        p.leftArmPivot.rotation.set(-0.28, 0, 0.14);
        p.leftForeArmPivot.rotation.x = -0.68;
        p.rightArmPivot.rotation.set(-0.54, 0, -0.08);
        p.rightForeArmPivot.rotation.x = -0.78 + Math.sin(t * 1.4) * 0.02;
        p.spine.rotation.set(-0.02 + breath, 0, 0);
        p.headGroup.rotation.set(0.02, Math.sin(t * 0.55) * 0.28, 0);
      } else if (seatStyle === "reviewing") {
        // Slightly turned toward Model B, right hand raised checking notes/display
        p.leftArmPivot.rotation.set(-0.58, 0, 0.08);
        p.leftForeArmPivot.rotation.x = -0.80;
        p.rightArmPivot.rotation.set(-0.74, 0, -0.14);
        p.rightForeArmPivot.rotation.x = -0.96 + Math.sin(t * 2.4) * 0.05;
        p.spine.rotation.set(0.02 + breath, 0.06, 0);
        p.headGroup.rotation.set(0.05, -0.12 + Math.sin(t * 0.75) * 0.18, 0);
      } else {
        // "typing": leaned slightly forward with brisk alternating typing motion, glances to Model A
        p.leftArmPivot.rotation.set(-0.62, 0, 0.10);
        p.rightArmPivot.rotation.set(-0.62, 0, -0.10);
        p.leftForeArmPivot.rotation.x = -0.84 + Math.sin(t * 6.2) * 0.07;
        p.rightForeArmPivot.rotation.x = -0.84 + Math.cos(t * 6.6) * 0.07;
        p.spine.rotation.set(0.06 + breath, -0.03, 0);
        p.headGroup.rotation.set(0.05, 0.10 + Math.sin(t * 0.8) * 0.18, 0);
      }
      return;
    }

    p.hips.position.y = 0.90;
    if (currentMode === "caught") {
      p.bodyGroup.position.y = 0;
      p.leftLegPivot.rotation.set(0, 0, 0);
      p.rightLegPivot.rotation.set(0, 0, 0);
      p.leftKneePivot.rotation.set(0, 0, 0);
      p.rightKneePivot.rotation.set(0, 0, 0);
      const jitter = Math.sin(t * 10.0) * 0.03;
      p.leftArmPivot.rotation.set(-0.95 + jitter, 0, 0.28);
      p.rightArmPivot.rotation.set(-0.95 - jitter, 0, -0.28);
      p.leftForeArmPivot.rotation.x = -1.12;
      p.rightForeArmPivot.rotation.x = -1.12;
      p.spine.rotation.set(-0.04, 0, 0);
      p.headGroup.rotation.set(0.04, Math.sin(t * 4.0) * 0.18, 0);
      return;
    }

    if (currentMode === "escort_tap") {
      p.bodyGroup.position.y = 0;
      p.leftLegPivot.rotation.set(0, 0, 0);
      p.rightLegPivot.rotation.set(0, 0, 0);
      p.leftKneePivot.rotation.set(0, 0, 0);
      p.rightKneePivot.rotation.set(0, 0, 0);
      p.leftArmPivot.rotation.set(-0.25, 0, 0.10);
      p.leftForeArmPivot.rotation.x = -0.35;
      p.rightArmPivot.rotation.set(-1.05, 0, -0.14);
      p.rightForeArmPivot.rotation.x = -0.45;
      p.spine.rotation.set(0.08, -0.12, 0);
      p.headGroup.rotation.set(0.02, -0.1, 0);
      return;
    }

    if (currentMode === "walk") {
      phase += dt * 7.2;
      const s = Math.sin(phase);
      p.leftLegPivot.rotation.set(-s * 0.48, 0, 0);
      p.rightLegPivot.rotation.set(s * 0.48, 0, 0);
      p.leftKneePivot.rotation.set(Math.max(0, -Math.sin(phase - 0.35)) * 0.65, 0, 0);
      p.rightKneePivot.rotation.set(Math.max(0, Math.sin(phase - 0.35)) * 0.65, 0, 0);

      p.leftArmPivot.rotation.set(s * 0.38, 0, 0.08);
      p.leftForeArmPivot.rotation.x = -0.22 - Math.max(0, -s) * 0.25;
      p.rightArmPivot.rotation.set(holdsCard ? -0.56 - s * 0.10 : -s * 0.38, 0, -0.08);
      p.rightForeArmPivot.rotation.x = holdsCard ? -0.78 : -0.22 - Math.max(0, s) * 0.25;

      p.spine.rotation.set(0.03, -s * 0.06, 0);
      p.headGroup.rotation.set(0, Math.sin(t * 0.6) * 0.06, 0);
      p.bodyGroup.position.y = Math.abs(Math.cos(phase)) * 0.035;
      return;
    }

    if (currentMode === "run") {
      phase += dt * 12.2;
      const s = Math.sin(phase);
      p.leftLegPivot.rotation.set(-s * 0.76, 0, 0);
      p.rightLegPivot.rotation.set(s * 0.76, 0, 0);
      p.leftKneePivot.rotation.set(Math.max(0, -Math.sin(phase - 0.35)) * 1.05, 0, 0);
      p.rightKneePivot.rotation.set(Math.max(0, Math.sin(phase - 0.35)) * 1.05, 0, 0);

      p.leftArmPivot.rotation.set(s * 0.68, 0, 0.09);
      p.leftForeArmPivot.rotation.x = -0.68 - Math.max(0, -s) * 0.35;
      p.rightArmPivot.rotation.set(holdsCard ? -0.58 - s * 0.20 : -s * 0.68, 0, -0.09);
      p.rightForeArmPivot.rotation.x = holdsCard ? -0.82 : -0.68 - Math.max(0, s) * 0.35;

      p.spine.rotation.set(0.14, -s * 0.09, 0);
      p.headGroup.rotation.set(-0.08, 0, 0);
      p.bodyGroup.position.y = Math.abs(Math.cos(phase)) * 0.06;
      return;
    }

    // "idle" mode
    p.bodyGroup.position.y = 0;
    p.leftLegPivot.rotation.set(0, 0, 0);
    p.rightLegPivot.rotation.set(0, 0, 0);
    p.leftKneePivot.rotation.set(0, 0, 0);
    p.rightKneePivot.rotation.set(0, 0, 0);
    p.leftArmPivot.rotation.set(0, 0, 0.08);
    p.rightArmPivot.rotation.set(holdsCard ? -0.58 : 0, 0, -0.08);
    p.leftForeArmPivot.rotation.x = -0.18;
    p.rightForeArmPivot.rotation.x = holdsCard ? -0.78 : -0.18;
    p.spine.rotation.set(Math.sin(t * 1.9) * 0.02, 0, 0);
    p.headGroup.rotation.set(0, Math.sin(t * 0.7) * 0.12, 0);
  };

  updatePose(0, performance.now());
  return {
    setMode(m) { currentMode = m; },
    triggerCashHandoff() { cashHandoffTimer = 1.35; },
    update: updatePose,
  };
}

function addStaffLabel(x, y, z, title, sub, cls) {
  const div = document.createElement("div");
  div.className = `guard-label ${cls}`;
  div.innerHTML = `<span class="label-main">${title}</span><span class="label-sub">${sub}</span>`;
  const obj = new CSS2DObject(div); obj.position.set(x, y, z); obj.visible = appState.inLobby;
  worldGroup.add(obj); lobbyLabels.push(obj);
}

function buildHumanStaff() {
  monitorA = buildDeskMonitor(-4.08, 0.34, appState.staff.model_a);
  monitorB = buildDeskMonitor(4.08, -0.34, appState.staff.model_b);

  addStaffLabel(-2.85, 2.04, STAFF_Z + 0.05, "Arthur", "Desk 1", "amber");
  addStaffLabel(0, 2.04, STAFF_Z - 0.08, "Daniel", "Desk 2", "amber");
  addStaffLabel(2.85, 2.04, STAFF_Z + 0.05, "Lucas", "Desk 3", "cyan");
  addStaffLabel(GUARD_HOME.x, 2.38, GUARD_HOME.z, "Marcus", "Security", "cyan");

  // 1) THREE DISTINCT SEATED HUMAN RECEPTIONISTS (staggered depth, angle & posture)
  const seats = [
    { key: "a", x: -2.85, z: STAFF_Z + 0.05, rotY: 0.14, seatStyle: "typing", phase: 0.0 },
    { key: "m", x: 0.0, z: STAFF_Z - 0.08, rotY: 0.0, seatStyle: "manager", phase: 1.1 },
    { key: "b", x: 2.85, z: STAFF_Z + 0.05, rotY: -0.14, seatStyle: "reviewing", phase: 2.2 },
  ];
  for (const sp of seats) {
    const ch = buildHumanCharacter(STAFF_PROFILES[sp.key]);
    ch.group.position.set(sp.x, 0, sp.z);
    ch.group.rotation.y = sp.rotY;
    ch.group.traverse((o) => {
      if (o.isMesh) { o.userData.staffKey = sp.key; hoverTargets.push(o); }
    });
    worldGroup.add(ch.group);
    receptionistControllers.push(createHumanRigController(ch, { mode: "seated", seatStyle: sp.seatStyle, phaseOffset: sp.phase }));
  }

  // 2) DISTINCT HUMAN SECURITY OFFICER (Officer Marcus)
  const sec = buildHumanCharacter(STAFF_PROFILES.g);
  sec.group.position.copy(GUARD_HOME);
  sec.group.traverse((o) => {
    if (o.isMesh) { o.userData.staffKey = "g"; hoverTargets.push(o); }
  });
  worldGroup.add(sec.group);
  guardRoot = sec.group;
  guardController = createHumanRigController(sec, { mode: "idle" });
}

// =============================================================================
// 7. Split Sparks & Shockwaves
// =============================================================================
function buildSplitSparks() {
  const count = 110;
  const pos = new Float32Array(count * 3), vel = new Float32Array(count * 3);
  const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  splitSparks = new THREE.Points(geo, new THREE.PointsMaterial({ color: "#fde047", size: 0.14, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
  splitSparks.userData.vel = vel; splitSparks.userData.life = 0;
  worldGroup.add(splitSparks);
}

function triggerSplitSparks() {
  const pos = splitSparks.geometry.attributes.position.array, vel = splitSparks.userData.vel;
  for (let i = 0; i < pos.length / 3; i++) {
    pos[i * 3] = (Math.random() - 0.5) * 5.6; pos[i * 3 + 1] = 2.0 + (Math.random() - 0.5) * 1.1; pos[i * 3 + 2] = COUNTER_Z;
    vel[i * 3] = (Math.random() - 0.5) * 3.0; vel[i * 3 + 1] = Math.random() * 2.5 + 0.4; vel[i * 3 + 2] = (Math.random() - 0.5) * 2.0;
  }
  splitSparks.geometry.attributes.position.needsUpdate = true; splitSparks.userData.life = 1.4;
}

function spawnShockwave(pos, colorHex, maxScale = 2.0, duration = 0.6) {
  const mat = new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false });
  const ring = new THREE.Mesh(SHARED_RING_GEO, mat);
  ring.position.set(pos.x, 0.08, pos.z); ring.rotation.x = Math.PI / 2;
  worldGroup.add(ring);
  let t = 0;
  activeEffects.push({
    update(dt) {
      t += dt; const p = Math.min(1, t / duration);
      ring.scale.setScalar(0.35 + p * maxScale); mat.opacity = (1 - p) * 0.9;
      if (p >= 1) { worldGroup.remove(ring); mat.dispose(); return false; }
      return true;
    },
  });
}

function spawnExplosion(pos, colorHex, count = 12) {
  for (let i = 0; i < count; i++) {
    const mat = new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 1, blending: THREE.AdditiveBlending, depthWrite: false });
    const spark = new THREE.Mesh(SHARED_SPARK_GEO, mat);
    spark.position.copy(pos);
    const vel = new THREE.Vector3((Math.random() - 0.5) * 4.5, Math.random() * 3.5 + 0.6, (Math.random() - 0.5) * 4.5);
    worldGroup.add(spark);
    let t = 0; const life = 0.4 + Math.random() * 0.35;
    activeEffects.push({
      update(dt) {
        t += dt; spark.position.addScaledVector(vel, dt); vel.y -= 7.2 * dt;
        const p = Math.min(1, t / life); mat.opacity = 1 - p; spark.scale.setScalar(1 - p * 0.65);
        if (p >= 1) { worldGroup.remove(spark); mat.dispose(); return false; }
        return true;
      },
    });
  }
}

function orientBeam(mesh, fromVec, toVec) {
  const dir = new THREE.Vector3().subVectors(toVec, fromVec);
  mesh.position.copy(fromVec).addScaledVector(dir, 0.5);
  mesh.scale.set(1, Math.max(0.01, dir.length()), 1);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
}

// =============================================================================
// 8. Click-the-Doors Exterior <-> Interior Transition
// =============================================================================
function enterBankLobby() {
  unlockAudio();
  appState.inLobby = true;
  appState.userEntryDoorTimer = 2.8;
  doorHint.classList.add("hidden");
  verdictStrip.classList.remove("hidden");
  liveFeedPanel.classList.remove("hidden");
  btnViewToggle.classList.remove("hidden");
  btnViewToggle.textContent = "🏛 Exterior";
  for (const lbl of lobbyLabels) lbl.visible = true;
  appState.cameraGoal = { pos: LOBBY_CAM_POS.clone(), target: LOBBY_CAM_TARGET.clone(), resetUp: true };
  cardStatus.textContent = "Inside Banque Européenne — send walking customers with + Fraud / + Normal, Burst ×5, Live Stream, or Batch Paste!";
  startLobbyAmbience();
  speakBankVoice("Welcome to Banque Européenne.", "pa");
}

function goOutsideBank() {
  appState.inLobby = false;
  appState.inspectKey = null;
  appState.doorsOpenTarget = 0;
  stopLobbyAmbience();
  stopBankVoice();
  inspectBanner.classList.add("hidden");
  doorHint.classList.remove("hidden");
  verdictStrip.classList.add("hidden");
  liveFeedPanel.classList.add("hidden");
  btnViewToggle.classList.add("hidden");
  for (const lbl of lobbyLabels) lbl.visible = false;
  appState.cameraGoal = { pos: EXTERIOR_CAM_POS.clone(), target: EXTERIOR_CAM_TARGET.clone(), resetUp: true };
}

// =============================================================================
// 9. Walking Human Customers (Multi-Transaction, Queued & Collision-Free!)
// =============================================================================
function setPillState(el, text, cls) { el.textContent = text; el.className = `v-pill ${cls}`; }

function updateStatsUI() {
  totalScannedEl.textContent = `${appState.stats.total} scanned`;
  scoreATp.textContent = appState.stats.a.tp; scoreAFn.textContent = appState.stats.a.fn; scoreAFp.textContent = appState.stats.a.fp;
  scoreBTp.textContent = appState.stats.b.tp; scoreBFn.textContent = appState.stats.b.fn; scoreBFp.textContent = appState.stats.b.fp;
}

function pushFeedRow(cardObj, res, outcome) {
  appState.feedRows.unshift({
    id: cardObj.id || "cust",
    amt: `$${Number(cardObj.amount).toFixed(0)}`,
    aPct: `${(res.model_a.fraud_probability * 100).toFixed(0)}%`,
    bPct: `${(res.model_b.fraud_probability * 100).toFixed(0)}%`,
    outcome,
  });
  if (appState.feedRows.length > 8) appState.feedRows.pop();
  txFeedList.innerHTML = appState.feedRows.map((r) =>
    `<div class="feed-row"><span class="feed-id">${r.id} · ${r.amt}</span>` +
    `<span class="feed-probs">A:${r.aPct} B:${r.bPct}</span>` +
    `<span class="feed-badge ${r.outcome}">${r.outcome === "fraud" ? "FRAUD" : r.outcome === "split" ? "SPLIT" : "OK"}</span></div>`
  ).join("");
}

function dispatchGuardWaypoints(waypoints, mode = "run", holdSec = 0) {
  appState.guardWaypoints = waypoints.map((p) => p.clone());
  appState.guardSpeedMode = mode;
  appState.guardHoldTimer = holdSec;
}

function recordCustomerVerdict(cust, res) {
  const { model_a: ma, model_b: mb } = res;
  for (const [key, data] of [["model_a", ma], ["model_b", mb]]) {
    const st = appState.staff[key];
    st.probability = data.fraud_probability; st.label = data.label;
    st.inferenceMs = data.inference_ms; st.baseProbs = data.base_probabilities || null;
  }

  const anyFraud = ma.label === "Fraud" || mb.label === "Fraud";
  const split = ma.label !== mb.label;
  const outcome = split ? "split" : anyFraud ? "fraud" : "cleared";
  cust.outcome = outcome; cust.result = res;

  appState.stats.total++;
  const truth = cust.cardObj.true_label;
  if (truth === 0 || truth === 1) {
    for (const [key, m] of [["a", ma], ["b", mb]]) {
      const pred = m.label === "Fraud" ? 1 : 0;
      if (truth === 1 && pred === 1) appState.stats[key].tp++;
      else if (truth === 1 && pred === 0) appState.stats[key].fn++;
      else if (truth === 0 && pred === 1) appState.stats[key].fp++;
    }
  }
  updateStatsUI(); pushFeedRow(cust.cardObj, res, outcome);

  setPillState(pillA, `Paper A (RF): ${(ma.fraud_probability * 100).toFixed(1)}% ${ma.label === "Fraud" ? "⚠" : "✓"}`, ma.label === "Fraud" ? "fraud" : "cleared");
  setPillState(pillB, `Paper B (DL): ${(mb.fraud_probability * 100).toFixed(1)}% ${mb.label === "Fraud" ? "⚠" : "✓"}`, mb.label === "Fraud" ? "fraud" : "cleared");

  const compact = activeCustomers.length > 1 || appState.streaming;
  const laneX = LANE_X[cust.lane];

  if (outcome === "split") {
    cust.tagDiv.className = "cust-tag split";
    cust.tagDiv.textContent = `$${Number(cust.cardObj.amount).toFixed(0)} · MANAGER OFFICE`;
    cust.waypoints = [
      { x: laneX, z: CROSS_AISLE_Z },
      { x: LEFT_CORRIDOR_X, z: CROSS_AISLE_Z },
      { x: LEFT_CORRIDOR_X, z: -5.55, waitDoor: "review" },
      { x: LEFT_CORRIDOR_X, z: -8.1 },
    ];
    cust.phase = "awaiting_review_dir";
    cust.phaseTime = 0;
    cust.speechDone = false;
    cust.speedMode = "walk";
    appState.splitFlash = 1.6;
    appState.shutterTargetScale = 0.001;
    splitBanner.classList.remove("hidden");
    setPillState(pillVault, "MANAGER REVIEW ⚡", "split");
    drawStatusSign("SPLIT VERDICT · PLEASE GO TO MANAGER OFFICE", "#fef3c7", "#451a03", "#f59e0b");
    triggerSplitSparks();
    spawnShockwave(cust.root.position, "#f59e0b", 2.0, 0.6);
    playClashSound({ compact });
    speakBankVoice("Please go to the manager office for review.", "receptionist", {
      onDone: () => { cust.speechDone = true; },
    });
  } else if (outcome === "fraud") {
    cust.tagDiv.className = "cust-tag fraud";
    cust.tagDiv.textContent = `$${Number(cust.cardObj.amount).toFixed(0)} · FRAUD · WAIT GUARD`;
    // Fraudster STAYS right at reception with hands up until Officer Marcus physically arrives!
    cust.phase = "awaiting_guard";
    cust.phaseTime = 0;
    cust.rig.setMode("caught");
    const ringMat = new THREE.MeshBasicMaterial({ color: "#ef4444", transparent: true, opacity: 0.78, side: THREE.DoubleSide });
    const alertRing = new THREE.Mesh(new THREE.RingGeometry(0.46, 0.60, 32), ringMat);
    alertRing.rotation.x = -Math.PI / 2;
    alertRing.position.y = 0.03;
    cust.root.add(alertRing);
    cust.alertRing = alertRing;
    appState.fraudQueue.push(cust);

    appState.fraudFlash = 2.6;
    appState.shutterTargetScale = 1.0;
    splitBanner.classList.add("hidden");
    setPillState(pillVault, "SECURITY ESCORT ⚠", "fraud");
    drawStatusSign("FRAUD ALERT · SECURITY OFFICER DISPATCHED", "#fee2e2", "#450a0a", "#ef4444");
    spawnShockwave(cust.root.position, "#ef4444", 2.3, 0.65);
    spawnExplosion(new THREE.Vector3(cust.root.position.x, 1.4, cust.root.position.z), "#ef4444", 12);
    if (!prefersReducedMotion) appState.cameraShake = Math.max(appState.cameraShake, 0.16);
    playFireAlarm({ compact });
    const laneNum = cust.lane + 1;
    setTimeout(() => {
      if (!activeCustomers.includes(cust)) return;
      playSecurityRadioChirp();
      speakBankVoice(`Fraud at counter ${laneNum}! Security dispatched.`, "security", { priority: "high" });
    }, compact ? 450 : 900);
  } else {
    // NORMAL: Seated receptionist leans forward and hands green cash stack directly across desk!
    cust.tagDiv.className = "cust-tag cleared";
    cust.tagDiv.textContent = `$${Number(cust.cardObj.amount).toFixed(0)} · RECEIVING CASH`;
    cust.phase = "receiving_cash";
    cust.phaseTime = 0;
    if (receptionistControllers[cust.lane]) {
      receptionistControllers[cust.lane].triggerCashHandoff();
    }
    const cashMesh = makeCashStackMesh();
    cashMesh.position.set(laneX - 0.16, 1.04, COUNTER_Z - 0.10);
    worldGroup.add(cashMesh);
    cust.cashMesh = cashMesh;

    appState.clearedFlash = 1.6;
    appState.shutterTargetScale = 0.001;
    splitBanner.classList.add("hidden");
    setPillState(pillVault, "CASH DISPENSED ✓", "cleared");
    drawStatusSign("APPROVED · CASH DISPENSED BY RECEPTIONIST", "#a7f3d0", "#022c22", "#10b981");
    spawnShockwave(cust.root.position, "#10b981", 1.9, 0.55);
    playClearedTick({ compact });
    playCashDispenseSound();
    cust.speechDone = false;
    speakBankVoice("Approved, here is your cash.", "receptionist", {
      onDone: () => { cust.speechDone = true; },
    });
  }

  monitorA.lastProb = -1;
  monitorB.lastProb = -1;
  updateApiBadge();
}

function disposeCustomer(cust) {
  if ((cust.outcome === "cleared" || cust.outcome === "split") && appState.lastVoiceRole === "receptionist") {
    stopBankVoice();
  }
  cust.root.remove(cust.tagObj);
  if (cust.tagDiv && cust.tagDiv.parentNode) cust.tagDiv.parentNode.removeChild(cust.tagDiv);
  if (cust.cashMesh) {
    if (cust.cashMesh.parent) cust.cashMesh.parent.remove(cust.cashMesh);
    cust.cashMesh.traverse((o) => {
      if (o.isMesh) { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); }
    });
  }
  if (cust.alertRing) {
    cust.root.remove(cust.alertRing);
    if (cust.alertRing.geometry) cust.alertRing.geometry.dispose();
    if (cust.alertRing.material) cust.alertRing.material.dispose();
  }
  worldGroup.remove(cust.root);
  worldGroup.remove(cust.beamA);
  worldGroup.remove(cust.beamB);
  cust.beamAMat.dispose();
  cust.beamBMat.dispose();
  if (cust.faceTex) cust.faceTex.dispose();
  const mats = new Set();
  const geos = new Set();
  cust.root.traverse((o) => {
    if (o.isMesh && !o.userData.shared) {
      if (o.geometry && o.geometry !== SHARED_CARD_PROP_GEO) geos.add(o.geometry);
      if (Array.isArray(o.material)) o.material.forEach((m) => { if (m && m !== SHARED_CARD_PROP_MAT) mats.add(m); });
      else if (o.material && o.material !== SHARED_CARD_PROP_MAT) mats.add(o.material);
    }
  });
  mats.forEach((m) => m.dispose());
  geos.forEach((g) => g.dispose());
}

function spawnCustomerTransaction(cardObj, explicitLane = null) {
  if (!appState.inLobby) enterBankLobby();
  clearError();
  appState.lastCard = cardObj;
  const txSec = Number(cardObj.time ?? (cardObj.features && cardObj.features[0]));
  if (cardObj.isCustomTx && Number.isFinite(txSec)) {
    appState.clockOverrideSec = txSec;
    appState.clockLastDrawnKey = "";
  } else if (appState.clockOverrideSec !== null) {
    appState.clockOverrideSec = null;
    appState.clockLastDrawnKey = "";
  }

  const laneIdx = appState.nextLane++;
  const lane = explicitLane !== null ? explicitLane % LANE_X.length : laneIdx % LANE_X.length;
  const root = new THREE.Group();
  root.position.set(0, 0, CUSTOMER_SPAWN_Z);
  root.rotation.y = Math.PI; // face -Z through the entrance doors into the lobby

  const profile = CUSTOMER_PROFILES[laneIdx % CUSTOMER_PROFILES.length];
  const ch = buildHumanCharacter(profile);
  const model = ch.group;
  root.add(model);

  // Small realistic credit card held cleanly in customer's right hand (meter space)
  const cardProp = new THREE.Mesh(SHARED_CARD_PROP_GEO, SHARED_CARD_PROP_MAT);
  cardProp.userData.shared = true;
  cardProp.position.set(0, -0.28, 0.06);
  ch.parts.rightHandAnchor.add(cardProp);

  // Crisp floating customer transaction pill
  const tagDiv = document.createElement("div");
  tagDiv.className = "cust-tag";
  tagDiv.textContent = `$${Number(cardObj.amount).toFixed(0)} · ${cardObj.true_label === 1 ? "CHECKING" : "TX"}`;
  const tagObj = new CSS2DObject(tagDiv);
  tagObj.position.set(0, 2.08, 0);
  root.add(tagObj);

  worldGroup.add(root);

  // Verification scanner rays from Receptionist A & B desk monitors
  const beamAMat = new THREE.MeshBasicMaterial({ color: "#f59e0b", transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
  const beamBMat = new THREE.MeshBasicMaterial({ color: "#22d3ee", transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false });
  const beamA = new THREE.Mesh(SHARED_BEAM_GEO, beamAMat);
  const beamB = new THREE.Mesh(SHARED_BEAM_GEO, beamBMat);
  worldGroup.add(beamA); worldGroup.add(beamB);

  const rig = createHumanRigController(ch, { mode: "walk", holdsCard: true, phaseOffset: Math.random() * Math.PI * 2 });

  const cust = {
    cardObj, lane, root, model, parts: ch.parts, faceTex: ch.faceTex, rig, tagDiv, tagObj,
    beamA, beamB, beamAMat, beamBMat,
    cashMesh: null, alertRing: null,
    phase: "approaching", // "approaching" | "scanning" | "receiving_cash" | "awaiting_guard" | "escorted" | "exiting"
    phaseTime: 0,
    entryWaypoints: [
      { x: 0, z: 10.1, waitDoor: "entrance" },
      { x: 0, z: 6.2 },
      { x: LANE_X[lane], z: 5.5 },
    ],
    waypoints: [], speedMode: "walk",
    result: null, outcome: null, predictDone: false, predictErr: null,
  };
  activeCustomers.push(cust);
  pillFlight.textContent = `In Flight: ${activeCustomers.length}`;
  cardStatus.textContent = `Customer (${cardObj.id}, $${Number(cardObj.amount).toFixed(2)}) walking to Desk ${lane + 1} · Active: ${activeCustomers.length}`;

  // Score live asynchronously while the human customer walks toward the counter!
  predict(cardObj.features, appState.threshold)
    .then((res) => { cust.result = res; cust.predictDone = true; })
    .catch((err) => { cust.predictErr = err; cust.predictDone = true; showError(err.message); });
}

// =============================================================================
// 10. Samples, Multi-Customer Burst, Live Stream & All 7 List Formats
// =============================================================================
async function ensureSamples() {
  if (!appState.samplesCache) {
    loadingOverlay.classList.remove("hidden"); loadingText.textContent = "Loading real test transactions…";
    try { appState.samplesCache = await getSamples(); updateApiBadge(); }
    finally { loadingOverlay.classList.add("hidden"); }
  }
  return appState.samplesCache;
}

async function launchRandomCard(kind) {
  unlockAudio();
  try {
    const s = await ensureSamples();
    const list = kind === "fraud" ? s.fraud : s.normal;
    spawnCustomerTransaction(list[Math.floor(Math.random() * list.length)]);
  } catch (err) { showError(err.message, () => launchRandomCard(kind)); }
}

async function launchBurst(count = 5) {
  unlockAudio();
  try {
    const s = await ensureSamples();
    const pool = [...s.fraud, ...s.normal];
    for (let i = 0; i < count; i++) {
      const pick = pool[Math.floor(Math.random() * pool.length)];
      setTimeout(() => spawnCustomerTransaction(pick, i % 3), i * 380);
    }
  } catch (err) { showError(err.message, () => launchBurst(count)); }
}

function toggleLiveStream() {
  unlockAudio();
  if (appState.streaming) {
    clearInterval(appState.streamTimer); appState.streamTimer = null; appState.streaming = false;
    btnStreamToggle.textContent = "⚡ Live Stream"; btnStreamToggle.setAttribute("aria-pressed", "false");
    btnStreamToggle.classList.remove("btn-stream-on");
    return;
  }
  ensureSamples().then((s) => {
    const pool = [...s.fraud, ...s.normal];
    appState.streaming = true;
    btnStreamToggle.textContent = "■ Stop Stream"; btnStreamToggle.setAttribute("aria-pressed", "true");
    btnStreamToggle.classList.add("btn-stream-on");
    const fire = () => { if (activeCustomers.length >= 6) return; spawnCustomerTransaction(pool[Math.floor(Math.random() * pool.length)]); };
    fire();
    appState.streamTimer = setInterval(fire, 1450);
  }).catch((err) => showError(err.message, toggleLiveStream));
}

function inferTrueLabel(labelText) {
  const up = String(labelText || "").toUpperCase();
  if (up.includes("FRAUD")) return 1;
  if (up.includes("NORMAL") || up.includes("LEGIT")) return 0;
  return null;
}

function stripBulletPrefix(s) { return s.replace(/^\s*(?:[-*]|\d+[.)])\s+/, "").trim(); }
function parseNumberList(raw) {
  const cleaned = String(raw || "").replace(/[\[\]()]/g, " ").replace(/,\s*$/g, "").trim();
  return cleaned ? cleaned.split(/[\s,;]+/).filter(Boolean).map(Number) : [];
}
function toBatchRow(vals, id, trueLabel = null) {
  if (!Array.isArray(vals) || vals.length !== 30) throw new Error(`${id}: expected 30 numbers, got ${Array.isArray(vals) ? vals.length : 0}.`);
  const nums = vals.map(Number);
  if (nums.some((n) => !Number.isFinite(n))) throw new Error(`${id}: non-numeric entry found.`);
  return { id, true_label: trueLabel, amount: nums[29], time: nums[0], features: nums };
}

function parseBatchFeatures(text) {
  const trimmed = text.trim();
  if (!trimmed) throw new Error("Paste 1 or more lists of 30 raw numeric values.");
  if (trimmed.startsWith("[") || trimmed.startsWith("{")) {
    try {
      const parsed = JSON.parse(trimmed);
      let list;
      if (Array.isArray(parsed)) list = Array.isArray(parsed[0]) ? parsed : [parsed];
      else if (parsed && Array.isArray(parsed.rows)) list = parsed.rows;
      else if (parsed && Array.isArray(parsed.features)) list = [parsed.features];
      else throw new Error("Unsupported JSON shape.");
      return list.map((vals, i) => toBatchRow(vals, `list_${i + 1}`, null));
    } catch { /* fall through */ }
  }
  const chunkRegex = /(?:\[([^\[\]]+)\]|\(([^()]+)\))/g;
  const chunks = []; let match, lastEnd = 0;
  while ((match = chunkRegex.exec(trimmed)) !== null) {
    const inner = match[1] !== undefined ? match[1] : match[2];
    const tailLine = trimmed.slice(lastEnd, match.index).split(/\r?\n/).pop() || "";
    const labelPart = stripBulletPrefix(tailLine.replace(/[:,;]+$/g, "").trim());
    const id = labelPart && !/^[\d.\-+eE\s,;]+$/.test(labelPart) ? labelPart : `list_${chunks.length + 1}`;
    chunks.push(toBatchRow(parseNumberList(inner), id, labelPart ? inferTrueLabel(labelPart) : null));
    lastEnd = chunkRegex.lastIndex;
  }
  if (chunks.length > 0) return chunks;
  const lines = trimmed.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const lineRows = []; let lineError = null;
  for (let i = 0; i < lines.length; i++) {
    let raw = lines[i], id = `row_${i + 1}`, trueLabel = null;
    if (raw.includes(":")) {
      const ci = raw.indexOf(":");
      const prefix = stripBulletPrefix(raw.slice(0, ci).trim());
      raw = raw.slice(ci + 1).trim();
      if (prefix) { id = prefix; trueLabel = inferTrueLabel(prefix); }
    } else { raw = stripBulletPrefix(raw); }
    const nums = parseNumberList(raw);
    if (nums.length !== 30 || nums.some((n) => !Number.isFinite(n))) {
      lineError = new Error(`Line ${i + 1} (${id}): expected 30 finite numbers, got ${nums.length}.`); break;
    }
    lineRows.push(toBatchRow(nums, id, trueLabel));
  }
  if (!lineError && lineRows.length > 0) return lineRows;
  const allNums = parseNumberList(trimmed);
  if (allNums.length === 30 && allNums.every((n) => Number.isFinite(n))) return [toBatchRow(allNums, "list_1", null)];
  if (lineError) throw lineError;
  throw new Error(`Expected 30 numbers per transaction, got ${allNums.length}.`);
}

function updateApiBadge() {
  getApiState();
}
function showError(msg, retryFn = null) { errorText.textContent = msg; appState.lastRetryAction = retryFn; errorBanner.classList.remove("hidden"); }
function clearError() { errorBanner.classList.add("hidden"); errorText.textContent = ""; appState.lastRetryAction = null; }

// =============================================================================
// 11. Click Doors + Staff Inspect Mode + Raycaster Tooltip
// =============================================================================
function enterInspectMode(key) {
  if (!appState.inLobby) return;
  appState.inspectKey = key;
  const st = appState.staff[key];
  const isModel = key === "model_a" || key === "model_b";
  const target = key === "model_a"
    ? new THREE.Vector3(-4.08, 1.48, COUNTER_Z + 0.16)
    : key === "model_b"
      ? new THREE.Vector3(4.08, 1.48, COUNTER_Z + 0.16)
      : key === "g" && guardRoot
        ? new THREE.Vector3(guardRoot.position.x, 1.25, guardRoot.position.z)
        : new THREE.Vector3(key === "a" ? -2.85 : key === "b" ? 2.85 : 0, 1.25, STAFF_Z);
  const offset = isModel ? new THREE.Vector3(0, 0.25, 2.4) : new THREE.Vector3(0, 0.5, 3.6);
  appState.cameraGoal = { target, pos: target.clone().add(offset), resetUp: false };
  inspectBanner.textContent = `Inspecting: ${st.name} — Drag to look around · Esc or click empty space to exit`;
  inspectBanner.classList.remove("hidden");
}

function exitInspectMode() {
  if (!appState.inspectKey) return;
  appState.inspectKey = null;
  inspectBanner.classList.add("hidden");
  appState.cameraGoal = { pos: LOBBY_CAM_POS.clone(), target: LOBBY_CAM_TARGET.clone(), resetUp: true };
}

function resetView() {
  appState.inspectKey = null; inspectBanner.classList.add("hidden");
  appState.cameraGoal = appState.inLobby
    ? { pos: LOBBY_CAM_POS.clone(), target: LOBBY_CAM_TARGET.clone(), resetUp: true }
    : { pos: EXTERIOR_CAM_POS.clone(), target: EXTERIOR_CAM_TARGET.clone(), resetUp: true };
}

function syncAutoRotateButton() {
  btnAutoRotate.textContent = `Auto-rotate: ${appState.autoRotate ? "On" : "Off"}`;
  btnAutoRotate.setAttribute("aria-pressed", String(appState.autoRotate));
  btnAutoRotate.classList.toggle("btn-toggle-on", appState.autoRotate);
}

function setupRaycaster() {
  const raycaster = new THREE.Raycaster(), pointer = new THREE.Vector2();
  let downX = 0, downY = 0;

  renderer.domElement.addEventListener("pointerdown", (ev) => { if (ev.button === 0) { downX = ev.clientX; downY = ev.clientY; } });
  renderer.domElement.addEventListener("pointerup", (ev) => {
    if (ev.button !== 0 || Math.hypot(ev.clientX - downX, ev.clientY - downY) >= 6) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    if (!appState.inLobby && entranceHitbox) {
      if (raycaster.intersectObject(entranceHitbox, false).length > 0) {
        enterBankLobby();
        return;
      }
    }
    if (appState.inLobby) {
      const hits = raycaster.intersectObjects(hoverTargets, false);
      if (hits.length > 0) enterInspectMode(hits[0].object.userData.staffKey);
      else if (appState.inspectKey) exitInspectMode();
    }
  });

  arenaContainer.addEventListener("pointermove", (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    if (ev.clientY < rect.top || ev.clientY > rect.bottom) { tooltipEl.classList.add("hidden"); return; }
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    if (!appState.inLobby && entranceHitbox) {
      const hitDoor = raycaster.intersectObject(entranceHitbox, false).length > 0;
      appState.doorHovered = hitDoor;
      for (const hm of doorHandleMats) hm.emissiveIntensity = hitDoor ? 1.45 : 0.35;
      if (hitDoor) {
        renderer.domElement.style.cursor = "pointer";
        tooltipEl.innerHTML = `<strong>Banque Européenne</strong><div>Click brass doors to enter lobby →</div>`;
        tooltipEl.style.left = `${Math.min(Math.max(ev.clientX - rect.left + 14, 10), rect.width - 250)}px`;
        tooltipEl.style.top = `${Math.min(Math.max(ev.clientY - rect.top + 14, 10), rect.height - 90)}px`;
        tooltipEl.classList.remove("hidden");
      } else {
        renderer.domElement.style.cursor = "grab";
        tooltipEl.classList.add("hidden");
      }
      return;
    }

    const hits = raycaster.intersectObjects(hoverTargets, false);
    if (!hits.length) { tooltipEl.classList.add("hidden"); renderer.domElement.style.cursor = "grab"; return; }
    const key = hits[0].object.userData.staffKey;
    const st = appState.staff[key];
    const isModel = key === "model_a" || key === "model_b";
    const probText = st.probability === null ? "—" : `${(st.probability * 100).toFixed(2)}%`;
    const baseLine = key === "model_b" && st.baseProbs
      ? `<div>LSTM: <strong>${(st.baseProbs.lstm * 100).toFixed(2)}%</strong> · GRU: <strong>${(st.baseProbs.gru * 100).toFixed(2)}%</strong></div>` : "";
    tooltipEl.innerHTML =
      `<strong>${st.name}</strong><div>${st.paper}</div><div>${st.modelName}</div>` +
      (isModel ? `<div>Last Prob: <strong>${probText}</strong> (${st.label || "Ready"})</div>` : "") +
      baseLine + `<div style="opacity:0.7;margin-top:2px;">Click to inspect closer</div>`;
    tooltipEl.style.left = `${Math.min(Math.max(ev.clientX - rect.left + 14, 10), rect.width - 270)}px`;
    tooltipEl.style.top = `${Math.min(Math.max(ev.clientY - rect.top + 14, 10), rect.height - 150)}px`;
    tooltipEl.classList.remove("hidden");
    renderer.domElement.style.cursor = "pointer";
  });
  arenaContainer.addEventListener("pointerleave", () => tooltipEl.classList.add("hidden"));
}

// =============================================================================
// 12. Metrics Table & Custom Transaction Builder
// =============================================================================
function fmt(v, d = 4) { return v === null || v === undefined || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d); }
function renderComparisonTable() {
  const rows = chkShowAll.checked ? appState.allMetrics : appState.allMetrics.filter((r) => DEPLOYED_IDS.has(r.id));
  metricsTbody.innerHTML = rows.map((r) => {
    const dep = DEPLOYED_IDS.has(r.id);
    return `<tr class="${dep ? "deployed-row" : ""}"><td><strong>${r.model}</strong>${dep ? '<span class="deployed-tag">DEPLOYED</span>' : ""}</td>` +
      `<td>Paper ${r.paper}</td><td>${r.strategy}</td><td class="num">${fmt(r.precision)}</td><td class="num">${fmt(r.recall)}</td>` +
      `<td class="num"><strong>${fmt(r.f1)}</strong></td><td class="num">${fmt(r.specificity)}</td><td class="num">${fmt(r.roc_auc)}</td>` +
      `<td class="num">${fmt(r.pr_auc)}</td><td class="num">${fmt(r.inference_ms_cpu, 4)}</td>` +
      `<td class="num">${r.inference_ms_gpu === null ? "—" : fmt(r.inference_ms_gpu, 4)}</td><td class="num">${fmt(r.model_size_mb, 4)}</td></tr>`;
  }).join("");
}
async function loadMetrics() {
  try {
    const resp = await fetch("./metrics.json");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    appState.allMetrics = (await resp.json()).models || [];
    renderComparisonTable();
  } catch (err) { showError(`Could not load metrics.json: ${err.message}`); }
}

function formatDatasetTime(totalSec) {
  const sec = Math.max(0, Math.round(Number(totalSec) || 0));
  const daySec = ((sec % 86400) + 86400) % 86400;
  const h24 = Math.floor(daySec / 3600);
  const m = Math.floor((daySec % 3600) / 60);
  const ampm = h24 >= 12 ? "PM" : "AM";
  const h12 = h24 % 12 || 12;
  return { h12, m, ampm, hh: String(h12).padStart(2, "0"), mm: String(m).padStart(2, "0"), sec: daySec };
}

function getBuilderTimeSeconds() {
  let h12 = Number(txHourSelect.value);
  if (!Number.isFinite(h12) || h12 < 1 || h12 > 12) h12 = 12;
  let m = Math.round(Number(txMinuteInput.value));
  if (!Number.isFinite(m)) m = 0;
  m = Math.max(0, Math.min(59, m));
  const ampm = txAmPmSelect.value === "PM" ? "PM" : "AM";
  let h24 = h12 % 12;
  if (ampm === "PM") h24 += 12;
  return h24 * 3600 + m * 60;
}

function setBuilderTimeFromSeconds(sec) {
  const ft = formatDatasetTime(sec);
  txHourSelect.value = String(ft.h12);
  txMinuteInput.value = ft.mm;
  txAmPmSelect.value = ft.ampm;
}

function drawDigitalClock(hh, mm, ampm, subText = "LIVE BANK TIME", showColon = true) {
  if (!digitalClockCtx || !digitalClockCanvas) return;
  const ctx = digitalClockCtx, w = digitalClockCanvas.width, h = digitalClockCanvas.height;
  ctx.fillStyle = "#080f1d";
  ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#d4af37";
  ctx.lineWidth = 8;
  ctx.strokeRect(6, 6, w - 12, h - 12);

  // Subtle LED glow time readout
  ctx.save();
  ctx.fillStyle = "#fde68a";
  ctx.shadowColor = "rgba(245, 158, 11, 0.55)";
  ctx.shadowBlur = 16;
  ctx.font = "800 104px ui-monospace, Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText(hh, 285, 102);
  ctx.textAlign = "center";
  ctx.globalAlpha = showColon ? 1 : 0.25;
  ctx.fillText(":", 322, 97);
  ctx.globalAlpha = 1;
  ctx.textAlign = "left";
  ctx.fillText(mm, 360, 102);
  ctx.restore();

  // Distinct AM / PM pill badge
  const isPM = ampm === "PM";
  ctx.fillStyle = isPM ? "rgba(245, 158, 11, 0.24)" : "rgba(56, 189, 248, 0.22)";
  ctx.strokeStyle = isPM ? "#f59e0b" : "#38bdf8";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.roundRect(548, 60, 146, 78, 16);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = isPM ? "#fde68a" : "#bae6fd";
  ctx.font = "900 46px ui-monospace, Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(ampm, 621, 100);

  // Subtitle strip
  ctx.fillStyle = "#94a3b8";
  ctx.font = "700 26px Inter, Segoe UI, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(subText, w / 2, 178);
  digitalClockTex.needsUpdate = true;
}

function syncBuilderReadouts(updateWallClock = false) {
  const sec = getBuilderTimeSeconds();
  const ft = formatDatasetTime(sec);
  txTimeReadout.textContent = `${ft.h12}:${ft.mm} ${ft.ampm} (${sec.toLocaleString()}s)`;
  if (updateWallClock) {
    appState.clockOverrideSec = sec;
    appState.clockLastDrawnKey = "";
  }
  for (const item of TOP_PCA_SLIDERS) {
    const sl = document.getElementById(item.sliderId), ro = document.getElementById(item.valueId);
    if (sl && ro) ro.textContent = Number(sl.value).toFixed(1);
  }
}
function buildFeaturesFromBuilder() {
  const amount = Number(txAmountInput.value);
  if (!Number.isFinite(amount) || amount < 0 || amount > 26000) throw new Error("Enter a valid Amount between $0 and $26,000.");
  const timeSec = getBuilderTimeSeconds();
  const vVals = [...appState.builderBaseV];
  for (const item of TOP_PCA_SLIDERS) {
    const sl = document.getElementById(item.sliderId);
    if (sl) vVals[item.idx - 1] = Number(sl.value);
  }
  return [timeSec, ...vVals, amount];
}
function fireBuilderTransaction(tag = "custom_tx") {
  unlockAudio(); clearError();
  try {
    const f = buildFeaturesFromBuilder();
    spawnCustomerTransaction({ id: tag, true_label: null, amount: f[29], time: f[0], features: f, isCustomTx: true });
    arenaContainer.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) { showError(err.message); }
}
function applyBuilderPreset(key) {
  const p = BUILDER_PRESETS[key]; if (!p) return;
  appState.builderBaseV = [...NORMAL_MEDIAN_V1_28];
  txAmountInput.value = p.amount.toFixed(2);
  setBuilderTimeFromSeconds(p.hours * 3600);
  for (const item of TOP_PCA_SLIDERS) {
    const sl = document.getElementById(item.sliderId);
    if (sl && p.v[item.idx] !== undefined) sl.value = String(p.v[item.idx]);
  }
  syncBuilderReadouts(true); fireBuilderTransaction(p.tag);
}
function copyLastCardToBuilder() {
  if (!appState.lastCard || !Array.isArray(appState.lastCard.features)) { showError("Send a customer first, then click 'Copy last customer'."); return; }
  const f = appState.lastCard.features;
  appState.builderBaseV = f.slice(1, 29).map(Number);
  txAmountInput.value = Math.max(0, Math.min(26000, Number(f[29]))).toFixed(2);
  setBuilderTimeFromSeconds(Number(f[0]));
  for (const item of TOP_PCA_SLIDERS) {
    const sl = document.getElementById(item.sliderId);
    if (sl) sl.value = Math.max(Number(sl.min), Math.min(Number(sl.max), Number(f[item.idx]))).toFixed(1);
  }
  syncBuilderReadouts(true); clearError();
}

// =============================================================================
// 13. 60 FPS Animation Loop (Door Physics + Collision Guard + Cash & Escort!)
// =============================================================================
function isDoorOpenEnough(kind, minRad = 0.95) {
  if (kind === "entrance") return doorRightPivot && Math.abs(doorRightPivot.rotation.y) >= minRad;
  if (kind === "detention") return detentionDoorPivot && Math.abs(detentionDoorPivot.rotation.y) >= minRad;
  if (kind === "review") return reviewDoorPivot && Math.abs(reviewDoorPivot.rotation.y) >= minRad;
  return true;
}

function enforceLobbyCollisions(pos, prevX, prevZ) {
  // Outer side walls
  pos.x = Math.max(-8.45, Math.min(8.45, pos.x));

  // Main entrance facade wall (closed unless double brass doors are wide open)
  const crossFacade = (prevZ >= FACADE_Z && pos.z < FACADE_Z) || (prevZ <= FACADE_Z && pos.z > FACADE_Z);
  if (crossFacade && !(Math.abs(pos.x) < 1.9 && isDoorOpenEnough("entrance", 0.85))) {
    pos.z = prevZ;
  }

  // Rear wall (closed unless passing through open Manager Review or Security Holding door)
  const crossRear = (prevZ >= REAR_WALL_Z && pos.z < REAR_WALL_Z) || (prevZ <= REAR_WALL_Z && pos.z > REAR_WALL_Z);
  if (crossRear) {
    const okDet = Math.abs(pos.x - RIGHT_CORRIDOR_X) < 0.72 && isDoorOpenEnough("detention", 0.85);
    const okRev = Math.abs(pos.x - LEFT_CORRIDOR_X) < 0.72 && isDoorOpenEnough("review", 0.85);
    if (!okDet && !okRev) pos.z = prevZ;
  }

  // Solid AABB furniture obstacles (reception desk, velvet stanchions, marble columns)
  for (const ob of LOBBY_OBSTACLES) {
    if (pos.x > ob.minX && pos.x < ob.maxX && pos.z > ob.minZ && pos.z < ob.maxZ) {
      const penL = pos.x - ob.minX, penR = ob.maxX - pos.x;
      const penT = pos.z - ob.minZ, penB = ob.maxZ - pos.z;
      const m = Math.min(penL, penR, penT, penB);
      if (m === penL) pos.x = ob.minX;
      else if (m === penR) pos.x = ob.maxX;
      else if (m === penT) pos.z = ob.minZ;
      else pos.z = ob.maxZ;
    }
  }
}

function moveAlongWaypoints(objRoot, waypoints, speed, dt) {
  if (!waypoints.length) return { done: true, waiting: false };
  const target = waypoints[0];
  const dx = target.x - objRoot.position.x;
  const dz = target.z - objRoot.position.z;
  const dist = Math.hypot(dx, dz);

  // Respect doorway gates: never step past a closed door!
  if (target.waitDoor && dist <= 0.45 && !isDoorOpenEnough(target.waitDoor, 0.95)) {
    objRoot.rotation.y = target.waitDoor === "entrance"
      ? (objRoot.position.z > FACADE_Z ? Math.PI : 0)
      : Math.PI;
    return { done: false, waiting: true };
  }

  if (dist <= 0.14) {
    if (target.waitDoor && !isDoorOpenEnough(target.waitDoor, 0.95)) {
      return { done: false, waiting: true };
    }
    objRoot.position.x = target.x; objRoot.position.z = target.z;
    waypoints.shift();
    return { done: waypoints.length === 0, waiting: false };
  }

  const prevX = objRoot.position.x, prevZ = objRoot.position.z;
  const step = Math.min(dist, speed * dt);
  objRoot.position.x += (dx / dist) * step;
  objRoot.position.z += (dz / dist) * step;
  enforceLobbyCollisions(objRoot.position, prevX, prevZ);
  objRoot.rotation.y = Math.atan2(dx, dz);
  return { done: false, waiting: false };
}

let prevTime = performance.now();
function animate(now) {
  requestAnimationFrame(animate);
  const dt = Math.min((now - prevTime) / 1000, 0.06);
  prevTime = now;

  // Digital 3D Bank Wall Clock (syncs to active transaction time + AM/PM, or live local clock)
  if (digitalClockCtx) {
    const d = new Date();
    const sec = d.getSeconds();
    if (sec !== appState.lastClockSec) {
      appState.lastClockSec = sec;
      playClockTick(sec % 2 === 1);
    }
    const showColon = sec % 2 === 0;
    if (appState.clockOverrideSec !== null) {
      const ft = formatDatasetTime(appState.clockOverrideSec);
      const key = `tx:${ft.hh}:${ft.mm}:${ft.ampm}:${showColon}`;
      if (key !== appState.clockLastDrawnKey) {
        appState.clockLastDrawnKey = key;
        drawDigitalClock(ft.hh, ft.mm, ft.ampm, "CUSTOM TX TIME", showColon);
      }
    } else {
      const h24 = d.getHours();
      const ampm = h24 >= 12 ? "PM" : "AM";
      const hh = String(h24 % 12 || 12).padStart(2, "0");
      const mm = String(d.getMinutes()).padStart(2, "0");
      const key = `live:${hh}:${mm}:${ampm}:${showColon}`;
      if (key !== appState.clockLastDrawnKey) {
        appState.clockLastDrawnKey = key;
        drawDigitalClock(hh, mm, ampm, "LIVE BANK TIME", showColon);
      }
    }
  }

  // Seated receptionists breathing / typing / cash-handoff animations
  for (const ctrl of receptionistControllers) ctrl.update(dt, now);

  // Automatic real door physics: open when someone approaches, close cleanly after!
  appState.userEntryDoorTimer = Math.max(0, appState.userEntryDoorTimer - dt);
  let needEntranceOpen = appState.userEntryDoorTimer > 0;
  let needReviewOpen = false;
  let needDetentionOpen = appState.guardState === "opening_door" || appState.guardState === "putting_inside";

  for (const c of activeCustomers) {
    const x = c.root.position.x, z = c.root.position.z;
    if (Math.abs(x) < 2.4 && z > 6.6 && z < 12.2) needEntranceOpen = true;
    if (Math.abs(x - LEFT_CORRIDOR_X) < 1.2 && z < -4.9 && z > -8.6 && c.phase === "exiting") needReviewOpen = true;
    if (Math.abs(x - RIGHT_CORRIDOR_X) < 1.2 && z < -4.9 && z > -8.6 && c.phase === "escorted") needDetentionOpen = true;
  }
  if (needEntranceOpen && !appState.wasEntranceOpen) playDoorSound("entrance", true);
  if (needReviewOpen && !appState.wasReviewOpen) playDoorSound("review", true);
  if (needDetentionOpen !== appState.wasDetentionOpen) playDoorSound("detention", needDetentionOpen);
  appState.wasEntranceOpen = needEntranceOpen;
  appState.wasReviewOpen = needReviewOpen;
  appState.wasDetentionOpen = needDetentionOpen;
  appState.doorsOpenTarget = needEntranceOpen ? 1.48 : 0;
  appState.reviewDoorTarget = needReviewOpen ? 1.48 : 0;
  appState.detentionDoorTarget = needDetentionOpen ? 1.48 : 0;

  doorLeftPivot.rotation.y = THREE.MathUtils.lerp(doorLeftPivot.rotation.y, -appState.doorsOpenTarget, 1 - Math.exp(-4.0 * dt));
  doorRightPivot.rotation.y = THREE.MathUtils.lerp(doorRightPivot.rotation.y, appState.doorsOpenTarget, 1 - Math.exp(-4.0 * dt));
  reviewDoorPivot.rotation.y = THREE.MathUtils.lerp(reviewDoorPivot.rotation.y, appState.reviewDoorTarget, 1 - Math.exp(-4.2 * dt));
  detentionDoorPivot.rotation.y = THREE.MathUtils.lerp(detentionDoorPivot.rotation.y, appState.detentionDoorTarget, 1 - Math.exp(-4.2 * dt));

  // Synchronized Security Officer Escort State Machine (ZERO abandoning fraudsters!)
  let removed = false;
  if (guardRoot && guardController) {
    if ((appState.guardState === "idle" || appState.guardState === "returning") && appState.fraudQueue.length > 0) {
      const targetCust = appState.fraudQueue.shift();
      appState.activeEscort = targetCust;
      appState.guardState = "intercepting";
      const lx = LANE_X[targetCust.lane];
      const wps = [];
      if (guardRoot.position.z < CROSS_AISLE_Z - 0.3 && Math.abs(guardRoot.position.x - RIGHT_CORRIDOR_X) < 0.8) {
        wps.push({ x: RIGHT_CORRIDOR_X, z: CROSS_AISLE_Z });
      }
      wps.push({ x: lx + 0.62, z: CROSS_AISLE_Z });
      wps.push({ x: lx + 0.58, z: COUNTER_STOP_Z + 0.10 });
      appState.guardWaypoints = wps;
      appState.guardSpeedMode = "run";
    }

    if (appState.guardState === "intercepting") {
      const res = moveAlongWaypoints(guardRoot, appState.guardWaypoints, 4.4, dt);
      guardController.setMode(res.waiting ? "idle" : "run");
      if (!res.waiting) playFootstep(true);
      if (res.done && appState.activeEscort) {
        appState.guardState = "arresting";
        appState.escortHoldTimer = 0.55;
        appState.shutterTargetScale = 0.001; // drop bars so guard & suspect can walk out cleanly
        const tc = appState.activeEscort;
        guardRoot.rotation.y = Math.atan2(tc.root.position.x - guardRoot.position.x, tc.root.position.z - guardRoot.position.z);
        guardController.setMode("escort_tap");
        playArrestClick();
        speakBankVoice("Come with me to security holding.", "security", { priority: "high" });
      }
    } else if (appState.guardState === "arresting") {
      appState.escortHoldTimer -= dt;
      guardController.setMode("escort_tap");
      if (appState.escortHoldTimer <= 0 && appState.activeEscort) {
        const tc = appState.activeEscort;
        if (tc.alertRing) {
          tc.root.remove(tc.alertRing);
          if (tc.alertRing.geometry) tc.alertRing.geometry.dispose();
          if (tc.alertRing.material) tc.alertRing.material.dispose();
          tc.alertRing = null;
        }
        tc.tagDiv.textContent = `$${Number(tc.cardObj.amount).toFixed(0)} · ESCORTED`;
        tc.phase = "escorted";
        tc.speedMode = "walk";
        const lx = LANE_X[tc.lane];
        tc.waypoints = [
          { x: lx, z: CROSS_AISLE_Z },
          { x: RIGHT_CORRIDOR_X, z: CROSS_AISLE_Z },
          { x: RIGHT_CORRIDOR_X, z: -5.55 },
        ];
        appState.guardState = "escorting_to_door";
      }
    } else if (appState.guardState === "escorting_to_door") {
      const tc = appState.activeEscort;
      if (tc) {
        const move = moveAlongWaypoints(tc.root, tc.waypoints, 2.15, dt);
        tc.rig.setMode(move.waiting ? "idle" : "walk");
        // Marcus trails cleanly 0.78m behind the escorted fraudster, keeping clear of desk front
        const prevX = guardRoot.position.x, prevZ = guardRoot.position.z;
        const tgx = tc.root.position.x - Math.sin(tc.root.rotation.y) * 0.78;
        let tgz = tc.root.position.z - Math.cos(tc.root.rotation.y) * 0.78;
        if (Math.abs(tgx) < 4.95 && tgz < -0.25) tgz = -0.25;
        const dx = tgx - guardRoot.position.x, dz = tgz - guardRoot.position.z;
        const dist = Math.hypot(dx, dz);
        if (dist > 0.16) {
          const step = Math.min(dist, 2.65 * dt);
          guardRoot.position.x += (dx / dist) * step;
          guardRoot.position.z += (dz / dist) * step;
          enforceLobbyCollisions(guardRoot.position, prevX, prevZ);
          guardRoot.rotation.y = Math.atan2(tc.root.position.x - guardRoot.position.x, tc.root.position.z - guardRoot.position.z);
          guardController.setMode("walk");
        } else {
          guardController.setMode("idle");
        }
        if (move.done) {
          appState.guardState = "opening_door";
          tc.rig.setMode("idle");
          guardController.setMode("idle");
        }
      } else {
        appState.guardState = "returning";
        appState.guardWaypoints = [{ x: GUARD_HOME.x, z: GUARD_HOME.z }];
      }
    } else if (appState.guardState === "opening_door") {
      const tc = appState.activeEscort;
      if (tc) tc.rig.setMode("idle");
      guardController.setMode("idle");
      guardRoot.rotation.y = Math.PI;
      if (isDoorOpenEnough("detention", 1.05) && tc) {
        tc.waypoints = [{ x: RIGHT_CORRIDOR_X, z: -8.1, waitDoor: "detention" }];
        appState.guardState = "putting_inside";
      }
    } else if (appState.guardState === "putting_inside") {
      const tc = appState.activeEscort;
      guardController.setMode("idle");
      guardRoot.rotation.y = Math.PI;
      if (tc) {
        const move = moveAlongWaypoints(tc.root, tc.waypoints, 2.0, dt);
        tc.rig.setMode(move.waiting ? "idle" : "walk");
        if (move.done || tc.root.position.z <= -7.9) {
          const idx = activeCustomers.indexOf(tc);
          if (idx >= 0) { activeCustomers.splice(idx, 1); removed = true; }
          disposeCustomer(tc);
          appState.activeEscort = null;
          speakBankVoice("Suspect secured.", "security");
          if (appState.fraudQueue.length > 0) {
            appState.guardState = "idle";
          } else {
            appState.guardState = "returning";
            appState.guardWaypoints = [{ x: GUARD_HOME.x, z: GUARD_HOME.z }];
          }
        }
      } else {
        appState.guardState = "returning";
        appState.guardWaypoints = [{ x: GUARD_HOME.x, z: GUARD_HOME.z }];
      }
    } else if (appState.guardState === "returning") {
      const res = moveAlongWaypoints(guardRoot, appState.guardWaypoints, 2.35, dt);
      guardController.setMode(res.waiting ? "idle" : "walk");
      if (res.done) appState.guardState = "idle";
    } else {
      guardRoot.rotation.y = THREE.MathUtils.lerp(guardRoot.rotation.y, -0.35, 1 - Math.exp(-4 * dt));
      guardController.setMode("idle");
    }
    guardController.update(dt, now);
  }

  // Retractable red security counter shutters
  counterShieldGroup.scale.y = THREE.MathUtils.lerp(counterShieldGroup.scale.y, appState.shutterTargetScale, 1 - Math.exp(-9.0 * dt));
  if (counterShieldGroup.scale.y > 0.05) counterShieldMat.opacity = 0.58 + 0.3 * Math.sin(now * 0.02);

  // Flashes & alarm sconces (auto-retract fraud laser bars once alert ends)
  appState.fraudFlash = Math.max(0, appState.fraudFlash - dt);
  appState.clearedFlash = Math.max(0, appState.clearedFlash - dt);
  appState.splitFlash = Math.max(0, appState.splitFlash - dt);
  if (appState.fraudFlash > 0) {
    const p = 0.5 + 0.5 * Math.sin(now * 0.018);
    panicBtnMat.emissive.set("#ef4444"); panicBtnMat.emissiveIntensity = 0.9 + p * 1.4;
    for (const b of alarmBeacons) { b.domeMat.opacity = 0.5 + p * 0.5; b.light.intensity = 12 + p * 16; }
  } else {
    if (appState.shutterTargetScale > 0.01) appState.shutterTargetScale = 0.001;
    panicBtnMat.emissiveIntensity = 0.25;
    for (const b of alarmBeacons) { b.domeMat.opacity = 0.16; b.light.intensity = 0; }
  }

  // Smooth desk monitor redraws
  for (const [k, mon] of [["model_a", monitorA], ["model_b", monitorB]]) {
    const st = appState.staff[k];
    const target = st.probability === null ? 0 : st.probability;
    st.displayProb = THREE.MathUtils.lerp(st.displayProb, target, 1 - Math.exp(-5.5 * dt));
    if (Math.abs(st.displayProb - mon.lastProb) > 0.002 || appState.threshold !== mon.lastThresh) {
      drawMonitor(mon, st); mon.lastProb = st.displayProb; mon.lastThresh = appState.threshold;
    }
  }

  // Update ALL walking human customers (doors + collisions + cash handoff + escort wait!)
  for (let i = activeCustomers.length - 1; i >= 0; i--) {
    const c = activeCustomers[i];
    c.phaseTime += dt;

    if (c.phase === "approaching") {
      if (c.entryWaypoints && c.entryWaypoints.length > 0) {
        const res = moveAlongWaypoints(c.root, c.entryWaypoints, 2.55, dt);
        c.rig.setMode(res.waiting ? "idle" : "walk");
        if (!res.waiting) playFootstep(false);
      } else {
        // Queue spacing inside velvet lane: keep >= QUEUE_SPACING behind anyone ahead
        let stopZ = COUNTER_STOP_Z;
        for (const other of activeCustomers) {
          if (other !== c && other.lane === c.lane && other.entryWaypoints.length === 0 &&
              (other.phase === "approaching" || other.phase === "scanning" || other.phase === "receiving_cash" || other.phase === "awaiting_review_dir" || other.phase === "awaiting_guard")) {
            if (other.root.position.z < c.root.position.z) {
              stopZ = Math.max(stopZ, other.root.position.z + QUEUE_SPACING);
            }
          }
        }
        if (c.root.position.z > stopZ + 0.06) {
          const prevX = c.root.position.x, prevZ = c.root.position.z;
          c.root.position.z = Math.max(stopZ, c.root.position.z - 2.35 * dt);
          enforceLobbyCollisions(c.root.position, prevX, prevZ);
          c.root.rotation.y = Math.PI;
          c.rig.setMode("walk");
          playFootstep(false);
        } else {
          c.rig.setMode("idle");
          if (c.root.position.z <= COUNTER_STOP_Z + 0.14) {
            c.phase = "scanning"; c.phaseTime = 0;
            playScanBeep();
          }
        }
      }
    } else if (c.phase === "scanning") {
      c.rig.setMode("idle");
      c.root.rotation.y = Math.PI;
      const chest = new THREE.Vector3(c.root.position.x, 1.32, c.root.position.z);
      orientBeam(c.beamA, deskAnchors.a, chest);
      orientBeam(c.beamB, deskAnchors.b, chest);
      const pulse = 0.35 + 0.4 * Math.sin(now * 0.022);
      c.beamAMat.opacity = pulse; c.beamBMat.opacity = pulse;

      if (c.predictDone && c.phaseTime > 0.35) {
        c.beamAMat.opacity = 0; c.beamBMat.opacity = 0;
        if (c.predictErr) { disposeCustomer(c); activeCustomers.splice(i, 1); removed = true; continue; }
        recordCustomerVerdict(c, c.result);
      }
    } else if (c.phase === "receiving_cash") {
      c.rig.setMode("idle");
      c.root.rotation.y = Math.PI;
      const lx = LANE_X[c.lane];
      const p = Math.min(1, c.phaseTime / 0.85);
      if (c.cashMesh && p < 1) {
        c.cashMesh.position.set(
          THREE.MathUtils.lerp(lx - 0.16, lx + 0.16, p),
          THREE.MathUtils.lerp(1.04, 1.06, p) + Math.sin(p * Math.PI) * 0.12,
          THREE.MathUtils.lerp(COUNTER_Z - 0.10, COUNTER_STOP_Z - 0.14, p)
        );
        c.cashMesh.rotation.y = p * Math.PI;
      }
      if (c.phaseTime >= 0.85 && !c.cashHandedOver) {
        c.cashHandedOver = true;
        if (c.cashMesh && c.parts && c.parts.leftForeArmPivot) {
          c.parts.leftForeArmPivot.add(c.cashMesh);
          c.cashMesh.position.set(0, -0.27, 0.06);
          c.cashMesh.rotation.set(0, 0, 0);
        }
        c.tagDiv.textContent = `$${Number(c.cardObj.amount).toFixed(0)} · CASH RECEIVED ✓`;
        spawnExplosion(new THREE.Vector3(c.root.position.x, 1.25, c.root.position.z - 0.25), "#22c55e", 8);
      }
      // Wait politely at the desk until the receptionist finishes speaking (with 4.5s safety fallback)
      if ((c.phaseTime >= 1.15 && c.speechDone) || c.phaseTime >= 4.5) {
        if (c.phaseTime >= 4.5 && appState.lastVoiceRole === "receptionist") stopBankVoice();
        c.waypoints = [
          { x: lx, z: CROSS_AISLE_Z },
          { x: LEFT_CORRIDOR_X, z: CROSS_AISLE_Z },
          { x: LEFT_CORRIDOR_X, z: 6.2 },
          { x: 0, z: 7.7, waitDoor: "entrance" },
          { x: 0, z: 11.6 },
        ];
        c.phase = "exiting";
        c.speedMode = "walk";
      }
    } else if (c.phase === "awaiting_review_dir") {
      // Customer stays at the desk until the receptionist finishes directing them to Manager's office
      c.rig.setMode("idle");
      c.root.rotation.y = Math.PI;
      if ((c.phaseTime >= 1.0 && c.speechDone) || c.phaseTime >= 4.5) {
        if (c.phaseTime >= 4.5 && appState.lastVoiceRole === "receptionist") stopBankVoice();
        c.phase = "exiting";
        c.speedMode = "walk";
      }
    } else if (c.phase === "awaiting_guard") {
      // Stays right at reception with hands up until Officer Marcus physically arrives!
      c.rig.setMode("caught");
      c.root.rotation.y = Math.PI;
      if (c.alertRing) {
        c.alertRing.material.opacity = 0.45 + 0.4 * Math.sin(now * 0.014);
        const s = 1 + 0.08 * Math.sin(now * 0.01);
        c.alertRing.scale.set(s, s, 1);
      }
    } else if (c.phase === "escorted") {
      // Movement is driven strictly in sync by Officer Marcus's state machine above!
    } else if (c.phase === "exiting") {
      const res = moveAlongWaypoints(c.root, c.waypoints, c.speedMode === "run" ? 3.8 : 2.3, dt);
      c.rig.setMode(res.waiting ? "idle" : c.speedMode);
      if (res.done) {
        disposeCustomer(c); activeCustomers.splice(i, 1); removed = true;
        if (activeCustomers.length === 0 && appState.lastVoiceRole === "receptionist") stopBankVoice();
        continue;
      }
    }
    c.rig.update(dt, now);
  }
  if (removed) pillFlight.textContent = `In Flight: ${activeCustomers.length}`;

  for (let i = activeEffects.length - 1; i >= 0; i--) {
    if (!activeEffects[i].update(dt)) activeEffects.splice(i, 1);
  }

  if (splitSparks.userData.life > 0) {
    splitSparks.userData.life = Math.max(0, splitSparks.userData.life - dt);
    splitSparks.material.opacity = Math.min(1, splitSparks.userData.life);
    const pos = splitSparks.geometry.attributes.position.array, vel = splitSparks.userData.vel;
    for (let i = 0; i < pos.length / 3; i++) {
      pos[i * 3] += vel[i * 3] * dt; pos[i * 3 + 1] += vel[i * 3 + 1] * dt; pos[i * 3 + 2] += vel[i * 3 + 2] * dt;
      vel[i * 3 + 1] -= 4.2 * dt;
    }
    splitSparks.geometry.attributes.position.needsUpdate = true;
  } else { splitSparks.material.opacity = 0; }

  if (appState.autoRotate && !appState.inspectKey && !prefersReducedMotion) {
    camera.position.applyAxisAngle(new THREE.Vector3(0, 1, 0), dt * 0.14);
  }
  if (appState.cameraGoal) {
    const e = 1 - Math.exp(-3.4 * dt);
    camera.position.lerp(appState.cameraGoal.pos, e);
    controls.target.lerp(appState.cameraGoal.target, e);
    if (appState.cameraGoal.resetUp) camera.up.lerp(new THREE.Vector3(0, 1, 0), e);
    if (camera.position.distanceTo(appState.cameraGoal.pos) < 0.08 && controls.target.distanceTo(appState.cameraGoal.target) < 0.08) {
      appState.cameraGoal = null;
    }
  } else if (appState.cameraShake > 0 && !prefersReducedMotion) {
    appState.cameraShake = Math.max(0, appState.cameraShake - dt);
    controls.target.x += (Math.random() - 0.5) * appState.cameraShake * 0.15;
    controls.target.y += (Math.random() - 0.5) * appState.cameraShake * 0.1;
  }

  controls.update();
  if (useComposer && composer) composer.render(); else renderer.render(scene, camera);
  labelRenderer.render(scene, camera);
}

// =============================================================================
// 14. Event Bindings & Bootstrap
// =============================================================================
function bindUI() {
  btnViewToggle.addEventListener("click", () => (appState.inLobby ? goOutsideBank() : enterBankLobby()));
  btnThrowFraud.addEventListener("click", () => launchRandomCard("fraud"));
  btnThrowNormal.addEventListener("click", () => launchRandomCard("normal"));
  btnBurst5.addEventListener("click", () => launchBurst(5));
  btnStreamToggle.addEventListener("click", toggleLiveStream);

  btnClearStats.addEventListener("click", () => {
    appState.stats = { total: 0, a: { tp: 0, fn: 0, fp: 0 }, b: { tp: 0, fn: 0, fp: 0 } };
    appState.feedRows = []; updateStatsUI();
    txFeedList.innerHTML = `<div class="feed-empty">Cleared — ready for customers…</div>`;
  });

  function closeInputDrawers() {
    builderDrawer.classList.add("hidden");
    pasteDrawer.classList.add("hidden");
    btnToggleBuilder.setAttribute("aria-expanded", "false");
    btnTogglePaste.setAttribute("aria-expanded", "false");
  }

  btnToggleBuilder.addEventListener("click", () => {
    const h = builderDrawer.classList.toggle("hidden");
    btnToggleBuilder.setAttribute("aria-expanded", String(!h));
    if (!h) {
      pasteDrawer.classList.add("hidden");
      btnTogglePaste.setAttribute("aria-expanded", "false");
      syncBuilderReadouts();
      builderDrawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
      txAmountInput.focus({ preventScroll: true });
    }
  });
  btnTogglePaste.addEventListener("click", () => {
    const h = pasteDrawer.classList.toggle("hidden");
    btnTogglePaste.setAttribute("aria-expanded", String(!h));
    if (!h) {
      builderDrawer.classList.add("hidden");
      btnToggleBuilder.setAttribute("aria-expanded", "false");
      pasteDrawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
      featuresTextarea.focus({ preventScroll: true });
    }
  });
  btnCloseBuilder.addEventListener("click", closeInputDrawers);
  btnClosePaste.addEventListener("click", closeInputDrawers);

  btnPresetNormal.addEventListener("click", () => applyBuilderPreset("normal"));
  btnPresetBorderline.addEventListener("click", () => applyBuilderPreset("borderline"));
  btnPresetHighRisk.addEventListener("click", () => applyBuilderPreset("highrisk"));
  btnPresetFromCard.addEventListener("click", copyLastCardToBuilder);
  btnScoreCustom.addEventListener("click", () => fireBuilderTransaction("custom_tx"));
  for (const el of [txHourSelect, txMinuteInput, txAmPmSelect]) {
    el.addEventListener("input", () => syncBuilderReadouts(true));
    el.addEventListener("change", () => syncBuilderReadouts(true));
  }
  for (const item of TOP_PCA_SLIDERS) {
    const sl = document.getElementById(item.sliderId);
    if (sl) sl.addEventListener("input", () => syncBuilderReadouts(false));
  }
  syncBuilderReadouts(false);

  btnAnalyze.addEventListener("click", () => {
    unlockAudio(); clearError();
    try {
      const batch = parseBatchFeatures(featuresTextarea.value);
      batch.forEach((card, idx) => setTimeout(() => spawnCustomerTransaction(card, idx % 3), idx * 420));
      arenaContainer.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) { showError(err.message); }
  });

  btnResetView.addEventListener("click", resetView);
  btnAutoRotate.addEventListener("click", () => { appState.autoRotate = !appState.autoRotate; syncAutoRotateButton(); });
  syncAutoRotateButton();

  btnSoundToggle.addEventListener("click", () => {
    appState.soundEnabled = !appState.soundEnabled;
    if (appState.soundEnabled) {
      unlockAudio();
      if (appState.inLobby) startLobbyAmbience();
    } else {
      stopVerdictSound();
      stopLobbyAmbience();
    }
    syncSoundButton();
  });
  syncSoundButton();

  btnVoiceToggle.addEventListener("click", () => {
    appState.voiceEnabled = !appState.voiceEnabled;
    if (!appState.voiceEnabled) stopBankVoice();
    else speakBankVoice("Voice announcements enabled.", "pa", { priority: "high" });
    syncVoiceButton();
  });
  syncVoiceButton();

  window.addEventListener("keydown", (ev) => { if (ev.key === "Escape" && appState.inspectKey) exitInspectMode(); });
  btnRetry.addEventListener("click", () => { const fn = appState.lastRetryAction; clearError(); if (fn) fn(); });

  let sliderTimer = null;
  strictnessSlider.addEventListener("input", () => {
    unlockAudio();
    appState.threshold = Number(strictnessSlider.value);
    strictnessValue.textContent = appState.threshold.toFixed(2);
    if (appState.lastCard && !appState.streaming) {
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(() => spawnCustomerTransaction(appState.lastCard), 260);
    }
  });

  chkShowAll.addEventListener("change", renderComparisonTable);
}

updateApiBadge();
bindUI();
loadMetrics();
try {
  initScene();
  buildBankExterior();
  buildBankLobby();
  buildSplitSparks();
  buildHumanStaff();
  setupRaycaster();
  requestAnimationFrame(animate);
} catch (err) {
  showError(`3D WebGL init failed: ${err.message}`);
}
