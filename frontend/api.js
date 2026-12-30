/**
 * Banque Européenne — Unified API Layer (Wired to Improved Models A / B / C)
 * Supports:
 *   - "browser" (default on localhost & static hosts): ./inference.js + ./weights.js
 *   - "worker"  (Vercel *.vercel.app): POST {API_URL}/predict, GET {API_URL}/samples
 *   - "gradio"  (localhost with ?api=gradio): @gradio/client against API_URL
 */

const HOSTNAME = typeof window !== "undefined" ? window.location.hostname : "";
const IS_LOCALHOST =
  (HOSTNAME === "127.0.0.1" || HOSTNAME === "localhost") &&
  new URLSearchParams(window.location.search).get("api") === "gradio";
const IS_VERCEL = HOSTNAME.endsWith(".vercel.app");
export const API_MODE = IS_LOCALHOST ? "gradio" : IS_VERCEL ? "worker" : "browser";
export const API_URL = IS_LOCALHOST
  ? "http://127.0.0.1:7860"
  : IS_VERCEL
  ? "/api"
  : "local-browser";

const GRADIO_CLIENT_CDN = "https://cdn.jsdelivr.net/npm/@gradio/client@1.15.0/+esm";
const TIMEOUT_MS = 15000;
const LOCAL_SAMPLES_URL = "./sample_transactions.json";
const LOCAL_HARD_CASES_URL = "./hard_cases.json";
const BROWSER_INFERENCE_PATHS = ["./inference.js", "../api/inference.js"];

const state = {
  mode: API_MODE,
  url: API_URL,
  usingFallback: false,
  samplesFallback: false,
  lastError: null,
};

let gradioClientPromise = null;
let browserModulePromise = null;
let browserChecked = false;

export function getApiState() {
  return { ...state };
}

function withTimeout(promise, timeoutMs, label) {
  let timer = null;
  const timeoutPromise = new Promise((_, reject) => {
    timer = setTimeout(() => {
      reject(new Error(`${label} timed out after ${Math.round(timeoutMs / 1000)}s`));
    }, timeoutMs);
  });
  return Promise.race([promise, timeoutPromise]).finally(() => clearTimeout(timer));
}

function validateRequest(features30, threshold) {
  if (!Array.isArray(features30) || features30.length !== 30) {
    throw new Error(
      `Expected exactly 30 numeric features [Time, V1..V28, Amount], got ${
        Array.isArray(features30) ? features30.length : typeof features30
      }.`
    );
  }
  const cleanFeatures = features30.map((v) => Number(v));
  if (cleanFeatures.some((v) => !Number.isFinite(v))) {
    throw new Error("All 30 features must be finite numbers.");
  }
  let cleanThreshold = null;
  if (threshold !== null && threshold !== undefined) {
    cleanThreshold = Number(threshold);
    if (!Number.isFinite(cleanThreshold) || cleanThreshold < 0.01 || cleanThreshold > 0.99) {
      throw new Error(`Threshold must be between 0.01 and 0.99, got ${threshold}.`);
    }
  }
  return { cleanFeatures, cleanThreshold };
}

function normalizePrediction(raw, threshold, fallback = false) {
  const payload = raw && Array.isArray(raw.data) ? raw.data[0] : raw;
  if (!payload || !payload.model_a || !payload.model_b) {
    throw new Error("Unexpected response shape from /predict endpoint.");
  }
  const normOne = (m, defaultName, fallbackThr) => {
    const prob = Number(m.fraud_probability);
    if (!Number.isFinite(prob)) {
      throw new Error(`Invalid fraud_probability returned for ${defaultName}.`);
    }
    const usedThr = Number.isFinite(Number(m.threshold))
      ? Number(m.threshold)
      : Number.isFinite(fallbackThr)
      ? fallbackThr
      : 0.5;
    const label = m.label || (prob >= usedThr ? "Fraud" : "Normal");
    const out = {
      name: m.name || defaultName,
      fraud_probability: prob,
      threshold: usedThr,
      label,
      inference_ms: Number.isFinite(Number(m.inference_ms)) ? Number(m.inference_ms) : 0,
    };
    if (m.base_probabilities) {
      out.base_probabilities = { ...m.base_probabilities };
    }
    return out;
  };
  const baseThr = Number.isFinite(Number(threshold)) ? Number(threshold) : 0.5;
  const out = {
    threshold: Number.isFinite(Number(payload.threshold)) ? Number(payload.threshold) : baseThr,
    thresholds: payload.thresholds ? { ...payload.thresholds } : null,
    model_a: normOne(payload.model_a, "Model A · XGBoost Tuned", payload.thresholds?.model_a ?? baseThr),
    model_b: normOne(payload.model_b, "Model B · MLP Neural", payload.thresholds?.model_b ?? baseThr),
    fallback,
  };
  if (payload.model_c) {
    out.model_c = normOne(payload.model_c, "Model C · Chief Soft-Vote", payload.thresholds?.model_c ?? baseThr);
  }
  if (payload.baselines) out.baselines = payload.baselines;
  if (Array.isArray(payload.top_deviations)) out.top_deviations = payload.top_deviations;
  return out;
}

async function getGradioClient() {
  if (!gradioClientPromise) {
    gradioClientPromise = (async () => {
      const mod = await withTimeout(
        import(GRADIO_CLIENT_CDN),
        TIMEOUT_MS,
        "Loading @gradio/client"
      );
      return withTimeout(
        mod.Client.connect(API_URL),
        TIMEOUT_MS,
        "Gradio connect"
      );
    })();
    gradioClientPromise.catch(() => {
      gradioClientPromise = null;
    });
  }
  return gradioClientPromise;
}

async function loadBrowserInference() {
  if (browserChecked) return browserModulePromise;
  browserChecked = true;
  for (const modPath of BROWSER_INFERENCE_PATHS) {
    try {
      const mod = await import(modPath);
      if (mod && typeof mod.predict === "function") {
        browserModulePromise = mod;
        return mod;
      }
    } catch {
      // Try next candidate path.
    }
  }
  browserModulePromise = null;
  return null;
}

async function predictPrimary(cleanFeatures, cleanThreshold, options = {}) {
  const sendThr = cleanThreshold ?? 0.5;
  if (API_MODE === "worker") {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    try {
      const resp = await fetch(`${API_URL.replace(/\/$/, "")}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features: cleanFeatures, threshold: sendThr, ...options }),
        signal: controller.signal,
      });
      if (!resp.ok) throw new Error(`Worker HTTP ${resp.status}`);
      const data = await resp.json();
      return normalizePrediction(data, sendThr, false);
    } finally {
      clearTimeout(timer);
    }
  }

  if (API_MODE === "gradio") {
    const client = await getGradioClient();
    const body = JSON.stringify({ features: cleanFeatures, threshold: sendThr });
    const raw = await withTimeout(
      client.predict("/predict", [body]),
      TIMEOUT_MS,
      "Gradio /predict"
    );
    return normalizePrediction(raw, sendThr, false);
  }

  if (API_MODE === "browser") {
    const mod = await loadBrowserInference();
    if (!mod) throw new Error("In-browser inference module (./inference.js) not found.");
    const raw = await mod.predict(cleanFeatures, cleanThreshold, options);
    return normalizePrediction(raw, cleanThreshold, false);
  }

  throw new Error(`Unknown API_MODE: ${API_MODE}`);
}

async function getSamplesPrimary() {
  if (API_MODE === "worker") {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
    try {
      const resp = await fetch(`${API_URL.replace(/\/$/, "")}/samples`, { signal: controller.signal });
      if (!resp.ok) throw new Error(`Worker HTTP ${resp.status}`);
      return await resp.json();
    } finally {
      clearTimeout(timer);
    }
  }

  if (API_MODE === "gradio") {
    const client = await getGradioClient();
    const raw = await withTimeout(client.predict("/samples", []), TIMEOUT_MS, "Gradio /samples");
    return raw && Array.isArray(raw.data) ? raw.data[0] : raw;
  }

  const resp = await fetch(LOCAL_SAMPLES_URL);
  if (!resp.ok) throw new Error(`Local samples HTTP ${resp.status}`);
  return await resp.json();
}

/**
 * Score a single raw 30-feature transaction.
 * Pass threshold = null to use the tuned OOF cost-optimal thresholds, or pass options { thrA, thrB, thrC }.
 */
export async function predict(features30, threshold = null, options = {}) {
  const { cleanFeatures, cleanThreshold } = validateRequest(features30, threshold);
  state.lastError = null;

  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      const result = await predictPrimary(cleanFeatures, cleanThreshold, options);
      state.usingFallback = false;
      return result;
    } catch (err) {
      gradioClientPromise = null;
      state.lastError = err.message;
      if (attempt === 1 && API_MODE !== "browser") {
        options.onStatus?.("API is waking up, retrying…");
      } else {
        break;
      }
    }
  }

  if (API_MODE !== "browser") {
    const browserMod = await loadBrowserInference();
    if (browserMod) {
      try {
        const raw = await browserMod.predict(cleanFeatures, cleanThreshold, options);
        state.usingFallback = true;
        return normalizePrediction(raw, cleanThreshold, true);
      } catch (fallbackErr) {
        state.lastError = fallbackErr.message;
      }
    }
  }

  throw new Error(
    `API unreachable (${API_MODE} → ${API_URL}): ${state.lastError || "connection failed"}.`
  );
}

export async function getSamples({ onStatus } = {}) {
  if (API_MODE !== "browser") {
    for (let attempt = 1; attempt <= 2; attempt++) {
      try {
        const payload = await getSamplesPrimary();
        if (payload && Array.isArray(payload.fraud) && Array.isArray(payload.normal)) {
          state.samplesFallback = false;
          return payload;
        }
        throw new Error("Unexpected /samples response format.");
      } catch (err) {
        gradioClientPromise = null;
        state.lastError = err.message;
        if (attempt === 1) onStatus?.("API is waking up, retrying…");
      }
    }
  }
  const resp = await fetch(LOCAL_SAMPLES_URL);
  if (!resp.ok) throw new Error(`Could not load samples (HTTP ${resp.status}).`);
  const fallbackPayload = await resp.json();
  if (API_MODE !== "browser") state.samplesFallback = true;
  return fallbackPayload;
}

export async function getHardCases() {
  const resp = await fetch(LOCAL_HARD_CASES_URL);
  if (!resp.ok) return { missed_frauds: [], false_alarms: [] };
  return await resp.json();
}
