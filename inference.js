/**
 * Pure JavaScript inference engine for exact parity with PyTorch & scikit-learn.
 * Works identically in Node.js (Vercel Serverless Functions) and modern browsers.
 */

import { WEIGHTS } from "./weights.js";

function decodeFloat32(b64) {
  let bytes;
  if (typeof Buffer !== "undefined" && typeof Buffer.from === "function") {
    const buf = Buffer.from(b64, "base64");
    bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  } else {
    const bin = atob(b64);
    bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) {
      bytes[i] = bin.charCodeAt(i);
    }
  }
  // Ensure clean 4-byte alignment across runtimes
  const aligned = bytes.slice().buffer;
  return new Float32Array(aligned);
}

function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function nowMs() {
  if (typeof performance !== "undefined" && typeof performance.now === "function") {
    return performance.now();
  }
  return Date.now();
}

// Decode weights once on module load (warm across serverless invocations).
const LSTM = {
  H: WEIGHTS.paper_b_lstm.hidden_size,
  wIH: decodeFloat32(WEIGHTS.paper_b_lstm.weight_ih_l0),
  wHH: decodeFloat32(WEIGHTS.paper_b_lstm.weight_hh_l0),
  bIH: decodeFloat32(WEIGHTS.paper_b_lstm.bias_ih_l0),
  bHH: decodeFloat32(WEIGHTS.paper_b_lstm.bias_hh_l0),
  fcW: decodeFloat32(WEIGHTS.paper_b_lstm.fc_weight),
  fcB: decodeFloat32(WEIGHTS.paper_b_lstm.fc_bias)[0],
};

const GRU = {
  H: WEIGHTS.paper_b_gru.hidden_size,
  wIH: decodeFloat32(WEIGHTS.paper_b_gru.weight_ih_l0),
  wHH: decodeFloat32(WEIGHTS.paper_b_gru.weight_hh_l0),
  bIH: decodeFloat32(WEIGHTS.paper_b_gru.bias_ih_l0),
  bHH: decodeFloat32(WEIGHTS.paper_b_gru.bias_hh_l0),
  fcW: decodeFloat32(WEIGHTS.paper_b_gru.fc_weight),
  fcB: decodeFloat32(WEIGHTS.paper_b_gru.fc_bias)[0],
};

/** Apply StandardScaler strictly to Time (0) and Amount (29), matching sklearn float32. */
function scaleFeatures(raw30) {
  const out = new Float32Array(30);
  for (let i = 0; i < 30; i++) out[i] = Number(raw30[i]);
  const { indices, mean, scale } = WEIGHTS.scaler;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    out[idx] = (out[idx] - mean[k]) / scale[k];
  }
  return out;
}

/** Paper A: traverse sklearn RandomForestClassifier trees (float32 feature comparison). */
function runPaperARF(x) {
  const trees = WEIGHTS.paper_a_rf.trees;
  let sum = 0;
  for (const tr of trees) {
    let node = 0;
    while (tr.children_left[node] !== -1) {
      const feat = tr.feature[node];
      if (x[feat] <= tr.threshold[node]) {
        node = tr.children_left[node];
      } else {
        node = tr.children_right[node];
      }
    }
    sum += tr.prob_pos[node];
  }
  return sum / trees.length;
}

/** Paper B: exact PyTorch nn.LSTM(input_size=1, hidden_size=64, batch_first=True) + Linear + Sigmoid. */
function runLSTM(x) {
  const { H, wIH, wHH, bIH, bHH, fcW, fcB } = LSTM;
  const h = new Float64Array(H);
  const c = new Float64Array(H);
  const nextH = new Float64Array(H);
  const nextC = new Float64Array(H);

  for (let t = 0; t < x.length; t++) {
    const xt = x[t];
    for (let j = 0; j < H; j++) {
      // PyTorch gate order: i, f, g, o
      const iOff = j;
      const fOff = H + j;
      const gOff = 2 * H + j;
      const oOff = 3 * H + j;

      let gi = bIH[iOff] + bHH[iOff] + wIH[iOff] * xt;
      let gf = bIH[fOff] + bHH[fOff] + wIH[fOff] * xt;
      let gg = bIH[gOff] + bHH[gOff] + wIH[gOff] * xt;
      let go = bIH[oOff] + bHH[oOff] + wIH[oOff] * xt;

      const ri = iOff * H;
      const rf = fOff * H;
      const rg = gOff * H;
      const ro = oOff * H;
      for (let k = 0; k < H; k++) {
        const hk = h[k];
        gi += wHH[ri + k] * hk;
        gf += wHH[rf + k] * hk;
        gg += wHH[rg + k] * hk;
        go += wHH[ro + k] * hk;
      }

      const ig = sigmoid(gi);
      const fg = sigmoid(gf);
      const cg = Math.tanh(gg);
      const og = sigmoid(go);

      const cn = fg * c[j] + ig * cg;
      nextC[j] = cn;
      nextH[j] = og * Math.tanh(cn);
    }
    h.set(nextH);
    c.set(nextC);
  }

  let logit = fcB;
  for (let j = 0; j < H; j++) logit += fcW[j] * h[j];
  return sigmoid(logit);
}

/** Paper B: exact PyTorch nn.GRU(input_size=1, hidden_size=64, batch_first=True) + Linear + Sigmoid. */
function runGRU(x) {
  const { H, wIH, wHH, bIH, bHH, fcW, fcB } = GRU;
  const h = new Float64Array(H);
  const nextH = new Float64Array(H);

  for (let t = 0; t < x.length; t++) {
    const xt = x[t];
    for (let j = 0; j < H; j++) {
      // PyTorch gate order: r, z, n
      const rOff = j;
      const zOff = H + j;
      const nOff = 2 * H + j;

      let rSum = bIH[rOff] + bHH[rOff] + wIH[rOff] * xt;
      let zSum = bIH[zOff] + bHH[zOff] + wIH[zOff] * xt;
      let nIH = bIH[nOff] + wIH[nOff] * xt;
      let nHH = bHH[nOff];

      const rr = rOff * H;
      const rz = zOff * H;
      const rn = nOff * H;
      for (let k = 0; k < H; k++) {
        const hk = h[k];
        rSum += wHH[rr + k] * hk;
        zSum += wHH[rz + k] * hk;
        nHH += wHH[rn + k] * hk;
      }

      const r = sigmoid(rSum);
      const z = sigmoid(zSum);
      const n = Math.tanh(nIH + r * nHH);
      nextH[j] = (1 - z) * n + z * h[j];
    }
    h.set(nextH);
  }

  let logit = fcB;
  for (let j = 0; j < H; j++) logit += fcW[j] * h[j];
  return sigmoid(logit);
}

/** Paper B: exact sklearn MLPClassifier(hidden_layer_sizes=(16,), activation="relu", out="logistic"). */
function runMetaMLP(pLstm, pGru) {
  const { coefs, intercepts } = WEIGHTS.paper_b_meta;
  const W0 = coefs[0]; // (2, 16)
  const b0 = intercepts[0]; // (16,)
  const W1 = coefs[1]; // (16, 1)
  const b1 = intercepts[1][0];

  const hidden = new Float64Array(b0.length);
  for (let j = 0; j < b0.length; j++) {
    const z = pLstm * W0[0][j] + pGru * W0[1][j] + b0[j];
    hidden[j] = z > 0 ? z : 0; // ReLU
  }

  let logit = b1;
  for (let j = 0; j < hidden.length; j++) {
    logit += hidden[j] * W1[j][0];
  }
  return sigmoid(logit);
}

/** Validate inputs and return predictions matching the Gradio /predict schema. */
export async function predict(features30, threshold = 0.5) {
  if (!Array.isArray(features30) || features30.length !== 30) {
    throw new Error("Expected exactly 30 numeric features [Time, V1..V28, Amount].");
  }
  const nums = features30.map(Number);
  if (nums.some((v) => !Number.isFinite(v))) {
    throw new Error("All 30 features must be finite numbers.");
  }
  const thr = Number(threshold);
  if (!Number.isFinite(thr) || thr < 0.01 || thr > 0.99) {
    throw new Error("Threshold must be between 0.01 and 0.99.");
  }

  const xScaled = scaleFeatures(nums);

  const tA = nowMs();
  const probA = runPaperARF(xScaled);
  const msA = nowMs() - tA;

  const tB = nowMs();
  const pLstm = runLSTM(xScaled);
  const pGru = runGRU(xScaled);
  const probB = runMetaMLP(pLstm, pGru);
  const msB = nowMs() - tB;

  return {
    threshold: Number(thr.toFixed(4)),
    model_a: {
      name: WEIGHTS.paper_a_rf.name,
      fraud_probability: Number(probA.toFixed(6)),
      label: probA >= thr ? "Fraud" : "Normal",
      prediction: probA >= thr ? 1 : 0,
      inference_ms: Number(msA.toFixed(4)),
    },
    model_b: {
      name: WEIGHTS.paper_b_meta.name,
      fraud_probability: Number(probB.toFixed(6)),
      label: probB >= thr ? "Fraud" : "Normal",
      prediction: probB >= thr ? 1 : 0,
      inference_ms: Number(msB.toFixed(4)),
      base_probabilities: {
        lstm: Number(pLstm.toFixed(6)),
        gru: Number(pGru.toFixed(6)),
      },
    },
  };
}
