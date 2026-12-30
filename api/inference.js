/**
 * Pure JavaScript inference engine for exact parity with PyTorch, XGBoost & scikit-learn.
 *
 * Supports:
 * - Improved Model A: XGBoost Tuned (XGB_Tuned_Top1)
 * - Improved Model B: Dense MLP Neural (MLP_Raw)
 * - Improved Model C: Chief Soft-Vote Ensemble (XGB + MLP + weighted LSTM+GRU stack)
 * - Untouched baselines: Paper A RF (SMOTE) & Paper B LSTM+GRU Stack (SMOTE-ENN)
 * - Feature z-score deviation helper (top 5 deviating features for hologram view)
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
  return new Float32Array(bytes.slice().buffer);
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

function decodeRnnWeights(raw) {
  return {
    H: raw.hidden_size,
    wIH: decodeFloat32(raw.weight_ih_l0),
    wHH: decodeFloat32(raw.weight_hh_l0),
    bIH: decodeFloat32(raw.bias_ih_l0),
    bHH: decodeFloat32(raw.bias_hh_l0),
    fcW: decodeFloat32(raw.fc_weight),
    fcB: decodeFloat32(raw.fc_bias)[0],
  };
}

function decodeMlpWeights(raw) {
  return {
    shapes: raw.shapes,
    coefs: raw.coefs.map(decodeFloat32),
    intercepts: raw.intercepts.map(decodeFloat32),
  };
}

// Decode weights once on module load
const BASE_LSTM = decodeRnnWeights(WEIGHTS.paper_b_lstm);
const BASE_GRU = decodeRnnWeights(WEIGHTS.paper_b_gru);
const IMP_B_MLP = WEIGHTS.improved_b_mlp ? decodeMlpWeights(WEIGHTS.improved_b_mlp) : null;
const IMP_C_LSTM = WEIGHTS.improved_c_rnn ? decodeRnnWeights(WEIGHTS.improved_c_rnn.lstm) : null;
const IMP_C_GRU = WEIGHTS.improved_c_rnn ? decodeRnnWeights(WEIGHTS.improved_c_rnn.gru) : null;

export const DEFAULT_THRESHOLDS = WEIGHTS.default_thresholds || {
  model_a: 0.5,
  model_b: 0.5,
  model_c: 0.5,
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

/** Paper A baseline: traverse sklearn RandomForestClassifier trees. */
function runPaperARF(x) {
  const trees = WEIGHTS.paper_a_rf.trees;
  let sum = 0;
  for (const tr of trees) {
    let node = 0;
    while (tr.children_left[node] !== -1) {
      const feat = tr.feature[node];
      node = x[feat] <= tr.threshold[node] ? tr.children_left[node] : tr.children_right[node];
    }
    sum += tr.prob_pos[node];
  }
  return sum / trees.length;
}

/** Generic exact PyTorch nn.LSTM(input_size=1, hidden_size=H, batch_first=True) + Linear + Sigmoid. */
function runLSTMModel(x, rnn) {
  const { H, wIH, wHH, bIH, bHH, fcW, fcB } = rnn;
  const h = new Float64Array(H);
  const c = new Float64Array(H);
  const nextH = new Float64Array(H);
  const nextC = new Float64Array(H);

  for (let t = 0; t < x.length; t++) {
    const xt = x[t];
    for (let j = 0; j < H; j++) {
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

/** Generic exact PyTorch nn.GRU(input_size=1, hidden_size=H, batch_first=True) + Linear + Sigmoid. */
function runGRUModel(x, rnn) {
  const { H, wIH, wHH, bIH, bHH, fcW, fcB } = rnn;
  const h = new Float64Array(H);
  const nextH = new Float64Array(H);

  for (let t = 0; t < x.length; t++) {
    const xt = x[t];
    for (let j = 0; j < H; j++) {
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

/** Baseline Paper B meta-MLP (2 -> 16 -> 1). */
function runBaseMetaMLP(pLstm, pGru) {
  const { coefs, intercepts } = WEIGHTS.paper_b_meta;
  const W0 = coefs[0];
  const b0 = intercepts[0];
  const W1 = coefs[1];
  const b1 = intercepts[1][0];

  const hidden = new Float64Array(b0.length);
  for (let j = 0; j < b0.length; j++) {
    const z = pLstm * W0[0][j] + pGru * W0[1][j] + b0[j];
    hidden[j] = z > 0 ? z : 0;
  }

  let logit = b1;
  for (let j = 0; j < hidden.length; j++) logit += hidden[j] * W1[j][0];
  return sigmoid(logit);
}

/** Exact XGBoost binary:logistic traversal using float32 `<` threshold comparison. */
function runXGBoost(x, model) {
  let margin = model.base_margin;
  const trees = model.trees;
  for (let t = 0; t < trees.length; t++) {
    const tr = trees[t];
    let node = 0;
    while (tr.feat[node] !== -1) {
      const f = tr.feat[node];
      const cond = Math.fround(tr.thr[node]);
      node = x[f] < cond ? tr.left[node] : tr.right[node];
    }
    margin += tr.leaf[node];
  }
  return sigmoid(margin);
}

/** Exact arbitrary-depth sklearn MLPClassifier (ReLU hidden + logistic output). */
function runDenseMLP(x, mlp) {
  let cur = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) cur[i] = x[i];

  for (let l = 0; l < mlp.shapes.length; l++) {
    const [nIn, nOut] = mlp.shapes[l];
    const W = mlp.coefs[l];
    const b = mlp.intercepts[l];
    const next = new Float64Array(nOut);
    const isLast = l === mlp.shapes.length - 1;
    for (let j = 0; j < nOut; j++) {
      let sum = b[j];
      for (let i = 0; i < nIn; i++) {
        sum += cur[i] * W[i * nOut + j];
      }
      next[j] = isLast ? sigmoid(sum) : (sum > 0 ? sum : 0);
    }
    cur = next;
  }
  return cur[0];
}

/** Weighted LSTM+GRU stack with LogisticRegression meta-learner (Chief Member 3). */
function runWeightedRnnStack(x) {
  const pLstm = runLSTMModel(x, IMP_C_LSTM);
  const pGru = runGRUModel(x, IMP_C_GRU);
  const { coef, intercept } = WEIGHTS.improved_c_rnn.meta_lr;
  const logit = coef[0] * pLstm + coef[1] * pGru + intercept;
  return { prob: sigmoid(logit), lstm: pLstm, gru: pGru };
}

/** Return top-K features deviating most from training mean (z-score). */
export function computeTopDeviations(raw30, topK = 5) {
  if (!WEIGHTS.feature_stats || !Array.isArray(raw30) || raw30.length !== 30) return [];
  const xScaled = scaleFeatures(raw30);
  const { names, mean, std } = WEIGHTS.feature_stats;
  const items = [];
  for (let i = 0; i < 30; i++) {
    const z = (xScaled[i] - mean[i]) / std[i];
    items.push({
      feature: names[i],
      raw: Number(raw30[i]),
      z_score: Number(z.toFixed(3)),
      abs_z: Math.abs(z),
    });
  }
  items.sort((a, b) => b.abs_z - a.abs_z);
  return items.slice(0, topK).map(({ abs_z, ...rest }) => rest);
}

/**
 * Predict with improved models A (XGB), B (MLP), C (Chief Soft-Vote)
 * and include untouched baseline scores for comparison.
 *
 * @param {number[]} features30 - Raw [Time, V1..V28, Amount]
 * @param {number|null} threshold - Optional shared threshold override (null uses tuned OOF thresholds)
 * @param {object} options - Optional { thrA, thrB, thrC, includeBaselines }
 */
export async function predict(features30, threshold = null, options = {}) {
  if (!Array.isArray(features30) || features30.length !== 30) {
    throw new Error("Expected exactly 30 numeric features [Time, V1..V28, Amount].");
  }
  const nums = features30.map(Number);
  if (nums.some((v) => !Number.isFinite(v))) {
    throw new Error("All 30 features must be finite numbers.");
  }

  let thrA = DEFAULT_THRESHOLDS.model_a;
  let thrB = DEFAULT_THRESHOLDS.model_b;
  let thrC = DEFAULT_THRESHOLDS.model_c;

  if (threshold !== null && threshold !== undefined) {
    const thr = Number(threshold);
    if (!Number.isFinite(thr) || thr < 0.01 || thr > 0.99) {
      throw new Error("Threshold must be between 0.01 and 0.99.");
    }
    thrA = thr;
    thrB = thr;
    thrC = thr;
  }
  if (Number.isFinite(Number(options.thrA))) thrA = Number(options.thrA);
  if (Number.isFinite(Number(options.thrB))) thrB = Number(options.thrB);
  if (Number.isFinite(Number(options.thrC))) thrC = Number(options.thrC);

  const xScaled = scaleFeatures(nums);

  // Improved Model A (XGBoost Tuned)
  const tA = nowMs();
  const probA = WEIGHTS.improved_a_xgb ? runXGBoost(xScaled, WEIGHTS.improved_a_xgb) : runPaperARF(xScaled);
  const msA = nowMs() - tA;

  // Improved Model B (Dense MLP)
  const tB = nowMs();
  const probB = IMP_B_MLP ? runDenseMLP(xScaled, IMP_B_MLP) : runBaseMetaMLP(runLSTMModel(xScaled, BASE_LSTM), runGRUModel(xScaled, BASE_GRU));
  const msB = nowMs() - tB;

  // Improved Model C (Chief Soft-Vote: XGB + MLP + Weighted LSTM+GRU)
  const tC = nowMs();
  const rnnRes = IMP_C_LSTM && IMP_C_GRU ? runWeightedRnnStack(xScaled) : { prob: probB, lstm: probB, gru: probB };
  const probC = (probA + probB + rnnRes.prob) / 3.0;
  const msC = msA + msB + (nowMs() - tC);

  // Untouched baseline predictions (computed lazily only when requested or needed by parity test)
  let baselines = null;
  if (options.includeBaselines !== false) {
    const baseA = runPaperARF(xScaled);
    const bl = runLSTMModel(xScaled, BASE_LSTM);
    const bg = runGRUModel(xScaled, BASE_GRU);
    const baseB = runBaseMetaMLP(bl, bg);
    baselines = {
      paper_a: {
        name: WEIGHTS.paper_a_rf.name,
        fraud_probability: Number(baseA.toFixed(6)),
        label: baseA >= 0.5 ? "Fraud" : "Normal",
      },
      paper_b: {
        name: WEIGHTS.paper_b_meta.name,
        fraud_probability: Number(baseB.toFixed(6)),
        label: baseB >= 0.5 ? "Fraud" : "Normal",
        base_probabilities: { lstm: Number(bl.toFixed(6)), gru: Number(bg.toFixed(6)) },
      },
    };
  }

  const topDeviations = computeTopDeviations(nums, 5);

  return {
    threshold: Number(thrA.toFixed(4)),
    thresholds: {
      model_a: Number(thrA.toFixed(4)),
      model_b: Number(thrB.toFixed(4)),
      model_c: Number(thrC.toFixed(4)),
    },
    model_a: {
      name: WEIGHTS.improved_a_xgb ? WEIGHTS.improved_a_xgb.name : WEIGHTS.paper_a_rf.name,
      fraud_probability: Number(probA.toFixed(6)),
      threshold: Number(thrA.toFixed(4)),
      label: probA >= thrA ? "Fraud" : "Normal",
      prediction: probA >= thrA ? 1 : 0,
      inference_ms: Number(msA.toFixed(4)),
    },
    model_b: {
      name: WEIGHTS.improved_b_mlp ? WEIGHTS.improved_b_mlp.name : WEIGHTS.paper_b_meta.name,
      fraud_probability: Number(probB.toFixed(6)),
      threshold: Number(thrB.toFixed(4)),
      label: probB >= thrB ? "Fraud" : "Normal",
      prediction: probB >= thrB ? 1 : 0,
      inference_ms: Number(msB.toFixed(4)),
      base_probabilities: {
        lstm: Number(rnnRes.lstm.toFixed(6)),
        gru: Number(rnnRes.gru.toFixed(6)),
      },
    },
    model_c: {
      name: WEIGHTS.chief_meta ? WEIGHTS.chief_meta.name : "Chief Soft-Vote Ensemble",
      fraud_probability: Number(probC.toFixed(6)),
      threshold: Number(thrC.toFixed(4)),
      label: probC >= thrC ? "Fraud" : "Normal",
      prediction: probC >= thrC ? 1 : 0,
      inference_ms: Number(msC.toFixed(4)),
      members: {
        xgb: Number(probA.toFixed(6)),
        mlp: Number(probB.toFixed(6)),
        lstm_gru: Number(rnnRes.prob.toFixed(6)),
        lstm: Number(rnnRes.lstm.toFixed(6)),
        gru: Number(rnnRes.gru.toFixed(6)),
      },
    },
    top_deviations: topDeviations,
    baselines,
  };
}
