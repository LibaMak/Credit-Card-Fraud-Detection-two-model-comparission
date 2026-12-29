// Real data behind the bank: test metrics, sample transactions and in-browser scoring.
import {predict} from './inference.js';

const load = async f => { const r = await fetch(f); if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`); return r.json(); };
const [metrics, samples] = await Promise.all([load('./metrics.json'), load('./sample_transactions.json')]);

export const META = metrics.metadata, MODELS = metrics.models, FRAUDS = META.test_fraud;
const byId = id => MODELS.find(m => m.id === id);
export const MODEL_A = byId('PaperA_RandomForest_SMOTE'), MODEL_B = byId('PaperB_Ensemble_SMOTEENN'), MODEL_B_RAW = byId('PaperB_Ensemble_Raw');

export const money = n => '$' + Number(n).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});
export const pct = v => (v * 100 < .1 ? '<0.1' : (v * 100).toFixed(1)) + '%';

/** Both models' fraud probabilities, computed in the browser with the exported weights. */
export const scoreLocal = async f => { const r = await predict(f, .5); return {a: r.model_a.fraud_probability, b: r.model_b.fraud_probability}; };

// Six features that separate fraud best, and typical values for a normal transaction.
export const SIGNALS = [{i: 17, min: -16}, {i: 14, min: -15}, {i: 12, min: -15}, {i: 10, min: -15}, {i: 16, min: -12}, {i: 3, min: -16}].map(s => ({...s, max: 3}));
export const NORMAL_V = [
  0.0195, 0.0631, 0.1827, -0.023, -0.054, -0.273, 0.0414,
  0.0226, -0.0489, -0.092, -0.0355, 0.1424, -0.0146, 0.0503,
  0.0496, 0.0657, -0.0645, -0.0028, 0.0037, -0.0629, -0.0294,
  0.0064, -0.0106, 0.0413, 0.0162, -0.0522, 0.0013, 0.0112,
];
export const PRESETS = {
  normal: {id: 'Everyday purchase', amount: 45, hours: 12, v: {17: -.06, 14: .05, 12: .14, 10: -.09, 16: .07, 3: .18}},
  borderline: {id: 'Borderline purchase', amount: 220, hours: 2, v: {17: -2.2, 14: -3.2, 12: -2.4, 10: -1.8, 16: -1.5, 3: -2}},
  highrisk: {id: 'High-risk purchase', amount: 480, hours: 3.5, v: {17: -5.6, 14: -6.7, 12: -5.7, 10: -4.7, 16: -3.6, 3: -5.3}},
};
export function presetFeatures(p) { const v = [...NORMAL_V]; for (const k in p.v) v[k - 1] = p.v[k]; return [p.hours * 3600, ...v, p.amount]; }

const scored = async c => ({...c, ...await scoreLocal(c.features)});
/** 40 real test transactions, scored once at start-up. */
export const SAMPLES = await Promise.all([...samples.fraud, ...samples.normal].map(scored));
export const BORDERLINE = await scored({id: PRESETS.borderline.id, true_label: null, amount: PRESETS.borderline.amount, features: presetFeatures(PRESETS.borderline)});

/**
 * Why was it stopped? Set features back to normal, biggest effect first, until the model would approve.
 * Resolves to {names, score} or null when eight features are not enough.
 */
export async function whatWouldClear(features, key, cut) {
  const f = [...features], names = [];
  while (names.length < 8) {
    let best = null; const now = (await scoreLocal(f))[key];
    for (let i = 1; i <= 28; i++) { if (names.includes('V' + i)) continue; const g = [...f]; g[i] = NORMAL_V[i - 1]; const s = (await scoreLocal(g))[key], gain = now - s, far = Math.abs(f[i] - g[i]); if (!best || gain > best.gain + 1e-5 || (Math.abs(gain - best.gain) <= 1e-5 && far > best.far)) best = {i, s, gain, far}; }
    f[best.i] = NORMAL_V[best.i - 1]; names.push('V' + best.i); if (best.s < cut) return {names, score: best.s};
    await new Promise(r => setTimeout(r));
  }
  return null;
}

// ---------- pasted lists of 30 numbers, in any of the common shapes
function inferTrueLabel(labelText) {
  const up = String(labelText || "").toUpperCase();
  if (/\b(NON|NOT|NO)[\s_-]*FRAUD/.test(up)) return 0;
  if (up.includes("FRAUD") || up.includes("ABNORMAL")) return 1;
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

export function parseBatchFeatures(text) {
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
    const id = /[a-z]/i.test(labelPart) && !/^[\d.\-+eE\s,;]+$/.test(labelPart) ? labelPart : `list_${chunks.length + 1}`;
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

