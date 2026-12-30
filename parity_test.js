/**
 * Parity verification test: JS inference (api/inference.js) vs Python reference
 * on 120 untouched test rows (60 fraud + 60 normal).
 *
 * Exits with code 0 ONLY if every improved model has max_abs_diff < 1e-4.
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { predict } from "./api/inference.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REF_PATH = path.join(__dirname, "models", "improved", "_parity_ref_120.json");
const TOL = 1e-4;

async function main() {
  const ref = JSON.parse(fs.readFileSync(REF_PATH, "utf-8"));
  const rows = ref.rows;
  console.log(`[parity_test] Checking ${rows.length} test rows against Python reference (tol < ${TOL})...`);

  const stats = {
    model_a: { maxDiff: 0, agree: 0, thr: ref.thresholds.model_a },
    model_b: { maxDiff: 0, agree: 0, thr: ref.thresholds.model_b },
    lstm_gru: { maxDiff: 0, agree: 0, thr: 0.5 },
    model_c: { maxDiff: 0, agree: 0, thr: ref.thresholds.model_c },
    base_a: { maxDiff: 0, agree: 0, thr: 0.5 },
    base_b: { maxDiff: 0, agree: 0, thr: 0.5 },
  };

  for (const r of rows) {
    const out = await predict(r.features, null, { includeBaselines: true });
    const checks = [
      ["model_a", out.model_a.fraud_probability, r.p_a],
      ["model_b", out.model_b.fraud_probability, r.p_b],
      ["lstm_gru", out.model_c.members.lstm_gru, r.p_rnn],
      ["model_c", out.model_c.fraud_probability, r.p_c],
      ["base_a", out.baselines.paper_a.fraud_probability, r.base_a],
      ["base_b", out.baselines.paper_b.fraud_probability, r.base_b],
    ];
    for (const [k, jsP, pyP] of checks) {
      const diff = Math.abs(jsP - pyP);
      if (diff > stats[k].maxDiff) stats[k].maxDiff = diff;
      const t = stats[k].thr;
      if ((jsP >= t) === (pyP >= t)) stats[k].agree += 1;
    }
  }

  let allPass = true;
  for (const [k, s] of Object.entries(stats)) {
    const ok = s.maxDiff < TOL;
    if (!ok && !k.startsWith("base_")) allPass = false;
    console.log(
      `  ${k.padEnd(10)} | max_abs_diff = ${s.maxDiff.toExponential(3)} | label_agree = ${s.agree}/${rows.length} | ${ok ? "PASS" : "FAIL"}`
    );
  }

  if (!allPass) {
    console.error(`[parity_test] FAILED — max_abs_diff exceeded ${TOL}`);
    process.exit(1);
  }
  console.log(`[parity_test] ALL IMPROVED MODELS PASSED (< ${TOL}) on ${rows.length} test rows.`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
