/**
 * Build-time asset fetcher for Vercel deployment.
 * Pulls exact exported weights, test samples, metrics JSON, and Fraud Arena
 * frontend files from LibaMaknojia/ccfd-paper-b/web_assets into the build.
 * Zero runtime dependency on Hugging Face after the build completes.
 */

import fs from "node:fs";
import path from "node:path";

const HF_BASE =
  "https://huggingface.co/LibaMaknojia/ccfd-paper-b/resolve/main/web_assets";

const FILES = [
  { remote: "weights.js", local: "api/weights.js" },
  { remote: "samples_data.js", local: "api/samples_data.js" },
  { remote: "metrics.json", local: "frontend/metrics.json" },
  { remote: "index.html", local: "frontend/index.html" },
  { remote: "style.css", local: "frontend/style.css" },
  { remote: "app.js", local: "frontend/app.js" },
  { remote: "api.js", local: "frontend/api.js" },
];

for (const { remote, local } of FILES) {
  const outPath = path.resolve(process.cwd(), local);
  if (fs.existsSync(outPath) && fs.statSync(outPath).size > 0) {
    console.log(`[fetch_assets] Already exists: ${local}`);
    continue;
  }
  const url = `${HF_BASE}/${remote}`;
  console.log(`[fetch_assets] Downloading ${url} -> ${local}`);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to download ${url}: HTTP ${resp.status}`);
  }
  const text = await resp.text();
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, text, "utf8");
  console.log(`[fetch_assets] Saved ${local} (${text.length} bytes)`);
}

// Materialize frontend/sample_transactions.json for browser fallback.
const sampleJsonPath = path.resolve(process.cwd(), "frontend/sample_transactions.json");
if (!fs.existsSync(sampleJsonPath)) {
  const { SAMPLES } = await import("../api/samples_data.js");
  fs.writeFileSync(sampleJsonPath, JSON.stringify(SAMPLES, null, 2), "utf8");
  console.log("[fetch_assets] Wrote frontend/sample_transactions.json");
}
