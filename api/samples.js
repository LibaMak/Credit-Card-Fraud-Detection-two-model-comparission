/**
 * Vercel Serverless Function: GET /api/samples
 * Returns 20 fraud + 20 normal RAW (unscaled) rows from the untouched TEST split.
 */

import { SAMPLES } from "./samples_data.js";

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET,OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }
  if (req.method !== "GET") {
    return res.status(405).json({ error: "Method not allowed. Use GET." });
  }

  return res.status(200).json(SAMPLES);
}
