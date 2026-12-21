/**
 * Vercel Serverless Function: POST /api/predict
 * Body: { "features": [...30 raw numbers...], "threshold": 0.5 }
 */

import { predict } from "./inference.js";

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST,OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed. Use POST." });
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    const features = Array.isArray(body) ? body : body.features;
    const threshold = body.threshold ?? 0.5;
    const result = await predict(features, threshold);
    return res.status(200).json(result);
  } catch (err) {
    return res.status(400).json({ error: err.message || "Invalid prediction request." });
  }
}
