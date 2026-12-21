---
title: CCFD 3D Frontend
sdk: static
emoji: 🛡️
colorFrom: blue
colorTo: indigo
pinned: false
---

# Fraud Arena — Three.js 3D Frontend

Interactive zero-build Three.js (`three@0.170.0`) comparison arena for two IEEE Access credit card fraud detection models:

- **Guard A ("The Bank Guard", amber)**: `RandomForest (SMOTE)` — Jemai et al., *IEEE Access* (2024)
- **Guard B ("The Neural Sentinel", cyan)**: `LSTM + GRU + MLP Stacking (SMOTE-ENN)` — Mienye & Sun, *IEEE Access* (2023)

## Features
- 3D guards built purely from Three.js primitives facing each other across an arena.
- Flying credit card (`CanvasTexture` with masked card number, amount, and chip) with animated scan beams.
- Live probability pillars + `CSS2DRenderer` labels driven strictly by API responses (no hard-coded results).
- Verdicts using shape + text stamps (`FRAUD` octagon / `CLEARED` shield), blinking sirens, camera shake (respecting `prefers-reduced-motion`), and `Split verdict` spark bursts on disagreement.
- **Heist Belt** mode rolling 20 mixed test transactions down a conveyor with live per-model scoreboards (Caught / Missed / False Alarms).
- **Strictness slider** (`0.01`–`0.99`) sent to the API and re-scoring the active card.
- Unified `api.js` supporting `"worker"`, `"gradio"`, and `"browser"` modes with automatic fallback to local `sample_transactions.json` / optional `api/inference.js`.

## Running Locally
```powershell
# Terminal 1 (API):
python hf_space/app.py

# Terminal 2 (Frontend):
cd frontend
python -m http.server 8000
```
Open `http://127.0.0.1:8000`. Configure `API_MODE` and `API_URL` at the top of `api.js`.
