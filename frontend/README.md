---
title: CCFD 3D Frontend
sdk: static
emoji: 🛡️
colorFrom: blue
colorTo: indigo
pinned: false
---

# Banque Européenne 3D — Interactive Bank Lobby Frontend

Interactive zero-build Three.js (`three@0.170.0`) European bank simulation comparing two *IEEE Access* credit card fraud detection models live in the browser:

- **Desk Receptionists**: **Arthur** (Desk 1), **Daniel** (Desk 2), and **Lucas** (Desk 3) — three distinct male bank receptionists
- **Side Model Displays**: Grounded **MODEL A** (`RandomForest (SMOTE)` — Jemai et al., *IEEE Access* 2024) and **MODEL B** (`LSTM + GRU + MLP Stacking (SMOTE-ENN)` — Mienye & Sun, *IEEE Access* 2023)
- **Marcus (Security)**: Intercepts and escorts flagged fraudsters to Security Holding

## Features
- **European Bank Exterior → Lobby**: Click the brass double entrance doors directly to swing them open and glide inside the marble lobby (no enter button).
- **Diverse Articulated 3D Humans**: Unique painted faces, 6 hairstyles, tailored outfits, desk laptops, brass nameplates, and smooth seated / idle / walk / run / cash-handoff animations (zero robots, zero external `.glb` files).
- **Live Transaction Actions**:
  - **NORMAL**: Seated receptionist leans forward and hands a green cash stack across the counter; customer waits until the receptionist finishes speaking (`"Approved, here is your cash."`) before exiting through the open entrance doors.
  - **FRAUD**: Fire alarm + security dispatch; suspect remains at the counter with hands raised until **Officer Marcus** physically arrives and escorts them through the hinged **Security Holding** door.
  - **SPLIT**: Models disagree — customer walks through the hinged **Manager Review** door.
- **Physical Door & Obstacle Collisions**: Hinged doors open/close automatically and AABB obstacle checks prevent walking through desks, velvet stanchions, marble columns, walls, or closed doors.
- **Docked Input Drawers**: `Custom Tx` builder (Amount, Time, top 6 PCA sliders + presets) and `Batch Paste` (supports 7 list formats including `synthetic_10_rows.txt`) open cleanly below the 3D bank canvas so lobby activity is never covered.
- **Soundscape & 3-Persona Voice**: Web Audio API foley (lobby ambience, wall-clock tick-tock, door chimes/locks, footsteps, card beep, banknote counting, radio chirp, fire alarm) + Web Speech API voices with dedicated `Sound` and `Voice` toggles.
- **Unified `api.js`**: Supports `"browser"` (default standalone on HF Static Space via `./inference.js` + `./weights.js`), `"worker"` (Vercel `/api`), and `"gradio"` (`http://127.0.0.1:7860` locally).

## Running Locally
```powershell
# Terminal 1 (optional local API):
python hf_space/app.py

# Terminal 2 (Frontend):
cd frontend
python -m http.server 8000
```
Open `http://127.0.0.1:8000`. Configure `API_MODE` and `API_URL` at the top of `api.js`.
