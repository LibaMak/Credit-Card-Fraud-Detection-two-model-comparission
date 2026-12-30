---
title: CCFD 3D Frontend
sdk: static
emoji: 🛡️
colorFrom: blue
colorTo: indigo
pinned: false
---

# Banque Européenne 3D

A Three.js (`three@0.170.0`, no build step) bank where two *IEEE Access* credit card fraud models score the same customers, live in the browser.

- **Model A**: Random Forest with SMOTE (Jemai et al., 2024)
- **Model B**: LSTM + GRU + MLP stack with SMOTE-ENN (Mienye & Sun, 2023)

## What is inside
- **Entrance**: a rainy night street with a wet, reflecting road and passing cars, which stop to let the visitor cross. Rain and cars are left out for visitors who ask for reduced motion. Step inside, or take a two-minute guided tour.
- **Fraud desk**: send an honest customer, a fraud, a case where the models disagree, or a fraud both models miss. Customers come from 40 real test transactions and are scored live. If no real case makes the models disagree at the current cut-off, a built borderline example is used.
- **Three windows**: three receptionists, each with their own line. In a queue (live stream, send five, pasted list) customers spread over all three and their cards are scored one after another. The people at the side windows between queues are background only: they are not scored or logged.
- **Fraud alarm**: when both models flag a fraud, the card is declined, a brass grille rises, beacons turn and two guards corner the fraudster.
- **Desk tools**: live stream, send five, build a transaction with live scores, paste a list (same formats as before), and a desk log that shows what was caught, missed or wrongly stopped.
- **Why was it stopped?**: finds which features, set back to a normal value, would make each model approve the card.
- **Results vault**: frauds caught and innocent customers stopped, counted from `metrics.json`.
- **Full comparison**: bars, confusion matrices, ROC curves, the table of all 21 models and the differences between the papers.

- **Look around**: hold the arrow keys or drag for a full 360 degree view from the entrance, the desk or the vault.

## Files
| File | Job |
|---|---|
| `app.js` | Buttons, side panels, tour |
| `bank.js` | 3D scene, people, gauges, camera |
| `street.js` | Road, cars and rain outside |
| `data.js` | Metrics, samples, list parser |
| `compare.js` | Comparison sheet and charts |
| `audio.js` | Synthesised sounds and voices |
| `api.js`, `inference.js`, `weights.js` | Model scoring |
| `bank/` | 3D models, textures, fonts. See Credits |

## Credits
- **People**: Microsoft Rocketbox, MIT, see `bank/people-license.txt`.
- **Cars** (`bank/cars.glb`): Vehicles by Comrade1280 (Sketchfab), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), changed: ["Generic passenger car pack"](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) and ["Generic civil service vehicles pack"](https://sketchfab.com/3d-models/generic-civil-service-vehicles-pack-8ff2a13f30914932a70c7950cfa58465). Rescaled, wheels separated, textures reduced, repainted.
- **Night sky** (`bank/night.hdr`): "Dikhololo Night" from [Poly Haven](https://polyhaven.com/a/dikhololo_night), CC0.

## Running locally
```powershell
cd frontend
python -m http.server 8000
```
Open `http://127.0.0.1:8000`. Scoring runs in the browser. To score with the local Gradio server instead, start `python hf_space/app.py` and open `http://127.0.0.1:8000/?api=gradio`.
