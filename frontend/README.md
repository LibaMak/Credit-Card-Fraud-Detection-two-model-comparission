---
title: CCFD 3D Frontend
sdk: static
emoji: 🛡️
colorFrom: blue
colorTo: indigo
pinned: false
---

# Banque Européenne 3D

A Three.js (`three@0.170.0`, no build step) bank where improved *IEEE Access* credit card fraud models score the same customers live in the browser (plus untouched baselines in the comparison sheet).

- **Model A (Improved)**: Tuned `XGBoost` — Paper A family (Jemai et al., 2024), cost-optimal cut `0.254` (`60/74` caught, `7` false alarms, `€4,302` test cost)
- **Model B (Improved)**: `MLP (128, 64)` raw — Paper B family (Mienye & Sun, 2023), cost-optimal cut `0.514` (`58/74` caught, `8` false alarms)
- **Chief Model C (Improved)**: Soft-Vote Ensemble (`XGBoost` + `MLP` + Weighted `LSTM+GRU`), cut `0.473` (`58/74` caught, `4` false alarms, Precision `93.5%`, F1 `0.853`)

## What is inside
- **Entrance**: a rainy night street with a wet, reflecting road and passing cars, which stop to let the visitor cross. Rain and cars are left out for visitors who ask for reduced motion. Step inside, or take a two-minute guided tour.
- **Fraud desk**: send an honest customer, a fraud, a case where the models disagree, a fraud both models miss, or a real test-split **Hard case** (`hard_cases.json`). Launches on **Tuned** cost-optimal cuts (`A: 0.254`, `B: 0.514`, `C: 0.473`) with a manual slider override.
- **Three windows**: three receptionists, each with their own line. In a queue (live stream, send five, pasted list) customers spread over all three and their cards are scored one after another. The people at the side windows between queues are background only: they are not scored or logged.
- **Automated Manager Review**: when Model A and Model B disagree, the customer walks to Manager Review and the verdict is resolved by the fixed rule (`mean(pA, pB) >= mean(cutA, cutB)`) alongside Chief Model C's probability (zero human override).
- **Fraud alarm**: when both models flag a fraud, the card is declined, a brass grille rises, beacons turn and two guards corner the fraudster.
- **Desk tools**: live stream & send five (drawn from the 40 unbiased real test samples), hard case button, build a transaction with 3 live scores (`Model A`, `Model B`, `Chief C`), paste a list, and a desk log tracking `Model A`, `Model B`, and `Final (Policy)`.
- **Why was it stopped?**: counterfactual check plus top-5 z-score deviations (`V1..V28` anonymized PCA features).
- **Results vault**: 74 test fraud lockers and 3 glass cylinders contrasting false alarms: Paper A Baseline (`230`) → Model A XGBoost (`7`) → Chief Model C (`4`).
- **Full comparison**: bars, 3 confusion matrices (with EUR cost & 95% F1 CI), baseline ROC curves, improved winners + all 21 baseline models, and the differences between the papers.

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
| `api.js`, `inference.js`, `weights.js` | Browser scoring (`0.493 MB` combined, `120/120` parity) |
| `hard_cases.json` | Real test-split missed frauds & false alarms |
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
