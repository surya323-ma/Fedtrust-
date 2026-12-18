# FedTrust: Adaptive, Private and Explainable Federated Learning

M.Tech major project. Five simulated hospitals jointly train a diagnosis model (Wisconsin breast-cancer data, built into scikit-learn, no download) without sharing records.

## Research contributions
| Gap | Implementation (`fl_core.py`) | Metric reported |
|---|---|---|
| Non-IID, unequal sizes | Dirichlet label skew + size skew; **Adaptive** aggregation: weight ∝ n·(1+local loss)/(1+drift), per-client proximal μ·drift | accuracy, worst-hospital accuracy |
| Privacy | Update clipping + Gaussian noise (central DP) | ε (Gaussian + advanced composition, indicative upper bound) |
| Communication | Top-k sparsification of updates | MB sent (upload + download) |
| Explainability | Permutation importance per hospital vs overall | Spearman agreement, top-5 overlap |
| Reliability | Per-client audit | accuracy, F1, malignant share per hospital |

Baselines: FedAvg, FedProx, centralised training (ceiling).

## Complexity (per round, d = parameters, n_i = client samples, E = local epochs, K = clients, k = kept fraction)
- Client compute: O(E · n_i · d); server aggregation: O(K · d)
- Upload: O(k · d) (value + index = 8 B each); download: O(d)
- XAI (once at the end): O(F · reps · n · d) for F features
Logged live as GFLOP estimate, MB sent and seconds per round.

## Run
```bash
pip install -r requirements.txt && python smoke_test.py && python app.py   # http://localhost:8000
docker build -t fedtrust . && docker run -p 8000:8000 fedtrust
```
Logs: `logs/fl.jsonl` (one JSON event per line: start, round, done, error). UI buttons export logs and results.

## Deploy on Render
1. `git init && git add . && git commit -m "FedTrust" && git branch -M main`
2. Create an empty GitHub repo, then `git remote add origin <url> && git push -u origin main`
3. Render → New → Web Service → connect repo. It reads `render.yaml` and builds the Dockerfile. Open the URL; `/healthz` is the health check.

## Suggested experiments for the dissertation
Sweep skew (0.05, 0.3, 1, 3), σ (0, 0.5, 1, 2), top-k (1, 0.3, 0.1) and several seeds; report mean ± std. Show the privacy–accuracy and communication–accuracy trade-offs and where Adaptive helps the weakest hospital.

## Limitations (state these in your thesis)
Small tabular dataset; simulated clients; DP ε is a conservative estimate without subsampling amplification or a tight accountant (swap in an RDP accountant); no secure aggregation or attack evaluation yet. Natural extensions: membership-inference attack test, client sampling, a second dataset (e.g. heart disease), SHAP/LIME comparison.

## Added for hackathons
- **Membership-inference attack** (loss-threshold, AUC): shows whether the model leaks who was in the training data. Compare σ=0 with σ>0: DP should push AUC toward 0.50.
- **Client dropout**: slider for the share of hospitals joining each round; aggregation, drift and DP noise handle partial participation.
- **Patient explainer**: pick a test patient; see the prediction and the six features that moved it most (occlusion against the population mean).
- **One-click presets**: Balanced, Strong privacy, Low bandwidth, Hostile data.
- **Report export** (`/api/report.md`) plus JSON results and JSONL logs for the demo and the write-up.

Demo script (3 minutes): run Balanced, then Strong privacy, point at the Attack AUC and ε columns; run Hostile data, point at the weakest hospital; finish with the patient explainer.

## APF-XAI 2.0 additions (what is implemented)
| Area | In this repo |
|---|---|
| FL algorithms | FedAvg, FedProx, Adaptive, **SCAFFOLD**, **FedAdam** (server optimiser), personalised fine-tuning gain |
| Non-IID scenarios | IID, label, quantity, feature and concept shift; heterogeneity metrics (label divergence, size Gini, feature shift) |
| Client behaviour | partial participation, **unreliable** hospitals, utility-based selection, **malicious** hospitals (reversed, 5x updates) |
| Security | median and trimmed-mean aggregation, poisoning detection (recall and false alarms), simulated secure aggregation, DP clipping and noise, membership-inference AUC |
| XAI | permutation importance, cross-hospital consistency, **explanation drift** across rounds, calibration error, uncertainty flag, **counterfactuals**, patient explainer |
| Reporting | federated model audit (`/api/report.md`), experiment history, JSONL logs |

**Not implemented here (state this honestly):** Grad-CAM, SHAP/LIME and Captum (need an image model or extra libraries), homomorphic encryption, client authentication and TLS, asynchronous FL, clustered FL, ResNet-18/PyTorch/Flower/Opacus, React/FastAPI/PostgreSQL/MLflow. The `fl_core.py` interfaces are small, so porting to PyTorch + Flower is the natural next step.
