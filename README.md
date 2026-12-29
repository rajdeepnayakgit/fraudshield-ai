# FraudShield AI
### Real-data fraud detection and ML monitoring — Rajdeep Nayak

[**Live demo**](https://fraudshield-ai-taupe.vercel.app/) · FastAPI · Scikit-learn · XGBoost · React · PostgreSQL · Docker

A production-style **portfolio research application** that trains on the historical, anonymized ULB credit card fraud dataset, runs server-side predictions on a bounded held-out data replay, explains scores with TreeSHAP, and monitors data/prediction drift and API performance. The original synthetic simulator remains available as a separately labeled legacy demo. Neither mode moves money, monitors a real bank feed, or makes actual banking decisions.

## Architecture

```mermaid
flowchart LR
  D[ULB historical CSV] --> S[Chronological time-group split]
  S --> T[Train only: feature engineering and weighting]
  T --> L[Logistic regression]
  T --> R[Random forest]
  T --> X[XGBoost]
  L --> V[Validation AP selection and F1 threshold]
  R --> V
  X --> V
  V --> A[Versioned model, metrics, training PSI reference]
  S --> H[Untouched test evaluation and bounded replay]
  A --> API[FastAPI inference and TreeSHAP]
  H --> API
  API --> DB[(PostgreSQL session ledger and telemetry)]
  DB --> M[Feature and prediction PSI; API performance history]
  API --> UI[React 3D risk dashboard]
  M --> UI
  UI -->|validated session-scoped replay| API
```

The offline pipeline selects a model and threshold solely from validation data. The application never trains on incoming replay requests. All inference and explanation computations occur on the server. Browser controls are separate from model decisions; a session token scopes the historical replay and monitoring state without identifying a real customer.

## Dataset and reproduction

- [ULB Machine Learning Group / Worldline: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), historical European cardholder transactions covering two days in September 2013; anonymized PCA components V1–V28, relative elapsed Time, Amount and binary Class label.
- Source mirror: [creditcard.csv](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
- Dataset license: [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Credit the source when reusing the replay subset. Raw CSV is deliberately excluded from the repository. Amount is displayed in source units (currency is not established by the dataset).
- Attribution: Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification*, 2015 IEEE Symposium Series on Computational Intelligence, and the ULB/Worldline collaboration. Dataset [reference and citation information](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

Download the public source yourself and train locally; no production credentials are needed. Python 3.12 and Node 22; pin the versions in `backend/requirements.txt`.

```bash
python -m venv .venv
# Activate .venv according to your OS
python -m pip install -r backend/requirements.txt
mkdir -p backend/data
curl -L --fail -o backend/data/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

Run `python backend/training/train_ulb.py --csv backend/data/creditcard.csv --out backend/artifacts --threads 2` from the repository root. See the measured run details in [the verification report](VALIDATION.md). The dataset has 284,807 rows, 492 frauds (0.1727%), and 284,315 legitimate transactions. Exact timestamp ties stay on one side of each chronological boundary. PCA features originate from the public dataset; this project cannot independently verify whether the original PCA transformation was fitted on a historical training-only partition.

| Partition | Rows | Fraud | Time range (relative seconds) |
| --- | ---: | ---: | --- |
| Train | 170,882 | 360 | 0–120395 |
| Validation | 56,963 | 57 | 120396–145247 |
| Test | 56,962 | 75 | 145248–172792 |

Engineered features include V1–V28, `log1p(Amount)`, and elapsed-time sine/cosine (24h periodicity, not an inferred wall-clock time). Fit preprocessing exclusively on training data. Class weighting handles imbalance; no test-label resampling or threshold tuning. Select by validation average precision (AP, PR-AUC metric); select each candidate's decision threshold by validation F1. The held-out test metrics below are measured on the full, untouched chronological test set. Uncalibrated model scores are not fraud probabilities.

## Measured model comparison

| Candidate | Validation AP | Test AP | Test ROC-AUC | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.756950 | 0.748019 | 0.981451 | 0.960000 | 0.640000 | 0.768000 |
| Random forest | 0.761567 | 0.811332 | 0.956574 | 0.876923 | 0.760000 | 0.814286 |
| **XGBoost (selected)** | **0.764331** | 0.790595 | 0.979341 | 0.901639 | 0.733333 | 0.808824 |

XGBoost wins validation AP, the pre-declared selection metric. Random forest's test AP is higher but choosing it after observing the held-out test would invalidate the test as an independent estimate. Do not present the test-set comparison as proof that XGBoost dominates every metric.

At the XGBoost validation-selected cutoff **0.9828642607**, the held-out confusion matrix is:

| Actual / predicted | Legitimate | Fraud flag |
| --- | ---: | ---: |
| Legitimate | 56,881 TN | 6 FP |
| Fraud | 20 FN | 55 TP |

The selected detector misses 20 of 75 labeled test frauds and incorrectly flags 6 of 56,887 genuine test transactions. The errors matter despite high ROC-AUC. The evaluation screen shows the measured false positives/negatives, confusion and model comparison; transaction-level TreeSHAP contributions are in the model's raw log-odds space and are not causal explanations. No real customer identities or account data are exposed.

## Runtime and safeguards

- The default real-data workspace predicts on a bounded 814-row held-out historical replay (75 labeled frauds intentionally included for demonstration), not a live financial network. It is ordered by source time and fraud-enriched, unlike the full held-out distribution. The legacy synthetic mode is retained separately.
- Data/prediction PSI uses training reference distributions and observed session samples. Small samples are marked insufficient; PSI thresholds are diagnostic heuristics (not accuracy/fraud-rate guarantees). A historical replay can differ from the training distribution, especially if sampling changes; never equate this with current bank model drift.
- Server-observed API request timing, errors, throughput and inference timing are measured; no fabricated metrics. Historical views are scoped to the current anonymous session. The five-minute API window covers replay POST and ledger GET; 403/429 and unrelated routes are excluded from telemetry persistence, while Locust measures all response codes for its workload.
- Existing 3D UI, explainability, pagination, model views, pause controls, database readiness and stale asset recovery remain.
- Strict validation, bounded batch size, same-origin mutations, session token validation, parameterized storage, retained CSP/referrer/frame protections, no customer uploads or secrets in source. The existing in-memory rate limiter is per process, not distributed protection.
- Public portfolio demo, **not** a regulated or hardened production banking system. No authentication/role management, security/compliance certification, live fraud labels, production drift baseline, current-world calibration, or formal penetration test.

## Run locally (Docker / PostgreSQL)

Install Docker Desktop and start it. Copy `.env.example` to `.env`; use a generated demo database password, not a personal password. The Windows helper `start-windows.ps1` performs local configuration; review it before running.

```bash
docker compose up --build
# Open http://localhost:8000
docker compose down
```

PostgreSQL remains private to the Docker network; the app binds to localhost on the host. Do not use `down -v` unless you intend to delete the disposable demo ledger. The Docker image runs a non-root user. Model artifacts are bundled; training is separate.

## Run locally without Docker (SQLite)

```bash
npm ci --prefix frontend
npm run build --prefix frontend
python -m pip install -r backend/requirements.txt
cd backend
python -m uvicorn fraudshield.api:app --host 127.0.0.1 --port 8000
```

For PostgreSQL, set `DATABASE_URL` securely in your local environment. No DB credentials should be committed.

## Regression and load testing

```bash
npm test --prefix frontend
cd backend
python -m unittest discover -s tests -v
# Repeat with TEST_DATABASE_URL set to a disposable PostgreSQL database.
```

For the load test, run a disposable local server with SQLite and install Locust separately (not in production dependencies). The benchmark refuses a non-local host. Actual benchmark settings, response latency, achieved throughput and errors are in [VALIDATION.md](VALIDATION.md). The intentionally constrained free-tier request limit is not capacity for real banking.

## Hosting

The existing Vercel Hobby deployment and Neon Free PostgreSQL database remain in use; no paid service is required. Keep `DATABASE_URL` in the host's secrets only. Vercel and Neon free tiers impose quotas and cold starts; results from a laptop/cloud-local benchmark do not represent hosted capacity. [Vercel Hobby](https://vercel.com/docs/plans/hobby) · [Neon plans](https://neon.com/docs/introduction/plans).

## Legacy synthetic sandbox

The previous 24,000-row generated-data model and its 4,800-row holdout remain available only in clearly labeled legacy simulation mode. Its separate measured XGBoost ROC-AUC 0.860 and AP 0.595 are not real-data results. To reproduce it, run `python -m fraudshield.model` from the backend folder. Switching modes does not mix their metrics or ledgers.

## Actual integrated dashboard screenshots

These are screenshots from the tested local SQLite preview using the newly trained model and actual held-out historical replay. They are not mockups or fabricated sample metrics.

![Real-data replay and score cards](docs/screenshots/replay.jpg)

![Model comparison with validation-selected model](docs/screenshots/model-evaluation.jpg)

![Measured PSI monitoring after 56 historical records](docs/screenshots/monitoring.jpg)

## Résumé project description

- Developed a production-style fraud detection ML application using Python, Scikit-learn, XGBoost, FastAPI, React, PostgreSQL and Docker; trained and benchmarked three classifiers on 284,807 anonymized ULB transactions using chronological validation and an untouched 56,962-row test set.
- Selected XGBoost using validation average precision, achieving held-out PR-AUC 0.7906, ROC-AUC 0.9793, precision 90.16%, recall 73.33% and F1 80.88%; implemented exact TreeSHAP explanations, historical-data replay, feature/prediction PSI and measured API monitoring.
- Added session-scoped data persistence, security controls, automated integration tests and controlled local Locust benchmarking. Historical data replay and research metrics do not constitute validation for live banking decisions.
