# FraudShield AI — Real-data verification report

**Experiment and local integration:** 29 December 2026. These are measured results from the actual ULB/TensorFlow file and integrated implementation. This is a portfolio research demo, not a regulated financial service.

## Data and model

- 284,807 rows, 284,315 legitimate, 492 historical fraud labels, no missing values; SHA-256 of the downloaded CSV: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`.
- Exact duplicate rows remain in the same timestamp group. Chronological train/validation/test split: 170,882 / 56,963 / 56,962; fraud counts 360 / 57 / 75 respectively. Observed exact engineered feature-vector intersections between partitions = zero.
- Train-only preprocessing and instance/class weights; no label-derived features. Hyperparameters fixed for this documented comparison. Select model by validation AP; thresholds maximize validation F1. No post-hoc test selection. Original PCA training methodology is unknown.
- 814 chronological held-out replay observations (740 evenly spaced rows plus 74 additional fraud examples, 75 positives total). The sample is fraud-enriched and not representative of test or production prevalence. Full holdout is used for metrics; the replay sample is for interactive inference and monitoring only.
- Training wall times in this cloud-local environment with 2 CPU threads: Logistic Regression **1.36 s**, Random Forest **23.78 s**, XGBoost **2.80 s**; not a hardware-independent benchmark.

| Candidate | validation AP | test AP | test ROC-AUC | precision | recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.756950 | 0.748019 | 0.981451 | 0.960000 | 0.640000 | 0.768000 |
| Random forest | 0.761567 | 0.811332 | 0.956574 | 0.876923 | 0.760000 | 0.814286 |
| XGBoost | 0.764331 | 0.790595 | 0.979341 | 0.901639 | 0.733333 | 0.808824 |

Selected XGBoost cutoff = 0.982864260673523. Full holdout: TP 55, FP 6, TN 56,881, FN 20. The higher Random Forest test AP is openly reported; it is not used to change the historically selected winner. Full recorded metrics, selected parameters, curves, detailed held-out error examples, artifact provenance and training PSI references are in `backend/artifacts/real_metrics.json`. Source attribution and data license are in `backend/artifacts/real_DATA_LICENSE.md`.

## Source and runtime checks

The final integrated build passed **12 frontend checks and 37 local backend checks**. Backend tests cover strict chronology, winner/threshold choice, model artifact consistency, TreeSHAP additivity, actual replay prediction and label separation, session isolation, concurrent cursor locking, expiry, rollback, feature/prediction PSI, performance data, old synthetic endpoints and stale-entry recovery. The React tests cover default real-mode operations, errors and SHAP, accurate metrics including nonzero false positive rates, measured monitoring, mode separation, retry, pause/exhaustion, and the original synthetic controls.

Observed through the actual **local browser** (SQLite preview):
- Replayed 56 real held-out historical records, including 4 known fraud labels, with 3 flagged by the deployed XGBoost model. Exact real predictions were returned, not a fabricated score stream.
- Rendered model comparison table, PR/ROC curves and full-test confusion matrix; found and corrected formatting that could round the 0.0105% false positive rate to 0.0%. Logistic Regression's near-1 validation cutoff now retains precision.
- Suspicious-only view and per-record TreeSHAP output showed actual class, model score, elapsed source time, the four top raw log-odds contributions, base value and remaining feature contribution.
- After 56 replay observations, prediction PSI 0.224 (watch), maximum feature PSI 12.434 (alert), and a completed 50-record history window rendered. This is an observed enriched historical sample versus training distribution, not current production drift.
- Local API telemetry at that snapshot: 14 measured requests, 0 errors, p50 24.3 ms, p95 90.0 ms; 56 inference observations, p50 1.43 ms and p95 7.85 ms. These are **one illustrative session's actual readings**, not global latency claims.
- Refresh and switch to legacy and back preserved separate state; reset cleared the local real replay. Legacy metrics remain explicitly synthetic. No horizontal overflow observed on desktop (1348×926); device-specific mobile screen was not independently exercised.
- Screenshots in `docs/screenshots/` show the actual local preview, not a fabricated illustration.

## Controlled local Locust benchmark

Tool: Locust **2.43.0**; loopback FastAPI/Uvicorn single worker, disposable SQLite DB, one BLAS/OpenMP thread, replay batch size 2; weighted mix replay POST : ledger GET : monitoring GET = 4 : 2 : 1. A fresh server and DB were used for each profile. No load was sent to Vercel or Neon. End-to-end HTTP latency includes the local transport. Client metrics differ from handler-only API telemetry. Results based on **final Locust summary**, not incomplete periodic CSV samples.

| Profile | Users | Requested runtime | Requests | HTTP failures | Achieved req/s | p50 | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline, 3–5s wait | 3 | 40s | 29 | 0 | 0.78 | 26 ms | 86 ms | 120 ms |
| Deliberate throttling, 0.8–1.2s wait | 8 | 25s | 188 | 130 HTTP 429 | 7.85 | 15 ms | 190 ms | 450 ms |

The second profile intentionally exceeds the existing 60-request/minute per-peer guard. All 130 failures were HTTP 429; 58 requests succeeded and no other response failures were observed (readiness probes share the limiter's budget). The 7.85 req/s figure includes rejected responses and must not be advertised as sustainable successful throughput. Baseline is small, not a statistically strong capacity study. Full measured per-route summary: [benchmarks/results.json](benchmarks/results.json).

To reproduce, install Locust in a separate environment, ensure a **disposable local** instance with the trained artifacts is running, then run from the project root:

```bash
pip install locust==2.43.0
BENCH_WAIT_MIN=3 BENCH_WAIT_MAX=5 locust -f benchmarks/locustfile.py --headless --host http://127.0.0.1:8000 -u 3 -r 3 -t 40s --csv benchmarks/raw/baseline
# Restart local API with a fresh disposable SQLite DB before the stress run
BENCH_WAIT_MIN=0.8 BENCH_WAIT_MAX=1.2 locust -f benchmarks/locustfile.py --headless --host http://127.0.0.1:8000 -u 8 -r 8 -t 25s --csv benchmarks/raw/rate_limit
```

The stress run is expected to return a nonzero Locust failure exit status due to planned rate-limit rejections unless an explicit exit-code override is used. The benchmark refuses non-loopback hosts.

## Deployment and remaining limitations

GitHub Actions runs the frontend build and tests, then the integration suite with both SQLite and disposable PostgreSQL. The existing Vercel project builds from this repository and connects to Neon using its existing secret configuration. Check the [CI workflow](https://github.com/rajdeepnayakgit/fraudshield-ai/actions) and [existing public site](https://fraudshield-ai-taupe.vercel.app/) for the current release. No production load test or real bank feed is authorized.

Not validated: current-world model performance, customer identity or payment processing, model probability calibration, data or concept drift in an actual financial operation, full operational SLA, distributed rate limiting, authentication/authorization or formal security audit. Real deployment requires those and a substantially larger, contemporary representative dataset.
