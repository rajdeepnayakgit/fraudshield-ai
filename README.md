# FraudShield AI
### Real-time financial fraud detection system — Rajdeep Nayak

**[Try the live FraudShield AI demo](https://fraudshield-ai-taupe.vercel.app/)** · Vercel Hobby + Neon Free PostgreSQL

A **synthetic-data-only** machine learning portfolio project: simulated financial transactions go through a trained XGBoost classifier, receive a risk score and TreeSHAP explanations, and appear in a responsive React risk-operations dashboard. This is a demonstration, not a payment processor or production banking fraud service.

## Architecture

```text
Synthetic generator → FastAPI validation → trained XGBoost classifier
                            │                      │
                            │              TreeSHAP log-odds drivers
                            ▼                      ▼
                     PostgreSQL session ledger ← score / alert
                            │
                 React dashboard + model evaluation
```

Python 3.12 · Scikit-learn · XGBoost (CPU) · FastAPI · PostgreSQL · React · Docker

## Features

- Start/pause live simulation (one transaction every three seconds), batch of eight, typical/mixed/high-risk stress scenarios.
- Server-side model predictions, risk labels, suspicious transaction alerts and transaction-level TreeSHAP explanations.
- Session-scoped ledger and dashboard with risk trends, transaction filters and honest holdout metrics. Ledger pagination exposes every retained row (up to 500), and the Suspicious alerts view always shows only model-flagged transactions. Frontend is designed responsively for mobile.
- PostgreSQL-backed persistence with a SQLite local-preview fallback. Readiness probes verify database access, and a retry control reconnects after temporary outages without restarting the stream. Session ledger capped at 500 transactions; database capped at 10,000 synthetic rows with 24-hour read expiry.
- Strict synthetic-only API, no credit card numbers, customer records, actual payment or financial decisions.

## Run locally — full stack

Install Docker Desktop and start it. On Windows, open PowerShell in the extracted folder and run `powershell -ExecutionPolicy RemoteSigned -File .\start-windows.ps1` (review the script first; it creates a local random demo password and starts Docker Compose), or use the manual steps below:

1. Copy `.env.example` to `.env` and replace its placeholder with a randomly generated hex password (not a real banking password). On Windows PowerShell use `Copy-Item .env.example .env`. Generate a new password using `python -c "import secrets; print(secrets.token_hex(24))"`.
2. Run `docker compose up --build`.
3. Open http://localhost:8000. The connection panel should say PostgreSQL. Click **Batch 8** or **Start stream**, select a transaction's **Explain** button, and open **Model evaluation**.
4. To stop, run `docker compose down`. Do not use `-v` unless you intend to delete the synthetic PostgreSQL volume.

Postgres is not exposed to the host; the app is bound to localhost for local use. The app image runs a non-root user. Compose starts PostgreSQL and waits for health.

## Run without Docker (development / SQLite preview)

From the root, install Python 3.12 and Node 22. Create a virtual environment, activate it, and run:
```bash
cd frontend
npm ci
npm run build
cd ../backend
python -m pip install -r requirements.txt
python -m uvicorn fraudshield.api:app --host 127.0.0.1 --port 8000
```
Open http://localhost:8000. This mode uses SQLite by default, clearly labeled in the dashboard; set a valid `DATABASE_URL` for PostgreSQL instead.

## Genuine ML training and evaluation

Run from `backend`:
```bash
python -m fraudshield.model
python -m unittest discover -s tests -v
```

The generator creates 24,000 deterministic synthetic samples with nine features. The fraud label is a stochastic function of noisy features and interactions; no label or target-derived field is provided to either classifier. A stratified split assigns 14,400 training, 4,800 validation, and 4,800 holdout examples. Thresholds are chosen using validation F1 only. Holdout metrics are computed separately. Logistic regression is a Scikit-learn baseline, XGBoost is the serving model. The repository includes the generated CPU-compatible XGBoost JSON model and measured metrics; the same seed reproduces the experiment.

| Holdout metric | XGBoost | Logistic regression |
| --- | ---: | ---: |
| ROC-AUC | 0.860 | 0.862 |
| Average precision (PR-AUC) | 0.595 | 0.587 |
| Precision | 57.3% | 58.5% |
| Recall | 60.5% | 59.3% |
| F1 | 0.588 | 0.589 |
| Accuracy | 90.9% | 91.1% |
| Brier score | 0.0629 | 0.0632 |

XGBoost's chosen validation threshold is 0.26. On the 4,800-sample holdout it produced 311 true positives, 232 false positives, 203 false negatives, 4,054 true negatives; 514 transactions were labeled fraud (10.7%). The baseline slightly beats XGBoost on ROC-AUC/F1; XGBoost wins average precision and recall. These are **synthetic holdout** results, not real bank fraud performance, calibrated risk probabilities, or promises of generalization. High-risk stress samples are for UI demonstration and do not enter training or reported metrics.

TreeSHAP is generated with XGBoost's `pred_contribs=True`. The detailed view includes all nine input features, including merchant risk. Scores retain full model precision and the UI shows a less-than-cutoff indicator for unflagged values that round to the threshold. The four largest absolute contributions are displayed in raw log-odds units; they explain the model, not causal fraud.

## Security scope

- Same-origin synthetic-only endpoints; reject cross-origin mutation, incorrect content type, large or unknown request fields and invalid session IDs. Limit requests and simulation batch size.
- No payment integration, actual card/account storage, external data uploads or email notifications. Unpredictable 128-bit browser session tokens in sessionStorage; all ledger reads/writes are scoped to the presented token. This is not user authentication or authorization suitable for a bank.
- Parameterized database queries; in-memory peer rate limiting; expiration and bounded storage. Rate limiting is per app process, not a distributed WAF; concurrent writes can temporarily exceed storage limits until next cleanup.
- Browser CSP, frame denial, content-type and referrer protections; React text escaping; secrets environment-only. TLS is provided by the eventual host.
- No private information in source or demo. Limitations: no authoritative financial validation, adversarial evasion model, drift monitoring, authentication, hardened cloud WAF, regulatory controls or formal penetration test. Treat this as a portfolio prototype.

## Free hosting — live public demo

The public demo is deployed at [FraudShield AI](https://fraudshield-ai-taupe.vercel.app/) on Vercel Hobby with a dedicated Neon Free PostgreSQL database. The same trained model and React/FastAPI code are used. Live tests confirmed synthetic Batch 8, transaction stream start/pause, suspicious alerts, TreeSHAP explanation, and the same session ledger after refresh. No payment details were added.

The optional serverless configuration is in `main.py`, `requirements.txt`, `.python-version` and `vercel.json`. Set the dedicated database's TLS-enabled `DATABASE_URL` only in your deployment's sensitive environment settings; do not commit it. The Docker Compose setup remains the full local alternative. Vercel Hobby and Neon Free have resource quotas, cold starts, and no production banking guarantee. In-memory rate limiting is per function instance, not a distributed WAF. Render was tried but required card verification; it was not deployed there.

Official references: [Vercel Hobby](https://vercel.com/docs/plans/hobby), [FastAPI deployment](https://vercel.com/docs/frameworks/backend/fastapi), [Neon plans](https://neon.com/docs/introduction/plans).

## Tests and portfolio notes

Run the same integration suite against a disposable PostgreSQL database by setting `TEST_DATABASE_URL`. The CI workflow builds React and tests SQLite and Postgres. The suite checks model holdout measurement, exact TreeSHAP additivity, real API prediction, persistence, session isolation/reset, validation, rate limiting, rejection of cross-origin/oversized/invalid requests, security headers and static frontend assets. See `VALIDATION.md` for observed local results and what remains unverified.

**Suggested résumé description (only after personally reviewing the demo):** Developed a synthetic-data fraud-detection portfolio prototype using FastAPI, React, XGBoost, Scikit-learn, PostgreSQL and Docker; implemented streaming risk scoring, TreeSHAP explanations and holdout model evaluation on 4,800 synthetic transactions (ROC-AUC 0.860, PR-AUC 0.595).

### Spatial dashboard

The risk operations interface uses lightweight CSS 3D perspective and layered shield artwork, raised summary panels, a responsive layout, and reduced-motion preferences. Data charts, ledger tables and all controls remain flat for readability; the decorative scene does not represent actual transaction or security status. No added dependencies or external requests.

The automatic synthetic stream pauses immediately when navigating to Model evaluation, from either navigation entry point. An already-started request may finish; the dashboard never schedules additional hidden transactions there. Return to Overview and explicitly start the stream to resume.
