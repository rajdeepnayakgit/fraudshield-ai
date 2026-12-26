# Validation record — 26 December 2026

## Observed checks
- Training ran on Python 3.12 with NumPy, pandas, Scikit-learn and XGBoost 3.5.0. Model JSON and actual holdout metrics included in `backend/artifacts/`.
- 12 Python system checks passed on SQLite with CPU XGBoost.
- Same 12 system checks passed against a temporary real PostgreSQL database. The temporary server was shut down after testing.
- Independent HTTP smoke test using actual Uvicorn + PostgreSQL passed: health returned PostgreSQL; four synthetic transactions were scored, four persisted and returned in the session ledger, React HTML was served.
- Production frontend build passed (Vite 7.3.8). One JSDOM integration test of the built React bundle passed: mounted, sent simulation request, displayed synthetic alert, opened explanation, filtered, navigated model metrics, cleared session. Its API responses are mocked; real API and DB behavior were tested separately by the system suite.
- npm audit (including dev dependencies) returned 0 known advisories after updating Vite and JSDOM. pip-audit resolved/checked 26 Python dependencies and returned no known vulnerabilities. This is time-limited advisory coverage, not a security guarantee.
- Docker Compose, GitHub workflow and Render blueprint parsed as valid YAML. Source compiled successfully. No app code or UI includes ChatGPT branding.
- Existing Agentic RAG AI and VOICEAI repositories not changed by this project.

## Hosted deployment verification — 26 December 2026
- Public Vercel Hobby + Neon Free PostgreSQL deployment verified at https://fraudshield-ai-taupe.vercel.app/.
- Browser showed Ready / PostgreSQL, 8 stress transactions scored and stored, TreeSHAP explanation displayed, same ledger recovered after refresh; stream added 4 synthetic transactions before pause.
- No payment details, no changes to existing projects. Desktop browser interaction verified; mobile-specific layout remains unverified.

## Remaining limitations
- On Rajdeep’s Windows laptop, the screenshots confirmed successful Docker Compose build/startup, PostgreSQL health, and Uvicorn listening on port 8000. Independent cloud browser UI and mobile visual checks remain outstanding.
- Cloud browser could not reach the original private local preview; the hosted desktop interaction was subsequently verified. Responsive CSS is included; mobile visual layout remains unverified.
- Free hosting is live; no sustained load, quota, or memory benchmark was performed.
- This is a synthetic portfolio prototype, not production banking security, fraud performance, or an independent penetration test.
