FROM node:22-bookworm-slim AS frontend
WORKDIR /build
COPY frontend/package*.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FRAUD_FRONTEND_DIR=/app/frontend/dist FRAUD_SQLITE_PATH=/tmp/fraudshield.sqlite3
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* && useradd --uid 10001 --create-home --shell /usr/sbin/nologin appuser
WORKDIR /app/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/fraudshield ./fraudshield
COPY backend/artifacts ./artifacts
COPY --from=frontend /build/dist /app/frontend/dist
USER 10001
EXPOSE 8000
CMD ["sh","-c","exec python -m uvicorn fraudshield.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --no-proxy-headers"]
