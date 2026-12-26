"""Vercel ASGI entrypoint; the Docker app remains unchanged."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault("FRAUD_MODEL_DIR",str(ROOT/"backend"/"artifacts"))
os.environ.setdefault("FRAUD_FRONTEND_DIR",str(ROOT/"frontend"/"dist"))
# Serverless filesystem is ephemeral; require persistent Postgres for hosting.
# Keep local developer fallback available outside Vercel.
if os.environ.get("VERCEL")=="1" and not os.environ.get("DATABASE_URL"):
    raise RuntimeError("Configure DATABASE_URL in the host's secret settings before deployment")
from backend.fraudshield.api import app
