"""Controlled local/staging benchmark; never send load to the public deployment."""
import os
import re
import uuid
from urllib.parse import urlsplit
from locust import HttpUser, task, between

class ReplayUser(HttpUser):
    wait_time = between(float(os.getenv("BENCH_WAIT_MIN","3")), float(os.getenv("BENCH_WAIT_MAX","5")))

    def on_start(self):
        host = urlsplit(str(self.environment.host or self.host or ""))
        if host.scheme not in ("http", "https") or host.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise RuntimeError("Use a disposable LOCAL instance only; public-site load testing is disabled")
        self.token = uuid.uuid4().hex
        self.headers = {"X-Demo-Session": self.token}
        self.calls = 0

    @task(4)
    def replay(self):
        with self.client.post("/api/real/replay", json={"count": 2}, headers=self.headers,
                              name="POST /api/real/replay (2 rows)", catch_response=True) as response:
            if response.status_code == 200:
                try:
                    rows=response.json()
                    if not isinstance(rows,list) or any("score" not in row for row in rows):
                        response.failure("Unexpected replay response")
                except ValueError: response.failure("Invalid JSON")

    @task(2)
    def ledger(self):
        self.client.get("/api/real/transactions", headers=self.headers, name="GET /api/real/transactions")

    @task(1)
    def monitoring(self):
        self.client.get("/api/real/monitoring", headers=self.headers, name="GET /api/real/monitoring")

    def on_stop(self):
        # Do not add teardown to measured request statistics. The local disposable
        # database is removed after completion instead of introducing API traffic.
        pass
