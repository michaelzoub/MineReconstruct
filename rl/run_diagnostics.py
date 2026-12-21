"""Run the four-by-four pilot diagnostics through a capped Prime inference gateway."""

from __future__ import annotations

from decimal import Decimal
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import subprocess
import threading
import tomllib
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "env/outputs/qwen35-pilot"
UPSTREAM = "https://api.pinference.ai/api/v1"
PILOT_PLAN = ROOT / "rl/pilot.toml"
with PILOT_PLAN.open("rb") as file:
    PILOT_CONFIG = tomllib.load(file, parse_float=Decimal)
BUDGET_USD = PILOT_CONFIG["budget_usd"]
BUDGET_MICRO_USD = int(BUDGET_USD * 1_000_000)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def ledger() -> sqlite3.Connection:
    return sqlite3.connect(OUTPUT / "budget.sqlite3", timeout=30, isolation_level=None)


def reserve(model, amount):
    with ledger() as db:
        db.execute("BEGIN IMMEDIATE")
        spent = db.execute("SELECT COALESCE(SUM(reserved), 0) FROM requests").fetchone()[0]
        if spent + amount > BUDGET_MICRO_USD:
            db.rollback()
            raise ValueError(f"The request could exceed the ${BUDGET_USD:.2f} pilot cap.")
        ident = db.execute(
            "INSERT INTO requests (model, reserved) VALUES (?, ?)", (model, amount)
        ).lastrowid
        db.commit()
    print(f"Reserved ${(spent + amount) / 1e6:.6f} cumulative including in-flight calls", flush=True)
    return ident


def record(ident, status, usage):
    with ledger() as db:
        db.execute("UPDATE requests SET status=?, usage=? WHERE id=?", (status, json.dumps(usage), ident))


def freshness_checked_limits(prime_key):
    req = urllib.request.Request(f"{UPSTREAM}/models", headers={"Authorization": f"Bearer {prime_key}"})
    with urllib.request.build_opener(NoRedirect).open(req, timeout=30) as response:
        catalog = {row["id"]: row for row in json.load(response)["data"]}

    # Each rate below is in micro-USD per token. A run is blocked if the catalog
    # exceeds these approved ceilings or advertises an unaccounted billing field.
    models = {
        "qwen/qwen3.5-9b": (262144, 24576, 40960, 0.085, 0.125),
        "google/gemma-4-31b-it": (262144, 2048, 16384, 0.20, 0.335),
    }
    for model, (context, max_output, endpoint_output, input_rate, output_rate) in models.items():
        row = catalog[model]
        specs, pricing = row["specs"], row["pricing"]
        bounds = {
            "input_usd_per_mtok": input_rate, "output_usd_per_mtok": output_rate,
            "cache_read_usd_per_mtok": input_rate, "cache_write_usd_per_mtok": input_rate,
        }
        if (
            row["serving"] != "hosted"
            or specs["context_window"] > context
            or not max_output <= specs["max_output_tokens"] <= endpoint_output
            or "image" not in specs["modalities"]["input"]
            or any(pricing.get(field) is None for field in ("input_usd_per_mtok", "output_usd_per_mtok"))
            or any(rate is not None and (key not in bounds or not 0 <= rate <= bounds[key])
                   for key, rate in pricing.items())
        ):
            raise RuntimeError(f"Current pricing or limits changed for {model}; paid requests are disabled")
    return models


def serve_diagnostics(prime_key, gateway_key, models):
    class Gateway(BaseHTTPRequestHandler):
        def reply(self, code, message):
            payload = json.dumps({"error": {"message": message}}).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if self.path != "/v1/chat/completions" or not hmac.compare_digest(
                self.headers.get("Authorization", ""), f"Bearer {gateway_key}"
            ):
                self.reply(403, "Unauthorized pilot request")
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model = body["model"].lower()
                context, max_output, endpoint_output, input_rate, output_rate = models[model]
                requested = body.get("max_tokens", body.get("max_completion_tokens", max_output))
                if type(requested) is not int or not 0 < requested <= max_output:
                    raise ValueError("Request exceeds the configured completion cap")
                if body.get("n", 1) != 1 or body.get("service_tier") is not None:
                    raise ValueError("Only standard-rate single-completion requests are allowed")
                body["model"] = model
                body.pop("max_completion_tokens", None)
                body["max_tokens"] = requested
                if body.get("stream"):
                    body["stream_options"] = {"include_usage": True}
                # Reserve the entire model context at the uncached input rate,
                # plus the model endpoint's absolute output limit at full rate.
                # Even a timed-out or automatically retried request keeps its reservation.
                amount = math.ceil(context * input_rate + endpoint_output * output_rate)
                ident = reserve(model, amount)
            except (KeyError, TypeError, ValueError) as exc:
                self.reply(400, str(exc))
                return

            req = urllib.request.Request(
                f"{UPSTREAM}/chat/completions", data=json.dumps(body).encode(),
                headers={"Authorization": f"Bearer {prime_key}", "Content-Type": "application/json"},
            )
            usage = None
            status = "transport_error"
            started = False
            try:
                with urllib.request.build_opener(NoRedirect).open(req, timeout=360) as response:
                    status = str(response.status)
                    self.send_response(response.status)
                    self.send_header("Content-Type", response.headers["Content-Type"])
                    self.end_headers()
                    started = True
                    if body.get("stream"):
                        for line in response:
                            if line.startswith(b"data: {"):
                                usage = json.loads(line[6:]).get("usage") or usage
                            self.wfile.write(line)
                            self.wfile.flush()
                    else:
                        payload = response.read()
                        usage = json.loads(payload).get("usage")
                        self.wfile.write(payload)
            except urllib.error.HTTPError as exc:
                status = str(exc.code)
                if not started:
                    self.reply(exc.code, "Prime rejected the request; see the diagnostic ledger")
            except (OSError, ValueError):
                if not started:
                    self.reply(502, "Prime request interrupted; the reservation was retained")
            finally:
                record(ident, status, usage)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", 18959), Gateway)


def main():
    config = PILOT_PLAN.parent / PILOT_CONFIG["diagnostic_config"]
    plan = tomllib.loads(config.read_text())
    if plan["env"]["taskset"]["split"] != "train":
        raise RuntimeError("Pilot diagnostics require the training split")
    key = os.environ.get("PRIME_API_KEY")
    if not key:
        key = json.loads((Path.home() / ".prime/config.json").read_text())["api_key"]
    models = freshness_checked_limits(key)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ledger() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY, model TEXT, reserved INTEGER,
            status TEXT, usage TEXT, created TEXT DEFAULT current_timestamp
        )""")
        if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]:
            raise RuntimeError("A paid pilot already used this ledger. Inspect it before any further run.")
    gateway_key = secrets.token_urlsafe(32)
    with serve_diagnostics(key, gateway_key, models) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            return subprocess.run(
                [str(ROOT / "env/.venv/bin/vf-run"), "@", str(config)],
                cwd=ROOT / "env",
                env={**os.environ, "MINERECONSTRUCT_PILOT_GATEWAY_KEY": gateway_key, "UV_OFFLINE": "1"},
                check=False,
            ).returncode
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    raise SystemExit(main())
