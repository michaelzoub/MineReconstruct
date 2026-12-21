#!/usr/bin/env python3
"""Lightweight local HTTP server for the MineReconstruct visual rollout viewer.

Serves `bench/viewer/index.html` at `/` and exposes benchmark artifacts (renders,
schematics, trajectories, rewards, and `summary.json`) under `/runs/`.

Usage:
    python3 bench/viewer/serve.py
    python3 bench/viewer/serve.py --runs-dir bench/eval_runs/prime_5interiors --port 8765
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.parse
import webbrowser

VIEWER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIEWER_DIR.parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "bench" / "eval_runs" / "prime_full33_v015"


class RolloutViewerHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, runs_dirs: list[Path], **kwargs) -> None:
        self._runs_dirs = runs_dirs
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def _merged_summary(self) -> dict:
        summaries = [
            json.loads(path.read_text(encoding="utf-8"))
            for directory in reversed(self._runs_dirs)
            if (path := directory / "summary.json").is_file()
        ]
        if not summaries:
            raise FileNotFoundError("Benchmark summary is missing")

        tasks = {}
        runs = {}
        for summary in summaries:
            tasks.update({task["task_id"]: task for task in summary["tasks"]})
            runs.update({
                (run["model_id"], run["task"]["task_id"]): run
                for run in summary["runs"]
            })

        return {
            **summaries[0],
            "tasks": list(tasks.values()),
            "models": sorted({model for model, _ in runs}),
            "runs": list(runs.values()),
        }

    def _active_runs(self) -> list[dict]:
        runs = []
        for directory in self._runs_dirs:
            for path in (directory / ".active").glob("*.json"):
                try:
                    run = json.loads(path.read_text(encoding="utf-8"))
                    pid = run.pop("pid")
                    if not isinstance(pid, int) or pid <= 0:
                        continue
                    os.kill(pid, 0)
                except (OSError, ValueError, KeyError):
                    continue
                runs.append(run)
        return sorted(runs, key=lambda run: (run["model_id"], run["started_at"]))

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/progress":
            try:
                summary = self._merged_summary()
            except FileNotFoundError:
                summary = {"runs": [], "tasks": []}
            except json.JSONDecodeError:
                self.send_error(503, "Benchmark summary is being updated")
                return
            results = {}
            for run in summary["runs"]:
                counts = results.setdefault(run["model_id"], {"completed": 0, "failed": 0})
                outcome = "failed" if run["rollout"].get("rollout_error") else "completed"
                counts[outcome] += 1
            data = {
                "active": self._active_runs(),
                "results": results,
                "scene_count": len(summary["tasks"]),
            }
        elif path == "/api/summary" and len(self._runs_dirs) > 1:
            try:
                data = self._merged_summary()
            except FileNotFoundError:
                self.send_error(404, "Benchmark summary is missing")
                return
        else:
            super().do_GET()
            return

        payload = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def translate_path(self, path: str) -> str:
        clean = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
        default_dir = self._runs_dirs[0]
        if clean == "/api/summary":
            return str(default_dir / "summary.json")
        if clean.startswith("/runs/"):
            rel = Path(clean[len("/runs/"):].lstrip("/"))
            run_dir = Path(*rel.parts[:2])
            for directory in self._runs_dirs:
                candidate = (directory / rel).resolve()
                if not candidate.is_relative_to(directory):
                    break
                if len(self._runs_dirs) == 1 or (directory / run_dir / "evaluation_report.json").is_file():
                    return str(candidate)
            return str(default_dir / "__missing__")
        if clean == "/explore" or clean.startswith("/run/"):
            return str(VIEWER_DIR / "index.html")
        return super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt: str, *args) -> None:  # noqa: A002
        # Concise request logging
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the MineReconstruct visual rollout viewer.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--additional-runs-dir", type=Path, action="append", default=[])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open viewer in default browser.")
    args = parser.parse_args()

    directories = [args.runs_dir, *args.additional_runs_dir]
    runs_dirs = [path.resolve() for path in directories]
    handler = partial(RolloutViewerHandler, runs_dirs=runs_dirs)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[viewer] Serving {', '.join(path.name for path in runs_dirs)} at {url} (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[viewer] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
