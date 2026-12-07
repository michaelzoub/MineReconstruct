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
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.parse
import webbrowser

VIEWER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VIEWER_DIR.parents[1]
DEFAULT_RUNS_DIR = REPO_ROOT / "bench" / "eval_runs" / "prime_full33_v015"


class RolloutViewerHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, runs_dir: Path, **kwargs) -> None:
        self._runs_dir = runs_dir.resolve()
        super().__init__(*args, directory=str(VIEWER_DIR), **kwargs)

    def translate_path(self, path: str) -> str:
        parsed = urllib.parse.urlsplit(path)
        clean = urllib.parse.unquote(parsed.path)
        if clean == "/api/summary":
            return str(self._runs_dir / "summary.json")
        if clean.startswith("/runs/"):
            rel = clean[len("/runs/") :].lstrip("/")
            candidate = (self._runs_dir / rel).resolve()
            # Prevent path traversal outside runs_dir
            try:
                candidate.relative_to(self._runs_dir)
            except ValueError:
                return str(self._runs_dir / "__forbidden__")
            return str(candidate)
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
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open viewer in default browser.")
    args = parser.parse_args()

    runs_dir = args.runs_dir.resolve()
    handler = partial(RolloutViewerHandler, runs_dir=runs_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"[viewer] Serving {runs_dir} at {url} (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[viewer] Shutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
