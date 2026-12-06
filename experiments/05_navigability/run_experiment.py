"""Experiment 5 runner: launches local Minecraft 1.20.4 server and runs Pathfinder + BFS navigability tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

EXP01_DIR = Path(__file__).resolve().parent.parent / "01_minecraft"
sys.path.insert(0, str(EXP01_DIR))
from run_experiment import prepare_instance_dir, start_server, stop_server

EXP_DIR = Path(__file__).resolve().parent
TEMPLATE_WORLD = EXP01_DIR / "server" / "template_world"


def main() -> None:
    inst_dir = EXP_DIR / "work_server"
    proc = None
    try:
        prepare_instance_dir(
            inst_dir,
            server_port=25580,
            rcon_port=25590,
            world_template=TEMPLATE_WORLD,
        )
        proc, boot_s = start_server(inst_dir)
        print(f"Minecraft server ready in {boot_s}s", file=sys.stderr)

        env = dict(**__import__("os").environ)
        env["MC_PORT"] = "25580"
        env["RCON_PORT"] = "25590"
        env["OUT_FILE"] = str(EXP_DIR / "results.json")

        res = subprocess.run(
            ["node", str(EXP_DIR / "run_experiment.mjs")],
            cwd=EXP_DIR,
            env=env,
            check=False,
        )
        if res.returncode != 0:
            sys.exit(res.returncode)
    finally:
        if proc is not None:
            stop_server(proc)
        if inst_dir.exists():
            shutil.rmtree(inst_dir)


if __name__ == "__main__":
    main()
