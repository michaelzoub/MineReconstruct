"""Experiment 2 runner: starts an isolated local Minecraft 1.20.4 server, ops the bot, and runs Mineflayer tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

EXP01_DIR = Path(__file__).resolve().parent.parent / "01_minecraft"
sys.path.insert(0, str(EXP01_DIR))
from run_experiment import RconClient, prepare_instance_dir, start_server, stop_server

EXP_DIR = Path(__file__).resolve().parent
TEMPLATE_WORLD = EXP01_DIR / "server" / "template_world"


def main() -> None:
    if not TEMPLATE_WORLD.exists():
        raise FileNotFoundError(f"Run Experiment 1 first to generate {TEMPLATE_WORLD}")

    inst_dir = EXP_DIR / "work_server"
    proc = None
    try:
        prepare_instance_dir(
            inst_dir,
            server_port=25578,
            rcon_port=25588,
            world_template=TEMPLATE_WORLD,
        )
        # Pre-seed ops.json with offline-mode UUID so ReconstructBot has OP level 4 on join
        import hashlib, json, uuid
        offline_uuid = str(uuid.UUID(bytes=hashlib.md5(b"OfflinePlayer:ReconstructBot").digest(), version=3))
        (inst_dir / "ops.json").write_text(
            json.dumps(
                [
                    {
                        "uuid": offline_uuid,
                        "name": "ReconstructBot",
                        "level": 4,
                        "bypassesPlayerLimit": False,
                    }
                ],
                indent=2,
            )
            + "\n"
        )
        proc, boot_s = start_server(inst_dir)
        print(f"Minecraft server ready in {boot_s}s", file=sys.stderr)

        env = dict(**__import__("os").environ)
        env["MC_PORT"] = "25578"
        env["RCON_PORT"] = "25588"
        env["OUT_FILE"] = str(EXP_DIR / "results.json")

        node_proc = subprocess.Popen(
            ["node", str(EXP_DIR / "run_experiment.mjs")],
            cwd=EXP_DIR,
            env=env,
        )

        rc = node_proc.wait(timeout=60)
        if rc != 0:
            sys.exit(rc)
    finally:
        if proc is not None:
            stop_server(proc)
        if inst_dir.exists():
            shutil.rmtree(inst_dir)


if __name__ == "__main__":
    main()
