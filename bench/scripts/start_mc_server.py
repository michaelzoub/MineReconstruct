#!/usr/bin/env python3
"""Start a live Minecraft 1.20.4 server with a reconstructed scene loaded and open Minecraft.

Defaults to `bench/runs/mid_century_easy_living_room`, or pass `--run <scene_dir_name>`
(or `MC_RUN=<scene_dir_name>`) to inspect any reconstructed run under `bench/runs/`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]
RUNS_DIR = REPO_ROOT / "bench" / "runs"
RENDERING_DIR = REPO_ROOT / "env" / "rendering"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(RENDERING_DIR))

from import_schem_to_world import parse_sponge_schem_v2  # noqa: E402
from install_showcase import DEFAULT_RUNTIME_DIR, write_client_configs  # noqa: E402
from modes import CameraShot, SHOWCASE_MODE  # noqa: E402
from render_scene import PLAYER_EYE_HEIGHT, RconClient, offline_uuid  # noqa: E402
from test_interior import SceneBounds, to_rcon_commands  # noqa: E402

SERVER_JAR_CANDIDATES = (
    REPO_ROOT / "experiments" / "01_minecraft" / "server" / "server.jar",
    DEFAULT_RUNTIME_DIR / "server" / "server.jar",
)
JAVA17_BIN = (
    "/opt/homebrew/opt/openjdk@17/bin/java"
    if Path("/opt/homebrew/opt/openjdk@17/bin/java").exists()
    else "java"
)
SERVER_PORT = int(os.environ.get("MC_SERVER_PORT", "25565"))
RCON_PORT = int(os.environ.get("MC_RCON_PORT", "25575"))
RCON_PASSWORD = os.environ.get("MC_RCON_PASSWORD", "minereconstruct")
PLAYER_NAME = os.environ.get("MC_PLAYER_NAME", "Explorer")
WORLD_ORIGIN = (0, -60, 0)

DEFAULT_SPAWNS: dict[str, tuple[tuple[int, int, int], CameraShot]] = {
    "mid_century_easy_living_room": (
        (5, 1, 13),
        CameraShot(name="spawn", pos=(4.4, 2.62, 13.4), target=(9.2, 2.55, 2.2), fov=72.0),
    ),
    "art_deco_easy_lounge": (
        (7, 1, 13),
        CameraShot(name="spawn", pos=(7.2, 2.85, 13.8), target=(7.2, 2.75, 1.0), fov=72.0),
    ),
    "hard_open_plan_interior": (
        (13, 7, 26),
        CameraShot(name="spawn", pos=(13.5, 8.4, 26.2), target=(15.5, 8.2, 8.0), fov=70.0),
    ),
}


def resolve_server_jar() -> Path:
    for candidate in SERVER_JAR_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Minecraft 1.20.4 server.jar not found. Run `python3 env/rendering/install_showcase.py` first."
    )


def launch_mc_client(
    server_port: int,
    player_name: str,
    width: int,
    height: int,
    enable_shaders: bool,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
) -> subprocess.Popen[str]:
    manifest_path = runtime_dir / "install_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Minecraft showcase client not installed at {runtime_dir}. "
            "Run `python3 env/rendering/install_showcase.py` first (or pass --no-client)."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    java_bin = manifest["java_bin"]
    game_dir = runtime_dir / manifest["game_dir"]
    assets_dir = runtime_dir / manifest["assets_dir"]

    write_client_configs(
        game_dir=game_dir,
        shader_pack=SHOWCASE_MODE.shader_pack or "",
        resource_pack=SHOWCASE_MODE.resource_pack,
        enable_shaders=enable_shaders and bool(SHOWCASE_MODE.shader_pack),
        width=width,
        height=height,
    )

    cp_sep = ";" if os.name == "nt" else ":"
    classpath = cp_sep.join(str(runtime_dir / p) for p in manifest["classpath"])
    jvm_args = [
        java_bin,
        "-Xms1G",
        "-Xmx4G",
        "-XX:+UnlockDiagnosticVMOptions",
        "-XX:-UseBASE64Intrinsics",
        "-DFabricMcEmu= net.minecraft.client.main.Main ",
    ]
    if manifest["platform"]["os"] == "osx":
        jvm_args.append("-XstartOnFirstThread")
    jvm_args.extend(
        [
            "-cp",
            classpath,
            manifest["main_class"],
            "--username",
            player_name,
            "--version",
            manifest["minecraft_version"],
            "--gameDir",
            str(game_dir),
            "--assetsDir",
            str(assets_dir),
            "--assetIndex",
            manifest["asset_index"],
            "--uuid",
            offline_uuid(player_name),
            "--accessToken",
            "0",
            "--userType",
            "legacy",
            "--versionType",
            "MineReconstruct",
            "--width",
            str(width),
            "--height",
            str(height),
            "--quickPlayMultiplayer",
            f"127.0.0.1:{server_port}",
        ]
    )

    print(
        f"[mc-client] Launching Minecraft {manifest['minecraft_version']} Fabric client "
        f"(joining 127.0.0.1:{server_port} as {player_name})...",
        flush=True,
    )
    client_proc = subprocess.Popen(
        jvm_args,
        cwd=str(game_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def _drain_client() -> None:
        assert client_proc.stdout is not None
        for _ in client_proc.stdout:
            pass

    threading.Thread(target=_drain_client, daemon=True).start()
    return client_proc


def parse_args() -> argparse.Namespace:
    open_client_default = os.environ.get("MC_OPEN_CLIENT", "1").lower() not in ("0", "false", "no")
    shaders_default = os.environ.get("MC_SHADERS", "1").lower() not in ("0", "false", "no")

    parser = argparse.ArgumentParser(
        description="Start local Minecraft 1.20.4 server with a bench/runs/<run> reconstruction and open Minecraft."
    )
    parser.add_argument(
        "--run",
        default=os.environ.get("MC_RUN", "mid_century_easy_living_room"),
        help="Run directory name under bench/runs/ (default: mid_century_easy_living_room).",
    )
    parser.add_argument(
        "--no-client",
        dest="open_client",
        action="store_false",
        default=open_client_default,
        help="Only start the server without launching the Minecraft client.",
    )
    parser.add_argument(
        "--no-shaders",
        dest="enable_shaders",
        action="store_false",
        default=shaders_default,
        help="Launch the Minecraft client without Iris shaders enabled.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=int(os.environ.get("MC_WIDTH", "1280")),
        help="Minecraft client window width (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=int(os.environ.get("MC_HEIGHT", "720")),
        help="Minecraft client window height (default: 720).",
    )
    parser.add_argument(
        "--player",
        default=PLAYER_NAME,
        help=f"Offline player username (default: {PLAYER_NAME}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run)
    if not run_dir.is_absolute():
        if (REPO_ROOT / args.run).exists():
            run_dir = (REPO_ROOT / args.run).resolve()
        else:
            run_dir = RUNS_DIR / args.run
    schem_path = run_dir / "reconstruction.schem"
    if not schem_path.exists():
        raise FileNotFoundError(f"Missing schematic at {schem_path}")

    server_jar = resolve_server_jar()
    srv_dir = run_dir / "mc_server"
    srv_dir.mkdir(parents=True, exist_ok=True)
    (srv_dir / "eula.txt").write_text("eula=true\n", encoding="utf-8")

    ops = [
        {
            "uuid": offline_uuid(args.player),
            "name": args.player,
            "level": 4,
            "bypassesPlayerLimit": False,
        }
    ]
    (srv_dir / "ops.json").write_text(json.dumps(ops, indent=2) + "\n", encoding="utf-8")

    props = f"""rcon.port={RCON_PORT}
level-seed=42
gamemode=creative
force-gamemode=true
enable-command-block=true
enable-query=false
generator-settings={{"layers":[{{"block":"minecraft:bedrock","height":1}},{{"block":"minecraft:stone","height":2}},{{"block":"minecraft:grass_block","height":1}}],"biome":"minecraft:plains"}}
enforce-secure-profile=false
level-name=world
motd=MineReconstruct - {run_dir.name}
pvp=false
generate-structures=false
difficulty=peaceful
max-players=8
online-mode=false
allow-flight=true
view-distance=10
simulation-distance=8
server-ip=0.0.0.0
server-port={SERVER_PORT}
op-permission-level=4
spawn-npcs=false
spawn-animals=false
spawn-monsters=false
spawn-protection=0
enable-rcon=true
rcon.password={RCON_PASSWORD}
level-type=minecraft\\:flat
"""
    (srv_dir / "server.properties").write_text(props, encoding="utf-8")

    print(
        f"[mc-server] Starting Minecraft 1.20.4 server on port {SERVER_PORT} for {run_dir.name}...",
        flush=True,
    )
    proc = subprocess.Popen(
        [JAVA17_BIN, "-Xms512M", "-Xmx2G", "-jar", str(server_jar), "nogui"],
        cwd=str(srv_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    def _stream_out() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            sys.stdout.write(ln)
            sys.stdout.flush()

    threading.Thread(target=_stream_out, daemon=True).start()

    client_proc: subprocess.Popen[str] | None = None
    stopping = threading.Event()

    def stop_all() -> None:
        if stopping.is_set():
            return
        stopping.set()
        if client_proc is not None and client_proc.poll() is None:
            print("[mc-client] Closing Minecraft client...", flush=True)
            client_proc.terminate()
            try:
                client_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                client_proc.kill()
        if proc.poll() is None:
            print("[mc-server] Stopping Minecraft server...", flush=True)
            try:
                with RconClient("127.0.0.1", RCON_PORT, RCON_PASSWORD, timeout=2.0) as rcon:
                    rcon.command("stop")
                proc.wait(timeout=15)
            except Exception:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def _handle_sig(signum: int, _frame: object) -> None:
        print(f"[mc-server] Received signal {signum}; shutting down...", flush=True)
        stop_all()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    try:
        deadline = time.time() + 60.0
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Minecraft server exited prematurely (rc={proc.returncode})")
            try:
                with RconClient("127.0.0.1", RCON_PORT, RCON_PASSWORD, timeout=1.5) as rcon:
                    rcon.command("list")
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise TimeoutError("Timed out waiting for Minecraft server RCON")

        w, h, l, blocks = parse_sponge_schem_v2(schem_path)
        bounds = SceneBounds(min_x=0, max_x=w - 1, min_y=0, max_y=h - 1, min_z=0, max_z=l - 1)
        cmds = to_rcon_commands(blocks, bounds, origin=WORLD_ORIGIN)

        ox, oy, oz = WORLD_ORIGIN
        default_spawn = (w // 2, 1, max(1, l - 2))
        default_shot = CameraShot(
            name="spawn",
            pos=(w / 2.0, 2.62, max(1.5, l - 2.0)),
            target=(w / 2.0, 2.4, 2.0),
            fov=72.0,
        )
        spawn_xyz, spawn_shot = DEFAULT_SPAWNS.get(run_dir.name, (default_spawn, default_shot))

        with RconClient("127.0.0.1", RCON_PORT, RCON_PASSWORD, timeout=15.0) as rcon:
            rcon.command("gamerule doDaylightCycle false")
            rcon.command("gamerule doWeatherCycle false")
            rcon.command("gamerule sendCommandFeedback false")
            rcon.command("weather clear 100000")
            rcon.command("time set 2400")
            rcon.command("forceload add 0 0 2 2")
            for cmd in cmds:
                rcon.command(cmd)
            entities_json = run_dir / "entities.json"
            if entities_json.exists():
                env_dir = str(REPO_ROOT / "env")
                if env_dir not in sys.path:
                    sys.path.insert(0, env_dir)
                from mine_reconstruct.entities import entities_to_rcon_commands

                ent_list = json.loads(entities_json.read_text(encoding="utf-8"))
                for ecmd in entities_to_rcon_commands(ent_list, origin=WORLD_ORIGIN):
                    rcon.command(ecmd)
                print(f"[mc-server] Summoned {len(ent_list)} decorative entities from entities.json", flush=True)
            rcon.command(
                f"setworldspawn {ox + spawn_xyz[0]} {oy + spawn_xyz[1]} {oz + spawn_xyz[2]}"
            )
            rcon.command("gamerule spawnRadius 0")

        print(
            f"[mc-server] READY! Loaded {len(blocks)} blocks from {schem_path} "
            f"at origin {WORLD_ORIGIN}. Connect to localhost:{SERVER_PORT} (MC 1.20.4, Creative).",
            flush=True,
        )

        if args.open_client:
            client_proc = launch_mc_client(
                server_port=SERVER_PORT,
                player_name=args.player,
                width=args.width,
                height=args.height,
                enable_shaders=args.enable_shaders,
            )

            def _position_on_join() -> None:
                join_deadline = time.time() + 75.0
                yaw, pitch = spawn_shot.to_mc_yaw_pitch()
                px = ox + spawn_shot.pos[0]
                py = oy + spawn_shot.pos[1] - PLAYER_EYE_HEIGHT
                pz = oz + spawn_shot.pos[2]
                while time.time() < join_deadline and not stopping.is_set():
                    if client_proc is None or client_proc.poll() is not None or proc.poll() is not None:
                        return
                    try:
                        with RconClient("127.0.0.1", RCON_PORT, RCON_PASSWORD, timeout=2.0) as rcon:
                            if args.player in rcon.command("list"):
                                rcon.command(
                                    f"tp {args.player} {px:.2f} {py:.2f} {pz:.2f} {yaw:.2f} {pitch:.2f}"
                                )
                                return
                    except Exception:
                        pass
                    time.sleep(0.5)

            threading.Thread(target=_position_on_join, daemon=True).start()
            client_proc.wait()
            print("[mc-client] Minecraft closed; stopping local server...", flush=True)
        else:
            proc.wait()
    finally:
        stop_all()


if __name__ == "__main__":
    main()
