#!/usr/bin/env python3
"""Record a 6-second Minecraft 1.20.4 Showcase timelapse of a Minecraft character
building out the top-rated MineReconstruct build while the camera slowly pans overhead.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SHOWCASE_DIR = Path(__file__).resolve().parent
RENDERING_DIR = REPO_ROOT / "env" / "rendering"
SCRIPTS_DIR = REPO_ROOT / "bench" / "scripts"
ENV_DIR = REPO_ROOT / "env"

sys.path.insert(0, str(RENDERING_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(ENV_DIR))

from import_schem_to_world import parse_sponge_schem_v2  # noqa: E402
from install_showcase import DEFAULT_RUNTIME_DIR, write_client_configs  # noqa: E402
from modes import CameraShot, SHOWCASE_MODE  # noqa: E402
from render_scene import (  # noqa: E402
    PLAYER_EYE_HEIGHT,
    PLAYER_NAME,
    WORLD_ORIGIN,
    RconClient,
    _find_mc_window_id_macos,
    _focus_mc_window_macos,
    _trigger_mc_f1_hide_hud_macos,
    free_port,
    offline_uuid,
    start_local_mc_server,
)
from mine_reconstruct.entities import entities_to_rcon_commands  # noqa: E402

BUILDER_NAME = "Builder"
FPS = 30
DURATION_S = 6.0
TOTAL_FRAMES = int(FPS * DURATION_S)  # 180 frames
BUILD_FRAMES = 155  # ~5.17s building, ~0.83s admiring finished room
WIDTH = 1280
HEIGHT = 720


def order_blocks_naturally(
    blocks: dict[tuple[int, int, int], str], width: int, height: int, length: int
) -> list[tuple[tuple[int, int, int], str]]:
    """Order blocks in a natural architectural construction sequence (omitting solid top roof y=height-1)."""
    max_y = height - 1
    floor: list[tuple[tuple[int, int, int], str]] = []
    walls: list[tuple[tuple[int, int, int], str]] = []
    furniture: list[tuple[tuple[int, int, int], str]] = []
    beams: list[tuple[tuple[int, int, int], str]] = []

    for (x, y, z), mat in blocks.items():
        if y >= max_y:
            # Omit top solid roof slab so overhead camera sees clearly into the interior
            continue
        if y == 0:
            floor.append(((x, y, z), mat))
        elif y >= 6:
            beams.append(((x, y, z), mat))
        else:
            is_perimeter = x <= 1 or x >= width - 2 or z <= 1 or z >= length - 2
            if is_perimeter:
                walls.append(((x, y, z), mat))
            else:
                furniture.append(((x, y, z), mat))

    # Floor: sweep back-to-front in a snake pattern
    floor.sort(key=lambda item: (item[0][2], item[0][0] if item[0][2] % 2 == 0 else -item[0][0]))
    # Walls: rise layer by layer around the perimeter
    cx, cz = width / 2.0, length / 2.0
    walls.sort(key=lambda item: (item[0][1], math.atan2(item[0][2] - cz, item[0][0] - cx)))
    # Furniture: build bottom-up, grouped spatially
    furniture.sort(key=lambda item: (item[0][1], item[0][0] // 3, item[0][2]))
    # Ceiling beams & upper walls: sweep across
    beams.sort(key=lambda item: (item[0][1], item[0][2], item[0][0]))

    return floor + walls + furniture + beams


def base_item_id(block_state: str) -> str:
    """Extract base Minecraft item ID from a block state string."""
    base = block_state.split("[")[0]
    if base.startswith("minecraft:"):
        return base
    return f"minecraft:{base}"


def camera_pose_for_frame(
    frame_idx: int, total_frames: int, width: int, length: int
) -> CameraShot:
    """Slow, gentle overhead pan above the room looking down at the center."""
    t = frame_idx / max(1, total_frames - 1)
    # Smooth cosine ease-in-out
    t_smooth = 0.5 - 0.5 * math.cos(math.pi * t)

    cx = width * 0.5
    cz = length * 0.5
    target = (cx, 2.2, cz)

    # Gentle 38-degree arc on the south-east / south-west overhead side
    start_angle = math.radians(52.0)
    end_angle = math.radians(90.0)
    angle = start_angle + (end_angle - start_angle) * t_smooth

    radius = 18.5
    cam_x = cx + radius * math.cos(angle)
    cam_z = cz + radius * math.sin(angle)
    cam_y = 17.8 - 1.2 * t_smooth  # very subtle descent as build completes

    return CameraShot(name=f"frame_{frame_idx:04d}", pos=(cam_x, cam_y, cam_z), target=target, fov=68.0)


def main() -> None:
    schem_path = SHOWCASE_DIR / "scene" / "reconstruction.schem"
    entities_path = SHOWCASE_DIR / "scene" / "entities.json"
    frames_dir = SHOWCASE_DIR / "frames"
    out_mp4 = SHOWCASE_DIR / "bauhaus_timelapse_6s.mp4"

    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    w, h, l, blocks = parse_sponge_schem_v2(schem_path)
    ordered = order_blocks_naturally(blocks, w, h, l)
    entities = json.loads(entities_path.read_text(encoding="utf-8")) if entities_path.exists() else []
    print(f"[timelapse] Loaded {len(ordered)} blocks ({w}x{h}x{l}, roof cutaway) + {len(entities)} entities", flush=True)

    manifest_path = DEFAULT_RUNTIME_DIR / "install_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    java_bin = manifest["java_bin"]
    game_dir = DEFAULT_RUNTIME_DIR / manifest["game_dir"]
    assets_dir = DEFAULT_RUNTIME_DIR / manifest["assets_dir"]
    server_jar = DEFAULT_RUNTIME_DIR / manifest["server_jar"]

    write_client_configs(
        game_dir=game_dir,
        shader_pack=SHOWCASE_MODE.shader_pack or "",
        resource_pack=SHOWCASE_MODE.resource_pack,
        enable_shaders=bool(SHOWCASE_MODE.shader_pack),
        width=WIDTH,
        height=HEIGHT,
    )

    server_port = free_port()
    rcon_port = free_port()
    rcon_password = secrets.token_hex(16)
    ox, oy, oz = WORLD_ORIGIN

    server_proc = None
    client_proc = None
    bot_proc = None

    with tempfile.TemporaryDirectory(prefix="mc_timelapse_srv_") as srv_tmp:
        try:
            print(f"[timelapse] Starting ephemeral MC 1.20.4 server on port {server_port}...", flush=True)
            server_proc = start_local_mc_server(
                java_bin=java_bin,
                server_jar=server_jar,
                work_dir=Path(srv_tmp),
                server_port=server_port,
                rcon_port=rcon_port,
                rcon_password=rcon_password,
            )

            with RconClient("127.0.0.1", rcon_port, rcon_password) as rcon:
                rcon.command("gamerule doDaylightCycle false")
                rcon.command("gamerule doWeatherCycle false")
                rcon.command("gamerule doMobSpawning false")
                rcon.command("gamerule sendCommandFeedback false")
                rcon.command("weather clear")
                rcon.command("time set 4500")  # bright crisp late-morning sunlight
                rcon.command(f"setworldspawn {ox + w // 2} {oy + 2} {oz + l // 2}")
                # Clear build area
                rcon.command(f"fill {ox - 2} {oy} {oz - 2} {ox + w + 2} {oy + h + 2} {oz + l + 2} minecraft:air")

            # Launch Mineflayer Builder bot
            print("[timelapse] Launching Mineflayer Builder character...", flush=True)
            bot_proc = subprocess.Popen(
                ["node", str(SHOWCASE_DIR / "builder_bot.mjs"), str(server_port), BUILDER_NAME],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            bot_ready = threading.Event()

            def _read_bot() -> None:
                assert bot_proc is not None and bot_proc.stdout is not None
                for ln in bot_proc.stdout:
                    if "READY" in ln:
                        bot_ready.set()

            threading.Thread(target=_read_bot, daemon=True).start()
            if not bot_ready.wait(timeout=30.0):
                raise TimeoutError("Timed out waiting for Mineflayer Builder bot to join")
            print("[timelapse] Builder character joined!", flush=True)

            with RconClient("127.0.0.1", rcon_port, rcon_password) as rcon:
                rcon.command(f"gamemode creative {BUILDER_NAME}")
                rcon.command(f"tp {BUILDER_NAME} {ox + 2.0:.2f} {oy + 2.0:.2f} {oz + 2.0:.2f}")

            # Launch Fabric Showcase client
            cp_sep = ";" if os.name == "nt" else ":"
            classpath = cp_sep.join(str(DEFAULT_RUNTIME_DIR / p) for p in manifest["classpath"])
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
                    PLAYER_NAME,
                    "--version",
                    manifest["minecraft_version"],
                    "--gameDir",
                    str(game_dir),
                    "--assetsDir",
                    str(assets_dir),
                    "--assetIndex",
                    manifest["asset_index"],
                    "--uuid",
                    offline_uuid(PLAYER_NAME),
                    "--accessToken",
                    "0",
                    "--userType",
                    "legacy",
                    "--versionType",
                    "MineReconstruct",
                    "--width",
                    str(WIDTH),
                    "--height",
                    str(HEIGHT),
                    "--quickPlayMultiplayer",
                    f"127.0.0.1:{server_port}",
                ]
            )
            print("[timelapse] Launching Minecraft 1.20.4 Fabric Showcase client...", flush=True)
            client_proc = subprocess.Popen(
                jvm_args,
                cwd=str(game_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

            def _drain_cli() -> None:
                assert client_proc is not None and client_proc.stdout is not None
                for _ in client_proc.stdout:
                    pass

            threading.Thread(target=_drain_cli, daemon=True).start()

            joined = False
            deadline = time.time() + 75.0
            while time.time() < deadline:
                if client_proc.poll() is not None:
                    raise RuntimeError("Minecraft client exited prematurely")
                try:
                    with RconClient("127.0.0.1", rcon_port, rcon_password, timeout=2.0) as rcon:
                        if PLAYER_NAME in rcon.command("list"):
                            joined = True
                            break
                except Exception:
                    pass
                time.sleep(0.5)
            if not joined:
                raise TimeoutError("Timed out waiting for ShowcaseCam to join")

            with RconClient("127.0.0.1", rcon_port, rcon_password) as rcon:
                rcon.command(f"gamemode spectator {PLAYER_NAME}")
                shot0 = camera_pose_for_frame(0, TOTAL_FRAMES, w, l)
                yaw0, pitch0 = shot0.to_mc_yaw_pitch()
                rcon.command(
                    f"tp {PLAYER_NAME} {ox + shot0.pos[0]:.3f} {oy + shot0.pos[1] - PLAYER_EYE_HEIGHT:.3f} {oz + shot0.pos[2]:.3f} {yaw0:.2f} {pitch0:.2f}"
                )

            print("[timelapse] Waiting 8s for shaders, chunks, and toast to settle...", flush=True)
            time.sleep(8.0)

            win_id = _find_mc_window_id_macos(client_proc.pid)
            if not win_id:
                raise RuntimeError("Could not find Minecraft macOS window ID")
            _focus_mc_window_macos(client_proc.pid)
            time.sleep(0.35)
            _trigger_mc_f1_hide_hud_macos(client_proc.pid)
            time.sleep(0.4)

            print(f"[timelapse] Recording {TOTAL_FRAMES} frames (window_id={win_id})...", flush=True)
            placed_idx = 0
            total_blocks = len(ordered)
            entities_placed = False
            cur_bx, cur_by, cur_bz = ox + 2.0, oy + 2.0, oz + 2.0

            with RconClient("127.0.0.1", rcon_port, rcon_password, timeout=5.0) as rcon:
                for frame_idx in range(TOTAL_FRAMES):
                    # 1. Place next batch of blocks
                    if frame_idx < BUILD_FRAMES:
                        target_idx = int(round(((frame_idx + 1) / BUILD_FRAMES) * total_blocks))
                        batch = ordered[placed_idx:target_idx]
                        placed_idx = target_idx
                        if batch:
                            for (bx, by, bz), mat in batch:
                                rcon.command(f"setblock {ox + bx} {oy + by} {oz + bz} {mat} replace")
                            # Position Builder smoothly near the last block placed
                            (lx, ly, lz), lmat = batch[-1]
                            tx = ox + lx + 1.6
                            ty = oy + ly + 1.4
                            tz = oz + lz + 1.6
                            # Smooth exponential lerp for natural flying/building motion
                            alpha = 0.35
                            cur_bx += (tx - cur_bx) * alpha
                            cur_by += (ty - cur_by) * alpha
                            cur_bz += (tz - cur_bz) * alpha

                            # Compute yaw/pitch from builder to block
                            dx = (ox + lx + 0.5) - cur_bx
                            dy = (oy + ly + 0.5) - (cur_by + 1.62)
                            dz = (oz + lz + 0.5) - cur_bz
                            horiz = max(1e-4, math.hypot(dx, dz))
                            byaw = math.degrees(math.atan2(-dx, dz))
                            bpitch = math.degrees(math.atan2(-dy, horiz))

                            rcon.command(f"tp {BUILDER_NAME} {cur_bx:.2f} {cur_by:.2f} {cur_bz:.2f} {byaw:.1f} {bpitch:.1f}")
                            rcon.command(f"item replace entity {BUILDER_NAME} weapon.mainhand with {base_item_id(lmat)}")
                            if bot_proc.stdin:
                                bot_proc.stdin.write(
                                    json.dumps({"cmd": "look_and_swing", "x": ox + lx + 0.5, "y": oy + ly + 0.5, "z": oz + lz + 0.5}) + "\n"
                                )
                                bot_proc.stdin.flush()
                    elif not entities_placed:
                        for ecmd in entities_to_rcon_commands(entities, origin=WORLD_ORIGIN):
                            rcon.command(ecmd)
                        entities_placed = True
                        # Move builder gracefully to admire the finished room
                        rcon.command(f"tp {BUILDER_NAME} {ox + w - 2.0:.2f} {oy + 5.0:.2f} {oz + l - 2.0:.2f} 135 25")

                    # 2. Advance camera along slow overhead pan
                    shot = camera_pose_for_frame(frame_idx, TOTAL_FRAMES, w, l)
                    yaw, pitch = shot.to_mc_yaw_pitch()
                    px = ox + shot.pos[0]
                    py = oy + shot.pos[1] - PLAYER_EYE_HEIGHT
                    pz = oz + shot.pos[2]
                    rcon.command(f"tp {PLAYER_NAME} {px:.3f} {py:.3f} {pz:.3f} {yaw:.2f} {pitch:.2f}")

                    # 3. Brief settle for shader/chunk update & capture frame
                    time.sleep(0.10)
                    frame_path = frames_dir / f"frame_{frame_idx:04d}.png"
                    subprocess.run(
                        ["screencapture", "-x", "-o", "-l", str(win_id), str(frame_path)],
                        check=True,
                    )
                    if (frame_idx + 1) % 30 == 0 or frame_idx == 0:
                        print(f"[timelapse] Captured frame {frame_idx + 1}/{TOTAL_FRAMES} ({placed_idx}/{total_blocks} blocks)", flush=True)

            print("[timelapse] Encoding 6-second MP4 with ffmpeg...", flush=True)
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-framerate",
                    str(FPS),
                    "-i",
                    str(frames_dir / "frame_%04d.png"),
                    "-vf",
                    "crop=iw:ih-56:0:56,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "16",
                    "-movflags",
                    "+faststart",
                    str(out_mp4),
                ],
                check=True,
                capture_output=True,
            )
            print(f"[timelapse] Done! Saved to {out_mp4}", flush=True)
        finally:
            if bot_proc and bot_proc.poll() is None:
                bot_proc.terminate()
            if client_proc and client_proc.poll() is None:
                client_proc.terminate()
                try:
                    client_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    client_proc.kill()
            if server_proc and server_proc.poll() is None:
                try:
                    with RconClient("127.0.0.1", rcon_port, rcon_password, timeout=2.0) as rcon:
                        rcon.command("stop")
                    server_proc.wait(timeout=10)
                except Exception:
                    server_proc.terminate()


if __name__ == "__main__":
    main()
