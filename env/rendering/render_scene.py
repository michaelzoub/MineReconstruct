#!/usr/bin/env python3
"""Unified MineReconstruct scene renderer supporting Evaluation and Showcase modes.

Renders the EXACT same underlying Minecraft voxel scene without modifying geometry:
  - evaluation: headless schematic-renderer with standardized vanilla textures & neutral lighting.
  - showcase:   live Minecraft 1.20.4 Fabric client with Sodium, Iris, Rethinking Voxels,
                and ModernArch 128x connected to an ephemeral local offline 1.20.4 server.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

RENDERING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(RENDERING_DIR))

from install_showcase import DEFAULT_RUNTIME_DIR, MODRINTH_ARTIFACTS, write_client_configs
from modes import (
    EVALUATION_MODE,
    RENDERING_MODES,
    SHOWCASE_MODE,
    TEST_INTERIOR_COMPARISON_SHOTS,
    TEST_INTERIOR_CUTAWAY_SHOTS,
    CameraShot,
    interpolate_cinematic_path,
)
from test_interior import (
    SceneBounds,
    build_test_interior,
    export_sponge_schem_v2,
    to_rcon_commands,
)

PLAYER_NAME = "ShowcaseCam"
WORLD_ORIGIN = (0, -60, 0)
PLAYER_EYE_HEIGHT = 1.62


def offline_uuid(username: str) -> str:
    """Compute Minecraft offline-mode MD5 v3 UUID."""
    digest = bytearray(hashlib.md5(f"OfflinePlayer:{username}".encode("utf-8")).digest())
    digest[6] = (digest[6] & 0x0F) | 0x30
    digest[8] = (digest[8] & 0x3F) | 0x80
    return str(uuid.UUID(bytes=bytes(digest)))


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class RconClient:
    """Minimal synchronous Source RCON client for Minecraft 1.20.4."""

    SERVERDATA_AUTH = 3
    SERVERDATA_EXECCOMMAND = 2

    def __init__(self, host: str, port: int, password: str, timeout: float = 5.0):
        self.host = host
        self.port = port
        self.password = password
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._req_id = 0

    def __enter__(self) -> RconClient:
        self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self._sock.settimeout(self.timeout)
        req_id, _, _ = self._send(self.SERVERDATA_AUTH, self.password)
        if req_id == -1:
            raise RuntimeError("RCON authentication failed")
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._sock:
            self._sock.close()
            self._sock = None

    def _send(self, pkt_type: int, payload: str) -> tuple[int, int, str]:
        assert self._sock is not None
        self._req_id += 1
        body = payload.encode("utf-8")
        pkt = struct.pack("<ii", self._req_id, pkt_type) + body + b"\x00\x00"
        self._sock.sendall(struct.pack("<i", len(pkt)) + pkt)
        (length,) = struct.unpack("<i", self._recv_exact(4))
        data = self._recv_exact(length)
        req_id, resp_type = struct.unpack("<ii", data[:8])
        return req_id, resp_type, data[8:-2].decode("utf-8", errors="replace")

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        chunks = []
        remaining = n
        while remaining > 0:
            chunk = self._sock.recv(remaining)
            if not chunk:
                raise ConnectionError("RCON connection closed unexpectedly")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def command(self, cmd: str) -> str:
        _, _, text = self._send(self.SERVERDATA_EXECCOMMAND, cmd)
        return text


def render_evaluation_mode(
    blocks: dict[tuple[int, int, int], str],
    bounds: SceneBounds,
    shots: list[CameraShot],
    out_dir: Path,
    overlay_pack: Path | None = None,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    """Render scene using standardized headless Evaluation mode."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="minereconstruct_eval_") as tmp:
        tmp_dir = Path(tmp)
        schem_path = tmp_dir / "scene.schem"
        cutaway_path = tmp_dir / "scene_cutaway.schem"
        export_sponge_schem_v2(blocks, bounds, schem_path)
        export_sponge_schem_v2(blocks, bounds, cutaway_path, max_y_clip=bounds.max_y - 1)

        cfg = {
            "schem_path": str(schem_path),
            "cutaway_schem_path": str(cutaway_path),
            "overlay_pack_path": str(overlay_pack) if overlay_pack else None,
            "out_dir": str(out_dir),
            "width": width or EVALUATION_MODE.width,
            "height": height or EVALUATION_MODE.height,
            "enable_ssao": EVALUATION_MODE.enable_ssao,
            "shots": [
                {
                    "name": s.name,
                    "pos": list(s.pos),
                    "target": list(s.target),
                    "fov": s.fov,
                    "preset": s.preset,
                    "cutaway": s.cutaway,
                    "isoPitch": s.iso_pitch,
                    "isoYaw": s.iso_yaw,
                }
                for s in shots
            ],
        }
        cfg_path = tmp_dir / "eval_cfg.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        t0 = time.perf_counter()
        proc = subprocess.run(
            ["node", str(RENDERING_DIR / "eval_renderer.mjs"), "--config", str(cfg_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if proc.returncode != 0:
            raise RuntimeError(
                f"eval_renderer.mjs failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        parsed = json.loads(proc.stdout)
        parsed["total_wall_ms"] = total_ms
        parsed["mode"] = "evaluation"
        parsed["overlay_pack"] = str(overlay_pack) if overlay_pack else None
        return parsed


def start_local_mc_server(
    java_bin: str,
    server_jar: Path,
    work_dir: Path,
    server_port: int,
    rcon_port: int,
    rcon_password: str,
) -> subprocess.Popen[str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "eula.txt").write_text("eula=true\n", encoding="utf-8")
    ops = [
        {
            "uuid": offline_uuid(PLAYER_NAME),
            "name": PLAYER_NAME,
            "level": 4,
            "bypassesPlayerLimit": False,
        }
    ]
    (work_dir / "ops.json").write_text(json.dumps(ops, indent=2) + "\n", encoding="utf-8")
    props = f"""rcon.port={rcon_port}
level-seed=42
gamemode=spectator
enable-command-block=true
enable-query=false
generator-settings={{"layers":[{{"block":"minecraft:bedrock","height":1}},{{"block":"minecraft:stone","height":2}},{{"block":"minecraft:grass_block","height":1}}],"biome":"minecraft:plains"}}
enforce-secure-profile=false
level-name=world
motd=MineReconstruct Showcase Server
pvp=false
generate-structures=false
difficulty=peaceful
max-players=4
online-mode=false
allow-flight=true
view-distance=8
simulation-distance=6
server-ip=127.0.0.1
server-port={server_port}
op-permission-level=4
spawn-npcs=false
spawn-animals=false
spawn-monsters=false
spawn-protection=0
enable-rcon=true
rcon.password={rcon_password}
level-type=minecraft\\:flat
"""
    (work_dir / "server.properties").write_text(props, encoding="utf-8")
    proc = subprocess.Popen(
        [java_bin, "-Xms512M", "-Xmx1G", "-jar", str(server_jar), "nogui"],
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    # Drain server stdout continuously so heavy RCON imports never deadlock the 64 KB pipe buffer
    server_log_lines: list[str] = []

    def _drain_srv() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            if len(server_log_lines) < 500:
                server_log_lines.append(ln)

    threading.Thread(target=_drain_srv, daemon=True).start()

    # Wait for RCON ready
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if proc.poll() is not None:
            out = "".join(server_log_lines)
            raise RuntimeError(f"Minecraft server exited prematurely:\n{out}")
        try:
            with RconClient("127.0.0.1", rcon_port, rcon_password, timeout=1.0) as rcon:
                rcon.command("list")
                return proc
        except Exception:
            time.sleep(0.4)
    proc.terminate()
    raise TimeoutError("Timed out waiting for local Minecraft 1.20.4 server RCON")


def parse_client_log(log_path: Path) -> dict[str, Any]:
    """Extract mod, resource pack, OpenGL, and Iris shader status from latest.log."""
    if not log_path.exists():
        return {"exists": False}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    def matching(pattern: str, limit: int = 20) -> list[str]:
        rx = re.compile(pattern, re.IGNORECASE)
        return [ln for ln in lines if rx.search(ln)][:limit]

    return {
        "exists": True,
        "line_count": len(lines),
        "fabric_mods": matching(r"(Loading \d+ mods|sodium|iris|fabric-api)"),
        "opengl_info": matching(r"(OpenGL|GL_|Renderer:|Vendor:|Apple M\d|compute shader)"),
        "resource_packs": matching(r"(Reloading ResourceManager|ModernArch|resource.?pack)"),
        "shader_status": matching(
            r"(Iris|shader|rethinking|Loaded shaderpack|Failed to load|ERROR|Unable to compile|not supported)",
            limit=40,
        ),
        "joined_world": any("joined the game" in ln or "Connecting to 127.0.0.1" in ln or "Created: " in ln for ln in lines),
    }


def _find_mc_window_id_macos(
    pid: int, *, include_offscreen: bool = False, size: tuple[int, int] | None = None
) -> int | None:
    """Find macOS CGWindowNumber belonging to the Minecraft JVM process."""
    quartz_option = "kCGWindowListOptionAll" if include_offscreen else "kCGWindowListOptionOnScreenOnly"
    swift_option = "optionAll" if include_offscreen else "optionOnScreenOnly"
    expected_w, expected_h = size or (0, 0)
    script = f"""
import Quartz
wins = Quartz.CGWindowListCopyWindowInfo(Quartz.{quartz_option}, Quartz.kCGNullWindowID)
for w in wins:
    if w.get("kCGWindowOwnerPID") == {pid}:
        b = w.get("kCGWindowBounds", {{}})
        width, height = b.get("Width", 0), b.get("Height", 0)
        if (width >= 400 and height >= 300 and w.get("kCGWindowLayer") == 0
            and (not {expected_w} or (abs(width - {expected_w}) <= 80 and abs(height - {expected_h}) <= 80))):
            print(w.get("kCGWindowNumber"))
            break
"""
    # Try system python or swift/osascript fallback
    for py in ("/usr/bin/python3", sys.executable):
        res = subprocess.run([py, "-c", script], capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip().isdigit():
            return int(res.stdout.strip())
    # Swift one-liner via xcrun/swift works out of the box on macOS
    swift_code = (
        "import CoreGraphics\n"
        f"let pid = Int32({pid})\n"
        f"let list = CGWindowListCopyWindowInfo(.{swift_option}, kCGNullWindowID) as? [[String: Any]] ?? []\n"
        "for w in list {\n"
        "  if let owner = w[kCGWindowOwnerPID as String] as? Int32, owner == pid,\n"
        "     let layer = w[kCGWindowLayer as String] as? Int, layer == 0,\n"
        "     let b = w[kCGWindowBounds as String] as? [String: Any],\n"
        "     let width = b[\"Width\"] as? Double, width >= 400,\n"
        "     let height = b[\"Height\"] as? Double, height >= 300,\n"
        f"     ({expected_w} == 0 || (abs(width - {expected_w}.0) <= 80 && abs(height - {expected_h}.0) <= 80)),\n"
        "     let num = w[kCGWindowNumber as String] as? Int {\n"
        "    print(num); break\n"
        "  }\n"
        "}\n"
    )
    res = subprocess.run(["swift", "-e", swift_code], capture_output=True, text=True)
    if res.returncode == 0 and res.stdout.strip().isdigit():
        return int(res.stdout.strip())
    return None


def _focus_mc_window_macos(pid: int) -> bool:
    """Bring Minecraft window to front once before teleporting."""
    apple = f'''
tell application "System Events"
  set frontmost of (first process whose unix id is {pid}) to true
end tell
'''
    res = subprocess.run(["osascript", "-e", apple], capture_output=True, text=True)
    return res.returncode == 0


def _trigger_mc_f2_screenshot_macos(pid: int) -> bool:
    """Send F2 via osascript without re-triggering window focus warp."""
    apple = '''
tell application "System Events"
  key code 120
end tell
'''
    res = subprocess.run(["osascript", "-e", apple], capture_output=True, text=True)
    return res.returncode == 0


def _trigger_mc_f1_hide_hud_macos(pid: int) -> bool:
    apple = f'''
tell application "System Events"
  set frontmost of (first process whose unix id is {pid}) to true
  delay 0.2
  key code 122
end tell
'''
    res = subprocess.run(["osascript", "-e", apple], capture_output=True, text=True)
    return res.returncode == 0


def render_showcase_mode(
    blocks: dict[tuple[int, int, int], str],
    bounds: SceneBounds,
    shots: list[CameraShot],
    out_dir: Path,
    runtime_dir: Path = DEFAULT_RUNTIME_DIR,
    shader_pack: str | None = None,
    resource_pack: str | None = None,
    enable_shaders: bool = True,
    width: int | None = None,
    height: int | None = None,
    time_of_day: int | None = None,
    settle_seconds: float = 2.0,
    verify_only: bool = False,
    entities: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    capture_window_sequence: bool = False,
    before_client: Callable[[int], None] | None = None,
    prepare_frame: Callable[[RconClient, CameraShot], CameraShot] | None = None,
    overlay_resource_pack: str | None = None,
) -> dict[str, Any]:
    """Launch real Minecraft 1.20.4 Fabric client (Sodium + Iris + shader + resource pack).

    Starts an ephemeral local offline 1.20.4 server, builds the exact same voxel world
    via RCON, launches the Fabric client with --quickPlayMultiplayer, verifies active
    mods/packs in latest.log, and captures screenshots for each camera shot.
    """
    manifest_path = runtime_dir / "install_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Showcase client not installed at {runtime_dir}. Run install_showcase.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    java_bin = manifest["java_bin"]
    game_dir = runtime_dir / manifest["game_dir"]
    assets_dir = runtime_dir / manifest["assets_dir"]
    server_jar = runtime_dir / manifest["server_jar"]

    selected_shader = shader_pack if shader_pack is not None else SHOWCASE_MODE.shader_pack
    selected_rp = resource_pack if resource_pack is not None else SHOWCASE_MODE.resource_pack
    w = width or SHOWCASE_MODE.width
    h = height or SHOWCASE_MODE.height
    tod = time_of_day if time_of_day is not None else SHOWCASE_MODE.time_of_day

    write_client_configs(
        game_dir=game_dir,
        shader_pack=selected_shader or "",
        resource_pack=selected_rp,
        enable_shaders=enable_shaders and bool(selected_shader),
        overlay_resource_pack=overlay_resource_pack,
        width=w,
        height=h,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    screenshots_dir = game_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    log_path = game_dir / "logs" / "latest.log"
    if log_path.exists():
        log_path.unlink()

    server_port = free_port()
    rcon_port = free_port()
    rcon_password = "minereconstruct_showcase"

    t_total0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="minereconstruct_srv_") as srv_tmp:
        t_srv0 = time.perf_counter()
        srv_proc = start_local_mc_server(
            java_bin=java_bin,
            server_jar=server_jar,
            work_dir=Path(srv_tmp),
            server_port=server_port,
            rcon_port=rcon_port,
            rcon_password=rcon_password,
        )
        server_boot_ms = round((time.perf_counter() - t_srv0) * 1000.0, 2)

        client_proc: subprocess.Popen[str] | None = None
        try:
            # Build exact voxel world via RCON
            with RconClient("127.0.0.1", rcon_port, rcon_password, timeout=15.0) as rcon:
                rcon.command("gamerule doDaylightCycle false")
                rcon.command("gamerule doWeatherCycle false")
                rcon.command("weather clear 100000")
                rcon.command(f"time set {tod}")
                rcon.command("gamerule sendCommandFeedback false")
                rcon.command("gamerule logAdminCommands false")
                for cmd in to_rcon_commands(blocks, bounds, origin=WORLD_ORIGIN):
                    rcon.command(cmd)
                if entities:
                    env_dir = str(RENDERING_DIR.parent)
                    if env_dir not in sys.path:
                        sys.path.insert(0, env_dir)
                    from mine_reconstruct.entities import entities_to_rcon_commands

                    for ecmd in entities_to_rcon_commands(entities, origin=WORLD_ORIGIN):
                        rcon.command(ecmd)
                # Set world spawn inside the interior
                ox, oy, oz = WORLD_ORIGIN
                rcon.command(f"setworldspawn {ox + 3} {oy + 2} {oz + 9}")

            if before_client is not None:
                before_client(server_port)

            # Assemble Fabric 1.20.4 client launch command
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
                    str(w),
                    "--height",
                    str(h),
                    "--quickPlayMultiplayer",
                    f"127.0.0.1:{server_port}",
                ]
            )

            t_cli0 = time.perf_counter()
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

            # Wait until ShowcaseCam joins the local server
            joined = False
            join_deadline = time.time() + 75.0
            while time.time() < join_deadline:
                if client_proc.poll() is not None:
                    break
                try:
                    with RconClient("127.0.0.1", rcon_port, rcon_password, timeout=2.0) as rcon:
                        resp = rcon.command("list")
                        if PLAYER_NAME in resp:
                            joined = True
                            break
                except Exception:
                    pass
                time.sleep(0.5)
            client_join_ms = round((time.perf_counter() - t_cli0) * 1000.0, 2)

            captures: list[dict[str, Any]] = []
            capture_method = "none"
            if joined:
                with RconClient("127.0.0.1", rcon_port, rcon_password) as rcon:
                    rcon.command(f"gamemode spectator {PLAYER_NAME}")
                    rcon.command(f"time set {tod}")

                # Allow resource pack, shader compilation, and initial 5s offline-chat toast to clear
                time.sleep(max(14.0 if capture_window_sequence else 6.0, settle_seconds))

                if not verify_only:
                    window_size = (w, h) if capture_window_sequence else None
                    win_id = _find_mc_window_id_macos(client_proc.pid, size=window_size) if manifest["platform"]["os"] == "osx" else None
                    # Focus window ONCE before any tp so GLFW focus-grab never rotates camera yaw afterwards
                    hud_hidden = False
                    if manifest["platform"]["os"] == "osx":
                        _focus_mc_window_macos(client_proc.pid)
                        time.sleep(0.35)
                        hud_hidden = _trigger_mc_f1_hide_hud_macos(client_proc.pid)
                        time.sleep(0.25)

                    if capture_window_sequence and win_id is None:
                        win_id = _find_mc_window_id_macos(client_proc.pid, include_offscreen=True, size=window_size)
                        if win_id is None:
                            raise RuntimeError("Could not find the Minecraft window for video capture")
                    if capture_window_sequence:
                        from PIL import Image

                        raw_frame = out_dir / "window_capture.jpg"
                    for shot in shots:
                        if shot.cutaway:
                            continue
                        with RconClient("127.0.0.1", rcon_port, rcon_password) as rcon:
                            if prepare_frame is not None:
                                shot = prepare_frame(rcon, shot)
                            yaw, pitch = shot.to_mc_yaw_pitch()
                            ox, oy, oz = WORLD_ORIGIN
                            px = ox + shot.pos[0]
                            py = oy + shot.pos[1] - PLAYER_EYE_HEIGHT
                            pz = oz + shot.pos[2]
                            rcon.command(f"tp {PLAYER_NAME} {px:.3f} {py:.3f} {pz:.3f} {yaw:.2f} {pitch:.2f}")
                        if capture_window_sequence:
                            time.sleep(settle_seconds)
                            frame_path = out_dir / f"{shot.name}.jpg"
                            subprocess.run(
                                ["screencapture", "-x", "-o", "-t", "jpg", "-l", str(win_id), str(raw_frame)],
                                check=True,
                            )
                            with Image.open(raw_frame) as image:
                                image.load()
                                raw_frame.unlink()
                                image.save(frame_path, quality=88)
                            captures.append({
                                "name": shot.name,
                                "file": str(frame_path),
                                "captured": frame_path.is_file(),
                                "method": "macos_screencapture_window",
                            })
                            capture_method = "macos_screencapture_window"
                            continue
                        time.sleep(settle_seconds)
                        # Re-focus MC right before final tp so F2 always hits the MC window without yaw drift
                        if manifest["platform"]["os"] == "osx":
                            _focus_mc_window_macos(client_proc.pid)
                            time.sleep(0.2)
                            if win_id is None:
                                win_id = _find_mc_window_id_macos(client_proc.pid)
                        # Re-assert exact pose right before capture to eliminate any micro-drift
                        with RconClient("127.0.0.1", rcon_port, rcon_password) as rcon:
                            rcon.command(f"tp {PLAYER_NAME} {px:.3f} {py:.3f} {pz:.3f} {yaw:.2f} {pitch:.2f}")
                        time.sleep(0.35)

                        t_cap = time.perf_counter()
                        dest_png = out_dir / f"{shot.name}.png"
                        captured = False

                        # Method A: Native Minecraft F2 screenshot (exact framebuffer, no window chrome)
                        before = set(screenshots_dir.glob("*.png"))
                        if manifest["platform"]["os"] == "osx" and _trigger_mc_f2_screenshot_macos(client_proc.pid):
                            wait_dl = time.time() + 6.0
                            newest: Path | None = None
                            while time.time() < wait_dl:
                                after = set(screenshots_dir.glob("*.png")) - before
                                if after:
                                    newest = max(after, key=lambda p: p.stat().st_mtime)
                                    # Wait for Minecraft's async PNG writer to finish (ends with PNG IEND)
                                    sz = newest.stat().st_size
                                    if sz > 1000:
                                        with newest.open("rb") as fh:
                                            fh.seek(max(0, sz - 16))
                                            tail = fh.read(16)
                                        if b"IEND" in tail:
                                            shutil.copy2(newest, dest_png)
                                            captured = True
                                            capture_method = "minecraft_f2"
                                            break
                                time.sleep(0.15)

                        # Method B: macOS screencapture by window ID
                        if not captured and win_id is not None:
                            sc = subprocess.run(
                                ["screencapture", "-l", str(win_id), "-o", "-x", str(dest_png)],
                                capture_output=True,
                                text=True,
                            )
                            if sc.returncode == 0 and dest_png.exists() and dest_png.stat().st_size > 1000:
                                captured = True
                                capture_method = "macos_screencapture_window"

                        captures.append(
                            {
                                "name": shot.name,
                                "file": str(dest_png) if captured else None,
                                "captured": captured,
                                "bytes": dest_png.stat().st_size if captured else 0,
                                "capture_ms": round((time.perf_counter() - t_cap) * 1000.0, 2),
                                "method": capture_method if captured else "failed",
                                "hud_hidden": hud_hidden,
                                "mc_pose": {"x": px, "y": py, "z": pz, "yaw": yaw, "pitch": pitch},
                            }
                        )

            # Give log flusher a moment before graceful shutdown
            time.sleep(0.8)
            log_summary = parse_client_log(log_path)
            return {
                "mode": "showcase",
                "joined_server": joined,
                "server_boot_ms": server_boot_ms,
                "client_join_ms": client_join_ms,
                "total_wall_ms": round((time.perf_counter() - t_total0) * 1000.0, 2),
                "config": {
                    "shader_pack": selected_shader,
                    "enable_shaders": enable_shaders,
                    "resource_pack": selected_rp,
                    "resolution": [w, h],
                    "time_of_day": tod,
                },
                "captures": captures,
                "log_summary": log_summary,
                "log_path": str(log_path),
            }
        finally:
            if client_proc is not None and client_proc.poll() is None:
                client_proc.terminate()
                try:
                    client_proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    client_proc.kill()
            if srv_proc.poll() is None:
                try:
                    with RconClient("127.0.0.1", rcon_port, rcon_password, timeout=2.0) as rcon:
                        rcon.command("stop")
                except Exception:
                    srv_proc.terminate()
                try:
                    srv_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    srv_proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Render MineReconstruct scenes in Evaluation or Showcase mode")
    parser.add_argument("--mode", choices=["evaluation", "showcase", "both"], default="both")
    parser.add_argument("--out-dir", type=Path, default=RENDERING_DIR / "samples")
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--shader-pack", type=str, default=None)
    parser.add_argument("--disable-shaders", action="store_true")
    parser.add_argument("--overlay-pack", type=Path, default=None, help="Optional resource pack overlay for evaluation renderer probe")
    parser.add_argument("--cinematic", action="store_true", help="Render interpolated cinematic camera path in showcase mode")
    parser.add_argument("--verify-only", action="store_true", help="Launch showcase client and verify logs without taking screenshots")
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--settle-seconds", type=float, default=1.5)
    args = parser.parse_args()

    blocks, bounds = build_test_interior()
    results: dict[str, Any] = {"scene_blocks": len(blocks)}

    if args.mode in ("evaluation", "both"):
        eval_shots = TEST_INTERIOR_COMPARISON_SHOTS + TEST_INTERIOR_CUTAWAY_SHOTS
        results["evaluation"] = render_evaluation_mode(
            blocks=blocks,
            bounds=bounds,
            shots=eval_shots,
            out_dir=args.out_dir / "evaluation",
            overlay_pack=args.overlay_pack,
            width=args.width,
            height=args.height,
        )

    if args.mode in ("showcase", "both"):
        showcase_shots = (
            interpolate_cinematic_path(TEST_INTERIOR_COMPARISON_SHOTS, steps_per_segment=4)
            if args.cinematic
            else TEST_INTERIOR_COMPARISON_SHOTS
        )
        results["showcase"] = render_showcase_mode(
            blocks=blocks,
            bounds=bounds,
            shots=showcase_shots,
            out_dir=args.out_dir / ("showcase_cinematic" if args.cinematic else "showcase"),
            runtime_dir=args.runtime_dir,
            shader_pack=args.shader_pack,
            enable_shaders=not args.disable_shaders,
            width=args.width,
            height=args.height,
            settle_seconds=args.settle_seconds,
            verify_only=args.verify_only,
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
