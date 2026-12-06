"""Import a Sponge .schem v2 file into a local creative-mode Minecraft world save.

Reuses the local Vanilla Minecraft 1.20.4 server from env/experiments/01_minecraft/
to write native Anvil region (.mca) chunks with 100% exact block states, then
configures Creative mode, daylight/weather, world spawn, and a one-shot vanilla
spawn datapack so opening the world in Minecraft 26.3 places the player directly
inside the reconstructed interior looking at the focal view.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import pathlib
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SERVER_JAR = REPO_ROOT / "experiments" / "01_minecraft" / "server" / "server.jar"
JAVA17_BIN = (
    "/opt/homebrew/opt/openjdk@17/bin/java"
    if pathlib.Path("/opt/homebrew/opt/openjdk@17/bin/java").exists()
    else "java"
)
MC_SAVES_DIR = pathlib.Path.home() / "Library" / "Application Support" / "minecraft" / "saves"


# ── Pure-Python Big-Endian NBT Reader & Writer ──

def read_nbt(data: bytes) -> tuple[str, Any]:
    pos = [0]

    def r(fmt: str):
        sz = struct.calcsize(fmt)
        val = struct.unpack_from(fmt, data, pos[0])
        pos[0] += sz
        return val[0] if len(val) == 1 else val

    def r_str() -> str:
        n = r(">H")
        s = data[pos[0] : pos[0] + n].decode("utf-8")
        pos[0] += n
        return s

    def r_pay(t: int):
        if t == 1:
            return ("byte", r(">b"))
        if t == 2:
            return ("short", r(">h"))
        if t == 3:
            return ("int", r(">i"))
        if t == 4:
            return ("long", r(">q"))
        if t == 5:
            return ("float", r(">f"))
        if t == 6:
            return ("double", r(">d"))
        if t == 7:
            n = r(">i")
            b = data[pos[0] : pos[0] + n]
            pos[0] += n
            return ("byte_array", b)
        if t == 8:
            return ("string", r_str())
        if t == 9:
            et = r(">B")
            n = r(">i")
            return ("list", et, [r_pay(et) for _ in range(n)])
        if t == 10:
            d = {}
            while True:
                ct = r(">B")
                if ct == 0:
                    break
                name = r_str()
                d[name] = r_pay(ct)
            return ("compound", d)
        if t == 11:
            n = r(">i")
            return ("int_array", [r(">i") for _ in range(n)])
        if t == 12:
            n = r(">i")
            return ("long_array", [r(">q") for _ in range(n)])
        raise ValueError(f"Unsupported NBT tag type {t}")

    root_t = r(">B")
    root_name = r_str()
    return root_name, r_pay(root_t)


TYPE_ID = {
    "byte": 1,
    "short": 2,
    "int": 3,
    "long": 4,
    "float": 5,
    "double": 6,
    "byte_array": 7,
    "string": 8,
    "list": 9,
    "compound": 10,
    "int_array": 11,
    "long_array": 12,
}


def write_nbt(root_name: str, root_val: Any) -> bytes:
    buf = bytearray()

    def w_str(s: str) -> None:
        raw = s.encode("utf-8")
        buf.extend(struct.pack(">H", len(raw)))
        buf.extend(raw)

    def w_pay(val: Any) -> None:
        t = val[0]
        if t == "byte":
            buf.extend(struct.pack(">b", val[1]))
        elif t == "short":
            buf.extend(struct.pack(">h", val[1]))
        elif t == "int":
            buf.extend(struct.pack(">i", val[1]))
        elif t == "long":
            buf.extend(struct.pack(">q", val[1]))
        elif t == "float":
            buf.extend(struct.pack(">f", val[1]))
        elif t == "double":
            buf.extend(struct.pack(">d", val[1]))
        elif t == "byte_array":
            buf.extend(struct.pack(">i", len(val[1])))
            buf.extend(val[1])
        elif t == "string":
            w_str(val[1])
        elif t == "list":
            et, items = val[1], val[2]
            buf.append(et)
            buf.extend(struct.pack(">i", len(items)))
            for it in items:
                w_pay(it)
        elif t == "compound":
            for k, v in val[1].items():
                buf.append(TYPE_ID[v[0]])
                w_str(k)
                w_pay(v)
            buf.append(0)
        elif t == "int_array":
            buf.extend(struct.pack(">i", len(val[1])))
            for x in val[1]:
                buf.extend(struct.pack(">i", x))
        elif t == "long_array":
            buf.extend(struct.pack(">i", len(val[1])))
            for x in val[1]:
                buf.extend(struct.pack(">q", x))
        else:
            raise ValueError(f"Unknown NBT tag {t}")

    buf.append(TYPE_ID[root_val[0]])
    w_str(root_name)
    w_pay(root_val)
    return bytes(buf)


def parse_sponge_schem_v2(schem_path: pathlib.Path) -> tuple[int, int, int, dict[tuple[int, int, int], str]]:
    """Read a Sponge Schematic v2 (.schem) back into dimensions + {(x,y,z): block_state}."""
    raw = gzip.decompress(schem_path.read_bytes())
    _, root = read_nbt(raw)
    comp = root[1]
    w = comp["Width"][1]
    h = comp["Height"][1]
    l = comp["Length"][1]
    inv_palette = {v[1]: k for k, v in comp["Palette"][1].items()}
    block_data: bytes = comp["BlockData"][1]

    blocks: dict[tuple[int, int, int], str] = {}
    idx = 0
    total = w * h * l
    for i in range(total):
        val = 0
        shift = 0
        while True:
            b = block_data[idx]
            idx += 1
            val |= (b & 0x7F) << shift
            if (b & 0x80) == 0:
                break
            shift += 7
        state = inv_palette[val]
        if state != "minecraft:air":
            dy = i // (w * l)
            rem = i % (w * l)
            dz = rem // w
            dx = rem % w
            blocks[(dx, dy, dz)] = state
    return w, h, l, blocks


# ── Minimal RCON Client ──

class RconClient:
    def __init__(self, host: str, port: int, password: str) -> None:
        self.sock = socket.create_connection((host, port), timeout=15)
        self._req_id = 1
        self._send(3, password)

    def _send(self, ptype: int, payload: str) -> str:
        rid = self._req_id
        self._req_id += 1
        data = payload.encode("utf-8")
        pkt = struct.pack("<ii", rid, ptype) + data + b"\x00\x00"
        self.sock.sendall(struct.pack("<i", len(pkt)) + pkt)
        hdr = self._recv_exact(4)
        (length,) = struct.unpack("<i", hdr)
        body = self._recv_exact(length)
        resp_id, _ = struct.unpack("<ii", body[:8])
        if resp_id == -1:
            raise RuntimeError("RCON authentication failed")
        return body[8:-2].decode("utf-8", errors="replace")

    def _recv_exact(self, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            c = self.sock.recv(rem)
            if not c:
                raise EOFError("RCON socket closed")
            chunks.append(c)
            rem -= len(c)
        return b"".join(chunks)

    def cmd(self, command: str) -> str:
        return self._send(2, command)

    def close(self) -> None:
        self.sock.close()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    run_dir = pathlib.Path(
        os.environ.get(
            "RUN_DIR",
            str(REPO_ROOT / "bench" / "runs" / "tropical_living_room"),
        )
    )
    world_folder_name = os.environ.get("MC_WORLD_NAME", "MineReconstruct_TropicalLounge")
    schem_path = run_dir / "reconstruction.schem"
    report_path = run_dir / "evaluation_report.json"

    if not schem_path.exists():
        raise FileNotFoundError(f"Missing schematic: {schem_path}")
    if not report_path.exists():
        raise FileNotFoundError(f"Missing evaluation report: {report_path}")

    report = json.loads(report_path.read_text())
    sub = report["submission"]
    sx, sy, sz = sub["spawn"]
    lx, ly, lz = sub["look_at"]

    print(f"[import] Parsing {schem_path}...", flush=True)
    w, h, l, blocks = parse_sponge_schem_v2(schem_path)
    print(f"[import] Loaded {len(blocks)} non-air blocks ({w}x{h}x{l}) from .schem", flush=True)

    # World origin: place schematic y=0 flush with superflat grass layer at y=-59
    # Superflat layers: -64 bedrock, -63..-62 stone, -61..-60 dirt, -59 grass_block
    ox, oy, oz = 0, -59, 0
    world_sx, world_sy, world_sz = ox + sx, oy + sy, oz + sz
    world_lx, world_ly, world_lz = ox + lx, oy + ly, oz + lz

    work_dir = pathlib.Path("/tmp/minereconstruct_world_builder")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    mc_port = find_free_port()
    rcon_port = find_free_port()
    rcon_pass = "minereconstruct"

    (work_dir / "eula.txt").write_text("eula=true\n")
    (work_dir / "server.properties").write_text(
        f"enable-rcon=true\n"
        f"rcon.port={rcon_port}\n"
        f"rcon.password={rcon_pass}\n"
        f"server-port={mc_port}\n"
        f"online-mode=false\n"
        f"level-type=minecraft\\:flat\n"
        f'generator-settings={{"layers":[{{"block":"minecraft:bedrock","height":1}},{{"block":"minecraft:stone","height":2}},{{"block":"minecraft:dirt","height":2}},{{"block":"minecraft:grass_block","height":1}}],"biome":"minecraft:plains"}}\n'
        f"gamemode=creative\n"
        f"difficulty=peaceful\n"
        f"spawn-protection=0\n"
        f"generate-structures=false\n"
        f"level-name=world\n"
        f"view-distance=6\n"
        f"pvp=false\n"
        f"enforce-secure-profile=false\n"
    )

    print(f"[import] Booting local Vanilla 1.20.4 server to build native Anvil world...", flush=True)
    proc = subprocess.Popen(
        [JAVA17_BIN, "-Xms512M", "-Xmx1G", "-jar", str(SERVER_JAR), "nogui"],
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    rcon = None
    try:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 45:
            line = proc.stdout.readline()
            if not line:
                break
            if "RCON running on" in line or "Done (" in line:
                time.sleep(0.5)
                try:
                    rcon = RconClient("127.0.0.1", rcon_port, rcon_pass)
                    break
                except Exception:
                    pass
        if rcon is None:
            raise RuntimeError("Failed to connect to local 1.20.4 server RCON")

        # Drain server stdout in background so heavy RCON logging never deadlocks the OS pipe buffer
        def _drain_stdout() -> None:
            assert proc.stdout is not None
            for _ in proc.stdout:
                pass

        threading.Thread(target=_drain_stdout, daemon=True).start()

        print("[import] Server ready. Importing blocks with exact states via RCON...", flush=True)
        rcon.cmd("gamerule sendCommandFeedback false")
        rcon.cmd("gamerule logAdminCommands false")
        rcon.cmd("forceload add -16 -16 48 48")
        rcon.cmd("gamerule doDaylightCycle false")
        rcon.cmd("gamerule doWeatherCycle false")
        rcon.cmd("gamerule doMobSpawning false")
        rcon.cmd("gamerule doFireTick false")
        rcon.cmd("gamerule spawnRadius 0")
        rcon.cmd("time set 1800")
        rcon.cmd("weather clear")
        rcon.cmd("defaultgamemode creative")

        # Clear build footprint cleanly first
        rcon.cmd(f"fill {ox} {oy} {oz} {ox + w - 1} {oy + h - 1} {oz + l - 1} minecraft:air")

        # Group contiguous X-runs with identical block state into /fill calls (faster & preserves exact states)
        # Two passes: solid/full blocks first (y ascending), then fragile/attached blocks (carpets, lanterns, ferns, buttons, torches, banners, pots)
        ATTACHED_KEYWORDS = (
            "carpet", "lantern", "torch", "fern", "grass", "flower", "pot",
            "banner", "button", "pressure_plate", "lever", "vine", "bamboo",
            "candle", "pane", "bars", "door", "trapdoor", "sign", "campfire",
        )

        def is_attached(st: str) -> bool:
            base = st.split("[", 1)[0]
            return any(k in base for k in ATTACHED_KEYWORDS)

        cmds_sent = 0
        errors = []
        for pass_idx, want_attached in enumerate((False, True)):
            for dy in range(h):
                for dz in range(l):
                    dx = 0
                    while dx < w:
                        st = blocks.get((dx, dy, dz))
                        if st is None or is_attached(st) != want_attached:
                            dx += 1
                            continue
                        run_end = dx
                        while (
                            run_end + 1 < w
                            and blocks.get((run_end + 1, dy, dz)) == st
                        ):
                            run_end += 1
                        wx1, wy, wz = ox + dx, oy + dy, oz + dz
                        wx2 = ox + run_end
                        if run_end > dx:
                            cmd = f"fill {wx1} {wy} {wz} {wx2} {wy} {wz} {st} replace"
                        else:
                            cmd = f"setblock {wx1} {wy} {wz} {st} replace"
                        res = rcon.cmd(cmd)
                        cmds_sent += 1
                        if "Could not" in res or "Unknown" in res or "Invalid" in res or "Expected" in res:
                            errors.append({"cmd": cmd, "resp": res})
                        dx = run_end + 1

        # Set world spawn inside the interior
        rcon.cmd(f"setworldspawn {world_sx} {world_sy} {world_sz}")
        # Verify spawn cell support & headroom
        check_feet = rcon.cmd(f"execute if block {world_sx} {world_sy} {world_sz} minecraft:air")
        check_head = rcon.cmd(f"execute if block {world_sx} {world_sy + 1} {world_sz} minecraft:air")
        print(
            f"[import] Sent {cmds_sent} RCON build commands ({len(errors)} warnings). "
            f"Spawn ({world_sx},{world_sy},{world_sz}) checks: feet='{check_feet.strip()}', head='{check_head.strip()}'",
            flush=True,
        )
        if errors:
            print("[import] First 5 RCON warnings:", errors[:5], flush=True)

        rcon.cmd("save-all flush")
        time.sleep(0.5)
        rcon.cmd("stop")
    finally:
        if rcon:
            try:
                rcon.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=10)

    world_src = work_dir / "world"

    # Compute yaw/pitch looking from spawn eye -> look_at target
    dx = world_lx - (world_sx + 0.5)
    dy = world_ly - (world_sy + 1.62)
    dz = world_lz - (world_sz + 0.5)
    yaw_deg = float(-math.degrees(math.atan2(dx, dz)))
    horiz = max(1e-6, math.hypot(dx, dz))
    pitch_deg = float(-math.degrees(math.atan2(dy, horiz)))

    # Add one-shot vanilla datapack (compatible with Minecraft 26.3 data_major=121)
    # guaranteeing first-join Creative mode + exact interior spawn position & view orientation
    dp_dir = world_src / "datapacks" / "minereconstruct_spawn"
    (dp_dir / "data" / "minecraft" / "tags" / "function").mkdir(parents=True, exist_ok=True)
    (dp_dir / "data" / "mr" / "function").mkdir(parents=True, exist_ok=True)
    (dp_dir / "pack.mcmeta").write_text(
        json.dumps(
            {
                "pack": {
                    "pack_format": 121,
                    "min_format": 48,
                    "max_format": 200,
                    "description": "MineReconstruct one-shot interior spawn placement",
                }
            },
            indent=2,
        )
        + "\n"
    )
    (dp_dir / "data" / "minecraft" / "tags" / "function" / "tick.json").write_text(
        json.dumps({"values": ["mr:spawn_once"]}, indent=2) + "\n"
    )
    (dp_dir / "data" / "mr" / "function" / "spawn_once.mcfunction").write_text(
        f"gamemode creative @a[tag=!mr_spawned]\n"
        f"tp @a[tag=!mr_spawned] {world_sx + 0.5:.2f} {world_sy:.2f} {world_sz + 0.5:.2f} {yaw_deg:.1f} {pitch_deg:.1f}\n"
        f"tag @a[tag=!mr_spawned] add mr_spawned\n"
    )

    # Patch level.dat: Creative mode, cheats enabled, friendly level name, spawn, and enable datapack
    level_dat = world_src / "level.dat"
    root_name, root_val = read_nbt(gzip.decompress(level_dat.read_bytes()))
    data_comp = root_val[1]["Data"][1]
    data_comp["GameType"] = ("int", 1)
    data_comp["allowCommands"] = ("byte", 1)
    data_comp["Difficulty"] = ("byte", 0)
    level_display_name = os.environ.get("MC_LEVEL_NAME", world_folder_name)
    data_comp["LevelName"] = ("string", level_display_name)
    data_comp["SpawnX"] = ("int", world_sx)
    data_comp["SpawnY"] = ("int", world_sy)
    data_comp["SpawnZ"] = ("int", world_sz)
    data_comp["SpawnAngle"] = ("float", yaw_deg)

    # Ensure our datapack is enabled in DataPacks.Enabled
    if "DataPacks" in data_comp:
        dp_comp = data_comp["DataPacks"][1]
        enabled = dp_comp.get("Enabled", ("list", 8, []))[2]
        if not any(it[1] == "file/minereconstruct_spawn" for it in enabled):
            enabled.append(("string", "file/minereconstruct_spawn"))
        dp_comp["Enabled"] = ("list", 8, enabled)

    level_dat.write_bytes(gzip.compress(write_nbt(root_name, root_val)))

    # Remove session.lock before copying into client saves
    lock = world_src / "session.lock"
    if lock.exists():
        lock.unlink()

    MC_SAVES_DIR.mkdir(parents=True, exist_ok=True)
    dest_world = MC_SAVES_DIR / world_folder_name
    if dest_world.exists():
        shutil.rmtree(dest_world)
    shutil.copytree(world_src, dest_world)

    meta = {
        "world_name": world_folder_name,
        "world_path": str(dest_world),
        "schematic_origin_in_world": [ox, oy, oz],
        "player_spawn_world": [world_sx + 0.5, world_sy, world_sz + 0.5],
        "player_yaw_pitch": [round(yaw_deg, 1), round(pitch_deg, 1)],
        "blocks_imported": len(blocks),
        "rcon_commands": cmds_sent,
        "rcon_warnings": len(errors),
    }
    (run_dir / "minecraft_world_export.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("[import] SUCCESS:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
