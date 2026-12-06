"""Experiment 1: Local headless Minecraft server lifecycle, reset strategies, and parallel isolation.

Measures:
1. Cold server boot + fresh superflat world generation latency.
2. Warm boot latency from a copied clean world snapshot.
3. In-place build-volume reset latency via RCON `/fill` (16x12x16 = 3,072 blocks).
4. Full world-snapshot restore + server restart latency.
5. Parallel rollout isolation: two simultaneous servers on isolated directories/ports,
   verifying state isolation and measuring per-server RSS memory and world disk usage.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import socket
import struct
import subprocess
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
SERVER_JAR = EXP_DIR / "server" / "server.jar"
JAVA_BIN = os.environ.get(
    "MINECRAFT_JAVA_BIN",
    "/opt/homebrew/opt/openjdk@17/bin/java"
    if Path("/opt/homebrew/opt/openjdk@17/bin/java").exists()
    else "java",
)

SERVER_PROPERTIES_TEMPLATE = """enable-jmx-monitoring=false
rcon.port={rcon_port}
level-seed=42
gamemode=creative
enable-command-block=true
enable-query=false
generator-settings={{"layers":[{{"block":"minecraft:bedrock","height":1}},{{"block":"minecraft:stone","height":2}},{{"block":"minecraft:grass_block","height":1}}],"biome":"minecraft:plains"}}
enforce-secure-profile=false
level-name=world
motd=MineReconstruct Feasibility Server
pvp=false
generate-structures=false
difficulty=peaceful
network-compression-threshold=256
max-players=4
online-mode=false
enable-status=true
allow-flight=true
view-distance=6
simulation-distance=6
server-ip=127.0.0.1
server-port={server_port}
sync-chunk-writes=true
op-permission-level=4
prevent-proxy-connections=false
spawn-npcs=false
spawn-animals=false
spawn-monsters=false
spawn-protection=0
enable-rcon=true
rcon.password={rcon_password}
level-type=minecraft\\:flat
"""


class RconClient:
    """Minimal synchronous Source RCON client for Minecraft servers."""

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
        req_id, resp_type, _ = self._send(self.SERVERDATA_AUTH, self.password)
        if req_id == -1:
            raise RuntimeError("RCON authentication failed")
        return self

    def __exit__(self, *exc) -> None:
        if self._sock:
            self._sock.close()
            self._sock = None

    def _send(self, pkt_type: int, payload: str) -> tuple[int, int, str]:
        assert self._sock is not None
        self._req_id += 1
        body = payload.encode("utf-8")
        pkt = struct.pack("<ii", self._req_id, pkt_type) + body + b"\x00\x00"
        self._sock.sendall(struct.pack("<i", len(pkt)) + pkt)
        raw_len = self._recv_exact(4)
        (length,) = struct.unpack("<i", raw_len)
        data = self._recv_exact(length)
        req_id, resp_type = struct.unpack("<ii", data[:8])
        text = data[8:-2].decode("utf-8", errors="replace")
        return req_id, resp_type, text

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


def get_rss_mb(pid: int) -> float | None:
    """Read resident set size (MB) using macOS libproc (sandbox-safe), falling back to ps."""
    try:
        # macOS proc_pidinfo(pid, PROC_PIDTASKINFO=4, 0, buf, size)
        # struct proc_taskinfo: uint64 pti_virtual_size (0), uint64 pti_resident_size (8)
        libproc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        buf = ctypes.create_string_buffer(256)
        ret = libproc.proc_pidinfo(pid, 4, 0, buf, 256)
        if ret >= 16:
            _, resident_bytes = struct.unpack_from("<QQ", buf.raw, 0)
            return round(resident_bytes / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return round(int(out) / 1024.0, 2) if out else None
    except Exception:
        return None


def dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024.0 * 1024.0), 3)


def prepare_instance_dir(
    inst_dir: Path,
    server_port: int,
    rcon_port: int,
    rcon_password: str = "minereconstruct",
    world_template: Path | None = None,
) -> None:
    if inst_dir.exists():
        shutil.rmtree(inst_dir)
    inst_dir.mkdir(parents=True, exist_ok=True)
    # Symlink server.jar to avoid duplicating 49MB across rollouts
    os.symlink(SERVER_JAR, inst_dir / "server.jar")
    # Also share extracted versions/libraries cache if present next to SERVER_JAR
    for cache_dir in ("versions", "libraries"):
        src = SERVER_JAR.parent / cache_dir
        if src.exists():
            os.symlink(src, inst_dir / cache_dir)
    (inst_dir / "eula.txt").write_text("eula=true\n")
    (inst_dir / "server.properties").write_text(
        SERVER_PROPERTIES_TEMPLATE.format(
            server_port=server_port,
            rcon_port=rcon_port,
            rcon_password=rcon_password,
        )
    )
    if world_template is not None:
        shutil.copytree(world_template, inst_dir / "world")


def start_server(inst_dir: Path, xms: str = "512M", xmx: str = "1G") -> tuple[subprocess.Popen, float]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [JAVA_BIN, f"-Xms{xms}", f"-Xmx{xmx}", "-jar", "server.jar", "nogui"],
        cwd=inst_dir,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    done_time = None
    lines = []
    for line in proc.stdout:
        lines.append(line.rstrip())
        if "RCON running on" in line:
            done_time = time.perf_counter() - t0
            break
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early:\n" + "\n".join(lines[-30:]))
    if done_time is None:
        raise RuntimeError("Server stream ended before RCON ready:\n" + "\n".join(lines[-30:]))
    return proc, round(done_time, 3)


def stop_server(proc: subprocess.Popen) -> float:
    t0 = time.perf_counter()
    if proc.poll() is None:
        try:
            assert proc.stdin is not None
            proc.stdin.write("stop\n")
            proc.stdin.flush()
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
    return round(time.perf_counter() - t0, 3)


def main() -> None:
    if not SERVER_JAR.exists():
        raise FileNotFoundError(f"Missing {SERVER_JAR}. Download Minecraft 1.20.4 server.jar first.")

    results: dict = {
        "minecraft_version": "1.20.4",
        "java_bin": JAVA_BIN,
    }

    work_root = EXP_DIR / "work_tmp"
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    active_procs: list[subprocess.Popen] = []
    try:
        # 1. Cold boot + fresh superflat world generation
        cold_dir = work_root / "cold_boot"
        prepare_instance_dir(cold_dir, server_port=25575, rcon_port=25585)
        proc, cold_boot_s = start_server(cold_dir)
        active_procs.append(proc)
        cold_rss_mb = get_rss_mb(proc.pid)

        # Configure peaceful flat rules & save clean snapshot
        with RconClient("127.0.0.1", 25585, "minereconstruct") as rcon:
            rcon.command("gamerule doDaylightCycle false")
            rcon.command("gamerule doWeatherCycle false")
            rcon.command("gamerule doMobSpawning false")
            rcon.command("time set 6000")
            rcon.command("setworldspawn 0 4 0")
            rcon.command("forceload add 0 0 15 15")

            # 2. In-place RCON reset benchmark (16x12x16 = 3072 blocks)
            # First dirty the build volume with oak_planks
            inplace_reset_ms = []
            for trial in range(5):
                rcon.command("fill 0 4 0 15 15 15 minecraft:oak_planks")
                t0 = time.perf_counter()
                out_clear = rcon.command("fill 0 4 0 15 15 15 minecraft:air")
                out_floor = rcon.command("fill 0 3 0 15 3 15 minecraft:stone")
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                inplace_reset_ms.append(dt_ms)
            # Verify clean state
            verify_air = rcon.command("execute if block 5 6 5 minecraft:air")
            verify_floor = rcon.command("execute if block 5 3 5 minecraft:stone")
            rcon.command("save-all flush")

        cold_stop_s = stop_server(proc)
        # Preserve unpacked versions/libraries cache next to SERVER_JAR for future fast boots
        for cache_dir in ("versions", "libraries"):
            src = cold_dir / cache_dir
            dst = SERVER_JAR.parent / cache_dir
            if src.exists() and not src.is_symlink() and not dst.exists():
                shutil.copytree(src, dst)

        template_world = work_root / "template_world"
        shutil.copytree(cold_dir / "world", template_world)
        # Remove session.lock so copies can boot cleanly
        lock_file = template_world / "session.lock"
        if lock_file.exists():
            lock_file.unlink()
        world_disk_mb = dir_size_mb(template_world)

        results["cold_boot"] = {
            "startup_to_rcon_s": cold_boot_s,
            "shutdown_s": cold_stop_s,
            "rss_mb": cold_rss_mb,
            "world_disk_mb": world_disk_mb,
        }
        results["inplace_rcon_reset"] = {
            "volume_blocks": 16 * 12 * 16,
            "trials_ms": inplace_reset_ms,
            "mean_ms": round(sum(inplace_reset_ms) / len(inplace_reset_ms), 2),
            "verify_air": verify_air,
            "verify_floor": verify_floor,
        }

        # 3. Full world-snapshot restore + warm server restart benchmark
        t0 = time.perf_counter()
        warm_dir = work_root / "warm_restore"
        prepare_instance_dir(
            warm_dir,
            server_port=25575,
            rcon_port=25585,
            world_template=template_world,
        )
        copy_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        proc_w, warm_boot_s = start_server(warm_dir)
        active_procs.append(proc_w)
        warm_rss_mb = get_rss_mb(proc_w.pid)
        warm_stop_s = stop_server(proc_w)
        results["snapshot_restore_boot"] = {
            "world_copy_ms": copy_ms,
            "warm_startup_to_rcon_s": warm_boot_s,
            "shutdown_s": warm_stop_s,
            "total_reset_cycle_s": round((copy_ms / 1000.0) + warm_boot_s + warm_stop_s, 3),
            "rss_mb": warm_rss_mb,
        }

        # 4. Parallel rollout isolation test (2 simultaneous servers)
        dir_a = work_root / "parallel_a"
        dir_b = work_root / "parallel_b"
        prepare_instance_dir(dir_a, server_port=25576, rcon_port=25586, world_template=template_world)
        prepare_instance_dir(dir_b, server_port=25577, rcon_port=25587, world_template=template_world)
        t_par = time.perf_counter()
        proc_a = subprocess.Popen(
            [JAVA_BIN, "-Xms512M", "-Xmx1G", "-jar", "server.jar", "nogui"],
            cwd=dir_a,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        proc_b = subprocess.Popen(
            [JAVA_BIN, "-Xms512M", "-Xmx1G", "-jar", "server.jar", "nogui"],
            cwd=dir_b,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        active_procs.extend([proc_a, proc_b])
        # Wait for both RCON ports
        for p in (proc_a, proc_b):
            assert p.stdout is not None
            for line in p.stdout:
                if "RCON running on" in line:
                    break
        par_boot_s = round(time.perf_counter() - t_par, 3)
        rss_a = get_rss_mb(proc_a.pid)
        rss_b = get_rss_mb(proc_b.pid)

        with RconClient("127.0.0.1", 25586, "minereconstruct") as rcon_a, RconClient(
            "127.0.0.1", 25587, "minereconstruct"
        ) as rcon_b:
            rcon_a.command("setblock 4 5 4 minecraft:gold_block")
            check_a = rcon_a.command("execute if block 4 5 4 minecraft:gold_block")
            check_b_gold = rcon_b.command("execute if block 4 5 4 minecraft:gold_block")
            check_b_air = rcon_b.command("execute if block 4 5 4 minecraft:air")

        stop_server(proc_a)
        stop_server(proc_b)

        isolated = ("Test passed" in check_a) and ("Test failed" in check_b_gold) and ("Test passed" in check_b_air)
        results["parallel_isolation"] = {
            "num_servers": 2,
            "concurrent_boot_s": par_boot_s,
            "rss_mb_server_a": rss_a,
            "rss_mb_server_b": rss_b,
            "total_rss_mb": round((rss_a or 0.0) + (rss_b or 0.0), 2),
            "server_a_has_gold": check_a,
            "server_b_has_gold": check_b_gold,
            "server_b_has_air": check_b_air,
            "isolation_verified": isolated,
        }

        # Keep template_world for downstream experiments (02, 04, 05)
        saved_template = EXP_DIR / "server" / "template_world"
        if saved_template.exists():
            shutil.rmtree(saved_template)
        shutil.copytree(template_world, saved_template)

    finally:
        for p in active_procs:
            if p.poll() is None:
                stop_server(p)
        if work_root.exists():
            shutil.rmtree(work_root)

    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
