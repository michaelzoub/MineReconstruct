"""Launch local Minecraft 26.3 (Fabric + Sodium + Iris + Rethinking Voxels + ModernArch)
directly into the reconstructed singleplayer creative world via --quickPlaySingleplayer.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

MC_DIR = pathlib.Path.home() / "Library" / "Application Support" / "minecraft"
MC_VERSION = "26.3"
PROFILE_ID = "fabric-loader-0.20.1-26.3"


def maven_rel_path(coord: str) -> str:
    parts = coord.split(":")
    group, artifact, version = parts[0], parts[1], parts[2]
    classifier = f"-{parts[3]}" if len(parts) > 3 else ""
    return f"{group.replace('.', '/')}/{artifact}/{version}/{artifact}-{version}{classifier}.jar"


def rule_matches_osx(rules: list[dict] | None) -> bool:
    if not rules:
        return True
    allowed = False
    for r in rules:
        os_rule = r.get("os")
        matched = True
        if os_rule:
            if "name" in os_rule and os_rule["name"] != "osx":
                matched = False
            if "arch" in os_rule and os_rule["arch"] not in ("arm64", "aarch64"):
                matched = False
        if matched:
            allowed = r.get("action") == "allow"
    return allowed


def build_classpath(v26: dict, fab: dict) -> str:
    entries: list[str] = []
    seen: set[str] = set()

    def add(p: pathlib.Path) -> None:
        s = str(p)
        if p.exists() and s not in seen:
            seen.add(s)
            entries.append(s)

    # Fabric libraries first (take precedence over vanilla ASM/etc.)
    for lib in fab.get("libraries", []):
        add(MC_DIR / "libraries" / maven_rel_path(lib["name"]))

    # Vanilla 26.3 libraries matching macOS arm64
    for lib in v26.get("libraries", []):
        if not rule_matches_osx(lib.get("rules")):
            continue
        artifact = (lib.get("downloads") or {}).get("artifact")
        if artifact and artifact.get("path"):
            add(MC_DIR / "libraries" / artifact["path"])
        else:
            add(MC_DIR / "libraries" / maven_rel_path(lib["name"]))

    add(MC_DIR / "versions" / MC_VERSION / f"{MC_VERSION}.jar")
    return ":".join(entries)


def main() -> None:
    world_name = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("MC_WORLD_NAME", "MineReconstruct_TropicalLounge")
    world_dir = MC_DIR / "saves" / world_name
    if not world_dir.exists():
        raise FileNotFoundError(f"World save not found: {world_dir}")

    v26 = json.loads((MC_DIR / "versions" / MC_VERSION / f"{MC_VERSION}.json").read_text())
    fab = json.loads((MC_DIR / "versions" / PROFILE_ID / f"{PROFILE_ID}.json").read_text())

    java_bins = list((MC_DIR / "runtime" / "java-runtime-epsilon").rglob("bin/java"))
    java_bin = str(java_bins[0]) if java_bins else "/opt/homebrew/opt/openjdk@25/bin/java"

    natives_dir = pathlib.Path("/tmp/minereconstruct_mc_natives")
    for sub in ("java", "jna", "lwjgl"):
        (natives_dir / sub).mkdir(parents=True, exist_ok=True)

    # Read local username/uuid from launcher_accounts.json (never reading/printing tokens)
    player_name = "Player"
    player_uuid = "00000000000000000000000000000000"
    accs_path = MC_DIR / "launcher_accounts.json"
    if accs_path.exists():
        accs = json.loads(accs_path.read_text())
        active_id = accs.get("activeAccountLocalId")
        acc = (accs.get("accounts") or {}).get(active_id) or {}
        prof = acc.get("minecraftProfile") or {}
        if prof.get("name"):
            player_name = prof["name"]
        if prof.get("id"):
            player_uuid = prof["id"]

    cp = build_classpath(v26, fab)

    cmd = [
        java_bin,
        "-XstartOnFirstThread",
        "-Xmx4G",
        "-Xms1G",
        "-XX:+UnlockDiagnosticVMOptions",
        "-XX:-UseBASE64Intrinsics",
        "-XX:StackShadowPages=32",
        "--enable-native-access=ALL-UNNAMED",
        "--add-exports",
        "java.base/jdk.internal.misc=ALL-UNNAMED",
        f"-Djava.library.path={natives_dir}/java",
        f"-Djna.tmpdir={natives_dir}/jna",
        f"-Dorg.lwjgl.system.SharedLibraryExtractPath={natives_dir}/lwjgl",
        "-DFabricMcEmu= net.minecraft.client.main.Main ",
        "-Dminecraft.launcher.brand=MineReconstruct",
        "-Dminecraft.launcher.version=1.0",
        "-cp",
        cp,
        fab["mainClass"],
        "--username",
        player_name,
        "--version",
        PROFILE_ID,
        "--gameDir",
        str(MC_DIR),
        "--assetsDir",
        str(MC_DIR / "assets"),
        "--assetIndex",
        v26["assetIndex"]["id"],
        "--uuid",
        player_uuid,
        "--accessToken",
        "0",
        "--userType",
        "msa",
        "--versionType",
        "release",
        "--quickPlaySingleplayer",
        world_name,
    ]

    print(f"[launch] Launching Minecraft {PROFILE_ID} into world '{world_name}' as {player_name}...", flush=True)
    log_path = pathlib.Path("/tmp/minereconstruct_mc_client.log")
    with open(log_path, "wb") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(MC_DIR),
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(f"[launch] Started PID {proc.pid}. Logs: {log_path}", flush=True)


if __name__ == "__main__":
    main()
